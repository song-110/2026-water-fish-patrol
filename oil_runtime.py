"""独立漏油点跟踪、两次确认与蜂鸣播报；不包含运动控制。"""
from __future__ import annotations
import copy
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass,field
from typing import Optional
import cv2
import numpy as np
from disc_vision import DiscDetector

VERSION='hsv-trained-3.1.0-candidate-20261125'
OIL_ALERT_LINE_RATIO=.75
OIL_CONFIRM_FRAMES=2
OIL_MAX_MISSED_FRAMES=8

@dataclass
class OilPoint:
    box: tuple[int, int, int, int]
    positions: deque = field(default_factory=lambda: deque(maxlen=OIL_CONFIRM_FRAMES))
    misses: int = 0
    ready: bool = False
    color_votes: deque = field(default_factory=lambda: deque(maxlen=5))
    color_label: str = 'unknown'
    track_id: int = 0
    armed: bool = False

    @property
    def status(self) -> str:
        return "CONFIRMED" if self.ready else "OTHER" if self.color_label=='other' else "UNCERTAIN"

    @property
    def y(self) -> float:
        return self.box[1] + self.box[3] / 2

class OilPointQueue:
    """有界位置关联；先在线上方建立身份，再越线播报。"""

    def __init__(self):
        self.points: list[OilPoint] = []
        self.announcing: Optional[OilPoint] = None
        # 完成目标仅保留短期位置，防止同一物体仍在底部时重复入队。
        self.passed: list[OilPoint] = []
        self.completed = 0
        self.previous_gray = None
        self.next_track_id = 1

    def _follow_visible_points(self, frame):
        """所有身份共用一对前后向LK计算；特征在小ROI内提取。"""
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        previous=self.previous_gray
        self.previous_gray=gray
        if previous is None or previous.shape!=gray.shape:return
        height,width=gray.shape
        groups=[];corners=[];offset=0
        for point in self.points+self.passed:
            x,y,w,h=point.box;pad=max(4,round(width/80))
            left,top=max(0,x-pad),max(0,y-pad)
            right,bottom=min(width,x+w+pad),min(height,y+h+pad)
            if right<=left or bottom<=top:continue
            found=cv2.goodFeaturesToTrack(previous[top:bottom,left:right],16,.01,3)
            if found is None or len(found)<3:continue
            found+=np.float32([left,top])
            corners.append(found);groups.append((point,offset,offset+len(found)));offset+=len(found)
        if not corners:return
        original=np.concatenate(corners)
        current,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,original,None)
        if current is None:return
        back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,previous,current,None)
        if back is None:return
        valid=((status.ravel()>0)&(back_status.ravel()>0)
               &(np.linalg.norm(back-original,axis=2).ravel()<1.5))
        for point,start,end in groups:
            shifts=(current[start:end]-original[start:end]).reshape(-1,2)[valid[start:end]]
            if len(shifts)<3:continue
            delta=np.median(shifts,axis=0)
            if np.count_nonzero(np.linalg.norm(shifts-delta,axis=1)<2)<3:continue
            if abs(delta[0])>width*.20 or abs(delta[1])>height*.20:continue
            x,y,w,h=point.box
            point.box=(round(x+float(delta[0])),round(y+float(delta[1])),w,h)

    @staticmethod
    def _record_color(point,decision):
        label=decision.get('label','unknown')
        quality=float(decision.get('quality',0))
        point.color_votes.append(dict(label=label,quality=quality))
        # 真正的连续两次检测确认：不再叠加最近5次的比例或异色否决。
        recent=list(point.color_votes)[-2:]
        point.color_label='unknown'
        if (len(recent)==2 and recent[0]['label']==recent[1]['label']
                and recent[0]['label'] in ('black','other')
                and all(v['quality']>0 for v in recent)):
            point.color_label=recent[-1]['label']

    def update(self, boxes, frame_height: int, buzzer, frame=None, decisions=None) -> None:
        decisions={} if decisions is None else decisions
        if frame is not None:
            self._follow_visible_points(frame)
        if buzzer.error is not None:
            raise RuntimeError("蜂鸣失败，当前点尚未释放") from buzzer.error
        if self.announcing is not None and buzzer.done.is_set():
            point = self.announcing
            self.points.remove(point)
            point.positions.clear()
            point.ready = False
            self.passed.append(point)
            self.announcing = None
            self.completed += 1
            print(f"[漏油点] 蜂鸣完成 id={point.track_id} flag=1；累计={self.completed}", flush=True)

        boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2, reverse=True)
        tracked = sorted(self.points + self.passed, key=lambda point: point.y, reverse=True)
        pairs = []
        for index, point in enumerate(tracked):
            # 相邻点很近时收紧门限，避免漏帧后把下一点认作已播报点。
            spacing = min((abs(point.y - other.y) for other in tracked if other is not point),
                          default=float("inf"))
            for bi, box in enumerate(boxes):
                if frame is not None:
                    horizontal_gap=max(0,point.box[0]-(box[0]+box[2]),
                                       box[0]-(point.box[0]+point.box[2]))
                    if horizontal_gap>frame.shape[1]*.04:
                        continue
                distance = abs(point.y - box[1] - box[3] / 2)
                # 光流已更新过预计位置。防重身份只关联附近目标，不能因为
                # 只剩一个旧点、spacing=inf，就把下一颗新点不断吸收到旧身份。
                if point in self.passed and distance > max(12.0, .75*max(point.box[3], box[3])):
                    continue
                # 比较框之间的纵向间隔，计入近处目标本身的高度。
                # 相邻点的中心间距仍限制关联范围，避免把两点合并。
                gap = max(0, point.box[1] - (box[1] + box[3]),
                          box[1] - (point.box[1] + point.box[3]))
                if gap <= frame_height * 0.12 and distance <= max(12.0, min(frame_height * .20, spacing * .50)):
                    # 已离开画面的防重位置不能抢走正在接近的下一队列点。
                    retired_missing = point in self.passed and point.misses > 0
                    pairs.append((retired_missing, distance, index, bi))
        matched_points, matched_boxes = set(), set()
        for _, _, index, bi in sorted(pairs):
            if index in matched_points or bi in matched_boxes:
                continue
            point = tracked[index]
            point.box = boxes[bi]
            point.misses = 0
            point.positions.append(point.y / frame_height)
            self._record_color(point,decisions.get(tuple(boxes[bi]),{}))
            matched_points.add(index)
            matched_boxes.add(bi)
        for index, point in enumerate(tracked):
            if index not in matched_points:
                point.misses += 1
                point.positions.clear()
                point.color_votes.clear()
                point.color_label='unknown'
        for bi, box in enumerate(boxes):
            if bi not in matched_boxes:
                point = OilPoint(box, track_id=self.next_track_id)
                self.next_track_id += 1
                point.positions.append(point.y / frame_height)
                self._record_color(point,decisions.get(tuple(box),{}))
                self.points.append(point)
        # 有原图时，HSV漏检不是离场证据。只在跟踪框越出画面后释放防重记录。
        # 无原图的历史框日志回放仍采用原来的寿命规则。
        if frame is None:
            self.passed = [p for p in self.passed if p.misses <= OIL_MAX_MISSED_FRAMES]
        else:
            self.passed = [p for p in self.passed if not (
                p.misses>OIL_MAX_MISSED_FRAMES and
                (p.box[1]>=frame_height or p.box[1]+p.box[3]<=0
                 or p.box[0]>=frame.shape[1] or p.box[0]+p.box[2]<=0))]
        self.points = [p for p in self.points if p.misses <= OIL_MAX_MISSED_FRAMES
                       or p.ready or p is self.announcing]
        self.points.sort(key=lambda p: p.y, reverse=True)
        for point in self.points:
            samples = point.positions
            if point.misses == 0 and point.y/frame_height < OIL_ALERT_LINE_RATIO:
                point.armed = True
            if point is not self.announcing and point.color_label!='black':
                point.ready=False
            if (point.misses == 0 and point.y / frame_height < OIL_ALERT_LINE_RATIO
                    and point is not self.announcing):
                point.ready = False
            # 位置连续且已在线上方建立身份；颜色至少2次有效确认。
            # 当前帧仍须为黑点，拒绝用旧颜色票替当前几何否决背书。
            if (len(samples) == OIL_CONFIRM_FRAMES
                    and point.armed
                    and decisions.get(tuple(point.box),{}).get('label')=='black'
                    and point.color_label=='black'
                    and samples[-1] >= OIL_ALERT_LINE_RATIO):
                if not point.ready:
                    print(f"[漏油点] 连续确认后越线 y={samples[-1]:.3f} history={list(samples)} "
                          f"id={point.track_id} box={point.box}", flush=True)
                point.ready = True
        eligible=next((p for p in self.points if p.ready and p.misses==0
                       and decisions.get(tuple(p.box),{}).get('label')=='black'
                       and p.color_label=='black'),None)
        if self.announcing is None and eligible is not None:
            if buzzer.beep(3):
                self.announcing = eligible
                print(f"[漏油点] 开始蜂鸣 id={self.announcing.track_id} box={self.announcing.box}", flush=True)

class OilBuzzer:
    """BCM18 无源蜂鸣器；命中黑点时响三声。"""

    def __init__(self, pin: int = 18, enabled: bool = False,
                 frequency: float = 3000.0, active_low: bool = True,
                 cooldown: float = 0.0):
        self.pin = pin
        self.active_low = active_low
        self.cooldown = cooldown
        self.last = 0.0
        self.pwm = None
        self.gpio = None
        self.done = threading.Event()
        self.stop_event = threading.Event()
        self.worker = None
        self.busy = False
        self.error = None
        self.closed = False
        if not enabled:
            return
        import RPi.GPIO as gpio
        self.gpio = gpio
        gpio.setwarnings(False)
        gpio.setmode(gpio.BCM)
        gpio.setup(pin, gpio.OUT, initial=gpio.HIGH if active_low else gpio.LOW)
        try:
            self.pwm = gpio.PWM(pin, int(frequency))
            self.pwm.start(self._silent())
        except BaseException:
            self.close()
            raise

    def _silent(self) -> float:
        return 100.0 if self.active_low else 0.0

    def beep(self, times: int = 3, on: float = 0.15, off: float = 0.10) -> bool:
        """返回是否接收请求；done 仅在完整三响结束且静默后置位。"""
        if self.closed or self.busy or self.error is not None or self.pwm is None:
            return False
        now = time.monotonic()
        if now - self.last < self.cooldown:
            return False
        self.last = now
        self.done.clear()
        self.busy = True
        self.worker = threading.Thread(target=self._run, args=(times, on, off), daemon=True)
        try:
            self.worker.start()
        except BaseException:
            self.worker = None
            self.busy = False
            raise
        return True

    def _run(self, times: int, on: float, off: float) -> None:
        completed = False
        try:
            for _ in range(times):
                if self.stop_event.is_set():
                    return
                self.pwm.ChangeDutyCycle(50.0)
                if self.stop_event.wait(on):
                    return
                self.pwm.ChangeDutyCycle(self._silent())
                if self.stop_event.wait(off):
                    return
            completed = True
        except Exception as error:
            self.error = error
        finally:
            try:
                self.pwm.ChangeDutyCycle(self._silent())
            except Exception as error:
                self.error = error
            if completed and self.error is None and not self.stop_event.is_set():
                self.done.set()
            self.busy = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join()
        try:
            if self.pwm is not None:
                try:
                    self.pwm.ChangeDutyCycle(self._silent())
                finally:
                    self.pwm.stop()
        finally:
            self.pwm = None
            if self.gpio is not None:
                try:
                    self.gpio.output(self.pin, self.gpio.HIGH if self.active_low else self.gpio.LOW)
                finally:
                    self.gpio.cleanup(self.pin)

class OilWorker(threading.Thread):
    """检测器与队列只由此线程写入；发布包含来源序号的独立快照。"""
    def __init__(self, detector, queue, buzzer):
        super().__init__(daemon=True)
        self.detector=detector
        self.queue=queue
        self.buzzer=buzzer
        self.condition=threading.Condition()
        self.stop_event=threading.Event()
        self.job=None
        self.result=dict(seq=-1,boxes=[],decisions={},diagnostics=[],queue=[],passed=[],
                         completed=0,busy=False,done=False,announcing=None,new_detection=False)
        self.worked=0
        self.submitted=0
        self.replaced=0
        self.last_submitted=-1
        self.error=None
        self.log_file=None

    def submit(self,frame,mask,valid,seq):
        with self.condition:
            if seq<=self.last_submitted or self.stop_event.is_set():return False
            if self.job is not None:self.replaced+=1
            self.last_submitted=seq
            self.submitted+=1
            self.job=(frame.copy(),mask.copy(),bool(valid),seq,time.monotonic())
            self.condition.notify()
            return True

    def latest(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError('漏油检测后台失败') from self.error
            result=copy.deepcopy(self.result)
            result.update(worked=self.worked,submitted=self.submitted,replaced=self.replaced)
            return result

    def run(self):
        from types import SimpleNamespace
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.job is not None or self.stop_event.is_set())
                if self.stop_event.is_set():return
                frame,mask,valid,seq,submitted_at=self.job
                self.job=None
            started=time.perf_counter()
            try:
                boxes=self.detector.find_candidates(frame,SimpleNamespace(valid=valid,mask=mask))
                self.queue.update(boxes,frame.shape[0],self.buzzer,frame=frame,
                                  decisions=self.detector.decisions)
                result=dict(seq=seq,submitted_at=submitted_at,finished_at=time.monotonic(),
                    processing_ms=(time.perf_counter()-started)*1000,
                    strip=any(d.get('segments',0)>0 for d in self.detector.diagnostics),
                    processing_size=[frame.shape[1],frame.shape[0]],
                    boxes=list(boxes),decisions=dict(self.detector.decisions),
                    diagnostics=list(self.detector.diagnostics),
                    queue=[dict(id=p.track_id,armed=p.armed,box=p.box,ready=p.ready,
                        positions=list(p.positions),misses=p.misses,color=p.color_label,
                        evidence=list(p.color_votes)) for p in self.queue.points],
                    passed=[dict(id=p.track_id,box=p.box,misses=p.misses) for p in self.queue.passed],
                    completed=self.queue.completed,busy=self.buzzer.busy,done=self.buzzer.done.is_set(),
                    announcing=self.queue.announcing.box if self.queue.announcing else None,
                    new_detection=bool(self.detector.new_detection))
                # tuple键只用于内部查色，不写JSON；检测证据按真实来源逐次存档。
                result=copy.deepcopy(result)
                if self.log_file is not None:
                    log_result={k:v for k,v in result.items() if k!='decisions'}
                    self.log_file.write(json.dumps(log_result,ensure_ascii=False)+'\n')
                with self.condition:
                    self.result=result
                    self.worked+=1
                    self.condition.notify_all()
            except Exception as exc:
                with self.condition:
                    self.error=exc
                    self.stop_event.set()
                    self.condition.notify_all()
                return

    def close(self):
        with self.condition:
            self.stop_event.set()
            self.condition.notify_all()
        if self.is_alive():self.join()

class FrameGrabber(threading.Thread):
    """后台持续读帧，只保留最新一帧，避免主循环被相机阻塞。"""

    def __init__(self, cap, stop_event: threading.Event, frame_writer=None):
        super().__init__(daemon=True)
        self.cap = cap
        self.stop_event = stop_event
        self.frame_writer = frame_writer
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.error = None
        self.reads = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self.error = RuntimeError("摄像头读取失败")
                break
            # 采集线程直接落盘：保证“每一帧”都被保存，不受主循环漏处理影响
            if self.frame_writer is not None:
                self.frame_writer.submit(
                    f"raw_{self.seq + 1:06d}.bin", frame)
            with self.lock:
                self.frame = frame
                self.seq += 1
                self.reads += 1

    def latest(self):
        with self.lock:
            return self.frame, self.seq
