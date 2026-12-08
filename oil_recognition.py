"""HSV断点定位、RGB辨色和蜂鸣的独立入口；不控制运动。"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from oil_runtime import VERSION,DiscDetector,OilPointQueue,OilBuzzer,OilWorker,FrameGrabber
import threading


class OilRecognizer:
    """向submit传入连续BGR帧，latest获取带来源seq的识别快照。"""
    def __init__(self,buzzer=None,enable_buzzer=False,buzzer_pin=18):
        self.owns_buzzer=buzzer is None
        self.buzzer=buzzer if buzzer is not None else OilBuzzer(pin=buzzer_pin,enabled=enable_buzzer)
        self.worker=OilWorker(DiscDetector(),OilPointQueue(),self.buzzer)
        self.last_result_seq=-1
        self.worker.start()

    def submit(self,frame,seq):
        # HSV定位器自行提取二维灯带，不使用运动程序的巡线结果。
        return self.worker.submit(frame,np.zeros(frame.shape[:2],np.uint8),True,seq)

    def latest(self):
        result=self.worker.latest()
        result['fresh']=result['seq']>self.last_result_seq
        self.last_result_seq=max(self.last_result_seq,result['seq'])
        return result

    def close(self):
        try:self.worker.close()
        finally:
            if self.owns_buzzer:self.buzzer.close()


def main():
    parser=argparse.ArgumentParser(description='独立漏油识别与BCM18三声蜂鸣，不控制舵机或运动')
    parser.add_argument('--camera',default='0')
    parser.add_argument('--exposure',type=float,default=70)
    parser.add_argument('--fps',type=float,default=20)
    parser.add_argument('--width',type=int,default=320)
    parser.add_argument('--height',type=int,default=240)
    parser.add_argument('--buzzer-pin',type=int,default=18)
    parser.add_argument('--no-buzzer',action='store_true')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--log',default='oil_run.jsonl')
    args=parser.parse_args()
    cap=None;engine=None;grabber=None;log=None;stop=threading.Event()
    try:
        source=int(args.camera) if args.camera.isdigit() else args.camera
        cap=cv2.VideoCapture(source,cv2.CAP_V4L2)
        if not cap.isOpened():raise RuntimeError(f'无法打开摄像头 {args.camera}')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,1);cap.set(cv2.CAP_PROP_EXPOSURE,args.exposure)
        cap.set(cv2.CAP_PROP_FPS,args.fps)
        print(f'[启动] {VERSION} source={Path(__file__).resolve()} line=75% confirm=2',flush=True)
        print(f'[相机] requested_fps={args.fps:g} readback_fps={cap.get(cv2.CAP_PROP_FPS):g} '
              f'exposure={cap.get(cv2.CAP_PROP_EXPOSURE):g} '
              f'size={cap.get(cv2.CAP_PROP_FRAME_WIDTH):g}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):g}',flush=True)
        engine=OilRecognizer(enable_buzzer=not args.no_buzzer,buzzer_pin=args.buzzer_pin)
        if args.log:
            path=Path(args.log);path.parent.mkdir(parents=True,exist_ok=True)
            log=path.open('w',encoding='utf-8',buffering=1)
            engine.worker.log_file=log
        grabber=FrameGrabber(cap,stop);grabber.start()
        previous_seq=-1;last_stat=time.monotonic();previous_captured=0;previous_worked=0
        while True:
            frame,seq=grabber.latest()
            if grabber.error is not None:raise grabber.error
            if frame is None or seq==previous_seq:
                # 后台异常即使相机暂未提供新帧也及时报告。
                engine.latest();stop.wait(.001);continue
            previous_seq=seq;engine.submit(frame,seq);result=engine.latest()
            now=time.monotonic()
            if now-last_stat>=2:
                dt=now-last_stat
                print(f"[STAT] capture_fps={(seq-previous_captured)/dt:.1f} "
                      f"oil_fps={(result['worked']-previous_worked)/dt:.1f} "
                      f"replaced={result['replaced']} completed={result['completed']}",flush=True)
                previous_captured,previous_worked,last_stat=seq,result['worked'],now
            if not args.headless:
                view=frame.copy();cv2.line(view,(0,round(frame.shape[0]*.75)),(frame.shape[1]-1,round(frame.shape[0]*.75)),(0,255,255),1)
                # 仅展示新结果；其来源序号保留在画面和日志中。
                if result['fresh']:
                    for item in result['diagnostics']:
                        for candidate in item['candidates']:
                            x,y,w,h=candidate['box'];label=candidate['label']
                            color={'black':(0,255,0),'other':(0,0,255),'unknown':(0,255,255)}[label]
                            cv2.rectangle(view,(x,y),(x+w,y+h),color,1)
                            cv2.putText(view,label,(x,max(12,y-3)),0,.35,color,1)
                cv2.putText(view,f"source={result['seq']} now={seq}",(5,15),0,.4,(255,255,255),1)
                cv2.imshow('Oil recognition',view)
                if cv2.waitKey(1)&0xff in (27,ord('q')):break
    except KeyboardInterrupt:pass
    finally:
        stop.set()
        if grabber is not None:grabber.join(timeout=1)
        try:
            if engine is not None:engine.close()
        finally:
            if log is not None:log.close()
            if cap is not None:cap.release()
            cv2.destroyAllWindows()


if __name__=='__main__':main()
