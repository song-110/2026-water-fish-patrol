"""patched 那套漏油视觉（从 light_strip_patrol_patched.py 原样抽出，含装饰器）。"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

OIL_HSV_MAX = (109, 90, 240)
OIL_COLOR_H_MIN = 100
OIL_ALERT_LINE_RATIO = 0.70
OIL_CONFIRM_FRAMES = 2
OIL_MAX_MISSED_FRAMES = 8
OIL_BUZZER_PIN = 18
OIL_BUZZER_FREQ_HZ = 3000.0


class BlackOnStripDetector:
    """沿灯带中线寻找被油点遮暗的短段。"""

    def __init__(self, min_area: int = 120, confirm_frames: int = OIL_CONFIRM_FRAMES):
        self.confirm_frames = confirm_frames
        self.hsv_max = OIL_HSV_MAX
        self.min_area = min_area
        # 黑点(偏蓝) vs 红点(偏暖)：R/G 小于此值判黑，否则判非黑(红)。
        # 白线 R/G≈1.0，黑点≈0.89(偏蓝)，红点≈0.99(偏暖)。
        self.black_rg_max = 0.93
        # 只识别前方范围内(近场)的点：y中心 >= report_near_ratio*height 才返回，
        # 防止远处的点提前报警被判误报。
        self.report_near_ratio = 0.70
        self.seen_frames = 0
        self.missed_frames = 0
        self.last_box: Optional[tuple[int, int, int, int]] = None
        self.confirmed = False
        self.new_detection = False

    @staticmethod
    def _line_x(points: list[tuple[int, float]], y: float, fallback: float) -> float:

        if len(points) < 2:

            return fallback

        ys = np.array([point_y for point_y, _ in points], dtype=float)

        xs = np.array([point_x for _, point_x in points], dtype=float)

        slope, intercept = np.polyfit(ys, xs, 1)

        return float(slope * y + intercept)

    @staticmethod
    def _same_target(first: tuple[int, int, int, int],
                     second: tuple[int, int, int, int]) -> bool:
        x, y, w, h = first
        xx, yy, ww, hh = second
        distance = math.hypot(x + w / 2 - xx - ww / 2, y + h / 2 - yy - hh / 2)
        return (distance <= max(18, 1.25 * max(w, h, ww, hh))
                and max(w * h, ww * hh) <= 2.5 * min(w * h, ww * hh))

    def find_candidates(self, hsv: np.ndarray,
                        track: StripTrack,
                        bgr: Optional[np.ndarray] = None) -> list[tuple[int, int, int, int]]:
        if not track.valid:
            return []

        height, width = hsv.shape[:2]
        scale_x, scale_y = width / 640, height / 480
        rows = np.arange(height)
        # 亮白灯芯在油点处断开。只从连续亮段取锚点，跨过断点插值。
        bright = cv2.inRange(hsv, (0, 0, 251), (179, 28, 255))
        ys, xs = np.nonzero(cv2.bitwise_and(bright, track.mask))
        counts = np.bincount(ys, minlength=height).astype(np.float32)
        local_width = cv2.dilate(counts[:, None], np.ones(
            (max(1, round(45 * scale_y)) | 1, 1), np.uint8)).ravel()
        anchors = np.flatnonzero(
            (counts >= np.maximum(4 * scale_x, 0.45 * local_width)) & (counts < width * 0.25))
        if anchors.size < 2:
            return []
        center = np.bincount(ys, weights=xs, minlength=height) / np.maximum(counts, 1)
        line_x = np.interp(rows, anchors, center[anchors])
        radius = np.clip(0.18 * np.interp(rows, anchors, counts[anchors]), 2 * scale_x, 6 * scale_x)
        offsets = np.linspace(-1, 1, 7, dtype=np.float32)
        strip_width = np.interp(rows, anchors, counts[anchors])
        core_x = (line_x[:, None] + radius[:, None] * offsets).astype(np.float32)
        map_y = np.broadcast_to(rows[:, None], core_x.shape).astype(np.float32)
        core = cv2.remap(hsv, core_x, map_y, cv2.INTER_NEAREST)
        core_bgr = cv2.remap(bgr, core_x, map_y, cv2.INTER_NEAREST) if bgr is not None else None
        core_value = np.median(core[:, :, 2], axis=1)
        reference_span = max(1, round(7 * scale_y))
        boxes = []
        # 中线正常扫；中线有局部暗化时，再从灯芯两侧补扫偏侧黑点。
        for shift in (0, -.25, .25, -.5, .5, -.75, .75):
            shifted_x = line_x + shift * strip_width
            map_x = (shifted_x[:, None] + radius[:, None] * offsets).astype(np.float32)
            profile = core if shift == 0 else cv2.remap(hsv, map_x, map_y, cv2.INTER_NEAREST)
            if bgr is not None:
                profile_bgr = core_bgr if shift == 0 else cv2.remap(bgr, map_x, map_y, cv2.INTER_NEAREST)
            else:
                profile_bgr = None
            candidates = self._profile_candidates(
                profile, anchors, height, width, scale_x, scale_y, shifted_x, radius, profile_bgr)
            for box in candidates:
                if shift:
                    first, end = box[1], box[1] + box[3]
                    reference = min(core_value[max(0, first-reference_span):first].max(),
                                    core_value[end:end+reference_span].max())
                    dark = np.percentile(core_value[first:end], 25)
                    if dark > 250 or reference-dark < 2:
                        continue
                # 同一纵向暗段的多条扫描结果合成一个点，避免重复入队。
                overlapping = [b for b in boxes if
                               max(box[1]-(b[1]+b[3]), b[1]-(box[1]+box[3]), 0)
                               <= 4*scale_y]
                for previous in overlapping:
                    boxes.remove(previous)
                    left, top = min(box[0], previous[0]), min(box[1], previous[1])
                    right = max(box[0]+box[2], previous[0]+previous[2])
                    bottom = max(box[1]+box[3], previous[1]+previous[3])
                    box = (left, top, right-left, bottom-top)
                boxes.append(box)
        # 只识别前方范围内(近场)的点：y中心 >= report_near_ratio*height 才返回。
        # 远处的点不返回，就不会被队列跟踪、也不会提前报警。
        # 过了这个点，它退出画面后下一帧自然轮到下一个点。
        boxes = [b for b in boxes if b[1] + b[3] / 2.0 >= self.report_near_ratio * height]
        return sorted(boxes, key=lambda box: box[1])

    def _profile_candidates(self, profile, anchors, height, width,
                            scale_x, scale_y, line_x, radius,
                            profile_bgr=None):
        hits = cv2.inRange(profile, (0, 0, 0), self.hsv_max)
        # 每行至少四个中线采样点符合 HSV，容许中间断一行。
        selected = (np.count_nonzero(hits, axis=1) >= 4).astype(np.uint8)
        selected[:anchors[0] + 1] = 0
        selected[anchors[-1]:] = 0
        selected = cv2.morphologyEx(selected[:, None], cv2.MORPH_CLOSE,
                                    np.ones((3, 1), np.uint8)).ravel()
        edges = np.flatnonzero(np.diff(np.r_[0, selected, 0]))
        value = np.median(profile[:, :, 2], axis=1)
        reference_span = max(1, round(7 * scale_y))
        min_length = max(2, round(4 * scale_y))
        max_length = max(min_length, round(55 * scale_y))
        boxes = []
        for first, end in edges.reshape(-1, 2):
            length = int(end - first)
            y = int((first + end - 1) // 2)
            if (not min_length <= length <= max_length
                    or first <= anchors[0] or end >= anchors[-1]
                    or not height * 0.05 <= y <= height * 0.97):
                continue
            before = value[max(0, first - reference_span):first]
            after = value[end:end + reference_span]
            reference = min(before.max(), after.max())
            if reference < 245 or reference - np.percentile(value[first:end], 25) < 6:
                continue
            # 用 R/G 判黑(偏蓝) vs 红(偏暖)：白光下黑点偏蓝灰、红点偏暖。
            # 从 BGR 剖面取暗核颜色，R/G < 阈值判黑；偏暖(红)直接跳过不报。
            if profile_bgr is None:
                continue
            bpix = profile_bgr[first:end].reshape(-1, 3).astype(np.float32)
            if len(bpix) < 6:
                continue
            r = bpix[:, 2]
            g = bpix[:, 1]
            rg = float(np.median(r / np.maximum(g, 1.0)))
            if rg > self.black_rg_max:
                continue
            half_width = round(max(4 * scale_x, 2 * radius[y], 0.55 * length * scale_x / scale_y))
            left = max(0, round(line_x[y]) - half_width)
            right = min(width, round(line_x[y]) + half_width + 1)
            boxes.append((left, int(first), right - left, length))
        return boxes

    def detect(self, frame: np.ndarray, track: StripTrack) -> Optional[tuple[int, int, int, int]]:
        self.new_detection = False
        boxes = self.find_candidates(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), track, bgr=frame) if track.valid else []
        # 优先延续已在跟踪的目标，否则选靠近鱼身的目标。
        candidate = max(boxes, key=lambda box: (
            self.last_box is not None and self._same_target(self.last_box, box),
            box[1] + box[3] / 2), default=None)
        if candidate is None:
            self.seen_frames = 0
            self.missed_frames += 1
            if self.missed_frames > 8:
                self.last_box = None
                self.confirmed = False
            return None

        if self.last_box is None or not self._same_target(self.last_box, candidate):
            self.seen_frames = 0
            self.confirmed = False
        self.last_box = candidate
        self.missed_frames = 0
        self.seen_frames += 1
        if self.seen_frames < self.confirm_frames:
            return None
        self.new_detection = not self.confirmed
        self.confirmed = True
        return candidate


@dataclass
class OilPoint:
    box: tuple[int, int, int, int]
    positions: deque = field(default_factory=lambda: deque(maxlen=OIL_CONFIRM_FRAMES))
    misses: int = 0
    ready: bool = False

    @property
    def status(self) -> str:
        return "CONFIRMED" if self.ready else "UNCERTAIN"

    @property
    def y(self) -> float:
        return self.box[1] + self.box[3] / 2


class OilPointQueue:
    """只按纵向远近关联；队头为最近目标，蜂鸣结束后才释放。"""

    def __init__(self):
        self.points: list[OilPoint] = []
        self.announcing: Optional[OilPoint] = None
        # 完成目标仅保留短期位置，防止同一物体仍在底部时重复入队。
        self.passed: list[OilPoint] = []
        self.completed = 0

    def update(self, boxes, frame_height: int, buzzer) -> None:
        if buzzer.error is not None:
            raise RuntimeError("蜂鸣失败，当前点尚未释放") from buzzer.error
        if self.announcing is not None and buzzer.done.is_set():
            point = self.announcing
            self.points.remove(point)
            point.positions.clear()
            point.ready = False
            self.passed.append(OilPoint(point.box))
            self.announcing = None
            self.completed += 1
            print(f"[漏油点] 蜂鸣完成 flag=1，出队；累计={self.completed}", flush=True)

        boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2, reverse=True)
        tracked = sorted(self.points + self.passed, key=lambda point: point.y, reverse=True)
        pairs = []
        for index, point in enumerate(tracked):
            # 相邻点很近时收紧门限，避免漏帧后把下一点认作已播报点。
            spacing = min((abs(point.y - other.y) for other in tracked if other is not point),
                          default=float("inf"))
            for bi, box in enumerate(boxes):
                distance = abs(point.y - box[1] - box[3] / 2)
                # 比较框之间的纵向间隔，计入近处目标本身的高度。
                # 相邻点的中心间距仍限制关联范围，避免把两点合并。
                gap = max(0, point.box[1] - (box[1] + box[3]),
                          box[1] - (point.box[1] + point.box[3]))
                if gap <= frame_height * 0.12 and distance <= max(12.0, spacing * 0.50):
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
            matched_points.add(index)
            matched_boxes.add(bi)
        for index, point in enumerate(tracked):
            if index not in matched_points:
                point.misses += 1
                point.positions.clear()
        for bi, box in enumerate(boxes):
            if bi not in matched_boxes:
                point = OilPoint(box)
                point.positions.append(point.y / frame_height)
                self.points.append(point)
        self.passed = [p for p in self.passed if p.misses <= OIL_MAX_MISSED_FRAMES]
        self.points = [p for p in self.points if p.misses <= OIL_MAX_MISSED_FRAMES
                       or p.ready or p is self.announcing]
        self.points.sort(key=lambda p: p.y, reverse=True)
        for point in self.points:
            samples = point.positions
            if (point.misses == 0 and point.y / frame_height < OIL_ALERT_LINE_RATIO
                    and point is not self.announcing):
                point.ready = False
            # 连续两帧位于70%线下才确认；漏检会清空历史，单帧跳变不播报。
            if (len(samples) == OIL_CONFIRM_FRAMES
                    and samples[-2] >= OIL_ALERT_LINE_RATIO
                    and samples[-1] >= OIL_ALERT_LINE_RATIO
                    and sum(samples) / len(samples) >= OIL_ALERT_LINE_RATIO):
                if not point.ready:
                    print(f"[漏油点] 越线确认 mean_y={sum(samples) / len(samples):.3f} "
                          f"box={point.box}", flush=True)
                point.ready = True
        if self.announcing is None and self.points and self.points[0].ready:
            if buzzer.beep(3):
                self.announcing = self.points[0]
                print(f"[漏油点] 队头越过 70% 线，开始蜂鸣 box={self.announcing.box}", flush=True)


class InterferenceDetector:
    """灯带之外的深色块候选 = 干扰点。

    和漏油点的区别：漏油点在灯带上（灯芯被遮暗），干扰点在灯带外。
    判据刻意保守（真黑、面积够、不是细长反光条、不和漏油框重叠），
    宁可漏标也不要满屏乱框；阈值可用 --interf-v-max 现场调。
    """

    def __init__(self, min_area: int = 70, v_max: int = 100,
                 max_area_ratio: float = 0.08) -> None:
        self.min_area = min_area
        self.hsv_max = (179, 255, int(v_max))
        self.max_area_ratio = max_area_ratio
        self.inner_v_max = float(v_max) + 5.0   # 块内平均亮度上限：真要够黑
        self.min_contrast = 18.0   # 比周围亮区至少暗这么多，排除暗水面
        self.last_count = 0

    @staticmethod
    def _overlap(first, second, pad: int) -> bool:
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        return not (ax + aw + pad < bx or bx + bw + pad < ax
                    or ay + ah + pad < by or by + bh + pad < ay)

    def find(self, hsv: np.ndarray, track: StripTrack,
             oil_boxes: list[tuple[int, int, int, int]]
             ) -> list[tuple[int, int, int, int]]:
        height, width = hsv.shape[:2]
        dark = cv2.inRange(hsv, (0, 0, 0), self.hsv_max)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if track.valid:
            # 灯带是亮白区，落在灯带里的暗块属于漏油点，这里排除
            dark = cv2.bitwise_and(dark, cv2.bitwise_not(track.mask))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        max_area = self.max_area_ratio * width * height
        # 面积阈值按分辨率折算，320x240 与 640x480 判定一致
        min_area = max(30, int(self.min_area * width * height / (320 * 240)))
        boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 6 or h < 6:
                continue
            if max(w, h) > 6.0 * min(w, h):      # 细长条：水纹/反光
                continue
            # 贴边暗区基本是阴影或画面边缘，不是目标
            if x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2:
                continue
            if area / float(w * h) < 0.55:        # 形状要接近实心块
                continue
            # 块内必须真的黑，且明显比周围暗，排除整片偏暗的水面
            pad = max(6, int(0.6 * max(w, h)))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
            value = hsv[y0:y1, x0:x1, 2].astype(np.int16)
            inner = value[y - y0:y - y0 + h, x - x0:x - x0 + w]
            inner_v = float(inner.mean())
            if inner_v > self.inner_v_max:
                continue
            ring = value.copy()
            ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = -1
            ring_values = ring[ring >= 0]
            if ring_values.size < 20:
                continue
            if float(ring_values.mean()) - inner_v < self.min_contrast:
                continue
            if any(self._overlap((x, y, w, h), box, 8) for box in oil_boxes):
                continue
            boxes.append((x, y, w, h))
        self.last_count = len(boxes)
        return sorted(boxes, key=lambda box: box[1])
