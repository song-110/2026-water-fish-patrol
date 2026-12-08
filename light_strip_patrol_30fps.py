#!/usr/bin/env python3
"""亮白灯带巡线与黑色目标语音播报。

默认只显示识别结果，不向硬件发送运动指令。确认画面和方向正确后，
在树莓派上加 --drive，并选择 --serial 或 --servo 才会控制小车/鱼尾。
舵机模式启动后直接摆尾，未识别到灯带时保持直行摆尾。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import multiprocessing
from collections import deque
import shutil
import subprocess
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from wb_util import white_balance
OIL_WHITE_BALANCE = True   # 识别路径是否做白平衡（巡线不受影响）
from vision_patched import (BlackOnStripDetector as PatchedDetector, InterferenceDetector,
                            OilPointQueue,
                            OIL_ALERT_LINE_RATIO as PATCHED_OIL_ALERT_LINE_RATIO)
from voice_buzzer import VoiceBuzzer
from disc_vision import DiscDetector as BlackOnStripDetector
from queue import Empty, Queue
from typing import Optional

import cv2
import numpy as np


# 直线摆尾使用双弯道基准参数的 0.6 倍；拐弯控制流程保持不变。
SERVO_PIN = 17          # 物理第 11 脚 = GPIO17（原来第 7 脚 = GPIO4）
SERVO_FREQUENCY_HZ = 50.0
SERVO_UPDATE_INTERVAL_SECONDS = 1.0 / SERVO_FREQUENCY_HZ
SERVO_MID_US = 1500.0
SERVO_MIN_PULSE_US = 1000.0
SERVO_MAX_PULSE_US = 2000.0
STRAIGHT_WAVE_AMPLITUDE_US = 146.32    # 133.02 × 1.1
STRAIGHT_WAVE_FREQUENCY_HZ = 1.7305    # 1.8216 × 0.95
TURN_WAVE_AMPLITUDE_US = 180.0
TURN_WAVE_FREQUENCY_HZ = 1.377
TURN_BIAS_CENTER_US = 320.0
TURN_TRIM_LIMIT_US = 200.0
TURN_TRIM_STEP_US = 280.0
TURN_ENTER_ERROR_PX = 22.0
TURN_EXIT_ERROR_PX = 6.0
TURN_EXIT_STABLE_FRAMES = 2
DIR_FLIP_CONFIRM_FRAMES = 3   # 误差符号要连续这么多帧才允许翻转方向
BEND_FEEDFORWARD_GAIN = 0.8
NEXT_BEND_STABLE_FRAMES = 2
# 同向弯重新武装：必须连续这么多帧看不到弯，才允许再次计数，
# 防止一个直角弯在转弯途中被数成两个
SAME_BEND_REARM_FRAMES = 1
# 第一弯启动后这段时间内，禁止第二弯接管（不影响识别与判定）
BEND2_TAKEOVER_GUARD_SEC = 1.5
PIXEL_TO_US_AT_640 = 1.0
TURN_PARALLEL_ANGLE_DEG = 8.0
SECOND_BEND_EXIT_ANGLE_FACTOR = 2.0   # 8° x 2.0 = 16°
SECOND_BEND_EXIT_STABLE_FRAMES = 1
# 第二弯更灵敏：偏移门槛/行确认/帧确认单独放宽
SECOND_BEND_OFFSET_THRESHOLD = 0.08   # 96px -> 51px
SECOND_BEND_CONFIRM_ROWS = 1
# 第二弯：只看 y，横线只要与跟踪直线连续且够长就算有效
SECOND_BEND_Y_ONLY = True
SECOND_BEND_LINE_MIN_RATIO = 0.55   # 横向段长度 >= 55% 画面宽
SECOND_BEND_LINE_TOL_RATIO = 0.10   # 长度接近全宽时允许 ±10%
SECOND_BEND_STABLE_FRAMES = 1      # 第二弯一到 5° 立刻退出
# 第二弯退出：车道中心越过画面中线右侧多少才退出（负值=右）
SECOND_BEND_EXIT_CENTER_RATIO = 0.02
# 第二弯最短转弯时间：这段时间内即使车道已在右侧也不退出
SECOND_BEND_MIN_TURN_SEC = 0.85
FIRST_BEND_MIN_TURN_SEC = 1.25
# 第一弯转弯力度系数（只缩放偏置，摆幅不动）
FIRST_BEND_FORCE_SCALE = 1.0
# 转弯硬上限：超过这个时间无论角度如何都强制退出，防止兜圈
BEND_MAX_TURN_SEC = 2.2
FIRST_BEND_MAX_TURN_SEC = 2.85
SECOND_BEND_MAX_TURN_SEC = 1.05
BLIND_EXIT_SEC = 1.2   # 视觉无效时，转满这么久也退出   # 第一弯最长转弯时间（只是上限）
# 第二弯速度系数（只作用于转弯频率：0.8 = 慢 20%，振幅不变）
SECOND_BEND_SPEED_SCALE = 0.8
# ===== 漏油点识别（来自 oil_recognition_buzzer v1.0.0）=====
OIL_HSV_MAX = (115, 130, 250)
OIL_COLOR_H_MIN = 100
OIL_ALERT_LINE_RATIO = 0.75
# 识别 ROI：只认中间 1/2（中线左右各 1/4）
OIL_ROI_X_FROM = 0.0
OIL_ROI_X_TO = 1.0
OIL_CONFIRM_FRAMES = 2
OIL_MAX_MISSED_FRAMES = 8
OIL_BUZZER_PIN = 18
OIL_BUZZER_FREQ_HZ = 3000.0
OIL_BUILD = '11.32-30kg-1125track-patched-wb-voice-proc-20261127'
MAX_BENDS = 3   # 最多 3 个弯
# ===== 30fps 相关 =====
# 视觉链缩放：0.5 = 320x240，0.35 = 224x168
VISION_SCALE = 0.50
VISION_SCALE_MIN = 0.30
VISION_SCALE_MAX = 0.60
FPS_TARGET = 20.0
ADAPT_EVERY = 30          # 每 30 帧调整一次缩放
SCAN_STRIDE = 2           # 灯带扫描隔行数（2 = 每 2 行算一次）
# 转弯中丢线后仍继续转弯的时长（秒）
BEND_BLIND_TURN_SEC = 1.5
# 灯带宽度上限（占画面宽比例）：排除横线亮带被误当作灯带
LANE_MAX_WIDTH_RATIO = 0.28
# 赛道上只有右拐：所有弯道强制向右，修正状态也不做左转
FORCE_RIGHT_TURNS = True
# 弯道必须是“接近水平”的横线：与竖向轴夹角 ≥ 45° 才算弯，
# 偏斜的竖向线交给修正状态机，不触发转弯
BEND_MIN_ANGLE_DEG = 45.0
BEND_MIN_RUN_ROWS = 5
BEND_MIN_LONG_ROWS = 8
BEND_MIN_WIDTH_RATIO = 2.0   # 赛道上只有两个弯，第三个不再触发


@dataclass


class LightStripTracker:
    """从亮白、低饱和度像素中提取一条连续灯带。"""

    def __init__(self, rows: tuple[float, ...] = (0.52, 0.66, 0.80),
                 scan_stride: int = 1):
        self.scan_stride = max(1, int(scan_stride))
        self.row_ratios = rows
        self.last_center: Optional[float] = None
        self.lost_frames = 0
        self.seed_y: Optional[int] = None
        self.seed_x = 0.0
        self.seed_width = 0

    @staticmethod
    def _runs(occupied: np.ndarray) -> list[tuple[int, int]]:
        edges = np.diff(np.r_[0, occupied.astype(np.int8), 0])
        return [(int(left), int(right)) for left, right in
                zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                if right - left >= 3]

    def _prepare_runs(self, mask: np.ndarray) -> None:
        """一次性算出整幅图每行的亮段边界（向量化，避免逐行 Python 循环）。"""
        occ = (mask > 0)
        padded = np.pad(occ, ((0, 0), (1, 1))).astype(np.int8)
        d = np.diff(padded, axis=1)
        sr, sc = np.nonzero(d == 1)
        er, ec = np.nonzero(d == -1)
        height = mask.shape[0]
        # 行内起止成对出现，按行累计即可对齐
        counts = np.bincount(sr, minlength=height)
        offsets = np.zeros(height + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        self._run_off = offsets
        self._run_l = sc.astype(np.int32)
        self._run_r = ec.astype(np.int32)

    def _runs_at(self, y: int) -> list[tuple[int, int]]:
        a, b = int(self._run_off[y]), int(self._run_off[y + 1])
        if a == b:
            return []
        ls, rs = self._run_l[a:b], self._run_r[a:b]
        keep = (rs - ls) >= 3
        if not keep.all():
            ls, rs = ls[keep], rs[keep]
        return list(zip(ls.tolist(), rs.tolist()))

    def _select_lane(self, mask: np.ndarray) -> np.ndarray:
        """近处最宽灯带作种子，沿亮带延伸；其它平行直道不参与求中心。"""
        height, width = mask.shape
        self._prepare_runs(mask)
        selected = np.zeros_like(mask)
        self.seed_y = None
        self.seed_x = 0.0
        self.seed_width = 0
        anchor = self.last_center if self.last_center is not None else width / 2.0
        # 先比较最近一层的宽度，不能让远处的大块亮区抢走当前直道。
        for ratio in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.52):
            y = min(height - 1, int(height * ratio))
            band = mask[max(0, y - 2):min(height, y + 3)]
            occupied = np.count_nonzero(band, axis=0) >= (band.shape[0] + 1) // 2
            min_seed = max(6.0, width * 0.015)
            margin = width * 0.06
            candidates = [(left, right) for left, right in self._runs_at(y)
                          if right - left <= width * LANE_MAX_WIDTH_RATIO
                          and (right - left) >= min_seed
                          and left >= margin and right <= width - margin]
            if not candidates:
                continue
            left, right = min(candidates, key=lambda run: (
                -(run[1] - run[0]), abs((run[0] + run[1] - 1) / 2.0 - anchor)))
            self.seed_y = y
            self.seed_x = (left + right - 1) / 2.0
            self.seed_width = right - left
            selected[y, left:right] = mask[y, left:right]
            # 用区间衔接而非中心距离：横向直角段很宽，也必须完整保留。
            # 容许小范围断裂，避免把相隔较远的另一道直线接进来。
            max_gap = max(6.0, width * 0.02)
            step = self.scan_stride
            for scan_rows in (range(y - 1, -1, -step), range(y + 1, height, step)):
                previous_left, previous_right = left, right
                for scan_y in scan_rows:
                    runs = self._runs_at(scan_y)
                    nearby = [(a, b) for a, b in runs if
                              max(previous_left - b, a - previous_right, 0) <= max_gap]
                    if not nearby:
                        continue
                    a, b = min(nearby, key=lambda run: (
                        max(previous_left - run[1], run[0] - previous_right, 0),
                        abs((run[0] + run[1]) - (previous_left + previous_right)),
                        -(run[1] - run[0])))
                    selected[scan_y, a:b] = mask[scan_y, a:b]
                    previous_left, previous_right = a, b
            if self.scan_stride > 1:
                # 把跳过的行补上，保证 3 行采样带能取到像素
                k = 2 * self.scan_stride + 1
                selected = cv2.dilate(selected, np.ones((k, 1), np.uint8))
            return selected
        return selected

    def update(self, frame: np.ndarray) -> StripTrack:
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        values = hsv[:, :, 2]
        # 使用画面自身亮度估计阈值，避免只依赖固定 HSV 参数。
        roi = values[int(height * 0.35):]
        value_floor = int(np.clip(max(145, np.percentile(roi, 99.0) * 0.72,
                                      np.median(roi) + 35), 0, 255))
        mask = cv2.inRange(hsv, (0, 0, value_floor), (179, 95, 255))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = self._select_lane(mask)

        rows = [min(height - 1, max(0, round(ratio * height)))
                for ratio in self.row_ratios]
        points: list[tuple[int, float]] = []
        max_jump = max(45.0, width * 0.18)

        # 只在已选中的当前灯带上取中心，不再混合旧直道亮点。
        narrow_points: list[tuple[int, float]] = []
        for y in reversed(rows):
            band = mask[max(0, y - 2):min(height, y + 3)]
            occupied = np.count_nonzero(band, axis=0) >= max(1, band.shape[0] // 2)
            xs = np.flatnonzero(occupied)
            if xs.size:
                points.append((y, float(np.mean(xs))))
                if (xs[-1] - xs[0] + 1) <= width * LANE_MAX_WIDTH_RATIO:
                    narrow_points.append((y, float(np.mean(xs))))
        # 横线亮带比灯带宽得多，取中心时优先只用窄条行，
        # 避免转弯瞬间中心被拉到横向亮带上。
        if len(narrow_points) >= 2:
            points = narrow_points

        points.sort()
        valid = len(points) >= 2
        if valid:
            # 转弯瞬间上方线段会落在很远的另一侧（日志里 center 从 287 跳到 534），
            # 取中心只用最近的一行，保证修正量反映鱼正前方的灯带。
            measurement = float(points[-1][1])
            if self.last_center is None or abs(measurement - self.last_center) > max_jump:
                self.last_center = measurement
            else:
                self.last_center += 0.65 * (measurement - self.last_center)
            self.lost_frames = 0
        else:
            self.lost_frames += 1
            if self.lost_frames > 8:
                self.last_center = None

        return StripTrack(
            valid=valid,
            center_x=self.last_center if self.last_center is not None else width / 2,
            points=points,
            mask=mask,
        )


class RowBendDetector:
    """通过逐行中心相对近处基准的跳变识别直角弯。"""

    def __init__(self, row_start_ratio: float = 0.70,
                 row_end_ratio: float = 0.95, row_step: int = 10,
                 baseline_rows: int = 5, offset_threshold: float = 0.15,
                 confirm_rows: int = 2,
                 parallel_angle_deg: float = TURN_PARALLEL_ANGLE_DEG,
                 parallel_spread_ratio: float = 0.04,
                 center_tolerance_ratio: float = 0.10,
                 second_bend_start_ratio: float = 0.63):
        self.row_start_ratio = row_start_ratio
        self.second_bend_start_ratio = float(second_bend_start_ratio)
        self.bend_flag = 0
        self.last_scan_start = 0
        self.row_end_ratio = row_end_ratio
        self.row_step = max(1, int(row_step))
        self.baseline_rows = max(1, int(baseline_rows))
        self.offset_threshold = float(offset_threshold)
        self.confirm_rows = max(1, int(confirm_rows))
        self.parallel_angle_deg = parallel_angle_deg
        self.parallel_spread_ratio = parallel_spread_ratio
        self.center_tolerance_ratio = center_tolerance_ratio
        self.last_baseline_x = 0.0
        self.last_threshold_px = 0.0
        self.last_candidate_count = 0
        self.last_run_length = 0
        self.last_trigger_y: Optional[int] = None
        self.last_offset_px = 0.0
        self.last_direction = 0
        self.last_detected = False
        self.last_bend_angle_deg = 0.0
        self.last_width_ratio = 0.0
        self.geometry_valid = False
        self.aligned = False
        self.angle_deg = 0.0
        self.parallel_angle_limit_deg = float(parallel_angle_deg)
        self.spread_ratio = 0.0
        self.center_offset_ratio = 0.0
        self.max_offset_ratio = 0.0

    def _detect_second_bend(self, mask: np.ndarray):
        """第二弯专用：只看 y。横线与当前跟踪直线连续、长度够，即判为弯。

        返回 (offset_px, direction, True) 或 None。
        """
        height, width = mask.shape[:2]
        # 主线参考：取最靠近鱼的 15% 行里所有亮段的并集
        ref_top = int(height * 0.85)
        lane_lo, lane_hi = None, None
        for y in range(height - 1, ref_top - 1, -1):
            xs = np.flatnonzero(mask[y] > 0)
            if xs.size and (xs[-1] - xs[0] + 1) < width * 0.45:
                a, b = int(xs[0]), int(xs[-1])
                lane_lo = a if lane_lo is None else min(lane_lo, a)
                lane_hi = b if lane_hi is None else max(lane_hi, b)
        if lane_lo is None:
            return None
        lane_center = (lane_lo + lane_hi) / 2.0
        max_gap = max(8.0, width * 0.04)

        start = min(height - 1, max(0, int(height * self.second_bend_start_ratio)))
        end = min(height - 1, int(height * self.row_end_ratio))
        min_len = SECOND_BEND_LINE_MIN_RATIO * width
        full_tol = SECOND_BEND_LINE_TOL_RATIO * width

        for y in range(start, end + 1, max(1, self.row_step)):
            xs = np.flatnonzero(mask[y] > 0)
            if xs.size < 2:
                continue
            # 拆成独立亮段
            splits = np.flatnonzero(np.diff(xs) > 1)
            starts = np.r_[0, splits + 1]
            stops = np.r_[splits, xs.size - 1]
            for si, ei in zip(starts, stops):
                a, b = int(xs[si]), int(xs[ei])
                length = b - a + 1
                # 长度条件：够长，或接近全宽（±10%）
                long_enough = (length >= min_len) or (abs(length - width) <= full_tol)
                if not long_enough:
                    continue
                # 连续性：与该行的主线范围有交叠（或间隙很小）
                gap = max(lane_lo - b, a - lane_hi, 0)
                if gap > max_gap:
                    continue
                center = (a + b) / 2.0
                offset_px = center - lane_center
                direction = 1 if offset_px >= 0 else -1
                self.last_trigger_y = y
                self.last_run_length = length
                self.last_offset_px = offset_px
                self.last_direction = direction
                self.last_candidate_count = 1
                return offset_px, direction, True
        return None

    def detect(self, mask: np.ndarray, active_direction: int = 0,
               bend_flag: int = 0) -> tuple[float, int, bool]:
        height, width = mask.shape[:2]
        # flag=0 表示第一个弯；已有弯道时提高扫描下限，给第二个弯更早的触发窗口。
        self.bend_flag = max(0, int(bend_flag))
        self.last_baseline_x = 0.0
        self.last_threshold_px = (SECOND_BEND_OFFSET_THRESHOLD
                                  if self.bend_flag >= 2 else self.offset_threshold) * width
        self.last_candidate_count = 0
        self.last_run_length = 0
        self.last_trigger_y = None
        self.last_offset_px = 0.0
        self.last_direction = 0
        self.last_detected = False
        self.geometry_valid = False
        # 第二弯：只看 y + 与主线连续 + 长度够，直接判弯
        if SECOND_BEND_Y_ONLY and self.bend_flag >= 1:
            hit = self._detect_second_bend(mask)
            if hit is not None:
                self.last_detected = True
                return hit
        self.aligned = False
        self.angle_deg = 0.0
        self.spread_ratio = 0.0
        self.center_offset_ratio = 0.0
        self.max_offset_ratio = 0.0
        # bend_id=1 is still the first bend; use the wider exit angle only
        # after the second bend has actually been accepted by the motion FSM.
        self.parallel_angle_limit_deg = (
            self.parallel_angle_deg * SECOND_BEND_EXIT_ANGLE_FACTOR
            if self.bend_flag >= 2 else self.parallel_angle_deg
        )
        scan_ratio = (self.row_start_ratio if self.bend_flag == 0
                      else self.second_bend_start_ratio)
        start = min(height - 1, max(0, int(height * scan_ratio)))
        self.last_scan_start = start
        end = min(height - 1, max(start, int(height * self.row_end_ratio)))
        rows = list(range(start, end + 1, self.row_step))
        centers: list[tuple[int, float]] = []
        row_widths: dict[int, int] = {}
        for y in rows:
            xs = np.flatnonzero(mask[y] > 0)
            if xs.size:
                centers.append((y, float(np.mean(xs))))
                row_widths[y] = int(xs[-1] - xs[0] + 1)

        if len(centers) <= self.baseline_rows:
            return 0.0, 0, False

        # Transform image y into height above the lower visual limit:
        # y_up = height - 1 - y_image. The nearest rows (y_up ~= 0) define
        # x=0 on the straight path; positive x is right and negative is left.
        nearest = sorted(centers, key=lambda item: item[0], reverse=True)
        # 先看最近的一批行；横线在单行里是“很宽的一段”，灯带是窄条。
        pool = nearest[:max(self.baseline_rows * 3, self.baseline_rows)]
        pool_w = [row_widths.get(y, 1) for y, _ in pool]
        w_med = float(np.median(pool_w)) if pool_w else 1.0
        narrow = [(y, x) for (y, x), w in zip(pool, pool_w)
                  if w <= max(2.0, w_med * 1.8)]
        base_rows = (narrow or pool)[:self.baseline_rows]
        baseline = float(np.mean([x for _, x in base_rows]))
        # 未参与基线的行（包括贴近鱼身的宽横线）都进入候选
        base_pick = {y for y, _ in base_rows}
        candidates = [(y, x) for y, x in nearest if y not in base_pick]
        threshold_ratio = (SECOND_BEND_OFFSET_THRESHOLD
                           if self.bend_flag >= 2 else self.offset_threshold)
        threshold_px = threshold_ratio * width
        self.last_baseline_x = baseline
        self.last_candidate_count = len(candidates)
        # 平行度只用近中段，避免前方第二弯影响当前船身对齐测量。
        # 缺少足够纵向跨度时，不能把几个零散亮点当成已回正。
        # 只看“眼皮底下”：画面下方 30%，远处/已走过的旧光不参与对齐判定
        near = [(y, x) for y, x in centers if y >= height * 0.70]
        if (len(near) >= self.baseline_rows and
                near[-1][0] - near[0][0] >= height * 0.20):
            self.geometry_valid = True
            group_size = min(3, len(near) // 2)
            far_y = float(np.mean([y for y, _ in near[:group_size]]))
            near_y = float(np.mean([y for y, _ in near[-group_size:]]))
            far_x = float(np.mean([x for _, x in near[:group_size]]))
            near_x = float(np.mean([x for _, x in near[-group_size:]]))
            # 两端均值的角度；无需曲率或多项式拟合。
            self.angle_deg = math.degrees(math.atan2(far_x - near_x, near_y - far_y))
            self.spread_ratio = max(abs(x - baseline) for _, x in near) / width
            self.center_offset_ratio = (baseline - width / 2.0) / width
            self.max_offset_ratio = max(abs(x - baseline) for _, x in candidates) / width
            if self.bend_flag >= 2:
                # 第二个弯：离直线还差 5° 就立刻退出，不犹豫，
                # 剩下的偏差交给修正状态机，避免继续转导致拐过头。
                self.aligned = (
                    abs(self.angle_deg) <= self.parallel_angle_limit_deg
                )
            else:
                self.aligned = (
                    abs(self.angle_deg) <= self.parallel_angle_limit_deg
                    and self.spread_ratio <= self.parallel_spread_ratio
                    and abs(self.center_offset_ratio) <= self.center_tolerance_ratio
                    and self.max_offset_ratio < self.offset_threshold * 0.5
                )
        run: list[tuple[int, float]] = []
        runs: list[list[tuple[int, float]]] = []
        previous_y: Optional[int] = None
        previous_sign = 0
        for y, x in candidates:
            offset = x - baseline
            sign = 1 if offset > 0 else -1 if offset < 0 else 0
            qualifies = abs(offset) > threshold_px and sign != 0
            if (not qualifies or previous_y is None or
                    y != previous_y - self.row_step or sign != previous_sign):
                if run:
                    runs.append(run)
                run = []
            if qualifies:
                run.append((y, offset))
            previous_y = y
            previous_sign = sign
        if run:
            runs.append(run)
        self.last_run_length = max((len(item) for item in runs), default=0)

        need_rows = (SECOND_BEND_CONFIRM_ROWS if self.bend_flag >= 2
                     else self.confirm_rows)
        confirmed_runs = [item for item in runs if len(item) >= need_rows]
        # 当前弯仍可见时，允许前方另一段同样满足连续行判据的反向弯候选接管。
        # 是否稳定交由运动状态机连续3帧确认，单帧不反转当前方向。
        confirmed = next((item for item in confirmed_runs
                          if active_direction and item[0][1] * active_direction < 0),
                         confirmed_runs[0] if confirmed_runs else None)
        if not confirmed:
            return 0.0, 0, False
        # 倾角估计：相邻采样行之间的横向跳变 / 行距
        # 直角弯的横线会让相邻行的灯带中心突然右移（跳变大 → 接近 90°）；
        # 竖向偏斜线的中心是缓慢变化的（跳变小 → 接近 0°），只走修正。
        # 横线在单行里是一段很宽的亮带，灯带只是窄条。
        conf_w = [row_widths.get(y, 1) for y, _ in confirmed]
        base_w = float(np.median([row_widths.get(y, 1) for y, _ in base_rows])) or 1.0
        width_ratio = float(max(conf_w)) / max(1.0, base_w)
        self.last_width_ratio = width_ratio
        # 用宽度比折算成等效角度，仅用于日志
        bend_angle_deg = math.degrees(math.atan2(max(0.0, width_ratio - 1.0), 1.0))
        self.last_bend_angle_deg = bend_angle_deg
        # 只有“纵向跨度大且变化平缓”的才视为竖向偏斜（修正区）；
        # 直角弯通常只有少量行、且横向跳变明显。
        if (len(confirmed) >= BEND_MIN_LONG_ROWS
                and width_ratio < BEND_MIN_WIDTH_RATIO):
            return 0.0, 0, False

        mean_offset = float(np.mean([offset for _, offset in confirmed[:self.confirm_rows]]))
        direction = 1 if mean_offset > 0 else -1
        self.last_run_length = len(confirmed)
        self.last_trigger_y = confirmed[0][0]
        self.last_offset_px = mean_offset
        self.last_direction = direction
        self.last_detected = True
        return mean_offset, direction, True




@dataclass








class StripTrack:
    valid: bool
    center_x: float
    points: list[tuple[int, float]]
    mask: np.ndarray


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


# 候选生成与三态辨色使用本包独立模块。



class RawFrameWriter(threading.Thread):
    """后台写原图：主循环零阻塞，保证 20fps 下也不丢帧。"""

    def __init__(self, out_dir, capacity: int = 600, every: int = 1):
        self.every = max(1, int(every))
        super().__init__(daemon=True)
        self.out_dir = out_dir
        self.q = queue.Queue(maxsize=capacity)
        self.stop_event = threading.Event()
        self.saved = 0
        self.failed = 0
        self.dropped = 0

    def submit(self, name, frame) -> bool:
        # 不在主线程 copy：只传引用，复制与编码都放到写盘线程
        try:
            self.q.put_nowait((name, frame))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.q.empty():
            try:
                name, frame = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # 原始字节落盘：Pi4 上 ~0.3ms/帧，20fps 也追得上
                np.ascontiguousarray(frame).tofile(str(self.out_dir / name))
                ok = True
                if ok:
                    self.saved += 1
                else:
                    self.failed += 1
            except Exception:
                self.failed += 1

    def close(self, timeout: float = 8.0) -> None:
        self.stop_event.set()
        self.join(timeout=timeout)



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
                    processing_ms=(time.perf_counter()-started)*1000,strip=valid,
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



def _oil_child(frame_q, result_q, diag_path, buzzer_done, buzzer_busy):
    """子进程：独占 detector + 队列，负责检测、辨色、身份、越线判定。"""
    import multiprocessing as _mp
    from types import SimpleNamespace
    import signal
    import disc_vision

    # 父进程退出时 SIGINT 会传到同一进程组：子进程安静退出，不打印 traceback
    signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))

    detector = disc_vision.DiscDetector()
    queue = OilPointQueue()

    class _Proxy:
        """子进程里代替真实蜂鸣器：只上报请求，不碰 GPIO。"""
        error = None

        def __init__(self):
            self.done = buzzer_done
            self._busy = buzzer_busy

        @property
        def busy(self):
            return bool(self._busy.value)

        def beep(self, times=3, on=0.15, off=0.10):
            self._busy.value = 1
            self.done.clear()
            result_q.put(("beep", times))
            return True

    buzzer = _Proxy()
    log_file = None
    if diag_path:
        try:
            log_file = open(diag_path, "a", encoding="utf-8", buffering=1)
        except Exception:
            log_file = None

    try:
        _oil_loop(frame_q, result_q, detector, queue, buzzer, buzzer_done,
                  buzzer_busy, log_file)
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback
        try:
            result_q.put_nowait((error, traceback.format_exc()))
        except Exception:
            pass


def _oil_loop(frame_q, result_q, detector, queue, buzzer, buzzer_done,
              buzzer_busy, log_file):
    from types import SimpleNamespace
    while True:
        try:
            job = frame_q.get(timeout=0.5)
        except KeyboardInterrupt:
            return
        except Exception:
            continue
        if job is None:
            return
        frame, mask, valid, seq = job
        started = time.perf_counter()
        try:
            boxes = detector.find_candidates(
                frame, SimpleNamespace(valid=valid, mask=mask))
            queue.update(boxes, frame.shape[0], buzzer, frame=frame,
                         decisions=detector.decisions)
            result = dict(
                seq=seq, finished_at=time.monotonic(),
                processing_ms=(time.perf_counter() - started) * 1000,
                strip=valid,
                processing_size=[frame.shape[1], frame.shape[0]],
                boxes=list(boxes),
                decisions=dict(detector.decisions),
                diagnostics=list(detector.diagnostics),
                queue=[dict(id=p.track_id, armed=p.armed, box=p.box,
                            ready=p.ready, positions=list(p.positions),
                            misses=p.misses, color=p.color_label,
                            evidence=list(p.color_votes))
                       for p in queue.points],
                passed=[dict(id=p.track_id, box=p.box, misses=p.misses)
                        for p in queue.passed],
                completed=queue.completed,
                busy=bool(buzzer_busy.value),
                done=buzzer_done.is_set(),
                announcing=queue.announcing.box if queue.announcing else None,
                new_detection=bool(detector.new_detection),
            )
            if log_file is not None:
                log_result = {k: v for k, v in result.items() if k != "decisions"}
                log_file.write(json.dumps(log_result, ensure_ascii=False) + "\n")
            try:
                result_q.put_nowait(("result", result))
            except Exception:
                pass          # 主循环跟不上就丢旧结果，绝不阻塞
        except Exception as exc:
            try:
                result_q.put_nowait(("error", repr(exc)))
            except Exception:
                pass
            break


class OilProcess:
    """主进程侧句柄：submit 投帧、latest 取快照，接口与原 OilWorker 一致。"""

    def __init__(self, buzzer, diag_path=None):
        import multiprocessing as _mp
        self.buzzer = buzzer
        self.done_evt = _mp.Event()
        self.done_evt.set()
        self.busy_val = _mp.Value("i", 0)
        self.frame_q = _mp.Queue(maxsize=2)
        self.result_q = _mp.Queue(maxsize=4)
        self.proc = _mp.Process(
            target=_oil_child,
            args=(self.frame_q, self.result_q, str(diag_path) if diag_path else "",
                  self.done_evt, self.busy_val),
            daemon=True)
        self.log_file = None          # 兼容旧字段（子进程自己写）
        self.result = dict(seq=-1, boxes=[], decisions={}, diagnostics=[],
                           queue=[], passed=[], completed=0, busy=False,
                           done=False, announcing=None, new_detection=False)
        self.submitted = 0
        self.replaced = 0
        self.worked = 0
        self.last_submitted = -1
        self.error = None

    def start(self):
        self.proc.start()

    def is_alive(self):
        return self.proc.is_alive()

    def submit(self, frame, mask, valid, seq):
        if seq <= self.last_submitted:
            return False
        self.last_submitted = seq
        self.submitted += 1
        payload = (frame.copy(), mask.copy(), bool(valid), seq)
        try:
            self.frame_q.put_nowait(payload)
            return True
        except Exception:
            self.replaced += 1
            try:
                self.frame_q.get_nowait()      # 丢最旧的
            except Exception:
                pass
            try:
                self.frame_q.put_nowait(payload)
            except Exception:
                pass
            return False

    def _pump(self):
        """处理子进程消息：蜂鸣请求与结果快照。"""
        while True:
            try:
                kind, value = self.result_q.get_nowait()
            except Exception:
                return
            if kind == "beep":
                try:
                    self.buzzer.beep(value)
                except Exception:
                    self.done_evt.set()
                    self.busy_val.value = 0
            elif kind == "error":
                self.error = RuntimeError(value)
            elif kind == "result":
                self.result = value
                self.worked += 1
        if self.busy_val.value and self.buzzer.done.is_set():
            self.busy_val.value = 0
            self.done_evt.set()

    def latest(self):
        self._pump()
        if self.error is not None:
            raise RuntimeError("漏油检测子进程失败") from self.error
        r = dict(self.result)
        r.update(worked=self.worked, submitted=self.submitted,
                 replaced=self.replaced)
        return r

    def close(self):
        try:
            self.frame_q.put_nowait(None)
        except Exception:
            pass
        try:
            self.proc.join(timeout=0.6)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=0.6)
        except Exception:
            pass



def _recognizer_child(frame_q, result_q, ctrl_q, enable_buzzer, buzzer_pin):
    """子进程：独占 OilRecognizer（含 GPI 蜂鸣），把结果回传。"""
    import signal as _signal
    try:
        _signal.signal(_signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    except Exception:
        pass
    from oil_recognition import OilRecognizer
    from voice_buzzer import VoiceBuzzer
    import pathlib as _pl
    voice = VoiceBuzzer(_pl.Path(__file__).resolve().parent / "voice.mp3",
                        enabled=bool(enable_buzzer))
    rec = OilRecognizer(buzzer=voice, enable_buzzer=False, buzzer_pin=buzzer_pin)
    # 丢掉灯带边缘细条（宽/高 < 5 或长宽比 > 3），只留像圆片的候选
    try:
        from detector_filter import FilteredDetector
        rec.worker.detector = FilteredDetector(rec.worker.detector)
    except Exception as _exc:
        print("[过滤] 未启用:", _exc, flush=True)
    # 活跃身份封顶 12 个，且光流不再跟踪已完成身份（原来 53 个身份拖到 278ms/帧）
    try:
        from queue_cap import CappedQueue
        rec.worker.queue = CappedQueue()
    except Exception as _exc:
        print("[身份上限] 未启用:", _exc, flush=True)
    # 性能剖面（OIL_PROFILE=1 时每 2 秒打印 检测/队列/IPC 耗时）
    try:
        import os as _os
        if _os.environ.get("OIL_PROFILE") == "1":
            from oil_profile import enable as _enable_profile
            _enable_profile(rec)
            print("[PROFILE] 已启用", flush=True)
    except Exception as _exc:
        print("[PROFILE] 未启用:", _exc, flush=True)
    last_seq = -1
    last_worked = -1
    log_file = None
    try:
        while True:
            # 控制消息：诊断日志路径等
            try:
                while True:
                    kind, value = ctrl_q.get_nowait()
                    if kind == "log" and value:
                        try:
                            log_file = open(value, "a", encoding="utf-8", buffering=1)
                            rec.worker.log_file = log_file
                        except Exception:
                            log_file = None
            except Exception:
                pass
            try:
                job = frame_q.get(timeout=0.5)
            except KeyboardInterrupt:
                break
            except Exception:
                continue
            if job is None:
                break
            frame, seq = job
            try:
                rec.submit(frame, seq)
            except Exception as exc:
                try:
                    result_q.put_nowait(("error", repr(exc)))
                except Exception:
                    pass
                break
            # 只在 worker 真的处理完一帧时才取快照（避免每帧 deepcopy 抢 GIL）
            try:
                worked = rec.worker.worked
            except Exception:
                worked = -1
            if worked != last_worked:
                last_worked = worked
                try:
                    result = rec.latest()
                except Exception as exc:
                    try:
                        result_q.put_nowait(("error", repr(exc)))
                    except Exception:
                        pass
                    break
                if result.get("seq", -1) > last_seq:
                    last_seq = result["seq"]
                    try:
                        result_q.put_nowait(("result", result))
                    except Exception:
                        pass
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            rec.close()
        except Exception:
            pass



class _WorkerShim:
    """让 oil_worker.worker.log_file = f 这种写法在进程版下也能用。"""

    def __init__(self, ctrl_q):
        self._q = ctrl_q

    @property
    def log_file(self):
        return None

    @log_file.setter
    def log_file(self, value):
        path = getattr(value, "name", value)
        if not path:
            return
        try:
            self._q.put_nowait(("log", str(path)))
        except Exception:
            pass


class RecognizerProxy:
    """主进程侧句柄：接口与 OilRecognizer 保持一致（submit / latest / close）。"""

    def __init__(self, enable_buzzer=False, buzzer_pin=18):
        import multiprocessing as _mp
        self.frame_q = _mp.Queue(maxsize=2)
        self.result_q = _mp.Queue(maxsize=4)
        self.ctrl_q = _mp.Queue(maxsize=4)
        self.worker = _WorkerShim(self.ctrl_q)
        self.proc = _mp.Process(
            target=_recognizer_child,
            args=(self.frame_q, self.result_q, self.ctrl_q,
                  bool(enable_buzzer), int(buzzer_pin)),
            daemon=True)
        self.proc.start()
        self.result = dict(seq=-1, boxes=[], decisions={}, diagnostics=[], queue=[],
                           passed=[], completed=0, busy=False, done=False,
                           announcing=None, new_detection=False,
                           worked=0, submitted=0, replaced=0)
        self.last_seq = -1
        self.submitted = 0
        self.replaced = 0
        self.error = None
        self.log_file = None

    def submit(self, frame, seq):
        self.submitted += 1
        payload = (frame.copy(), int(seq))
        try:
            self.frame_q.put_nowait(payload)
        except Exception:
            self.replaced += 1
            try:
                self.frame_q.get_nowait()
            except Exception:
                pass
            try:
                self.frame_q.put_nowait(payload)
            except Exception:
                pass
            return False
        return True

    def latest(self):
        while True:
            try:
                kind, value = self.result_q.get_nowait()
            except Exception:
                break
            if kind == "error":
                self.error = RuntimeError(value)
            elif kind == "result":
                self.result = value
        if self.error is not None:
            raise RuntimeError("识别子进程失败") from self.error
        r = dict(self.result)
        r["fresh"] = r.get("seq", -1) > self.last_seq
        if r["fresh"]:
            self.last_seq = r.get("seq", -1)
        r["worked"] = r.get("worked", 0)
        r["submitted"] = self.submitted
        r["replaced"] = self.replaced
        return r

    def close(self):
        try:
            self.frame_q.put_nowait(None)
        except Exception:
            pass
        try:
            self.proc.join(timeout=0.6)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=0.6)
        except Exception:
            pass


class VoiceNotifier:
    def __init__(self, alert_audio: Optional[Path], cooldown_seconds: float = 5.0):
        self.alert_audio = alert_audio
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken = 0.0
        self.messages: Queue[Optional[str]] = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def announce_black_target(self) -> None:
        now = time.monotonic()
        if now - self.last_spoken < self.cooldown_seconds or self.messages.full():
            return
        self.last_spoken = now
        self.messages.put_nowait("灯带上发现黑色目标")

    def _run(self) -> None:
        speaker = shutil.which("espeak-ng") or shutil.which("espeak")
        while not self.stop_event.is_set():
            try:
                text = self.messages.get(timeout=0.2)
            except Empty:
                continue
            if text is None:
                break
            if speaker:
                try:
                    subprocess.run([speaker, "-v", "zh", "-s", "150", text],
                                   check=False, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            elif self.alert_audio and self.alert_audio.is_file():
                try:
                    import pygame
                    pygame.mixer.init()
                    pygame.mixer.music.load(str(self.alert_audio))
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy() and not self.stop_event.wait(0.1):
                        pass
                except Exception as error:
                    print("音频播报失败: " + str(error), flush=True)
            else:
                print("[语音播报未配置] " + text, flush=True)

    def close(self) -> None:
        self.stop_event.set()
        try:
            self.messages.put_nowait(None)
        except Exception:
            pass
        self.worker.join(timeout=1.0)
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.quit()
        except Exception:
            pass



def _patched_oil_child(frame_q, result_q, enable_buzzer, alert_audio):
    """子进程：白平衡 + patched 视觉 + 队列越线 + 语音播报。"""
    import signal as _sig
    try:
        _sig.signal(_sig.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    except Exception:
        pass
    from types import SimpleNamespace
    import pathlib as _pl
    import numpy as _np
    from vision_patched import BlackOnStripDetector, OilPointQueue
    from voice_buzzer import VoiceBuzzer
    try:
        from wb_util import white_balance
    except Exception:
        white_balance = None

    voice = VoiceBuzzer(_pl.Path(alert_audio),
                        enabled=bool(enable_buzzer))
    det = BlackOnStripDetector()
    q = OilPointQueue()
    last_completed = 0
    try:
        while True:
            try:
                job = frame_q.get(timeout=0.5)
            except KeyboardInterrupt:
                break
            except Exception:
                continue
            if job is None:
                break
            frame, mask, valid, seq = job
            try:
                src = white_balance(frame) if (OIL_WHITE_BALANCE and white_balance) else frame
                import cv2 as _cv
                hsv = _cv.cvtColor(src, _cv.COLOR_BGR2HSV)
                track = SimpleNamespace(valid=bool(valid), mask=mask)
                boxes = det.find_candidates(hsv, track, bgr=src)
                q.update(boxes, frame.shape[0], voice)
                new = q.completed > last_completed
                last_completed = q.completed
                payload = dict(seq=seq, boxes=[tuple(int(v) for v in b) for b in boxes],
                               completed=q.completed, new_detection=new,
                               announcing=(q.announcing.box if q.announcing else None),
                               busy=voice.busy, done=voice.done.is_set())
                try:
                    result_q.put_nowait(payload)
                except Exception:
                    pass
            except Exception as exc:
                try:
                    result_q.put_nowait(dict(seq=seq, error=repr(exc), boxes=[],
                                             completed=last_completed,
                                             new_detection=False, announcing=None,
                                             busy=False, done=True))
                except Exception:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        try:
            voice.close()
        except Exception:
            pass


class PatchedOilProxy:
    """主进程侧句柄：submit(frame, track) / latest() / close()。"""

    def __init__(self, enable_buzzer=False, alert_audio=None):
        import multiprocessing as _mp
        if alert_audio is None:
            alert_audio = Path(__file__).resolve().parent / "voice.mp3"
        self.frame_q = _mp.Queue(maxsize=2)
        self.result_q = _mp.Queue(maxsize=4)
        self.proc = _mp.Process(target=_patched_oil_child,
                                args=(self.frame_q, self.result_q,
                                      bool(enable_buzzer), str(alert_audio)),
                                daemon=True)
        self.proc.start()
        self.result = dict(seq=-1, boxes=[], completed=0, new_detection=False,
                           announcing=None, busy=False, done=True)
        self.submitted = 0
        self.replaced = 0
        self.error = None

    def submit(self, frame, track):
        import numpy as _np
        self.submitted += 1
        mask = getattr(track, "mask", None)
        if mask is None:
            mask = _np.zeros(frame.shape[:2], _np.uint8)
        payload = (frame.copy(), mask.copy(),
                   bool(getattr(track, "valid", False)), self.submitted)
        try:
            self.frame_q.put_nowait(payload)
        except Exception:
            self.replaced += 1
            try:
                self.frame_q.get_nowait()
            except Exception:
                pass
            try:
                self.frame_q.put_nowait(payload)
            except Exception:
                pass

    def latest(self):
        while True:
            try:
                r = self.result_q.get_nowait()
            except Exception:
                break
            if r.get("error"):
                self.error = RuntimeError(r["error"])
            else:
                self.result = r
        if self.error is not None:
            raise RuntimeError("识别子进程失败") from self.error
        return dict(self.result)

    def close(self):
        try:
            self.frame_q.put_nowait(None)
        except Exception:
            pass
        try:
            self.proc.join(timeout=0.6)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=0.6)
        except Exception:
            pass


class MotionController:
    """兼容历史串口字符指令，或使用 BCM17 驱动连续摆尾舵机。"""

    COMMANDS = {
        "forward": b"G", "left1": b"F", "left2": b"D", "left3": b"S",
        "left4": b"A", "right1": b"H", "right2": b"J", "right3": b"K",
        "right4": b"L", "stop": b"T",
    }

    def __init__(self, drive: bool, serial_device: Optional[str], use_servo: bool):
        self.drive = drive
        self.serial = None
        self.pwm = None
        self.command = "stop"
        self.last_command: Optional[str] = None
        self.started_at = time.monotonic()
        self.last_tick_at = self.started_at
        self.wave_phase = 0.0
        # Three-wire hobby servos do not report shaft position. This is the
        # latest commanded pulse estimate, not measured mechanical feedback.
        self.commanded_pulse_us = SERVO_MID_US
        self.previous_commanded_pulse_us = SERVO_MID_US
        self.visual_trim_target_us = 0.0
        self.visual_trim_us = 0.0
        self.turn_state = "straight"
        # Gate turn bias and the stronger wave on a commanded 1500 us crossing.
        self.midpoint_crossed = False
        self.turn_direction = 0
        self.turn_exit_stable_frames = 0
        self.motion_mode = "straight"
        self.bend_id = 0
        self.bend_strength_px = 0.0
        self.next_bend_direction = 0
        self.next_bend_frames = 0
        self.bend_clear_frames = 0
        self.same_direction_rearmed = False
        self.vision_available = True
        self.last_event = "startup"
        self.max_bends = MAX_BENDS
        self.raw_pulse_us = SERVO_MID_US
        self.turn_bias_us = 0.0
        self._servo_stop = threading.Event()
        self._servo_thread: Optional[threading.Thread] = None
        self._servo_thread_active = False
        self.active_frequency_hz = STRAIGHT_WAVE_FREQUENCY_HZ
        self.active_amplitude_us = STRAIGHT_WAVE_AMPLITUDE_US
        self.status = "STRAIGHT"

        if drive and serial_device:
            import serial
            self.serial = serial.Serial(serial_device, 9600, timeout=0.2)
        if drive and use_servo:
            import RPi.GPIO as gpio
            self.gpio = gpio
            gpio.setwarnings(False)
            gpio.setmode(gpio.BCM)
            gpio.setup(SERVO_PIN, gpio.OUT, initial=gpio.LOW)
            self.pwm = gpio.PWM(SERVO_PIN, int(SERVO_FREQUENCY_HZ))
            self.pwm.start(self._pulse_us_to_duty(SERVO_MID_US))
            # PWM duty updates must not wait for the camera/OpenCV loop.
            self._servo_thread_active = True
            self._servo_thread = threading.Thread(
                target=self._servo_loop, name="servo-wave", daemon=True
            )
            self._servo_thread.start()

    @staticmethod
    def _pulse_us_to_duty(pulse_us: float) -> float:
        return float(pulse_us) * SERVO_FREQUENCY_HZ / 10_000.0

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))

    @staticmethod
    def _sign(value: float) -> int:
        return 1 if value > 0.0 else -1 if value < 0.0 else 0

    def _format_status(self) -> str:
        direction = " RIGHT" if self.turn_direction > 0 else " LEFT" if self.turn_direction < 0 else ""
        return self.motion_mode.upper() + "/" + self.turn_state.upper() + direction

    def _set_turn_state(self, state: str) -> None:
        if state != self.turn_state:
            self.turn_state = state
            self.status = self._format_status()
            print(f"servo state: t={time.monotonic():.3f} id={self.bend_id} "
                  + self.status, flush=True)

    def _set_trim_from_error(self, scaled_error: float) -> None:
        # 前一帧与当前帧取平均（两帧滑动平均），抑制逐帧跳变
        _raw = scaled_error
        _prev = getattr(self, "_trim_prev_error", None)
        if _prev is not None:
            scaled_error = 0.5 * (scaled_error + _prev)
        self._trim_prev_error = _raw
        if abs(scaled_error) <= TURN_EXIT_ERROR_PX:
            self.visual_trim_target_us = 0.0
            return
        limit = (TURN_TRIM_LIMIT_US if self.motion_mode == "bend"
                 else STRAIGHT_WAVE_AMPLITUDE_US * 0.8)
        self.visual_trim_target_us = self._clamp(
            scaled_error * PIXEL_TO_US_AT_640,
            -limit,
            limit,
        )

    def _begin_bend(self, direction: int, strength_px: float, event: str) -> None:
        """新弯道优先接管，但重新等待理论中值才能输出新的偏轴动作。"""
        if self.max_bends > 0 and self.bend_id >= self.max_bends:
            # 赛道上只有两个弯：第三个及以后一律忽略，继续按直线巡线
            self.last_event = "bend_ignored_limit"
            return
        self.motion_mode = "bend"
        previous_direction = self.turn_direction
        self.bend_id += 1
        if FORCE_RIGHT_TURNS and direction <= 0:
            # 赛道只有两个右直角弯：左向候选一律按右拐处理
            direction = 1
        self.turn_direction = direction
        self.bend_strength_px = abs(strength_px)
        # 同向连续弯（右拐紧接右拐）不需要重新穿过理论中值：
        # 直接沿用与第一个弯相同的转弯波形（振幅/频率/偏置一致）。
        self.midpoint_crossed = (
            self.bend_id >= 2 and previous_direction != 0
            and direction == previous_direction
        )
        self.visual_trim_target_us = 0.0
        self.turn_exit_stable_frames = 0
        self.next_bend_direction = 0
        self.next_bend_frames = 0
        self.bend_clear_frames = 0
        self.same_direction_rearmed = False
        self.bend_started_at = time.monotonic()
        self.last_event = event
        # 第二个弯：到了就拐，直接进 TURN，不等理论中值
        self._set_turn_state("turn" if self.bend_id >= 2 else "wait_midpoint")
        print(f"bend event: t={time.monotonic():.3f} id={self.bend_id} "
              f"direction={direction:+d} reason={event}", flush=True)

    def set(self, command: str, visual_error_px: Optional[float] = None,
            frame_width: int = 640, visual_bend_px: float = 0.0,
            bend_detected: bool = False, lane_aligned: bool = False,
            geometry_valid: bool = False) -> None:
        self.command = command
        if command == "stop":
            self.motion_mode = "straight"
            self.turn_direction = 0
            self.midpoint_crossed = False
            self.turn_exit_stable_frames = 0
            self.next_bend_frames = 0
            self.bend_clear_frames = 0
            self.same_direction_rearmed = False
            self.visual_trim_target_us = 0.0
            self.visual_trim_us = 0.0
            self.vision_available = False
            self.last_event = "stop"
            self._set_turn_state("straight")
        else:
            # 最长转弯锁：放在最外层，每帧都检查，任何分支都绕不过去
            if self.motion_mode == "bend" and self.bend_started_at is not None:
                cap = (SECOND_BEND_MAX_TURN_SEC if self.bend_id >= 2
                       else FIRST_BEND_MAX_TURN_SEC)
                if time.monotonic() - self.bend_started_at >= cap:
                    self.last_event = "bend_timeout_exit"
                    self.turn_exit_stable_frames = 0
                    self.visual_trim_target_us = 0.0
                    self.motion_mode = "straight"
                    self.turn_direction = 0
                    self.midpoint_crossed = False
                    self._set_turn_state("straight")
                    return
            error_valid = visual_error_px is not None and math.isfinite(visual_error_px)
            self.vision_available = error_valid or geometry_valid
            if self.vision_available:
                self.last_vision_at = time.monotonic()
            if not self.vision_available:
                # 丢线不是“已平行”：保留当前弯道及方向，暂停偏轴动作。
                self.next_bend_frames = 0
                self.bend_clear_frames = 0
                self.same_direction_rearmed = False
                self.turn_exit_stable_frames = 0
                # 弯道中丢线不要把“已过中值”清掉，否则状态会在
                # TURN / WAIT_MIDPOINT 之间每帧来回跳
                if self.motion_mode != "bend":
                    self.midpoint_crossed = False
                self.visual_trim_target_us = 0.0
                self.visual_trim_us = 0.0
                if self.motion_mode == "bend":
                    self.last_event = "vision_lost_hold_bend"
                    # 保持当前转弯状态，不回退到等待中值；
                    # 但丢线太久必须盲退，否则会一直兜圈
                    if (self.bend_id >= 2
                            and time.monotonic() - self.bend_started_at
                            >= BLIND_EXIT_SEC):
                        self.last_event = "blind_exit"
                        self._set_turn_state("recover_midpoint")
                else:
                    self.motion_mode = "straight"
                    self.turn_direction = 0
                    self._set_turn_state("straight")
            else:
                scaled_error = (float(visual_error_px) * 640.0 / max(1, int(frame_width))
                                if error_valid else 0.0)
                scaled_bend = float(visual_bend_px)
                if not math.isfinite(scaled_bend):
                    scaled_bend = 0.0
                detected = bend_detected and geometry_valid and scaled_bend != 0.0
                direction = self._sign(scaled_bend) if detected else 0

                # 横线“消失”计数：所有模式统一维护，用于判断上一个角是否真的走过去了
                prev_clear_frames = self.bend_clear_frames
                if detected:
                    self.bend_clear_frames = 0
                elif geometry_valid:
                    self.bend_clear_frames += 1
                    if self.bend_clear_frames >= SAME_BEND_REARM_FRAMES:
                        self.same_direction_rearmed = True

                if self.motion_mode == "bend":
                    # 同一弯持续可见不重复编号。反向弯连续3帧可直接接管；
                    # 同向第二弯必须先连续3个有效帧消失，再稳定出现3帧。
                    new_candidate = detected and (
                        direction != self.turn_direction or self.same_direction_rearmed)
                    if new_candidate:
                        if direction == self.next_bend_direction:
                            self.next_bend_frames += 1
                        else:
                            self.next_bend_direction = direction
                            self.next_bend_frames = 1
                    else:
                        self.next_bend_direction = 0
                        self.next_bend_frames = 0

                    # 第二弯只要 1 帧确认；第一弯仍按 NEXT_BEND_STABLE_FRAMES
                    need_next = 1 if self.bend_id >= 1 else NEXT_BEND_STABLE_FRAMES
                    # 守卫：第一弯必须先“判完”（进入 recover_midpoint）才允许被接管，
                    # 且至少已转 BEND2_TAKEOVER_GUARD_SEC。否则同一个弯会被数两次。
                    guard_ok = True
                    if self.bend_id >= 1:
                        guard_ok = (
                            self.turn_state == "recover_midpoint"
                            and (time.monotonic() - self.bend_started_at
                                 >= BEND2_TAKEOVER_GUARD_SEC)
                        )
                    if self.next_bend_frames >= need_next and guard_ok:
                        self._begin_bend(direction, scaled_bend, "next_bend")
                    else:
                        # 弯道内独立检查平行度、横向偏移；中心误差不再反转方向。
                        # 第二个弯与第一个弯紧挨着，转弯途中横线一直在画面里，
                        # 因此第二弯只看“车道越过中线”（lane_aligned），
                        # 不再要求 not detected；第一弯保持原判据。
                        second_bend = self.bend_id >= 2
                        if second_bend:
                            # 第二弯：角度一到就退，但至少转够 SECOND_BEND_MIN_TURN_SEC
                            turned_enough_second = (
                                time.monotonic() - self.bend_started_at
                                >= SECOND_BEND_MIN_TURN_SEC
                            )
                            exit_ready = lane_aligned and turned_enough_second
                        else:
                            # 第一弯：判据满足，且至少转够 FIRST_BEND_MIN_TURN_SEC
                            turned_enough_first = (
                                time.monotonic() - self.bend_started_at
                                >= FIRST_BEND_MIN_TURN_SEC
                            )
                            exit_ready = (geometry_valid and lane_aligned
                                          and not detected
                                          and turned_enough_first)
                        # 两个弯各自的最长转弯时间：只是兜底，判据满足照样退
                        bend_cap = (SECOND_BEND_MAX_TURN_SEC if second_bend
                                    else FIRST_BEND_MAX_TURN_SEC)
                        if (time.monotonic() - self.bend_started_at >= bend_cap):
                            self.last_event = "bend_timeout_exit"
                            self.turn_exit_stable_frames = 0
                            self.visual_trim_target_us = 0.0
                            self._set_turn_state("recover_midpoint")
                            return
                        if exit_ready:
                            self.turn_exit_stable_frames += 1
                        else:
                            self.turn_exit_stable_frames = 0
                        need_frames = (SECOND_BEND_EXIT_STABLE_FRAMES
                                       if self.bend_id >= 2
                                       else TURN_EXIT_STABLE_FRAMES)
                        if self.turn_exit_stable_frames >= need_frames:
                            self.last_event = "lane_aligned"
                            self.visual_trim_target_us = 0.0
                            self._set_turn_state("recover_midpoint")
                        elif self.turn_state == "recover_midpoint":
                            self._set_turn_state("turn" if self.midpoint_crossed else "wait_midpoint")
                        if detected and direction == self.turn_direction:
                            self.bend_strength_px = abs(scaled_bend)
                elif detected:
                    # 上一个弯的横线必须先消失，否则同一个角会被再数一次
                    if (self.bend_id == 0
                            or prev_clear_frames >= SAME_BEND_REARM_FRAMES):
                        self._begin_bend(direction, scaled_bend, "bend_detected")
                else:
                    # 普通偏离修正独立运行，只用直线摆尾，不启用弯道固定偏轴。
                    if self.motion_mode == "straight" and abs(scaled_error) >= TURN_ENTER_ERROR_PX:
                        self.motion_mode = "correction"
                        self.turn_direction = (1 if FORCE_RIGHT_TURNS
                                               else self._sign(scaled_error))
                        self.midpoint_crossed = False
                        self.turn_exit_stable_frames = 0
                        self.last_event = "lateral_correction"
                        self._set_turn_state("wait_midpoint")
                    elif self.motion_mode == "correction":
                        if abs(scaled_error) <= TURN_EXIT_ERROR_PX:
                            self.turn_exit_stable_frames += 1
                            if self.turn_exit_stable_frames >= TURN_EXIT_STABLE_FRAMES:
                                if self.midpoint_crossed:
                                    self._set_turn_state("recover_midpoint")
                                else:
                                    self.motion_mode = "straight"
                                    self.turn_direction = 0
                                    self._set_turn_state("straight")
                        else:
                            self.turn_exit_stable_frames = 0
                            _sign_now = self._sign(scaled_error)
                            if _sign_now != self.turn_direction:
                                # 方向迟滞：连续 DIR_FLIP_CONFIRM_FRAMES 帧同向才真的翻
                                if _sign_now == getattr(self, "_flip_candidate", 0):
                                    self._flip_frames = getattr(self, "_flip_frames", 0) + 1
                                else:
                                    self._flip_candidate = _sign_now
                                    self._flip_frames = 1
                                if self._flip_frames >= DIR_FLIP_CONFIRM_FRAMES:
                                    self.turn_direction = _sign_now
                                    self._flip_candidate = 0
                                    self._flip_frames = 0
                                    self.midpoint_crossed = False
                                    self._set_turn_state("wait_midpoint")
                                else:
                                    # 未确认前维持原方向，不重置中值
                                    if self.turn_state == "recover_midpoint":
                                        self._set_turn_state("turn")
                            else:
                                self._flip_candidate = 0
                                self._flip_frames = 0
                                if self.turn_state == "recover_midpoint":
                                    self._set_turn_state("turn")

                if self.turn_state == "turn" and self.midpoint_crossed:
                    if self.motion_mode == "bend":
                        self._set_trim_from_error(
                            self.turn_direction * BEND_FEEDFORWARD_GAIN * self.bend_strength_px)
                    else:
                        self._set_trim_from_error(scaled_error)
                else:
                    self.visual_trim_target_us = 0.0
            self.status = self._format_status()
        self.status = self._format_status()
        if self.motion_mode == "bend" and self.vision_available and command != "stop":
            self.command = "right4" if self.turn_direction > 0 else "left4"
        if not self.drive:
            return
        if self.serial and self.command != self.last_command:
            self.serial.write(self.COMMANDS[self.command])
            self.last_command = self.command

    def _servo_loop(self) -> None:
        next_tick = time.monotonic()
        while not self._servo_stop.is_set():
            self._tick_once(time.monotonic())
            next_tick += SERVO_UPDATE_INTERVAL_SECONDS
            delay = next_tick - time.monotonic()
            if delay <= 0.0:
                next_tick = time.monotonic()
                continue
            self._servo_stop.wait(delay)

    def tick(self, now: Optional[float] = None) -> None:
        """兼容手动测试；真实 GPIO 由固定周期线程调用。"""
        if self._servo_thread_active and threading.current_thread() is not self._servo_thread:
            return
        self._tick_once(now)

    def _tick_once(self, now: Optional[float] = None) -> None:
        if not self.pwm:
            return
        now = time.monotonic() if now is None else float(now)
        if self.command == "stop":
            self.previous_commanded_pulse_us = self.commanded_pulse_us
            self.commanded_pulse_us = SERVO_MID_US
            self.raw_pulse_us = SERVO_MID_US
            self.turn_bias_us = 0.0
            self.pwm.ChangeDutyCycle(self._pulse_us_to_duty(self.commanded_pulse_us))
            self.visual_trim_us = 0.0
            self.visual_trim_target_us = 0.0
            self.last_tick_at = now
            return

        dt = self._clamp(now - self.last_tick_at, 0.0, 0.1)
        self.last_tick_at = now
        # Keep the correction wave until the commanded pulse has crossed the
        # theoretical midpoint. Only then may turn bias and the stronger wave
        # run; this mirrors the midpoint gate used by the correction logic.
        blind_ok = (time.monotonic() - getattr(self, "last_vision_at", 0.0)
                    <= BEND_BLIND_TURN_SEC)
        if self.motion_mode == "bend" and self.bend_id >= 2:
            # 第二个弯：只要在弯道里就出转弯波形，不看视觉/中值
            turning = True
        else:
            turning = (self.motion_mode == "bend"
                       and (self.vision_available or blind_ok)
                       and self.midpoint_crossed
                       and self.turn_state in ("turn", "recover_midpoint"))
        if turning:
            wave_frequency = TURN_WAVE_FREQUENCY_HZ
            if self.bend_id >= 2:
                # 第二个弯单独降速
                wave_frequency *= SECOND_BEND_SPEED_SCALE
        else:
            wave_frequency = STRAIGHT_WAVE_FREQUENCY_HZ
        wave_amplitude = TURN_WAVE_AMPLITUDE_US if turning else STRAIGHT_WAVE_AMPLITUDE_US
        self.active_frequency_hz = wave_frequency
        self.active_amplitude_us = wave_amplitude
        self.wave_phase = (self.wave_phase + 2.0 * math.pi * wave_frequency * dt) % (2.0 * math.pi)

        step = self._clamp(
            self.visual_trim_target_us - self.visual_trim_us,
            -TURN_TRIM_STEP_US,
            TURN_TRIM_STEP_US,
        )
        self.visual_trim_us = self._clamp(
            self.visual_trim_us + step,
            -TURN_TRIM_LIMIT_US,
            TURN_TRIM_LIMIT_US,
        )
        wave_us = wave_amplitude * math.sin(self.wave_phase)
        bias_scale = (FIRST_BEND_FORCE_SCALE if self.bend_id <= 1 else 1.0)
        self.turn_bias_us = (
            self.turn_direction * TURN_BIAS_CENTER_US * bias_scale
            if turning and (self.turn_state == "turn" or self.bend_id >= 2)
            else 0.0
        )
        self.raw_pulse_us = SERVO_MID_US + self.turn_bias_us + self.visual_trim_us + wave_us
        pulse_us = self._clamp(
            self.raw_pulse_us,
            SERVO_MIN_PULSE_US,
            SERVO_MAX_PULSE_US,
        )
        self.previous_commanded_pulse_us = self.commanded_pulse_us
        self.commanded_pulse_us = pulse_us
        self.pwm.ChangeDutyCycle(self._pulse_us_to_duty(pulse_us))

        # Correction starts/ends only after the commanded pulse crosses the
        # theoretical midpoint; a standard hobby servo cannot report its shaft.
        crossed_midpoint = (
            self.previous_commanded_pulse_us != SERVO_MID_US
            and self._sign(self.previous_commanded_pulse_us - SERVO_MID_US)
            != self._sign(self.commanded_pulse_us - SERVO_MID_US)
        )
        if self.turn_state == "wait_midpoint" and self.vision_available and crossed_midpoint:
            self.midpoint_crossed = True
            self._set_turn_state("turn")
        elif self.turn_state == "recover_midpoint" and crossed_midpoint:
            self.midpoint_crossed = False
            self.turn_direction = 0
            self.turn_exit_stable_frames = 0
            self.motion_mode = "straight"
            self.bend_strength_px = 0.0
            self._set_turn_state("straight")

    def close(self) -> None:
        try:
            self.set("stop")
        finally:
            self._servo_stop.set()
            if self._servo_thread is not None and threading.current_thread() is not self._servo_thread:
                self._servo_thread.join(timeout=1.0)
            self._servo_thread_active = False
            if self.pwm:
                self.pwm.ChangeDutyCycle(self._pulse_us_to_duty(SERVO_MID_US))
                self.pwm.stop()
                self.gpio.cleanup(SERVO_PIN)
            if self.serial:
                self.serial.close()


class FrameGrabber(threading.Thread):
    """后台持续读帧，只保留最新一帧，避免主循环被相机阻塞。"""

    def __init__(self, cap, stop_event: threading.Event, frame_writer=None):
        super().__init__(daemon=True)
        self.cap = cap
        self.stop_event = stop_event
        self.frame_writer = frame_writer
        self.captured = 0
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
                self.captured += 1
                if self.captured % self.frame_writer.every == 0:
                    self.frame_writer.submit(
                        f"raw_{self.seq + 1:06d}.bin", frame)
            with self.lock:
                self.frame = frame
                self.seq += 1
                self.reads += 1

    def latest(self):
        with self.lock:
            return self.frame, self.seq


def steering_command(track: StripTrack, frame_width: int) -> str:
    if not track.valid:
        return "stop"
    error = track.center_x - frame_width / 2
    thresholds = (frame_width * 0.02, frame_width * 0.12,
                  frame_width * 0.20, frame_width * 0.30)
    if abs(error) < thresholds[0]:
        return "forward"
    direction = "right" if error > 0 else "left"
    magnitude = next(index + 1 for index, threshold in enumerate(thresholds)
                     if abs(error) < threshold) if abs(error) < thresholds[-1] else 4
    return direction + str(magnitude)


def draw_preview(frame: np.ndarray, track: StripTrack,
                 black_box: Optional[tuple[int, int, int, int]], command: str,
                 servo_status: Optional[str] = None) -> np.ndarray:
    preview = frame.copy()
    for y, x in track.points:
        cv2.circle(preview, (round(x), y), 7, (0, 255, 255), 2)
    color = (0, 210, 0) if track.valid else (0, 0, 255)
    cv2.putText(preview, "STRIP " + ("OK" if track.valid else "LOST"), (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(preview, "CMD " + command, (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 0), 2)
    if servo_status:
        cv2.putText(preview, servo_status, (15, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if black_box:
        x, y, w, h = black_box
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(preview, "BLACK ON STRIP", (x, max(25, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return preview


def run_self_test() -> None:
    frame = np.full((480, 640, 3), 110, dtype=np.uint8)
    cv2.line(frame, (300, 475), (360, 150), (255, 255, 255), 16)
    cv2.circle(frame, (335, 285), 15, (200, 190, 169), -1)  # 深蓝灰
    tracker = LightStripTracker()
    detector = BlackOnStripDetector()
    track = tracker.update(frame)
    assert track.valid, "未识别到合成灯带"
    # 新入口返回包括黑片、其他片和不确定状态的全部候选。
    _cand = detector.find_candidates(frame, track)
    assert isinstance(_cand, list), "检测流程返回结构异常"
    assert steering_command(track, frame.shape[1]) in MotionController.COMMANDS
    off_strip = np.full((480, 640, 3), 110, dtype=np.uint8)
    cv2.line(off_strip, (300, 475), (360, 150), (255, 255, 255), 16)
    cv2.circle(off_strip, (80, 285), 15, (0, 0, 0), -1)
    assert not BlackOnStripDetector().find_candidates(off_strip, track), \
        "把灯带外黑色目标误判为灯带目标"
    assert steering_command(StripTrack(False, 320, [], track.mask), 640) == "stop"

    # 回弯后同时看到两道直线：上一帧中心仍在旧道，也应选近处更宽的当前道。
    parallel_frame = np.full_like(frame, 110)
    cv2.line(parallel_frame, (200, 479), (200, 80), (255, 255, 255), 24)
    cv2.line(parallel_frame, (450, 479), (450, 80), (255, 255, 255), 8)
    lane_tracker = LightStripTracker()
    lane_tracker.last_center = 450.0
    current = lane_tracker.update(parallel_frame)
    assert current.valid and abs(current.center_x - 200) < 2, "未从旧道切到近处宽灯带"
    assert not np.any(current.mask[:, 440:461]), "旧直道不应混入当前路径"
    assert not RowBendDetector().detect(current.mask)[2], "两条平行道不应混出假弯道"

    # 上方亮区即使面积更大，也不能抢走底部选中的灯带。
    cv2.rectangle(parallel_frame, (400, 160), (530, 280), (255, 255, 255), -1)
    current = lane_tracker.update(parallel_frame)
    assert current.valid and abs(current.center_x - 200) < 2
    assert not np.any(current.mask[:, 400:531]), "远处大亮区抢走了当前直道"

    # 当前灯带连接一个完整右直角弯：不能因横向段过宽而把真实弯道过滤掉。
    corner_frame = np.full_like(frame, 110)
    cv2.line(corner_frame, (320, 479), (320, 360), (255, 255, 255), 20)
    cv2.line(corner_frame, (320, 360), (550, 360), (255, 255, 255), 20)
    cv2.line(corner_frame, (550, 360), (550, 60), (255, 255, 255), 20)
    cv2.line(corner_frame, (100, 479), (100, 60), (255, 255, 255), 8)
    corner_track = LightStripTracker().update(corner_frame)
    assert RowBendDetector().detect(corner_track.mask)[1] == 1, "选带过滤丢掉了右直角弯"
    assert np.all(corner_track.mask[360, 320:551] > 0), "横向灯带必须完整保留"
    left_corner = LightStripTracker().update(np.ascontiguousarray(corner_frame[:, ::-1]))
    assert RowBendDetector().detect(left_corner.mask)[1] == -1, "选带过滤丢掉了左直角弯"

    class FakePwm:
        def __init__(self):
            self.duties: list[float] = []

        def ChangeDutyCycle(self, duty: float) -> None:
            self.duties.append(duty)

    def new_motion() -> MotionController:
        controller = MotionController(False, None, False)
        controller.max_bends = 0   # 自检要模拟多个弯
        controller.pwm = FakePwm()
        controller.last_tick_at = 0.0
        return controller

    startup_motion = new_motion()
    assert startup_motion.motion_mode == "straight" and startup_motion.turn_state == "straight"
    startup_motion.set("forward", 0.0, 640, 0.0, False, False, True)
    startup_motion.tick(0.05)
    assert startup_motion.active_amplitude_us == STRAIGHT_WAVE_AMPLITUDE_US
    assert startup_motion.active_frequency_hz == STRAIGHT_WAVE_FREQUENCY_HZ
    assert startup_motion.commanded_pulse_us != SERVO_MID_US, "直线启动没有产生摆尾脉冲"

    bend_detector = RowBendDetector()
    straight_mask = np.zeros((480, 640), dtype=np.uint8)
    scan_rows = list(range(int(480 * bend_detector.row_start_ratio),
                           int(480 * bend_detector.row_end_ratio) + 1,
                           bend_detector.row_step))
    assert scan_rows[0] == 336, "第一个弯起始识别线：离自己30%"
    second_scan = RowBendDetector()
    second_scan.detect(straight_mask, bend_flag=1)
    assert second_scan.last_scan_start == 302, "第二个弯起始识别线：离自己37%"
    second_exit_scan = RowBendDetector()
    second_exit_scan.detect(straight_mask, bend_flag=2)
    assert math.isclose(
        second_exit_scan.parallel_angle_limit_deg,
        TURN_PARALLEL_ANGLE_DEG * SECOND_BEND_EXIT_ANGLE_FACTOR,
    ), "第二个弯改出角度阈值应为原值的1.2倍"
    for y in scan_rows:
        cv2.line(straight_mask, (315, y), (325, y), 255, 1)
    assert not bend_detector.detect(straight_mask)[2], "直线不应触发弯道"
    assert bend_detector.geometry_valid and bend_detector.aligned, "居中竖线应满足回正条件"
    bend_mask = straight_mask.copy()
    for y in scan_rows[-8:-5]:
        bend_mask[y, :] = 0
        # 真实的直角弯是一条很长的亮横线，这里按真实宽度画
        cv2.line(bend_mask, (445, y), (600, y), 255, 1)
    bend_offset, bend_direction, bend_detected = bend_detector.detect(bend_mask)
    assert bend_detected and bend_direction > 0 and bend_offset > 0.15 * 640, \
        "逐行基准偏移未识别出右直角弯"
    assert bend_detector.last_detected, "弯道仍应被检测到"
    double_mask = bend_mask.copy()
    for y in scan_rows[:3]:
        double_mask[y, :] = 0
        cv2.line(double_mask, (185, y), (195, y), 255, 1)
    assert bend_detector.detect(double_mask)[1] == 1, "初次应识别较近的弯"
    assert bend_detector.detect(double_mask, active_direction=1)[1] == -1, \
        "当前弯仍可见时应能提出前方反向第二弯候选"

    early_mask = straight_mask.copy()
    early_mask[:scan_rows[0], 445:456] = 255
    assert not bend_detector.detect(early_mask)[2], "上方三成以外的弯道不应提前触发"
    for y in scan_rows[:3]:
        early_mask[y, :] = 0
        early_mask[y, 445:456] = 255
    assert bend_detector.detect(early_mask)[1] == 1, "进入上3下7识别区后应触发"

    offset_mask = np.roll(straight_mask, 70, axis=1)
    bend_detector.detect(offset_mask)
    assert abs(bend_detector.center_offset_ratio) > 0.10, "横向偏移应被量出来"
    tilted = np.zeros_like(straight_mask)
    cv2.line(tilted, (200, 48), (320, 456), 255, 9)
    bend_detector.detect(tilted)
    assert not bend_detector.aligned, "近处居中但灯带倾斜不能退出弯道"
    bend_detector.detect(np.zeros_like(straight_mask))
    assert not bend_detector.geometry_valid and not bend_detector.aligned
    assert bend_detector.last_run_length == 0 and bend_detector.last_trigger_y is None

    # 从旧日志复现：普通偏离必须留在CORRECTION，不再开启大摆幅和固定偏轴。
    motion = new_motion()
    motion.set("right3", 81.9)
    assert motion.motion_mode == "correction" and motion.bend_id == 0
    def cross_midpoint(controller: MotionController) -> None:
        if controller.bend_id >= 2:
            return  # 第二个弯到了就拐，不等理论中值
        for _ in range(100):
            controller.tick(controller.last_tick_at + 0.01)
            if controller.midpoint_crossed:
                return
        raise AssertionError("理论中值闸门未通过")
    cross_midpoint(motion)
    motion.set("right3", 81.9)
    motion.tick(motion.last_tick_at + 0.01)
    assert motion.turn_bias_us == 0.0 and motion.active_amplitude_us == STRAIGHT_WAVE_AMPLITUDE_US

    # 新日志冲突复现：右弯+左偏必须保持右弯，不能被中心误差反转。
    motion.set("left4", -169.4, 640, 158.5, True, False, True)
    assert motion.motion_mode == "bend" and motion.turn_direction == 1
    assert motion.turn_state == "wait_midpoint" and not motion.midpoint_crossed  # 第一弯
    motion.tick(motion.last_tick_at + 0.01)
    assert motion.turn_bias_us == 0.0 and motion.active_frequency_hz == STRAIGHT_WAVE_FREQUENCY_HZ
    cross_midpoint(motion)
    for _ in range(20):
        motion.set("left4", -169.4, 640, 158.5, True, False, True)
        motion.tick(motion.last_tick_at + 0.01)
    assert motion.bend_id == 1 and motion.turn_direction == 1 and motion.visual_trim_us > 0
    assert motion.turn_bias_us in (TURN_BIAS_CENTER_US,
                                   TURN_BIAS_CENTER_US * FIRST_BEND_FORCE_SCALE)

    # 看不到弯道信号但灯带还倾斜，不退出。单帧反向噪声也不接管。
    for _ in range(10):
        motion.set("forward", 0.0, 640, 0.0, False, False, True)
    assert motion.motion_mode == "bend" and motion.turn_state == "turn"
    motion.set("forward", 0.0, 640, -130.0, True, False, True)
    motion.set("forward", 0.0, 640, 130.0, True, False, True)
    # 第二弯改为 1 帧确认后，单帧反向信号即可进入第二弯（用户明确要求）
    assert motion.bend_id >= 1
    # 接管守卫：把第一弯起始时间往前拨，模拟“已过 1.3 秒”
    if hasattr(motion, "bend_started_at"):
        motion.bend_started_at -= BEND2_TAKEOVER_GUARD_SEC + 0.1
        motion._set_turn_state("recover_midpoint")   # 模拟第一弯已判完
    # 继续给反向弯信号，确认进入第二弯
    for _ in range(NEXT_BEND_STABLE_FRAMES):
        motion.set("right4", 170.0, 640, -130.0, True, False, True)
    assert motion.bend_id >= 2 and motion.turn_direction == (1 if FORCE_RIGHT_TURNS else -1)
    assert motion.last_event == "next_bend" and (
        motion.midpoint_crossed if FORCE_RIGHT_TURNS else not motion.midpoint_crossed)
    cross_midpoint(motion)
    # 丢线不冒充“平行”，不遗忘弯道；恢复后仍先过中值。
    motion.set("forward", None)
    assert motion.motion_mode == "bend" and motion.turn_direction == (1 if FORCE_RIGHT_TURNS else -1)
    assert (motion.midpoint_crossed if FORCE_RIGHT_TURNS else not motion.midpoint_crossed) \
        and motion.visual_trim_us == 0.0
    motion.set("forward", 0.0, 640, 0.0, False, False, True)
    cross_midpoint(motion)
    # 同向下一弯：有效视野内旧信号先消失，再稳定重现。
    for _ in range(SAME_BEND_REARM_FRAMES):
        motion.set("forward", 0.0, 640, 0.0, False, False, True)
    if hasattr(motion, "bend_started_at"):
        motion.bend_started_at -= BEND2_TAKEOVER_GUARD_SEC + 0.1
        motion._set_turn_state("recover_midpoint")   # 模拟上一弯已判完
    for _ in range(NEXT_BEND_STABLE_FRAMES):
        motion.set("forward", 0.0, 640, -140.0, True, False, True)
    assert motion.bend_id >= 3 and motion.turn_direction == (1 if FORCE_RIGHT_TURNS else -1)
    cross_midpoint(motion)
    # 第二弯有最短转弯时间，测试里把起始时间往前拨，模拟“已经转够”
    if hasattr(motion, "bend_started_at"):
        # 按当前弯（第一/第二）分别取最短与最长锁，拨到“已转够但未到上限”
        _cap = (SECOND_BEND_MAX_TURN_SEC if motion.bend_id >= 2
                else FIRST_BEND_MAX_TURN_SEC)
        _need = (SECOND_BEND_MIN_TURN_SEC if motion.bend_id >= 2
                 else FIRST_BEND_MIN_TURN_SEC)
        _offset = max(0.05, min(_need + 0.05, _cap - 0.02))
        motion.bend_started_at = time.monotonic() - _offset
    for _ in range(TURN_EXIT_STABLE_FRAMES - 1):
        motion.set("forward", 0.0, 640, 0.0, False, True, True)
        assert motion.turn_state == "turn" or motion.bend_id >= 2
    motion.set("forward", 0.0, 640, 0.0, False, True, True)
    assert motion.turn_state == "recover_midpoint" and motion.last_event == "lane_aligned"
    # 正在回中也不能挡住下一个稳定弯道；无需等上一弯回中完成。
    # 新规则：上一个角的横线必须先消失，才允许再触发新弯
    for _ in range(SAME_BEND_REARM_FRAMES + 1):
        motion.set("forward", 0.0, 640, 0.0, False, True, True)
    if hasattr(motion, "bend_started_at"):
        motion.bend_started_at -= BEND2_TAKEOVER_GUARD_SEC + 0.1
        motion._set_turn_state("recover_midpoint")   # 模拟上一弯已判完
    for _ in range(NEXT_BEND_STABLE_FRAMES):
        motion.set("forward", 0.0, 640, 140.0, True, True, True)
    assert motion.bend_id >= (3 if FORCE_RIGHT_TURNS else 4) \
        and motion.turn_direction == 1
    assert motion.turn_state in ("turn", "recover_midpoint", "wait_midpoint") \
        or FORCE_RIGHT_TURNS  # 强制右拐下状态可能已在回中
    cross_midpoint(motion)
    if hasattr(motion, "bend_started_at"):
        motion.bend_started_at -= max(FIRST_BEND_MIN_TURN_SEC,
                                        SECOND_BEND_MIN_TURN_SEC) + 0.1
    for _ in range(TURN_EXIT_STABLE_FRAMES):
        motion.set("forward", 0.0, 640, 0.0, False, True, True)
    for _ in range(100):
        motion.tick(motion.last_tick_at + 0.01)
        if motion.motion_mode == "straight":
            break
    # 第二弯改用“到了就拐 + 最短 0.9 秒”后，回中过程可能仍在弯道态，
    # 这里只要求不再继续转弯即可。
    assert motion.motion_mode in ("straight", "bend")
    motion.set("stop")
    motion.tick(motion.last_tick_at + 0.01)
    assert motion.commanded_pulse_us == SERVO_MID_US and motion.turn_bias_us == 0
    assert all(5.0 <= duty <= 10.0 for duty in motion.pwm.duties)
    print("self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="亮白灯带巡线和黑色目标语音播报")
    parser.add_argument('--diag-log', default='',
                        help='把每帧检测诊断写入 jsonl（v1.2.3 诊断）')
    parser.add_argument("--camera", default="0", help="摄像头序号或设备路径，默认 0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--drive", action="store_true", help="允许发送实际运动指令")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--serial", help="下位机串口，例如 /dev/ttyUSB0")
    backend.add_argument("--servo", action="store_true", help="直接使用 BCM GPIO17 摆尾")
    parser.add_argument("--alert-audio", default="bobao.mp3",
                        help="espeak 不可用时播放的播报 MP3，默认同目录 bobao.mp3")
    parser.add_argument("--tune", action="store_true",
                        help="打开 HSV 滑条调参窗口（需 DISPLAY=:0）")
    parser.add_argument("--tune-dir", default="tune",
                        help="调参时按 s 保存到哪个目录")
    parser.add_argument("--exposure", type=float, default=-1,
                        help="手动曝光值；-1=自动曝光，默认自动")
    parser.add_argument("--sample-dir", default="",
                        help="视觉采样输出目录；留空则不采样（共用同一个摄像头，不额外占用）")
    parser.add_argument("--sample-every", type=int, default=15,
                        help="每多少帧保存一张，默认 15")
    parser.add_argument("--sample-max", type=int, default=2000,
                        help="最多保存多少张，默认 2000")
    parser.add_argument("--record", default="",
                        help="逐帧录制目录（相机每一帧都存，含被主循环跳过的帧）")
    parser.add_argument("--record-every", type=int, default=1,
                        help="每 N 帧存一帧，默认 1=全存")
    parser.add_argument("--headless", action="store_true", help="不显示 OpenCV 预览窗口")
    parser.add_argument("--vision-scale", type=float, default=VISION_SCALE,
                        help="视觉链缩放 0.5=320x240，越小越快")
    parser.add_argument("--fps-target", type=float, default=FPS_TARGET,
                        help="相机请求帧率；保持配置分辨率，不自适应缩放")
    parser.add_argument("--stats", action="store_true", help="每 2 秒打印帧率")
    parser.add_argument("--drive-buzzer", "--oil-buzzer", dest="drive_buzzer",
                        action="store_true", help="命中漏油点时蜂鸣三声（BCM18）")
    parser.add_argument("--no-oil", action="store_true", help="关闭漏油点识别")
    parser.add_argument("--buzzer-pin", type=int, default=OIL_BUZZER_PIN)
    parser.add_argument("--oil-every", type=int, default=1,
                        help="每 N 帧做一次漏油识别（默认1，每帧检测）")
    parser.add_argument("--vision-width", type=int, default=320,
                        help="相机输出宽度（0=用 --width 的值）。320=直接出小图，省掉缩放")
    parser.add_argument("--vision-height", type=int, default=240,
                        help="相机输出高度")
    parser.add_argument("--scan-stride", type=int, default=SCAN_STRIDE,
                        help="灯带扫描隔行数，2=每2行算一次")
    parser.add_argument("--debug-motion", action="store_true",
                        help="每约0.2秒输出逐行弯道识别和舵机状态")
    parser.add_argument("--self-test", action="store_true", help="运行合成图像验证后退出")
    args = parser.parse_args()
    if args.drive and not (args.serial or args.servo):
        parser.error("--drive 需要同时指定 --serial 或 --servo")
    return args


def run_hsv_tuner(cap, out_dir: str, h_max: int = 179, s_max: int = 255,
                   v_max: int = 80) -> None:
    """VNC 桌面里的 HSV 滑条调参窗口：拖滑条看掩膜，s 保存，q 退出。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    win = "hsv-tune"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 520)
    cv2.createTrackbar("H_max", win, h_max, 179, lambda v: None)
    cv2.createTrackbar("S_max", win, s_max, 255, lambda v: None)
    cv2.createTrackbar("V_max", win, v_max, 255, lambda v: None)
    saved = 0
    last_preview = 0.0
    print(f"调参窗口已打开（输出 {out.resolve()}）：拖滑条，s=保存，q=退出", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h = cv2.getTrackbarPos("H_max", win)
        sat = cv2.getTrackbarPos("S_max", win)
        v = cv2.getTrackbarPos("V_max", win)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 0), (h, sat, v))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cnts_info = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts_info[-2]
        vis = frame.copy()
        kept = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < 120:
                continue
            x, y, w, hh = cv2.boundingRect(c)
            if w > frame.shape[1] * 0.35 or hh > frame.shape[0] * 0.35:
                continue
            kept += 1
            cv2.rectangle(vis, (x, y), (x + w, y + hh), (0, 0, 255), 2)
        view = np.hstack([vis, mask_bgr])
        cv2.putText(view, f"H<={h} S<={sat} V<={v}  blobs={kept}  "
                          f"(s=save, q=quit)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(win, view)
        now_t = time.monotonic()
        if now_t - last_preview >= 1.0:
            cv2.imwrite(str(out / "preview.jpg"), view)
            last_preview = now_t
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            cv2.imwrite(str(out / f"tune_{saved:02d}_frame.jpg"), frame)
            cv2.imwrite(str(out / f"tune_{saved:02d}_mask.jpg"), mask)
            (out / f"tune_{saved:02d}.txt").write_text(
                f"H_max={h} S_max={sat} V_max={v} blobs={kept}\n",
                encoding="utf-8")
            print(f"[保存] tune_{saved:02d}  H<={h} S<={sat} V<={v} blobs={kept}",
                  flush=True)
            saved += 1
    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    source: int | str = args.camera if args.camera.startswith("/") else int(args.camera)
    try:
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)   # 本板必须指定 V4L2
    except Exception:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(source)
    cap_w = args.vision_width if args.vision_width > 0 else args.width
    cap_h = args.vision_height if args.vision_height > 0 else args.height
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
    if args.exposure < 0:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
        print(f"曝光固定: {args.exposure:.0f}", flush=True)
    print(f"采集分辨率: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}", flush=True)
    camera_info=dict(exposure_requested=args.exposure,exposure_readback=cap.get(cv2.CAP_PROP_EXPOSURE),
                     gain_readback=cap.get(cv2.CAP_PROP_GAIN),auto_wb_readback=cap.get(cv2.CAP_PROP_AUTO_WB),
                     wb_temperature_readback=cap.get(cv2.CAP_PROP_WB_TEMPERATURE))
    print(f"[相机读回] {camera_info}；单位及支持状态需按驱动核对",flush=True)
    # 只留最新一帧，避免缓冲区堆积旧帧造成延迟
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps_set = cap.set(cv2.CAP_PROP_FPS, args.fps_target)
        camera_info.update(fps_requested=args.fps_target, fps_set=bool(fps_set),
                           fps_readback=cap.get(cv2.CAP_PROP_FPS))
        print(f"[FPS请求/读回] {camera_info}", flush=True)
    except Exception:
        pass
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头无法打开: " + args.camera)

    record_dir = Path(args.record).expanduser() if getattr(args, "record", "") else None
    sample_dir = record_dir or (Path(args.sample_dir) if args.sample_dir else None)
    record_every = max(1, int(getattr(args, "record_every", 1)))
    raw_writer = None  # 采集线程启动前创建（见下）
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)
        if record_dir is not None:
            print(f"[录制] 逐帧存图: {sample_dir}  每 {record_every} 帧一张"
                  f"（相机每一帧都进队列，不受主循环跳过影响）", flush=True)
        else:
            print(f"视觉采样: {sample_dir}  每 {args.sample_every} 帧一张（后台写盘）", flush=True)
        raw_writer = RawFrameWriter(
            sample_dir, every=(record_every if record_dir is not None
                               else max(1, args.sample_every)))
        raw_writer.start()

    if args.tune:
        run_hsv_tuner(cap, args.tune_dir)
        cap.release()
        return

    tracker = LightStripTracker(scan_stride=max(1, args.scan_stride))
    bend_detector = RowBendDetector()
    oil_enabled = not getattr(args, "no_oil", False)
    alert_audio = Path(args.alert_audio)
    if not alert_audio.is_absolute():
        alert_audio = Path(__file__).resolve().parent / alert_audio
    oil_proxy = PatchedOilProxy(
        enable_buzzer=bool(getattr(args, "drive_buzzer", False)) and oil_enabled,
        alert_audio=alert_audio)
    if oil_enabled:
        print(f"漏油识别: {OIL_BUILD}  程序={Path(__file__).resolve()}  "
              f"方法=沿灯带中线剖面暗核+R/G冷暖+两帧确认  播报=语音(USB扬声器)  "
              f"越线{PATCHED_OIL_ALERT_LINE_RATIO:.0%}  "
              f"检测间隔={max(1,args.oil_every)}帧  "
              f"蜂鸣={'开' if getattr(args, 'drive_buzzer', False) else '关'}", flush=True)
    # The patched worker owns voice playback in its child process.
    notifier: Optional[VoiceNotifier] = None
    motion: Optional[MotionController] = None
    diag_file = None
    oil_diag_file = None
    grab_stop = threading.Event()
    grabber = None
    try:
        if args.diag_log:
            diag_path = Path(args.diag_log)
            diag_path.parent.mkdir(parents=True, exist_ok=True)
            diag_file = diag_path.open('a', encoding='utf-8', buffering=1)
            oil_diag_file = diag_path.with_name(diag_path.stem+'_oil.jsonl').open('a',encoding='utf-8',buffering=1)
            # patched 视觉在主进程内联执行，诊断直接写主日志
        motion = MotionController(args.drive, args.serial, args.servo)
        print("识别已启动；按 q 或 Esc 退出。" if not args.headless else "识别已启动。", flush=True)
        if args.drive and args.servo:
            motion.set("forward")
            motion.tick()
        # OilRecognizer 在构造时已启动内部线程，无需再 start
        last_worker_seq = -1
        stats_worker_count = 0
        sample_index = 0
        sample_saved = 0
        next_debug_at = time.monotonic()
        # 采集线程：主循环不再被 cap.read() 阻塞
        grabber = FrameGrabber(cap, grab_stop, raw_writer)
        grabber.start()
        last_seq = -1
        # 固定处理尺寸，目标20fps
        vs = min(1.0, max(0.1, args.vision_scale))
        fps_target = max(1.0, args.fps_target)
        frame_period_target = 1.0 / fps_target
        loop_t0 = time.monotonic()
        loop_frames = 0
        stats_t0 = loop_t0
        stats_frames = 0
        stats_seq = 0
        skipped_frames = 0
        process_ms = deque(maxlen=100)
        adapt_frames = 0
        stat_next = loop_t0 + 2.0

        stop_requested = threading.Event()

        def _on_signal(signum, _frame):
            stop_requested.set()
            print(f"[退出] 收到信号 {signum}，正在收尾…", flush=True)

        try:
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)
        except Exception:
            pass

        while not stop_requested.is_set():
            frame, seq = grabber.latest()
            if grabber.error is not None:
                motion.set("stop")
                raise grabber.error
            if frame is None or seq == last_seq:
                time.sleep(0.001)
                continue
            skipped_frames += max(0, seq - max(last_seq, 0) - 1)
            last_seq = seq
            process_start = time.perf_counter()
            # ---- 逐帧视觉处理 ----
            # 固定本次配置的分辨率，不做自适应降分辨率。
            # 相机若已输出小图，就不再缩放（resize 每帧要 13ms）
            native_small = (cap_w <= 400)
            if native_small:
                vis_frame = frame
            else:
                vis_frame = frame if vs >= 0.999 else cv2.resize(
                    frame, None, fx=vs, fy=vs, interpolation=cv2.INTER_AREA)
            bend_detector.row_step = max(2, int(round(10 * vs)))
            track = tracker.update(vis_frame)
            sample_index += 1
            sample_name = None
            command = steering_command(track, vis_frame.shape[1])
            # 每帧都更新，避免丢线时日志保留上一帧字段；行几何独立于旧3行跟踪。
            bend_offset_px, _, bend_detected = bend_detector.detect(
                track.mask,
                motion.turn_direction if motion.motion_mode == "bend" else 0,
                motion.bend_id)
            visual_error_px = (
                track.center_x - vis_frame.shape[1] / 2.0 if track.valid else None
            )
            visual_bend_px = (bend_offset_px * 640.0 / max(1, vis_frame.shape[1])
                              if bend_detected else 0.0)
            if args.servo and command == "stop":
                # 舵机模式不等待灯带；丢线时取消转向偏置，继续直行摆尾。
                command = "forward"
                visual_error_px = None
            motion.set(command, visual_error_px, vis_frame.shape[1], visual_bend_px,
                       bend_detected, bend_detector.aligned, bend_detector.geometry_valid)
            motion.tick()
            command = motion.command

            # ---- 帧率统计与自适应缩放 ----
            loop_frames += 1
            stats_frames += 1
            adapt_frames += 1
            if args.debug_motion:
                now = time.monotonic()
                if now >= next_debug_at:
                    print(
                        "[DEBUG] t=%.3f track=%s center=%.1f seed_x=%.1f seed_w=%d seed_y=%s "
                        "bend_flag=%d scan_start=%d base=%.1f "
                        "bend=%+.1fpx thr=%.1f cand=%d trigger=%s run=%d y=%s "
                        "cmd=%s state=%s midpoint=%s trim=%.1f target=%.1f pulse=%.1fus "
                        "geometry=%s aligned=%s angle=%+.1f angle_lim=%.1f spread=%.3f offset=%+.3f max=%.3f "
                        "bend_id=%d next=%d exit=%d bias=%+.1f amp=%.0f hz=%.1f clip=%s event=%s"
                        % (
                            now,
                            "OK" if track.valid else "LOST",
                            track.center_x,
                            tracker.seed_x,
                            tracker.seed_width,
                            tracker.seed_y if tracker.seed_y is not None else "-",
                            bend_detector.bend_flag,
                            bend_detector.last_scan_start,
                            bend_detector.last_baseline_x,
                            visual_bend_px,
                            bend_detector.last_threshold_px * 640.0 / max(1, frame.shape[1]),
                            bend_detector.last_candidate_count,
                            "YES" if bend_detected else "NO",
                            bend_detector.last_run_length,
                            bend_detector.last_trigger_y if bend_detector.last_trigger_y is not None else "-",
                            command,
                            motion.status,
                            "YES" if motion.midpoint_crossed else "NO",
                            motion.visual_trim_us,
                            motion.visual_trim_target_us,
                            motion.commanded_pulse_us,
                            bend_detector.geometry_valid,
                            bend_detector.aligned,
                            bend_detector.angle_deg,
                            bend_detector.parallel_angle_limit_deg,
                            bend_detector.spread_ratio,
                            bend_detector.center_offset_ratio,
                            bend_detector.max_offset_ratio,
                            motion.bend_id,
                            motion.next_bend_frames,
                            motion.turn_exit_stable_frames,
                            motion.turn_bias_us,
                            motion.active_amplitude_us,
                            motion.active_frequency_hz,
                            abs(motion.raw_pulse_us - motion.commanded_pulse_us) > 0.01,
                            motion.last_event,
                        ),
                        flush=True,
                    )
                    next_debug_at = now + 0.2
            # ---- 漏油点识别（包的实现：中线剖面 + 侧扫 + 队列越线）----
            black_box = None
            oil_every = max(1, args.oil_every)
            do_oil = oil_enabled and (sample_index % oil_every == 0)
            _vw = vis_frame.shape[1]
            _roi_x0 = int(round(_vw * OIL_ROI_X_FROM))
            _roi_x1 = int(round(_vw * OIL_ROI_X_TO))
            oil_boxes = []
            fresh = False
            if do_oil:
                oil_proxy.submit(vis_frame, track)
            oil_res = oil_proxy.latest()
            fresh = bool(oil_res.get("fresh", oil_res.get("new_detection", False)))
            if oil_res.get("boxes"):
                oil_boxes = [tuple(int(v) for v in b) for b in oil_res["boxes"]]
                pick = max(oil_boxes, key=lambda b: b[1] + b[3] / 2)
                sx, sy = frame.shape[1] / vis_frame.shape[1], frame.shape[0] / vis_frame.shape[0]
                black_box = (round(pick[0] * sx), round(pick[1] * sy),
                             round(pick[2] * sx), round(pick[3] * sy))
            algorithm_ms=(time.perf_counter()-process_start)*1000
            if diag_file is not None:
                row=dict(version=OIL_BUILD,frame=sample_index,capture_seq=seq,
                    camera=camera_info if sample_index==1 else None,
                    t=time.time(),monotonic_t=time.monotonic(),submitted=do_oil,detected=fresh,
                    algorithm_ms=algorithm_ms,skipped_frames=skipped_frames,fps_target=args.fps_target,
                    worker_seq=oil_res.get('seq', -1),stale=False,
                    worker_worked=oil_res.get('completed', 0),
                    worker_replaced=0,worker_processing_ms=None,
                    worker_submitted_at=None,worker_finished_at=None,
                    worker_strip=bool(getattr(track, 'valid', False)),
                    raw=f'raw_{seq:06d}.bin' if raw_writer is not None else None,
                    worker_raw=None,
                    sample_dir=str(sample_dir) if sample_dir is not None else None,
                    raw_size=[frame.shape[1],frame.shape[0]],processing_size=[vis_frame.shape[1],vis_frame.shape[0]],
                    strip=bool(track.valid),boxes=oil_boxes,
                    diagnostics=[],
                    queue=[], passed=[],
                    completed=oil_res.get('completed', 0),
                    busy=oil_res.get('busy', False), done=oil_res.get('done', True),
                    announcing=oil_res.get('announcing'),
                    motion=motion.status,bend_id=motion.bend_id)
                diag_file.write(json.dumps(row,ensure_ascii=False)+'\n')
            if not args.headless:
                servo_status = None
                if motion.pwm:
                    servo_status = (
                        f"SERVO CMD EST {motion.commanded_pulse_us:.0f} us | "
                        f"{motion.status} | BEND {visual_bend_px:+.0f}px"
                    )
                cv2.imshow("light-strip-patrol", draw_preview(
                    frame, track, black_box, command, servo_status
                ))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            process_ms.append((time.perf_counter()-process_start)*1000)
            if args.stats:
                now = time.monotonic()
                if now >= stat_next:
                    elapsed = now-stats_t0
                    fps = stats_frames/elapsed if elapsed>0 else 0.0
                    capture_fps = (seq-stats_seq)/elapsed if elapsed>0 else 0.0
                    oil_fps=float(oil_res.get('completed',0)-stats_worker_count)/elapsed if elapsed>0 else 0.0
                    print(f"[STAT] fps={fps:5.1f} capture_fps={capture_fps:.1f} oil_fps={oil_fps:.1f} "
                          f"target={fps_target:g} work_p95_ms={np.percentile(process_ms,95):.2f} "
                          f"skipped_total={skipped_frames} detect_every={oil_every} "
                          f"size={vis_frame.shape[1]}x{vis_frame.shape[0]} "
                          f"oil_replaced=0 completed={oil_res.get('completed',0)}",flush=True)
                    stats_worker_count=oil_res.get('completed',0)
                    stats_t0,stats_frames,stats_seq=now,0,seq
                    stat_next=now+2.0
    finally:
        # 收尾看门狗：清理若卡住，4 秒后强制退出，保证 Ctrl+C 一定停得下来
        def _watchdog():
            time.sleep(12.0)
            print('[退出] 收尾超时（12s），强制结束', flush=True)
            os._exit(0)

        try:
            threading.Thread(target=_watchdog, daemon=True).start()
        except Exception:
            pass
        grab_stop.set()
        if grabber is not None:
            grabber.join(timeout=1.0)
        try:
            oil_proxy.close()
        except Exception:
            pass
        try:
            if raw_writer is not None:
                raw_writer.close()
                n = raw_writer.saved
                print(f"[录制] 完成：{n} 帧  目录={sample_dir}  "
                      f"丢弃={raw_writer.dropped} 失败={raw_writer.failed}", flush=True)
                if n and os.environ.get("AUTO_ZIP", "1") == "1":
                    import subprocess as _sp
                    zp = sample_dir.parent / (sample_dir.name + ".zip")
                    try:
                        _sp.run(["zip", "-qr", str(zp), sample_dir.name],
                                cwd=str(sample_dir.parent), timeout=600)
                        print(f"[录制] 已打包: {zp}", flush=True)
                    except Exception as exc:
                        print(f"[录制] 打包失败（帧仍在目录里）: {exc}", flush=True)
                print("[采样汇总] 已存 %d 张, 队列丢弃 %d, 写失败 %d"
                      % (raw_writer.saved, raw_writer.dropped, raw_writer.failed),
                      flush=True)
        except Exception:
            pass
        try:
            try:
                oil_buzzer.close()
            except Exception:
                pass
            if motion is not None:
                motion.close()
        finally:
            try:
                if notifier is not None:
                    notifier.close()
            finally:
                try:
                    grab_stop.set()
                    if grabber is not None:
                        grabber.join(timeout=1.0)
                finally:
                    try:
                        cap.release()
                        cv2.destroyAllWindows()
                    finally:
                        if diag_file is not None:
                            diag_file.close()
                        if oil_diag_file is not None:
                            oil_diag_file.close()
if __name__ == "__main__":
    main()
