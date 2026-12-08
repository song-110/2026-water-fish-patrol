"""白平衡：每通道 99 分位当白点，把三通道拉齐（纯算法，无模型）。"""
from __future__ import annotations

import numpy as np


def white_balance(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float32)
    p99 = np.percentile(f.reshape(-1, 3), 99.0, axis=0) + 1e-6
    return np.clip(f * (p99.mean() / p99), 0, 255).astype(np.uint8)
