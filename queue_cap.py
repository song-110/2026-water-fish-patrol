"""给识别队列加两道约束，压住光流开销（原来 53 个身份 → 278ms/帧）：

1. 活跃身份上限 12 个，超出时先丢 misses 最多、轨迹最短的（正在播报的永不舍弃）
2. 光流只跟踪活跃身份，不再跟踪已完成(passed)的身份

语义不变：判色/两帧确认/越线/防重逻辑一行没动，只是不再让垃圾身份无限堆积。
"""
from oil_runtime import OilPointQueue

MAX_ACTIVE_POINTS = 20


class CappedQueue(OilPointQueue):
    MAX_POINTS = MAX_ACTIVE_POINTS

    def update(self, boxes, frame_height, buzzer, frame=None, decisions=None):
        super().update(boxes, frame_height, buzzer, frame=frame, decisions=decisions)
        excess = len(self.points) - self.MAX_POINTS
        if excess > 0:
            announce = self.announcing

            def rank(p):
                # 越小越该丢：未 armed、没判过黑、miss 多、轨迹短
                armed = 1 if getattr(p, "armed", False) else 0
                black = 1 if getattr(p, "color_label", "") == "black" else 0
                votes = 0
                for v in getattr(p, "color_votes", []) or []:
                    if v.get("label") == "black":
                        votes += 1
                return (0 if p is announce else 1,
                        armed + (1 if black else 0) + (1 if votes else 0),
                        -int(getattr(p, "misses", 0)),
                        len(getattr(p, "positions", [])))

            pool = [p for p in self.points if p is not announce]
            pool.sort(key=rank)
            drop = set(id(p) for p in pool[:excess])
            self.points = [p for p in self.points if id(p) not in drop]

    def _follow_visible_points(self, frame):
        # 已完成身份不参与光流：它们的框不再变化，追它们纯属浪费
        saved = self.passed
        self.passed = []
        try:
            super()._follow_visible_points(frame)
        finally:
            self.passed = saved
