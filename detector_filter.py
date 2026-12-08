"""候选框过滤：丢掉灯带边缘的细长条，只保留像圆片的框。

背景：v3.1.0 会把宽 2 像素、高 24 像素的灯带边缘也判成 black，
      这类候选既会误播报，又会制造大量身份拖慢光流。
"""

MIN_W = 5          # 320x240 下圆片至少 5 像素宽
MIN_H = 5
MIN_AREA = 40
MAX_ASPECT = 3.0   # 长宽比超过 3 的一律当细条


class FilteredDetector:
    """包一层 DiscDetector，只改输出候选，不改判色与几何逻辑。"""

    def __init__(self, inner, min_w=MIN_W, min_h=MIN_H,
                 min_area=MIN_AREA, max_aspect=MAX_ASPECT):
        self.inner = inner
        self.min_w = min_w
        self.min_h = min_h
        self.min_area = min_area
        self.max_aspect = max_aspect
        self.dropped = 0

    def _ok(self, b):
        _x, _y, w, h = b
        if w < self.min_w or h < self.min_h:
            return False
        if w * h < self.min_area:
            return False
        if max(w, h) / max(1.0, min(w, h)) > self.max_aspect:
            return False
        return True

    def find_candidates(self, frame, track):
        boxes = self.inner.find_candidates(frame, track)
        keep = [b for b in boxes if self._ok(b)]
        self.dropped += len(boxes) - len(keep)
        dec = getattr(self.inner, "decisions", None)
        if isinstance(dec, dict):
            filtered = {b: dec.get(b, {}) for b in keep}
            dec.clear()
            dec.update(filtered)
        return keep

    @property
    def decisions(self):
        return getattr(self.inner, "decisions", {})

    @property
    def diagnostics(self):
        return getattr(self.inner, "diagnostics", [])

    @property
    def new_detection(self):
        return getattr(self.inner, "new_detection", False)
