"""给识别子进程加轻量计时，定位 processing_ms 到底花在哪（设 OIL_PROFILE=1 才启用）。

统计四段：detector / queue.update / 快照构建(OilWorker 内部) / IPC 投递
每 2 秒打印一行到 stderr，随 run.log 一起落盘。
"""
import pathlib


def enable(rec):
    import functools
    import time

    stats = {"det": 0.0, "queue": 0.0, "late": 0.0, "n": 0, "ipc": 0.0}
    last = [time.monotonic()]

    det = rec.worker.detector
    orig_find = det.find_candidates

    @functools.wraps(orig_find)
    def find_candidates(frame, track):
        t0 = time.perf_counter()
        try:
            return orig_find(frame, track)
        finally:
            stats["det"] += time.perf_counter() - t0
            stats["n"] += 1

    det.find_candidates = find_candidates

    q = rec.worker.queue
    orig_update = q.update

    @functools.wraps(orig_update)
    def update(boxes, frame_height, buzzer, frame=None, decisions=None):
        t0 = time.perf_counter()
        try:
            return orig_update(boxes, frame_height, buzzer,
                               frame=frame, decisions=decisions)
        finally:
            stats["queue"] += time.perf_counter() - t0

    q.update = update

    def report(force=False):
        now = time.monotonic()
        if not force and now - last[0] < 2.0:
            return
        dt = now - last[0]
        n = max(1, stats["n"])
        print(f"[PROFILE] {dt:.1f}s 帧={stats['n']} "
              f"检测={stats['det']/n*1000:.1f}ms "
              f"队列={stats['queue']/n*1000:.1f}ms "
              f"IPC={stats['ipc']/n*1000:.1f}ms "
              f"处理至快照={stats['late']/n*1000:.1f}ms", flush=True)
        stats.update({"det": 0.0, "queue": 0.0, "late": 0.0, "ipc": 0.0, "n": 0})
        last[0] = now

    # 包住 latest()：快照构建 + 投递耗时
    orig_latest = rec.worker.latest

    @functools.wraps(orig_latest)
    def latest():
        t0 = time.perf_counter()
        r = orig_latest()
        stats["late"] += time.perf_counter() - t0
        report()
        return r

    rec.worker.latest = latest
    return report
