"""语音播报器：接口与 v3.1.0 的 OilBuzzer 完全一致，把三声蜂鸣换成播放一段语音。

适配点（对应 oil_runtime.OilPointQueue.update 的用法）：
    buzzer.error        读写；出错时 main 会抛异常
    buzzer.busy         bool
    buzzer.done         threading.Event，播完置位
    buzzer.beep(3)      返回是否接受本次播报请求

播放：paplay 输出到免驱 USB 扬声器（自动找带 USB 的 sink，找不到就用系统默认）。
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time


def _find_usb_sink() -> str:
    """返回 USB 扬声器的 sink 名；没找到返回空串（用默认 sink）。"""
    exe = shutil.which("pactl")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "list", "short", "sinks"],
                             capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return ""
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and "usb" in parts[1].lower():
            return parts[1]
    return ""


class VoiceBuzzer:
    """播报一段 MP3，替代 BCM18 三声蜂鸣。"""

    def __init__(self, audio_path, enabled: bool = True, cooldown: float = 0.0,
                 sink: str = "", volume: float = 1.0):
        self.audio_path = str(audio_path)
        self.enabled = bool(enabled)
        self.cooldown = float(cooldown)
        self.sink = sink or _find_usb_sink()
        self.volume = float(volume)
        self.error = None
        self.busy = False
        self.done = threading.Event()
        self.last = 0.0
        self.plays = 0
        self._lock = threading.Lock()
        self._closed = False

    # ---- 对外接口 ----
    def beep(self, times: int = 3, on: float = 0.15, off: float = 0.10) -> bool:
        """接受一次播报请求；语音只放一遍（times 仅作兼容）。"""
        if not self.enabled or self._closed or self.busy:
            return False
        now = time.monotonic()
        if now - self.last < self.cooldown:
            return False
        self.last = now
        self.done.clear()
        self.busy = True
        threading.Thread(target=self._play, daemon=True).start()
        return True

    def close(self) -> None:
        self._closed = True
        self.busy = False
        self.done.set()

    # ---- 内部 ----
    def _player(self):
        paplay = shutil.which("paplay")
        if paplay:
            cmd = [paplay]
            if self.sink:
                cmd.append(f"--device={self.sink}")
            cmd.append(self.audio_path)
            return cmd
        pw = shutil.which("pw-play")
        if pw:
            cmd = [pw]
            if self.sink:
                cmd.append(f"--target={self.sink}")
            cmd.append(self.audio_path)
            return cmd
        return None

    def _play(self) -> None:
        try:
            cmd = self._player()
            if cmd is None:
                raise RuntimeError("没有 paplay/pw-play，无法播放语音")
            subprocess.run(cmd, timeout=15, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.plays += 1
        except Exception as exc:            # 播放失败不阻塞识别，只记录
            self.error = exc
        finally:
            self.busy = False
            self.done.set()
