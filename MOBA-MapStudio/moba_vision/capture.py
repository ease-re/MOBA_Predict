from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np


class VideoFrameSource:
    kind = "video"

    def __init__(self, path: Path, loop: bool = False):
        self.path = Path(path)
        self.loop = loop
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise RuntimeError(f"无法打开视频: {self.path}")
        self.native_fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 30.0)
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.name = self.path.name
        self._frame_index = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self.capture.read()
        if not ok and self.loop:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        timestamp = self._frame_index / max(1e-6, self.native_fps)
        if ok:
            self._frame_index += 1
        return bool(ok), frame, timestamp

    def release(self) -> None:
        self.capture.release()


class WindowFrameSource:
    kind = "window"

    def __init__(self, title_substring: str = "MOBA-VISION-PHONE", wait_timeout_s: float = 15.0):
        import mss
        import pygetwindow as gw

        self.gw = gw
        self.title_substring = title_substring
        self.mss = mss.mss()
        self.name = title_substring
        self._window = None
        deadline = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            self._refresh_window()
            if self._window is not None:
                break
            time.sleep(0.25)
        if self._window is None:
            raise RuntimeError(
                "没有找到投屏窗口。请先点击“连接手机”，并确保手机已开启 USB 调试。"
            )

    def _refresh_window(self) -> None:
        matches = [
            w
            for w in self.gw.getWindowsWithTitle(self.title_substring)
            if getattr(w, "visible", True) and w.width > 160 and w.height > 100
        ]
        self._window = matches[0] if matches else None

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._window is None or not self._window.visible:
            self._refresh_window()
        if self._window is None:
            return False, None, time.monotonic()
        left, top = int(self._window.left), int(self._window.top)
        width, height = int(self._window.width), int(self._window.height)
        if width <= 2 or height <= 2:
            return False, None, time.monotonic()
        monitor = {"left": left, "top": top, "width": width, "height": height}
        shot = np.asarray(self.mss.grab(monitor))
        frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        return True, frame, time.monotonic()

    def release(self) -> None:
        try:
            self.mss.close()
        except Exception:
            pass




