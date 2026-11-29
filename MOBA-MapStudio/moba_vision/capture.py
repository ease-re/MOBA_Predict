from __future__ import annotations

import queue
import subprocess
import threading
import time
import ctypes
from ctypes import wintypes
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


class AdbDeviceFrameSource:
    """Read a persistent ADB PNG stream, retaining only its newest frame."""

    kind = "device"
    PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
    PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"

    def __init__(self, adb_path: str | Path, serial: str, timeout_s: float = 6.0):
        self.adb_path = Path(adb_path)
        self.serial = str(serial)
        self.timeout_s = float(timeout_s)
        self._start_time = time.monotonic()
        self.name = f"Android device {self.serial}"
        if not self.adb_path.is_file():
            raise RuntimeError(f"未找到 adb.exe：{self.adb_path}")
        if not self.serial:
            raise RuntimeError("没有指定已授权的 Android 设备。")
        self._frames: queue.Queue[tuple[bytes, float]] = queue.Queue(maxsize=1)
        self._stopping = threading.Event()
        self._reader_error: str | None = None
        command = [
            str(self.adb_path),
            "-s", self.serial,
            "exec-out", "sh", "-c",
            "while true; do /system/bin/screencap -p; done",
        ]
        self._process = subprocess.Popen(
            command,
            cwd=str(self.adb_path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if self._process.stdout is None:
            self._process.terminate()
            raise RuntimeError("无法打开 ADB 手机画面流。")
        self._reader = threading.Thread(target=self._read_stream, name="adb-frame-reader", daemon=True)
        self._reader.start()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        try:
            png, captured_at = self._frames.get(timeout=self.timeout_s)
        except queue.Empty:
            if self._reader_error:
                raise RuntimeError(self._reader_error)
            if self._process.poll() is not None:
                raise RuntimeError("ADB 手机画面流已结束。请检查 USB 连接和调试授权。")
            raise RuntimeError("等待手机画面超时。请检查 USB 连接和调试授权。")
        encoded = np.frombuffer(png, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB 返回的手机画面不是有效 PNG。请重新授权 USB 调试后再连接。")
        return True, frame, captured_at

    def _publish(self, png: bytes) -> None:
        item = (png, time.monotonic() - self._start_time)
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self._frames.put_nowait(item)
        except queue.Full:
            pass

    def _read_stream(self) -> None:
        if self._process.stdout is None:
            return
        buffer = bytearray()
        try:
            while not self._stopping.is_set():
                chunk = self._process.stdout.read(65536)
                if not chunk:
                    break
                buffer.extend(chunk)
                while True:
                    start = buffer.find(self.PNG_SIGNATURE)
                    if start < 0:
                        keep = len(self.PNG_SIGNATURE) - 1
                        if len(buffer) > keep:
                            del buffer[:-keep]
                        break
                    if start:
                        del buffer[:start]
                    end = buffer.find(self.PNG_END, len(self.PNG_SIGNATURE))
                    if end < 0:
                        if len(buffer) > 32 * 1024 * 1024:
                            del buffer[:-len(self.PNG_SIGNATURE)]
                        break
                    packet_end = end + len(self.PNG_END)
                    self._publish(bytes(buffer[:packet_end]))
                    del buffer[:packet_end]
        except Exception as exc:
            if not self._stopping.is_set():
                self._reader_error = f"读取 ADB 手机画面流失败：{exc}"
        finally:
            if not self._stopping.is_set() and self._process.poll() is not None and not self._reader_error:
                self._reader_error = "ADB 手机画面流意外结束。请检查 USB 连接和调试授权。"

    def release(self) -> None:
        self._stopping.set()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
        if self._process.stdout is not None:
            try:
                self._process.stdout.close()
            except Exception:
                pass
        if self._reader.is_alive():
            self._reader.join(timeout=0.5)


class WindowFrameSource:
    kind = "window"

    def __init__(
        self,
        title_substring: str = "MOBA-VISION-PHONE",
        wait_timeout_s: float = 15.0,
        host_hwnd: int | None = None,
    ):
        import mss

        self.gw = None
        self.title_substring = title_substring
        self.mss = mss.mss()
        self.name = title_substring
        self._start_time = time.monotonic()
        self._window = None
        self._host_hwnd = int(host_hwnd) if host_hwnd else None
        self._user32 = None
        if self._host_hwnd is not None:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.IsWindow.argtypes = (ctypes.c_void_p,)
            self._user32.IsWindow.restype = ctypes.c_int
            self._user32.GetClientRect.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.RECT))
            self._user32.GetClientRect.restype = ctypes.c_int
            self._user32.ClientToScreen.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.POINT))
            self._user32.ClientToScreen.restype = ctypes.c_int
            if not self._user32.IsWindow(ctypes.c_void_p(self._host_hwnd)):
                raise RuntimeError("手机投屏区域已关闭，请重新连接投屏。")
        else:
            import pygetwindow as gw

            self.gw = gw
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
        if self.gw is None:
            self._window = None
            return
        matches = [
            w
            for w in self.gw.getWindowsWithTitle(self.title_substring)
            if getattr(w, "visible", True) and w.width > 160 and w.height > 100
        ]
        self._window = matches[0] if matches else None

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._host_hwnd is not None and self._user32 is not None:
            rect = wintypes.RECT()
            origin = wintypes.POINT(0, 0)
            hwnd = ctypes.c_void_p(self._host_hwnd)
            if not self._user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return False, None, time.monotonic() - self._start_time
            if not self._user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                return False, None, time.monotonic() - self._start_time
            left, top = int(origin.x), int(origin.y)
            width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)
        else:
            if self._window is None or not self._window.visible:
                self._refresh_window()
            if self._window is None:
                return False, None, time.monotonic() - self._start_time
            left, top = int(self._window.left), int(self._window.top)
            width, height = int(self._window.width), int(self._window.height)
        if width <= 2 or height <= 2:
            return False, None, time.monotonic() - self._start_time
        monitor = {"left": left, "top": top, "width": width, "height": height}
        shot = np.asarray(self.mss.grab(monitor))
        frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        return True, frame, time.monotonic() - self._start_time

    def release(self) -> None:
        try:
            self.mss.close()
        except Exception:
            pass




