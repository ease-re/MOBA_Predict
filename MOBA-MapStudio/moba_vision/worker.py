from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .capture import AdbDeviceFrameSource, VideoFrameSource, WindowFrameSource
from .config import AppConfig
from .pipeline import AnalysisEngine, SessionLogger


class AnalysisWorker(QThread):
    analysis_ready = pyqtSignal(object)
    error = pyqtSignal(str)
    stream_finished = pyqtSignal()
    session_ready = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, source_spec: dict, config: AppConfig, parent=None):
        super().__init__(parent)
        self.source_spec = dict(source_spec)
        self.config = config
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._session_dir: str | None = None

    def toggle_pause(self) -> bool:
        if self._pause_event.is_set():
            self._pause_event.clear()
            return False
        self._pause_event.set()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def run(self) -> None:
        source = None
        logger = None
        try:
            source_type = self.source_spec.get("type", "video")
            if source_type == "video":
                source = VideoFrameSource(
                    Path(self.source_spec["path"]),
                    loop=bool(self.source_spec.get("loop", False)),
                )
            elif source_type == "device":
                self.status.emit("正在锁定手机画面（ADB 直连）...")
                source = AdbDeviceFrameSource(
                    self.source_spec.get("adb_path", ""),
                    self.source_spec.get("serial", ""),
                    timeout_s=float(self.source_spec.get("timeout_s", 6.0)),
                )
            elif source_type == "window":
                self.status.emit("正在读取固定嵌入的投屏画面...")
                source = WindowFrameSource(
                    self.source_spec.get("title", "MOBA-VISION-PHONE"),
                    wait_timeout_s=float(self.source_spec.get("wait_timeout_s", 15.0)),
                    host_hwnd=self.source_spec.get("host_hwnd"),
                )
            else:
                raise ValueError(f"未知输入源: {source_type}")

            engine = AnalysisEngine(self.config)
            logger = SessionLogger(self.config, enabled=bool(self.config.session_logging))
            if logger.base_dir is not None:
                self._session_dir = str(logger.base_dir)
                self.session_ready.emit(self._session_dir)

            next_video_sample = 0.0
            previous_source_time = -1.0
            self.status.emit("分析已启动")
            frame_index = 0
            processed = 0
            start_wall = time.perf_counter()

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self.status.emit("已暂停")
                    time.sleep(0.05)
                    start_wall = time.perf_counter() - processed / max(1, self.config.target_fps)
                    continue

                ok, frame, source_time = source.read()
                if not ok or frame is None:
                    break
                frame_index += 1
                if source.kind == "video":
                    # Sample against a time grid instead of an integer frame
                    # stride. For 30 fps video and a 20 fps target, integer
                    # skipping would silently reduce analysis to 15 fps.
                    if previous_source_time >= 0.0 and source_time + 1e-6 < previous_source_time:
                        engine.reset()
                        next_video_sample = source_time
                    previous_source_time = source_time
                    if source_time + 1e-6 < next_video_sample:
                        continue
                    interval = 1.0 / max(1, int(self.config.target_fps))
                    next_video_sample += interval
                    while next_video_sample <= source_time:
                        next_video_sample += interval

                analysis = engine.process(frame, frame_index, source_time)
                logger.log(analysis)
                self.analysis_ready.emit(analysis)
                processed += 1

                target_elapsed = processed / max(1.0, float(self.config.target_fps))
                sleep_s = target_elapsed - (time.perf_counter() - start_wall)
                if sleep_s > 0:
                    time.sleep(min(0.2, sleep_s))
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            if source is not None:
                source.release()
            if logger is not None:
                logger.close()
            if self._session_dir:
                self.session_ready.emit(self._session_dir)
            self.stream_finished.emit()
