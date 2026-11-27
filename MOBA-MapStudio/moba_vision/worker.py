from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .capture import VideoFrameSource, WindowFrameSource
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
            elif source_type == "window":
                self.status.emit("正在寻找投屏窗口...")
                source = WindowFrameSource(
                    self.source_spec.get("title", "MOBA-VISION-PHONE"),
                    wait_timeout_s=float(self.source_spec.get("wait_timeout_s", 15.0)),
                )
            else:
                raise ValueError(f"未知输入源: {source_type}")

            engine = AnalysisEngine(self.config)
            logger = SessionLogger(self.config, enabled=bool(self.config.session_logging))
            if logger.base_dir is not None:
                self._session_dir = str(logger.base_dir)
                self.session_ready.emit(self._session_dir)

            step = 1
            if source.kind == "video":
                step = max(1, round(float(getattr(source, "native_fps", 30.0)) / max(1, int(self.config.target_fps))))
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
                if frame_index % step != 0:
                    continue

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
