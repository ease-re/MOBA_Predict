from pathlib import Path
import time
import cv2
from PyQt6.QtCore import QThread, pyqtSignal


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("无法打开视频，请检查文件格式和路径。")
    return cap


def video_info(path):
    cap = open_video(path)
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("视频没有可读取的画面。")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 < fps < 1000 or count <= 0:
            raise ValueError("无法读取视频帧率或总帧数。")
        return frame, fps, count
    finally:
        cap.release()


def read_frame(path, index):
    cap = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


class VideoWorker(QThread):
    batch = pyqtSignal(object)
    preview = pyqtSignal(object, int)
    backend = pyqtSignal(str)
    progress = pyqtSignal(int, float)
    failed = pyqtSignal(str)
    completed = pyqtSignal(bool, float)

    def __init__(self, path, roi, fps, count, interval, device="auto", parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.roi = tuple(roi)
        self.fps = fps
        self.count = count
        self.interval = interval
        self.device = device

    def run(self):
        from vision_rt import FrameTracker
        cap = None
        start = time.perf_counter()
        cancelled = False
        pending = []
        try:
            cap = open_video(self.path)
            stride = max(1, round(self.interval*self.fps))
            tracker = FrameTracker(self.fps, self.device, stride)
            self.backend.emit(tracker.matcher.device)
            x,y,w,h = self.roi
            index = 0
            last_preview = 0.0
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok:
                    if index < self.count-max(2,round(self.fps)):
                        raise ValueError(f"无法读取第 {index} 帧。")
                    break
                if x+w > frame.shape[1] or y+h > frame.shape[0]:
                    raise ValueError("视频画面尺寸发生变化，固定小地图区域已失效。")
                keyframe = index % stride == 0
                heroes = tracker.process(frame[y:y+h,x:x+w], detect_now=keyframe)
                pending.append({"frame":index, "time_seconds":round(index/self.fps,3),
                                "keyframe":keyframe, "heroes":heroes})
                now = time.perf_counter()
                if len(pending) >= 30 or now-last_preview >= .3:
                    self.batch.emit(pending)
                    pending = []
                    self.preview.emit(frame,index)
                    self.progress.emit(min(999,round((index+1)/self.count*1000)),now-start)
                    last_preview = now
                index += 1
            cancelled = self.isInterruptionRequested()
        except Exception as exc:
            self.failed.emit(str(exc))
            cancelled = True
        finally:
            if pending:
                self.batch.emit(pending)
            if cap is not None:
                cap.release()
            self.completed.emit(cancelled,time.perf_counter()-start)


class LiveVideoWorker(QThread):
    """Paced, causal decoding and recognition. No future frames enter the tracker."""
    live_frame = pyqtSignal(object, object, float, float)
    backend = pyqtSignal(str)
    failed = pyqtSignal(str)
    completed = pyqtSignal(bool, float)

    def __init__(self, path, roi, fps, count, interval, device="auto", parent=None):
        super().__init__(parent)
        import threading
        self.path = Path(path)
        self.roi = tuple(roi)
        self.fps = fps
        self.count = count
        self.interval = interval
        self.device = device
        self.gate = threading.Event()
        self.gate.set()
        self.slots = threading.Semaphore(2)

    def set_paused(self, paused):
        if paused:
            self.gate.clear()
        else:
            self.gate.set()

    def acknowledge(self):
        self.slots.release()

    def _wait_for_frame(self, deadline):
        while not self.isInterruptionRequested():
            if not self.gate.is_set():
                paused_at = time.monotonic()
                while not self.gate.wait(.02):
                    if self.isInterruptionRequested():
                        return None
                deadline += time.monotonic()-paused_at
                continue
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                return deadline
            time.sleep(min(.01,remaining))
        return None

    def run(self):
        from vision_rt import FrameTracker
        cap = None
        started = time.perf_counter()
        cancelled = False
        try:
            cap = open_video(self.path)
            stride = max(1,round(self.interval*self.fps))
            tracker = FrameTracker(self.fps,self.device,stride)
            self.backend.emit(tracker.matcher.device)
            x,y,w,h = self.roi
            clock = time.monotonic()
            work_seconds = 0.0
            index = 0
            while not self.isInterruptionRequested():
                deadline = clock+index/self.fps
                adjusted = self._wait_for_frame(deadline)
                if adjusted is None:
                    break
                clock += adjusted-deadline
                # Bound queued images so a slow UI cannot accumulate future frames.
                while not self.slots.acquire(timeout=.02):
                    if self.isInterruptionRequested():
                        break
                else:
                    if self.isInterruptionRequested():
                        self.slots.release()
                        break
                    t = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        self.slots.release()
                        if index < self.count-max(2,round(self.fps)):
                            raise ValueError(f"无法读取第 {index} 帧。")
                        break
                    if x+w > frame.shape[1] or y+h > frame.shape[0]:
                        self.slots.release()
                        raise ValueError("视频画面尺寸变化，固定小地图区域已失效。")
                    keyframe = index % stride == 0
                    heroes = tracker.process(frame[y:y+h,x:x+w],detect_now=keyframe)
                    work_seconds += time.perf_counter()-t
                    row = {"frame":index,"time_seconds":round(index/self.fps,3),
                           "keyframe":keyframe,"heroes":heroes}
                    lag = max(0.0,time.monotonic()-(clock+index/self.fps))
                    self.live_frame.emit(frame,row,(index+1)/max(work_seconds,.001),lag)
                    index += 1
                    continue
                break
            cancelled = self.isInterruptionRequested()
        except Exception as exc:
            self.failed.emit(str(exc))
            cancelled = True
        finally:
            if cap is not None:
                cap.release()
            self.completed.emit(cancelled,time.perf_counter()-started)
