from pathlib import Path
import csv
import json
import time
import cv2
from PyQt6.QtCore import Qt, QRectF, QPointF, QTimer
from PyQt6.QtGui import QImage, QPainter, QColor, QPen
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QFrame, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QSplitter, QSlider, QDoubleSpinBox,
    QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView, QComboBox,
    QDialog, QDialogButtonBox, QMessageBox, QAbstractItemView
)
from hero_recognizer.locator import locate_minimap
from video import video_info, read_frame, VideoWorker, LiveVideoWorker, open_video
from playback import boxes_at


STYLE = """
QMainWindow, QWidget { background:#0a101a; color:#dce6f2; font-family:"Microsoft YaHei UI","Segoe UI"; font-size:13px; }
QFrame#Card { background:#101925; border:1px solid #233247; border-radius:12px; }
QLabel#Brand { font-size:25px; font-weight:700; color:#f2f7ff; }
QLabel#Muted { color:#8498b0; font-size:12px; }
QLabel#Title { color:#b9cce0; font-weight:700; }
QLabel#Status { color:#76e4c0; background:#142b2b; border:1px solid #245149; border-radius:10px; padding:6px 12px; }
QPushButton { background:#182435; border:1px solid #304159; border-radius:8px; padding:9px 13px; }
QPushButton:hover { background:#22334a; }
QPushButton#Primary { background:#00bde8; color:#061018; font-weight:700; border-color:#33d7ff; }
QPushButton:disabled { background:#111a27; color:#52647b; border-color:#202d3e; }
QTableWidget { background:#0b131f; alternate-background-color:#111c2a; gridline-color:#233247; border:0; selection-background-color:#17465a; }
QHeaderView::section { background:#182536; color:#a9bfd7; border:0; padding:8px; }
QProgressBar { background:#192536; border:0; border-radius:5px; height:10px; }
QProgressBar::chunk { background:#00bde8; border-radius:5px; }
QDoubleSpinBox { background:#111c2a; border:1px solid #304159; border-radius:6px; padding:6px; }
QSlider::groove:horizontal { height:4px; background:#26374b; border-radius:2px; }
QSlider::handle:horizontal { background:#36d6f5; width:14px; margin:-5px 0; border-radius:7px; }
"""


def to_qimage(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class Preview(QWidget):
    def __init__(self, placeholder="等待画面", parent=None):
        super().__init__(parent)
        self.picture = None
        self.boxes = []
        self.placeholder = placeholder
        self.setMinimumSize(160, 120)

    def set_frame(self, frame):
        self.boxes = []
        self.picture = to_qimage(frame) if frame is not None else None
        self.update()

    def set_boxes(self, boxes):
        self.boxes = boxes
        self.update()

    def image_rect(self):
        if self.picture is None or self.picture.isNull():
            return QRectF()
        size = self.picture.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                      size.width(), size.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#090f18"))
        if self.picture is None:
            painter.setPen(QColor("#637992"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            r = self.image_rect()
            painter.drawImage(r, self.picture)
            sx, sy = r.width()/self.picture.width(), r.height()/self.picture.height()
            colors = {"我方": "#55baff", "敌方": "#ff6262", "自身": "#70e69a"}
            for box, label, team, estimated in self.boxes:
                x1, y1, x2, y2 = box
                target = QRectF(r.x()+x1*sx, r.y()+y1*sy, (x2-x1)*sx, (y2-y1)*sy)
                color = QColor(colors.get(team, "#ffe28a"))
                pen = QPen(color, 2)
                if estimated:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(target)
                text = label + (" ≈" if estimated else "")
                text_rect = painter.fontMetrics().boundingRect(text)
                tw, th = text_rect.width()+8, text_rect.height()+6
                tx = min(max(r.left(), target.left()), max(r.left(), r.right()-tw))
                ty = max(r.top(), target.top()-th)
                painter.fillRect(QRectF(tx, ty, tw, th), QColor("#101925"))
                painter.setPen(color)
                painter.drawText(QRectF(tx+4, ty, tw-8, th), Qt.AlignmentFlag.AlignVCenter, text)


class RoiCanvas(Preview):
    def __init__(self, frame, roi=None):
        super().__init__()
        self.set_frame(frame)
        self.setMinimumSize(640, 380)
        self.selection = QRectF()
        self.start_point = None
        if roi:
            x, y, w, h = roi
            self.selection = QRectF(x, y, w, h)

    def image_point(self, pos):
        r = self.image_rect()
        x = min(max(pos.x(), r.left()), r.right())
        y = min(max(pos.y(), r.top()), r.bottom())
        return QPointF((x-r.left())/r.width()*self.picture.width(),
                       (y-r.top())/r.height()*self.picture.height())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.image_rect().contains(event.position()):
            self.start_point = self.image_point(event.position())
            self.selection = QRectF(self.start_point, self.start_point)
            self.update()

    def mouseMoveEvent(self, event):
        if self.start_point is not None:
            self.selection = QRectF(self.start_point, self.image_point(event.position())).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.start_point is not None:
            self.selection = QRectF(self.start_point, self.image_point(event.position())).normalized()
            self.start_point = None
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.selection.isEmpty():
            return
        r = self.image_rect()
        sx, sy = r.width()/self.picture.width(), r.height()/self.picture.height()
        s = self.selection
        target = QRectF(r.x()+s.x()*sx, r.y()+s.y()*sy, s.width()*sx, s.height()*sy)
        painter = QPainter(self)
        painter.setPen(QPen(QColor("#35d9fa"), 2))
        painter.fillRect(target, QColor(0, 190, 232, 35))
        painter.drawRect(target)

    def roi(self):
        s = self.selection
        if s.width() < 12 or s.height() < 12:
            return None
        x, y = max(0, round(s.x())), max(0, round(s.y()))
        w = min(self.picture.width()-x, round(s.width()))
        h = min(self.picture.height()-y, round(s.height()))
        return (x, y, w, h) if w >= 12 and h >= 12 else None


class RoiDialog(QDialog):
    def __init__(self, frame, roi=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择固定小地图范围")
        self.resize(900, 620)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("在画面上拖动鼠标，框住完整小地图。"))
        self.canvas = RoiCanvas(frame, roi)
        layout.addWidget(self.canvas, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def confirm(self):
        if self.canvas.roi():
            self.accept()
        else:
            QMessageBox.warning(self, "范围无效", "请先框选小地图。")


def card(title, hint, widget):
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 12)
    top = QHBoxLayout()
    label = QLabel(title)
    label.setObjectName("Title")
    sub = QLabel(hint)
    sub.setObjectName("Muted")
    top.addWidget(label)
    top.addStretch()
    top.addWidget(sub)
    layout.addLayout(top)
    layout.addWidget(widget, 1)
    return frame


def stamp(seconds):
    ms = round(seconds * 1000)
    return f"{ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


class StudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MOBA 视频识别工作室")
        self.resize(1180, 800)
        self.setStyleSheet(STYLE)
        self.path = None
        self.first = None
        self.preview_frame = None
        self.preview_index = 0
        self.roi = None
        self.fps = 0
        self.count = 0
        self.worker = None
        self.live_mode = False
        self.live_paused = False
        self.roi_reference_index = 0
        self.result_mode = "offline"
        self.rows = []
        self.error = None
        self.review_enabled = False
        self.sample_interval = 0.5
        self.frame_indices = []
        self.play_cap = None
        self.playing = False
        self.play_next = 0
        self.play_shown = -1
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(30)
        self.play_timer.timeout.connect(self.play_tick)
        self.seek_timer = QTimer(self)
        self.seek_timer.setSingleShot(True)
        self.seek_timer.timeout.connect(self.seek_preview)
        self._build()

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 12, 16, 14)
        root.setSpacing(10)
        header = QHBoxLayout()
        brand = QVBoxLayout()
        brand.setSpacing(0)
        title = QLabel("MOBA 视频识别工作室")
        title.setObjectName("Brand")
        sub = QLabel("固定小地图 · 逐帧跟踪 · 因果识别")
        sub.setObjectName("Muted")
        brand.addWidget(title)
        brand.addWidget(sub)
        header.addLayout(brand, 1)
        self.status = QLabel("待机")
        self.status.setObjectName("Status")
        header.addWidget(self.status)
        root.addLayout(header)
        actions = QHBoxLayout()
        self.load_btn = QPushButton("导入视频")
        self.load_btn.clicked.connect(self.load)
        self.roi_btn = QPushButton("调整小地图范围")
        self.roi_btn.clicked.connect(self.choose_roi)
        self.start_btn = QPushButton("开始识别")
        self.start_btn.setObjectName("Primary")
        self.start_btn.clicked.connect(self.start)
        self.live_btn = QPushButton("边播边识别")
        self.live_btn.setObjectName("Primary")
        self.live_btn.clicked.connect(self.toggle_live)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop)
        self.play_btn = QPushButton("播放识别结果")
        self.play_btn.clicked.connect(self.toggle_playback)
        self.export_btn = QPushButton("导出结果")
        self.export_btn.clicked.connect(self.export)
        for btn in (self.load_btn, self.roi_btn, self.start_btn, self.live_btn, self.stop_btn, self.play_btn, self.export_btn):
            actions.addWidget(btn)
        actions.addStretch()
        actions.addWidget(QLabel("身份复核间隔"))
        self.interval = QDoubleSpinBox()
        self.interval.setRange(.2, 30)
        self.interval.setSingleStep(.2)
        self.interval.setValue(.5)
        self.interval.setSuffix(" 秒")
        actions.addWidget(self.interval)
        actions.addWidget(QLabel("计算设备"))
        self.device = QComboBox()
        for label, value in (("自动", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")):
            self.device.addItem(label, value)
        actions.addWidget(self.device)
        root.addLayout(actions)
        self.info = QLabel("请选择本地视频文件")
        self.info.setObjectName("Muted")
        root.addWidget(self.info)
        self.source = Preview("导入视频后显示原始画面")
        self.crop = Preview("等待小地图范围")
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(card("视频画面", "原始画面", self.source))
        split.addWidget(card("小地图预览", "固定范围", self.crop))
        split.setSizes([720, 420])
        root.addWidget(split, 5)
        timeline = QHBoxLayout()
        self.clock = QLabel("00:00.000")
        self.clock.setObjectName("Muted")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.schedule_seek)
        timeline.addWidget(self.clock)
        timeline.addWidget(self.slider, 1)
        self.duration = QLabel("--:--.---")
        self.duration.setObjectName("Muted")
        timeline.addWidget(self.duration)
        root.addLayout(timeline)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["时间", "英雄", "阵营", "相似度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(self.jump_to_row)
        root.addWidget(card("识别记录", "复核帧记录 · 点击查看", self.table), 3)
        foot = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.metric = QLabel("尚未识别")
        self.metric.setObjectName("Muted")
        foot.addWidget(self.progress, 1)
        foot.addWidget(self.metric)
        root.addLayout(foot)
        self.update_buttons()

    def update_buttons(self):
        busy = self.worker is not None
        playing = self.playing
        self.load_btn.setEnabled(not busy and not playing)
        self.roi_btn.setEnabled(self.path is not None and not busy and not playing)
        self.start_btn.setEnabled(self.roi is not None and not busy and not playing)
        self.live_btn.setEnabled((self.roi is not None and not busy and not playing) or
                                 (busy and self.live_mode))
        self.live_btn.setText(("继续实时" if self.live_paused else "暂停实时")
                              if busy and self.live_mode else "边播边识别")
        self.stop_btn.setEnabled(busy)
        self.play_btn.setEnabled(bool(self.rows) and not busy)
        self.play_btn.setText("暂停播放" if playing else "播放识别结果")
        self.export_btn.setEnabled(bool(self.rows) and not busy and not playing)
        self.interval.setEnabled(not busy and not playing)
        self.device.setEnabled(not busy and not playing)
        self.slider.setEnabled(self.path is not None and not busy)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入视频", "", "视频 (*.mp4 *.mkv *.avi *.mov *.webm *.m4v);;全部文件 (*)")
        if not path:
            return
        try:
            frame, fps, count = video_info(path)
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.review_enabled = False
        self.path, self.first, self.fps, self.count = Path(path), frame, fps, count
        self.preview_frame = frame
        self.preview_index = 0
        self.roi_reference_index = 0
        self.roi = None
        self.rows = []
        self.table.setRowCount(0)
        self.progress.setValue(0)
        self.metric.setText("尚未识别")
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, count-1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.duration.setText(stamp(count/fps))
        self.info.setText(f"{self.path.name}  ·  {frame.shape[1]} × {frame.shape[0]}  ·  {fps:.2f} FPS")
        self.source.set_frame(frame)
        self.crop.set_frame(None)
        self.status.setText("定位小地图")
        try:
            self.roi = locate_minimap(frame)
        except Exception:
            self.roi = None
        if self.roi:
            self.show_frame(frame, 0)
            self.status.setText("已自动定位")
        else:
            self.status.setText("等待框选")
            self.choose_roi()
        self.update_buttons()

    def choose_roi(self):
        if self.first is None:
            return
        dialog = RoiDialog(self.preview_frame if self.preview_frame is not None else self.first, self.roi, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.roi = dialog.canvas.roi()
            self.roi_reference_index = self.preview_index
            frame = self.preview_frame if self.preview_frame is not None else self.first
            self.show_frame(frame, self.preview_index)
            self.slider.blockSignals(True)
            self.slider.setValue(self.preview_index)
            self.slider.blockSignals(False)
            self.status.setText("范围已设置")
            self.review_enabled = False
            self.rows = []
            self.table.setRowCount(0)
            self.progress.setValue(0)
            self.metric.setText("尚未识别")
        self.update_buttons()

    def show_frame(self, frame, index):
        self.preview_frame = frame
        self.preview_index = index
        self.source.set_frame(frame)
        if self.roi:
            x, y, w, h = self.roi
            self.crop.set_frame(frame[y:y+h, x:x+w])
        else:
            self.crop.set_frame(None)
        self.clock.setText(stamp(index/self.fps))
        if self.review_enabled and self.roi:
            x, y, w, h = self.roi
            gap = max(2, round(self.sample_interval*self.fps*1.5))
            heroes = boxes_at(self.rows, index, gap, self.frame_indices)
            self.draw_heroes(heroes)

    def draw_heroes(self, heroes):
        if not self.roi:
            return
        x, y, w, h = self.roi
        local, global_boxes = [], []
        for hero in heroes:
            box = hero["box_in_minimap"]
            args = (hero["name"], hero["team"], hero.get("estimated", False))
            local.append((box, *args))
            x1, y1, x2, y2 = box
            global_boxes.append(([x+x1, y+y1, x+x2, y+y2], *args))
        self.source.set_boxes(global_boxes)
        self.crop.set_boxes(local)

    def schedule_seek(self):
        if self.path and not self.worker:
            if self.playing:
                self.stop_playback()
            self.clock.setText(stamp(self.slider.value()/self.fps))
            self.seek_timer.start(120)

    def seek_preview(self):
        if self.path and not self.worker:
            try:
                frame = read_frame(self.path, self.slider.value())
                if frame is not None:
                    self.show_frame(frame, self.slider.value())
            except Exception as exc:
                self.status.setText(str(exc))

    def start(self):
        if not self.path or not self.roi or self.worker:
            return
        self.seek_timer.stop()
        self.live_mode = False
        self.live_paused = False
        self.result_mode = "offline"
        self.review_enabled = False
        self.sample_interval = self.interval.value()
        self.rows = []
        self.table.setRowCount(0)
        self.error = None
        self.progress.setValue(0)
        self.frame_indices = []
        self.backend_name = "初始化"
        self.worker = VideoWorker(self.path, self.roi, self.fps, self.count, self.interval.value(),
                                  self.device.currentData(), self)
        self.worker.batch.connect(self.on_batch)
        self.worker.preview.connect(self.on_preview)
        self.worker.backend.connect(self.on_backend)
        self.worker.progress.connect(self.on_progress)
        self.worker.failed.connect(self.on_error)
        self.worker.completed.connect(self.on_completed)
        self.worker.finished.connect(self.on_finished)
        self.status.setText("识别中")
        self.update_buttons()
        self.worker.start()

    def toggle_live(self):
        if self.worker and self.live_mode:
            self.live_paused = not self.live_paused
            self.worker.set_paused(self.live_paused)
            self.status.setText("实时已暂停" if self.live_paused else "边播边识别")
            self.update_buttons()
            return
        if not self.path or not self.roi or self.worker or self.playing:
            return
        if self.roi_reference_index != 0:
            dialog = RoiDialog(self.first, self.roi, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self.roi = dialog.canvas.roi()
            self.roi_reference_index = 0
        self.seek_timer.stop()
        self.live_mode = True
        self.live_paused = False
        self.result_mode = "live_causal"
        self.review_enabled = False
        self.sample_interval = self.interval.value()
        self.rows = []
        self.frame_indices = []
        self.table.setRowCount(0)
        self.error = None
        self.progress.setValue(0)
        self.backend_name = "初始化"
        self.show_frame(self.first, 0)
        self.worker = LiveVideoWorker(self.path, self.roi, self.fps, self.count,
                                      self.interval.value(), self.device.currentData(), self)
        self.worker.live_frame.connect(self.on_live_frame)
        self.worker.backend.connect(self.on_backend)
        self.worker.failed.connect(self.on_error)
        self.worker.completed.connect(self.on_completed)
        self.worker.finished.connect(self.on_finished)
        self.status.setText("边播边识别")
        self.update_buttons()
        self.worker.start()

    def on_live_frame(self, frame, row, compute_fps, lag):
        worker = self.worker
        try:
            self.rows.append(row)
            self.show_frame(frame, row["frame"])
            self.draw_heroes(row["heroes"])
            self.slider.blockSignals(True)
            self.slider.setValue(row["frame"])
            self.slider.blockSignals(False)
            self.progress.setValue(min(999, round((row["frame"]+1)/self.count*1000)))
            if row["keyframe"]:
                self.add_record(row)
            self.metric.setText(f"{self.backend_name} · 处理 {compute_fps:.1f} FPS · 延迟 {lag*1000:.0f} ms")
        finally:
            if isinstance(worker, LiveVideoWorker):
                worker.acknowledge()

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()
            if isinstance(self.worker, LiveVideoWorker):
                self.worker.set_paused(False)
            self.status.setText("正在停止")
            self.stop_btn.setEnabled(False)

    def on_batch(self, rows):
        self.rows.extend(rows)
        for row in rows:
            if row["keyframe"]:
                self.add_record(row)

    def add_record(self, row):
        heroes = row["heroes"] or [{"name":"未识别到英雄", "team":"", "similarity":None}]
        for hero in heroes:
            if self.table.rowCount() >= 5000:
                return
            i = self.table.rowCount()
            self.table.insertRow(i)
            values = [stamp(row["time_seconds"]), hero["name"], hero["team"],
                      f'{hero["similarity"]:.3f}' if hero["similarity"] is not None else "—"]
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setData(Qt.ItemDataRole.UserRole, row["frame"])
                self.table.setItem(i, j, item)
        self.table.scrollToBottom()

    def on_preview(self, frame, index):
        self.show_frame(frame, index)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)

    def on_backend(self, name):
        self.backend_name = name

    def on_progress(self, value, elapsed):
        self.progress.setValue(value)
        speed = len(self.rows)/max(elapsed, .001)
        self.metric.setText(f"{getattr(self, 'backend_name', '')} · {len(self.rows)} 帧 · {speed:.1f} FPS · {elapsed:.1f} 秒")

    def on_error(self, message):
        self.error = message

    def on_completed(self, cancelled, elapsed):
        if self.error:
            self.status.setText("识别失败")
            QMessageBox.warning(self, "识别失败", self.error)
        elif cancelled:
            self.status.setText("已停止")
        else:
            self.status.setText("识别完成")
            self.progress.setValue(1000)
        self.metric.setText(f"处理 {len(self.rows)} 帧 · 耗时 {elapsed:.1f} 秒")

    def on_finished(self):
        worker, self.worker = self.worker, None
        if worker:
            worker.deleteLater()
        self.frame_indices = [r['frame'] for r in self.rows]
        self.review_enabled = bool(self.rows)
        self.update_buttons()
        if self.review_enabled:
            if self.live_mode and self.preview_frame is not None:
                self.show_frame(self.preview_frame, self.preview_index)
            else:
                self.slider.setValue(0)
                self.seek_timer.stop()
                self.seek_preview()
        self.live_paused = False
        self.update_buttons()

    def toggle_playback(self):
        if self.playing:
            self.stop_playback()
            return
        if not self.rows or self.worker or not self.path:
            return
        try:
            self.play_cap = open_video(self.path)
            index = self.slider.value()
            if index >= self.count-1:
                index = 0
            self.play_cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.play_next = index
            self.play_shown = -1
            self.play_start_index = index
            self.play_start_time = time.monotonic()
            self.playing = True
            self.seek_timer.stop()
            self.status.setText("播放识别结果")
            self.update_buttons()
            self.play_timer.start()
            self.play_tick()
        except Exception as exc:
            self.stop_playback()
            QMessageBox.warning(self, "播放失败", str(exc))

    def stop_playback(self):
        self.play_timer.stop()
        if self.play_cap is not None:
            self.play_cap.release()
            self.play_cap = None
        self.playing = False
        if self.rows:
            self.status.setText("播放已暂停")
        self.update_buttons()

    def play_tick(self):
        if not self.playing or self.play_cap is None:
            return
        target = self.play_start_index + int((time.monotonic()-self.play_start_time)*self.fps)
        if target >= self.count:
            self.stop_playback()
            self.status.setText("播放结束")
            return
        if target <= self.play_shown:
            return
        try:
            # Decode forward, skipping display of frames when playback falls behind.
            while self.play_next < target:
                if not self.play_cap.grab():
                    self.stop_playback()
                    return
                self.play_next += 1
            ok, frame = self.play_cap.read()
            if not ok:
                self.stop_playback()
                self.status.setText("播放结束")
                return
            index = self.play_next
            self.play_next += 1
            self.play_shown = index
            self.show_frame(frame, index)
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
        except Exception as exc:
            self.stop_playback()
            self.status.setText("播放失败："+str(exc))

    def jump_to_row(self, row, column):
        if self.worker:
            return
        item = self.table.item(row, 0)
        if item:
            self.slider.setValue(int(item.data(Qt.ItemDataRole.UserRole)))
            self.seek_timer.stop()
            self.seek_preview()

    def export(self):
        if not self.rows or self.worker:
            return
        path, fmt = QFileDialog.getSaveFileName(self, "导出识别记录", "识别结果.json", "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        try:
            p = Path(path)
            if "CSV" in fmt or p.suffix.lower() == ".csv":
                if p.suffix.lower() != ".csv":
                    p = p.with_suffix(".csv")
                with p.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["frame", "time_seconds", "name", "team", "similarity"])
                    for row in self.rows:
                        for h in row["heroes"] or [{}]:
                            writer.writerow([row["frame"], row["time_seconds"], h.get("name",""),
                                             h.get("team",""), h.get("similarity","")])
            else:
                if p.suffix.lower() != ".json":
                    p = p.with_suffix(".json")
                data = {"video": str(self.path), "fps": self.fps, "roi": self.roi,
                        "processing_mode": self.result_mode, "samples": self.rows}
                p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.setText("已导出")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def closeEvent(self, event):
        self.seek_timer.stop()
        self.stop_playback()
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()
        event.accept()
