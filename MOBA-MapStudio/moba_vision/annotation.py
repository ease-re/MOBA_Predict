from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import uuid

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig, project_root
from .coordinates import MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH
from .detector import create_detector
from .types import Detection
from .widgets import RoiDialog, bgr_to_qimage


CLASSES = ("enemy", "ally", "self")
CLASS_LABELS = {"enemy": "敌方", "ally": "我方", "self": "自己"}
CLASS_COLORS = {
    "enemy": QColor("#ff596d"),
    "ally": QColor("#42b9ff"),
    "self": QColor("#69e5a4"),
}


@dataclass
class Mark:
    x: float
    y: float
    team: str
    candidate_index: int | None = None


class ModelTrainingWorker(QThread):
    progress = pyqtSignal(str)
    completed = pyqtSignal(bool, str)

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = root
        self.output: list[str] = []

    def _run_command(self, args: list[str], title: str) -> bool:
        self.progress.emit(title)
        process = subprocess.Popen(
            args,
            cwd=str(self.root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            clean = line.strip()
            if clean:
                self.output.append(clean)
                self.output = self.output[-60:]
                self.progress.emit(clean[-180:])
        return process.wait() == 0

    def run(self) -> None:
        try:
            requirements = self.root / "requirements-training.txt"
            if importlib.util.find_spec("ultralytics") is None:
                if not self._run_command(
                    [sys.executable, "-m", "pip", "install", "-r", str(requirements)],
                    "首次训练：正在安装训练组件…",
                ):
                    self.completed.emit(False, "训练组件安装失败。请检查网络后重试。\n" + "\n".join(self.output[-12:]))
                    return
            command = [
                sys.executable,
                str(self.root / "tools" / "train_yolo.py"),
                "--data", "datasets/moba_players_v2.yaml",
                "--device", "cpu",
                "--epochs", "30",
                "--imgsz", "640",
                "--batch", "4",
                "--no-val",
                "--name", "moba_minimap_feedback",
            ]
            if not self._run_command(command, "正在用你标注的画面训练…"):
                self.completed.emit(False, "训练失败。\n" + "\n".join(self.output[-12:]))
                return
            self.completed.emit(True, "训练完成。最佳权重已保存到 models/moba_minimap.pt。\n请停止并重新开始分析，让程序加载新模型。")
        except Exception as exc:
            self.completed.emit(False, f"训练未能启动：{exc}")


class SavedSampleDialog(QDialog):
    """Review, quarantine, and restore manually labeled training frames."""

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.base = root / "datasets" / "moba_players_v2"
        self.setWindowTitle("已保存样本管理")
        self.resize(1020, 660)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("选中缩略图检查标注。移出训练数据会把原图和标签保存在 rejected，可随时恢复。"))
        content = QHBoxLayout()
        self.items = QListWidget()
        self.items.setMinimumWidth(420)
        self.items.currentItemChanged.connect(self._show_selected)
        content.addWidget(self.items)
        self.preview = QLabel("选择一张已保存帧")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(500, 500)
        self.preview.setStyleSheet("background:#080d14;border:1px solid #26364b;border-radius:8px;color:#8093aa")
        content.addWidget(self.preview, 1)
        layout.addLayout(content, 1)
        buttons = QHBoxLayout()
        self.remove_button = QPushButton("移出训练数据")
        self.remove_button.clicked.connect(self._quarantine_selected)
        self.restore_button = QPushButton("恢复到原分区")
        self.restore_button.clicked.connect(self._restore_selected)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.restore_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)
        self._refresh()

    def _entries(self) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for rejected in (False, True):
            image_root = self.base / ("rejected" if rejected else "") / "images"
            label_root = self.base / ("rejected" if rejected else "") / "labels"
            for split in ("train", "val", "test"):
                image_dir = image_root / split
                label_dir = label_root / split
                if not image_dir.exists():
                    continue
                for image_path in sorted(image_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True):
                    label_path = label_dir / f"{image_path.stem}.txt"
                    label_count = 0
                    if label_path.is_file():
                        label_count = sum(bool(line.strip()) for line in label_path.read_text(encoding="utf-8").splitlines())
                    entries.append({
                        "image": image_path,
                        "label": label_path,
                        "split": split,
                        "rejected": rejected,
                        "sample": image_path.stem,
                        "label_count": label_count,
                    })
        return sorted(entries, key=lambda row: Path(row["image"]).stat().st_mtime, reverse=True)

    def _refresh(self, select_sample: str | None = None) -> None:
        self.items.blockSignals(True)
        self.items.clear()
        selected_row = None
        for entry in self._entries():
            state = "已移出" if entry["rejected"] else {"train": "训练集", "val": "验证集", "test": "测试集"}[str(entry["split"])]
            labels = "空标签帧" if int(entry["label_count"]) == 0 else f"{entry['label_count']} 个标注"
            item = QListWidgetItem(f"[{state}] {labels} · {entry['sample']}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self.items.addItem(item)
            if select_sample and entry["sample"] == select_sample:
                selected_row = self.items.count() - 1
        self.items.blockSignals(False)
        if self.items.count():
            self.items.setCurrentRow(selected_row if selected_row is not None else 0)
        else:
            self.preview.setText("还没有保存的样本")
        self._update_buttons()

    def _show_selected(self, current, _previous=None) -> None:
        if current is None:
            self.preview.setText("选择一张已保存帧")
            self._update_buttons()
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        image_path = Path(entry["image"])
        label_path = Path(entry["label"])
        image = cv2.imread(str(image_path))
        if image is None:
            self.preview.setText("图片无法读取")
            self._update_buttons()
            return
        height, width = image.shape[:2]
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id, cx, cy, bw, bh = (float(value) for value in parts)
                px, py = int(cx * width), int(cy * height)
                half_w, half_h = int(bw * width / 2), int(bh * height / 2)
                color = {0: (100, 100, 255), 1: (255, 185, 66), 2: (105, 229, 164)}.get(int(class_id), (230, 230, 230))
                cv2.rectangle(image, (px - half_w, py - half_h), (px + half_w, py + half_h), color, 2)
        pixmap = QPixmap.fromImage(bgr_to_qimage(image)).scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pixmap)
        self._update_buttons()

    def _selected_entry(self) -> dict[str, object] | None:
        item = self.items.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _update_buttons(self) -> None:
        entry = self._selected_entry()
        self.remove_button.setEnabled(bool(entry and not entry["rejected"]))
        self.restore_button.setEnabled(bool(entry and entry["rejected"]))

    def _set_feedback_excluded(self, sample: str, excluded: bool) -> None:
        feedback_path = self.base / "candidate_feedback.jsonl"
        if not feedback_path.is_file():
            return
        updated = []
        for line in feedback_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                updated.append(line)
                continue
            if record.get("sample") == sample:
                record["excluded"] = excluded
                updated.append(json.dumps(record, ensure_ascii=False))
            else:
                updated.append(line)
        temporary = feedback_path.with_suffix(".jsonl.tmp")
        temporary.write_text("\n".join(updated) + ("\n" if updated else ""), encoding="utf-8")
        os.replace(temporary, feedback_path)

    def _move_sample(self, entry: dict[str, object], rejected: bool) -> None:
        source_image = Path(entry["image"])
        source_label = Path(entry["label"])
        split = str(entry["split"])
        if rejected:
            target_image = self.base / "rejected" / "images" / split / source_image.name
            target_label = self.base / "rejected" / "labels" / split / source_label.name
        else:
            target_image = self.base / "images" / split / source_image.name
            target_label = self.base / "labels" / split / source_label.name
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        if target_image.exists():
            QMessageBox.warning(self, "样本已存在", "目标位置已有同名样本，没有移动文件。")
            return
        source_image.replace(target_image)
        if source_label.is_file():
            source_label.replace(target_label)
        self._set_feedback_excluded(str(entry["sample"]), rejected)
        self._refresh(str(entry["sample"]))

    def _quarantine_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        answer = QMessageBox.question(
            self,
            "移出训练数据",
            "这张图和标签会从训练数据移出，但原件保存在 datasets/moba_players_v2/rejected 中，可恢复。继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._move_sample(entry, rejected=True)

    def _restore_selected(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self._move_sample(entry, rejected=False)


class AnnotationCanvas(QWidget):
    """Canonical minimap canvas with unconfirmed detector proposals and manual marks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 420)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.image: QImage | None = None
        self.proposals: list[Detection] = []
        self.proposal_total = 0
        self.proposal_states: dict[int, str] = {}
        self.marks: list[Mark] = []
        self.box_size = 26
        self.on_click = None

    def set_frame(
        self,
        frame: np.ndarray,
        proposals: list[Detection],
        proposal_states: dict[int, str] | None = None,
    ) -> None:
        self.image = bgr_to_qimage(frame)
        self.proposals = proposals
        self.proposal_states = proposal_states or {}
        self.update()

    def set_marks(self, marks: list[Mark]) -> None:
        self.marks = marks
        self.update()

    def _image_rect(self):
        if self.image is None:
            return None
        image_w, image_h = self.image.width(), self.image.height()
        scale = min((self.width() - 28) / image_w, (self.height() - 28) / image_h)
        draw_w, draw_h = image_w * scale, image_h * scale
        return (self.width() - draw_w) / 2, (self.height() - draw_h) / 2, draw_w, draw_h

    def map_to_widget(self, x: float, y: float) -> QPointF:
        rect = self._image_rect()
        if rect is None:
            return QPointF()
        left, top, width, height = rect
        return QPointF(left + x * width / MAP_REFERENCE_WIDTH, top + y * height / MAP_REFERENCE_HEIGHT)

    def widget_to_map(self, point: QPointF) -> tuple[float, float] | None:
        rect = self._image_rect()
        if rect is None:
            return None
        left, top, width, height = rect
        if not (left <= point.x() <= left + width and top <= point.y() <= top + height):
            return None
        return (
            (point.x() - left) * MAP_REFERENCE_WIDTH / width,
            (point.y() - top) * MAP_REFERENCE_HEIGHT / height,
        )

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0a1019"))
        rect = self._image_rect()
        if self.image is None or rect is None:
            painter.setPen(QColor("#8192a8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开局内录像后，在小地图上确认英雄中心")
            return
        left, top, width, height = rect
        painter.drawImage(int(left), int(top), self.image.scaled(
            int(width), int(height), Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

        for index, proposal in enumerate(self.proposals):
            x, y = proposal.center
            point = self.map_to_widget(x, y)
            state = self.proposal_states.get(index, "unknown")
            mark = next((item for item in self.marks if item.candidate_index == index), None)
            if state == "negative":
                color = QColor("#ff7373")
            elif state == "positive" and mark is not None:
                color = CLASS_COLORS[mark.team]
            else:
                color = CLASS_COLORS.get(proposal.team, QColor("#ffd166"))
            radius = max(7.0, max(proposal.width, proposal.height) * width / MAP_REFERENCE_WIDTH / 2.0)
            style = Qt.PenStyle.DashLine if state == "unknown" else Qt.PenStyle.SolidLine
            painter.setPen(QPen(color, 2, style))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point, radius, radius)
            # Add a comfortably large target around tiny/fragmented detector
            # rings so users can click them precisely on a high-DPI display.
            hit_size = max(26.0, max(proposal.width, proposal.height) + 8.0) * width / MAP_REFERENCE_WIDTH
            painter.drawRoundedRect(QRectF(point.x() - hit_size / 2, point.y() - hit_size / 2, hit_size, hit_size), 3, 3)
            if state == "negative":
                painter.drawLine(point + QPointF(-5, -5), point + QPointF(5, 5))
                painter.drawLine(point + QPointF(-5, 5), point + QPointF(5, -5))
                status = "误报"
            elif state == "positive":
                status = "已确认"
            else:
                status = "待判"
            label = f"{index + 1:02d} {status}"
            label_rect = QRectF(point.x() + radius + 2, point.y() - 12, 65, 18)
            painter.fillRect(label_rect, QColor(5, 10, 18, 210))
            painter.setPen(color)
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        scale = width / MAP_REFERENCE_WIDTH
        radius = max(5.0, self.box_size * scale / 2.0)
        for mark in self.marks:
            point = self.map_to_widget(mark.x, mark.y)
            color = CLASS_COLORS[mark.team]
            painter.setPen(QPen(color, 2))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 48))
            painter.drawEllipse(point, radius, radius)
            painter.drawLine(point + QPointF(-radius, 0), point + QPointF(radius, 0))
            painter.drawLine(point + QPointF(0, -radius), point + QPointF(0, radius))
            painter.setPen(color)
            painter.drawText(point + QPointF(radius + 3, 4), CLASS_LABELS[mark.team])

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        point = self.widget_to_map(event.position())
        if point is not None and self.on_click:
            self.on_click(point[0], point[1], event.button())


class HeroAnnotationWindow(QMainWindow):
    """Small, explicit human-in-the-loop annotator for ally/enemy minimap icons."""

    def __init__(
        self,
        config: AppConfig,
        initial_video: str | None = None,
        frame_provider: Callable[[], dict[str, object] | None] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.config = config
        self.root = project_root()
        self.cap: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.frame_index = 0
        self.frame_count = 0
        self.fps = 30.0
        self.frame: np.ndarray | None = None
        self.minimap: np.ndarray | None = None
        self.frame_provider = frame_provider
        self.snapshot_mode = False
        self.snapshot_session_id = uuid.uuid4().hex[:8]
        self.snapshot_capture_index = 0
        self.current_capture_index = 0
        self.snapshot_saved = True
        self.snapshot_metadata: dict[str, object] = {}
        self.current_timestamp_s = 0.0
        self.marks: list[Mark] = []
        self.proposals: list[Detection] = []
        self.proposal_states: dict[int, str] = {}
        model_path = self.root / "models" / "moba_minimap.pt"
        self.detector = create_detector(config, model_path if model_path.is_file() else None)
        self.roi = [float(value) for value in config.roi]
        self.training_worker: ModelTrainingWorker | None = None

        self.setWindowTitle("MOBA Map Studio | 英雄样本校正")
        self.resize(1100, 820)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        toolbar = QHBoxLayout()
        self.open_button = QPushButton("打开录像")
        self.open_button.clicked.connect(self.open_video)
        self.roi_button = QPushButton("框选小地图")
        self.roi_button.clicked.connect(self.choose_roi)
        self.class_combo = QComboBox()
        for team in CLASSES:
            self.class_combo.addItem(CLASS_LABELS[team], team)
        self.class_combo.setCurrentIndex(1)
        self.box_spin = QSpinBox()
        self.box_spin.setRange(8, 42)
        self.box_spin.setValue(26)
        self.box_spin.setSuffix(" px 框")
        self.box_spin.valueChanged.connect(self._box_size_changed)
        self.split_combo = QComboBox()
        self.split_combo.addItem("训练集", "train")
        self.split_combo.addItem("验证集", "val")
        self.split_combo.addItem("测试集", "test")
        self.save_button = QPushButton("保存并下一帧")
        self.save_button.setObjectName("AccentButton")
        self.save_button.clicked.connect(self.save_and_next)
        self.empty_frame_check = QCheckBox("本帧确实无人")
        self.empty_frame_check.setToolTip("确认整张小地图里没有可见英雄时勾选；会保存空标签帧用于压制误报。")
        self.train_button = QPushButton("10帧后开始试训")
        self.train_button.clicked.connect(self.start_training)
        self.train_button.setEnabled(False)
        for widget in (self.open_button, self.roi_button, self.class_combo, self.box_spin, self.split_combo, self.empty_frame_check, self.save_button, self.train_button):
            toolbar.addWidget(widget)
        layout.addLayout(toolbar)

        nav = QHBoxLayout()
        self.previous_button = QPushButton("上一采样帧  ←")
        self.previous_button.clicked.connect(lambda: self.step_sample(-1))
        self.next_button = QPushButton("下一采样帧  →")
        self.next_button.clicked.connect(lambda: self.step_sample(1))
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 10)
        self.interval_spin.setValue(1)
        self.interval_spin.setSuffix(" 秒采样间隔")
        self.capture_button = QPushButton("采集当前帧")
        self.capture_button.setToolTip("把主窗口此刻正在显示的小地图抓进来；无需先录视频。")
        self.capture_button.clicked.connect(self.capture_current_frame)
        self.manage_samples_button = QPushButton("管理已保存帧")
        self.manage_samples_button.clicked.connect(self.manage_saved_samples)
        self.restore_model_button = QPushButton("回退模型")
        self.restore_model_button.setToolTip("恢复上一版权重；没有备份时，可移出当前训练权重并回到颜色基线。")
        self.restore_model_button.clicked.connect(self.restore_previous_model)
        self.info_label = QLabel("可从主窗口采集当前帧，也可打开对局录像。")
        self.info_label.setStyleSheet("color:#9fb0c5")
        nav.addWidget(self.previous_button)
        nav.addWidget(self.next_button)
        nav.addWidget(self.interval_spin)
        nav.addWidget(self.capture_button)
        nav.addWidget(self.manage_samples_button)
        nav.addWidget(self.restore_model_button)
        nav.addWidget(self.info_label, 1)
        layout.addLayout(nav)

        self.canvas = AnnotationCanvas()
        self.canvas.on_click = self._canvas_click
        layout.addWidget(self.canvas, 1)
        self.help_label = QLabel(
            "操作：左键点候选编号确认真人（队伍由上方下拉框决定）；右键点候选标记误报；点击空白补标漏检。"
            "确认整张小地图没有可见英雄时勾选“本帧确实无人”。上方像素框可调训练框大小，默认26；最多显示40个候选。"
            "可逐帧采集当前画面，也可读录像；1/2/3切换队伍，←/→翻帧，Enter保存。"
        )
        self.help_label.setWordWrap(True)
        self.help_label.setStyleSheet("color:#8192a8;padding:4px")
        layout.addWidget(self.help_label)
        self.setStyleSheet("QMainWindow,QWidget{background:#0b111a;color:#dce6f2;font-family:'Microsoft YaHei UI','Segoe UI';font-size:13px;} QPushButton,QComboBox,QSpinBox{background:#172131;border:1px solid #2b3d55;border-radius:7px;padding:7px 10px;} QPushButton:hover{border-color:#2bbde5;} QPushButton#AccentButton{background:#08b9d7;color:#04121b;font-weight:700;}")
        self._update_training_button()
        self._update_model_button()

        if self.frame_provider is not None and self._capture_snapshot(show_errors=False):
            pass
        elif initial_video:
            self.load_video(initial_video)

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择包含局内小地图的录像", str(self.root),
            "视频 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)",
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        if self.cap is not None:
            self.cap.release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            QMessageBox.warning(self, "录像无法读取", "OpenCV 无法打开该视频。")
            return
        self.cap = cap
        self.snapshot_mode = False
        self.marks = []
        self.video_path = Path(path)
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = max(1.0, float(cap.get(cv2.CAP_PROP_FPS) or 30.0))
        self.frame_index = 0
        self.roi_button.setEnabled(True)
        self.previous_button.setEnabled(True)
        self.next_button.setEnabled(True)
        self.interval_spin.setEnabled(True)
        self.save_button.setEnabled(True)
        self.save_button.setText("保存并下一帧")
        self._read_frame()

    def _read_frame(self) -> None:
        if self.cap is None or self.video_path is None:
            return
        self.frame_index = max(0, min(self.frame_index, max(0, self.frame_count - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        self.snapshot_mode = False
        self.snapshot_saved = False
        self.frame = frame
        h, w = frame.shape[:2]
        x, y, rw, rh = self.roi
        x0, y0 = max(0, min(w - 1, int(x * w))), max(0, min(h - 1, int(y * h)))
        x1, y1 = max(x0 + 1, min(w, int((x + rw) * w))), max(y0 + 1, min(h, int((y + rh) * h)))
        crop = frame[y0:y1, x0:x1]
        self.minimap = cv2.resize(crop, (MAP_REFERENCE_WIDTH, MAP_REFERENCE_HEIGHT), interpolation=cv2.INTER_AREA)
        self.detector.detect(self.minimap)
        raw = self.detector.last_raw_candidates
        self.canvas.proposal_total = len(raw)
        self.proposals = sorted(raw, key=lambda item: item.confidence, reverse=True)[:40]
        self.proposal_states = {}
        self.empty_frame_check.setChecked(False)
        self.canvas.set_frame(self.minimap, self.proposals, self.proposal_states)
        self.canvas.set_marks(self.marks)
        seconds = self.frame_index / self.fps
        self.current_timestamp_s = seconds
        self.info_label.setText(f"{self.video_path.name} · {seconds:.2f}s · 候选 {len(self.proposals)}/{self.canvas.proposal_total} · 已确认 {len(self.marks)}")

    def capture_current_frame(self) -> None:
        self._capture_snapshot(show_errors=True)

    def _capture_snapshot(self, show_errors: bool) -> bool:
        if self.frame_provider is None:
            if show_errors:
                QMessageBox.information(self, "没有实时画面", "当前没有可采集的主窗口画面；可以点“打开录像”标注视频。")
            return False
        has_unsaved_review = (not self.snapshot_saved) and bool(
            self.marks or self.proposal_states or self.empty_frame_check.isChecked()
        )
        if has_unsaved_review:
            answer = QMessageBox.question(
                self,
                "当前帧尚未保存",
                "重新采集会丢弃当前帧的标注。要先采集下一帧吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        snapshot = self.frame_provider()
        if not snapshot or not isinstance(snapshot.get("image"), np.ndarray):
            if show_errors:
                QMessageBox.information(self, "当前还没有画面", "请先在主窗口连接投屏或加载视频，并等待出现一帧识别结果。")
            return False
        image = snapshot["image"]
        if image.ndim != 3 or image.size == 0:
            if show_errors:
                QMessageBox.warning(self, "画面无效", "主窗口提供的小地图画面为空。")
            return False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.snapshot_mode = True
        self.snapshot_saved = False
        self.video_path = None
        self.frame = None
        self.minimap = cv2.resize(image, (MAP_REFERENCE_WIDTH, MAP_REFERENCE_HEIGHT), interpolation=cv2.INTER_AREA)
        self.snapshot_capture_index += 1
        self.current_capture_index = self.snapshot_capture_index
        self.snapshot_metadata = {
            "source": str(snapshot.get("source", "实时画面")),
            "frame_index": int(snapshot.get("frame_index", 0)),
            "timestamp_s": float(snapshot.get("timestamp_s", 0.0)),
        }
        self.frame_index = int(self.snapshot_metadata["frame_index"])
        self.current_timestamp_s = float(self.snapshot_metadata["timestamp_s"])
        self.marks = []
        self.proposal_states = {}
        self.empty_frame_check.setChecked(False)
        self.roi_button.setEnabled(False)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.interval_spin.setEnabled(False)
        self.save_button.setEnabled(True)
        self.save_button.setText("保存当前帧")
        self.detector.detect(self.minimap)
        raw = self.detector.last_raw_candidates
        self.canvas.proposal_total = len(raw)
        self.proposals = sorted(raw, key=lambda item: item.confidence, reverse=True)[:40]
        self.canvas.set_frame(self.minimap, self.proposals, self.proposal_states)
        self.canvas.set_marks(self.marks)
        self.info_label.setText(
            f"实时采集 · {self.snapshot_metadata['source']} · {self.current_timestamp_s:.1f}s · 候选 {len(self.proposals)}/{self.canvas.proposal_total}"
        )
        return True

    def choose_roi(self) -> None:
        if self.frame is None:
            QMessageBox.information(self, "先打开录像", "打开录像后，再框选小地图区域。")
            return
        dialog = RoiDialog(self.frame, self)
        if dialog.exec() != RoiDialog.DialogCode.Accepted:
            return
        selection = dialog.selection()
        if selection is None:
            QMessageBox.warning(self, "区域无效", "请框选完整的小地图区域。")
            return
        self.roi = [float(value) for value in selection]
        self.marks = []
        self._read_frame()

    def _active_team(self) -> str:
        return str(self.class_combo.currentData())

    def _canvas_click(self, x: float, y: float, button: Qt.MouseButton) -> None:
        if button == Qt.MouseButton.RightButton:
            manual_mark = next(
                (mark for mark in reversed(self.marks)
                 if mark.candidate_index is None and (mark.x - x) ** 2 + (mark.y - y) ** 2 <= 12 ** 2),
                None,
            )
            if manual_mark is not None:
                self.marks.remove(manual_mark)
                self.canvas.set_marks(self.marks)
                return
        proposal_index = self._proposal_at(x, y)
        if proposal_index is not None:
            proposal = self.proposals[proposal_index]
            center_x, center_y = proposal.center
            if button == Qt.MouseButton.RightButton:
                self.proposal_states[proposal_index] = "negative"
                self.marks = [mark for mark in self.marks if mark.candidate_index != proposal_index]
            elif button == Qt.MouseButton.LeftButton:
                self.empty_frame_check.setChecked(False)
                team = self._active_team()
                mark = next((item for item in self.marks if item.candidate_index == proposal_index), None)
                if mark is None:
                    self.marks.append(Mark(center_x, center_y, team, proposal_index))
                else:
                    mark.x, mark.y, mark.team = center_x, center_y, team
                self.proposal_states[proposal_index] = "positive"
        elif button == Qt.MouseButton.RightButton:
            if self.marks:
                nearest = min(range(len(self.marks)), key=lambda i: (self.marks[i].x - x) ** 2 + (self.marks[i].y - y) ** 2)
                if (self.marks[nearest].x - x) ** 2 + (self.marks[nearest].y - y) ** 2 <= 22 ** 2:
                    self.marks.pop(nearest)
        elif button == Qt.MouseButton.LeftButton:
            self.empty_frame_check.setChecked(False)
            nearby_manual = next(
                (mark for mark in reversed(self.marks)
                 if mark.candidate_index is None and (mark.x - x) ** 2 + (mark.y - y) ** 2 <= 6 ** 2),
                None,
            )
            if nearby_manual is None:
                self.marks.append(Mark(x, y, self._active_team()))
            else:
                nearby_manual.x, nearby_manual.y, nearby_manual.team = x, y, self._active_team()
        self.canvas.proposal_states = dict(self.proposal_states)
        self.canvas.update()
        self.canvas.set_marks(self.marks)
        if self.video_path is not None:
            reviewed = sum(state != "unknown" for state in self.proposal_states.values())
            self.info_label.setText(f"{self.video_path.name} · {self.frame_index / self.fps:.2f}s · 候选 {len(self.proposals)}/{self.canvas.proposal_total} · 已复核 {reviewed} · 已确认 {len(self.marks)}")
        elif self.snapshot_mode:
            reviewed = sum(state != "unknown" for state in self.proposal_states.values())
            self.info_label.setText(f"实时采集 · {self.snapshot_metadata.get('source', '当前画面')} · 候选 {len(self.proposals)}/{self.canvas.proposal_total} · 已复核 {reviewed} · 已确认 {len(self.marks)}")

    def _proposal_at(self, x: float, y: float) -> int | None:
        if not self.proposals:
            return None
        candidates = []
        for index, proposal in enumerate(self.proposals):
            cx, cy = proposal.center
            dx, dy = abs(x - cx), abs(y - cy)
            hit_x = max(13.0, proposal.width * 0.5 + 5.0)
            hit_y = max(13.0, proposal.height * 0.5 + 5.0)
            if dx <= hit_x and dy <= hit_y:
                candidates.append((dx * dx + dy * dy, index))
        return min(candidates)[1] if candidates else None

    def _box_size_changed(self, value: int) -> None:
        self.canvas.box_size = int(value)
        self.canvas.update()

    def step_sample(self, direction: int) -> None:
        if self.cap is None:
            return
        step = max(1, int(round(self.fps * self.interval_spin.value())))
        self.frame_index += step * direction
        self.marks = []
        self._read_frame()

    def save_and_next(self) -> None:
        if self.minimap is None or (self.video_path is None and not self.snapshot_mode):
            QMessageBox.information(self, "暂无样本", "先采集当前帧或打开录像。")
            return
        if not self.marks and not self.empty_frame_check.isChecked():
            QMessageBox.information(self, "需要复核", "请先确认候选、补标漏检，或勾选“本帧确实无人”后再保存。")
            return
        if self.marks and self.empty_frame_check.isChecked():
            QMessageBox.information(self, "标注冲突", "当前帧已有英雄标注，请取消“本帧确实无人”。")
            return
        split = str(self.split_combo.currentData())
        if self.snapshot_mode:
            stem = "live_capture"
            video_key = self.snapshot_session_id
            sample = f"{stem}_{video_key}_c{self.current_capture_index:06d}"
            source_name = str(self.snapshot_metadata.get("source", "实时画面"))
            source_frame_index = self.frame_index
            timestamp_s: float | None = self.current_timestamp_s
        else:
            assert self.video_path is not None
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", self.video_path.stem).strip("_") or "match"
            video_key = hashlib.sha1(str(self.video_path.resolve()).encode("utf-8")).hexdigest()[:8]
            sample = f"{stem}_{video_key}_f{self.frame_index:08d}"
            source_name = self.video_path.name
            source_frame_index = self.frame_index
            timestamp_s = round(self.frame_index / self.fps, 3)
        base = self.root / "datasets" / "moba_players_v2"
        image_path = base / "images" / split / f"{sample}.jpg"
        label_path = base / "labels" / split / f"{sample}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        if image_path.exists() or label_path.exists():
            QMessageBox.warning(self, "样本已存在", f"{sample} 已保存过。请从不同时间点采样。")
            return
        if not cv2.imwrite(str(image_path), self.minimap, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            QMessageBox.warning(self, "保存失败", "无法写入图像文件。")
            return
        lines = []
        for mark in self.marks:
            box = self.box_spin.value()
            cx = min(1.0, max(0.0, mark.x / MAP_REFERENCE_WIDTH))
            cy = min(1.0, max(0.0, mark.y / MAP_REFERENCE_HEIGHT))
            bw = min(box / MAP_REFERENCE_WIDTH, 1.0)
            bh = min(box / MAP_REFERENCE_HEIGHT, 1.0)
            lines.append(f"{CLASSES.index(mark.team)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        feedback_path = base / "candidate_feedback.jsonl"
        record = {
            "sample": sample,
            "source_type": "live_capture" if self.snapshot_mode else "video",
            "video": source_name,
            "video_key": video_key,
            "frame_index": source_frame_index,
            "timestamp_s": timestamp_s,
            "roi": self.roi,
            "image": str(image_path.relative_to(base)).replace("\\", "/"),
            "reviewed_candidates": [
                {
                    **proposal.as_dict(),
                    "candidate_index": index + 1,
                    "review": self.proposal_states.get(index, "unreviewed"),
                }
                for index, proposal in enumerate(self.proposals)
            ],
            "candidate_total": self.canvas.proposal_total,
            "confirmed_count": len(self.marks),
            "confirmed_empty": bool(self.empty_frame_check.isChecked()),
        }
        with feedback_path.open("a", encoding="utf-8") as feedback_file:
            feedback_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.snapshot_saved = True
        self._update_training_button()
        if self.snapshot_mode:
            self.save_button.setEnabled(False)
            self.info_label.setText("当前帧已保存；点“采集当前帧”继续收集下一张。")
        else:
            self.marks = []
            self.step_sample(1)

    def _training_counts(self) -> tuple[int, int]:
        base = self.root / "datasets" / "moba_players_v2"
        image_dir = base / "images" / "train"
        label_dir = base / "labels" / "train"
        images = sorted(image_dir.glob("*.jpg")) if image_dir.exists() else []
        pairs = [path for path in images if (label_dir / f"{path.stem}.txt").is_file()]
        positive = sum(bool((label_dir / f"{path.stem}.txt").read_text(encoding="utf-8").strip()) for path in pairs)
        return len(pairs), positive

    def _update_training_button(self) -> None:
        frames, positive = self._training_counts()
        self.train_button.setText(f"开始试训（{frames}/10帧）")
        self.train_button.setEnabled(frames >= 10 and positive > 0 and not (self.training_worker and self.training_worker.isRunning()))

    def start_training(self) -> None:
        frames, positive = self._training_counts()
        if frames < 10 or positive <= 0:
            QMessageBox.information(self, "样本还不够", f"训练集需要至少10张已保存帧，且至少一帧标出真人。当前：{frames}张。")
            return
        answer = QMessageBox.question(
            self,
            "开始第一轮试训",
            f"将使用训练集中的 {frames} 张帧进行 30 轮 CPU 试训。十几帧通常只能验证流程，可能过拟合；训练完成后要用新录像复查。现在开始吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.train_button.setEnabled(False)
        self.train_button.setText("正在训练…")
        self.training_worker = ModelTrainingWorker(self.root, self)
        self.training_worker.progress.connect(lambda message: self.info_label.setText(f"训练中：{message}"))
        self.training_worker.completed.connect(self._training_finished)
        self.training_worker.start()

    def manage_saved_samples(self) -> None:
        dialog = SavedSampleDialog(self.root, self)
        dialog.exec()
        self._update_training_button()

    def _update_model_button(self) -> None:
        model = self.root / "models" / "moba_minimap.pt"
        backup = self.root / "models" / "moba_minimap_previous.pt"
        self.restore_model_button.setEnabled(model.is_file() or backup.is_file())

    def restore_previous_model(self) -> None:
        model = self.root / "models" / "moba_minimap.pt"
        backup = self.root / "models" / "moba_minimap_previous.pt"
        if backup.is_file():
            answer = QMessageBox.question(
                self,
                "恢复上一版模型",
                "将用上一版权重替换当前模型。当前分析需要停止并重新开始后才会切换。继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                model.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, model)
                QMessageBox.information(self, "已恢复", "上一版权重已恢复。停止并重新开始分析后生效。")
        elif model.is_file():
            answer = QMessageBox.question(
                self,
                "回到颜色识别基线",
                "还没有上一版权重备份。移出当前模型后，程序会回到颜色/形状识别基线；模型文件会保存在 models/archive 里。继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                archive_dir = self.root / "models" / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                archived = archive_dir / f"moba_minimap_{uuid.uuid4().hex[:8]}.pt"
                model.replace(archived)
                QMessageBox.information(self, "已回到基线", "当前权重已归档。停止并重新开始分析后使用颜色/形状基线。")
        else:
            QMessageBox.information(self, "没有模型", "当前没有已训练模型需要回退。")
        self._update_model_button()

    def _training_finished(self, success: bool, message: str) -> None:
        QMessageBox.information(self, "训练完成" if success else "训练未完成", message)
        self._update_training_button()
        self._update_model_button()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        class_keys = {Qt.Key.Key_1: 0, Qt.Key.Key_2: 1, Qt.Key.Key_3: 2}
        if key in class_keys:
            self.class_combo.setCurrentIndex(class_keys[key])
            return
        if key == Qt.Key.Key_Left:
            self.step_sample(-1)
            return
        if key == Qt.Key.Key_Right or key == Qt.Key.Key_Space:
            self.step_sample(1)
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.save_and_next()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self.training_worker is not None and self.training_worker.isRunning():
            QMessageBox.information(self, "训练正在进行", "训练结束后再关闭此窗口，以免中断训练。")
            event.ignore()
            return
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        super().closeEvent(event)
