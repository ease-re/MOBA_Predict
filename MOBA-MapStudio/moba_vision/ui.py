from __future__ import annotations

import time
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig, project_root
from .renderer import compose_snapshot
from .scrcpy import SCRCPY_WINDOW_TITLE, launch_scrcpy
from .types import AnalysisFrame
from .widgets import ImageView, RoiDialog
from .worker import AnalysisWorker


STYLE = r"""
QMainWindow, QWidget {
    background: #080c13;
    color: #dce6f2;
    font-family: "Microsoft YaHei UI", "Segoe UI";
    font-size: 12px;
}
QFrame#Card {
    background: #0f1520;
    border: 1px solid #1e2a3d;
    border-radius: 14px;
}
QFrame#MetricCard {
    background: #0d1320;
    border: 1px solid #1b293c;
    border-radius: 10px;
}
QLabel#Brand {
    color: #f2f7ff;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#SubBrand {
    color: #627590;
    font-size: 11px;
}
QLabel#SectionTitle {
    color: #8fa5bf;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#StatusPill {
    background: #172131;
    color: #9fb0c5;
    border: 1px solid #2b3d55;
    border-radius: 12px;
    padding: 5px 12px;
    font-weight: 600;
}
QLabel#MetricValue {
    color: #f2f7ff;
    font-size: 20px;
    font-weight: 700;
}
QLabel#MetricName {
    color: #61748e;
    font-size: 10px;
}
QLabel#Muted {
    color: #60738d;
}
QLabel#DialogTip {
    color: #8fa5bf;
    padding: 8px;
}
QGroupBox {
    border: 1px solid #1c283a;
    border-radius: 10px;
    margin-top: 16px;
    padding: 12px 10px 10px 10px;
    color: #8297b2;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 5px;
}
QPushButton {
    background: #151f2d;
    color: #cfdae8;
    border: 1px solid #26364c;
    border-radius: 8px;
    padding: 9px 12px;
    text-align: left;
}
QPushButton:hover {
    background: #1a2839;
    border-color: #3d5877;
}
QPushButton:pressed {
    background: #0e1723;
}
QPushButton#PrimaryButton {
    background: #00bde8;
    color: #061018;
    border: 1px solid #33d7ff;
    font-weight: 700;
    text-align: center;
}
QPushButton#PrimaryButton:hover {
    background: #22cdf4;
}
QPushButton#AccentButton {
    background: #14384a;
    color: #7cecff;
    border: 1px solid #247897;
    text-align: center;
}
QPushButton#DangerButton {
    color: #ff8d9a;
    border-color: #4d2630;
}
QPushButton:disabled {
    color: #46566c;
    background: #0d131d;
    border-color: #182333;
}
QComboBox {
    background: #101826;
    border: 1px solid #26364c;
    border-radius: 7px;
    padding: 7px;
}
QComboBox::drop-down { border: none; width: 22px; }
QSlider::groove:horizontal {
    height: 4px;
    background: #202c3d;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #39d9ff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QCheckBox { spacing: 8px; color: #aab9ca; }
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #33455e;
    border-radius: 4px;
    background: #101824;
}
QCheckBox::indicator:checked {
    background: #00bde8;
    border-color: #43ddff;
}
QSplitter::handle { background: transparent; width: 8px; }
QToolTip {
    background: #111a27;
    color: #dce6f2;
    border: 1px solid #30435c;
    padding: 6px;
}
"""


def make_metric_card(name: str) -> tuple[QFrame, QLabel]:
    card = QFrame()
    card.setObjectName("MetricCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 9, 14, 9)
    layout.setSpacing(1)
    value = QLabel("--")
    value.setObjectName("MetricValue")
    caption = QLabel(name)
    caption.setObjectName("MetricName")
    layout.addWidget(value)
    layout.addWidget(caption)
    return card, value


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = AppConfig.load()
        self.root = project_root()
        self.demo_path = self.root / "assets" / "demo_hok.mp4"
        self.last_analysis: AnalysisFrame | None = None
        self.worker: AnalysisWorker | None = None
        self.source_spec: dict | None = None
        self.session_dir: str | None = None
        self._current_source_name = "未选择输入源"
        self._build_ui()
        self._apply_style()
        self._refresh_roi_label()
        self.setWindowTitle("MOBA Map Studio | 小地图识别与重绘")
        self.resize(1460, 900)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 12)
        root_layout.setSpacing(8)
        header = QHBoxLayout()
        title = QLabel("MOBA Map Studio")
        title.setObjectName("Brand")
        subtitle = QLabel("小地图识别 · 坐标提取 · 高清重绘")
        subtitle.setObjectName("SubBrand")
        title_stack = QVBoxLayout()
        title_stack.setSpacing(0)
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)
        header.addLayout(title_stack, 1)
        self.phone_button = QPushButton("连接手机投屏")
        self.phone_button.setObjectName("AccentButton")
        self.phone_button.clicked.connect(self._connect_phone)
        self.video_button = QPushButton("加载视频文件")
        self.video_button.clicked.connect(self._load_video)
        self.demo_button = QPushButton("启动合成演示")
        self.demo_button.clicked.connect(self._start_demo)
        self.roi_button = QPushButton("标定小地图")
        self.roi_button.clicked.connect(self._choose_roi)
        self.play_button = QPushButton("开始识别")
        self.play_button.setObjectName("PrimaryButton")
        self.play_button.clicked.connect(self._toggle_play)
        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("DangerButton")
        self.stop_button.clicked.connect(self._stop_worker)
        for button in (self.phone_button, self.video_button, self.demo_button, self.roi_button, self.play_button, self.stop_button):
            header.addWidget(button)
        self.status_pill = QLabel("待机")
        self.status_pill.setObjectName("StatusPill")
        header.addWidget(self.status_pill)
        root_layout.addLayout(header)
        self.source_label = QLabel(self._current_source_name)
        self.source_label.setObjectName("Muted")
        root_layout.addWidget(self.source_label)

        from PyQt6.QtWidgets import QGridLayout
        grid = QGridLayout()
        grid.setSpacing(9)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 6)
        grid.setRowStretch(0, 5)
        grid.setRowStretch(1, 4)

        def panel(title_text: str, hint_text: str):
            card = QFrame()
            card.setObjectName("Card")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(10, 9, 10, 9)
            bar = QHBoxLayout()
            label = QLabel(title_text)
            label.setObjectName("SectionTitle")
            hint = QLabel(hint_text)
            hint.setObjectName("Muted")
            bar.addWidget(label)
            bar.addStretch(1)
            bar.addWidget(hint)
            layout.addLayout(bar)
            return card, layout, hint

        source_card, source_layout, self.input_hint = panel("手机投屏 / 游戏画面", "固定横屏 · 自动截取小地图")
        self.source_view = ImageView("连接手机投屏或加载录像", "视频分析时小地图自动从固定 ROI 截取")
        source_layout.addWidget(self.source_view, 1)
        grid.addWidget(source_card, 0, 0)

        coords_card, coords_layout, self.coords_hint = panel("实时坐标", "统一使用小地图原始像素坐标")
        self.coord_text = QPlainTextEdit()
        self.coord_text.setReadOnly(True)
        self.coord_text.setMaximumBlockCount(100)
        self.coord_text.setPlaceholderText("等待识别结果…")
        self.coord_text.setStyleSheet("QPlainTextEdit{background:#0a111b;border:0;color:#c8d7e8;font-family:Consolas,monospace;font-size:12px;}")
        coords_layout.addWidget(self.coord_text, 1)
        grid.addWidget(coords_card, 1, 0)

        map_card, map_layout, self.tactical_hint = panel("识别后地图重绘", "静态地图 + 当前英雄 / 小兵 / 野怪坐标")
        self.tactical_view = ImageView("地图重绘画布", "按原始地图坐标比例绘制")
        map_layout.addWidget(self.tactical_view, 1)
        grid.addWidget(map_card, 0, 1)

        pred_card, pred_layout, self.prediction_hint = panel("对手轨迹预测", "首版与地图重绘同步")
        self.prediction_view = ImageView("等待识别画面", "后续接入轨迹概率预测")
        pred_layout.addWidget(self.prediction_view, 1)
        grid.addWidget(pred_card, 1, 1)
        root_layout.addLayout(grid, 1)

        footer = QHBoxLayout()
        self.footer_status = QLabel("就绪 · 连接投屏或加载录像后开始识别")
        self.footer_status.setObjectName("Muted")
        self.session_label = QLabel("SESSION --")
        self.session_label.setObjectName("Muted")
        footer.addWidget(self.footer_status, 1)
        footer.addWidget(self.session_label)
        root_layout.addLayout(footer)

    def _apply_style(self) -> None:
        self.setStyleSheet(STYLE)

    def _set_status(self, text: str, state: str = "idle") -> None:
        self.status_pill.setText(text)
        if state == "live":
            self.status_pill.setStyleSheet("background:#102a25;color:#67e8b5;border:1px solid #1d5747;border-radius:12px;padding:5px 12px;font-weight:600;")
        elif state == "warn":
            self.status_pill.setStyleSheet("background:#332714;color:#ffcb70;border:1px solid #6d5223;border-radius:12px;padding:5px 12px;font-weight:600;")
        elif state == "error":
            self.status_pill.setStyleSheet("background:#321820;color:#ff8d9a;border:1px solid #682b39;border-radius:12px;padding:5px 12px;font-weight:600;")
        else:
            self.status_pill.setStyleSheet("background:#172131;color:#9fb0c5;border:1px solid #2b3d55;border-radius:12px;padding:5px 12px;font-weight:600;")

    def _refresh_roi_label(self) -> None:
        x, y, w, h = self.config.roi
        if hasattr(self, "footer_status"):
            self.footer_status.setText(f"小地图 ROI：{x * 100:.1f}%, {y * 100:.1f}% · {w * 100:.1f}% × {h * 100:.1f}%")

    def _save_config(self) -> None:
        try:
            self.config.save()
        except Exception:
            pass

    def _source_display_name(self, spec: dict) -> str:
        if spec.get("type") == "video":
            return Path(spec.get("path", "")).name
        return "手机投屏 · scrcpy 窗口"

    def _set_source(self, spec: dict, start: bool = True) -> None:
        self._stop_worker()
        self.source_spec = spec
        self._current_source_name = self._source_display_name(spec)
        self.source_label.setText(self._current_source_name)
        self.input_hint.setText("实时输入" if spec.get("type") == "window" else "本地视频")
        if start:
            self._start_worker()

    def _start_demo(self) -> None:
        if not self.demo_path.exists():
            QMessageBox.warning(self, "演示视频缺失", "assets/demo_hok.mp4 不存在，请先运行 tools/make_demo_video.py。")
            return
        self.config.roi = [30 / 1280, 70 / 720, 280 / 1280, 280 / 720]
        self.config.loop_demo = True
        self._refresh_roi_label()
        self._save_config()
        self._set_source(
            {"type": "video", "path": str(self.demo_path), "loop": True},
            start=True,
        )

    def _load_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择游戏录像或投屏录制视频",
            str(self.root),
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)",
        )
        if not path:
            return
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            QMessageBox.warning(self, "视频无法读取", "OpenCV 无法打开该视频，请换一个 MP4/MKV 文件。")
            return
        self._set_source({"type": "video", "path": path, "loop": False}, start=True)

    def _connect_phone(self) -> None:
        process, message = launch_scrcpy()
        if process is None:
            QMessageBox.warning(self, "无法启动手机投屏", message)
            return
        self.footer_status.setText(message)
        self._set_source(
            {
                "type": "window",
                "title": SCRCPY_WINDOW_TITLE,
                "wait_timeout_s": 20.0,
            },
            start=True,
        )

    def _start_worker(self) -> None:
        if not self.source_spec:
            QMessageBox.information(self, "尚未选择输入源", "请先连接手机、加载视频，或启动合成演示。")
            return
        self._stop_worker()
        self.last_analysis = None
        self.coord_text.clear()
        self.source_view.clear()
        self.tactical_view.clear()
        self.prediction_view.clear()
        self.tactical_hint.setText("正在初始化模型...")
        self.worker = AnalysisWorker(self.source_spec, self.config)
        self.worker.analysis_ready.connect(self._on_analysis)
        self.worker.error.connect(self._on_error)
        self.worker.session_ready.connect(self._on_session_ready)
        self.worker.stream_finished.connect(self._on_stream_finished)
        self.worker.status.connect(self.footer_status.setText)
        self.worker.start()
        self.play_button.setText("暂停分析")
        self._set_status("分析中", "live")

    def _stop_worker(self) -> None:
        worker = self.worker
        if worker is None:
            return
        worker.stop()
        if not worker.wait(3500):
            worker.terminate()
            worker.wait(1000)
        self.worker = None
        self.play_button.setText("开始分析")
        if self.status_pill.text() not in {"错误", "待机"}:
            self._set_status("待机", "idle")

    def _restart_current(self) -> None:
        if self.source_spec:
            self._start_worker()

    def _toggle_play(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            paused = self.worker.toggle_pause()
            self.play_button.setText("继续分析" if paused else "暂停分析")
            self._set_status("已暂停" if paused else "分析中", "warn" if paused else "live")
            return
        self._start_worker()

    def _on_analysis(self, analysis: AnalysisFrame) -> None:
        self.last_analysis = analysis
        self.source_view.set_image(analysis.source_frame)
        self.tactical_view.set_image(analysis.tactical_view if analysis.metrics.get("map_visible") else None)
        self.prediction_view.set_image(analysis.tactical_view if analysis.metrics.get("map_visible") else None)
        metrics = analysis.metrics
        rows = [f"帧 {analysis.frame_index}   时间 {analysis.timestamp:.2f}s", "坐标：小地图 ROI 像素（左上角为原点）", ""]
        for item in analysis.tracks:
            rows.append(f"英雄 {item.team:<6} ID {item.track_id:02d}  x={item.x:6.1f}  y={item.y:6.1f}  置信={item.confidence:.2f}")
        if not analysis.tracks:
            rows.append("当前帧尚无确认英雄轨迹")
        for index, item in enumerate(analysis.detections, 1):
            cx, cy = item.center
            rows.append(f"候选 {item.label:<8} {item.team:<6}  x={cx:6.1f}  y={cy:6.1f}  置信={item.confidence:.2f}")
        for group, title in (("towers", "防御塔"), ("objectives", "中立目标"), ("ally_minions", "友方小兵"), ("enemy_minions", "敌方小兵"), ("jungle_monsters", "野怪"), ("buffs", "Buff")):
            for index, item in enumerate(analysis.dynamic_objects.get(group, []), 1):
                label = item.get('label') or item.get('tier') or f"{index:02d}"
                rows.append(f"{title} {label}  x={item['x']:6.1f}  y={item['y']:6.1f}  置信={item.get('score', 0):.2f}")
        rows.extend(["", f"检测 {metrics.get('detections', 0)} · 轨迹 {metrics.get('tracks', 0)} · 引擎 {metrics.get('model', '--')}"])
        self.coord_text.setPlainText("\n".join(rows))
        self.coords_hint.setText(f"{len(analysis.tracks)} 条轨迹 · {len(analysis.detections)} 个候选")
        if bool(metrics.get("map_visible", True)):
            self.tactical_hint.setText(
                f"地图坐标系 362×355 · 检出 {metrics.get('detections', 0)}"
            )
            self.prediction_hint.setText("首版同步右上地图")
            self._set_status("分析中", "live")
        else:
            self.coord_text.setPlainText("未匹配到有效小地图。\n进入对局后，程序会自动定位地图并显示识别到的元素坐标。")
            self.coords_hint.setText("等待有效小地图")
            self.tactical_hint.setText("未检测到小地图；不显示静态底图")
            self.prediction_hint.setText("等待有效小地图")
            self._set_status("等待小地图", "warn")

    def _on_error(self, traceback_text: str) -> None:
        self._set_status("错误", "error")
        self.play_button.setText("开始分析")
        short = "\n".join(traceback_text.strip().splitlines()[-5:])
        self.footer_status.setText("分析失败：" + short.replace("\n", " | "))
        QMessageBox.critical(self, "分析失败", short)

    def _on_session_ready(self, path: str) -> None:
        self.session_dir = path
        self.session_label.setText("SESSION " + Path(path).name)

    def _on_stream_finished(self) -> None:
        self.worker = None
        self.play_button.setText("开始分析")
        if self.status_pill.text() != "错误":
            self._set_status("已完成", "idle")
            self.footer_status.setText("输入流已结束。可重新开始、加载新视频或打开会话目录。")

    def _choose_roi(self) -> None:
        frame = self.last_analysis.source_frame.copy() if self.last_analysis is not None else None
        if frame is None and self.source_spec and self.source_spec.get("type") == "video":
            cap = cv2.VideoCapture(self.source_spec["path"])
            ok, frame = cap.read()
            cap.release()
            if not ok:
                frame = None
        if frame is None:
            QMessageBox.information(self, "需要画面", "请先加载视频或连接手机，并在画面出现后框选小地图。")
            return
        dialog = RoiDialog(frame, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        selection = dialog.selection()
        if selection is None:
            QMessageBox.warning(self, "选择无效", "请在画面中拖拽一个足够大的矩形区域。")
            return
        self.config.roi = [float(value) for value in selection]
        self._refresh_roi_label()
        self._save_config()
        self._restart_current()

    def _on_horizon_changed(self, value: int) -> None:
        self.config.horizon = value / 10.0
        self.horizon_value.setText(f"{self.config.horizon:.1f}s")
        self._save_config()

    def _on_conf_changed(self, value: int) -> None:
        self.config.detector_conf = value / 100.0
        self.conf_value.setText(f"{self.config.detector_conf:.2f}")
        self._save_config()

    def _on_fps_changed(self) -> None:
        fps = self.fps_combo.currentData()
        if fps is None:
            return
        self.config.target_fps = int(fps)
        self._save_config()
        if self.worker is not None and self.worker.isRunning():
            self._restart_current()

    def _on_settings_changed(self) -> None:
        self.config.show_allies = self.allies_check.isChecked()
        self.config.session_logging = self.logging_check.isChecked()
        self._save_config()

    def _export_snapshot(self) -> None:
        if self.last_analysis is None:
            QMessageBox.information(self, "暂无画面", "请先运行分析，再导出态势快照。")
            return
        out_dir = self.root / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        image = compose_snapshot(
            self.last_analysis.source_frame,
            self.last_analysis.annotated_minimap,
            self.last_analysis.tactical_view,
        )
        cv2.imwrite(str(path), image)
        self.footer_status.setText(f"快照已保存：{path}")
        QMessageBox.information(self, "导出成功", f"态势快照已保存到：\n{path}")

    def _open_session_folder(self) -> None:
        path = Path(self.session_dir) if self.session_dir else (self.root / "sessions")
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def closeEvent(self, event) -> None:
        self._stop_worker()
        self._save_config()
        event.accept()

