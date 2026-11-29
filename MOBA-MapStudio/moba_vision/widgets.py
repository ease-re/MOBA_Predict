from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QRubberBand, QVBoxLayout, QWidget


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, channels = rgb.shape
    return QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()


class ImageView(QWidget):
    def __init__(self, placeholder: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self._subtitle = subtitle
        self.setMinimumSize(260, 160)

    def set_image(self, frame: np.ndarray | None) -> None:
        self._pixmap = QPixmap.fromImage(bgr_to_qimage(frame)) if frame is not None else None
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0b1018"))
        painter.setPen(QPen(QColor("#1e2a3d"), 1))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 10, 10)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#4e6078"))
            font = QFont("Microsoft YaHei UI", 11)
            font.setWeight(QFont.Weight.Medium)
            painter.setFont(font)
            painter.drawText(self.rect().adjusted(20, 0, -20, -18), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            if self._subtitle:
                painter.setPen(QColor("#2f4057"))
                painter.setFont(QFont("Microsoft YaHei UI", 9))
                painter.drawText(self.rect().adjusted(20, 30, -20, 0), Qt.AlignmentFlag.AlignCenter, self._subtitle)
            return

        available = self.rect().adjusted(10, 10, -10, -10)
        scaled = self._pixmap.scaled(
            available.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = available.x() + (available.width() - scaled.width()) // 2
        y = available.y() + (available.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)


class ProjectionView(ImageView):
    """Native host for scrcpy; its child window stays inside the left panel."""

    def __init__(self, placeholder: str, subtitle: str = "", parent=None):
        super().__init__(placeholder, subtitle, parent)
        self._embedded_hwnd: int | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)

    def set_embedded_window(self, hwnd: int | None) -> None:
        self._embedded_hwnd = int(hwnd) if hwnd else None
        if self._embedded_hwnd is not None:
            self._resize_embedded_window()
        self.update()

    def embedded_client_size(self) -> tuple[int, int]:
        """Return the actual native client area, accounting for Windows DPI."""
        from .scrcpy import get_client_size

        return get_client_size(int(self.winId()))

    def _resize_embedded_window(self) -> None:
        if self._embedded_hwnd is None:
            return
        from .scrcpy import resize_embedded_scrcpy_window

        try:
            width, height = self.embedded_client_size()
            resize_embedded_scrcpy_window(self._embedded_hwnd, width, height)
        except OSError:
            self._embedded_hwnd = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._resize_embedded_window()


class RoiCanvas(QWidget):
    def __init__(self, pixmap: QPixmap, parent=None):
        super().__init__(parent)
        self._pixmap = pixmap
        self._image_rect = QRect()
        self._selection = QRect()
        self._rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self._origin = QPoint()
        self.setMinimumSize(720, 420)
        self.setMouseTracking(True)

    def _calculate_image_rect(self) -> QRect:
        available = self.rect().adjusted(8, 8, -8, -8)
        scaled = self._pixmap.size().scaled(available.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = available.x() + (available.width() - scaled.width()) // 2
        y = available.y() + (available.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#080c13"))
        self._image_rect = self._calculate_image_rect()
        painter.drawPixmap(self._image_rect, self._pixmap)
        painter.setPen(QPen(QColor("#3d526d"), 1))
        painter.drawRect(self._image_rect.adjusted(0, 0, -1, -1))
        if self._selection.isValid() and not self._rubber_band.isVisible():
            painter.setPen(QPen(QColor("#3ed8ff"), 2))
            painter.drawRect(self._selection)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        if not self._image_rect.contains(pos):
            return
        self._origin = pos
        self._selection = QRect(pos, pos)
        self._rubber_band.setGeometry(QRect(self._origin, self._origin))
        self._rubber_band.show()

    def mouseMoveEvent(self, event) -> None:
        if not self._rubber_band.isVisible():
            return
        current = event.position().toPoint()
        current.setX(max(self._image_rect.left(), min(self._image_rect.right(), current.x())))
        current.setY(max(self._image_rect.top(), min(self._image_rect.bottom(), current.y())))
        self._selection = QRect(self._origin, current).normalized()
        self._rubber_band.setGeometry(self._selection)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._rubber_band.hide()
        self._selection = self._selection.normalized()
        self.update()

    def normalized_selection(self) -> tuple[float, float, float, float] | None:
        if not self._selection.isValid() or self._selection.width() < 12 or self._selection.height() < 12:
            return None
        x = (self._selection.x() - self._image_rect.x()) / max(1, self._image_rect.width())
        y = (self._selection.y() - self._image_rect.y()) / max(1, self._image_rect.height())
        w = self._selection.width() / max(1, self._image_rect.width())
        h = self._selection.height() / max(1, self._image_rect.height())
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = min(1.0 - x, max(0.01, w))
        h = min(1.0 - y, max(0.01, h))
        return x, y, w, h


class RoiDialog(QDialog):
    def __init__(self, frame: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle("框选王者荣耀小地图")
        self.setMinimumSize(1080, 680)
        pixmap = QPixmap.fromImage(bgr_to_qimage(frame))
        self.canvas = RoiCanvas(pixmap, self)

        layout = QVBoxLayout(self)
        tip = QLabel("在画面中拖拽框选小地图区域。只保留地图本体，尽量不要包含顶部计时和其他 HUD。")
        tip.setWordWrap(True)
        tip.setObjectName("DialogTip")
        layout.addWidget(tip)
        layout.addWidget(self.canvas, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("取消")
        apply = QPushButton("使用此区域")
        apply.setObjectName("AccentButton")
        cancel.clicked.connect(self.reject)
        apply.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(apply)
        layout.addLayout(buttons)

    def selection(self) -> tuple[float, float, float, float] | None:
        return self.canvas.normalized_selection()
