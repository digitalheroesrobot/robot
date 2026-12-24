"""Reusable overlay widgets for live MegaPose status display."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class ViewContent(QWidget):
    """Content host that keeps a small status overlay above its embedded view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._corner_overlay = None

    def set_corner_overlay(self, widget):
        self._corner_overlay = widget
        widget.setParent(self)
        self._position_corner_overlay()
        widget.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_corner_overlay()

    def _position_corner_overlay(self):
        if self._corner_overlay is None:
            return
        overlay = self._corner_overlay
        overlay.move(max(8, self.width() - overlay.width() - 14), 14)
        overlay.raise_()


class PoseStatusOverlay(QFrame):
    """Large two-line object and hook-angle status shown over RViz."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PoseStatusOverlay")
        self.setFixedSize(360, 92)
        self.setStyleSheet(
            "QFrame#PoseStatusOverlay { background:rgba(5, 15, 22, 235); "
            "border:2px solid #31515E; border-radius:5px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(2)
        self.object_label = QLabel("OBJECT ID  --")
        self.angle_label = QLabel("HOOK CORRECTION  --")
        for label in (self.object_label, self.angle_label):
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            label.setStyleSheet(
                "color:#D8E2EA; background:transparent; border:0; "
                "font-size:19px; font-weight:900;"
            )
            layout.addWidget(label)
        self.hide()

    def set_status(self, object_text, angle_text, color):
        style = (
            f"color:{color}; background:transparent; border:0; "
            "font-size:19px; font-weight:900;"
        )
        self.object_label.setText(object_text)
        self.angle_label.setText(angle_text)
        self.object_label.setStyleSheet(style)
        self.angle_label.setStyleSheet(style)
