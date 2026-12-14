"""Live painting TCP speed monitor and rolling graph."""

import math
import time
from collections import deque

from PySide6.QtCore import QSettings, QTimer, Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class SpeedGraphWidget(QWidget):
    """Lightweight 60-second TCP speed graph drawn with QPainter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(300)
        self.setSizePolicy(
            self.sizePolicy().Policy.Expanding,
            self.sizePolicy().Policy.Expanding,
        )
        self.samples = deque(maxlen=600)
        self.axis_max = 100.0

    def set_samples(self, samples):
        self.samples = deque(samples, maxlen=600)
        peak = max((value for _, value in self.samples), default=0.0)
        self.axis_max = max(50.0, math.ceil(max(peak * 1.2, 1.0) / 50.0) * 50.0)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0A1119"))

        plot = QRectF(68.0, 20.0, max(10.0, self.width() - 92.0), max(10.0, self.height() - 58.0))
        painter.setFont(QFont("DejaVu Sans Mono", 9))
        painter.setPen(QColor("#78909C"))

        for index in range(5):
            ratio = index / 4.0
            y = plot.bottom() - ratio * plot.height()
            value = self.axis_max * ratio
            painter.setPen(QPen(QColor("#263746"), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#91A7B5"))
            painter.drawText(QRectF(4.0, y - 9.0, 56.0, 18.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{value:.0f}")

        for index, label in enumerate(("60s", "45s", "30s", "15s", "NOW")):
            x = plot.left() + plot.width() * index / 4.0
            painter.setPen(QPen(QColor("#263746"), 1))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.setPen(QColor("#91A7B5"))
            painter.drawText(QRectF(x - 25.0, plot.bottom() + 8.0, 50.0, 18.0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, label)

        painter.setPen(QColor("#42C7F5"))
        painter.drawText(QRectF(plot.left(), 0.0, plot.width(), 18.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "MEASURED TCP LINEAR SPEED  /  mm/s")

        if len(self.samples) >= 2:
            now = time.monotonic()
            points = []
            for stamp, speed in self.samples:
                age = now - stamp
                if 0.0 <= age <= 60.0:
                    x = plot.right() - (age / 60.0) * plot.width()
                    y = plot.bottom() - min(max(speed, 0.0), self.axis_max) / self.axis_max * plot.height()
                    points.append(QPointF(x, y))
            if len(points) >= 2:
                painter.setPen(QPen(QColor("#42C7F5"), 2.2))
                for first, second in zip(points, points[1:]):
                    painter.drawLine(first, second)
                painter.setPen(QPen(QColor("#B8F0FF"), 1))
                painter.setBrush(QColor("#42C7F5"))
                painter.drawEllipse(points[-1], 3.5, 3.5)
        else:
            painter.setPen(QColor("#78909C"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "WAITING FOR TCP SPEED DATA")

        painter.end()


class PaintingSpeedPage(QWidget):
    """Read-only live view of the existing TCP speed telemetry."""

    def __init__(self, painting_page, parent=None):
        super().__init__(parent)
        self.painting_page = painting_page
        self.settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        self._last_speed_update = None
        self._samples = deque(maxlen=600)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        heading = QLabel("LIVE PAINTING SPEED")
        heading.setStyleSheet("color:#42C7F5; font-size:20px; font-weight:700;")
        root.addWidget(heading)

        metrics = QHBoxLayout()
        self.current_speed_label = self._metric("—.- mm/s", "CURRENT TCP SPEED")
        self.average_speed_label = self._metric("—.- mm/s", "PAINTING AVERAGE")
        self.status_label = self._metric("WAITING", "TELEMETRY STATUS")
        metrics.addWidget(self.current_speed_label[0], 1)
        metrics.addWidget(self.average_speed_label[0], 1)
        metrics.addWidget(self.status_label[0], 1)
        root.addLayout(metrics)

        reference_panel = QFrame()
        reference_panel.setObjectName("Panel")
        reference_layout = QVBoxLayout(reference_panel)
        reference_layout.setContentsMargins(12, 8, 12, 8)
        reference_layout.setSpacing(5)
        reference_heading = QLabel("MOTION REFERENCE  /  MOVEIT2")
        reference_heading.setStyleSheet("color:#42C7F5; font-weight:700;")
        reference_layout.addWidget(reference_heading)

        reference_values = QHBoxLayout()
        self.velocity_reference = QLabel("VELOCITY SCALE  —")
        self.acceleration_reference = QLabel("ACCELERATION SCALE  —")
        for label in (self.velocity_reference, self.acceleration_reference):
            label.setStyleSheet("color:#E5EDF2; font-size:15px; font-weight:700;")
            reference_values.addWidget(label)
        reference_layout.addLayout(reference_values)

        self.target_note = QLabel(
            "Absolute TCP target speed (mm/s): NOT CONFIGURED. "
            "The scale values are percentages of MoveIt limits, not mm/s setpoints."
        )
        self.target_note.setWordWrap(True)
        self.target_note.setStyleSheet("color:#A8BAC5;")
        reference_layout.addWidget(self.target_note)
        root.addWidget(reference_panel)

        graph_panel = QFrame()
        graph_panel.setObjectName("Panel")
        graph_layout = QVBoxLayout(graph_panel)
        graph_layout.setContentsMargins(8, 8, 8, 8)
        self.graph = SpeedGraphWidget()
        graph_layout.addWidget(self.graph, 1)
        root.addWidget(graph_panel, 1)

        self._metric_widgets = (
            (self.current_speed_label[1], self.current_speed_label[2]),
            (self.average_speed_label[1], self.average_speed_label[2]),
            (self.status_label[1], self.status_label[2]),
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(100)
        self._refresh()

    @staticmethod
    def _metric(value, caption):
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        value_label = QLabel(value)
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_label.setStyleSheet(
            "color:#42C7F5; font-family:DejaVu Sans Mono; "
            "font-size:25px; font-weight:700;"
        )
        caption_label = QLabel(caption)
        caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption_label.setStyleSheet("color:#91A7B5; font-size:10px; font-weight:700;")
        layout.addWidget(value_label)
        layout.addWidget(caption_label)
        return panel, value_label, caption_label

    def _refresh(self):
        data = self.painting_page._joint_telemetry_data
        with self.painting_page._joint_telemetry_lock:
            speed = data.get("tcp_speed_mm_s")
            speed_update = data.get("tcp_speed_update")
            average = data.get("painting_average_speed_mm_s")
            average_ready = data.get("painting_average_ready", False)
            painting_active = data.get("painting_speed_active", False)

        now = time.monotonic()
        fresh = (
            speed_update is not None
            and now - speed_update < 1.0
            and speed is not None
            and math.isfinite(float(speed))
        )
        if fresh:
            self.current_speed_label[1].setText(f"{float(speed):.1f} mm/s")
            self.status_label[1].setText("PAINTING" if painting_active else "LIVE")
            if speed_update != self._last_speed_update:
                self._samples.append((float(speed_update), float(speed)))
                self._last_speed_update = speed_update
        else:
            self.current_speed_label[1].setText("—.- mm/s")
            self.status_label[1].setText("WAITING / STALE")

        if average_ready and average is not None:
            self.average_speed_label[1].setText(f"{float(average):.1f} mm/s")
        elif painting_active:
            self.average_speed_label[1].setText("CALCULATING")
        else:
            self.average_speed_label[1].setText("—.- mm/s")

        while self._samples and now - self._samples[0][0] > 60.0:
            self._samples.popleft()
        self.graph.set_samples(self._samples)

        try:
            velocity = float(self.settings.value("painting_motion/velocity_scale", 1.00))
            acceleration = float(self.settings.value("painting_motion/acceleration_scale", 0.80))
            self.velocity_reference.setText(f"VELOCITY SCALE  {velocity:.2f}  /  {velocity * 100.0:.0f}%")
            self.acceleration_reference.setText(f"ACCELERATION SCALE  {acceleration:.2f}  /  {acceleration * 100.0:.0f}%")
        except (TypeError, ValueError):
            self.velocity_reference.setText("VELOCITY SCALE  INVALID")
            self.acceleration_reference.setText("ACCELERATION SCALE  INVALID")
