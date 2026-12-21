"""Operator Station splash screen and startup gate."""

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QProgressBar, QVBoxLayout,
)

from .startup_manager import StartupManager


class _SplashArtwork(QLabel):
    """Show the same bundled artwork used by the original Control Station splash."""

    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self._source = QPixmap(str(image_path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(240)
        self.setMaximumHeight(570)
        self.setStyleSheet("background:#071018;")
        if not self._source.isNull():
            self._refresh_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if not self._source.isNull() and self.width() > 0 and self.height() > 0:
            # Preserve the complete original artwork without cropping.
            # Slightly enlarge the artwork to reduce the narrow side margins.
            target = self.size()
            zoomed_size = target * 1.035
            scaled = self._source.scaled(
                zoomed_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = max(0, (scaled.width() - target.width()) // 2)
            y = max(0, (scaled.height() - target.height()) // 2)
            self.setPixmap(scaled.copy(x, y, target.width(), target.height()))


class StartupSplash(QDialog):
    def __init__(self, workspace, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OPERATOR STATION STARTUP")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setFixedSize(1080, 790)
        self.setObjectName("StartupSplash")
        self._success = False
        self._states = {}
        self.setStyleSheet("""
            QDialog#StartupSplash { background:#071018; }
            QLabel { color:#D8E7ED; font-family:'DejaVu Sans'; }
            QLabel#Sub { color:#8FA8B5; font-size:11px; }
            QLabel#FlowName { color:#DCEAF0; font-size:11px; font-weight:900; }
            QLabel#FlowState { color:#8FA8B5; font-size:10px; font-weight:800; }
            QFrame#FlowNode { background:#0C202A; border:1px solid #284754; border-radius:5px; }
            QLabel#FlowArrow { color:#59717D; font-size:22px; font-weight:700; }
            QProgressBar { background:#15232D; border:0; min-height:7px; max-height:7px; }
            QProgressBar::chunk { background:#36D9D0; }
            QPushButton { min-height:44px; min-width:150px; border-radius:4px; font-size:14px; font-weight:900; }
            QPushButton#Retry { color:#071018; background:#55E6D2; border:0; }
            QPushButton#Exit { color:#DCEAF0; background:#172630; border:1px solid #38515D; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(4)

        # Reuse the original Control Station splash image without modifying its files.
        artwork_path = (
            Path(__file__).resolve().parent.parent.parent
            / "control_station" / "assets" / "splash_screen.webp"
        )
        self.artwork = _SplashArtwork(artwork_path)
        self.artwork.setObjectName("SplashArtwork")
        root.addWidget(self.artwork, 1)
        subtitle = QLabel("Preparing the painting cell. Please wait.")
        subtitle.setObjectName("Sub")
        root.addWidget(subtitle)

        self.rows = {}
        flow_row = QHBoxLayout()
        flow_row.setContentsMargins(0, 2, 0, 2)
        flow_row.setSpacing(5)
        for index, (key, label) in enumerate((
            ("cleanup", "SYSTEM CLEANUP"),
            ("adapter", "USB-CAN"),
            ("robot1", "ROBOT 1"),
            ("robot2", "ROBOT 2"),
            ("robot3", "ROBOT 3"),
        )):
            frame = QFrame()
            frame.setObjectName("FlowNode")
            frame.setMinimumHeight(58)
            frame.setMaximumHeight(64)
            node_layout = QVBoxLayout(frame)
            node_layout.setContentsMargins(7, 6, 7, 6)
            node_layout.setSpacing(2)
            name = QLabel(label)
            name.setObjectName("FlowName")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            state = QLabel("WAITING")
            state.setObjectName("FlowState")
            state.setAlignment(Qt.AlignmentFlag.AlignCenter)
            node_layout.addWidget(name)
            node_layout.addWidget(state)
            flow_row.addWidget(frame, 1)
            self.rows[key] = state
            if index < 4:
                arrow = QLabel("›")
                arrow.setObjectName("FlowArrow")
                arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
                flow_row.addWidget(arrow)
        root.addLayout(flow_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 5)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        root.addWidget(self.progress)
        self.message = QLabel("Starting...")
        self.message.setObjectName("Sub")
        root.addWidget(self.message)
        self.action_row = QHBoxLayout()
        self.action_row.addStretch(1)
        self.exit_button = QPushButton("EXIT")
        self.exit_button.setObjectName("Exit")
        self.exit_button.clicked.connect(self.reject)
        self.exit_button.hide()
        self.action_row.addWidget(self.exit_button)
        self.retry_button = QPushButton("RETRY")
        self.retry_button.setObjectName("Retry")
        self.retry_button.clicked.connect(self._retry)
        self.retry_button.hide()
        self.action_row.addWidget(self.retry_button)
        root.addLayout(self.action_row)

        self.workspace = workspace
        self._start_worker()

    def _start_worker(self):
        self.retry_button.hide()
        self.exit_button.hide()
        for key, label in (("cleanup", "SYSTEM CLEANUP"), ("adapter", "USB-CAN"),
                           ("robot1", "ROBOT 1"), ("robot2", "ROBOT 2"), ("robot3", "ROBOT 3")):
            self.rows[key].setText("WAITING")
            self.rows[key].setStyleSheet("color:#8FA8B5;")
            self.rows[key].parentWidget().setStyleSheet(
                "QFrame#FlowNode { background:#0C202A; border:1px solid #284754; border-radius:5px; }"
            )
        self.progress.setValue(0)
        self.message.setText("Preparing hardware...")
        self.startup_manager = StartupManager(self.workspace, self)
        self.worker = self.startup_manager.worker
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.startup_manager.start()

    def _on_progress(self, key, state):
        label = self.rows[key]
        if state == "running":
            label.setText("IN PROGRESS")
            label.setStyleSheet("color:#56D9F2;")
            label.parentWidget().setStyleSheet(
                "QFrame#FlowNode { background:#10313B; border:1px solid #36D9D0; border-radius:5px; }"
            )
            self.message.setText("Initializing " + key.replace("robot", "Robot ").upper() + "...")
        elif state == "complete":
            label.setText("COMPLETED")
            label.setStyleSheet("color:#55E6A5;")
            label.parentWidget().setStyleSheet(
                "QFrame#FlowNode { background:#10352D; border:1px solid #35B982; border-radius:5px; }"
            )
            self.progress.setValue(self.progress.value() + 1)

    def _on_completed(self, success, message):
        self._success = success
        if success:
            self.message.setText("ALL SYSTEMS READY")
            self.progress.setValue(5)
            QTimer.singleShot(500, self.accept)
        else:
            for state in self.rows.values():
                if state.text() == "IN PROGRESS":
                    state.setText("FAILED")
                    state.setStyleSheet("color:#FF7B83;")
                    state.parentWidget().setStyleSheet(
                        "QFrame#FlowNode { background:#351D25; border:1px solid #D84C62; border-radius:5px; }"
                    )
            self.message.setText("INITIALIZATION FAILED — SEE TERMINAL OUTPUT")
            self.retry_button.show()
            self.exit_button.show()

    def _retry(self):
        if self.worker.isRunning():
            return
        self._start_worker()

    def closeEvent(self, event):
        if hasattr(self, "worker") and self.worker.isRunning():
            self.startup_manager.cancel()
            event.ignore()
            return
        super().closeEvent(event)
