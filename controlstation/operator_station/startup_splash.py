"""Operator Station splash screen and startup gate."""

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QProgressBar, QVBoxLayout,
)

from .hardware_worker import HardwareInitializationWorker


class _SplashArtwork(QLabel):
    """Show the same bundled artwork used by the original Control Station splash."""

    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self._source = QPixmap(str(image_path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(180)
        self.setStyleSheet("background:#071018;")
        if not self._source.isNull():
            self._refresh_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if not self._source.isNull() and self.width() > 0 and self.height() > 0:
            self.setPixmap(self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))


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
            QLabel#Brand { color:#55E6D2; font-size:18px; font-weight:900; letter-spacing:2px; }
            QLabel#Headline { color:#F0F7FA; font-size:30px; font-weight:900; }
            QLabel#Sub { color:#8FA8B5; font-size:13px; }
            QLabel#Item { color:#DCEAF0; font-size:18px; font-weight:800; }
            QLabel#State { color:#8FA8B5; font-size:13px; font-weight:800; }
            QFrame#Step { background:#0C202A; border:1px solid #284754; border-radius:5px; }
            QProgressBar { background:#15232D; border:0; min-height:7px; max-height:7px; }
            QProgressBar::chunk { background:#36D9D0; }
            QPushButton { min-height:44px; min-width:150px; border-radius:4px; font-size:14px; font-weight:900; }
            QPushButton#Retry { color:#071018; background:#55E6D2; border:0; }
            QPushButton#Exit { color:#DCEAF0; background:#172630; border:1px solid #38515D; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(7)

        # Reuse the original Control Station splash image without modifying its files.
        artwork_path = (
            Path(__file__).resolve().parent.parent
            / "control_station" / "assets" / "splash_screen.webp"
        )
        self.artwork = _SplashArtwork(artwork_path)
        self.artwork.setObjectName("SplashArtwork")
        root.addWidget(self.artwork, 1)
        brand = QLabel("OPENARMX  /  OPERATOR STATION")
        brand.setObjectName("Brand")
        root.addWidget(brand)
        title = QLabel("SYSTEM INITIALIZATION")
        title.setObjectName("Headline")
        root.addWidget(title)
        subtitle = QLabel("Preparing the painting cell. Please wait.")
        subtitle.setObjectName("Sub")
        root.addWidget(subtitle)
        root.addSpacing(4)

        self.rows = {}
        for key, label in (
            ("cleanup", "SYSTEM CLEANUP"),
            ("adapter", "USB-CAN ADAPTER"),
            ("robot1", "ROBOT 1"),
            ("robot2", "ROBOT 2"),
            ("robot3", "ROBOT 3"),
        ):
            frame = QFrame()
            frame.setObjectName("Step")
            row = QHBoxLayout(frame)
            row.setContentsMargins(18, 12, 18, 12)
            name = QLabel(label)
            name.setObjectName("Item")
            state = QLabel("WAITING")
            state.setObjectName("State")
            state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(name, 1)
            row.addWidget(state)
            root.addWidget(frame)
            self.rows[key] = state

        root.addStretch(1)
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
        for key, label in (("cleanup", "SYSTEM CLEANUP"), ("adapter", "USB-CAN ADAPTER"),
                           ("robot1", "ROBOT 1"), ("robot2", "ROBOT 2"), ("robot3", "ROBOT 3")):
            self.rows[key].setText("WAITING")
            self.rows[key].setStyleSheet("color:#8FA8B5;")
        self.progress.setValue(0)
        self.message.setText("Preparing hardware...")
        self.worker = HardwareInitializationWorker(self.workspace, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.start()

    def _on_progress(self, key, state):
        label = self.rows[key]
        if state == "running":
            label.setText("IN PROGRESS")
            label.setStyleSheet("color:#56D9F2;")
            self.message.setText("Initializing " + key.replace("robot", "Robot ").upper() + "...")
        elif state == "complete":
            label.setText("COMPLETED")
            label.setStyleSheet("color:#55E6A5;")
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
            self.message.setText("INITIALIZATION FAILED — SEE TERMINAL OUTPUT")
            self.retry_button.show()
            self.exit_button.show()

    def _retry(self):
        if self.worker.isRunning():
            return
        self._start_worker()

    def closeEvent(self, event):
        if hasattr(self, "worker") and self.worker.isRunning():
            self.worker.cancel()
            event.ignore()
            return
        super().closeEvent(event)
