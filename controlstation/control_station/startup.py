"""Minimal image-led startup splash and verified ROS 2 / RViz session gate."""

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QSizePolicy,
)

from .common import cleanup_all_ros_rviz_processes, QLabel, QPushButton, QDialog, QProgressBar, QVBoxLayout, QHBoxLayout
from .shutdown import stop_ros2_daemon, verify_ros_rviz_stopped, _process_snapshot
from .i18n import translate


class StartupCheckWorker(QThread):
    """Inspect and clean up a previous ROS session without blocking the splash."""

    progress = Signal(str)
    completed = Signal(bool, list)

    def run(self):
        history = []
        cleanup_ok = True
        try:
            self.progress.emit("[01/04] SCANNING ACTIVE ROS 2 / RViz PROCESSES")
            processes, errors = _process_snapshot()
            if errors:
                self.completed.emit(False, errors)
                return

            if not processes:
                history.extend([
                    "ROS 2 NODES       : NOT RUNNING",
                    "RViz              : NOT RUNNING",
                ])
            else:
                history.append(f"DETECTED PROCESSES: {len(processes)}")
                for proc in processes:
                    history.append(
                        f'{proc["category"].upper():<16}: {proc["name"]} (PID {proc["pid"]})'
                    )
                self.progress.emit("[02/04] CLEANING THE PREVIOUS ROS 2 / RViz SESSION")
                cleanup_ok, cleanup_details = cleanup_all_ros_rviz_processes()
                history.extend(cleanup_details)

            self.progress.emit("[03/04] STOPPING / VERIFYING ROS 2 CLI DAEMON")
            daemon_ok, daemon_message = stop_ros2_daemon()
            history.append(daemon_message)

            self.progress.emit("[04/04] VERIFYING FINAL SYSTEM STATE")
            verified, remaining = verify_ros_rviz_stopped()
            history.extend(remaining)

            success = cleanup_ok and daemon_ok and verified
            history.append(
                "FINAL STATUS       : READY — ROS 2 AND RViz ARE STOPPED"
                if success else "FINAL STATUS       : ATTENTION REQUIRED"
            )
            self.completed.emit(success, history)
        except Exception as exc:
            history.append(f"STARTUP CHECK ERROR: {type(exc).__name__}: {exc}")
            self.completed.emit(False, history)


class StartupCleanupWorker(QThread):
    """Retry ROS 2/RViz cleanup while keeping the Control Station alive."""

    progress = Signal(str)
    completed = Signal(bool, list)

    def run(self):
        history = []
        try:
            self.progress.emit("STOPPING ALL DETECTED ROS 2 / RViz PROCESSES")
            cleanup_ok, cleanup_details = cleanup_all_ros_rviz_processes()
            history.extend(cleanup_details)

            self.progress.emit("STOPPING ROS 2 CLI DAEMON")
            daemon_ok, daemon_message = stop_ros2_daemon()
            history.append(daemon_message)

            self.progress.emit("VERIFYING THAT ROS 2 / RViz ARE STOPPED")
            verified, remaining = verify_ros_rviz_stopped()
            history.extend(remaining)

            success = cleanup_ok and daemon_ok and verified
            history.append(
                "CANCEL RESULT       : ALL ROS 2 / RViz PROCESSES STOPPED"
                if success else
                "CANCEL RESULT       : CLEANUP INCOMPLETE — SEE REMAINING PROCESS DETAILS"
            )
            self.completed.emit(success, history)
        except Exception as exc:
            history.append(f"CANCEL CLEANUP ERROR: {type(exc).__name__}: {exc}")
            self.completed.emit(False, history)


class _SplashArtwork(QLabel):
    """Display a small bundled raster image without blocking startup work."""

    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self._source = QPixmap(str(image_path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(180)
        self.setStyleSheet("background:#071018; color:#607987; font-size:10px;")
        if self._source.isNull():
            self.setText("OPENARMX V10  |  PAINTING ROBOT")
        else:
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


class StartupGateDialog(QDialog):
    """Clean, artwork-first splash with a slim, truthful startup progress indicator."""

    CHECKS = (
        ("01", "PROCESS SCAN"),
        ("02", "SESSION CLEANUP"),
        ("03", "ROS 2 DAEMON"),
        ("04", "FINAL VERIFY"),
    )

    def __init__(self, parent=None):
        from pathlib import Path

        super().__init__(parent)
        self.setWindowTitle(translate("OPENARMX V10"))
        self.setModal(True)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setFixedSize(1080, 790)
        self.setObjectName("StartupSplash")

        self._check_success = False
        self._active_step = 0
        self._step_labels = []

        self.setStyleSheet("""
            QDialog#StartupSplash { background:#071018; }
            QLabel#Stage { color:#607987; font-size:10px; font-weight:800;
                           letter-spacing:1px; }
            QLabel#Stage[active="true"] { color:#00DDF5; }
            QLabel#Stage[complete="true"] { color:#00D99A; }
            QLabel#CurrentState { color:#9BB2BE; font-size:10px; font-weight:700; }
            QLabel#Percent { color:#D9EAF0; font-size:10px; font-weight:800; }
            QProgressBar { background:#15232D; border:0; border-radius:2px;
                           min-height:4px; max-height:4px; }
            QProgressBar::chunk { background:#00DDF5; border-radius:2px; }
            QPushButton { min-height:28px; padding:0 12px; border-radius:3px;
                          font-size:9px; font-weight:800; }
            QPushButton#Continue { background:#12352F; color:#66F0C0;
                                   border:1px solid #267A62; }
            QPushButton#Retry { background:#33251A; color:#FFC078;
                                border:1px solid #8A5C2D; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(7)

        # Small, pre-optimized WebP artwork; it is decorative and never gates startup.
        self.artwork = _SplashArtwork(
            Path(__file__).resolve().parent / "assets" / "splash_screen.webp"
        )
        self.artwork.setObjectName("SplashArtwork")
        root.addWidget(self.artwork, 1)

        # Compact Photoshop-style stage rail directly above the progress line.
        stage_row = QHBoxLayout()
        stage_row.setContentsMargins(5, 0, 5, 0)
        stage_row.setSpacing(0)
        for index, (number, name) in enumerate(self.CHECKS, start=1):
            label = QLabel(f"{number}  {name}")
            label.setObjectName("Stage")
            label.setProperty("active", False)
            label.setProperty("complete", False)
            stage_row.addWidget(label)
            self._step_labels.append(label)
            if index < len(self.CHECKS):
                separator = QLabel("  /  ")
                separator.setStyleSheet("color:#344A56; font-size:9px;")
                stage_row.addWidget(separator)
        stage_row.addStretch(1)
        root.addLayout(stage_row)

        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(5, 0, 5, 0)
        self.state_label = QLabel("Preparing startup checks...")
        self.state_label.setObjectName("CurrentState")
        progress_row.addWidget(self.state_label, 1)
        self.percent_label = QLabel("0%")
        self.percent_label.setObjectName("Percent")
        progress_row.addWidget(self.percent_label)
        root.addLayout(progress_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        root.addWidget(self.progress_bar)

        self.action_row = QHBoxLayout()
        self.action_row.addStretch(1)
        self.continue_button = QPushButton("CONTINUE ANYWAY")
        self.continue_button.setObjectName("Continue")
        self.continue_button.clicked.connect(self.accept)
        self.continue_button.hide()
        self.action_row.addWidget(self.continue_button)
        self.retry_button = QPushButton("RETRY CHECKS")
        self.retry_button.setObjectName("Retry")
        self.retry_button.clicked.connect(self._stop_services_and_continue)
        self.retry_button.hide()
        self.action_row.addWidget(self.retry_button)
        root.addLayout(self.action_row)

        self.worker = StartupCheckWorker(self)
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _set_progress(self, value):
        self.progress_bar.setValue(value)
        self.percent_label.setText(f"{value}%")

    def _set_step(self, index, state):
        label = self._step_labels[index - 1]
        label.setProperty("active", state == "active")
        label.setProperty("complete", state == "complete")
        label.style().unpolish(label)
        label.style().polish(label)

    def _on_progress(self, message):
        self.state_label.setText(message)
        if message.startswith("[01/04]"):
            self._active_step = 1
            self._set_progress(5)
            self._set_step(1, "active")
        elif message.startswith("[02/04]"):
            self._active_step = 2
            self._set_progress(30)
            self._set_step(1, "complete")
            self._set_step(2, "active")
        elif message.startswith("[03/04]"):
            self._active_step = 3
            self._set_progress(55)
            self._set_step(1, "complete")
            self._set_step(2, "complete")
            self._set_step(3, "active")
        elif message.startswith("[04/04]"):
            self._active_step = 4
            self._set_progress(80)
            self._set_step(3, "complete")
            self._set_step(4, "active")

    def _stop_services_and_continue(self):
        """Retry cleanup; never close the Control Station as a side effect."""
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            return
        self.retry_button.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.state_label.setText("RETRYING ROS 2 / RViz CLEANUP...")
        self._set_progress(10)
        self.cleanup_worker = StartupCleanupWorker(self)
        self.cleanup_worker.progress.connect(self.state_label.setText)
        self.cleanup_worker.completed.connect(self._on_cleanup_completed)
        self.cleanup_worker.start()

    def _on_cleanup_completed(self, success, details):
        if success:
            for index in range(1, 5):
                self._set_step(index, "complete")
            self._set_progress(100)
            self.state_label.setText("STARTUP ENVIRONMENT VERIFIED")
            QTimer.singleShot(500, self.accept)
            return

        self._set_progress(0)
        self.state_label.setText("CLEANUP INCOMPLETE — REVIEW AND RETRY")
        self.retry_button.setEnabled(True)
        self.continue_button.setEnabled(True)

    def _on_completed(self, success, details):
        self._check_success = success
        if success:
            for index in range(1, 5):
                self._set_step(index, "complete")
            self._set_progress(100)
        else:
            if self._active_step:
                self._set_step(self._active_step, "active")

    def _on_worker_finished(self):
        if self._check_success:
            self.state_label.setText("SYSTEM READY")
            QTimer.singleShot(700, self.accept)
            return

        self.state_label.setText(
            "STARTUP CHECK INCOMPLETE — HARDWARE READINESS IS NOT TESTED HERE"
        )
        self.continue_button.show()
        self.retry_button.show()

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
            return
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
