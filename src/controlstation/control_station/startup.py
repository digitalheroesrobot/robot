"""Non-blocking startup verification HUD for ROS 2 and RViz."""

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
    QProgressBar, QPushButton, QVBoxLayout,
)

from .common import cleanup_all_ros_rviz_processes
from .shutdown import _process_snapshot, stop_ros2_daemon, verify_ros_rviz_stopped


class StartupCheckWorker(QThread):
    """Run process inspection and stale-session cleanup outside the GUI thread."""

    progress = Signal(str)
    completed = Signal(bool, list)

    def run(self):
        history = []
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
                self.progress.emit("[02/04] NO ACTIVE ROS 2 OR RViz PROCESS FOUND")
            else:
                history.append(f"DETECTED PROCESSES: {len(processes)}")
                for proc in processes:
                    history.append(
                        f'{proc["category"].upper():<16}: {proc["name"]} (PID {proc["pid"]})'
                    )
                self.progress.emit("[02/04] CLEANING THE PREVIOUS ROS 2 / RViz SESSION")
                cleanup_ok, cleanup_details = cleanup_all_ros_rviz_processes()
                history.extend(cleanup_details)
                if not cleanup_ok:
                    self.progress.emit("[02/04] SOME PROCESSES COULD NOT BE STOPPED")

            self.progress.emit("[03/04] STOPPING / VERIFYING ROS 2 CLI DAEMON")
            daemon_ok, daemon_message = stop_ros2_daemon()
            history.append(daemon_message)

            self.progress.emit("[04/04] VERIFYING FINAL SYSTEM STATE")
            verified, remaining = verify_ros_rviz_stopped()
            history.extend(remaining)

            success = verified and daemon_ok
            history.append(
                "FINAL STATUS       : READY — ROS 2 AND RViz ARE STOPPED"
                if success else "FINAL STATUS       : ATTENTION REQUIRED"
            )
            self.completed.emit(success, history)
        except Exception as exc:
            history.append(f"STARTUP CHECK ERROR: {type(exc).__name__}: {exc}")
            self.completed.emit(False, history)


class StartupCleanupWorker(QThread):
    """Retry full ROS 2/RViz cleanup without blocking or closing the GUI."""

    progress = Signal(str)
    completed = Signal(bool, list)

    def run(self):
        history = []
        try:
            self.progress.emit("[CANCEL ACTION] STOPPING ALL DETECTED ROS 2 / RViz PROCESSES")
            cleanup_ok, cleanup_details = cleanup_all_ros_rviz_processes()
            history.extend(cleanup_details)

            self.progress.emit("[CANCEL ACTION] STOPPING ROS 2 CLI DAEMON")
            daemon_ok, daemon_message = stop_ros2_daemon()
            history.append(daemon_message)

            self.progress.emit("[CANCEL ACTION] VERIFYING THAT ROS 2 / RViz ARE STOPPED")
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


class StartupGateDialog(QDialog):
    """HUD gate: proceed automatically when clean, otherwise require a choice."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OPENARMX — STARTUP SYSTEM CHECK")
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )
        self.setMinimumSize(680, 510)
        self.setObjectName("StartupHUD")
        self.setStyleSheet("""
            QDialog#StartupHUD { background:#070B10; color:#DCEAF2; }
            QFrame#HudPanel { background:#0D141C; border:1px solid #20303D; border-radius:7px; }
            QLabel#Eyebrow { color:#00E5FF; font-size:11px; font-weight:700; letter-spacing:2px; }
            QLabel#Headline { color:#DCEAF2; font-size:22px; font-weight:700; }
            QLabel#Subhead { color:#718895; font-size:11px; }
            QLabel#State { color:#00E5FF; font-size:12px; font-weight:700; }
            QProgressBar { background:#05080C; border:1px solid #20303D; border-radius:4px;
                           min-height:16px; max-height:16px; text-align:center; }
            QProgressBar::chunk { background:#00CFE8; border-radius:3px; }
            QPlainTextEdit { background:#05080C; color:#B9D4DF; border:1px solid #20303D;
                             border-radius:4px; padding:9px; font-family:monospace; font-size:10px; }
            QPushButton { min-height:38px; padding:0 18px; border-radius:4px; font-weight:700; }
            QPushButton#Continue { background:#063D3A; color:#00FF9C; border:1px solid #00A878; }
            QPushButton#Continue:hover { background:#07564F; }
            QPushButton#Cancel { background:#35121B; color:#FF6B83; border:1px solid #A8324B; }
            QPushButton#Cancel:hover { background:#501A28; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(12)

        eyebrow = QLabel("OPENARMX  /  CONTROL STATION")
        eyebrow.setObjectName("Eyebrow")
        root.addWidget(eyebrow)

        headline = QLabel("SYSTEM STARTUP DIAGNOSTICS")
        headline.setObjectName("Headline")
        root.addWidget(headline)

        subhead = QLabel(
            "Verifying the previous ROS 2 and RViz session before the control interface starts."
        )
        subhead.setObjectName("Subhead")
        subhead.setWordWrap(True)
        root.addWidget(subhead)

        panel = QFrame()
        panel.setObjectName("HudPanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(14, 14, 14, 14)
        panel_layout.setSpacing(10)

        self.state_label = QLabel("INITIALIZING SYSTEM CHECK...")
        self.state_label.setObjectName("State")
        panel_layout.addWidget(self.state_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        panel_layout.addWidget(self.progress_bar)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setMinimumHeight(265)
        self.log.setPlainText(
            "STARTUP CHECK INITIALIZED\n"
            "ROS 2 PROCESS SCAN      : PENDING\n"
            "RViz PROCESS SCAN       : PENDING\n"
            "ROS 2 CLI DAEMON        : PENDING\n"
            "FINAL VERIFICATION      : PENDING"
        )
        panel_layout.addWidget(self.log)
        root.addWidget(panel, 1)

        footer = QHBoxLayout()
        self.status_hint = QLabel("PLEASE WAIT — SYSTEM CHECK RUNNING")
        self.status_hint.setObjectName("Subhead")
        footer.addWidget(self.status_hint, 1)

        self.continue_button = QPushButton("CONTINUE ANYWAY")
        self.continue_button.setObjectName("Continue")
        self.continue_button.clicked.connect(self.accept)
        self.continue_button.hide()
        footer.addWidget(self.continue_button)

        self.cancel_button = QPushButton("STOP ROS / RViz SERVICES")
        self.cancel_button.setObjectName("Cancel")
        self.cancel_button.clicked.connect(self._stop_services_and_continue)
        self.cancel_button.hide()
        footer.addWidget(self.cancel_button)
        root.addLayout(footer)

        self._check_success = False
        self._check_details = []
        self.worker = StartupCheckWorker(self)
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_progress(self, message):
        self.state_label.setText(message)
        self.log.appendPlainText(message)

    def _stop_services_and_continue(self):
        """Stop stale ROS/RViz services; keep this application alive."""
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            return

        self.cancel_button.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.state_label.setText("STOPPING ROS 2 / RViz SERVICES — CONTROL STATION WILL REMAIN OPEN")
        self.status_hint.setText("CLEANUP RUNNING — PLEASE WAIT")
        self.progress_bar.setRange(0, 0)
        self.log.appendPlainText(
            "\\n[USER COMMAND] STOP ROS 2 / RViz SERVICES; DO NOT EXIT CONTROL STATION"
        )

        self.cleanup_worker = StartupCleanupWorker(self)
        self.cleanup_worker.progress.connect(self._on_progress)
        self.cleanup_worker.completed.connect(self._on_cleanup_completed)
        self.cleanup_worker.start()

    def _on_cleanup_completed(self, success, details):
        self.log.appendPlainText("\\n".join(details))
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if success else 0)

        if success:
            self.state_label.setText("ALL ROS 2 / RViz SERVICES STOPPED")
            self.status_hint.setText("CLEANUP VERIFIED — OPENING CONTROL STATION")
            self.log.appendPlainText(
                "CONTROL STATION PROCESS: KEPT RUNNING"
            )
            # Accept the startup gate so app.py creates MainWindow; this does
            # not terminate the Control Station process.
            QTimer.singleShot(500, self.accept)
            return

        self.state_label.setText("SOME ROS 2 / RViz PROCESSES COULD NOT BE STOPPED")
        self.status_hint.setText("CONTROL STATION IS STILL RUNNING — REVIEW DETAILS")
        self.cancel_button.setEnabled(True)
        self.continue_button.setEnabled(True)

    def _on_completed(self, success, details):
        self._check_success = success
        self._check_details = details
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if success else 0)
        self.log.appendPlainText("\n".join(details))

    def _on_worker_finished(self):
        # The GUI proceeds only after the worker thread has fully exited.
        if self._check_success:
            self.state_label.setText("SYSTEM READY — ALL ROS 2 / RViz SERVICES STOPPED")
            self.status_hint.setText("CHECK PASSED — STARTING CONTROL STATION")
            QTimer.singleShot(1200, self.accept)
            return

        self.state_label.setText("SYSTEM CHECK INCOMPLETE — USER DECISION REQUIRED")
        self.status_hint.setText(
            "Some ROS 2 / RViz processes remain or could not be verified."
        )
        self.continue_button.show()
        self.cancel_button.show()

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
