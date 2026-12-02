"""Startup splash and verified ROS 2 / RViz session gate."""

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .common import cleanup_all_ros_rviz_processes
from .shutdown import _process_snapshot, stop_ros2_daemon, verify_ros_rviz_stopped


class StartupCheckWorker(QThread):
    """Inspect and clean up a previous ROS session without blocking the HUD."""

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
    """Product splash screen with a service-check gate before the main HUD."""

    CHECKS = (
        ("PROCESS SCAN", "Detecting active ROS 2 nodes and RViz sessions"),
        ("SESSION CLEANUP", "Removing a previous Control Station session"),
        ("ROS 2 DAEMON", "Stopping the ROS 2 CLI daemon"),
        ("FINAL VERIFICATION", "Confirming the startup environment is clear"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OPENARMX — PAINTING ROBOT CONTROL")
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )
        self.setFixedSize(760, 620)
        self.setObjectName("StartupHUD")
        self._check_success = False
        self._check_details = []
        self._check_rows = {}

        self.setStyleSheet("""
            QDialog#StartupHUD { background:#070B10; color:#DCEAF2; }
            QFrame#Hero { background:#0D141C; border:1px solid #20303D; border-radius:8px; }
            QFrame#Mark { background:#071D26; border:1px solid #00AFC5; border-radius:8px; }
            QLabel#MarkText { color:#00E5FF; font-size:25px; font-weight:900; }
            QLabel#Eyebrow { color:#00E5FF; font-size:10px; font-weight:700; letter-spacing:3px; }
            QLabel#Headline { color:#E8F5FA; font-size:25px; font-weight:800; }
            QLabel#Subhead { color:#8299A5; font-size:11px; }
            QLabel#Version { color:#536B78; font-size:10px; }
            QFrame#CheckPanel { background:#0D141C; border:1px solid #20303D; border-radius:7px; }
            QFrame#CheckRow { background:#101A23; border:1px solid #1B2A35; border-radius:5px; }
            QLabel#CheckNumber { color:#00E5FF; font-size:10px; font-weight:800; }
            QLabel#CheckTitle { color:#DCEAF2; font-size:10px; font-weight:800; }
            QLabel#CheckDetail { color:#718895; font-size:9px; }
            QLabel#CheckState { color:#718895; font-size:9px; font-weight:800; }
            QLabel#State { color:#00E5FF; font-size:11px; font-weight:800; }
            QProgressBar { background:#05080C; border:1px solid #20303D; border-radius:4px;
                           min-height:10px; max-height:10px; text-align:center; }
            QProgressBar::chunk { background:#00D5E8; border-radius:3px; }
            QPlainTextEdit { background:#05080C; color:#AFC8D3; border:1px solid #20303D;
                             border-radius:4px; padding:8px; font-family:monospace; font-size:9px; }
            QPushButton { min-height:36px; padding:0 16px; border-radius:4px; font-size:10px; font-weight:800; }
            QPushButton#Continue { background:#063D3A; color:#00FF9C; border:1px solid #00A878; }
            QPushButton#Continue:hover { background:#07564F; }
            QPushButton#Cancel { background:#35121B; color:#FF8295; border:1px solid #A8324B; }
            QPushButton#Cancel:hover { background:#501A28; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 18)
        root.setSpacing(12)

        hero = QFrame()
        hero.setObjectName("Hero")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(18, 16, 18, 16)
        hero_layout.setSpacing(16)

        mark = QFrame()
        mark.setObjectName("Mark")
        mark.setFixedSize(76, 76)
        mark_layout = QVBoxLayout(mark)
        mark_layout.setContentsMargins(0, 0, 0, 0)
        mark_label = QLabel("OX")
        mark_label.setObjectName("MarkText")
        mark_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark_layout.addWidget(mark_label)
        hero_layout.addWidget(mark)

        identity = QVBoxLayout()
        eyebrow = QLabel("DIGITAL HEROES  /  ROBOTICS")
        eyebrow.setObjectName("Eyebrow")
        identity.addWidget(eyebrow)
        headline = QLabel("OPENARMX")
        headline.setObjectName("Headline")
        identity.addWidget(headline)
        subhead = QLabel("PAINTING ROBOT  /  CONTROL & MONITORING SYSTEM")
        subhead.setObjectName("Subhead")
        identity.addWidget(subhead)
        hero_layout.addLayout(identity, 1)

        version = QLabel("SYSTEM\nINITIALIZATION")
        version.setObjectName("Version")
        version.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        hero_layout.addWidget(version)
        root.addWidget(hero)

        section_row = QHBoxLayout()
        section = QLabel("PRE-FLIGHT SERVICE DIAGNOSTICS")
        section.setObjectName("Eyebrow")
        section_row.addWidget(section)
        section_row.addStretch()
        self.overall_label = QLabel("CHECKING")
        self.overall_label.setObjectName("State")
        section_row.addWidget(self.overall_label)
        root.addLayout(section_row)

        check_panel = QFrame()
        check_panel.setObjectName("CheckPanel")
        checks_layout = QVBoxLayout(check_panel)
        checks_layout.setContentsMargins(10, 10, 10, 10)
        checks_layout.setSpacing(6)

        for index, (title, detail) in enumerate(self.CHECKS, start=1):
            row = QFrame()
            row.setObjectName("CheckRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 8, 10, 8)
            number = QLabel(f"{index:02d}")
            number.setObjectName("CheckNumber")
            number.setFixedWidth(24)
            row_layout.addWidget(number)
            labels = QVBoxLayout()
            title_label = QLabel(title)
            title_label.setObjectName("CheckTitle")
            detail_label = QLabel(detail)
            detail_label.setObjectName("CheckDetail")
            labels.addWidget(title_label)
            labels.addWidget(detail_label)
            row_layout.addLayout(labels, 1)
            state = QLabel("WAITING")
            state.setObjectName("CheckState")
            row_layout.addWidget(state)
            checks_layout.addWidget(row)
            self._check_rows[index] = state
        root.addWidget(check_panel)

        self.state_label = QLabel("INITIALIZING STARTUP CHECK...")
        self.state_label.setObjectName("State")
        root.addWidget(self.state_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        root.addWidget(self.progress_bar)

        log_heading = QLabel("DIAGNOSTIC OUTPUT")
        log_heading.setObjectName("Eyebrow")
        root.addWidget(log_heading)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setMinimumHeight(112)
        self.log.setPlainText(
            "OPENARMX CONTROL STATION INITIALIZED\n"
            "ROS 2 / RViz SESSION CHECK      : PENDING\n"
            "PREVIOUS SESSION CLEANUP        : PENDING\n"
            "ROS 2 CLI DAEMON                : PENDING\n"
            "FINAL VERIFICATION              : PENDING"
        )
        root.addWidget(self.log, 1)

        footer = QHBoxLayout()
        self.status_hint = QLabel("PLEASE WAIT — VERIFYING THE ROBOT SOFTWARE SESSION")
        self.status_hint.setObjectName("Subhead")
        footer.addWidget(self.status_hint, 1)

        self.continue_button = QPushButton("CONTINUE ANYWAY")
        self.continue_button.setObjectName("Continue")
        self.continue_button.clicked.connect(self.accept)
        self.continue_button.hide()
        footer.addWidget(self.continue_button)

        self.cancel_button = QPushButton("CLEAN UP SERVICES")
        self.cancel_button.setObjectName("Cancel")
        self.cancel_button.clicked.connect(self._stop_services_and_continue)
        self.cancel_button.hide()
        footer.addWidget(self.cancel_button)
        root.addLayout(footer)

        self.worker = StartupCheckWorker(self)
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _set_check(self, index, state, color=None):
        label = self._check_rows[index]
        label.setText(state)
        if color:
            label.setStyleSheet(f"color:{color}; font-size:9px; font-weight:800;")

    def _on_progress(self, message):
        self.state_label.setText(message)
        self.log.appendPlainText(message)
        if message.startswith("[01/04]"):
            self._set_check(1, "RUNNING", "#00E5FF")
        elif message.startswith("[02/04]"):
            self._set_check(1, "COMPLETE", "#00FF9C")
            self._set_check(2, "RUNNING", "#00E5FF")
        elif message.startswith("[03/04]"):
            self._set_check(1, "COMPLETE", "#00FF9C")
            self._set_check(2, "COMPLETE", "#00FF9C")
            self._set_check(3, "RUNNING", "#00E5FF")
        elif message.startswith("[04/04]"):
            self._set_check(3, "COMPLETE", "#00FF9C")
            self._set_check(4, "RUNNING", "#00E5FF")

    def _stop_services_and_continue(self):
        """Retry cleanup; never close the Control Station as a side effect."""
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            return

        self.cancel_button.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.state_label.setText("STOPPING ROS 2 / RViz SERVICES")
        self.overall_label.setText("CLEANUP")
        self.status_hint.setText("CLEANUP RUNNING — PLEASE WAIT")
        self.progress_bar.setRange(0, 0)
        self.log.appendPlainText("\n[USER ACTION] CLEAN UP ROS 2 / RViz SERVICES")

        self.cleanup_worker = StartupCleanupWorker(self)
        self.cleanup_worker.progress.connect(self._on_progress)
        self.cleanup_worker.completed.connect(self._on_cleanup_completed)
        self.cleanup_worker.start()

    def _on_cleanup_completed(self, success, details):
        self.log.appendPlainText("\n".join(details))
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if success else 0)

        if success:
            for index in self._check_rows:
                self._set_check(index, "VERIFIED", "#00FF9C")
            self.overall_label.setText("READY")
            self.state_label.setText("ALL ROS 2 / RViz SERVICES VERIFIED STOPPED")
            self.status_hint.setText("CLEANUP VERIFIED — OPENING CONTROL STATION")
            QTimer.singleShot(500, self.accept)
            return

        self.overall_label.setText("ATTENTION")
        self.state_label.setText("SOME PROCESSES COULD NOT BE VERIFIED STOPPED")
        self.status_hint.setText("CONTROL STATION IS STILL RUNNING — REVIEW DIAGNOSTICS")
        self.cancel_button.setEnabled(True)
        self.continue_button.setEnabled(True)

    def _on_completed(self, success, details):
        self._check_success = success
        self._check_details = details
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if success else 0)
        self.log.appendPlainText("\n".join(details))
        if success:
            for index in self._check_rows:
                self._set_check(index, "VERIFIED", "#00FF9C")
        else:
            self._set_check(4, "REVIEW", "#FF9F1C")

    def _on_worker_finished(self):
        if self._check_success:
            self.overall_label.setText("READY")
            self.state_label.setText("STARTUP CHECK PASSED")
            self.status_hint.setText("SYSTEM READY — STARTING CONTROL STATION")
            QTimer.singleShot(900, self.accept)
            return

        self.overall_label.setText("ATTENTION REQUIRED")
        self.state_label.setText("STARTUP CHECK INCOMPLETE — USER DECISION REQUIRED")
        self.status_hint.setText("Review the diagnostic output before proceeding.")
        self.continue_button.show()
        self.cancel_button.show()

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
            return
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
