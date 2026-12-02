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
    """Brand-led OPENARMX V10 painting-robot splash with a verified startup gate."""

    CHECKS = (
        ("01", "PROCESS SCAN", "ROS 2  /  RViz"),
        ("02", "SESSION CLEANUP", "Previous session"),
        ("03", "ROS 2 DAEMON", "CLI daemon"),
        ("04", "FINAL VERIFY", "Environment check"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        from pathlib import Path
        from PySide6.QtSvgWidgets import QSvgWidget
        from PySide6.QtWidgets import QSizePolicy

        self.setWindowTitle("OPENARMX V10  |  AI PAINTING ROBOT")
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )
        self.setFixedSize(1040, 760)
        self.setObjectName("StartupHUD")
        self._check_success = False
        self._check_details = []
        self._step_labels = []
        self._active_step = 1

        self.setStyleSheet("""
            QDialog#StartupHUD { background:#060A10; color:#E7F2F7; }
            QFrame#TopBar { background:transparent; border-bottom:1px solid #1D303D; }
            QLabel#BrandMark { color:#00E5FF; font-size:17px; font-weight:900; letter-spacing:2px; }
            QLabel#BrandMeta { color:#66808E; font-size:9px; font-weight:700; letter-spacing:2px; }
            QLabel#Eyebrow { color:#00DDF5; font-size:9px; font-weight:800; letter-spacing:3px; }
            QLabel#HeroTitle { color:#F0F8FB; font-size:36px; font-weight:900; letter-spacing:1px; }
            QLabel#HeroAccent { color:#00E5FF; font-size:36px; font-weight:900; letter-spacing:1px; }
            QLabel#HeroCopy { color:#91A9B5; font-size:12px; }
            QLabel#ModelTag { color:#C7E7EF; background:#10232D; border:1px solid #245064;
                              border-radius:4px; padding:7px 10px; font-size:9px; font-weight:800; }
            QLabel#StatusPill { color:#00F0B0; background:#08251F; border:1px solid #12624F;
                                border-radius:4px; padding:6px 9px; font-size:9px; font-weight:800; }
            QFrame#HeroPanel { background:#0A121B; border:1px solid #1D3543; border-radius:9px; }
            QFrame#ArtPanel { background:#07111A; border:1px solid #17303D; border-radius:7px; }
            QFrame#Diagnostics { background:#0B141D; border:1px solid #1B303D; border-radius:8px; }
            QLabel#SectionTitle { color:#00DDF5; font-size:10px; font-weight:900; letter-spacing:2px; }
            QLabel#SectionHint { color:#6F8794; font-size:9px; }
            QLabel#StepNumber { color:#66818E; font-size:9px; font-weight:900; }
            QLabel#StepTitle { color:#A8BBC4; font-size:9px; font-weight:800; }
            QLabel#StepState { color:#617986; font-size:8px; font-weight:800; }
            QLabel#CurrentState { color:#00E5FF; font-size:10px; font-weight:800; }
            QLabel#Percent { color:#DCEAF2; font-size:11px; font-weight:900; }
            QProgressBar { background:#03070B; border:1px solid #243A47; border-radius:4px;
                           min-height:13px; max-height:13px; text-align:center; }
            QProgressBar::chunk { background:#00D9E8; border-radius:3px; }
            QPlainTextEdit { background:#05090E; color:#9CB6C2; border:1px solid #1B303D;
                             border-radius:4px; padding:7px; font-family:monospace; font-size:8px; }
            QPushButton { min-height:34px; padding:0 15px; border-radius:4px; font-size:9px; font-weight:900; }
            QPushButton#Continue { background:#073D38; color:#00FFB0; border:1px solid #00A878; }
            QPushButton#Continue:hover { background:#095449; }
            QPushButton#Cancel { background:#35121B; color:#FF91A2; border:1px solid #A8324B; }
            QPushButton#Cancel:hover { background:#501A28; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(12)

        # Product identity strip
        top = QFrame()
        top.setObjectName("TopBar")
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(2, 0, 2, 12)
        top_layout.setSpacing(12)
        brand = QLabel("DH")
        brand.setObjectName("BrandMark")
        brand.setFixedWidth(34)
        top_layout.addWidget(brand)
        brand_text = QVBoxLayout()
        brand_name = QLabel("DIGITAL HEROES  /  ROBOTICS")
        brand_name.setObjectName("BrandMark")
        brand_name.setStyleSheet("font-size:11px;")
        brand_text.addWidget(brand_name)
        brand_sub = QLabel("INTELLIGENT SURFACE FINISHING SYSTEMS")
        brand_sub.setObjectName("BrandMeta")
        brand_text.addWidget(brand_sub)
        top_layout.addLayout(brand_text)
        top_layout.addStretch()
        top_right = QLabel("CONTROL STATION     •     V1.0")
        top_right.setObjectName("BrandMeta")
        top_layout.addWidget(top_right)
        root.addWidget(top)

        # Main hero: product message and original vector robot artwork
        hero = QFrame()
        hero.setObjectName("HeroPanel")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 18, 20)
        hero_layout.setSpacing(18)

        copy = QVBoxLayout()
        copy.setSpacing(9)
        eyebrow = QLabel("AI-POWERED INDUSTRIAL AUTOMATION")
        eyebrow.setObjectName("Eyebrow")
        copy.addWidget(eyebrow)

        title = QLabel("OPENARMX")
        title.setObjectName("HeroTitle")
        copy.addWidget(title)
        accent = QLabel("V10  PAINTING ROBOT")
        accent.setObjectName("HeroAccent")
        accent.setStyleSheet("font-size:25px;")
        copy.addWidget(accent)

        description = QLabel(
            "Precision robotic motion meets intelligent spray planning.\n"
            "One command center for robot control, coating workflows\n"
            "and real-time system monitoring."
        )
        description.setObjectName("HeroCopy")
        description.setWordWrap(True)
        copy.addWidget(description)

        copy.addSpacing(5)
        tags = QHBoxLayout()
        tags.setSpacing(6)
        for text in ("AI PATH PLANNING", "DUAL-ARM PLATFORM", "SMART COATING"):
            tag = QLabel(text)
            tag.setObjectName("ModelTag")
            tags.addWidget(tag)
        tags.addStretch()
        copy.addLayout(tags)
        copy.addStretch()

        promise = QLabel("DESIGNED FOR PRECISION. BUILT FOR THE FINISH.")
        promise.setObjectName("BrandMeta")
        promise.setStyleSheet("color:#86A7B4; letter-spacing:1px;")
        copy.addWidget(promise)
        hero_layout.addLayout(copy, 5)

        art_frame = QFrame()
        art_frame.setObjectName("ArtPanel")
        art_layout = QVBoxLayout(art_frame)
        art_layout.setContentsMargins(4, 4, 4, 4)
        art = QSvgWidget(str(Path(__file__).resolve().parent / "assets" / "openarmx_painting_hero.svg"))
        art.setMinimumSize(420, 300)
        art.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        art_layout.addWidget(art)
        hero_layout.addWidget(art_frame, 6)
        root.addWidget(hero, 1)

        tagline = QHBoxLayout()
        tagline.setContentsMargins(2, 0, 2, 0)
        left_tag = QLabel("SENSE  /  PLAN  /  PAINT  /  VERIFY")
        left_tag.setObjectName("Eyebrow")
        tagline.addWidget(left_tag)
        tagline.addStretch()
        right_tag = QLabel("OPENARMX V10  •  ROS 2 HUMBLE PLATFORM")
        right_tag.setObjectName("BrandMeta")
        tagline.addWidget(right_tag)
        root.addLayout(tagline)

        # Photoshop-like single horizontal stage rail and determinate progress bar
        diagnostics = QFrame()
        diagnostics.setObjectName("Diagnostics")
        diag = QVBoxLayout(diagnostics)
        diag.setContentsMargins(16, 13, 16, 13)
        diag.setSpacing(9)

        diag_head = QHBoxLayout()
        section = QLabel("SYSTEM PREFLIGHT")
        section.setObjectName("SectionTitle")
        diag_head.addWidget(section)
        diag_head.addStretch()
        self.overall_label = QLabel("INITIALIZING")
        self.overall_label.setObjectName("StatusPill")
        diag_head.addWidget(self.overall_label)
        diag.addLayout(diag_head)

        steps = QHBoxLayout()
        steps.setSpacing(0)
        for index, (number, name, detail) in enumerate(self.CHECKS):
            step = QVBoxLayout()
            step.setSpacing(3)
            number_label = QLabel(number)
            number_label.setObjectName("StepNumber")
            name_label = QLabel(name)
            name_label.setObjectName("StepTitle")
            detail_label = QLabel(detail)
            detail_label.setObjectName("SectionHint")
            state_label = QLabel("QUEUED")
            state_label.setObjectName("StepState")
            step.addWidget(number_label)
            step.addWidget(name_label)
            step.addWidget(detail_label)
            step.addWidget(state_label)
            steps.addLayout(step, 1)
            self._step_labels.append((number_label, name_label, state_label))
            if index < len(self.CHECKS) - 1:
                separator = QLabel("›")
                separator.setStyleSheet("color:#355363; font-size:18px; padding:0 10px;")
                steps.addWidget(separator)
        diag.addLayout(steps)

        progress_head = QHBoxLayout()
        self.state_label = QLabel("Preparing startup diagnostics...")
        self.state_label.setObjectName("CurrentState")
        progress_head.addWidget(self.state_label, 1)
        self.percent_label = QLabel("0%")
        self.percent_label.setObjectName("Percent")
        progress_head.addWidget(self.percent_label)
        diag.addLayout(progress_head)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        diag.addWidget(self.progress_bar)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setFixedHeight(66)
        self.log.setPlainText(
            "OPENARMX CONTROL STATION  |  STARTUP SERVICE CHECK\n"
            "ROS 2 / RViz process scan  •  previous session cleanup  •  daemon stop  •  final verification"
        )
        diag.addWidget(self.log)
        root.addWidget(diagnostics)

        footer = QHBoxLayout()
        self.status_hint = QLabel("VERIFYING THE SOFTWARE SESSION BEFORE OPENING THE CONTROL HUD")
        self.status_hint.setObjectName("SectionHint")
        footer.addWidget(self.status_hint, 1)
        self.continue_button = QPushButton("CONTINUE ANYWAY")
        self.continue_button.setObjectName("Continue")
        self.continue_button.clicked.connect(self.accept)
        self.continue_button.hide()
        footer.addWidget(self.continue_button)
        self.cancel_button = QPushButton("RETRY CLEANUP")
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

    def _set_step(self, index, state, color):
        number, name, status = self._step_labels[index - 1]
        for label in (number, name, status):
            label.setStyleSheet(f"color:{color}; font-weight:900;")
        status.setText(state)

    def _set_progress(self, value):
        self.progress_bar.setValue(value)
        self.percent_label.setText(f"{value}%")

    def _on_progress(self, message):
        self.state_label.setText(message)
        self.log.appendPlainText(message)
        if message.startswith("[01/04]"):
            self._active_step = 1
            self._set_progress(5)
            self._set_step(1, "IN PROGRESS", "#00E5FF")
        elif message.startswith("[02/04]"):
            self._active_step = 2
            self._set_progress(30)
            self._set_step(1, "COMPLETE", "#00FF9C")
            self._set_step(2, "IN PROGRESS", "#00E5FF")
        elif message.startswith("[03/04]"):
            self._active_step = 3
            self._set_progress(55)
            self._set_step(1, "COMPLETE", "#00FF9C")
            self._set_step(2, "COMPLETE", "#00FF9C")
            self._set_step(3, "IN PROGRESS", "#00E5FF")
        elif message.startswith("[04/04]"):
            self._active_step = 4
            self._set_progress(80)
            self._set_step(3, "COMPLETE", "#00FF9C")
            self._set_step(4, "IN PROGRESS", "#00E5FF")

    def _stop_services_and_continue(self):
        """Retry cleanup; never close the Control Station as a side effect."""
        if hasattr(self, "cleanup_worker") and self.cleanup_worker.isRunning():
            return
        self.cancel_button.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.state_label.setText("RETRYING ROS 2 / RViz CLEANUP")
        self.overall_label.setText("CLEANUP")
        self.status_hint.setText("CLEANUP RUNNING — PLEASE WAIT")
        self._set_progress(10)
        self.log.appendPlainText("\n[USER ACTION] RETRY ROS 2 / RViz CLEANUP")
        self.cleanup_worker = StartupCleanupWorker(self)
        self.cleanup_worker.progress.connect(self._on_progress)
        self.cleanup_worker.completed.connect(self._on_cleanup_completed)
        self.cleanup_worker.start()

    def _on_cleanup_completed(self, success, details):
        self.log.appendPlainText("\n".join(details))
        if success:
            for index in range(1, 5):
                self._set_step(index, "VERIFIED", "#00FF9C")
            self._set_progress(100)
            self.overall_label.setText("READY")
            self.state_label.setText("STARTUP ENVIRONMENT VERIFIED")
            self.status_hint.setText("CLEANUP VERIFIED — OPENING CONTROL STATION")
            QTimer.singleShot(500, self.accept)
            return
        self._set_progress(0)
        self.overall_label.setText("ATTENTION")
        self.state_label.setText("SOME PROCESSES COULD NOT BE VERIFIED STOPPED")
        self.status_hint.setText("CONTROL STATION REMAINS OPEN — REVIEW DIAGNOSTICS")
        self.cancel_button.setEnabled(True)
        self.continue_button.setEnabled(True)

    def _on_completed(self, success, details):
        self._check_success = success
        self._check_details = details
        self.log.appendPlainText("\n".join(details))
        if success:
            for index in range(1, 5):
                self._set_step(index, "VERIFIED", "#00FF9C")
            self._set_progress(100)
        else:
            self._set_step(self._active_step, "REVIEW", "#FF9F1C")
            self._set_progress(80 if self._active_step == 4 else self.progress_bar.value())

    def _on_worker_finished(self):
        if self._check_success:
            self.overall_label.setText("READY")
            self.state_label.setText("SOFTWARE SESSION CHECK PASSED")
            self.status_hint.setText("SYSTEM READY — STARTING CONTROL STATION")
            QTimer.singleShot(900, self.accept)
            return
        self.overall_label.setText("ATTENTION REQUIRED")
        self.state_label.setText("STARTUP CHECK INCOMPLETE — USER DECISION REQUIRED")
        self.status_hint.setText("Review diagnostic output. Hardware and robot readiness are not tested here.")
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
