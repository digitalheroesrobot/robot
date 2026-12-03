"""Main application window and page composition."""

from .common import (
    shutil,
    subprocess,
    datetime,
    Qt,
    QTimer,
    QProcess,
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QLabel,
    QTabWidget,
    QMessageBox,
    QProgressDialog,
    QComboBox,
    read_terminal_wrapper_pid,
)
from .i18n import current_language, set_language, translate
from .pages.device import DevicePage
from .pages.parameters import ParametersPage
from .pages.painting_work import PaintingWorkPage
from .pages.robot_control import RobotControlPage
from .shutdown import (
    stop_process_category,
    stop_ros2_daemon,
    verify_ros_rviz_stopped,
)

# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(translate("PAINTING ROBOT CONTROL SYSTEM"))
        # Explicitly request all standard window controls from the desktop
        # window manager, including the maximize/restore button.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1440, 900)
        self.init_ui()
        self.start_clock()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main = QVBoxLayout(central)
        main.setContentsMargins(10, 10, 10, 8)
        main.setSpacing(8)

        main.addWidget(self.create_header())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.device_page = DevicePage(log_callback=self.write_log)
        self.robot_control_page = RobotControlPage()
        self.parameters_page = ParametersPage(
            robot_control_page=self.robot_control_page,
            device_page=self.device_page,
        )
        self.painting_page = PaintingWorkPage()
        self.device_page.set_motor_calibration_guard(
            self.painting_page.motor_calibration_block_reason
        )
        self.tabs.addTab(self.painting_page, "01  PAINTING WORK")
        self.tabs.addTab(self.device_page, "02  DEVICE CONNECTION")
        self.tabs.addTab(self.robot_control_page, "03  ROBOT CONTROL")
        self.tabs.addTab(self.parameters_page, "04  PARAMETERS")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.device_page.set_startup_calibration_callback(
            self.painting_page.on_startup_calibration_finished
        )
        self.tabs.setCurrentWidget(self.painting_page)

        main.addWidget(self.tabs, 1)

    def _on_tab_changed(self, index):
        if self.tabs.widget(index) is self.painting_page:
            QTimer.singleShot(0, self.painting_page.on_page_activated)

    def create_header(self):
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(15, 10, 15, 10)

        brand = QVBoxLayout()
        title = QLabel("Painting Robot Control System")
        title.setObjectName("Brand")
        title.setWordWrap(True)
        subtitle = QLabel("ROBOT CONTROL STATION")
        subtitle.setObjectName("BrandSub")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        layout.addLayout(brand)
        layout.addStretch()

        system = QVBoxLayout()
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("Value")
        self.system_label = QLabel("SYSTEM STANDBY")
        self.system_label.setObjectName("Dim")
        system.addWidget(
            self.clock_label, alignment=Qt.AlignmentFlag.AlignRight
        )
        system.addWidget(
            self.system_label, alignment=Qt.AlignmentFlag.AlignRight
        )
        layout.addLayout(system)

        language_box = QVBoxLayout()
        language_title = QLabel("LANGUAGE")
        language_title.setObjectName("Dim")
        language_title.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.language_combo = QComboBox()
        self.language_combo.addItem("中文（普通话）", "zh")
        self.language_combo.addItem("English (US)", "en")
        self.language_combo.setMinimumWidth(150)
        self.language_combo.setCurrentIndex(0 if current_language() == "zh" else 1)
        self.language_combo.currentIndexChanged.connect(self.change_language)
        language_box.addWidget(language_title)
        language_box.addWidget(self.language_combo)
        layout.addLayout(language_box)
        return panel

    def change_language(self, index):
        language = self.language_combo.itemData(index)
        set_language(language)
        self.setWindowTitle(translate("PAINTING ROBOT CONTROL SYSTEM"))
        self.tabs.setTabText(0, "01  PAINTING WORK")
        self.tabs.setTabText(1, "02  DEVICE CONNECTION")
        self.tabs.setTabText(2, "03  ROBOT CONTROL")
        self.tabs.setTabText(3, "04  PARAMETERS")
        if hasattr(self, "painting_page"):
            self.painting_page.retranslate()

    def write_log(self, message):
        print(f"[CONTROL STATION] {message}", flush=True)

    def create_status_bar(self):
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(10, 5, 10, 5)

        statuses = [
            "ROS2: STANDBY",
            "CAN0: MONITORED IN DEVICE PAGE",
            "CAN1: MONITORED IN DEVICE PAGE",
            "LEFT ARM: STANDBY",
            "RIGHT ARM: STANDBY",
        ]
        for item in statuses:
            label = QLabel(item)
            label.setObjectName("Dim")
            layout.addWidget(label)
            layout.addStretch()
        return panel

    def start_clock(self):
        timer = QTimer(self)
        timer.timeout.connect(self.update_clock)
        timer.start(1000)
        self.clock_timer = timer
        self.update_clock()

    def update_clock(self):
        self.clock_label.setText(
            datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        )

    def closeEvent(self, event):
        robot_jobs = (
            self.robot_control_page.active_process_names()
            if hasattr(self, "robot_control_page") else []
        )
        device_jobs = []
        if hasattr(self, "device_page"):
            device = self.device_page
            if (
                device.motor_startup_worker is not None
                and device.motor_startup_worker.isRunning()
            ):
                device_jobs.append("MOTOR INITIALIZATION")
            if (
                (device.can_process is not None and device.can_process.state() != QProcess.ProcessState.NotRunning)
                or read_terminal_wrapper_pid(device.can_pid_file) is not None
            ):
                device_jobs.append("CAN SETUP")
            if (
                (device.motor_process is not None and device.motor_process.state() != QProcess.ProcessState.NotRunning)
                or read_terminal_wrapper_pid(device.motor_pid_file) is not None
            ):
                device_jobs.append("MOTOR CALIBRATION")
            if (
                (device.motor_manager_process is not None and device.motor_manager_process.state() != QProcess.ProcessState.NotRunning)
                or read_terminal_wrapper_pid(device.motor_manager_pid_file) is not None
            ):
                device_jobs.append("MOTOR MANAGER")

        painting_jobs = (
            self.painting_page.active_process_names()
            if hasattr(self, "painting_page") else []
        )
        parameter_jobs = (
            self.parameters_page.active_process_names()
            if hasattr(self, "parameters_page") else []
        )
        active = painting_jobs + robot_jobs + device_jobs + parameter_jobs
        if active:
            answer = QMessageBox.warning(
                self,
                "SHUT DOWN OPENARMX CONTROL STATION",
                "Closing the Control Station will stop all jobs launched by this application, "
                "including their ROS 2 process groups and embedded terminal sessions.\n\n"
                "Active jobs:\n• " + "\n• ".join(active) +
                "\n\nContinue with complete shutdown?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        progress = QProgressDialog(
            "Preparing safe shutdown...", None, 0, 8, self
        )
        progress.setWindowTitle("OPENARMX CONTROL STATION SHUTDOWN")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumWidth(560)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()

        history = []

        def shutdown_step(value, message):
            history.append(message)
            progress.setLabelText("\n".join(history))
            progress.setValue(value)
            QApplication.processEvents()
            self.write_log(message)

        try:
            shutdown_step(1, "[1/8] Stopping painting-work environment and CSV TCP job...")
            if hasattr(self, "painting_page"):
                self.painting_page.shutdown_all()
            shutdown_step(2, "[2/8] Stopping Robot Control jobs...")
            if hasattr(self, "robot_control_page"):
                self.robot_control_page.shutdown_all(graceful_timeout=15.0)
            shutdown_step(3, "[3/8] Stopping CAN setup, motor manager and calibration...")
            if hasattr(self, "device_page"):
                self.device_page.shutdown_all()
            shutdown_step(4, "[4/8] Stopping parameter and build processes...")
            if hasattr(self, "parameters_page"):
                self.parameters_page.shutdown_all()

            shutdown_step(5, "[5/8] Stopping RViz...")
            rviz_ok, rviz_targets, rviz_remaining = stop_process_category("rviz")
            if rviz_ok:
                rviz_text = (
                    f"RViz: STOPPED ({len(rviz_targets)} process(es))."
                    if rviz_targets else "RViz: NOT RUNNING — no RViz process found."
                )
            else:
                rviz_text = "RViz: STOP FAILED — " + ", ".join(
                    f'{p["name"]} (PID {p["pid"]})' for p in rviz_remaining
                )
            shutdown_step(5, rviz_text)

            shutdown_step(6, "[6/8] Stopping ROS 2 nodes and services...")
            ros_ok, ros_targets, ros_remaining = stop_process_category("ros")
            if ros_ok:
                ros_text = (
                    f"ROS 2 nodes/services: STOPPED ({len(ros_targets)} process(es))."
                    if ros_targets else "ROS 2 nodes/services: NOT RUNNING — no ROS process found."
                )
            else:
                ros_text = "ROS 2 shutdown incomplete — " + ", ".join(
                    f'{p["name"]} (PID {p["pid"]})' for p in ros_remaining
                )
            shutdown_step(6, ros_text)

            shutdown_step(7, "[7/8] Stopping ROS 2 CLI daemon...")
            daemon_ok, daemon_text = stop_ros2_daemon()
            history.append(daemon_text)
            progress.setLabelText("\n".join(history))
            QApplication.processEvents()
            self.write_log(daemon_text)

            shutdown_step(8, "[8/8] Verifying that no ROS 2 or RViz process remains...")
            verified, remaining = verify_ros_rviz_stopped()
            if not (rviz_ok and ros_ok and daemon_ok and verified):
                detail = "\n".join(remaining) if remaining else daemon_text
                progress.close()
                QMessageBox.critical(
                    self,
                    "SHUTDOWN INCOMPLETE",
                    "Some ROS 2/RViz processes could not be confirmed stopped. "
                    "The Control Station will remain open.\n\n" + detail,
                )
                event.ignore()
                return

            history.append("FINAL CHECK: PASS — no ROS 2 or RViz processes remain.")
            history.append("All ROS/RViz services are stopped. Control Station is closing.")
            progress.setLabelText("\n".join(history))
            progress.setValue(8)
            QApplication.processEvents()
            self.write_log("FINAL CHECK: PASS — ROS 2 and RViz are stopped.")

        except Exception as exc:
            progress.close()
            QMessageBox.critical(
                self,
                "SHUTDOWN INCOMPLETE",
                "A shutdown step failed. The Control Station will remain open "
                "so you can inspect the issue.\n\n" + str(exc),
            )
            event.ignore()
            return

        progress.close()
        event.accept()

# ============================================================
