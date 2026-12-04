"""Main application window and page composition."""

import os

from math import cos, pi, sin

from PySide6.QtGui import QPixmap, QPainter, QPen, QFont, QColor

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

# HEADER HUD CLOCK
# ============================================================

class HUDClockWidget(QWidget):
    """Compact real-time HUD clock for the main window header."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(320, 88)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event):
        now = datetime.now()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        center_x = 44
        center_y = 44
        radius = 34

        painter.setPen(QPen(QColor("#20303D"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center_x - 39, center_y - 39, 78, 78)
        painter.setPen(QPen(QColor("#00E5FF"), 1.4))
        painter.drawArc(
            center_x - 36, center_y - 36, 72, 72,
            90 * 16, -int((now.second / 60.0) * 360 * 16)
        )
        painter.setPen(QPen(QColor("#258BFF"), 1))
        painter.drawArc(
            center_x - 31, center_y - 31, 62, 62,
            90 * 16, -int(((now.minute + now.second / 60.0) / 60.0) * 360 * 16)
        )

        for index in range(48):
            angle = (index / 48.0) * 2.0 * pi - pi / 2.0
            major = index % 4 == 0
            inner = radius - (8 if major else 4)
            outer = radius
            x1 = center_x + cos(angle) * inner
            y1 = center_y + sin(angle) * inner
            x2 = center_x + cos(angle) * outer
            y2 = center_y + sin(angle) * outer
            color = QColor("#00E5FF" if major else "#426273")
            painter.setPen(QPen(color, 1.5 if major else 0.8))
            painter.drawLine(round(x1), round(y1), round(x2), round(y2))

        painter.setPen(QPen(QColor("#00E5FF"), 1))
        painter.drawEllipse(center_x - 2, center_y - 2, 4, 4)

        painter.setPen(QColor("#00E5FF"))
        time_font = QFont("DejaVu Sans Mono", 22, QFont.Weight.Bold)
        painter.setFont(time_font)
        painter.drawText(94, 39, now.strftime("%H:%M:%S"))

        painter.setPen(QColor("#718895"))
        detail_font = QFont("DejaVu Sans", 8, QFont.Weight.Bold)
        painter.setFont(detail_font)
        painter.drawText(96, 57, now.strftime("%a  %d %b %Y").upper())

        painter.setPen(QColor("#258BFF"))
        painter.drawText(96, 74, "LOCAL SYSTEM TIME  //  LIVE")

        painter.end()


# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.development_mode = os.environ.get("OPENARMX_DEVELOPMENT_MODE") == "1"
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

        self.device_page = DevicePage(
            log_callback=self.write_log,
            development_mode=self.development_mode,
        )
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
        self.tabs.addTab(
            self.device_page,
            "02  DEVICE CONNECTION (DISABLED)" if self.development_mode else "02  DEVICE CONNECTION",
        )
        self.tabs.addTab(
            self.robot_control_page,
            "03  ROBOT CONTROL (DISABLED)" if self.development_mode else "03  ROBOT CONTROL",
        )
        self.tabs.addTab(self.parameters_page, "04  PARAMETERS")
        if self.development_mode:
            self.tabs.setTabEnabled(1, False)
            self.tabs.setTabEnabled(2, False)
            self.write_log(
                "DEVELOPMENT MODE ACTIVE: CAN setup, motor calibration, and real-robot controls are disabled."
            )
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

        brand = QHBoxLayout()
        brand.setSpacing(12)
        logo = QLabel()
        logo_path = os.path.join(
            os.path.dirname(__file__), "assets", "openarmx_control_station_logo.webp"
        )
        logo_pixmap = QPixmap(logo_path)
        if not logo_pixmap.isNull():
            logo.setPixmap(
                logo_pixmap.scaled(
                    78,
                    78,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        logo.setFixedSize(78, 78)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setAccessibleName("OpenArmX AI painting robot emblem")
        subtitle = QLabel("ROBOT CONTROL STATION")
        subtitle.setObjectName("BrandSub")
        brand.addWidget(logo)
        brand.addWidget(subtitle, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(brand)
        layout.addStretch()

        self.hud_clock = HUDClockWidget()
        layout.addWidget(
            self.hud_clock, alignment=Qt.AlignmentFlag.AlignVCenter
        )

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
        self.hud_clock.update()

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

            # Retry the complete ROS/RViz shutdown sequence automatically.
            # Some launch processes need more than one pass to exit cleanly.
            max_shutdown_attempts = 8
            shutdown_complete = False
            last_failure = []

            for attempt in range(1, max_shutdown_attempts + 1):
                if attempt == 1:
                    shutdown_step(5, "[5/8] Stopping RViz...")
                else:
                    shutdown_step(
                        5,
                        f"[SHUTDOWN RETRY {attempt}/{max_shutdown_attempts}] "
                        "Stopping remaining RViz and ROS 2 processes..."
                    )

                rviz_ok, rviz_targets, rviz_remaining = stop_process_category("rviz")
                ros_ok, ros_targets, ros_remaining = stop_process_category("ros")
                daemon_ok, daemon_text = stop_ros2_daemon()
                verified, remaining = verify_ros_rviz_stopped()

                last_failure = []
                if not rviz_ok:
                    last_failure.extend(
                        f'RViz: {p["name"]} (PID {p["pid"]})'
                        for p in rviz_remaining
                    )
                if not ros_ok:
                    last_failure.extend(
                        f'ROS 2: {p["name"]} (PID {p["pid"]})'
                        for p in ros_remaining
                    )
                if not daemon_ok:
                    last_failure.append(daemon_text)
                if not verified:
                    last_failure.extend(remaining)

                if rviz_ok and ros_ok and daemon_ok and verified:
                    shutdown_complete = True
                    break

                history.append(
                    f"Shutdown pass {attempt}/{max_shutdown_attempts} "
                    "did not finish; retrying automatically."
                )
                progress.setLabelText("\n".join(history + last_failure))
                QApplication.processEvents()
                time.sleep(min(0.5 * attempt, 2.0))

            if not shutdown_complete:
                detail = "\n".join(last_failure) or "Some ROS 2/RViz processes remain."
                progress.close()
                QMessageBox.critical(
                    self,
                    "SHUTDOWN INCOMPLETE",
                    f"Automatic shutdown retry ({max_shutdown_attempts} attempts) "
                    "could not stop every ROS 2/RViz process. "
                    "The Control Station will remain open.\n\n" + detail,
                )
                event.ignore()
                return

            shutdown_step(8, "[8/8] Final verification passed — no ROS 2 or RViz process remains.")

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
