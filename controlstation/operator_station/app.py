#!/usr/bin/env python3
"""Qt application setup and Operator Station window launch."""

import sys

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .window import OperatorHMI
from .services.robot_environment_manager import RobotEnvironmentManager
from .services.robot_status_monitor import RobotStatusMonitor
from .widgets.rviz_embed import RvizRenderPanelWidget
from .services.trajectory_visualization import TrajectoryVisualizationManager


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color:#D8E2EA; font-family:'DejaVu Sans'; font-size:14px; }
        #Root { background:#0B1118; border:1px solid #24404C; }
        #Brand { color:#F0F6FA; font-size:25px; font-weight:800; letter-spacing:1.2px; }
        #Clock { color:#56D9F2; font-family:monospace; font-size:36px; font-weight:800; padding:0 14px; }
        #Language { color:#AAB4BE; font-weight:700; padding:0 10px; }
        #ObjectSelect { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:4px; padding:13px 22px; font-size:15px; font-weight:700; min-width:165px; }
        #ProductThumbnail { color:#AFC2CD; background:#07121A; border:1px solid #286071; border-radius:4px; }
        #Menu { background:#0B1118; }
        #MenuButton { color:#AFC2CD; background:transparent; border:0; border-bottom:1px solid #263B48; border-radius:0; font-size:13px; font-weight:800; padding:5px 1px 8px 1px; text-align:center; }
        #MenuButton:checked { color:#55E6D2; background:#10202A; border:0; border-left:4px solid #36D9D0; }
        #PageHost { background:#0B1118; }
        #Boundary { background:#24404C; border:0; }
        #ViewPane { background:#050A10; border:1px solid #00AFC8; }
        #ViewTitle { color:#55E6D2; background:#0B1C26; font-size:13px; font-weight:700; letter-spacing:1px; }
        #ExpandButton { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:4px; font-size:13px; font-weight:800; padding:5px 12px; }
        #ViewPlaceholder { color:#A7BBC6; background:#050A10; font-size:14px; font-weight:500; padding:22px; }
        #RightRail { background:#0B1118; border:0; }
        #RightSection { background:#07121A; border:1px solid #24404C; }
        #SectionHeader { color:#C4F4F0; background:#0B1C26; border-bottom:1px solid #31515E; font-size:17px; font-weight:900; letter-spacing:1.2px; padding:8px 2px; }
        #MegaPoseView { color:#8199A5; background:#050A10; border:1px solid #24404C; font-size:14px; font-weight:700; }
        #LampHousing { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #344957, stop:0.22 #263744, stop:0.62 #17232D, stop:1 #080E14); border:3px solid #718491; border-radius:15px; }
        #LampHousingGreen { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #35634B, stop:0.22 #244A36, stop:0.62 #173326, stop:1 #091A12); border:3px solid #20F477; border-radius:15px; }
        #LampHousingRed { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #63343D, stop:0.22 #49252D, stop:0.62 #351C22, stop:1 #1B0D12); border:3px solid #FF4057; border-radius:15px; }
        #LampUnknown { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #B8C7D0, stop:0.18 #9AAAB4, stop:0.58 #687782, stop:0.86 #4C5B65, stop:1 #34424B); border:4px solid #D0D9DE; border-radius:27px; }
        #LampGreen { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #8BFFB7, stop:0.16 #42FF8D, stop:0.52 #00D957, stop:0.84 #00A944, stop:1 #006B2D); border:4px solid #C2FFD7; border-radius:27px; }
        #LampRed { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #FFB0B9, stop:0.16 #FF687A, stop:0.52 #F51F38, stop:0.84 #C90F2B, stop:1 #79091C); border:4px solid #FFD0D5; border-radius:27px; }
        #RobotLabel { color:#F0F6FA; font-size:13px; font-weight:900; letter-spacing:1.2px; }
        #MetricTile { background:#0C202A; border:1px solid #284754; border-left:3px solid #39CFC3; border-radius:2px; }
        #MetricName { color:#D0E3E9; font-size:15px; font-weight:800; letter-spacing:0.6px; }
        #MetricValue { color:#F0FFFC; font-family:monospace; font-size:27px; font-weight:900; }
        #StartButton { color:#55E6D2; background:#10202A; border:2px solid #36D9D0; border-radius:4px; font-size:21px; font-weight:700; }
        #StopButton { color:#F07A82; background:#24151A; border:2px solid #A84450; border-radius:4px; font-size:21px; font-weight:700; }
        #ResetButton { color:#42C7F5; background:#101B26; border:2px solid #286071; border-radius:4px; font-size:21px; font-weight:700; }
        #OtherPage { color:#55E6D2; background:#0B1118; font-size:26px; font-weight:700; }
        #DialogTitle { color:#55E6D2; font-size:24px; font-weight:700; }
        #Muted { color:#8199A5; }
        QLineEdit, QListWidget { color:#E5F7FA; background:#0B1C26; border:1px solid #24404C; padding:10px; font-size:17px; }
        QPushButton:disabled { color:#77818B; background:#171D23; border:1px solid #39434D; }
    """)
    window = OperatorHMI()

    # Keep the visualization ROS context isolated from the Qt and robot-status threads.
    visualization = TrajectoryVisualizationManager(window)
    def show_visualization_error(message):
        # Build the complete dialog in Qt so no platform-native light title or icon is shown.
        dialog = QDialog(window)
        dialog.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint
        )
        dialog.setModal(True)
        dialog.setObjectName("VisualizationErrorDialog")
        dialog.setMinimumWidth(560)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title_bar = QWidget(dialog)
        title_bar.setObjectName("ErrorTitleBar")
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(18, 10, 10, 10)
        title = QLabel("VISUALIZATION ERROR")
        title.setObjectName("ErrorTitle")
        title_layout.addWidget(title)
        title_layout.addStretch(1)
        close_button = QPushButton("×")
        close_button.setObjectName("ErrorCloseButton")
        close_button.setFixedSize(30, 30)
        close_button.clicked.connect(dialog.reject)
        title_layout.addWidget(close_button)
        layout.addWidget(title_bar)

        message_label = QLabel(str(message))
        message_label.setObjectName("ErrorMessage")
        message_label.setWordWrap(True)
        message_label.setMinimumWidth(500)
        layout.addWidget(message_label)

        footer = QWidget(dialog)
        footer.setObjectName("ErrorFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(12, 8, 12, 12)
        footer_layout.addStretch(1)
        ok_button = QPushButton("OK")
        ok_button.setObjectName("ErrorOkButton")
        ok_button.setFixedSize(140, 42)
        ok_button.clicked.connect(dialog.accept)
        footer_layout.addWidget(ok_button)
        layout.addWidget(footer)

        dialog.setStyleSheet("""
            #VisualizationErrorDialog {
                background:#0B1118;
                border:1px solid #286071;
            }
            #ErrorTitleBar {
                background:#0B1C26;
                border-bottom:1px solid #286071;
            }
            #ErrorTitle {
                color:#55E6D2;
                background:transparent;
                font-size:15px;
                font-weight:800;
                letter-spacing:1px;
            }
            #ErrorMessage {
                color:#D8E2EA;
                background:#0B1118;
                padding:22px 20px;
                font-size:14px;
            }
            #ErrorFooter { background:#0B1118; }
            #ErrorCloseButton {
                color:#AFC2CD;
                background:transparent;
                border:0;
                font-size:22px;
                font-weight:500;
            }
            #ErrorCloseButton:hover { color:#FFFFFF; background:#263B48; }
            #ErrorOkButton {
                color:#55E6D2;
                background:#0B1C26;
                border:1px solid #286071;
                border-radius:4px;
                font-size:14px;
                font-weight:800;
            }
            #ErrorOkButton:hover { background:#153541; }
        """)
        dialog.adjustSize()
        dialog.exec()

    visualization.error.connect(show_visualization_error)
    window.product_selected.connect(visualization.load_product)
    visualization.start()
    app.aboutToQuit.connect(visualization.stop)

    rviz_widget = RvizRenderPanelWidget(window.trajectory_pane)
    rviz_widget.embedded.connect(visualization.publish_now)
    window.set_environment_widget(rviz_widget)
    environment = RobotEnvironmentManager(rviz_widget, window)
    environment.state_changed.connect(window.set_environment_state)
    status_monitor = RobotStatusMonitor(window)
    status_monitor.status_changed.connect(window.set_robot_status)
    window.page_selected.connect(status_monitor.set_requested_mode)
    environment.state_changed.connect(status_monitor.set_environment_state)
    status_monitor.set_requested_mode(window.active_page)
    status_monitor.start()
    app.aboutToQuit.connect(status_monitor.stop)
    window.page_selected.connect(
        lambda page: environment.activate(page)
        if page in ("REAL", "SIMULATION") else environment.deactivate()
    )
    window.retry_environment.connect(environment.retry)
    window.set_shutdown_callback(environment.shutdown_async)
    environment.shutdown_progress.connect(window.update_shutdown_progress)
    environment.shutdown_complete.connect(window.finish_shutdown)
    window.showMaximized()
    QTimer.singleShot(0, lambda: environment.activate("REAL"))
    return app.exec()
