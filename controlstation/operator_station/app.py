#!/usr/bin/env python3
"""Qt application setup and Operator Station window launch."""

import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .window import OperatorHMI
from .services.robot_environment_manager import RobotEnvironmentManager
from .services.robot_status_monitor import RobotStatusMonitor
from .widgets.rviz_embed import RvizRenderPanelWidget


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
        #LampHousing { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #52616B, stop:0.18 #29343D, stop:0.58 #111A22, stop:1 #070C11); border:3px solid #71818D; border-bottom:4px solid #05090D; border-radius:16px; }
        #LampHousingGreen { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #244B39, stop:0.2 #123B29, stop:1 #071A12); border:3px solid #20F477; border-bottom:4px solid #087A3B; border-radius:16px; }
        #LampHousingRed { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #54272D, stop:0.2 #3C171D, stop:1 #1B090D); border:3px solid #FF3948; border-bottom:4px solid #A90E20; border-radius:16px; }
        #LampUnknown { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #D5DDE2, stop:0.18 #9BA8B0, stop:0.72 #65737C, stop:1 #35414A); border:4px solid #111A20; border-top:3px solid #F0F5F7; border-radius:27px; }
        #LampGreen { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #B8FFD0, stop:0.12 #45FF88, stop:0.48 #00E85B, stop:0.86 #00B846, stop:1 #008A35); border:4px solid #B4FFD0; border-top:3px solid #F0FFF5; border-radius:27px; }
        #LampRed { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #FFD0D3, stop:0.12 #FF5967, stop:0.48 #FF142D, stop:0.86 #D90020, stop:1 #A90019); border:4px solid #FFB6BE; border-top:3px solid #FFF0F1; border-radius:27px; }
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
    rviz_widget = RvizRenderPanelWidget(window.trajectory_pane)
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
