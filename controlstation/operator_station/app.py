#!/usr/bin/env python3
"""Qt application setup and Operator Station window launch."""

import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from .window import OperatorHMI
from .config import ACTIVE_ROBOTS
from .services.robot_environment_manager import RobotEnvironmentManager
from .services.robot_status_monitor import RobotStatusMonitor
from .widgets.rviz_embed import RvizRenderPanelWidget
from .services.trajectory_visualization import TrajectoryVisualizationManager
from .services.csv_json_trajectory_manager import CsvJsonTrajectoryManager
from .services.painting_orchestrator import PaintingOrchestrator
from .services.megapose_pose_receiver import MegaPosePoseReceiver


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color:#D8E2EA; font-family:'DejaVu Sans'; font-size:14px; }
        #Root { background:#14232D; border:1px solid #42616D; }
        #Brand { color:#F0F6FA; font-size:25px; font-weight:800; letter-spacing:1.2px; }
        #Clock { color:#83E9F4; font-family:monospace; font-size:45px; font-weight:900; padding:0 6px; background:transparent; }
        #Language { color:#AAB4BE; font-weight:700; padding:0 10px; }
        #ObjectSelect { color:#DDFBF7; background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #285363,stop:1 #1A3845); border:1px solid #5795A2; border-radius:6px; padding:10px 18px; font-size:15px; font-weight:800; min-width:165px; spacing:10px; }
        #ProductThumbnail { color:#AFC2CD; background:#07121A; border:1px solid #286071; border-radius:4px; }
        #Menu { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #1B3542,stop:1 #132630); border-right:1px solid #3B5965; }
        #MenuButton { color:#C2D5DC; background:transparent; border:0; border-bottom:1px solid #38535F; border-radius:4px; font-size:12px; font-weight:800; padding:5px 1px 7px 1px; text-align:center; }
        #MenuButton:checked { color:#78F0E0; background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #244A58,stop:1 #1A3440); border:1px solid #4CA7A8; border-left:4px solid #55E6D2; }
        #PageHost { background:#14232D; }
        #Boundary { background:#24404C; border:0; }
        #ViewPane { background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1A303B,stop:1 #10202A); border:1px solid #426B78; }
        #ViewTitle { color:#8DE8E1; background:#1C3541; font-size:13px; font-weight:800; letter-spacing:1px; }
        #ExpandButton { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:4px; font-size:13px; font-weight:800; padding:5px 12px; }
        #ViewPlaceholder { color:#C2D4DA; background:#132630; font-size:14px; font-weight:500; padding:22px; }
        #RightRail { background:#142630; border:0; }
        #RightSection { background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1A303B,stop:1 #12242E); border:1px solid #3B5965; }
        #SectionHeader { color:#C4F4F0; background:#0B1C26; border-bottom:1px solid #31515E; font-size:17px; font-weight:900; letter-spacing:1.2px; padding:8px 2px; }
        #MegaPoseView { color:#AFC7D0; background:#10232D; border:1px solid #385763; font-size:14px; font-weight:700; }
        #LampHousing { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #344957, stop:0.22 #263744, stop:0.62 #17232D, stop:1 #080E14); border:3px solid #718491; border-radius:15px; }
        #LampHousingGreen { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #35634B, stop:0.22 #244A36, stop:0.62 #173326, stop:1 #091A12); border:3px solid #20F477; border-radius:15px; }
        #LampHousingRed { background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #63343D, stop:0.22 #49252D, stop:0.62 #351C22, stop:1 #1B0D12); border:3px solid #FF4057; border-radius:15px; }
        #LampUnknown { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #B8C7D0, stop:0.18 #9AAAB4, stop:0.58 #687782, stop:0.86 #4C5B65, stop:1 #34424B); border:4px solid #D0D9DE; border-radius:27px; }
        #LampGreen { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #8BFFB7, stop:0.16 #42FF8D, stop:0.52 #00D957, stop:0.84 #00A944, stop:1 #006B2D); border:4px solid #C2FFD7; border-radius:27px; }
        #LampRed { background:qradialgradient(cx:0.34, cy:0.28, radius:1.0, fx:0.34, fy:0.28, stop:0 #FFB0B9, stop:0.16 #FF687A, stop:0.52 #F51F38, stop:0.84 #C90F2B, stop:1 #79091C); border:4px solid #FFD0D5; border-radius:27px; }
        #RobotLabel { color:#F0F6FA; font-size:13px; font-weight:900; letter-spacing:1.2px; }
        #MetricTile { background:#0C202A; border:1px solid #284754; border-left:3px solid #39CFC3; border-radius:2px; }
        #PaintingSpeedTile { background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #285262,stop:0.48 #1B3D4B,stop:1 #17323F); border:1px solid #5C9BA5; border-left:5px solid #55E6D2; border-radius:5px; }
        #PaintingSpeedTitle { color:#E1FAF7; font-size:16px; font-weight:900; letter-spacing:1.1px; }
        #PaintingSpeedDigits { background:transparent; border:0; padding:0; }
        #MetricName { color:#D0E3E9; font-size:15px; font-weight:800; letter-spacing:0.6px; }
        #MetricValue { color:#83E9F4; font-family:monospace; font-size:30px; font-weight:900; padding:0; background:transparent; }
        #StartButton { color:#D9FFF7; background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #267B75,stop:1 #17534F); border:2px solid #55DCC8; border-radius:7px; font-size:20px; font-weight:900; padding:8px 24px; spacing:14px; }
        #StartButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #StopButton { color:#FFE5E7; background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #91434D,stop:1 #5B2832); border:2px solid #D76B78; border-radius:7px; font-size:20px; font-weight:900; padding:8px 24px; spacing:14px; }
        #StopButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #ResetButton { color:#DDF6FF; background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #326D8A,stop:1 #20465E); border:2px solid #5AA8C7; border-radius:7px; font-size:20px; font-weight:900; padding:8px 24px; spacing:14px; }
        #ResetButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #StartButton:hover:!disabled { background:#32958B; border-color:#8AFFF0; }
        #StartButton:pressed:!disabled { background:#12433F; }
        #StopButton:hover:!disabled { background:#A94E5A; border-color:#FFB2BA; }
        #StopButton:pressed:!disabled { background:#4D2028; }
        #ResetButton:hover:!disabled { background:#3D83A5; border-color:#A6E9FF; }
        #ResetButton:pressed:!disabled { background:#1A3B50; }
        #ObjectSelect:hover { background:#326B7B; border-color:#8AECE4; }
        #ExpandButton:hover { background:#1B3D49; border-color:#62D9D0; }
        #ExpandButton:pressed { background:#0D222C; }
        #OtherPage { color:#55E6D2; background:#0B1118; font-size:26px; font-weight:700; }
        #DialogTitle { color:#55E6D2; font-size:24px; font-weight:700; }
        #Muted { color:#8199A5; }
        QLineEdit, QListWidget { color:#E5F7FA; background:#0B1C26; border:1px solid #24404C; padding:10px; font-size:17px; }
        QMessageBox { color:#D8E2EA; background:#0B1118; border:1px solid #286071; }
        QMessageBox QLabel { color:#D8E2EA; background:transparent; }
        QMessageBox QPushButton {
            color:#55E6D2; background:#0B1C26; border:1px solid #286071;
            border-radius:4px; padding:8px 24px; min-width:90px; font-weight:700;
        }
        QMessageBox QPushButton:hover { background:#153541; }
        QPushButton:disabled { color:#77818B; background:#171D23; border:1px solid #39434D; }
    """)
    window = OperatorHMI()

    # Keep the visualization ROS context isolated from the Qt and robot-status threads.
    visualization = TrajectoryVisualizationManager(window)
    def show_visualization_error(message):
        dialog = QMessageBox(window)
        dialog.setOption(QMessageBox.Option.DontUseNativeDialog, True)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("VISUALIZATION ERROR")
        dialog.setText(str(message))
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)

        # Remove the horizontal gap between the standard error icon and message.
        layout = dialog.layout()
        if layout is not None:
            layout.setHorizontalSpacing(0)
        dialog.exec()

    visualization.error.connect(show_visualization_error)
    window.product_selected.connect(visualization.load_product)

    trajectory_runner = CsvJsonTrajectoryManager(window)
    painting_orchestrator = PaintingOrchestrator(window)
    visualization.entry_crossed.connect(painting_orchestrator.handle_entry_crossing)
    painting_orchestrator.metrics_changed.connect(
        lambda metrics: window.set_production_metrics(
            metrics.get("object_speed_mm_s"),
            metrics.get("entry_count", 0),
            metrics.get("fully_painted_count", 0),
        )
    )
    painting_orchestrator.painting_activity_changed.connect(
        visualization.set_robot_painting_active
    )
    visualization.tcp_speed_changed.connect(window.set_painting_speed)
    window.set_production_metrics(None, 0, 0)

    # Fake-input-only MegaPose receiver; the Control Station camera module stays untouched.
    megapose_receiver = MegaPosePoseReceiver(window)
    megapose_receiver.status_changed.connect(window.megapose_view.setText)

    def show_fake_megapose_pose(pose):
        window.megapose_view.setText(
            "FAKE MEGAPOSE INPUT\n"
            f"OBJECT ID: {pose['object_id']}\n"
            f"POSITION: X {pose['x']:.3f}  Y {pose['y']:.3f}  Z {pose['z']:.3f} m\n"
            f"RPY: {pose['roll']:.1f}  {pose['pitch']:.1f}  {pose['yaw']:.1f} deg\n"
            f"VELOCITY X: {pose['velocity'][0]:.3f} m/s\n"
            f"SEQUENCE: {pose['sequence']}"
        )

    megapose_receiver.pose_updated.connect(show_fake_megapose_pose)
    megapose_receiver.pose_updated.connect(visualization.update_megapose_pose)
    megapose_receiver.start()
    app.aboutToQuit.connect(megapose_receiver.stop)

    def on_trajectory_process_state(state, message):
        window.set_trajectory_process_state(state, message)
        if state in ("FAILED", "STOP_FAILED", "RESET_FAILED"):
            QMessageBox.critical(window, "ROBOT OPERATION REQUIRES ATTENTION", message)

    def on_painting_orchestrator_state(state, message):
        window.set_trajectory_process_state(state, message)
        if state == "RUNNING":
            if message.startswith("START armed"):
                visualization.arm_product_motion()
            else:
                visualization.resume_product_motion()
        elif state in ("PAUSING", "PAUSED", "PAUSE_FAILED", "STOPPING", "STOP_FAILED", "STOPPED"):
            visualization.pause_product_motion()
        elif state == "READY":
            visualization.reset_product_pose()
        if state in ("FAILED", "PAUSE_FAILED", "STOP_FAILED", "RESET_FAILED"):
            QMessageBox.critical(window, "ROBOT OPERATION REQUIRES ATTENTION", message)

    def on_home_process_state(state, message):
        window.set_reset_process_state(state, message)
        if state == "FAILED":
            QMessageBox.critical(window, "RETURN TO HOME FAILED", message)

    def request_return_home():
        if window.active_page == "REAL":
            active_robots = ", ".join(str(robot) for robot in ACTIVE_ROBOTS)
            pause_warning = (
                "\n\nPAUSE WAS NOT CONFIRMED. Physically verify that every robot "
                "is completely stationary before allowing HOME motion."
                if painting_orchestrator._state == "PAUSE_FAILED" else ""
            )
            answer = QMessageBox.warning(
                window,
                "REAL ROBOT HOME MOTION",
                "RESET will move all active real robots to HOME simultaneously. "
                f"Active robots: {active_robots}.\n\n"
                "Make sure every robot workspace is clear and it is safe to move."
                f"{pause_warning}\n\n"
                "Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        painting_orchestrator.reset()

    trajectory_runner.state_changed.connect(on_trajectory_process_state)
    painting_orchestrator.state_changed.connect(on_painting_orchestrator_state)
    trajectory_runner.home_state_changed.connect(on_home_process_state)
    # window.start_requested.connect(trajectory_runner.start)
    window.start_requested.connect(painting_orchestrator.start)
    window.stop_requested.connect(painting_orchestrator.stop)
    window.reset_requested.connect(request_return_home)
    visualization.start()
    app.aboutToQuit.connect(visualization.stop)
    app.aboutToQuit.connect(painting_orchestrator.shutdown)

    rviz_widget = RvizRenderPanelWidget(window.trajectory_pane)
    # Wait for the restarted RViz displays to initialize before replaying cached markers.
    def republish_visualization_after_embed():
        # RViz may recreate its MarkerArray subscriptions after a mode switch.
        # Replay cached STL/path markers several times while DDS discovery settles.
        for delay_ms in (500, 1500, 3000, 5000):
            QTimer.singleShot(delay_ms, visualization.publish_now)

    rviz_widget.embedded.connect(republish_visualization_after_embed)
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
