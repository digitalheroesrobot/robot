#!/usr/bin/env python3
"""Qt application setup and Operator Station window launch."""

import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from .window import OperatorHMI
from .config import ACTIVE_ROBOTS, USE_FAKE_MEGAPOSE
from .services.log_manager import start_timestamped_reader
from .services.robot_environment_manager import RobotEnvironmentManager
from .services.robot_status_monitor import RobotStatusMonitor
from .widgets.rviz_embed import RvizRenderPanelWidget
from .widgets.megapose_camera_embed import MegaPoseCameraWidget
from .services.trajectory_visualization import TrajectoryVisualizationManager
from .services.csv_json_trajectory_manager import CsvJsonTrajectoryManager
from .services.painting_orchestrator import PaintingOrchestrator
from .services.megapose_pose_receiver import MegaPosePoseReceiver


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color:#D8E2EA; font-family:'DejaVu Sans'; font-size:14px; }
        #Root { background:#0B1118; border:1px solid #24404C; }
        #Brand { color:#F0F6FA; font-size:25px; font-weight:800; letter-spacing:1.2px; }
        #Clock { color:#83E9F4; font-family:monospace; font-size:45px; font-weight:900; padding:0 6px; background:transparent; }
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
        #PaintingSpeedTile { background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #173744,stop:0.55 #102B37,stop:1 #0D222D); border:1px solid #397181; border-left:4px solid #55E6D2; border-radius:3px; }
        #PaintingSpeedTitle { color:#D5F7F5; font-size:14px; font-weight:900; letter-spacing:1.0px; }
        #PaintingSpeedDigits { color:#83E9F4; font-family:monospace; font-size:40px; font-weight:900; background:transparent; padding:0; }
        #MetricName { color:#D0E3E9; font-size:15px; font-weight:800; letter-spacing:0.6px; }
        #MetricValue { color:#83E9F4; font-family:monospace; font-size:30px; font-weight:900; padding:0; background:transparent; }
        #MetricDigits { color:#83E9F4; font-family:monospace; font-size:30px; font-weight:900; padding:0; background:transparent; }
        #StartButton { color:#55E6D2; background:#10202A; border:2px solid #36D9D0; border-radius:4px; font-size:21px; font-weight:700; }
        #StartButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #StopButton { color:#F07A82; background:#24151A; border:2px solid #A84450; border-radius:4px; font-size:21px; font-weight:700; }
        #StopButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #ResetButton { color:#42C7F5; background:#101B26; border:2px solid #286071; border-radius:4px; font-size:21px; font-weight:700; }
        #ResetButton:disabled { color:#68747D; background:#171D23; border:2px solid #39434D; }
        #OtherPage { color:#55E6D2; background:#0B1118; font-size:26px; font-weight:700; }
        QDialog#AdminAddProductDialog, QDialog#AdminPasswordDialog { color:#D8E2EA; background:#0B1118; }
        QDialog#AdminAddProductDialog QWidget { color:#D8E2EA; background:transparent; }
        QDialog#AdminAddProductDialog { background-color:#0B1118; }
        QFrame#AdminPreviewFrame, QFrame#AdminCameraFrame { background-color:#050A10; border:1px solid #31515E; }
        QFrame#AdminPreviewFrame QWidget { background-color:#07121A; }
        QDialog#AdminAddProductDialog QLineEdit { color:#E5F7FA; background:#0B1C26; border:1px solid #31515E; }
        QDialog#AdminAddProductDialog QPushButton { color:#55E6D2; background:#10232D; border:1px solid #31515E; border-radius:4px; padding:8px 16px; }
        QDialog#AdminAddProductDialog QPushButton:hover { background:#173744; }
        #AdminPage { color:#D8E2EA; background:#0B1118; border:0px; }
        QWidget#PageHost { background:#0B1118; border:0px; }
        QTabWidget#AdminTabs::pane { border-top:0px; }
        QTabWidget#AdminTabs { background:#0B1118; border:0; }
        QTabWidget#AdminTabs::pane { background:#0B1118; border:1px solid #24404C; top:-1px; }
        QTabWidget#AdminTabs>QWidget { background:#0B1118; }
        #AdminTabs QTabBar { background:#0B1118; border:0; }
        #AdminTabs QTabBar::tab { color:#AFC2CD; background:#0B1C26; border:1px solid #31515E; border-radius:0px; padding:12px 30px; min-width:130px; font-size:16px; font-weight:800; }
        #AdminTabs QTabBar::tab:selected { color:#55E6D2; background:#102A35; border:1px solid #36D9D0; }
        QFrame#AdminProductsFrame { background:#07121A; border:1px solid #31515E; }
        #AdminProductCard { background:#0C202A; border:1px solid #31515E; border-radius:0px; }
        #AdminProductCard QWidget { background:transparent; }
        #AdminProductName { color:#D8E6EB; background:transparent; border:0; font-weight:700; }
        #AdminProductCard QPushButton { color:#D8E6EB; background:#10232D; border:1px solid #31515E; border-radius:0px; padding:6px 4px; font-weight:700; }
        #AdminProductCard[selected="true"] { border:3px solid #83FFF0; background:#16414B; }
        #AdminPasswordDialog { background:#0B1118; border:1px solid #286071; }
        #AdminPasswordDialog QPushButton, #AdminPage QPushButton { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:4px; padding:10px 22px; font-weight:800; }
        #AdminPage QPushButton:checked { color:#07121A; background:#55E6D2; border:1px solid #83E9F4; }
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
    startup_recovery_ok = painting_orchestrator.recover_stale_state()
    window.set_operation_safety_check(
        lambda: painting_orchestrator.can_switch_mode
    )
    window.set_shutdown_guard(lambda: painting_orchestrator.can_shutdown)

    fk_solver_processes = {}
    fk_solver_log_readers = {}

    def start_fk_solvers():
        workspace = Path(__file__).resolve().parents[2]
        for robot_id in ACTIVE_ROBOTS:
            solver_script = (
                workspace
                / "openarmx-control"
                / "solvers"
                / f"robot{robot_id}_fk_solver.py"
            )
            if not solver_script.is_file():
                raise FileNotFoundError(
                    f"Robot {robot_id} KDL solver not found: {solver_script}"
                )
            process = subprocess.Popen(
                [sys.executable, str(solver_script)],
                cwd=str(workspace),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            fk_solver_processes[robot_id] = process
            fk_solver_log_readers[robot_id] = start_timestamped_reader(
                process.stdout, f"robot{robot_id}_fk_solver", f"robot{robot_id}_fk_solver"
            )

    def stop_fk_solvers():
        for robot_id, process in fk_solver_processes.items():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
        fk_solver_processes.clear()
        fk_solver_log_readers.clear()

    start_fk_solvers()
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

    if int(USE_FAKE_MEGAPOSE) == 1:
        # Preserve the existing synthetic JSON source and its validation unchanged.
        megapose_receiver = MegaPosePoseReceiver(window)
        megapose_receiver.status_changed.connect(window.megapose_view.setText)
        megapose_receiver.pose_updated.connect(visualization.update_megapose_pose)
        megapose_receiver.start()
        app.aboutToQuit.connect(megapose_receiver.stop)
    else:
        # Use a private copy of the Control Station camera widget; do not modify
        # or import its implementation into the Control Station package.
        megapose_camera = MegaPoseCameraWidget(
            Path.home() / "openarmx_ws" / "megapose6d_cpu",
            window,
        )
        window.set_megapose_widget(megapose_camera)
        megapose_camera.pose_updated.connect(visualization.update_megapose_pose)
        megapose_camera.pose_updated.connect(window.update_megapose_status)
        app.aboutToQuit.connect(megapose_camera.stop)

    def on_trajectory_process_state(state, message):
        window.set_trajectory_process_state(state, message)
        if state in ("FAILED", "RESET_FAILED"):
            QMessageBox.critical(window, "ROBOT OPERATION REQUIRES ATTENTION", message)

    def on_painting_orchestrator_state(state, message):
        window.set_trajectory_process_state(state, message)
        if state == "RUNNING":
            if message.startswith("START armed"):
                visualization.arm_product_motion()
            else:
                visualization.resume_product_motion()
        elif state in ("PAUSING", "PAUSED", "PAUSE_FAILED"):
            visualization.pause_product_motion()
        elif state == "READY":
            visualization.reset_product_pose()
        if state in ("FAILED", "PAUSE_FAILED", "RESET_FAILED"):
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
    window.pause_resume_requested.connect(painting_orchestrator.pause_or_resume)
    window.reset_requested.connect(request_return_home)
    visualization.start()
    app.aboutToQuit.connect(visualization.stop)
    app.aboutToQuit.connect(painting_orchestrator.shutdown)
    app.aboutToQuit.connect(stop_fk_solvers)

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
    if startup_recovery_ok:
        QTimer.singleShot(0, lambda: environment.activate("REAL"))
    else:
        QTimer.singleShot(
            0,
            lambda: QMessageBox.critical(
                window,
                "STARTUP RECOVERY BLOCKED",
                painting_orchestrator.startup_recovery_error,
            ),
        )
    return app.exec()
