"""Monitor real robot feedback for the operator HMI."""

import os
import subprocess
import threading
import time

from PySide6.QtCore import QThread, Signal


class RobotStatusMonitor(QThread):
    status_changed = Signal(int, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._requested_mode = None
        self._environment_ready = False
        self._stop_event = threading.Event()

    def set_requested_mode(self, mode):
        with self._lock:
            self._requested_mode = str(mode).upper()
            self._environment_ready = False

    def set_environment_state(self, state, _message, _retry=False, _show_rviz=False):
        with self._lock:
            self._environment_ready = (
                str(state).upper() in ("READY", "WARNING")
                and self._requested_mode == "REAL"
            )

    def stop(self):
        self._stop_event.set()
        self.wait(2500)

    @staticmethod
    def _ros_command(command, timeout):
        shell = (
            "source /opt/ros/humble/setup.bash >/dev/null 2>&1 && "
            "source ~/openarmx_ws/install/setup.bash >/dev/null 2>&1 && "
            + command
        )
        env = os.environ.copy()
        env["ROS2CLI_DISABLE_DAEMON"] = "1"
        try:
            result = subprocess.run(
                ["/bin/bash", "-lc", shell],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
                env=env,
            )
            return result.returncode, result.stdout
        except (OSError, subprocess.TimeoutExpired):
            return 1, ""

    def _is_fake_hardware(self, robot):
        node = f"/robot{robot}/robot{robot}_state_publisher"
        code, output = self._ros_command(
            f"ros2 param get {node} robot_description", 4.0
        )
        if code != 0:
            return None
        description = output.lower()
        fake_markers = (
            "mock_components/genericsystem",
            "fake_components/genericsystem",
            "fake_hardware",
        )
        return any(marker in description for marker in fake_markers)

    def _has_fresh_joint_state(self, robot):
        code, output = self._ros_command(
            f"ros2 topic echo --once /robot{robot}/joint_states", 1.5
        )
        if code != 0:
            return False
        return "position:" in output and "name:" in output

    def run(self):
        last_mode = None
        fake_hardware = {}
        while not self._stop_event.is_set():
            with self._lock:
                mode = self._requested_mode
                ready = self._environment_ready

            if mode != last_mode:
                fake_hardware = {}
                last_mode = mode

            if mode != "REAL" or not ready:
                label = "SIMULATION" if mode == "SIMULATION" else "OFFLINE"
                for robot in (1, 2, 3):
                    self.status_changed.emit(robot, "unknown", label)
            else:
                for robot in (1, 2, 3):
                    if self._stop_event.is_set():
                        break
                    if robot not in fake_hardware:
                        fake_hardware[robot] = self._is_fake_hardware(robot)

                    if fake_hardware[robot] is True:
                        self.status_changed.emit(robot, "unknown", "SIMULATED")
                    elif self._has_fresh_joint_state(robot):
                        self.status_changed.emit(robot, "green", "FEEDBACK OK")
                    else:
                        self.status_changed.emit(robot, "red", "NO FEEDBACK")

            for _ in range(8):
                if self._stop_event.wait(0.25):
                    break
