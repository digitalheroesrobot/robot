"""Start an RViz viewer whose joint states come only from the AUBO SDK bridge."""

import os
import signal
import subprocess
from pathlib import Path


class RvizManager:
    """Own the standalone SDK-driven AUBO-i5 RViz process."""

    def __init__(self):
        self.process = None
        self.log_handle = None
        self.log_path = Path.home() / ".ros" / "test_aubo_station_rviz.log"
        self.launch_file = (
            Path(__file__).resolve().parents[1]
            / "launch"
            / "aubo_sdk_viewer.launch.py"
        )

    @staticmethod
    def is_description_available():
        try:
            result = subprocess.run(
                ["ros2", "pkg", "prefix", "aubo_description"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    @property
    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        if self.is_running:
            return True, "AUBO SDK-driven RViz2 is already running."
        if not self.is_description_available():
            return False, (
                "The ROS package 'aubo_description' is not available in the "
                "current environment. Build/source the official AUBO description "
                "package first."
            )
        if not self.launch_file.is_file():
            return False, f"SDK viewer launch file was not found: {self.launch_file}"

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("ab", buffering=0)
        try:
            self.process = subprocess.Popen(
                [
                    "ros2", "launch", str(self.launch_file),
                    "robot_model:=aubo_i5",
                ],
                stdin=subprocess.DEVNULL,
                stdout=self.log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self.process = None
            return False, f"Could not start RViz2: {exc}"
        return True, "Starting SDK-driven AUBO-i5 RViz2 viewer."

    def stop(self):
        process = self.process
        if process is None:
            self._close_log()
            return
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=4.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=2.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        self.process = None
        self._close_log()

    def _close_log(self):
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
