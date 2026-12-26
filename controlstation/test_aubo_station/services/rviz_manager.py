"""Launch the AUBO description viewer as a separate RViz2 process."""

import os
import signal
import subprocess
from pathlib import Path


class RvizManager:
    """Own the standalone AUBO-i5 RViz viewer process."""

    def __init__(self):
        self.process = None
        self.log_handle = None
        self.log_path = Path.home() / ".ros" / "test_aubo_station_rviz.log"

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
            return True, "AUBO RViz2 is already running."
        if not self.is_description_available():
            return False, (
                "The ROS package 'aubo_description' is not available in the "
                "current environment. Build/source the official AUBO description "
                "package first."
            )

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("ab", buffering=0)
        try:
            self.process = subprocess.Popen(
                ["ros2", "launch", "aubo_description", "aubo_viewer.launch.py"],
                stdin=subprocess.DEVNULL,
                stdout=self.log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self.process = None
            return False, f"Could not start RViz2: {exc}"
        return True, "Starting AUBO-i5 RViz2 viewer."

    def stop(self):
        process = self.process
        if process is None:
            self._close_log()
            return
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=3.0)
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
