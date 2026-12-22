"""Launch the CSV/JSON joint-trajectory controller from the Operator Station."""

import shlex
import subprocess
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal


class CsvJsonTrajectoryManager(QObject):
    state_changed = Signal(str, str)

    WORKSPACE = Path.home() / "openarmx_ws"
    SCRIPT = WORKSPACE / "openarmx-control" / "scripts" / "openarmx_csv_tcp_json_path.py"
    LOG_FILE = Path("/tmp/operator_station_csv_json_path.log")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._log = None
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._poll)

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    def start(self):
        """Run the controller once, using the active ROS 2 workspace environment."""
        if self.is_running:
            self.state_changed.emit(
                "RUNNING", "The CSV/JSON trajectory controller is already running."
            )
            return False

        setup = self.WORKSPACE / "install" / "setup.bash"
        if not self.SCRIPT.is_file():
            self.state_changed.emit(
                "FAILED", f"Controller script not found: {self.SCRIPT}"
            )
            return False
        if not setup.is_file():
            self.state_changed.emit(
                "FAILED", f"ROS workspace setup not found: {setup}"
            )
            return False

        command = (
            "set -eo pipefail; "
            "source /opt/ros/humble/setup.bash; "
            f"source {shlex.quote(str(setup))}; "
            f"cd {shlex.quote(str(self.SCRIPT.parent))}; "
            f"exec python3 {shlex.quote(str(self.SCRIPT))}"
        )
        try:
            self._log = self.LOG_FILE.open("ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=str(self.SCRIPT.parent),
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            if self._log is not None:
                self._log.close()
                self._log = None
            self._process = None
            self.state_changed.emit(
                "FAILED", f"Could not start trajectory controller: {exc}"
            )
            return False

        self.state_changed.emit(
            "RUNNING",
            f"Controller started (PID {self._process.pid}). Output: {self.LOG_FILE}",
        )
        self._timer.start()
        return True

    def _poll(self):
        if self._process is None:
            self._timer.stop()
            return
        return_code = self._process.poll()
        if return_code is None:
            return

        self._timer.stop()
        if self._log is not None:
            self._log.close()
            self._log = None
        self._process = None

        if return_code == 0:
            self.state_changed.emit(
                "COMPLETED",
                f"CSV/JSON trajectory controller completed successfully. Log: {self.LOG_FILE}",
            )
        else:
            self.state_changed.emit(
                "FAILED",
                f"CSV/JSON trajectory controller exited with code {return_code}. "
                f"Check {self.LOG_FILE}",
            )
