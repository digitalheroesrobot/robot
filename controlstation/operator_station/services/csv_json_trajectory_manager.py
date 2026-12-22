"""Launch the CSV/JSON trajectory and return-to-home scripts."""

import shlex
import subprocess
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal


class CsvJsonTrajectoryManager(QObject):
    state_changed = Signal(str, str)
    home_state_changed = Signal(str, str)

    WORKSPACE = Path.home() / "openarmx_ws"
    SCRIPTS_DIR = WORKSPACE / "openarmx-control" / "scripts"
    SCRIPT = SCRIPTS_DIR / "openarmx_csv_tcp_json_path.py"
    HOME_SCRIPT = SCRIPTS_DIR / "backhome.py"
    LOG_FILE = Path("/tmp/operator_station_csv_json_path.log")
    HOME_LOG_FILE = Path("/tmp/operator_station_backhome.log")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._log = None
        self._task = None
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._poll)

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    def start(self, selected_product):
        if not isinstance(selected_product, dict):
            self.state_changed.emit(
                "FAILED", "No product is selected. Select a product before START."
            )
            return False

        trajectories = selected_product.get("trajectories", {})
        csv_file = trajectories.get(1, trajectories.get("1"))
        if not csv_file:
            self.state_changed.emit(
                "FAILED",
                f"Selected product '{selected_product.get('name', 'UNKNOWN')}' "
                "does not contain a Robot 1 CSV trajectory.",
            )
            return False

        csv_path = Path(csv_file).expanduser()
        if not csv_path.is_file():
            self.state_changed.emit(
                "FAILED", f"Robot 1 CSV trajectory not found: {csv_path}"
            )
            return False

        return self._launch(
            self.SCRIPT, ["--csv", str(csv_path)], self.LOG_FILE,
            self.state_changed, "Robot 1 CSV/JSON trajectory controller",
        )

    def return_home(self):
        return self._launch(
            self.HOME_SCRIPT, ["--arm", "left", "--duration", "5"],
            self.HOME_LOG_FILE, self.home_state_changed,
            "return-to-home motion",
        )

    def _launch(self, script, arguments, log_path, signal, description):
        if self.is_running:
            signal.emit(
                "FAILED",
                f"Cannot start {description}: another robot motion is already running.",
            )
            return False

        setup = self.WORKSPACE / "install" / "setup.bash"
        if not script.is_file():
            signal.emit("FAILED", f"Program not found: {script}")
            return False
        if not setup.is_file():
            signal.emit("FAILED", f"ROS workspace setup not found: {setup}")
            return False

        command = (
            "set -eo pipefail; "
            "source /opt/ros/humble/setup.bash; "
            f"source {shlex.quote(str(setup))}; "
            f"cd {shlex.quote(str(script.parent))}; "
            f"exec python3 {shlex.quote(str(script))} "
            + " ".join(shlex.quote(value) for value in arguments)
        )
        try:
            self._log = log_path.open("ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=str(script.parent),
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
            signal.emit("FAILED", f"Could not start {description}: {exc}")
            return False

        self._task = (signal, description, log_path)
        signal.emit(
            "RUNNING",
            f"{description.capitalize()} started (PID {self._process.pid}). "
            f"Output: {log_path}",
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

        signal, description, log_path = self._task
        self._task = None
        if return_code == 0:
            signal.emit(
                "COMPLETED",
                f"{description.capitalize()} completed successfully. Log: {log_path}",
            )
        else:
            signal.emit(
                "FAILED",
                f"{description.capitalize()} exited with code {return_code}. "
                f"Check {log_path}",
            )
