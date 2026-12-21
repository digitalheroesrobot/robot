"""Starts and switches the REAL and SIMULATION MoveIt environments."""

import os
import signal
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal


class RobotEnvironmentManager(QObject):
    state_changed = Signal(str, str, bool, bool)

    MOVEIT_DIR = (
        Path.home() / "openarmx_ws" / "openarmx_ros2"
        / "openarmx_bimanual_moveit_config"
    )
    SCRIPTS = {
        "REAL": "run_bimanual_moveit_with_can2.0.sh",
        "SIMULATION": "run_bimanual_moveit_sim.sh",
    }

    def __init__(self, rviz_widget, parent=None):
        super().__init__(parent)
        self.rviz = rviz_widget
        self._process = None
        self._mode = None
        self._last_mode = None
        self._pending_mode = None
        self._stopping = False
        self._stop_started = 0.0
        self._stop_stage = 0
        self._launch_timer = QTimer(self)
        self._launch_timer.setSingleShot(True)
        self._launch_timer.timeout.connect(self._start_rviz_if_alive)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._poll_environment)
        self._rviz_restart_timer = QTimer(self)
        self._rviz_restart_timer.setInterval(250)
        self._rviz_restart_timer.timeout.connect(self._restart_rviz_if_environment_alive)
        self._rviz_restart_attempts = 0
        self.rviz.embedded.connect(self._on_rviz_embedded)
        self.rviz.failed.connect(self._on_rviz_failed)

    @staticmethod
    def _group_exists(pid):
        if not pid or pid <= 1:
            return False
        try:
            os.killpg(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def activate(self, mode):
        mode = str(mode).upper()
        if mode not in self.SCRIPTS:
            self.deactivate()
            return
        if (
            self._mode == mode and self._process is not None
            and self._process.poll() is None
        ):
            if self.rviz.is_embedded or self.rviz.is_running:
                return
            self._rviz_restart_attempts = 0
            self._rviz_restart_timer.start()
            self._restart_rviz_if_environment_alive()
            return
        if self._process is not None or self.rviz.is_running:
            self._pending_mode = mode
            self._begin_stop()
            return
        self._launch(mode)

    def retry(self):
        mode = self._mode or self._last_mode
        if mode:
            self.activate(mode)

    def deactivate(self):
        self._pending_mode = None
        if self._process is not None or self.rviz.is_running:
            self._begin_stop()
        else:
            self._mode = None

    def _launch(self, mode):
        self._last_mode = mode
        script = self.MOVEIT_DIR / self.SCRIPTS[mode]
        if not self.MOVEIT_DIR.is_dir() or not script.is_file():
            self._mode = mode
            self.state_changed.emit(
                "FAILED", f"{mode} launch script not found: {script}", True, False
            )
            return
        if os.environ.get("XDG_SESSION_TYPE", "x11").lower() != "x11":
            self._mode = mode
            self.state_changed.emit(
                "FAILED", "RViz embedding requires an X11 desktop session.", True, False
            )
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            "export OPENARMX_EMBEDDED_RVIZ=1 && "
            f"cd {str(self.MOVEIT_DIR)!r} && exec bash {str(script)!r}"
        )
        log_path = Path("/tmp") / f"operator_station_{mode.lower()}.log"
        try:
            log = open(log_path, "ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=str(self.MOVEIT_DIR),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._log_file = log
        except OSError as exc:
            try:
                log.close()
            except Exception:
                pass
            self._process = None
            self._mode = mode
            self.state_changed.emit(
                "FAILED", f"Could not start {mode} environment: {exc}", True, False
            )
            return

        self._mode = mode
        self._stopping = False
        self.state_changed.emit(
            "STARTING", f"STARTING {mode} ENVIRONMENT...\nMoveIt is initializing.", False, False
        )
        self._poll_timer.start()
        self._launch_timer.start(1200)

    def _start_rviz_if_alive(self):
        if self._process is None or self._process.poll() is not None:
            self._fail("The robot environment launch exited before RViz started.")
            return
        self.state_changed.emit(
            "STARTING", f"STARTING {self._mode} 3D VIEW...\nWaiting for RViz window embedding.", False, True
        )
        self.rviz.start()

    def _poll_environment(self):
        if self._stopping:
            self._poll_stop()
            return
        if self._process is not None and self._process.poll() is not None:
            code = self._process.returncode
            if self._mode is not None:
                log_path = f"/tmp/operator_station_{self._mode.lower()}.log"
                self._fail(
                    f"{self._mode} environment exited (code {code}). Check {log_path}."
                )
            return

    def _on_rviz_embedded(self):
        if self._stopping or self._mode is None:
            return
        self._rviz_restart_timer.stop()
        self._rviz_restart_attempts = 0
        self.state_changed.emit(
            "READY", f"{self._mode} ENVIRONMENT READY", False, True
        )

    def _on_rviz_failed(self, message):
        if self._stopping or self._mode is None:
            return
        if self._process is None or self._process.poll() is not None:
            self._fail(
                f"Robot environment exited while RViz was starting. {message}"
            )
            return
        self._rviz_restart_attempts += 1
        if self._rviz_restart_attempts > 3:
            self._rviz_restart_timer.stop()
            self.state_changed.emit(
                "WARNING",
                f"{self._mode} ENVIRONMENT IS RUNNING, BUT 3D VIEW IS UNAVAILABLE. "
                f"{message} Use Retry to restart only the 3D view.",
                True,
                True,
            )
            return
        self.state_changed.emit(
            "STARTING",
            f"{self._mode} ENVIRONMENT IS RUNNING. RESTARTING 3D VIEW "
            f"({self._rviz_restart_attempts}/3)...",
            False,
            True,
        )
        self.rviz.stop_async()
        self._rviz_restart_timer.start()

    def _restart_rviz_if_environment_alive(self):
        if self._stopping or self._mode is None:
            self._rviz_restart_timer.stop()
            return
        if self._process is None or self._process.poll() is not None:
            self._rviz_restart_timer.stop()
            self._fail("The robot environment exited; the 3D view cannot be restarted.")
            return
        if self.rviz.is_running:
            return
        self._rviz_restart_timer.stop()
        self.rviz.start()

    def _fail(self, message):
        mode = self._mode or "ROBOT"
        self.state_changed.emit(
            "FAILED", f"{mode} ENVIRONMENT FAILED\n{message}", True, False
        )
        self._pending_mode = None
        self._begin_stop()

    def _begin_stop(self):
        if self._stopping:
            return
        self._stopping = True
        self._launch_timer.stop()
        self._rviz_restart_timer.stop()
        self._poll_timer.start()
        self._stop_started = time.monotonic()
        self._stop_stage = 0
        self.rviz.stop_async()
        if self._process is not None and self._group_exists(self._process.pid):
            try:
                os.killpg(self._process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        else:
            self._process = None

    def _poll_stop(self):
        process = self._process
        alive = process is not None and self._group_exists(process.pid)
        elapsed = time.monotonic() - self._stop_started
        if alive and elapsed >= 6.0 and self._stop_stage < 2:
            self._stop_stage = 2
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif alive and elapsed >= 4.0 and self._stop_stage < 1:
            self._stop_stage = 1
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        rviz_alive = self.rviz.is_running
        if alive or rviz_alive:
            return
        self._poll_timer.stop()
        if process is not None:
            process.poll()
        self._process = None
        self._mode = None
        self._stopping = False
        log = getattr(self, "_log_file", None)
        if log is not None:
            log.close()
            self._log_file = None
        pending = self._pending_mode
        self._pending_mode = None
        if pending:
            self._launch(pending)

    def shutdown(self):
        self._pending_mode = None
        self._launch_timer.stop()
        self._rviz_restart_timer.stop()
        self._poll_timer.stop()
        if self._process is not None and self._group_exists(self._process.pid):
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                if not self._group_exists(self._process.pid):
                    break
                try:
                    os.killpg(self._process.pid, sig)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and self._group_exists(self._process.pid):
                    time.sleep(0.05)
        process = self._process
        self._process = None
        if process is not None:
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.poll()
        if self.rviz.is_running:
            self.rviz.stop()
        log = getattr(self, "_log_file", None)
        if log is not None:
            log.close()
            self._log_file = None
