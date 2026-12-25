"""Starts and switches the REAL and SIMULATION MoveIt environments."""

import os
import signal
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import ACTIVE_ROBOTS
from .log_manager import log_path as daily_log_path, start_timestamped_reader, write_log


class _ReaderManagedLog:
    @staticmethod
    def close():
        return


class RobotEnvironmentManager(QObject):
    state_changed = Signal(str, str, bool, bool)
    shutdown_progress = Signal(str)
    shutdown_complete = Signal()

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
        self._shutdown_requested = False
        self._last_shutdown_status = None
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
        self._moveit_ready = False
        self._moveit_started_at = 0.0
        self._last_moveit_check = 0.0
        self._moveit_missing_checks = 0
        self._moveit_startup_timeout = 60.0
        self.rviz.embedded.connect(self._on_rviz_embedded)
        self.rviz.failed.connect(self._on_rviz_failed)

    @staticmethod
    def _diag(event, **details):
        """Write environment-state diagnostics without cluttering the operator UI."""
        try:
            detail_text = " ".join(
                f"{key}={value!r}" for key, value in details.items()
            )
            write_log("hmi_diagnostics", event, detail_text, source="environment_manager")
        except OSError:
            pass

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
        if not mode:
            return
        if (
            self._mode == mode and self._process is not None
            and self._process.poll() is None
        ):
            self._rviz_restart_attempts = 0
            self.rviz.stop_async()
            self._rviz_restart_timer.start()
            return
        self.activate(mode)

    def deactivate(self):
        self._diag("DEACTIVATE_REQUEST", mode=self._mode)
        self._pending_mode = None
        if self._process is not None or self.rviz.is_running:
            self._begin_stop()
        else:
            self._mode = None

    def _launch(self, mode):
        self._diag("LAUNCH_REQUEST", mode=mode)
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
        log_key = mode.lower()
        log_file_path = daily_log_path(log_key)
        # A detached watchdog owns cleanup if the Operator Station disappears.
        parent_pid = os.getpid()
        supervisor_code = r"""
import ctypes
import os
import signal
import subprocess
import sys

parent_pid = int(sys.argv[1])
parent_stat = open(f"/proc/{parent_pid}/stat", encoding="utf-8").read()
parent_start = parent_stat.rsplit(")", 1)[1].split()[19]
pgid = os.getpgrp()

# Keep a direct parent-death signal as a backup for the launch wrapper.
ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)

watchdog_code = r'''
import os
import signal
import sys
import time

parent_pid = int(sys.argv[1])
parent_start = sys.argv[2]
pgid = int(sys.argv[3])

def parent_is_alive():
    try:
        fields = open(f"/proc/{parent_pid}/stat", encoding="utf-8").read().rsplit(")", 1)[1].split()
        return fields[0] != "Z" and fields[19] == parent_start
    except (FileNotFoundError, IndexError, OSError):
        return False

def group_has_live_processes():
    try:
        with os.scandir("/proc") as entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                try:
                    fields = open(entry.path + "/stat", encoding="utf-8").read().rsplit(")", 1)[1].split()
                    if fields[0] != "Z" and int(fields[2]) == pgid:
                        return True
                except (FileNotFoundError, IndexError, OSError, ValueError):
                    continue
    except OSError:
        return False
    return False

while group_has_live_processes():
    if not parent_is_alive():
        for sig, timeout in ((signal.SIGINT, 1.5), (signal.SIGTERM, 0.5), (signal.SIGKILL, 0.0)):
            if not group_has_live_processes():
                break
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and group_has_live_processes():
                time.sleep(0.05)
        break
    time.sleep(0.1)
'''

if os.getppid() != parent_pid:
    raise SystemExit(1)
subprocess.Popen(
    [sys.executable, "-c", watchdog_code, str(parent_pid), parent_start, str(pgid)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
if os.getppid() != parent_pid:
    os.killpg(pgid, signal.SIGINT)
    raise SystemExit(1)
os.execv(sys.argv[2], sys.argv[2:])
"""
        try:
            self._process = subprocess.Popen(
                [
                    "python3", "-c", supervisor_code, str(parent_pid),
                    "/bin/bash", "-lc", command,
                ],
                cwd=str(self.MOVEIT_DIR),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            start_timestamped_reader(
                self._process.stdout, log_key, f"{mode.lower()}_environment"
            )
            self._log_file = _ReaderManagedLog()
        except OSError as exc:
            self._process = None
            self._mode = mode
            self.state_changed.emit(
                "FAILED", f"Could not start {mode} environment: {exc}", True, False
            )
            return

        self._mode = mode
        self._stopping = False
        self._moveit_ready = False
        self._moveit_started_at = time.monotonic()
        self._last_moveit_check = 0.0
        self._moveit_missing_checks = 0
        self._diag("LAUNCH_STARTED", mode=mode, pid=self._process.pid)
        self.state_changed.emit(
            "STARTING", f"STARTING {mode} ENVIRONMENT...\nMoveIt is initializing.", False, False
        )
        self._poll_timer.start()
        self._launch_timer.start(1200)

    def _start_rviz_if_alive(self):
        self._diag(
            "RVIZ_START_TIMER",
            mode=self._mode,
            pid=self._process.pid if self._process else None,
            returncode=self._process.poll() if self._process else None,
        )
        if self._process is None or self._process.poll() is not None:
            self._fail("The robot environment launch exited before RViz started.")
            return
        # Keep MoveIt readiness intact while the RViz widget is being started.
        # The operator START button depends on this state remaining READY.
        state = "READY" if self._moveit_ready else "STARTING"
        message = (
            f"{self._mode} MOVEIT READY. Starting 3D view..."
            if self._moveit_ready
            else f"STARTING {self._mode} 3D VIEW...\nWaiting for RViz window embedding."
        )
        self.state_changed.emit(state, message, False, True)
        self.rviz.start()

    def _poll_environment(self):
        if self._stopping:
            self._poll_stop()
            return
        if self._process is not None and self._process.poll() is not None:
            code = self._process.returncode
            self._diag(
                "ENVIRONMENT_PROCESS_EXITED",
                mode=self._mode,
                pid=self._process.pid,
                returncode=code,
                rviz_running=self.rviz.is_running,
                rviz_embedded=self.rviz.is_embedded,
            )
            if self._mode is not None:
                log_file_path = daily_log_path(self._mode.lower())
                self._fail(
                    f"{self._mode} environment exited (code {code}). Check {log_file_path}."
                )
            return

        # Check MoveIt nodes only during startup; do not run ROS graph
        # discovery repeatedly after the environment has become ready.
        if not self._moveit_ready:
            now = time.monotonic()
            if now - self._last_moveit_check >= 1.0:
                self._last_moveit_check = now
                self._check_moveit_nodes()

    def _on_rviz_embedded(self):
        self._diag(
            "RVIZ_EMBEDDED_SIGNAL",
            mode=self._mode,
            stopping=self._stopping,
            process_pid=self._process.pid if self._process else None,
            process_returncode=self._process.poll() if self._process else None,
        )
        if self._stopping or self._mode is None:
            return
        self._rviz_restart_timer.stop()
        self._rviz_restart_attempts = 0

    def _on_rviz_failed(self, message):
        self._diag(
            "RVIZ_FAILED_SIGNAL",
            mode=self._mode,
            message=message,
            stopping=self._stopping,
            process_pid=self._process.pid if self._process else None,
            process_returncode=self._process.poll() if self._process else None,
        )
        if self._stopping or self._mode is None:
            return
        self._rviz_restart_timer.stop()
        self._diag(
            "RVIZ_EMBEDDING_IGNORED",
            mode=self._mode,
            message=message,
            moveit_ready=self._moveit_ready,
        )

    def _check_moveit_nodes(self):
        if self._stopping or self._mode is None or self._process is None:
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            "ros2 node list"
        )
        try:
            result = subprocess.run(
                ["/bin/bash", "-lc", command],
                cwd=str(self.MOVEIT_DIR),
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            nodes = {
                line.strip() for line in result.stdout.splitlines()
                if line.strip()
            }
            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr.strip() or f"ros2 node list exited {result.returncode}"
                )
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            self._diag("MOVEIT_NODE_CHECK_ERROR", mode=self._mode, error=str(exc))
            nodes = set()

        move_group_nodes = {1: "/move_group", 2: "/robot2/move_group", 3: "/robot3/move_group"}
        required_nodes = {move_group_nodes[robot] for robot in ACTIVE_ROBOTS}
        missing = sorted(required_nodes - nodes)

        if not missing:
            if not self._moveit_ready:
                self._moveit_ready = True
                self._moveit_missing_checks = 0
                self._diag("MOVEIT_READY", mode=self._mode, nodes=sorted(required_nodes))
                self.state_changed.emit(
                    "READY",
                    f"{self._mode} MOVEIT READY. All active move_group nodes are running.",
                    False,
                    self.rviz.is_running,
                )
            else:
                self._moveit_missing_checks = 0
            return

        self._diag(
            "MOVEIT_NODES_MISSING",
            mode=self._mode,
            missing=missing,
            ready=self._moveit_ready,
        )
        if not self._moveit_ready:
            elapsed = time.monotonic() - self._moveit_started_at
            self.state_changed.emit(
                "STARTING",
                f"STARTING {self._mode} MOVEIT...\nWaiting for: {', '.join(missing)}",
                False,
                self.rviz.is_running,
            )
            if elapsed >= self._moveit_startup_timeout:
                self._fail(
                    "MoveIt startup timed out. Missing move_group nodes: "
                    + ", ".join(missing)
                )
            return

        self._moveit_missing_checks += 1
        if self._moveit_missing_checks >= 3:
            self._fail(
                "A MoveIt move_group node stopped responding: "
                + ", ".join(missing)
            )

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
        self._diag(
            "FAIL_TRIGGERED",
            mode=mode,
            message=message,
            process_pid=self._process.pid if self._process else None,
            process_returncode=self._process.poll() if self._process else None,
            rviz_running=self.rviz.is_running,
            rviz_embedded=self.rviz.is_embedded,
        )
        self.state_changed.emit(
            "FAILED", f"{mode} ENVIRONMENT FAILED\n{message}", True, False
        )
        self._pending_mode = None
        self._begin_stop()

    def _begin_stop(self):
        self._diag(
            "BEGIN_STOP",
            mode=self._mode,
            stopping=self._stopping,
            process_pid=self._process.pid if self._process else None,
            process_returncode=self._process.poll() if self._process else None,
            rviz_running=self.rviz.is_running,
        )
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
        if alive and elapsed >= 2.0 and self._stop_stage < 1:
            self._stop_stage = 1
            self._diag("FORCE_STOP_MOVEIT", pid=process.pid, elapsed=elapsed)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        # Do not let stale process-group entries (for example, unreaped zombies)
        # block environment switching after SIGKILL has been delivered.
        force_stop_complete = (
            self._stop_stage >= 1
            and elapsed >= 2.5
        )
        if force_stop_complete:
            alive = False
            self._diag(
                "FORCE_STOP_COMPLETE",
                pid=process.pid if process is not None else None,
                process_group_still_reported=self._group_exists(process.pid) if process is not None else False,
                pending_mode=self._pending_mode,
                shutdown_requested=self._shutdown_requested,
            )

        rviz_alive = self.rviz.is_running
        if self._shutdown_requested:
            status = (
                f"RViz: {'STOPPING' if rviz_alive else 'STOPPED'}\n"
                f"MoveIt: {'STOPPING' if alive else 'STOPPED'}"
            )
            if status != self._last_shutdown_status:
                self._last_shutdown_status = status
                self.shutdown_progress.emit(status)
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
        if self._shutdown_requested:
            self._shutdown_requested = False
            self.shutdown_progress.emit("RViz: STOPPED\nMoveIt: STOPPED\nCleanup complete.")
            self.shutdown_complete.emit()
            return
        if pending:
            self._launch(pending)

    def shutdown_async(self):
        self._diag("SHUTDOWN_REQUEST", mode=self._mode)
        self._pending_mode = None
        self._shutdown_requested = True
        self._last_shutdown_status = None
        self._launch_timer.stop()
        self._rviz_restart_timer.stop()
        self.shutdown_progress.emit(
            f"RViz: {'STOPPING' if self.rviz.is_running else 'STOPPED'}\n"
            f"MoveIt: {'STOPPING' if self._process is not None else 'STOPPED'}"
        )
        self._begin_stop()

    def shutdown(self):
        self._diag("SHUTDOWN_REQUEST", mode=self._mode)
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
