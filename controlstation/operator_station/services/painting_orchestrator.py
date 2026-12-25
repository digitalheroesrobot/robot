"""Per-object painting orchestration and START/PAUSE/RESUME/RESET state control."""

import math
import os
import shlex
import signal
import subprocess
import time
import uuid
from datetime import datetime
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from .log_manager import (
    append_production_session, log_path as daily_log_path,
    start_timestamped_reader, write_log,
)

from ..config import (
    ACTIVE_ROBOTS,
    ROBOT_CONTROL_SCRIPTS,
    ROBOT_RESET_SCRIPTS,
    ROBOT_PAINTING_LOG_KEYS,
    ROBOT_HOME_LOG_KEYS,
    ROBOT_START_X,
)


class _ReaderManagedLog:
    """Compatibility handle; the reader thread owns and closes the process pipe."""

    @staticmethod
    def close():
        return


class PaintingOrchestrator(QObject):
    """Schedule painting tasks and coordinate PAUSE/RESUME and HOME RESET."""

    state_changed = Signal(str, str)
    metrics_changed = Signal(object)
    painting_activity_changed = Signal(int, bool)
    WORKSPACE = Path.home() / "openarmx_ws"
    SCRIPTS_DIR = WORKSPACE / "openarmx-control" / "scripts"
    SETUP_FILE = WORKSPACE / "install" / "setup.bash"
    IPC_DIR = Path("/tmp/openarmx_operator_station")
    PAUSE_TIMEOUT_SECONDS = 60.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = "READY"
        self._armed = False
        self._product = None
        self._sequence = 0
        self._seen_objects = set()
        self._objects = {}
        self._entry_crossing_count = 0
        self._fully_painted_count = 0
        self._fully_painted_objects = set()
        self._last_object_speed_mm_s = None
        self._production_session = None
        self._queues = {robot: deque() for robot in ACTIVE_ROBOTS}
        self._current = {robot: None for robot in ACTIVE_ROBOTS}
        self._reset_processes = {}
        self._reset_launch_failures = []
        self._startup_recovery_error = None
        self._pause_started_at = None
        self._pause_wait_started_at = None
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

    def _set_state(self, state, message):
        self._state = state
        self.state_changed.emit(state, message)
        self._write_log(state, message)

    def start(self, selected_product):
        if self._state != "READY":
            self.state_changed.emit(
                "FAILED", f"START is unavailable while the system state is {self._state}."
            )
            return False
        if self._startup_recovery_error is not None:
            self.state_changed.emit("FAILED", self._startup_recovery_error)
            return False
        if not isinstance(selected_product, dict):
            self.state_changed.emit("FAILED", "Select a product before START.")
            return False
        if not ACTIVE_ROBOTS:
            self.state_changed.emit("FAILED", "ACTIVE_ROBOTS is empty.")
            return False
        if not self.SETUP_FILE.is_file():
            self.state_changed.emit("FAILED", f"ROS workspace setup not found: {self.SETUP_FILE}")
            return False

        trajectories = selected_product.get("trajectories", {})
        for robot in ACTIVE_ROBOTS:
            csv_value = trajectories.get(robot, trajectories.get(str(robot)))
            if not csv_value or not Path(csv_value).expanduser().is_file():
                self.state_changed.emit(
                    "FAILED", f"Robot {robot} CSV trajectory is missing for "
                    f"{selected_product.get('name', 'selected product')}."
                )
                return False
            script_name = ROBOT_CONTROL_SCRIPTS.get(robot)
            script = self.SCRIPTS_DIR / script_name if script_name else None
            if script is None or not script.is_file():
                self.state_changed.emit(
                    "FAILED", f"Robot {robot} controller script is not available: {script}"
                )
                return False

        self.IPC_DIR.mkdir(parents=True, exist_ok=True)
        self._product = dict(selected_product)
        self._production_session = {
            "session_id": datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_")
            + uuid.uuid4().hex[:8],
            "start_datetime": datetime.now().astimezone(),
            "start_monotonic": time.monotonic(),
            "entry_count_start": self._entry_crossing_count,
            "fully_painted_count_start": self._fully_painted_count,
            "expected_runtime_sec": selected_product.get("expected_runtime_sec"),
            "product_name": selected_product.get("name"),
            "environment": selected_product.get("environment"),
        }
        self._armed = True
        self._objects.clear()
        self._last_object_speed_mm_s = None
        self._emit_metrics(None)
        self._timer.start()
        self._set_state(
            "RUNNING",
            f"START armed. Waiting for MegaPose objects to cross the entry point. "
            f"Active robots: {ACTIVE_ROBOTS}.",
        )
        return True

    def pause_or_resume(self):
        if self._state == "PAUSED":
            return self.resume()
        if self._state == "PAUSE_FAILED":
            return self.retry_pause()
        return self.pause()

    def pause(self):
        if self._state != "RUNNING":
            self.state_changed.emit("FAILED", f"PAUSE is unavailable while state is {self._state}.")
            return False
        self._pause_started_at = time.monotonic()
        self._pause_wait_started_at = self._pause_started_at
        self._set_state("PAUSING", "PAUSE requested. Waiting for every active robot's MoveIt execution action to reach a terminal state.")
        for robot, current in self._current.items():
            if current is None:
                continue
            if current.get("speed_active"):
                current["speed_active"] = False
                self.painting_activity_changed.emit(robot, False)
            try:
                current["pause_file"].write_text("PAUSE\n", encoding="utf-8")
                self._write_log("ROBOT_PAUSE_REQUESTED", f"robot={robot} pid={current['process'].pid}")
            except OSError as error:
                self._write_log("ROBOT_PAUSE_REQUEST_FAILED", f"robot={robot}: {error}")
        self._timer.start()
        self._poll()
        return True

    def retry_pause(self):
        if self._state != "PAUSE_FAILED":
            return False
        if self._pause_started_at is None:
            self._pause_started_at = time.monotonic()
        self._pause_wait_started_at = time.monotonic()
        self._set_state("PAUSING", "Retrying PAUSE for robots without a confirmed MoveIt terminal state.")
        for robot, current in self._current.items():
            if current is None or current["process"].poll() is not None:
                continue
            if self._read_marker(current["pause_ack_file"]) == "PAUSED":
                continue
            try:
                current["pause_file"].write_text("PAUSE\n", encoding="utf-8")
                self._write_log("ROBOT_PAUSE_RETRY_SENT", f"robot={robot} pid={current['process'].pid}")
            except OSError as error:
                self._write_log("ROBOT_PAUSE_RETRY_FAILED", f"robot={robot}: {error}")
        self._timer.start()
        self._poll()
        return True

    def resume(self):
        if self._state != "PAUSED":
            self.state_changed.emit("FAILED", f"RESUME is unavailable while state is {self._state}.")
            return False
        paused_for = max(0.0, time.monotonic() - (self._pause_started_at or time.monotonic()))
        for robot, current in self._current.items():
            if current is None:
                continue
            try:
                current["resume_file"].write_text("RESUME\n", encoding="utf-8")
            except OSError as error:
                self._write_log("ROBOT_RESUME_REQUEST_FAILED", f"robot={robot}: {error}")
                self._set_state("PAUSE_FAILED", f"Could not signal RESUME to robot {robot}: {error}")
                return False
        for current in self._current.values():
            if current is not None:
                current["task"]["arrival_time"] += paused_for
        for queue in self._queues.values():
            for task in queue:
                task["arrival_time"] += paused_for
        self._pause_started_at = None
        self._pause_wait_started_at = None
        self._armed = True
        self._set_state("RUNNING", f"RESUME requested. Continuing saved trajectory positions; paused for {paused_for:.2f}s.")
        self._timer.start()
        self._poll()
        return True

    def _poll_pause(self):
        pending = []
        failures = []
        for robot, current in list(self._current.items()):
            if current is None:
                continue
            return_code = current["process"].poll()
            if return_code is not None:
                if return_code == 0:
                    task = current["task"]
                    self._write_log(
                        "ROBOT_TASK_COMPLETED_DURING_PAUSE",
                        f"robot={robot} object_id={task['object_id']} return_code=0",
                    )
                    if not current.get("log_closed"):
                        current["log"].close()
                        current["log_closed"] = True
                    self._record_task_completion(current["task"], robot)
                    self._cleanup_task_files(current)
                    self._current[robot] = None
                else:
                    failures.append(robot)
                continue
            if self._read_marker(current["pause_ack_file"]) != "PAUSED":
                pending.append(robot)
        if failures:
            self._set_state("PAUSE_FAILED", f"Robot controller(s) exited before PAUSE confirmation: {tuple(failures)}. Do not RESUME; inspect robot state.")
            self._timer.stop()
            return
        if not pending:
            self._set_state("PAUSED", "All active robots' MoveIt execution actions reached terminal states. Controller processes and queued tasks remain preserved; RESUME continues from the nearest saved trajectory waypoint.")
            self._timer.stop()
        elif (
            self._pause_wait_started_at is not None
            and time.monotonic() - self._pause_wait_started_at >= self.PAUSE_TIMEOUT_SECONDS
        ):
            self._set_state(
                "PAUSE_FAILED",
                f"PAUSE was not confirmed by robot(s) {tuple(pending)} within "
                f"{self.PAUSE_TIMEOUT_SECONDS:.1f}s. Do not RESUME; verify the MoveIt stop request and physical robot state.",
            )
            self._timer.stop()


    def reset(self):
        if self._state == "PAUSE_FAILED":
            moving_controllers = [
                robot for robot, current in self._current.items()
                if (
                    current is not None
                    and current["process"].poll() is None
                    and self._read_marker(current["pause_ack_file"]) != "PAUSED"
                )
            ]
            if moving_controllers:
                self._set_state(
                    "PAUSE_FAILED",
                    f"RESET blocked because controller process(es) {tuple(moving_controllers)} "
                    "are still active after an unconfirmed PAUSE. Verify physical standstill "
                    "and stop motion before requesting HOME.",
                )
                return False
        if self._state not in ("PAUSED", "PAUSE_FAILED", "RESET_FAILED"):
            self.state_changed.emit(
                "FAILED", f"RESET is available only after all robots are paused; current state={self._state}."
            )
            return False
        if not ACTIVE_ROBOTS:
            self.state_changed.emit("FAILED", "ACTIVE_ROBOTS is empty.")
            return False
        if not self.SETUP_FILE.is_file():
            self.state_changed.emit("RESET_FAILED", f"ROS workspace setup not found: {self.SETUP_FILE}")
            return False

        scripts = {}
        for robot in ACTIVE_ROBOTS:
            script_name = ROBOT_RESET_SCRIPTS.get(robot)
            script = self.SCRIPTS_DIR / script_name if script_name else None
            if script is None or not script.is_file():
                self.state_changed.emit(
                    "RESET_FAILED",
                    f"Robot {robot} HOME script is not available: {script}",
                )
                return False
            scripts[robot] = script

        self._reset_processes.clear()
        self._reset_launch_failures = []
        if self._state in ("PAUSED", "PAUSE_FAILED"):
            for robot, current in self._current.items():
                if current is None:
                    continue
                try:
                    current["process"].terminate()
                    current["process"].wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    current["process"].kill()
                    current["process"].wait(timeout=1.0)
                except OSError as error:
                    self._write_log("PAUSED_CONTROLLER_CLOSE_FAILED", f"robot={robot}: {error}")
                try:
                    current["log"].close()
                except OSError:
                    pass
                self._cleanup_task_files(current)
        self._set_state(
            "RESETTING",
            f"Starting HOME return for active robots simultaneously: {ACTIVE_ROBOTS}.",
        )
        self.IPC_DIR.mkdir(parents=True, exist_ok=True)

        for robot in ACTIVE_ROBOTS:
            script = scripts[robot]
            log_key = ROBOT_HOME_LOG_KEYS[robot]
            log_file_path = daily_log_path(log_key)
            command = (
                "set -eo pipefail; source /opt/ros/humble/setup.bash; "
                f"source {shlex.quote(str(self.SETUP_FILE))}; "
                f"cd {shlex.quote(str(script.parent))}; "
                f"exec python3 {shlex.quote(str(script))} --arm left"
            )
            log = _ReaderManagedLog()
            try:
                process = subprocess.Popen(
                    ["/bin/bash", "-lc", command],
                    cwd=str(script.parent),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                start_timestamped_reader(
                    process.stdout, log_key, f"robot{robot}_home"
                )
                self._reset_processes[robot] = {
                    "process": process, "log": log, "log_path": log_file_path,
                }
                self._write_log(
                    "HOME_PROCESS_STARTED",
                    f"robot={robot} pid={process.pid} script={script.name} log={log_file_path}",
                )
            except OSError as error:
                if log is not None:
                    log.close()
                self._reset_launch_failures.append(robot)
                self._write_log("HOME_PROCESS_LAUNCH_FAILED", f"robot={robot}: {error}")

        if not self._reset_processes:
            self._set_state(
                "RESET_FAILED",
                f"No HOME process could be started. Failed robots: {self._reset_launch_failures}.",
            )
            return False

        self._timer.start()
        self._poll()
        return True

    def handle_entry_crossing(self, pose):
        if not self._armed or self._state != "RUNNING":
            return
        try:
            object_id = int(pose["object_id"])
            entry_x = float(pose.get("entry_x", pose["x"]))
            velocity = tuple(float(value) for value in pose["velocity"])
            entry_time = float(pose["monotonic_timestamp"])
            velocity_valid = pose.get("velocity_valid") is True
            if len(velocity) != 3:
                raise ValueError("velocity must contain three components")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            self._write_log("INVALID_ENTRY_SAMPLE", str(error))
            return

        if object_id in self._seen_objects:
            return
        self._seen_objects.add(object_id)
        self._entry_crossing_count += 1
        speed_mm_s = (
            velocity[0] * 1000.0
            if velocity_valid and all(math.isfinite(value) for value in velocity)
            else None
        )
        self._emit_metrics(speed_mm_s)
        if (
            not velocity_valid or not all(math.isfinite(value) for value in velocity)
            or not math.isfinite(entry_x) or not math.isfinite(entry_time)
            or velocity[0] <= 0.0
        ):
            self._write_log(
                "INVALID_OBJECT_VELOCITY",
                f"object_id={object_id} velocity={velocity!r} velocity_valid={velocity_valid}",
            )
            return

        self._sequence += 1
        captured = {
            "object_id": object_id,
            "sequence": self._sequence,
            "pose": {key: pose.get(key) for key in (
                "x", "y", "z", "roll", "pitch", "yaw", "quaternion"
            )},
            "velocity": velocity,
            "entry_x": entry_x,
            "entry_timestamp": entry_time,
            "completed_robots": set(),
        }
        self._objects[object_id] = captured
        self._write_log(
            "OBJECT_ENTRY_CAPTURED",
            f"object_id={object_id} pose={captured['pose']!r} "
            f"velocity={velocity!r} entry_timestamp={entry_time:.6f}",
        )

        for robot in ACTIVE_ROBOTS:
            start_x = float(ROBOT_START_X[robot])
            if not math.isfinite(start_x) or start_x < entry_x:
                self._write_log(
                    "ROBOT_START_X_INVALID",
                    f"object_id={object_id} robot={robot} entry_x={entry_x:.6f} "
                    f"start_x={start_x!r}; task skipped",
                )
                continue
            arrival_time = entry_time + (start_x - entry_x) / velocity[0]
            self._queues[robot].append({
                **captured, "robot": robot, "start_x": start_x,
                "arrival_time": arrival_time,
                "csv_file": self._product["trajectories"].get(
                    robot, self._product["trajectories"].get(str(robot))
                ),
            })
            self._write_log(
                "ROBOT_TASK_QUEUED",
                f"object_id={object_id} robot={robot} start_x={start_x:.6f} "
                f"arrival_in={arrival_time-entry_time:.3f}s",
            )
            self._start_next(robot)

    def _emit_metrics(self, object_speed_mm_s=None):
        self._last_object_speed_mm_s = object_speed_mm_s
        self.metrics_changed.emit({
            "object_speed_mm_s": self._last_object_speed_mm_s,
            "entry_count": self._entry_crossing_count,
            "fully_painted_count": self._fully_painted_count,
        })

    def _record_task_completion(self, task, robot):
        object_id = task["object_id"]
        captured = self._objects.get(object_id)
        if captured is None:
            self._write_log(
                "COMPLETION_WITHOUT_OBJECT_RECORD",
                f"object_id={object_id} robot={robot}; object was not eligible for completion count",
            )
            return
        completed = captured.setdefault("completed_robots", set())
        completed.add(int(robot))
        self._write_log(
            "OBJECT_ROBOT_PAINT_COMPLETED",
            f"object_id={object_id} robot={robot} completed={tuple(sorted(completed))}",
        )
        if (
            object_id not in self._fully_painted_objects
            and bool(ACTIVE_ROBOTS)
            and set(ACTIVE_ROBOTS).issubset(completed)
        ):
            self._fully_painted_objects.add(object_id)
            self._fully_painted_count += 1
            self._write_log(
                "OBJECT_FULLY_PAINTED",
                f"object_id={object_id} completed_robots={tuple(sorted(completed))}",
            )
            self._emit_metrics(self._last_object_speed_mm_s)

    def _start_next(self, robot):
        if self._state != "RUNNING" or self._current[robot] is not None or not self._queues[robot]:
            return
        task = self._queues[robot].popleft()
        if time.monotonic() >= task["arrival_time"]:
            self._write_log(
                "ROBOT_TASK_MISSED_START_X",
                f"object_id={task['object_id']} robot={robot} "
                f"target_x={task['start_x']:.6f}; object already reached/passed target",
            )
            self._start_next(robot)
            return

        task_id = f"{task['object_id']}_{task['sequence']}_{robot}"
        ready_file = self.IPC_DIR / f"{task_id}.ready"
        trigger_file = self.IPC_DIR / f"{task_id}.trigger"
        stop_ack_file = self.IPC_DIR / f"{task_id}.stop_ack"
        stop_retry_file = self.IPC_DIR / f"{task_id}.stop_retry"
        phase_file = self.IPC_DIR / f"{task_id}.phase"
        pause_file = self.IPC_DIR / f"{task_id}.pause"
        resume_file = self.IPC_DIR / f"{task_id}.resume"
        pause_ack_file = self.IPC_DIR / f"{task_id}.pause_ack"
        for path in (ready_file, trigger_file, stop_ack_file, stop_retry_file, phase_file, pause_file, resume_file, pause_ack_file):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        script = self.SCRIPTS_DIR / ROBOT_CONTROL_SCRIPTS[robot]
        csv_file = Path(task["csv_file"]).expanduser()
        log_key = ROBOT_PAINTING_LOG_KEYS[robot]
        log_file_path = daily_log_path(log_key)
        command = (
            "set -eo pipefail; source /opt/ros/humble/setup.bash; "
            f"source {shlex.quote(str(self.SETUP_FILE))}; "
            f"cd {shlex.quote(str(script.parent))}; "
            f"exec python3 {shlex.quote(str(script))} "
            f"--csv {shlex.quote(str(csv_file))} "
            f"--ready-file {shlex.quote(str(ready_file))} "
            f"--trigger-file {shlex.quote(str(trigger_file))} "
            f"--stop-ack-file {shlex.quote(str(stop_ack_file))} "
            f"--stop-retry-file {shlex.quote(str(stop_retry_file))} "
            f"--phase-file {shlex.quote(str(phase_file))} "
            f"--pause-file {shlex.quote(str(pause_file))} "
            f"--resume-file {shlex.quote(str(resume_file))} "
            f"--pause-ack-file {shlex.quote(str(pause_ack_file))}"
        )
        log = _ReaderManagedLog()
        try:
            process = subprocess.Popen(
                ["/bin/bash", "-lc", command], cwd=str(script.parent),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            start_timestamped_reader(
                process.stdout, log_key, f"robot{robot}_painting"
            )
        except OSError as error:
            self._write_log(
                "CONTROLLER_LAUNCH_FAILED",
                f"object_id={task['object_id']} robot={robot}: {error}",
            )
            self._start_next(robot)
            return

        self._current[robot] = {
            "task": task, "process": process, "log": log,
            "speed_active": False,
            "ready_file": ready_file, "trigger_file": trigger_file,
            "stop_ack_file": stop_ack_file,
            "stop_retry_file": stop_retry_file,
            "phase_file": phase_file,
            "pause_file": pause_file, "resume_file": resume_file,
            "pause_ack_file": pause_ack_file,
            "triggered": False, "log_path": log_file_path,
        }
        self._write_log(
            "CONTROLLER_STARTED",
            f"object_id={task['object_id']} robot={robot} pid={process.pid}",
        )

    @staticmethod
    def _read_marker(path):
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _cleanup_task_files(self, current):
        for path in (
            current["ready_file"], current["trigger_file"],
            current["stop_ack_file"], current["stop_retry_file"],
            current["phase_file"], current.get("pause_file"), current.get("resume_file"),
            current.get("pause_ack_file"),
        ):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _poll_reset(self):
        for robot, current in list(self._reset_processes.items()):
            return_code = current["process"].poll()
            if return_code is None:
                continue
            current["log"].close()
            if return_code == 0:
                self._write_log(
                    "HOME_VERIFIED",
                    f"robot={robot} return_code=0 log={current['log_path']}",
                )
            else:
                self._reset_launch_failures.append(robot)
                self._write_log(
                    "HOME_FAILED",
                    f"robot={robot} return_code={return_code} log={current['log_path']}",
                )
            del self._reset_processes[robot]

        if self._reset_processes:
            return
        if self._reset_launch_failures:
            failed = tuple(sorted(set(self._reset_launch_failures)))
            self._set_state(
                "RESET_FAILED",
                f"HOME return failed for robot(s): {failed}. Check the individual HOME logs, then retry RESET.",
            )
        else:
            self._finish_production_session()
            self._armed = False
            self._product = None
            self._objects.clear()
            self._last_object_speed_mm_s = None
            self._emit_metrics(None)
            self._pause_started_at = None
            self._pause_wait_started_at = None
            self._current = {robot: None for robot in ACTIVE_ROBOTS}
            self._cleanup_ipc_files()
            for queue in self._queues.values():
                queue.clear()
            self._set_state(
                "READY",
                "All active robots reached and verified HOME. START is available.",
            )
        self._timer.stop()

    def _poll(self):
        if self._state == "PAUSING":
            self._poll_pause()
            return
        if self._state == "PAUSED":
            return
        if self._state == "RESETTING":
            self._poll_reset()
            return
        if self._state != "RUNNING":
            return

        for robot in ACTIVE_ROBOTS:
            current = self._current[robot]
            if current is None:
                self._start_next(robot)
                continue
            process = current["process"]
            phase = self._read_marker(current["phase_file"])
            painting_active = phase in ("PAINT_EXECUTING", "RESUME_EXECUTING")
            if current.get("speed_active") != painting_active:
                current["speed_active"] = painting_active
                self.painting_activity_changed.emit(robot, painting_active)
            return_code = process.poll()
            if return_code is not None:
                if current.get("speed_active"):
                    current["speed_active"] = False
                    self.painting_activity_changed.emit(robot, False)
                phase = self._read_marker(current["phase_file"])
                if return_code != 0 and phase in (
                    "PAUSE_FAILED", "RESUME_FAILED", "RESUME_EXECUTING", "PAUSED"
                ):
                    if not current.get("log_closed"):
                        current["log"].close()
                        current["log_closed"] = True
                    self._set_state(
                        "PAUSE_FAILED",
                        f"Robot {robot} could not safely resume its preserved trajectory "
                        f"(phase={phase}, return_code={return_code}). Queued work is retained; "
                        "do not START another task.",
                    )
                    self._timer.stop()
                    return
                if not current.get("log_closed"):
                    current["log"].close()
                    current["log_closed"] = True
                task = current["task"]
                event = "ROBOT_TASK_COMPLETED" if return_code == 0 else "ROBOT_TASK_FAILED"
                if return_code == 0:
                    self._record_task_completion(task, robot)
                self._write_log(
                    event, f"object_id={task['object_id']} robot={robot} "
                    f"return_code={return_code} log={current['log_path']}",
                )
                self._cleanup_task_files(current)
                self._current[robot] = None
                self._start_next(robot)
                continue
            if current["triggered"] or current.get("missed"):
                continue
            task = current["task"]
            if time.monotonic() < task["arrival_time"]:
                continue
            if not current["ready_file"].is_file():
                current["missed"] = True
                try:
                    current["trigger_file"].write_text(
                        "ABORT: robot was not ready when the object reached start X.\n",
                        encoding="utf-8",
                    )
                except OSError as error:
                    self._write_log(
                        "PAINT_ABORT_SIGNAL_FAILED",
                        f"object_id={task['object_id']} robot={robot}: {error}",
                    )
                self._write_log(
                    "ROBOT_NOT_READY_AT_START_X",
                    f"object_id={task['object_id']} robot={robot} "
                    f"target_x={task['start_x']:.6f}; controller will finish its approach and abort painting",
                )
                continue
            try:
                current["trigger_file"].write_text(
                    f"object_id={task['object_id']} robot={robot}\n", encoding="utf-8"
                )
                current["triggered"] = True
                self._write_log(
                    "PAINT_TRIGGER_RELEASED",
                    f"object_id={task['object_id']} robot={robot} target_x={task['start_x']:.6f}",
                )
            except OSError as error:
                self._write_log(
                    "PAINT_TRIGGER_FAILED", f"object_id={task['object_id']} robot={robot}: {error}"
                )

    def _finish_production_session(self):
        session = self._production_session
        if session is None:
            return
        end_datetime = datetime.now().astimezone()
        actual_runtime_sec = max(0.0, time.monotonic() - session["start_monotonic"])
        record = {
            "date": session["start_datetime"].date().isoformat(),
            "session_id": session["session_id"],
            "product_name": session["product_name"],
            "environment": session["environment"],
            "start_time": session["start_datetime"].isoformat(timespec="seconds"),
            "end_time": end_datetime.isoformat(timespec="seconds"),
            "expected_runtime_sec": session["expected_runtime_sec"],
            "actual_runtime_sec": round(actual_runtime_sec, 3),
            "entry_crossing_count": max(0, self._entry_crossing_count - session["entry_count_start"]),
            "fully_painted_count": max(0, self._fully_painted_count - session["fully_painted_count_start"]),
        }
        try:
            append_production_session(record)
            self._write_log(
                "PRODUCTION_SESSION_RECORDED",
                f"session_id={session['session_id']} entry={record['entry_crossing_count']} "
                f"fully_painted={record['fully_painted_count']} runtime_sec={record['actual_runtime_sec']:.3f}",
            )
        except OSError as error:
            self._write_log(
                "PRODUCTION_SESSION_WRITE_FAILED",
                f"session_id={session['session_id']} error={error}",
            )
        finally:
            self._production_session = None

    @staticmethod
    def _write_log(event, message):
        write_log("work_orchestrator", event, message)

    @property
    def can_shutdown(self):
        return (
            self._state == "READY"
            and not any(
                current is not None and current["process"].poll() is None
                for current in self._current.values()
            )
            and not any(
                current["process"].poll() is None
                for current in self._reset_processes.values()
            )
        )

    @property
    def startup_recovery_error(self):
        return self._startup_recovery_error

    @property
    def can_switch_mode(self):
        return self.can_shutdown and self._startup_recovery_error is None

    @staticmethod
    def _process_is_alive(pid):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            return stat.rsplit(")", 1)[-1].strip().split()[0] != "Z"
        except FileNotFoundError:
            return False
        except (IndexError, OSError):
            return True

    @staticmethod
    def _process_argument(raw_command, name):
        import re
        match = re.search(rf"(?:^|\s){re.escape(name)}(?:=|\s+)([^\s;]+)", raw_command)
        return match.group(1).strip("'\\\"") if match else None

    def _find_existing_robot_processes(self):
        script_kinds = {}
        for robot, name in ROBOT_CONTROL_SCRIPTS.items():
            script_kinds[str((self.SCRIPTS_DIR / name).resolve())] = ("painting", robot)
        for robot, name in ROBOT_RESET_SCRIPTS.items():
            script_kinds[str((self.SCRIPTS_DIR / name).resolve())] = ("home", robot)

        found = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                    "utf-8", errors="replace"
                )
            except OSError:
                continue
            for script, (kind, robot) in script_kinds.items():
                if script not in raw:
                    continue
                found.append({
                    "pid": int(entry.name),
                    "kind": kind,
                    "robot": robot,
                    "phase_file": self._process_argument(raw, "--phase-file"),
                    "pause_ack_file": self._process_argument(raw, "--pause-ack-file"),
                    "resume_file": self._process_argument(raw, "--resume-file"),
                })
                break
        return found

    def _cleanup_ipc_files(self):
        if not self.IPC_DIR.is_dir():
            return
        suffixes = (
            ".ready", ".trigger", ".stop_ack", ".stop_retry", ".stop_failed",
            ".phase", ".pause", ".resume", ".pause_ack",
        )
        for path in self.IPC_DIR.iterdir():
            if not path.is_file():
                continue
            if any(path.name.endswith(suffix) or path.name.endswith(suffix + ".tmp") for suffix in suffixes):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    def recover_stale_state(self):
        """Stop leftover robot controllers, then remove their stale IPC markers."""
        self.IPC_DIR.mkdir(parents=True, exist_ok=True)
        processes = self._find_existing_robot_processes()
        if processes:
            groups = {
                item["pid"]
                for item in processes
                if self._safe_process_group(item["pid"]) == item["pid"]
            }
            self._write_log(
                "STARTUP_RECOVERY",
                f"Stopping leftover robot processes: {tuple((item['robot'], item['kind'], item['pid']) for item in processes)}",
            )

            for group in groups:
                try:
                    os.killpg(group, signal.SIGINT)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    self._write_log("STARTUP_RECOVERY_SIGNAL_FAILED", f"pgid={group} signal=SIGINT error={error}")

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                remaining = self._find_existing_robot_processes()
                if not remaining:
                    break
                time.sleep(0.05)

            remaining = self._find_existing_robot_processes()
            remaining_groups = {
                item["pid"]
                for item in remaining
                if self._safe_process_group(item["pid"]) == item["pid"]
            }
            for group in remaining_groups:
                try:
                    os.killpg(group, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    self._write_log("STARTUP_RECOVERY_SIGNAL_FAILED", f"pgid={group} signal=SIGTERM error={error}")

            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                remaining = self._find_existing_robot_processes()
                if not remaining:
                    break
                time.sleep(0.05)

            remaining = self._find_existing_robot_processes()
            remaining_groups = {
                item["pid"]
                for item in remaining
                if self._safe_process_group(item["pid"]) == item["pid"]
            }
            for group in remaining_groups:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    self._write_log("STARTUP_RECOVERY_SIGNAL_FAILED", f"pgid={group} signal=SIGKILL error={error}")

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                remaining = self._find_existing_robot_processes()
                if not remaining:
                    break
                time.sleep(0.05)

            processes = self._find_existing_robot_processes()

        if processes:
            details = tuple(
                f"robot={item['robot']} kind={item['kind']} pid={item['pid']}"
                for item in processes
            )
            self._startup_recovery_error = (
                "A previous robot controller could not be stopped automatically: "
                + "; ".join(details)
            )
            self._write_log("STARTUP_RECOVERY_FAILED", self._startup_recovery_error)
            return False

        self._startup_recovery_error = None
        self._cleanup_ipc_files()
        self._write_log(
            "STARTUP_STATE_CLEANED",
            "Leftover robot processes were stopped and stale IPC markers were removed.",
        )
        return True

    @staticmethod
    def _safe_process_group(pid):
        try:
            return os.getpgid(pid)
        except ProcessLookupError:
            return None

    def shutdown(self):
        if not self.can_shutdown:
            self._write_log(
                "SHUTDOWN_BLOCKED",
                f"Shutdown requires READY with no active painting or HOME processes; state={self._state}.",
            )
            return False
        self._armed = False
        self._timer.stop()
        if self._startup_recovery_error is None:
            self._cleanup_ipc_files()
        return True
