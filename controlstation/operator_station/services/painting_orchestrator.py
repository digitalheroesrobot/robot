"""Per-object, per-robot painting orchestration for the Operator Station."""

import math
import os
import shlex
import subprocess
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import (
    ACTIVE_ROBOTS, ROBOT_CONTROL_SCRIPTS, ROBOT_LOG_FILES, ROBOT_START_X,
)


class PaintingOrchestrator(QObject):
    """Arm on START, then schedule each object independently at its entry crossing."""

    state_changed = Signal(str, str)
    WORKSPACE = Path.home() / "openarmx_ws"
    SCRIPTS_DIR = WORKSPACE / "openarmx-control" / "scripts"
    SETUP_FILE = WORKSPACE / "install" / "setup.bash"
    IPC_DIR = Path("/tmp/openarmx_operator_station")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._armed = False
        self._product = None
        self._sequence = 0
        self._seen_objects = set()
        self._objects = {}
        self._queues = {robot: deque() for robot in ACTIVE_ROBOTS}
        self._current = {robot: None for robot in ACTIVE_ROBOTS}
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

    def start(self, selected_product):
        if self._armed:
            self.state_changed.emit("FAILED", "Painting is already armed.")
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
                self.state_changed.emit("FAILED", f"Robot {robot} controller script is not available: {script}")
                return False

        self.IPC_DIR.mkdir(parents=True, exist_ok=True)
        self._product = dict(selected_product)
        self._armed = True
        self._seen_objects.clear()
        self._objects.clear()
        self._sequence = 0
        self._timer.start()
        self._write_log("START_ARMED", f"product={self._product.get('name')} active_robots={ACTIVE_ROBOTS}")
        self.state_changed.emit("RUNNING", "START armed. Waiting for MegaPose objects to cross the entry point.")
        return True

    def handle_entry_crossing(self, pose):
        if not self._armed:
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
        if (
            not velocity_valid or not all(math.isfinite(value) for value in velocity)
            or not math.isfinite(entry_x) or not math.isfinite(entry_time)
            or velocity[0] <= 0.0
        ):
            self._write_log(
                "INVALID_OBJECT_VELOCITY",
                f"object_id={object_id} velocity={velocity!r} velocity_valid={velocity_valid}"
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
        }
        self._objects[object_id] = captured
        self._write_log(
            "OBJECT_ENTRY_CAPTURED",
            f"object_id={object_id} pose={captured['pose']!r} "
            f"velocity={velocity!r} entry_timestamp={entry_time:.6f}"
        )

        for robot in ACTIVE_ROBOTS:
            start_x = float(ROBOT_START_X[robot])
            if not math.isfinite(start_x) or start_x < entry_x:
                self._write_log(
                    "ROBOT_START_X_INVALID",
                    f"object_id={object_id} robot={robot} entry_x={entry_x:.6f} "
                    f"start_x={start_x!r}; task skipped"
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
                f"arrival_in={arrival_time-entry_time:.3f}s"
            )
            self._start_next(robot)

    def _start_next(self, robot):
        if self._current[robot] is not None or not self._queues[robot]:
            return
        task = self._queues[robot].popleft()
        if time.monotonic() >= task["arrival_time"]:
            self._write_log(
                "ROBOT_TASK_MISSED_START_X",
                f"object_id={task['object_id']} robot={robot} "
                f"target_x={task['start_x']:.6f}; object already reached/passed target"
            )
            self._start_next(robot)
            return
        task_id = f"{task['object_id']}_{task['sequence']}_{robot}"
        ready_file = self.IPC_DIR / f"{task_id}.ready"
        trigger_file = self.IPC_DIR / f"{task_id}.trigger"
        for path in (ready_file, trigger_file):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        script = self.SCRIPTS_DIR / ROBOT_CONTROL_SCRIPTS[robot]
        csv_file = Path(task["csv_file"]).expanduser()
        log_path = Path(ROBOT_LOG_FILES[robot])
        command = (
            "set -eo pipefail; source /opt/ros/humble/setup.bash; "
            f"source {shlex.quote(str(self.SETUP_FILE))}; "
            f"cd {shlex.quote(str(script.parent))}; "
            f"exec python3 {shlex.quote(str(script))} "
            f"--csv {shlex.quote(str(csv_file))} "
            f"--ready-file {shlex.quote(str(ready_file))} "
            f"--trigger-file {shlex.quote(str(trigger_file))}"
        )
        log = None
        try:
            log = log_path.open("ab", buffering=0)
            process = subprocess.Popen(
                ["/bin/bash", "-lc", command], cwd=str(script.parent),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            if log is not None:
                log.close()
            self._write_log("CONTROLLER_LAUNCH_FAILED", f"object_id={task['object_id']} robot={robot}: {error}")
            self._start_next(robot)
            return

        self._current[robot] = {
            "task": task, "process": process, "log": log,
            "ready_file": ready_file, "trigger_file": trigger_file,
            "triggered": False, "log_path": log_path,
        }
        self._write_log("CONTROLLER_STARTED", f"object_id={task['object_id']} robot={robot} pid={process.pid}")

    def _poll(self):
        for robot in ACTIVE_ROBOTS:
            current = self._current[robot]
            if current is None:
                self._start_next(robot)
                continue
            process = current["process"]
            return_code = process.poll()
            if return_code is not None:
                current["log"].close()
                task = current["task"]
                event = "ROBOT_TASK_COMPLETED" if return_code == 0 else "ROBOT_TASK_FAILED"
                self._write_log(
                    event, f"object_id={task['object_id']} robot={robot} "
                    f"return_code={return_code} log={current['log_path']}"
                )
                for path in (current["ready_file"], current["trigger_file"]):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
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
                        "ABORT: robot was not ready when the object reached start X.\\n",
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
                    f"target_x={task['start_x']:.6f}; controller will finish its approach and abort painting"
                )
                continue
            try:
                current["trigger_file"].write_text(
                    f"object_id={task['object_id']} robot={robot}\n", encoding="utf-8"
                )
                current["triggered"] = True
                self._write_log(
                    "PAINT_TRIGGER_RELEASED",
                    f"object_id={task['object_id']} robot={robot} target_x={task['start_x']:.6f}"
                )
            except OSError as error:
                self._write_log("PAINT_TRIGGER_FAILED", f"object_id={task['object_id']} robot={robot}: {error}")

    @staticmethod
    def _write_log(event, message):
        try:
            with open("/tmp/operator_station_work_orchestrator.log", "a", encoding="utf-8") as stream:
                stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {event} {message}\n")
                stream.flush()
        except OSError:
            pass

    def shutdown(self):
        self._armed = False
        self._timer.stop()
        for robot, current in self._current.items():
            if current is not None:
                try:
                    os.killpg(current["process"].pid, 15)
                except OSError:
                    pass
                try:
                    current["log"].close()
                except OSError:
                    pass
                self._current[robot] = None
        for queue in self._queues.values():
            queue.clear()
