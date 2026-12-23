#!/usr/bin/env python3
"""Fake-input-only receiver for the Operator Station MegaPose pose bridge."""

import json
import math
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import USE_FAKE_MEGAPOSE


class MegaPosePoseReceiver(QObject):
    """Poll synthetic MegaPose JSON records and emit validated pose dictionaries."""

    pose_updated = Signal(dict)
    status_changed = Signal(str)

    POSE_PATH = Path("/tmp/openarmx_megapose_pose.json")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._last_mtime_ns = 0
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll_pose)

    def start(self):
        if int(USE_FAKE_MEGAPOSE) != 1:
            self.status_changed.emit("FAKE MEGAPOSE INPUT DISABLED")
            return
        self._last_mtime_ns = 0
        self.status_changed.emit("FAKE MEGAPOSE INPUT / WAITING FOR DATA")
        self._timer.start()

    def stop(self):
        self._timer.stop()

    def _poll_pose(self):
        try:
            stat = self.POSE_PATH.stat()
            if stat.st_mtime_ns == self._last_mtime_ns:
                return
            with self.POSE_PATH.open("r", encoding="utf-8") as stream:
                pose = json.load(stream)

            required = (
                "object_id", "x", "y", "z", "roll", "pitch", "yaw",
                "sequence", "timestamp", "monotonic_timestamp",
                "quaternion", "velocity", "velocity_valid",
            )
            if any(key not in pose for key in required):
                raise ValueError("Pose record is missing required MegaPose fields.")

            numeric_values = [
                float(pose[key])
                for key in (
                    "x", "y", "z", "roll", "pitch", "yaw",
                    "timestamp", "monotonic_timestamp",
                )
            ]
            quaternion = [float(value) for value in pose["quaternion"]]
            velocity = [float(value) for value in pose["velocity"]]
            if len(quaternion) != 4 or len(velocity) != 3:
                raise ValueError("Quaternion or velocity has an invalid length.")
            if not all(math.isfinite(value)
                       for value in numeric_values + quaternion + velocity):
                raise ValueError("Pose record contains non-finite values.")

            accepted = dict(pose)
            accepted["x"], accepted["y"], accepted["z"] = numeric_values[:3]
            accepted["roll"], accepted["pitch"], accepted["yaw"] = numeric_values[3:6]
            accepted["timestamp"] = numeric_values[6]
            accepted["monotonic_timestamp"] = numeric_values[7]
            accepted["quaternion"] = quaternion
            accepted["velocity"] = velocity
            accepted["velocity_valid"] = pose["velocity_valid"] is True

            self._last_mtime_ns = stat.st_mtime_ns
            self.pose_updated.emit(accepted)
            self.status_changed.emit(
                f"FAKE MEGAPOSE LIVE  /  ID {accepted['object_id']}  /  "
                f"X {accepted['x']:.3f} m"
            )
        except FileNotFoundError:
            self.status_changed.emit("FAKE MEGAPOSE INPUT / WAITING FOR DATA")
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            try:
                with open("/tmp/operator_station_work_orchestrator.log", "a", encoding="utf-8") as stream:
                    stream.write("{} MEGAPOSE_INPUT_ERROR {}\n".format(
                        time.strftime("%Y-%m-%d %H:%M:%S"), exc
                    ))
                    stream.flush()
            except OSError:
                pass
            self.status_changed.emit(f"FAKE MEGAPOSE DATA ERROR: {exc}")
