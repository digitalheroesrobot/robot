"""Read-only AUBO SDK connection and joint-state polling worker."""

import importlib.util
import math
import threading

from PySide6.QtCore import QThread, Signal


JOINT_NAMES = (
    "shoulder_joint",
    "upperArm_joint",
    "foreArm_joint",
    "wrist1_joint",
    "wrist2_joint",
    "wrist3_joint",
)


class SdkProbe:
    def __init__(self, available, module_name, message):
        self.available = available
        self.module_name = module_name
        self.message = message


def probe_sdk():
    module_name = "pyaubo_sdk"
    available = importlib.util.find_spec(module_name) is not None
    message = (
        "SDK is installed. Connect to the ARCS/AUBO controller using the "
        "read-only state monitor."
        if available else
        "pyaubo_sdk is not installed in this Python environment."
    )
    return SdkProbe(available, module_name, message)


class AuboSdkWorker(QThread):
    """Own the RPC connection in a worker thread; never sends motion commands."""

    connection_changed = Signal(bool, str)
    state_updated = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self, host, port, username, password, robot_name,
        poll_interval_ms=100, parent=None
    ):
        super().__init__(parent)
        self.host = host
        self.port = int(port)
        self.username = username
        self.password = password
        self.robot_name = robot_name.strip()
        self.poll_interval_s = max(0.05, poll_interval_ms / 1000.0)
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        rpc = None
        connected = False
        try:
            import pyaubo_sdk

            rpc = pyaubo_sdk.RpcClient()
            if hasattr(rpc, "setRequestTimeout"):
                rpc.setRequestTimeout(3000)

            result = rpc.connect(self.host, self.port)
            if result not in (None, 0):
                raise RuntimeError(f"RPC connect returned error code: {result}")

            rpc.login(self.username, self.password)
            robot_names = list(rpc.getRobotNames())
            if not robot_names:
                raise RuntimeError("The controller returned an empty robot list.")

            selected_name = self.robot_name or robot_names[0]
            if selected_name not in robot_names:
                raise RuntimeError(
                    f"Robot '{selected_name}' was not found. "
                    f"Available robots: {', '.join(robot_names)}"
                )

            robot = rpc.getRobotInterface(selected_name)
            state = robot.getRobotState()
            self.connection_changed.emit(
                True,
                f"Connected to {self.host}:{self.port} | Robot: {selected_name}"
            )
            connected = True

            failures = 0
            while not self._stop_event.is_set():
                try:
                    positions = list(state.getJointPositions())
                    speeds = list(state.getJointSpeeds())
                    tcp_pose = list(state.getTcpPose())

                    if len(positions) != 6:
                        raise RuntimeError(
                            f"Expected 6 joint positions, received {len(positions)}."
                        )
                    if not all(math.isfinite(float(v)) for v in positions):
                        raise RuntimeError("Joint positions contain non-finite values.")

                    payload = {
                        "robot_name": selected_name,
                        "joint_positions": [float(v) for v in positions],
                        "joint_speeds": [float(v) for v in speeds[:6]],
                        "tcp_pose": [float(v) for v in tcp_pose],
                        "robot_mode": str(state.getRobotModeType()),
                        "safety_mode": str(state.getSafetyModeType()),
                        "power_on": bool(state.isPowerOn()),
                        "steady": bool(state.isSteady()),
                        "collision": bool(state.isCollisionOccurred()),
                        "within_safety_limits": bool(state.isWithinSafetyLimits()),
                    }
                    self.state_updated.emit(payload)
                    failures = 0
                except Exception as exc:
                    failures += 1
                    self.error_occurred.emit(
                        f"SDK state read failed ({failures}/3): "
                        f"{type(exc).__name__}: {exc}"
                    )
                    if failures >= 3:
                        raise RuntimeError(
                            "Three consecutive SDK state reads failed; "
                            "the connection is being closed."
                        ) from exc

                self._stop_event.wait(self.poll_interval_s)

        except Exception as exc:
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if rpc is not None:
                try:
                    rpc.disconnect()
                except Exception:
                    pass
            if connected:
                self.connection_changed.emit(False, "Disconnected from AUBO controller.")
