"""Monitor real robot feedback for the operator HMI."""

import math
import os
import subprocess
import threading
import time

from PySide6.QtCore import QThread, Signal


ROBOT_CAN_INTERFACES = {1: "can1", 2: "can0", 3: "can2"}
ROBOT_JOINT_TOPICS = {
    1: "/joint_states",
    2: "/robot2/joint_states",
    3: "/robot3/joint_states",
}
ROBOT_STATE_PUBLISHER_NODES = {
    1: "/robot_state_publisher",
    2: "/robot2/robot2_state_publisher",
    3: "/robot3/robot3_state_publisher",
}
CAN_RESPONSE_IDS = {
    robot: {0x028000FD | (motor_id << 8) for motor_id in range(1, 8)}
    for robot in (1, 2, 3)
}
FEEDBACK_TIMEOUT = 0.35
POLL_INTERVAL = 0.025
FAKE_HARDWARE_RECHECK_INTERVAL = 2.0


class RobotStatusMonitor(QThread):
    status_changed = Signal(int, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._requested_mode = None
        self._environment_ready = False
        self._stop_event = threading.Event()
        self._last_emitted = {}

        self._ros_context = None
        self._ros_node = None
        self._ros_executor = None
        self._joint_state_lock = threading.Lock()
        self._joint_state_feedback = {
            robot: {"received_at": None, "valid": False}
            for robot in (1, 2, 3)
        }

        self._can_module = None
        self._can_buses = {robot: None for robot in (1, 2, 3)}
        self._can_last_seen = {
            robot: {frame_id: None for frame_id in CAN_RESPONSE_IDS[robot]}
            for robot in (1, 2, 3)
        }

    def set_requested_mode(self, mode):
        with self._lock:
            self._requested_mode = str(mode).upper()
            self._environment_ready = False

    def set_environment_state(self, state, _message, _retry=False, _show_rviz=False):
        with self._lock:
            self._environment_ready = (
                str(state).upper() in ("READY", "WARNING")
                and self._requested_mode == "REAL"
            )

    def stop(self):
        self._stop_event.set()
        self.wait(2500)

    @staticmethod
    def _ros_command(command, timeout=2.0):
        shell = (
            "source /opt/ros/humble/setup.bash >/dev/null 2>&1 && "
            "source ~/openarmx_ws/install/setup.bash >/dev/null 2>&1 && "
            + command
        )
        env = os.environ.copy()
        env["ROS2CLI_DISABLE_DAEMON"] = "1"
        try:
            result = subprocess.run(
                ["/bin/bash", "-lc", shell],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
                env=env,
            )
            return result.returncode, result.stdout
        except (OSError, subprocess.SubprocessError):
            return 1, ""

    def _is_fake_hardware(self, robot):
        node = ROBOT_STATE_PUBLISHER_NODES[robot]
        code, output = self._ros_command(
            f"ros2 param get {node} robot_description", timeout=2.0
        )
        if code != 0:
            return None
        description = output.lower()
        return any(
            marker in description
            for marker in (
                "mock_components/genericsystem",
                "fake_components/genericsystem",
                "fake_hardware",
            )
        )

    @staticmethod
    def _expected_joint_names(robot):
        prefix = (
            "openarmx_left_joint"
            if robot == 1
            else f"openarmx_robot{robot}_left_joint"
        )
        return {f"{prefix}{index}" for index in range(1, 8)}

    def _on_joint_state(self, robot, message):
        try:
            names = list(message.name)
            positions = list(message.position)
            velocities = list(message.velocity)
            efforts = list(message.effort)

            valid = (
                len(names) == 7
                and set(names) == self._expected_joint_names(robot)
                and len(positions) == len(names)
                and all(math.isfinite(float(value)) for value in positions)
            )
            if velocities:
                valid = valid and len(velocities) == len(names) and all(
                    math.isfinite(float(value)) for value in velocities
                )
            if efforts:
                valid = valid and len(efforts) == len(names) and all(
                    math.isfinite(float(value)) for value in efforts
                )
        except (AttributeError, TypeError, ValueError, OverflowError):
            valid = False

        with self._joint_state_lock:
            self._joint_state_feedback[robot] = {
                "received_at": time.monotonic(),
                "valid": valid,
            }

    def _start_ros_monitor(self):
        if self._ros_executor is not None:
            return True

        context = node = executor = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import JointState

            context = Context()
            rclpy.init(context=context)
            node = rclpy.create_node(
                "operator_robot_status_monitor", context=context
            )
            executor = SingleThreadedExecutor(context=context)

            for robot, topic in ROBOT_JOINT_TOPICS.items():
                callback = lambda msg, robot_id=robot: self._on_joint_state(
                    robot_id, msg
                )
                node.create_subscription(
                    JointState, topic, callback, qos_profile_sensor_data
                )

            executor.add_node(node)
            self._ros_context = context
            self._ros_node = node
            self._ros_executor = executor
            return True
        except Exception:
            if executor is not None and node is not None:
                try:
                    executor.remove_node(node)
                except Exception:
                    pass
            if node is not None:
                try:
                    node.destroy_node()
                except Exception:
                    pass
            if context is not None:
                try:
                    context.try_shutdown()
                except Exception:
                    pass
            return False

    def _spin_ros_once(self):
        if self._ros_executor is None:
            return
        try:
            self._ros_executor.spin_once(timeout_sec=0.01)
        except Exception:
            self._stop_ros_monitor()

    def _stop_ros_monitor(self):
        executor, node, context = (
            self._ros_executor,
            self._ros_node,
            self._ros_context,
        )
        self._ros_executor = self._ros_node = self._ros_context = None

        if executor is not None and node is not None:
            try:
                executor.remove_node(node)
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if context is not None:
            try:
                context.try_shutdown()
            except Exception:
                pass

    def _open_can_buses(self):
        if self._can_module is None:
            try:
                import can
                self._can_module = can
            except Exception:
                self._can_module = False
                return
        if self._can_module is False:
            return

        for robot, interface in ROBOT_CAN_INTERFACES.items():
            if self._can_buses[robot] is not None:
                continue
            if not os.path.exists(f"/sys/class/net/{interface}"):
                continue

            filters = [
                {
                    "can_id": frame_id,
                    "can_mask": 0x1FFFFFFF,
                    "extended": True,
                }
                for frame_id in CAN_RESPONSE_IDS[robot]
            ]
            try:
                self._can_buses[robot] = self._can_module.Bus(
                    interface="socketcan",
                    channel=interface,
                    can_filters=filters,
                    receive_own_messages=False,
                )
            except Exception:
                self._can_buses[robot] = None

    def _receive_can_feedback(self):
        self._open_can_buses()
        for robot, bus in self._can_buses.items():
            if bus is None:
                continue
            while True:
                try:
                    frame = bus.recv(timeout=0.0)
                except Exception:
                    try:
                        bus.shutdown()
                    except Exception:
                        pass
                    self._can_buses[robot] = None
                    break
                if frame is None:
                    break
                if (
                    frame.is_extended_id
                    and frame.arbitration_id in self._can_last_seen[robot]
                ):
                    self._can_last_seen[robot][frame.arbitration_id] = (
                        time.monotonic()
                    )

    def _has_fresh_can_feedback(self, robot, now):
        return all(
            timestamp is not None and now - timestamp <= FEEDBACK_TIMEOUT
            for timestamp in self._can_last_seen[robot].values()
        )

    def _has_fresh_joint_state(self, robot, now):
        with self._joint_state_lock:
            feedback = dict(self._joint_state_feedback[robot])
        received_at = feedback["received_at"]
        return (
            feedback["valid"]
            and received_at is not None
            and now - received_at <= FEEDBACK_TIMEOUT
        )

    def _emit_status(self, robot, color, label):
        value = (color, label)
        if self._last_emitted.get(robot) != value:
            self._last_emitted[robot] = value
            self.status_changed.emit(robot, color, label)

    def _close_can_buses(self):
        for robot, bus in self._can_buses.items():
            self._can_buses[robot] = None
            if bus is not None:
                try:
                    bus.shutdown()
                except Exception:
                    pass

    def run(self):
        last_mode = None
        fake_hardware = {}
        fake_hardware_checked_at = {}
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    mode = self._requested_mode
                    ready = self._environment_ready

                if mode != last_mode:
                    fake_hardware = {}
                    fake_hardware_checked_at = {}
                    last_mode = mode

                if mode != "REAL" or not ready:
                    label = "SIMULATION" if mode == "SIMULATION" else "OFFLINE"
                    for robot in (1, 2, 3):
                        self._emit_status(robot, "unknown", label)
                else:
                    if self._start_ros_monitor():
                        self._spin_ros_once()
                    self._receive_can_feedback()
                    now = time.monotonic()

                    for robot in (1, 2, 3):
                        if self._stop_event.is_set():
                            break
                        checked_at = fake_hardware_checked_at.get(robot)
                        if (
                            robot not in fake_hardware
                            or (
                                fake_hardware[robot] is None
                                and (
                                    checked_at is None
                                    or now - checked_at >= FAKE_HARDWARE_RECHECK_INTERVAL
                                )
                            )
                        ):
                            fake_hardware[robot] = self._is_fake_hardware(robot)
                            fake_hardware_checked_at[robot] = now

                        if fake_hardware[robot] is True:
                            self._emit_status(robot, "unknown", "SIMULATED")
                        elif fake_hardware[robot] is None:
                            self._emit_status(robot, "unknown", "STATUS UNKNOWN")
                        elif (
                            self._has_fresh_can_feedback(robot, now)
                            and self._has_fresh_joint_state(robot, now)
                        ):
                            self._emit_status(robot, "green", "FEEDBACK OK")
                        else:
                            self._emit_status(robot, "red", "NO FEEDBACK")

                self._stop_event.wait(POLL_INTERVAL)
        finally:
            self._close_can_buses()
            self._stop_ros_monitor()
