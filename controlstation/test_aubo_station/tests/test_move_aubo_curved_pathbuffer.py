#!/usr/bin/env python3
"""Explicitly confirmed curved Cartesian PathBuffer test for an ARCS AUBO i5.

Builds a small seven-waypoint XY arc from the measured TCP pose, evaluates it
with PathBuffer type 6, and executes it only after the operator types MOVE.
A second RPC connection samples measured TCP poses while movePathBuffer blocks.
"""

import getpass
import math
import os
import sys
import threading
import time

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

PATH_TYPE_CARTESIAN_JOINT_BSPLINE = 6
JOINT_ACCEL_LIMIT_RAD_S2 = 0.05
JOINT_SPEED_LIMIT_RAD_S = 0.05
POLL_INTERVAL_S = 0.05
POSITION_TOLERANCE_M = 0.002
CURVE_OFFSETS_MM = (
    (0.0, 0.0),
    (4.0, 3.0),
    (8.0, 6.0),
    (12.0, 8.0),
    (16.0, 6.0),
    (20.0, 3.0),
    (24.0, 0.0),
)


def read_state(robot):
    state = robot.getRobotState()
    return {
        "joints": list(state.getJointPositions()),
        "tcp_pose": list(state.getTcpPose()),
        "mode": state.getRobotModeType(),
        "safety": state.getSafetyModeType(),
        "power": state.isPowerOn(),
        "steady": state.isSteady(),
        "collision": state.isCollisionOccurred(),
        "within_limits": state.isWithinSafetyLimits(),
    }


def queues_empty(motion):
    return motion.getQueueSize() == 0 and motion.getTrajectoryQueueSize() == 0


class TcpMonitor(threading.Thread):
    def __init__(self, ip, port, robot_name, username, password, stop_event):
        super().__init__(daemon=True)
        self.ip = ip
        self.port = port
        self.robot_name = robot_name
        self.username = username
        self.password = password
        self.stop_event = stop_event
        self.samples = []
        self.error = None
        self.connected = False

    def run(self):
        rpc = pyaubo_sdk.RpcClient()
        try:
            rpc.setRequestTimeout(5000)
            result = rpc.connect(self.ip, self.port)
            if result != 0:
                raise RuntimeError(f"Monitor RPC connect failed: {result}")
            self.connected = True
            rpc.login(self.username, self.password)
            robot = rpc.getRobotInterface(self.robot_name)

            while not self.stop_event.is_set():
                sample_time = time.monotonic()
                state = read_state(robot)
                self.samples.append((sample_time, state["tcp_pose"]))
                if state["collision"] or not state["within_limits"]:
                    raise RuntimeError("Monitor detected collision/safety-limit condition.")
                time.sleep(POLL_INTERVAL_S)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if self.connected:
                try:
                    rpc.disconnect()
                except Exception:
                    pass


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    motion = None
    robot = None
    monitor = None
    monitor_stop = threading.Event()
    command_sent = False
    command_completed = False
    buffer_name = f"aubo_cartesian_curve_test_{os.getpid()}"

    try:
        print(f"Connecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        result = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print("Connect result:", result)
        if result != 0:
            raise RuntimeError(f"RPC connection failed: {result}")
        connected = True

        password = getpass.getpass("AUBO password: ")
        rpc.login(USERNAME, password)
        print("Login successful")

        names = rpc.getRobotNames()
        print("Robot names:", names)
        if ROBOT_NAME not in names:
            raise RuntimeError(f"{ROBOT_NAME} not found: {names}")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        config = robot.getRobotConfig()
        motion = robot.getMotionControl()
        before = read_state(robot)

        print("\nCurrent measured state:")
        print("  TCP pose [m, rad]:", before["tcp_pose"])
        print("  mode:", before["mode"])
        print("  safety:", before["safety"])
        print("  power:", before["power"])
        print("  steady:", before["steady"])
        print("  collision:", before["collision"])
        print("  within_limits:", before["within_limits"])

        if before["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running.")
        if before["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal.")
        if not before["power"] or not before["steady"]:
            raise RuntimeError("Robot must be powered and steady.")
        if before["collision"] or not before["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition detected.")
        if not queues_empty(motion):
            raise RuntimeError("Motion queue is not empty.")
        if len(before["tcp_pose"]) != 6 or len(before["joints"]) != 6:
            raise RuntimeError("Expected a six-axis robot and six-element TCP pose.")

        start_pose = before["tcp_pose"]
        waypoints = []
        for x_mm, y_mm in CURVE_OFFSETS_MM:
            pose = start_pose.copy()
            pose[0] += x_mm / 1000.0
            pose[1] += y_mm / 1000.0
            waypoints.append(pose)

        target = waypoints[-1]
        max_acc = list(config.getJointMaxAccelerations())
        max_vel = list(config.getJointMaxSpeeds())
        if len(max_acc) != 6 or len(max_vel) != 6:
            raise RuntimeError("Could not read six joint velocity/acceleration limits.")

        accel_limits = [min(JOINT_ACCEL_LIMIT_RAD_S2, value) for value in max_acc]
        velocity_limits = [min(JOINT_SPEED_LIMIT_RAD_S, value) for value in max_vel]

        if buffer_name in list(motion.pathBufferList()):
            raise RuntimeError(f"Path buffer already exists: {buffer_name}")

        print("\n========== CURVED CARTESIAN PATH TEST ==========")
        print("Path type: 6 (Joint B-spline with Cartesian pose input)")
        print("Waypoint count:", len(waypoints))
        print("Offsets from current TCP (X, Y) [mm]:")
        for index, (x_mm, y_mm) in enumerate(CURVE_OFFSETS_MM, start=1):
            print(f"  {index}: X={x_mm:.1f}, Y={y_mm:.1f}")
        print("Joint acceleration limits [rad/s^2]:", accel_limits)
        print("Joint velocity limits [rad/s]:", velocity_limits)
        print("Evaluation time: 0.0 (controller default)")

        result = motion.pathBufferAlloc(
            buffer_name,
            PATH_TYPE_CARTESIAN_JOINT_BSPLINE,
            len(waypoints),
        )
        print("pathBufferAlloc return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferAlloc failed: {result}")
        buffer_allocated = True

        result = motion.pathBufferAppend(buffer_name, waypoints)
        print("pathBufferAppend return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferAppend failed: {result}")

        result = motion.pathBufferEval(
            buffer_name,
            accel_limits,
            velocity_limits,
            0.0,
        )
        print("pathBufferEval return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferEval failed: {result}")

        valid = motion.pathBufferValid(buffer_name)
        print("pathBufferValid:", valid)
        if not valid:
            raise RuntimeError("Evaluated curved path buffer is not valid.")

        print("\nThe path covers approximately 24 mm in X and 8 mm in Y.")
        print("A separate RPC connection will sample the measured TCP during motion.")
        confirmation = input(
            "\nThis will MOVE the ARCS virtual robot along a small curved path. "
            "Type MOVE to continue: "
        ).strip()
        if confirmation != "MOVE":
            print("Cancelled. No motion command was sent.")
            return 0

        monitor = TcpMonitor(
            ROBOT_IP, ROBOT_PORT, ROBOT_NAME, USERNAME, password, monitor_stop
        )
        monitor.start()
        time.sleep(0.2)
        if monitor.error:
            raise RuntimeError(f"TCP monitor could not start: {monitor.error}")

        command_sent = True
        print("\nCalling movePathBuffer; this call blocks until execution completes...")
        result = motion.movePathBuffer(buffer_name)
        print("movePathBuffer return code:", result)
        if result != 0:
            raise RuntimeError(f"movePathBuffer returned error: {result}")

        command_completed = True
        monitor_stop.set()
        monitor.join(timeout=3.0)

        after = read_state(robot)
        print("\nMeasured state after path execution:")
        print("  TCP pose [m, rad]:", after["tcp_pose"])
        print("  steady:", after["steady"])
        print("  collision:", after["collision"])
        print("  within_limits:", after["within_limits"])
        print("  queue empty:", queues_empty(motion))

        if monitor.error:
            print("TCP monitor warning:", monitor.error)
        samples = monitor.samples if monitor else []
        print(f"TCP monitor samples: {len(samples)}")

        if samples:
            sampled_poses = [pose for _, pose in samples]
            min_waypoint_errors = []
            for index, waypoint in enumerate(waypoints):
                closest = min(
                    math.sqrt(sum((pose[axis] - waypoint[axis]) ** 2 for axis in range(3)))
                    for pose in sampled_poses
                )
                min_waypoint_errors.append(closest)
                print(
                    f"  Waypoint {index + 1} closest sampled TCP distance: "
                    f"{closest * 1000:.2f} mm"
                )

            max_x = max(pose[0] for pose in sampled_poses)
            min_x = min(pose[0] for pose in sampled_poses)
            max_y = max(pose[1] for pose in sampled_poses)
            min_y = min(pose[1] for pose in sampled_poses)
            print(
                "  Sampled TCP X/Y span [mm]: "
                f"X={(max_x - min_x) * 1000:.2f}, "
                f"Y={(max_y - min_y) * 1000:.2f}"
            )

        actual = after["tcp_pose"]
        endpoint_error = math.sqrt(
            sum((target[axis] - actual[axis]) ** 2 for axis in range(3))
        )
        print(f"Endpoint position error: {endpoint_error * 1000:.3f} mm")

        if after["collision"] or not after["within_limits"]:
            raise RuntimeError("Safety condition detected after path execution.")
        if after["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal after path execution.")
        if not after["steady"] or not queues_empty(motion):
            raise RuntimeError("Robot or motion queues are not steady/empty.")
        if endpoint_error > POSITION_TOLERANCE_M:
            raise RuntimeError(
                "TCP endpoint differs from the requested endpoint; inspect the path."
            )
        if len(samples) < 3:
            raise RuntimeError(
                "Too few TCP monitor samples to assess the executed curve."
            )

        print("\nPASS: Curved PathBuffer execution completed safely.")
        print("Use the waypoint-distance measurements and RViz view to assess fidelity.")

    except Exception as exc:
        print(f"\nTEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        if command_sent and not command_completed:
            print(
                "IMPORTANT: Motion was commanded but completion is unconfirmed. "
                "Do not rerun or issue another move until ARCS state is inspected.",
                file=sys.stderr,
            )
        return 1

    finally:
        monitor_stop.set()
        if monitor is not None and monitor.is_alive():
            monitor.join(timeout=3.0)

        if buffer_allocated and motion is not None:
            safe_to_free = not command_sent or command_completed
            if command_sent and not command_completed and robot is not None:
                try:
                    current = read_state(robot)
                    safe_to_free = (
                        current["steady"]
                        and not current["collision"]
                        and current["within_limits"]
                        and queues_empty(motion)
                    )
                except Exception:
                    safe_to_free = False

            if safe_to_free:
                try:
                    result = motion.pathBufferFree(buffer_name)
                    print("Temporary path buffer released:", result)
                except Exception as exc:
                    print(f"WARNING: Could not release path buffer: {exc}", file=sys.stderr)
            else:
                print(
                    "WARNING: Path buffer was NOT freed because motion completion "
                    "is uncertain. Inspect ARCS before cleanup.",
                    file=sys.stderr,
                )

        if connected:
            try:
                rpc.disconnect()
                print("RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
