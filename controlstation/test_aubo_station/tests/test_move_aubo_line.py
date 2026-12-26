#!/usr/bin/env python3
"""Measured TCP straight-line move test for the ARCS virtual AUBO i5.

Moves the TCP 100 mm along the robot-base +X axis with fixed orientation.
The measured TCP path and final state are checked; an API return code alone
is never treated as proof that the motion completed.
"""

import getpass
import math
import sys
import time

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

TCP_OFFSET_M = 0.100
TCP_ACCEL_M_S2 = 0.02
TCP_SPEED_M_S = 0.02
BLEND_RADIUS_M = 0.0
SAMPLE_PERIOD_S = 0.05
SETTLE_TIME_S = 0.5
MOTION_TIMEOUT_S = 30.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def line_deviation_mm(point, start, end):
    direction = [end[i] - start[i] for i in range(3)]
    length_squared = sum(value * value for value in direction)
    if length_squared <= 1e-16:
        return distance3(point, start) * 1000.0
    ratio = sum(
        (point[i] - start[i]) * direction[i] for i in range(3)
    ) / length_squared
    projection = [start[i] + ratio * direction[i] for i in range(3)]
    return distance3(point, projection) * 1000.0


def read_sample(robot):
    state = robot.getRobotState()
    return {
        "time": time.monotonic(),
        "tcp": list(state.getTcpPose()),
        "joints": list(state.getJointPositions()),
        "joint_speeds": list(state.getJointSpeeds()),
        "tcp_speed": list(state.getTcpSpeed()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
        "safety": state.getSafetyModeType(),
        "mode": state.getRobotModeType(),
        "power": bool(state.isPowerOn()),
    }


def queues_empty(motion):
    return motion.getQueueSize() == 0 and motion.getTrajectoryQueueSize() == 0


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    command_sent = False
    completed = False
    try:
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        rc = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"ARCS RPC connection {ROBOT_IP}:{ROBOT_PORT}: {rc}")
        if rc != 0:
            raise RuntimeError(f"RPC connection failed: {rc}")
        connected = True
        rpc.login(USERNAME, getpass.getpass("AUBO password: "))
        if ROBOT_NAME not in rpc.getRobotNames():
            raise RuntimeError(f"Robot {ROBOT_NAME} is not available")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        motion = robot.getMotionControl()
        start_state = read_sample(robot)

        if start_state["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running")
        if start_state["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal")
        if not start_state["power"] or not start_state["steady"]:
            raise RuntimeError("Robot must be powered and steady")
        if start_state["collision"] or not start_state["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition is active")
        if not queues_empty(motion):
            raise RuntimeError("Motion queues are not empty")
        if len(start_state["tcp"]) != 6 or len(start_state["joints"]) != 6:
            raise RuntimeError("Expected six-axis TCP and joint state")

        start = start_state["tcp"][:]
        target = start[:]
        target[0] += TCP_OFFSET_M

        print("\n========== TCP STRAIGHT-LINE MOVE ==========")
        print("Motion API: moveLine")
        print("Reference frame: robot base")
        print("Start measured TCP [m, rad]:", [round(x, 7) for x in start])
        print("Target TCP [m, rad]:", [round(x, 7) for x in target])
        print(f"Linear displacement: +X {TCP_OFFSET_M * 1000:.1f} mm")
        print("TCP orientation: held at the starting orientation")
        print(f"Linear acceleration: {TCP_ACCEL_M_S2:.3f} m/s^2")
        print(f"Linear speed: {TCP_SPEED_M_S:.3f} m/s")
        print(f"Blend radius: {BLEND_RADIUS_M:.3f} m")
        print("Motion duration: calculated by the controller")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no motion command was sent.")
            return 0

        samples = [start_state]
        command_sent = True
        rc = motion.moveLine(
            target, TCP_ACCEL_M_S2, TCP_SPEED_M_S, BLEND_RADIUS_M, 0.0
        )
        print("moveLine API return code:", rc)
        if rc != 0:
            raise RuntimeError(f"moveLine rejected the command: {rc}")

        print("Command accepted; measuring TCP and joint states...")
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        settled_since = None
        movement_seen = False

        while time.monotonic() < deadline:
            sample = read_sample(robot)
            samples.append(sample)
            if sample["collision"] or not sample["within_limits"]:
                raise RuntimeError("Safety condition detected during the move")
            if distance3(sample["tcp"], start) > 0.0002:
                movement_seen = True

            idle = sample["steady"] and queues_empty(motion)
            if idle and movement_seen:
                if settled_since is None:
                    settled_since = sample["time"]
                elif sample["time"] - settled_since >= SETTLE_TIME_S:
                    completed = True
                    break
            else:
                settled_since = None
            time.sleep(SAMPLE_PERIOD_S)

        if not completed:
            raise RuntimeError(
                "Timed out before the robot settled with empty motion queues"
            )

        final = samples[-1]
        endpoint_error_mm = distance3(final["tcp"], target) * 1000.0
        orientation_error = [
            final["tcp"][i] - target[i] for i in range(3, 6)
        ]
        orientation_error_norm = math.sqrt(
            sum(value * value for value in orientation_error)
        )
        max_line_deviation_mm = max(
            line_deviation_mm(sample["tcp"], start, target)
            for sample in samples
        )
        max_joint_speed = max(
            (abs(value) for sample in samples
             for value in sample["joint_speeds"]),
            default=0.0,
        )
        max_tcp_linear_speed = max(
            (
                math.sqrt(sum(sample["tcp_speed"][i] ** 2 for i in range(3)))
                for sample in samples
            ),
            default=0.0,
        )

        print("\n========== STRAIGHT-LINE MOVE MEASUREMENTS ==========")
        print("Measured samples:", len(samples))
        print(f"Sampling interval target: {SAMPLE_PERIOD_S:.3f} s")
        print("Final measured TCP [m, rad]:",
              [round(x, 7) for x in final["tcp"]])
        print(f"Final TCP position error: {endpoint_error_mm:.3f} mm")
        print("Final TCP orientation error [rad]:",
              [round(x, 7) for x in orientation_error])
        print(f"Final TCP orientation error norm: {orientation_error_norm:.6f} rad")
        print(f"Maximum sampled deviation from straight line: {max_line_deviation_mm:.3f} mm")
        print(f"Maximum measured joint speed: {max_joint_speed:.6f} rad/s")
        print(f"Maximum measured TCP linear speed: {max_tcp_linear_speed:.6f} m/s")
        print("Robot steady:", final["steady"])
        print("Motion queues empty:", queues_empty(motion))
        print("Collision detected:", final["collision"])
        print("Within safety limits:", final["within_limits"])

        passed = (
            endpoint_error_mm <= POSITION_TOLERANCE_M * 1000.0
            and orientation_error_norm <= ORIENTATION_TOLERANCE_RAD
            and max_line_deviation_mm <= 1.0
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
            and queues_empty(motion)
            and len(samples) >= 5
        )
        print("\nSTRAIGHT-LINE MOVE RESULT:", "PASS" if passed else "FAIL")
        return 0 if passed else 2

    except Exception as exc:
        print(f"\nSTRAIGHT-LINE MOVE ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        if command_sent and not completed:
            print(
                "Motion completion is unconfirmed. Do not rerun or issue "
                "another move; inspect the ARCS robot state first.",
                file=sys.stderr,
            )
        return 1
    finally:
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
