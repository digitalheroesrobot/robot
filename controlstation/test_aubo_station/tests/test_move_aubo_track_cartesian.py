#!/usr/bin/env python3
"""Approach the first TCP waypoint in test.csv on an ARCS AUBO i5.

This file tests CSV TCP conversion, first-point IK/FK validation, and a
single trackCartesian command to approach the first CSV TCP waypoint. It does
not stream or execute the remaining CSV path.
"""

import csv
import getpass
import math
from pathlib import Path
import sys
import time

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

CSV_PATH = Path(__file__).with_name("test.csv")

TRACK_CARTESIAN_INTERVAL_S = 0.01
TRACK_CARTESIAN_SMOOTH_SCALE = 0.5
TRACK_CARTESIAN_DELAY_SCALE = 1.0
INITIAL_APPROACH_TIMEOUT_S = 120.0
INITIAL_APPROACH_POSITION_TOLERANCE_M = 0.001
INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD = 0.01
SETTLE_TIME_S = 0.5
SAMPLE_PERIOD_S = 0.02
IK_POSITION_TOLERANCE_M = 0.0005
IK_ORIENTATION_TOLERANCE_RAD = 0.005


def quaternion_to_zyx_euler(qx, qy, qz, qw):
    """Convert quaternion [x, y, z, w] to roll, pitch, yaw."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("CSV contains a zero-length quaternion")

    qx, qy, qz, qw = (
        qx / norm, qy / norm, qz / norm, qw / norm
    )

    roll = math.atan2(
        2.0 * (qw * qx + qy * qz),
        1.0 - 2.0 * (qx * qx + qy * qy),
    )
    pitch_value = max(
        -1.0, min(1.0, 2.0 * (qw * qy - qz * qx))
    )
    pitch = math.asin(pitch_value)
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return [roll, pitch, yaw]


def euler_zyx_to_quaternion(roll, pitch, yaw):
    """Convert roll, pitch, yaw to quaternion [x, y, z, w]."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def rotation_distance(a, b):
    qa = euler_zyx_to_quaternion(*a)
    qb = euler_zyx_to_quaternion(*b)
    dot = abs(sum(qa[i] * qb[i] for i in range(4)))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


def load_first_csv_pose(path):
    required = {"x", "y", "z", "qx", "qy", "qz", "qw"}
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")

        first_row = next(reader, None)
        if first_row is None:
            raise ValueError("CSV contains no waypoint")

    try:
        position = [float(first_row[key]) for key in ("x", "y", "z")]
        quaternion = [
            float(first_row[key]) for key in ("qx", "qy", "qz", "qw")
        ]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid first CSV waypoint: {exc}") from exc

    if not all(math.isfinite(value) for value in position + quaternion):
        raise ValueError("First CSV waypoint contains a non-finite value")

    return position + quaternion_to_zyx_euler(*quaternion)


def read_sample(robot):
    state = robot.getRobotState()
    return {
        "time": time.monotonic(),
        "tcp": list(state.getTcpPose()),
        "joints": list(state.getJointPositions()),
        "joint_speeds": list(state.getJointSpeeds()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
        "safety": state.getSafetyModeType(),
        "mode": state.getRobotModeType(),
        "power": bool(state.isPowerOn()),
    }


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    motion_command_sent = False
    approach_completed = False

    try:
        target_pose = load_first_csv_pose(CSV_PATH)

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
        algorithm = robot.getRobotAlgorithm()
        start = read_sample(robot)

        if start["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running")
        if start["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal")
        if not start["power"] or not start["steady"]:
            raise RuntimeError("Robot must be powered and steady")
        if start["collision"] or not start["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition is active")
        if len(start["tcp"]) != 6 or len(start["joints"]) != 6:
            raise RuntimeError("Expected six-axis TCP and joint state")

        target_joints, ik_error = algorithm.inverseKinematics(
            start["joints"], target_pose
        )
        if ik_error != 0:
            raise RuntimeError(
                f"First waypoint IK failed: {ik_error}; no motion command sent."
            )
        target_joints = list(target_joints)

        fk_pose, fk_error = algorithm.forwardKinematics(target_joints)
        if fk_error != 0:
            raise RuntimeError(
                f"IK/FK verification failed: {fk_error}; no motion command sent."
            )
        fk_pose = list(fk_pose)

        ik_position_error = distance3(fk_pose, target_pose)
        ik_orientation_error = rotation_distance(
            fk_pose[3:6], target_pose[3:6]
        )
        if (ik_position_error > IK_POSITION_TOLERANCE_M
                or ik_orientation_error > IK_ORIENTATION_TOLERANCE_RAD):
            raise RuntimeError(
                "IK solution does not reproduce the first CSV TCP pose: "
                f"position={ik_position_error * 1000:.3f} mm, "
                f"orientation={ik_orientation_error:.6f} rad; "
                "no motion command sent."
            )

        position_error = distance3(start["tcp"], target_pose)
        orientation_error = rotation_distance(
            start["tcp"][3:6], target_pose[3:6]
        )
        approach_needed = (
            position_error > INITIAL_APPROACH_POSITION_TOLERANCE_M
            or orientation_error > INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD
        )

        print("\n========== TRACK CARTESIAN: INITIAL APPROACH ONLY ==========")
        print("CSV:", CSV_PATH)
        print("Only the first CSV waypoint will be used.")
        print("Remaining CSV waypoints will not be read or executed.")
        print("Target TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in target_pose])
        print("Measured TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in start["tcp"]])
        print("IK target joints [rad]:",
              [round(value, 6) for value in target_joints])
        print(f"IK/FK position error: {ik_position_error * 1000:.4f} mm")
        print(f"IK/FK orientation error: {ik_orientation_error:.7f} rad")
        print(f"Initial position difference: {position_error * 1000:.2f} mm")
        print(f"Initial orientation difference: {orientation_error:.6f} rad")
        print(f"trackCartesian interval: {TRACK_CARTESIAN_INTERVAL_S:.3f} s")
        print(f"trackCartesian smooth_scale: {TRACK_CARTESIAN_SMOOTH_SCALE:.3f}")
        print(f"trackCartesian delay_scale: {TRACK_CARTESIAN_DELAY_SCALE:.3f}")

        if not approach_needed:
            print("Already at the first CSV TCP pose; no motion is necessary.")
            print("INITIAL APPROACH RESULT: PASS")
            return 0

        if input(
            "\nARCS virtual robot will approach the first TCP waypoint using " 
            "trackCartesian only. "
            "Type MOVE to continue: "
        ).strip() != "MOVE":
            print("Cancelled; no motion command was sent.")
            return 0

        motion_command_sent = True
        rc = motion.trackCartesian(
            target_pose,
            TRACK_CARTESIAN_INTERVAL_S,
            TRACK_CARTESIAN_SMOOTH_SCALE,
            TRACK_CARTESIAN_DELAY_SCALE,
        )
        if rc != 0:
            raise RuntimeError(f"Initial trackCartesian was rejected: {rc}")

        deadline = time.monotonic() + INITIAL_APPROACH_TIMEOUT_S
        settled_since = None
        final = None

        while time.monotonic() < deadline:
            final = read_sample(robot)
            if final["collision"] or not final["within_limits"]:
                raise RuntimeError(
                    "Safety condition detected during initial approach"
                )

            current_position_error = distance3(final["tcp"], target_pose)
            current_orientation_error = rotation_distance(
                final["tcp"][3:6], target_pose[3:6]
            )
            queues_empty = (
                motion.getQueueSize() == 0
                and motion.getTrajectoryQueueSize() == 0
            )
            settled = (
                final["steady"]
                and queues_empty
                and current_position_error <= INITIAL_APPROACH_POSITION_TOLERANCE_M
                and current_orientation_error <= INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD
            )

            if settled:
                if settled_since is None:
                    settled_since = final["time"]
                elif final["time"] - settled_since >= SETTLE_TIME_S:
                    approach_completed = True
                    break
            else:
                settled_since = None

            time.sleep(SAMPLE_PERIOD_S)

        if final is None:
            raise RuntimeError("No robot state samples were received")

        final_position_error = distance3(final["tcp"], target_pose)
        final_orientation_error = rotation_distance(
            final["tcp"][3:6], target_pose[3:6]
        )

        print("\n========== INITIAL APPROACH RESULT ==========")
        print("Final TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in final["tcp"]])
        print(f"Final position error: {final_position_error * 1000:.3f} mm")
        print(f"Final orientation error: {final_orientation_error:.6f} rad")
        print("Robot steady:", final["steady"])
        print("Collision detected:", final["collision"])
        print("Within safety limits:", final["within_limits"])
        print("Motion queue size:", motion.getQueueSize())
        print("Trajectory queue size:", motion.getTrajectoryQueueSize())

        passed = (
            approach_completed
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
            and final_position_error <= INITIAL_APPROACH_POSITION_TOLERANCE_M
            and final_orientation_error <= INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD
        )
        print("INITIAL APPROACH RESULT:", "PASS" if passed else "FAIL")
        return 0 if passed else 2

    except Exception as exc:
        print(
            f"\nINITIAL APPROACH ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if motion_command_sent and not approach_completed:
            print(
                "Motion completion is unconfirmed. Do not rerun or send "
                "another motion command; inspect the ARCS state first.",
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
