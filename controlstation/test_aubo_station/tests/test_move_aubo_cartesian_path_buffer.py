#!/usr/bin/env python3
"""Build and validate a Cartesian path buffer from test.csv without moving the robot.

This is a planning-only test. It deliberately never calls movePathBuffer().
"""

import csv
import getpass
import math
from pathlib import Path
import sys

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 120000

CSV_PATH = Path(__file__).with_name("test.csv")
PATH_BUFFER_NAME = "csv_cartesian_bspline_test"

# AUBO SDK PathBufferType.PathBuffer_JointBSplineC.
# This buffer type accepts Cartesian poses and requires at least 3 points.
PATH_BUFFER_JOINT_BSPLINE_CARTESIAN = 6

# Planning constraints only; no motion command is issued by this script.
JOINT_ACCEL_LIMITS_RAD_S2 = [0.2] * 6
JOINT_VELOCITY_LIMITS_RAD_S = [0.2] * 6

# The SDK documents t=0 as its internal default for path-buffer types 1-3.
# Type 6 timing semantics are not explicitly documented; retain this as a
# visible setting for the first planning-only compatibility test.
PATH_BUFFER_EVAL_TIME_S = 0.0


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


def unwrap_angle_near(angle, reference):
    """Choose the equivalent angle nearest to the previous sample."""
    return angle + 2.0 * math.pi * round(
        (reference - angle) / (2.0 * math.pi)
    )


def load_cartesian_waypoints(path):
    required = {"x", "y", "z", "qx", "qy", "qz", "qw"}
    waypoints = []

    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")

        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            try:
                position = [
                    float(row[key]) for key in ("x", "y", "z")
                ]
                quaternion = [
                    float(row[key]) for key in ("qx", "qy", "qz", "qw")
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value at CSV line {line_number}: {exc}"
                ) from exc

            if not all(math.isfinite(value)
                       for value in position + quaternion):
                raise ValueError(
                    f"Non-finite value at CSV line {line_number}"
                )

            euler = quaternion_to_zyx_euler(*quaternion)
            if waypoints:
                previous = waypoints[-1][3:6]
                euler = [
                    unwrap_angle_near(euler[i], previous[i])
                    for i in range(3)
                ]

            # AUBO Cartesian pose: [x, y, z, rx, ry, rz], metres and radians.
            waypoints.append(position + euler)

    if len(waypoints) < 3:
        raise ValueError(
            f"Cartesian B-spline requires at least 3 points; "
            f"CSV contains {len(waypoints)}"
        )

    return waypoints


def require_path_buffer_api(motion):
    required_methods = (
        "pathBufferFree",
        "pathBufferAlloc",
        "pathBufferAppend",
        "pathBufferEval",
        "pathBufferValid",
    )
    missing = [
        name for name in required_methods
        if not hasattr(motion, name)
    ]
    if missing:
        raise RuntimeError(
            "Installed pyaubo_sdk does not expose required path-buffer "
            f"methods: {missing}"
        )


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    keep_buffer = False

    try:
        if not CSV_PATH.is_file():
            raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

        waypoints = load_cartesian_waypoints(CSV_PATH)
        print("========== CARTESIAN PATH BUFFER BUILD TEST ==========")
        print("CSV:", CSV_PATH)
        print("Waypoint count:", len(waypoints))
        print("Path buffer:", PATH_BUFFER_NAME)
        print("Buffer type: PathBuffer_JointBSplineC (6)")
        print("Minimum waypoint requirement: 3")
        print("No robot motion will be commanded.")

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
        require_path_buffer_api(motion)

        print("SDK path-buffer methods: available")
        print("Joint acceleration limits [rad/s^2]:",
              JOINT_ACCEL_LIMITS_RAD_S2)
        print("Joint velocity limits [rad/s]:",
              JOINT_VELOCITY_LIMITS_RAD_S)
        print("pathBufferEval t [s]:", PATH_BUFFER_EVAL_TIME_S)

        # Replace a stale test buffer with a fresh one.
        try:
            motion.pathBufferFree(PATH_BUFFER_NAME)
        except Exception:
            pass

        rc = motion.pathBufferAlloc(
            PATH_BUFFER_NAME,
            PATH_BUFFER_JOINT_BSPLINE_CARTESIAN,
            len(waypoints),
        )
        print("pathBufferAlloc result:", rc)
        if rc != 0:
            raise RuntimeError(f"pathBufferAlloc failed: {rc}")
        buffer_allocated = True

        rc = motion.pathBufferAppend(PATH_BUFFER_NAME, waypoints)
        print("pathBufferAppend result:", rc)
        if rc != 0:
            raise RuntimeError(f"pathBufferAppend failed: {rc}")

        rc = motion.pathBufferEval(
            PATH_BUFFER_NAME,
            JOINT_ACCEL_LIMITS_RAD_S2,
            JOINT_VELOCITY_LIMITS_RAD_S,
            PATH_BUFFER_EVAL_TIME_S,
        )
        print("pathBufferEval result:", rc)
        if rc != 0:
            raise RuntimeError(f"pathBufferEval failed: {rc}")

        valid = bool(motion.pathBufferValid(PATH_BUFFER_NAME))
        print("pathBufferValid:", valid)
        if not valid:
            raise RuntimeError(
                "ARCS did not mark the Cartesian path buffer as valid"
            )

        keep_buffer = True
        print("\nCARTESIAN PATH BUFFER BUILD RESULT: PASS")
        print(f"All {len(waypoints)} CSV waypoints were submitted.")
        print("The evaluated buffer is left allocated in ARCS for inspection.")
        print("No movePathBuffer() call was made; the robot was not moved.")
        return 0

    except Exception as exc:
        print(
            f"\nCARTESIAN PATH BUFFER BUILD ERROR: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    finally:
        if buffer_allocated and not keep_buffer:
            try:
                motion.pathBufferFree(PATH_BUFFER_NAME)
                print("Failed test buffer released.")
            except Exception as exc:
                print(f"Buffer cleanup warning: {exc}", file=sys.stderr)

        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
