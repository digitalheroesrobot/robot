#!/usr/bin/env python3
"""Track a Cartesian TCP path from test.csv on the ARCS virtual AUBO i5.

CSV columns:
t,world_x_m,x,y,z,qx,qy,qz,qw,group_id,spray_on

The CSV is expected beside this script. All rows are streamed in file order.
Motion starts only after the operator types MOVE.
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
SMOOTH_SCALE = 0.5
DELAY_SCALE = 1.0
MIN_TRACK_INTERVAL_S = 0.005
SAMPLE_PERIOD_S = 0.02
SETTLE_TIME_S = 0.5
MOTION_TIMEOUT_S = 30.0
START_POSITION_TOLERANCE_M = 0.015
START_ORIENTATION_TOLERANCE_RAD = 0.20
FINAL_POSITION_TOLERANCE_M = 0.005
FINAL_ORIENTATION_TOLERANCE_RAD = 0.05


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def quaternion_to_rotation_vector(qx, qy, qz, qw):
    """Convert a normalized quaternion to an axis-angle rotation vector."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("CSV contains a zero-length quaternion")

    qx, qy, qz, qw = (
        qx / norm, qy / norm, qz / norm, qw / norm
    )

    # q and -q represent the same rotation; choose the shorter representation.
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw

    vector_norm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vector_norm < 1e-12:
        return [0.0, 0.0, 0.0]

    angle = 2.0 * math.atan2(vector_norm, max(-1.0, min(1.0, qw)))
    scale = angle / vector_norm
    return [qx * scale, qy * scale, qz * scale]


def rotation_distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def load_csv_path(path):
    required = {
        "t", "x", "y", "z", "qx", "qy", "qz", "qw",
        "group_id", "spray_on",
    }
    points = []

    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp = float(row["t"])
                position = [float(row[key]) for key in ("x", "y", "z")]
                quaternion = [
                    float(row[key]) for key in ("qx", "qy", "qz", "qw")
                ]
                group_id = int(row["group_id"])
                spray_on = int(row["spray_on"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value on CSV line {line_number}: {exc}"
                ) from exc

            if not all(math.isfinite(value) for value in
                       [timestamp, *position, *quaternion]):
                raise ValueError(
                    f"Non-finite numeric value on CSV line {line_number}"
                )
            if timestamp < 0.0:
                raise ValueError(
                    f"Negative timestamp on CSV line {line_number}"
                )
            if spray_on not in (0, 1):
                raise ValueError(
                    f"spray_on must be 0 or 1 on CSV line {line_number}"
                )

            rotation = quaternion_to_rotation_vector(*quaternion)
            points.append({
                "t": timestamp,
                "pose": position + rotation,
                "group_id": group_id,
                "spray_on": spray_on,
            })

    if len(points) < 2:
        raise ValueError("CSV must contain at least two trajectory points")

    for index in range(1, len(points)):
        if points[index]["t"] <= points[index - 1]["t"]:
            raise ValueError(
                f"CSV timestamps must increase strictly "
                f"(row {index + 1})"
            )

    return points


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


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    command_started = False
    completed = False

    try:
        points = load_csv_path(CSV_PATH)
        intervals = [
            points[index]["t"] - points[index - 1]["t"]
            for index in range(1, len(points))
        ]
        effective_intervals = [
            max(interval, MIN_TRACK_INTERVAL_S) for interval in intervals
        ]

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
        if len(start_state["tcp"]) != 6 or len(start_state["joints"]) != 6:
            raise RuntimeError("Expected six-axis TCP and joint state")

        first_pose = points[0]["pose"]
        start_position_error = distance3(start_state["tcp"], first_pose)
        start_orientation_error = rotation_distance(
            start_state["tcp"][3:6], first_pose[3:6]
        )

        print("\n========== TRACK CARTESIAN CSV ==========")
        print("CSV:", CSV_PATH)
        print("Rows:", len(points))
        print("Timestamp range: "
              f"{points[0]['t']:.6f} to {points[-1]['t']:.6f} s")
        print("Group IDs:", sorted({point["group_id"] for point in points}))
        print("Spray_on values:", sorted({point["spray_on"] for point in points}))
        print("First CSV TCP [m, rad]:",
              [round(value, 7) for value in first_pose])
        print("Last CSV TCP [m, rad]:",
              [round(value, 7) for value in points[-1]["pose"]])
        print("Measured TCP [m, rad]:",
              [round(value, 7) for value in start_state["tcp"]])
        print(f"Start position difference: {start_position_error * 1000:.2f} mm")
        print(f"Start orientation difference: {start_orientation_error:.4f} rad")
        print(f"Minimum CSV interval: {min(intervals):.6f} s")
        print(f"Minimum interval sent to trackCartesian: "
              f"{MIN_TRACK_INTERVAL_S:.6f} s")
        print(f"Intervals below minimum (stretched): "
              f"{sum(interval < MIN_TRACK_INTERVAL_S for interval in intervals)}")
        print(f"smooth_scale: {SMOOTH_SCALE}")
        print(f"delay_scale: {DELAY_SCALE}")
        print("All CSV rows are retained; group boundaries do not stop the stream.")
        print("world_x_m is not used as the TCP pose; spray_on is metadata only.")

        if start_position_error > START_POSITION_TOLERANCE_M:
            raise RuntimeError(
                "Current TCP is too far from the first CSV point. "
                "Move the robot to the CSV start pose before this test."
            )
        if start_orientation_error > START_ORIENTATION_TOLERANCE_RAD:
            raise RuntimeError(
                "Current TCP orientation differs too much from the first "
                "CSV point. Align the robot before this test."
            )

        if input("\nARCS virtual robot will follow test.csv. "
                 "Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no tracking command was sent.")
            return 0

        command_started = True
        samples = [start_state]
        first_call_time = time.monotonic()
        scheduled_time = first_call_time

        # Send the first point, then pace every following point using CSV time.
        first_interval = effective_intervals[0]
        rc = motion.trackCartesian(
            first_pose, first_interval, SMOOTH_SCALE, DELAY_SCALE
        )
        if rc != 0:
            raise RuntimeError(f"trackCartesian rejected first point: {rc}")

        last_call_time = time.monotonic()
        for index in range(1, len(points)):
            interval = effective_intervals[index - 1]
            scheduled_time += interval
            wait_time = scheduled_time - time.monotonic()
            if wait_time > 0.0:
                time.sleep(wait_time)

            call_time = time.monotonic()
            actual_interval = call_time - last_call_time
            point = points[index]
            rc = motion.trackCartesian(
                point["pose"], interval, SMOOTH_SCALE, DELAY_SCALE
            )
            if rc != 0:
                raise RuntimeError(
                    f"trackCartesian rejected CSV point {index + 1}/"
                    f"{len(points)}: {rc}"
                )
            last_call_time = call_time

            if index == len(points) - 1 or (index + 1) % 50 == 0:
                sample = read_sample(robot)
                samples.append(sample)
                if sample["collision"] or not sample["within_limits"]:
                    raise RuntimeError(
                        "Safety condition detected while streaming CSV points"
                    )
                print(
                    f"Point {index + 1}/{len(points)} "
                    f"(group={point['group_id']}, spray_on={point['spray_on']}): "
                    f"call interval={actual_interval:.4f}s, "
                    f"TCP={ [round(value, 5) for value in sample['tcp'][:3]] }"
                )

        final_target = points[-1]["pose"]
        print("All CSV points were accepted; waiting for final settling...")
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        settled_since = None

        while time.monotonic() < deadline:
            sample = read_sample(robot)
            samples.append(sample)
            if sample["collision"] or not sample["within_limits"]:
                raise RuntimeError("Safety condition detected after streaming")

            position_error = distance3(sample["tcp"], final_target)
            orientation_error = rotation_distance(
                sample["tcp"][3:6], final_target[3:6]
            )
            close_to_target = (
                position_error <= FINAL_POSITION_TOLERANCE_M
                and orientation_error <= FINAL_ORIENTATION_TOLERANCE_RAD
            )
            if sample["steady"] and close_to_target:
                if settled_since is None:
                    settled_since = sample["time"]
                elif sample["time"] - settled_since >= SETTLE_TIME_S:
                    completed = True
                    break
            else:
                settled_since = None
            time.sleep(SAMPLE_PERIOD_S)

        final = samples[-1]
        final_position_error = distance3(final["tcp"], final_target)
        final_orientation_error = rotation_distance(
            final["tcp"][3:6], final_target[3:6]
        )

        print("\n========== TRACK CARTESIAN CSV RESULT ==========")
        print("Final measured TCP [m, rad]:",
              [round(value, 7) for value in final["tcp"]])
        print(f"Final position error: {final_position_error * 1000:.3f} mm")
        print(f"Final orientation error: {final_orientation_error:.6f} rad")
        print("Robot steady:", final["steady"])
        print("Collision detected:", final["collision"])
        print("Within safety limits:", final["within_limits"])
        print("Motion queue size:", motion.getQueueSize())
        print("Trajectory queue size:", motion.getTrajectoryQueueSize())

        passed = (
            completed
            and final_position_error <= FINAL_POSITION_TOLERANCE_M
            and final_orientation_error <= FINAL_ORIENTATION_TOLERANCE_RAD
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
        )
        print("\nTRACK CARTESIAN CSV RESULT:", "PASS" if passed else "FAIL")
        return 0 if passed else 2

    except Exception as exc:
        print(
            f"\nTRACK CARTESIAN CSV ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if command_started and not completed:
            print(
                "Tracking completion is unconfirmed. Do not rerun or send "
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
