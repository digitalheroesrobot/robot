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
SAMPLE_PERIOD_S = 0.02
SETTLE_TIME_S = 0.5
MOTION_TIMEOUT_S = 30.0
INITIAL_APPROACH_JOINT_ACCEL_RAD_S2 = 0.2
INITIAL_APPROACH_JOINT_SPEED_RAD_S = 0.2
JOINT_SPEED_FRACTION = 0.50
JOINT_ACCELERATION_FRACTION = 0.50
MIN_TRACK_INTERVAL_S = 0.0
TIMING_CONVERGENCE_TOLERANCE = 1.0001
TIMING_MAX_ITERATIONS = 200
IK_POSITION_TOLERANCE_M = 0.0005
IK_ORIENTATION_TOLERANCE_RAD = 0.005
INITIAL_APPROACH_TIMEOUT_S = 120.0
INITIAL_APPROACH_POSITION_TOLERANCE_M = 0.001
INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD = 0.01
FINAL_POSITION_TOLERANCE_M = 0.005
FINAL_ORIENTATION_TOLERANCE_RAD = 0.05


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def quaternion_to_zyx_euler(qx, qy, qz, qw):
    """Convert a normalized quaternion to roll, pitch, yaw (ZYX sequence)."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("CSV contains a zero-length quaternion")

    qx, qy, qz, qw = (
        qx / norm, qy / norm, qz / norm, qw / norm
    )

    sin_roll_cos_pitch = 2.0 * (qw * qx + qy * qz)
    cos_roll_cos_pitch = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sin_roll_cos_pitch, cos_roll_cos_pitch)

    sin_pitch = 2.0 * (qw * qy - qz * qx)
    pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))

    sin_yaw_cos_pitch = 2.0 * (qw * qz + qx * qy)
    cos_yaw_cos_pitch = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(sin_yaw_cos_pitch, cos_yaw_cos_pitch)

    return [roll, pitch, yaw]


def euler_zyx_to_quaternion(roll, pitch, yaw):
    """Convert roll, pitch, yaw (ZYX sequence) to quaternion [x, y, z, w]."""
    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)
    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)
    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def rotation_distance(a, b):
    """Return the angular distance between two ZYX Euler orientations."""
    qa = euler_zyx_to_quaternion(*a)
    qb = euler_zyx_to_quaternion(*b)
    dot = abs(sum(qa[i] * qb[i] for i in range(4)))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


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
                group_id = row["group_id"].strip()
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
            if not group_id:
                raise ValueError(
                    f"Empty group_id on CSV line {line_number}"
                )
            if spray_on not in (0, 1):
                raise ValueError(
                    f"spray_on must be 0 or 1 on CSV line {line_number}"
                )

            rotation = quaternion_to_zyx_euler(*quaternion)
            points.append({
                "t": timestamp,
                "pose": position + rotation,
                "group_id": group_id,
                "spray_on": spray_on,
            })

    if len(points) < 2:
        raise ValueError("CSV must contain at least two trajectory points")

    return points


def calculate_joint_limited_intervals(points, algorithm, robot_config, first_joints):
    """Keep CSV timing unless 50% joint speed/acceleration limits require stretching."""
    max_speeds = list(robot_config.getLimitJointMaxSpeeds())
    max_accelerations = list(robot_config.getLimitJointMaxAccelerations())
    cycle_time = float(robot_config.getCycletime())

    if (len(max_speeds) != 6 or len(max_accelerations) != 6
            or any(not math.isfinite(v) or v <= 0.0 for v in max_speeds)
            or any(not math.isfinite(a) or a <= 0.0 for a in max_accelerations)):
        raise RuntimeError("Invalid active AUBO joint speed/acceleration limits")
    if not math.isfinite(cycle_time) or cycle_time <= 0.0:
        raise RuntimeError(f"Invalid AUBO servo cycle time: {cycle_time}")

    speed_limits = [value * JOINT_SPEED_FRACTION for value in max_speeds]
    acceleration_limits = [
        value * JOINT_ACCELERATION_FRACTION for value in max_accelerations
    ]

    joint_path = [list(first_joints)]
    seed = list(first_joints)
    for index, point in enumerate(points[1:], start=2):
        target_joints, ik_error = algorithm.inverseKinematics(seed, point["pose"])
        if ik_error != 0:
            raise RuntimeError(
                f"CSV point {index}/{len(points)} IK failed: {ik_error}; "
                "no motion command has been sent."
            )
        target_joints = list(target_joints)
        if len(target_joints) != 6 or not all(
                math.isfinite(value) for value in target_joints):
            raise RuntimeError(f"CSV point {index} returned invalid joint values")

        fk_pose, fk_error = algorithm.forwardKinematics(target_joints)
        if fk_error != 0:
            raise RuntimeError(
                f"CSV point {index} FK verification failed: {fk_error}; "
                "no motion command has been sent."
            )
        position_error = distance3(fk_pose, point["pose"])
        orientation_error = rotation_distance(fk_pose[3:6], point["pose"][3:6])
        if (position_error > IK_POSITION_TOLERANCE_M
                or orientation_error > IK_ORIENTATION_TOLERANCE_RAD):
            raise RuntimeError(
                f"CSV point {index} IK/FK mismatch: "
                f"position={position_error * 1000:.3f} mm, "
                f"orientation={orientation_error:.6f} rad; "
                "no motion command has been sent."
            )

        joint_path.append(target_joints)
        seed = target_joints

    csv_intervals = [
        points[index + 1]["t"] - points[index]["t"]
        for index in range(len(points) - 1)
    ]
    if any(not math.isfinite(dt) or dt <= 0.0 for dt in csv_intervals):
        raise RuntimeError("CSV timestamps must be strictly increasing")

    original_intervals = list(csv_intervals)
    intervals = [max(dt, cycle_time, MIN_TRACK_INTERVAL_S) for dt in csv_intervals]

    def segment_velocities():
        return [
            [
                (joint_path[i + 1][axis] - joint_path[i][axis]) / intervals[i]
                for axis in range(6)
            ]
            for i in range(len(intervals))
        ]

    converged = False
    for _ in range(TIMING_MAX_ITERATIONS):
        changed = False
        velocities = segment_velocities()

        for i, velocity in enumerate(velocities):
            ratio = max(
                abs(velocity[axis]) / speed_limits[axis]
                for axis in range(6)
            )
            if ratio > TIMING_CONVERGENCE_TOLERANCE:
                intervals[i] *= ratio * 1.001
                changed = True

        velocities = segment_velocities()
        for i in range(1, len(velocities)):
            dt_mid = 0.5 * (intervals[i - 1] + intervals[i])
            ratio = max(
                abs(velocities[i][axis] - velocities[i - 1][axis])
                / dt_mid / acceleration_limits[axis]
                for axis in range(6)
            )
            if ratio > TIMING_CONVERGENCE_TOLERANCE:
                scale = math.sqrt(ratio) * 1.001
                intervals[i - 1] *= scale
                intervals[i] *= scale
                changed = True

        velocities = segment_velocities()
        start_ratio = max(
            2.0 * abs(velocities[0][axis]) / intervals[0]
            / acceleration_limits[axis]
            for axis in range(6)
        )
        if start_ratio > TIMING_CONVERGENCE_TOLERANCE:
            intervals[0] *= math.sqrt(start_ratio) * 1.001
            changed = True

        velocities = segment_velocities()
        end_ratio = max(
            2.0 * abs(velocities[-1][axis]) / intervals[-1]
            / acceleration_limits[axis]
            for axis in range(6)
        )
        if end_ratio > TIMING_CONVERGENCE_TOLERANCE:
            intervals[-1] *= math.sqrt(end_ratio) * 1.001
            changed = True

        if not changed:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            "CSV timing could not satisfy 50% joint speed/acceleration limits "
            f"within {TIMING_MAX_ITERATIONS} iterations; no motion command sent."
        )

    velocities = segment_velocities()
    max_speed_ratio = max(
        abs(velocities[i][axis]) / speed_limits[axis]
        for i in range(len(velocities)) for axis in range(6)
    )
    max_acceleration_ratio = max(
        max(
            2.0 * abs(velocities[0][axis]) / intervals[0]
            / acceleration_limits[axis]
            for axis in range(6)
        ),
        max(
            2.0 * abs(velocities[-1][axis]) / intervals[-1]
            / acceleration_limits[axis]
            for axis in range(6)
        ),
        max(
            abs(velocities[i][axis] - velocities[i - 1][axis])
            / (0.5 * (intervals[i - 1] + intervals[i]))
            / acceleration_limits[axis]
            for i in range(1, len(velocities)) for axis in range(6)
        ) if len(velocities) > 1 else 0.0,
    )
    if max_speed_ratio > 1.0005 or max_acceleration_ratio > 1.0005:
        raise RuntimeError(
            "Final timing validation failed: "
            f"speed ratio={max_speed_ratio:.4f}, "
            f"acceleration ratio={max_acceleration_ratio:.4f}; "
            "no motion command sent."
        )

    return (
        joint_path, intervals, max_speeds, max_accelerations, cycle_time,
        original_intervals, max_speed_ratio, max_acceleration_ratio,
    )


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
        robot_config = robot.getRobotConfig()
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

        # Solve and verify the exact first TCP target before any motion command.
        target_joints, ik_error = algorithm.inverseKinematics(
            start_state["joints"], first_pose
        )
        if ik_error != 0:
            raise RuntimeError(
                f"Initial target IK failed with error code {ik_error}; "
                "no motion command was sent."
            )
        target_joints = list(target_joints)
        fk_pose, fk_error = algorithm.forwardKinematics(target_joints)
        if fk_error != 0:
            raise RuntimeError(
                f"IK solution FK verification failed with error code "
                f"{fk_error}; no motion command was sent."
            )
        fk_pose = list(fk_pose)
        ik_position_error = distance3(fk_pose, first_pose)
        ik_orientation_error = rotation_distance(fk_pose[3:6], first_pose[3:6])
        if (ik_position_error > IK_POSITION_TOLERANCE_M
                or ik_orientation_error > IK_ORIENTATION_TOLERANCE_RAD):
            raise RuntimeError(
                "IK solution does not reproduce the requested TCP pose: "
                f"position={ik_position_error * 1000:.3f} mm, "
                f"orientation={ik_orientation_error:.6f} rad; "
                "no motion command was sent."
            )

        print("\n========== TRACK CARTESIAN CSV ==========")
        print("CSV:", CSV_PATH)
        print("Rows:", len(points))
        print("Timestamp range: "
              f"{points[0]['t']:.6f} to {points[-1]['t']:.6f} s")
        print("Group IDs:", list(dict.fromkeys(
            point["group_id"] for point in points
        )))
        print("Spray_on values:", sorted({point["spray_on"] for point in points}))
        print("First CSV TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in first_pose])
        print("Last CSV TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in points[-1]["pose"]])
        print("Measured TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in start_state["tcp"]])
        print("IK target joints [rad]:",
              [round(value, 6) for value in target_joints])
        print("IK/FK verified TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in fk_pose])
        print(f"IK/FK position error: {ik_position_error * 1000:.4f} mm")
        print(f"IK/FK orientation error: {ik_orientation_error:.7f} rad")
        print(f"Start position difference: {start_position_error * 1000:.2f} mm")
        print(f"Start orientation difference: {start_orientation_error:.4f} rad")
        (
            joint_path, track_intervals, joint_max_speeds,
            joint_max_accelerations, servo_cycle, csv_intervals,
            max_speed_ratio, max_acceleration_ratio,
        ) = calculate_joint_limited_intervals(
            points, algorithm, robot_config, target_joints
        )
        print(f"CSV timestamp span: "
              f"{points[-1]['t'] - points[0]['t']:.6f} s")
        print(f"Original CSV interval range: "
              f"{min(csv_intervals):.6f} to {max(csv_intervals):.6f} s")
        print(f"Adjusted interval range: "
              f"{min(track_intervals):.6f} to {max(track_intervals):.6f} s")
        print(f"CSV duration: {sum(csv_intervals):.6f} s; "
              f"adjusted duration: {sum(track_intervals):.6f} s")
        print(f"Peak joint speed usage: {max_speed_ratio * 100:.2f}% "
              "of the configured 50% limits")
        print(f"Peak joint acceleration usage: "
              f"{max_acceleration_ratio * 100:.2f}% of the configured 50% limits")
        print("Active joint max speeds [rad/s]:",
              [round(value, 4) for value in joint_max_speeds])
        print("Active joint max accelerations [rad/s^2]:",
              [round(value, 4) for value in joint_max_accelerations])
        print(f"Applied joint speed fraction: {JOINT_SPEED_FRACTION:.2f}")
        print(f"Applied joint acceleration fraction: {JOINT_ACCELERATION_FRACTION:.2f}")
        print(f"Calculated track interval range: "
              f"{min(track_intervals):.4f} to {max(track_intervals):.4f} s")
        print(f"AUBO servo cycle: {servo_cycle:.6f} s")
        print(f"smooth_scale: {SMOOTH_SCALE}")
        print(f"delay_scale: {DELAY_SCALE}")
        print("All CSV rows are retained; group boundaries do not stop the stream.")
        print("CSV t is the base timing; only intervals violating 50% joint limits are stretched.")
        print("world_x_m is not used as the TCP pose; spray_on is metadata only.")
        print(
            "If needed, the robot first approaches the first CSV pose using "
            "a joint-space move to the IK-verified target."
        )
        print(f"Initial joint speed: {INITIAL_APPROACH_JOINT_SPEED_RAD_S:.3f} rad/s")
        print(f"Initial joint acceleration: "
              f"{INITIAL_APPROACH_JOINT_ACCEL_RAD_S2:.3f} rad/s^2")

        if input("\nARCS virtual robot will approach the CSV start and then "
                 "follow test.csv. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no tracking command was sent.")
            return 0

        command_started = True

        # Move to the first CSV pose before starting the streamed path.
        approach_needed = (
            start_position_error > INITIAL_APPROACH_POSITION_TOLERANCE_M
            or start_orientation_error > INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD
        )
        if approach_needed:
            print("\nApproaching the first CSV pose with IK + moveJoint...")
            rc = motion.moveJoint(
                target_joints,
                INITIAL_APPROACH_JOINT_ACCEL_RAD_S2,
                INITIAL_APPROACH_JOINT_SPEED_RAD_S,
                0.0,
                0.0,
            )
            if rc != 0:
                raise RuntimeError(f"Initial moveJoint was rejected: {rc}")

            approach_deadline = time.monotonic() + INITIAL_APPROACH_TIMEOUT_S
            approach_settled_since = None
            while time.monotonic() < approach_deadline:
                approach_sample = read_sample(robot)
                if (approach_sample["collision"]
                        or not approach_sample["within_limits"]):
                    raise RuntimeError(
                        "Safety condition detected during initial approach"
                    )

                position_error = distance3(
                    approach_sample["tcp"], first_pose
                )
                orientation_error = rotation_distance(
                    approach_sample["tcp"][3:6], first_pose[3:6]
                )
                queues_empty = (
                    motion.getQueueSize() == 0
                    and motion.getTrajectoryQueueSize() == 0
                )
                settled = (
                    approach_sample["steady"]
                    and queues_empty
                    and position_error <= INITIAL_APPROACH_POSITION_TOLERANCE_M
                    and orientation_error <= INITIAL_APPROACH_ORIENTATION_TOLERANCE_RAD
                )
                if settled:
                    if approach_settled_since is None:
                        approach_settled_since = approach_sample["time"]
                    elif (approach_sample["time"] - approach_settled_since
                          >= SETTLE_TIME_S):
                        break
                else:
                    approach_settled_since = None
                time.sleep(SAMPLE_PERIOD_S)
            else:
                raise RuntimeError(
                    "Initial approach did not reach and settle at the "
                    "first CSV pose. CSV tracking was not started."
                )

            print("Initial approach completed; starting CSV tracking.")
        else:
            print("TCP is already at the first CSV pose; approach skipped.")

        samples = [read_sample(robot)]
        first_call_time = time.monotonic()
        scheduled_time = first_call_time

        # Send the first point, then pace following points using joint limits.
        first_interval = track_intervals[0]
        rc = motion.trackCartesian(
            first_pose, first_interval, SMOOTH_SCALE, DELAY_SCALE
        )
        if rc != 0:
            raise RuntimeError(f"trackCartesian rejected first point: {rc}")

        last_call_time = time.monotonic()
        for index in range(1, len(points)):
            interval = track_intervals[min(index, len(track_intervals) - 1)]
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
