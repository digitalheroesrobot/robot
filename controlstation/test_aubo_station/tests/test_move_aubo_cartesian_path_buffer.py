#!/usr/bin/env python3
"""Move to the first CSV TCP pose, then execute the Cartesian path buffer.

The initial approach uses moveJoint() after read-only state and IK/FK checks.
The complete CSV path is then evaluated as PathBuffer_JointBSplineC (type 6).
Execution requires a second explicit confirmation.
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
REQUEST_TIMEOUT_MS = 120000

CSV_PATH = Path(__file__).with_name("test.csv")
PATH_BUFFER_NAME = "csv_cartesian_bspline_test"

# AUBO SDK PathBufferType.PathBuffer_JointBSplineC.
PATH_BUFFER_JOINT_BSPLINE_CARTESIAN = 6

# Conservative initial joint-space approach limits.
INITIAL_MOVE_ACCEL_RAD_S2 = 0.2
INITIAL_MOVE_VELOCITY_RAD_S = 0.2
INITIAL_MOVE_BLEND_RADIUS_M = 0.0
INITIAL_MOVE_DURATION_S = 0.0

# Conservative joint constraints for Cartesian B-spline evaluation.
JOINT_ACCEL_LIMITS_RAD_S2 = [0.2] * 6
JOINT_VELOCITY_LIMITS_RAD_S = [0.2] * 6

# Type-6 timing semantics are not explicitly documented by the SDK.
PATH_BUFFER_EVAL_TIME_S = 0.0

# Keep this diagnostic run read-only; set False only when intentionally testing motion.
READ_LIMITS_ONLY = False

INITIAL_APPROACH_TIMEOUT_S = 180.0
PATH_EXECUTION_TIMEOUT_S = 900.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01
IK_POSITION_TOLERANCE_M = 0.0005
IK_ORIENTATION_TOLERANCE_RAD = 0.005
SETTLE_TIME_S = 0.5
SAMPLE_PERIOD_S = 0.02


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

            waypoints.append(position + euler)

    if len(waypoints) < 3:
        raise ValueError(
            f"Cartesian B-spline requires at least 3 points; "
            f"CSV contains {len(waypoints)}"
        )

    return waypoints


def read_sample(robot):
    state = robot.getRobotState()
    return {
        "time": time.monotonic(),
        "tcp": list(state.getTcpPose()),
        "joints": list(state.getJointPositions()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
        "safety": state.getSafetyModeType(),
        "mode": state.getRobotModeType(),
        "power": bool(state.isPowerOn()),
    }


def check_ready(sample):
    if sample["mode"] != pyaubo_sdk.RobotModeType.Running:
        raise RuntimeError("Robot mode is not Running")
    if sample["safety"] != pyaubo_sdk.SafetyModeType.Normal:
        raise RuntimeError("Safety mode is not Normal")
    if not sample["power"] or not sample["steady"]:
        raise RuntimeError("Robot must be powered and steady")
    if sample["collision"] or not sample["within_limits"]:
        raise RuntimeError("Collision or safety-limit condition is active")
    if len(sample["tcp"]) != 6 or len(sample["joints"]) != 6:
        raise RuntimeError("Expected six-axis TCP and joint state")


def wait_for_pose(robot, motion, target_pose, timeout_s, phase_name):
    deadline = time.monotonic() + timeout_s
    settled_since = None
    last_sample = None

    while time.monotonic() < deadline:
        sample = read_sample(robot)
        last_sample = sample

        if sample["collision"] or not sample["within_limits"]:
            raise RuntimeError(f"Safety condition detected during {phase_name}")

        position_error = distance3(sample["tcp"], target_pose)
        orientation_error = rotation_distance(
            sample["tcp"][3:6], target_pose[3:6]
        )
        queues_empty = (
            motion.getQueueSize() == 0
            and motion.getTrajectoryQueueSize() == 0
        )
        settled = (
            sample["steady"]
            and queues_empty
            and position_error <= POSITION_TOLERANCE_M
            and orientation_error <= ORIENTATION_TOLERANCE_RAD
        )

        if settled:
            if settled_since is None:
                settled_since = sample["time"]
            elif sample["time"] - settled_since >= SETTLE_TIME_S:
                return sample
        else:
            settled_since = None

        time.sleep(SAMPLE_PERIOD_S)

    if last_sample is None:
        raise RuntimeError(f"No robot state samples during {phase_name}")

    raise TimeoutError(
        f"{phase_name} did not settle at target; "
        f"position error={distance3(last_sample['tcp'], target_pose) * 1000:.2f} mm, "
        f"orientation error={rotation_distance(last_sample['tcp'][3:6], target_pose[3:6]):.5f} rad, "
        f"steady={last_sample['steady']}, "
        f"motion_queue={motion.getQueueSize()}, "
        f"trajectory_queue={motion.getTrajectoryQueueSize()}"
    )


def require_path_buffer_api(motion):
    required_methods = (
        "pathBufferFree",
        "pathBufferAlloc",
        "pathBufferAppend",
        "pathBufferEval",
        "pathBufferValid",
        "movePathBuffer",
    )
    missing = [name for name in required_methods if not hasattr(motion, name)]
    if missing:
        raise RuntimeError(
            "Installed pyaubo_sdk does not expose required path-buffer "
            f"methods: {missing}"
        )


def print_joint_limits(config):
    """Print physical and currently active ARCS joint limits without changing them."""
    limit_groups = (
        ("Physical position minimum [rad]", config.getJointMinPositions()),
        ("Physical position maximum [rad]", config.getJointMaxPositions()),
        ("ARCS active position minimum [rad]", config.getLimitJointMinPositions()),
        ("ARCS active position maximum [rad]", config.getLimitJointMaxPositions()),
        ("Physical maximum speed [rad/s]", config.getJointMaxSpeeds()),
        ("ARCS active maximum speed [rad/s]", config.getLimitJointMaxSpeeds()),
        ("Physical maximum acceleration [rad/s^2]",
         config.getJointMaxAccelerations()),
        ("ARCS active maximum acceleration [rad/s^2]",
         config.getLimitJointMaxAccelerations()),
    )

    print("\n========== ARCS JOINT LIMIT CONFIGURATION ==========")
    for label, values in limit_groups:
        values = list(values)
        if len(values) != 6:
            raise RuntimeError(
                f"{label} returned {len(values)} values; expected 6"
            )
        print(f"{label}:")
        print("  " + ", ".join(f"{value:.9f}" for value in values))
        if "position" in label.lower():
            degrees = [math.degrees(value) for value in values]
            print("  [deg]: " + ", ".join(f"{value:.4f}" for value in degrees))

    print("\n========== PATH BUFFER EVAL LIMITS ==========")
    print("Requested joint velocity limits [rad/s]:",
          JOINT_VELOCITY_LIMITS_RAD_S)
    print("ARCS active joint velocity limits [rad/s]:",
          list(config.getLimitJointMaxSpeeds()))
    print("Requested joint acceleration limits [rad/s^2]:",
          JOINT_ACCEL_LIMITS_RAD_S2)
    print("ARCS active joint acceleration limits [rad/s^2]:",
          list(config.getLimitJointMaxAccelerations()))
    print("==================================================\n")


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    motion = None
    buffer_allocated = False
    motion_command_sent = False
    path_completed = False

    try:
        if not CSV_PATH.is_file():
            raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

        waypoints = load_cartesian_waypoints(CSV_PATH)
        first_pose = waypoints[0]
        final_pose = waypoints[-1]

        print("========== CARTESIAN PATH BUFFER MOTION TEST ==========")
        print("CSV:", CSV_PATH)
        print("Waypoint count:", len(waypoints))
        print("Path buffer:", PATH_BUFFER_NAME)
        print("Buffer type: PathBuffer_JointBSplineC (6)")
        print("Initial approach: moveJoint()")
        print("Path execution: movePathBuffer()")
        print("CSV column 't' is not used by this test.")
        print("Initial move limits [rad/s, rad/s^2]:",
              INITIAL_MOVE_VELOCITY_RAD_S,
              INITIAL_MOVE_ACCEL_RAD_S2)
        print("Path joint velocity limits [rad/s]:",
              JOINT_VELOCITY_LIMITS_RAD_S)
        print("Path joint acceleration limits [rad/s^2]:",
              JOINT_ACCEL_LIMITS_RAD_S2)
        print("Type-6 pathBufferEval t:", PATH_BUFFER_EVAL_TIME_S)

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
        config = robot.getRobotConfig()
        require_path_buffer_api(motion)

        # Read-only diagnostic: report physical and active ARCS limits.
        print_joint_limits(config)
        if READ_LIMITS_ONLY:
            print("READ-ONLY LIMIT DIAGNOSTIC COMPLETE; no motion command was sent.")
            return 0

        start = read_sample(robot)
        check_ready(start)

        target_joints, ik_error = algorithm.inverseKinematics(
            start["joints"], first_pose
        )
        if ik_error != 0:
            raise RuntimeError(
                f"First waypoint IK failed: {ik_error}; no motion command sent"
            )
        target_joints = list(target_joints)

        fk_pose, fk_error = algorithm.forwardKinematics(target_joints)
        if fk_error != 0:
            raise RuntimeError(
                f"IK/FK verification failed: {fk_error}; no motion command sent"
            )
        fk_pose = list(fk_pose)

        ik_position_error = distance3(fk_pose, first_pose)
        ik_orientation_error = rotation_distance(
            fk_pose[3:6], first_pose[3:6]
        )
        if (ik_position_error > IK_POSITION_TOLERANCE_M
                or ik_orientation_error > IK_ORIENTATION_TOLERANCE_RAD):
            raise RuntimeError(
                "IK solution does not reproduce the first CSV TCP pose: "
                f"position={ik_position_error * 1000:.3f} mm, "
                f"orientation={ik_orientation_error:.6f} rad; "
                "no motion command sent"
            )

        initial_position_error = distance3(start["tcp"], first_pose)
        initial_orientation_error = rotation_distance(
            start["tcp"][3:6], first_pose[3:6]
        )
        print("\n========== READ-ONLY START-POINT CHECK ==========")
        print("Measured TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in start["tcp"]])
        print("CSV first TCP [m, ZYX Euler rad]:",
              [round(value, 7) for value in first_pose])
        print("IK target joints [rad]:",
              [round(value, 6) for value in target_joints])
        print(f"IK/FK position error: {ik_position_error * 1000:.3f} mm")
        print(f"IK/FK orientation error: {ik_orientation_error:.6f} rad")
        print(f"Current-to-start position difference: {initial_position_error * 1000:.2f} mm")
        print(f"Current-to-start orientation difference: {initial_orientation_error:.6f} rad")

        if input(
            "\nARCS virtual robot will approach the first CSV pose with "
            "moveJoint(). Type MOVE to continue: "
        ).strip() != "MOVE":
            print("Cancelled; no motion command was sent.")
            return 0

        motion_command_sent = True
        rc = motion.moveJoint(
            target_joints,
            INITIAL_MOVE_ACCEL_RAD_S2,
            INITIAL_MOVE_VELOCITY_RAD_S,
            INITIAL_MOVE_BLEND_RADIUS_M,
            INITIAL_MOVE_DURATION_S,
        )
        print("moveJoint result:", rc)
        if rc != 0:
            raise RuntimeError(f"Initial moveJoint was rejected: {rc}")

        first_reached = wait_for_pose(
            robot, motion, first_pose,
            INITIAL_APPROACH_TIMEOUT_S, "initial moveJoint approach"
        )
        motion_command_sent = False
        print("Initial approach reached and settled at the first CSV pose.")
        print("Measured TCP:", [round(value, 7) for value in first_reached["tcp"]])

        # Build the buffer only after the robot has reached its first waypoint.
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
            raise RuntimeError("ARCS did not mark the path buffer as valid")

        print("\n========== PATH BUFFER READY ==========")
        print(f"All {len(waypoints)} Cartesian waypoints were submitted.")
        print("The first buffer waypoint matches the moveJoint approach target.")
        print("The path buffer has been evaluated and validated.")
        print("No CSV timestamp values are applied by this script.")

        if input(
            "\nARCS virtual robot will execute the complete Cartesian path "
            "buffer. Type EXECUTE to continue: "
        ).strip() != "EXECUTE":
            print("Cancelled; path buffer was built but not executed.")
            return 0

        motion_command_sent = True
        rc = motion.movePathBuffer(PATH_BUFFER_NAME)
        print("movePathBuffer result:", rc)
        if rc != 0:
            raise RuntimeError(f"movePathBuffer was rejected: {rc}")

        final_sample = wait_for_pose(
            robot, motion, final_pose,
            PATH_EXECUTION_TIMEOUT_S, "Cartesian path-buffer execution"
        )
        path_completed = True
        motion_command_sent = False

        print("\n========== CARTESIAN PATH BUFFER RESULT ==========")
        print("Final measured TCP:", [round(value, 7) for value in final_sample["tcp"]])
        print(f"Final position error: {distance3(final_sample['tcp'], final_pose) * 1000:.3f} mm")
        print(f"Final orientation error: {rotation_distance(final_sample['tcp'][3:6], final_pose[3:6]):.6f} rad")
        print("Robot steady:", final_sample["steady"])
        print("Collision detected:", final_sample["collision"])
        print("Within safety limits:", final_sample["within_limits"])
        print("CARTESIAN PATH BUFFER EXECUTION: PASS")
        return 0

    except Exception as exc:
        print(
            f"\nCARTESIAN PATH BUFFER ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if motion_command_sent and not path_completed:
            print(
                "Motion completion is unconfirmed. Do not rerun or send "
                "another motion command; inspect the ARCS state first.",
                file=sys.stderr,
            )
        return 1

    finally:
        if buffer_allocated and path_completed:
            try:
                motion.pathBufferFree(PATH_BUFFER_NAME)
                print("Completed path buffer released.")
            except Exception as exc:
                print(f"Buffer cleanup warning: {exc}", file=sys.stderr)
        elif buffer_allocated:
            print(
                "Path buffer retained in ARCS because execution did not "
                "complete with confirmed endpoint.",
                file=sys.stderr,
            )

        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
