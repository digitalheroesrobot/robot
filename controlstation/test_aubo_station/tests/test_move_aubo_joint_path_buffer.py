#!/usr/bin/env python3
"""
Execute a precomputed six-axis joint path with AUBO pyaubo-sdk.

Input:
    continuous_joint_path.csv
    Required columns: index,j1,j2,j3,j4,j5,j6
    Joint values are radians.

Safety design:
    - Default mode is preflight only; no motion is commanded.
    - Motion requires --execute and typed confirmations.
    - Reads physical and active joint limits from ARCS.
    - Checks every waypoint and adjacent waypoint jump.
    - Uses PathBuffer_JointBSpline (type 5), not Cartesian type 6.
    - J6 is shifted by +2*pi by default to select the alternate winding
      branch and increase its margin from the -360 degree limit.
      This is a REAL 360-degree joint-position change, not a harmless
      display conversion. Check the start pose and wrist cable/hose path.
    - No safety settings or limits are modified.

Tested syntax only in this environment. Actual execution must be verified
on the user's ARCS/pyaubo-sdk 0.24 setup.
"""

import argparse
import csv
import getpass
import math
import sys
import time
from pathlib import Path

import pyaubo_sdk


# ---------------------------------------------------------------------
# Connection settings
# ---------------------------------------------------------------------

ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 120000

CSV_PATH = Path(__file__).with_name("continuous_joint_path.csv")
PATH_BUFFER_NAME = "continuous_joint_path_joint_bspline"

# AUBO PathBuffer_JointBSpline = 5.
# Type 6 is Cartesian input and is NOT used here.
PATH_BUFFER_JOINT_BSPLINE = 5

# The uploaded CSV has no time column. t=0 asks ARCS to use its internal
# default timing. This does NOT reproduce the original CSV timestamps.
PATH_BUFFER_EVAL_TIME_S = 0.0

# Conservative planning limits; units are rad/s^2 and rad/s.
JOINT_ACCEL_LIMITS_RAD_S2 = [0.2] * 6
JOINT_VELOCITY_LIMITS_RAD_S = [0.2] * 6

# The uploaded J6 path is approximately -337.26 to -72.13 degrees.
# Adding one turn changes it to +22.74 to +287.87 degrees.
# IMPORTANT: this changes the physical J6 winding by one full revolution.
DEFAULT_J6_TURN_OFFSET = 1

# Additional preflight checks. These are user-defined screening thresholds,
# NOT AUBO safety thresholds and NOT a guarantee against protective stops.
MIN_LIMIT_MARGIN_DEG = 30.0
MAX_ADJACENT_JOINT_STEP_DEG = 5.0

APPEND_BATCH_SIZE = 200
START_TOLERANCE_DEG = 1.0
END_TOLERANCE_DEG = 0.5
SETTLE_TIME_S = 0.5
POLL_PERIOD_S = 0.05
START_MOVE_TIMEOUT_S = 300.0
PATH_EXECUTION_TIMEOUT_S = 1800.0

# Slow initial move to the first joint waypoint.
INITIAL_MOVE_ACCEL_RAD_S2 = 0.1
INITIAL_MOVE_VELOCITY_RAD_S = 0.1


def check_rc(ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation} failed: return code {ret}")


def load_joint_csv(path, j6_turns):
    required = ["index", "j1", "j2", "j3", "j4", "j5", "j6"]
    waypoints = []

    if not path.is_file():
        raise FileNotFoundError(f"Joint CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError("CSV has no header")

        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")

        for row_number, row in enumerate(reader, start=2):
            try:
                index_value = int(row["index"])
                q = [float(row[f"j{i}"]) for i in range(1, 7)]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid data at CSV line {row_number}: {exc}"
                ) from exc

            expected_index = len(waypoints)
            if index_value != expected_index:
                raise ValueError(
                    f"Non-sequential index at CSV line {row_number}: "
                    f"got {index_value}, expected {expected_index}"
                )

            if not all(math.isfinite(x) for x in q):
                raise ValueError(
                    f"Non-finite joint value at CSV line {row_number}"
                )

            # Select an alternate physical winding branch for J6.
            q[5] += 2.0 * math.pi * j6_turns
            waypoints.append(q)

    if len(waypoints) < 3:
        raise ValueError("Joint B-spline requires at least 3 waypoints")

    return waypoints


def read_joint_limits(config):
    physical_min = list(config.getJointMinPositions())
    physical_max = list(config.getJointMaxPositions())
    active_min = list(config.getLimitJointMinPositions())
    active_max = list(config.getLimitJointMaxPositions())

    if not all(len(x) == 6 for x in
               (physical_min, physical_max, active_min, active_max)):
        raise RuntimeError("Expected six joint limits from ARCS")

    qmin = [max(physical_min[i], active_min[i]) for i in range(6)]
    qmax = [min(physical_max[i], active_max[i]) for i in range(6)]

    return qmin, qmax, physical_min, physical_max, active_min, active_max


def preflight_joint_path(waypoints, qmin, qmax):
    min_margin_deg = [float("inf")] * 6
    path_min = [float("inf")] * 6
    path_max = [float("-inf")] * 6
    max_step_deg = [0.0] * 6

    margin_required = math.radians(MIN_LIMIT_MARGIN_DEG)
    step_limit = math.radians(MAX_ADJACENT_JOINT_STEP_DEG)

    for row_index, q in enumerate(waypoints):
        for j in range(6):
            if q[j] < qmin[j] or q[j] > qmax[j]:
                raise RuntimeError(
                    f"Waypoint {row_index}, J{j+1} exceeds active limits: "
                    f"{math.degrees(q[j]):.3f} deg not in "
                    f"[{math.degrees(qmin[j]):.3f}, "
                    f"{math.degrees(qmax[j]):.3f}] deg"
                )

            margin = min(q[j] - qmin[j], qmax[j] - q[j])
            min_margin_deg[j] = min(
                min_margin_deg[j], math.degrees(margin)
            )
            path_min[j] = min(path_min[j], q[j])
            path_max[j] = max(path_max[j], q[j])

            if margin < margin_required:
                raise RuntimeError(
                    f"Waypoint {row_index}, J{j+1} is too close to "
                    f"the active position limit: margin "
                    f"{math.degrees(margin):.3f} deg, required "
                    f"{MIN_LIMIT_MARGIN_DEG:.1f} deg. "
                    "Do not reduce this check just to force execution."
                )

    for i in range(1, len(waypoints)):
        for j in range(6):
            step = abs(waypoints[i][j] - waypoints[i - 1][j])
            step_deg = math.degrees(step)
            max_step_deg[j] = max(max_step_deg[j], step_deg)

            if step > step_limit:
                raise RuntimeError(
                    f"Large adjacent waypoint jump at index {i}, "
                    f"J{j+1}: {step_deg:.3f} deg"
                )

    print("\n========== JOINT PATH PREFLIGHT ==========")
    print("Waypoints:", len(waypoints))
    print("Joint values: radians")
    print("Path buffer type: 5 (PathBuffer_JointBSpline)")
    print("J6 full-turn offset:", DEFAULT_J6_TURN_OFFSET, "turn(s)")
    print("NOTE: J6 offset is a physical winding change.")

    for j in range(6):
        print(
            f"J{j+1}: path=[{math.degrees(path_min[j]):.3f}, "
            f"{math.degrees(path_max[j]):.3f}] deg, "
            f"active=[{math.degrees(qmin[j]):.3f}, "
            f"{math.degrees(qmax[j]):.3f}] deg, "
            f"minimum margin={min_margin_deg[j]:.3f} deg, "
            f"max adjacent step={max_step_deg[j]:.3f} deg"
        )

    print("Waypoint-level limit and step checks: PASS")
    print(
        "WARNING: waypoint checks do not prove that the controller's "
        "interpolated spline is free of limit overshoot or collision."
    )
    print("==========================================\n")


def read_state(robot):
    state = robot.getRobotState()
    return {
        "joints": list(state.getJointPositions()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
        "safety": state.getSafetyModeType(),
        "mode": state.getRobotModeType(),
        "power": bool(state.isPowerOn()),
    }


def require_ready_for_motion(robot):
    sample = read_state(robot)

    if sample["mode"] != pyaubo_sdk.RobotModeType.Running:
        raise RuntimeError("Robot mode is not Running")

    if sample["safety"] != pyaubo_sdk.SafetyModeType.Normal:
        raise RuntimeError(
            f"Safety mode is not Normal: {sample['safety']}"
        )

    if not sample["power"]:
        raise RuntimeError("Robot power is OFF")

    if not sample["steady"]:
        raise RuntimeError("Robot is not steady")

    if sample["collision"] or not sample["within_limits"]:
        raise RuntimeError("Collision or safety-limit condition is active")

    return sample


def queue_is_empty(motion):
    return (
        motion.getQueueSize() == 0
        and motion.getTrajectoryQueueSize() == 0
    )


def wait_for_joint_target(robot, motion, target, timeout_s, phase):
    deadline = time.monotonic() + timeout_s
    settled_since = None
    last = None

    while time.monotonic() < deadline:
        sample = read_state(robot)
        last = sample

        if sample["collision"] or not sample["within_limits"]:
            raise RuntimeError(
                f"Safety condition detected during {phase}; "
                "stop and inspect ARCS"
            )

        errors = [
            abs(sample["joints"][j] - target[j])
            for j in range(6)
        ]

        queues_empty = queue_is_empty(motion)
        settled = (
            sample["steady"]
            and queues_empty
            and max(errors) <= math.radians(END_TOLERANCE_DEG)
        )

        if settled:
            if settled_since is None:
                settled_since = sample_time = time.monotonic()
            elif time.monotonic() - settled_since >= SETTLE_TIME_S:
                return sample
        else:
            settled_since = None

        time.sleep(POLL_PERIOD_S)

    if last is None:
        raise TimeoutError(f"No robot state samples during {phase}")

    errors_deg = [
        math.degrees(last["joints"][j] - target[j])
        for j in range(6)
    ]
    raise TimeoutError(
        f"{phase} timeout; joint errors [deg]="
        f"{[round(x, 3) for x in errors_deg]}"
    )


def build_joint_path_buffer(motion, waypoints):
    required = (
        "pathBufferFree",
        "pathBufferAlloc",
        "pathBufferAppend",
        "pathBufferEval",
        "pathBufferValid",
        "movePathBuffer",
    )
    missing = [name for name in required if not hasattr(motion, name)]
    if missing:
        raise RuntimeError(
            f"pyaubo_sdk does not expose required methods: {missing}"
        )

    try:
        motion.pathBufferFree(PATH_BUFFER_NAME)
    except Exception:
        pass

    rc = motion.pathBufferAlloc(
        PATH_BUFFER_NAME,
        PATH_BUFFER_JOINT_BSPLINE,
        len(waypoints),
    )
    check_rc(rc, "pathBufferAlloc(type=5)")

    for start in range(0, len(waypoints), APPEND_BATCH_SIZE):
        batch = waypoints[start:start + APPEND_BATCH_SIZE]
        rc = motion.pathBufferAppend(PATH_BUFFER_NAME, batch)
        check_rc(
            rc,
            f"pathBufferAppend rows {start}..{start + len(batch) - 1}"
        )

    rc = motion.pathBufferEval(
        PATH_BUFFER_NAME,
        JOINT_ACCEL_LIMITS_RAD_S2,
        JOINT_VELOCITY_LIMITS_RAD_S,
        PATH_BUFFER_EVAL_TIME_S,
    )
    check_rc(rc, "pathBufferEval")

    if not bool(motion.pathBufferValid(PATH_BUFFER_NAME)):
        raise RuntimeError("pathBufferValid returned False")

    print("Joint path buffer built and marked valid.")
    print("Eval time=0.0: ARCS internal default timing is requested.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Preflight or execute an AUBO joint-space path CSV."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Allow motion after explicit typed confirmations."
    )
    parser.add_argument(
        "--j6-turns",
        type=int,
        default=DEFAULT_J6_TURN_OFFSET,
        help=(
            "Add this many full 2*pi turns to every J6 waypoint. "
            "Default: +1. This changes the physical winding."
        ),
    )
    args = parser.parse_args()

    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    motion_command_in_progress = False
    path_completed = False
    motion = None

    try:
        waypoints = load_joint_csv(CSV_PATH, args.j6_turns)

        print("CSV:", CSV_PATH)
        print("pyaubo-sdk version:", getattr(pyaubo_sdk, "__version__", "unknown"))
        print("J6 turn offset:", args.j6_turns)

        if args.j6_turns != 0:
            print(
                "IMPORTANT: This changes every J6 target by "
                f"{360 * args.j6_turns} degrees. "
                "It is not just a formatting conversion."
            )

        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        rc = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"ARCS RPC connection {ROBOT_IP}:{ROBOT_PORT}: {rc}")
        check_rc(rc, "RPC connect")
        connected = True

        rpc.login(USERNAME, getpass.getpass("AUBO password: "))

        if ROBOT_NAME not in rpc.getRobotNames():
            raise RuntimeError(f"Robot {ROBOT_NAME} is not available")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        motion = robot.getMotionControl()
        config = robot.getRobotConfig()

        qmin, qmax, physical_min, physical_max, active_min, active_max = (
            read_joint_limits(config)
        )

        preflight_joint_path(waypoints, qmin, qmax)

        current = read_state(robot)
        print("Current robot mode:", current["mode"])
        print("Current safety mode:", current["safety"])
        print("Power ON:", current["power"])
        print("Steady:", current["steady"])
        print("Within safety limits:", current["within_limits"])
        print("Collision:", current["collision"])

        start_q = waypoints[0]
        current_q = current["joints"]
        start_delta_deg = [
            math.degrees(start_q[j] - current_q[j])
            for j in range(6)
        ]

        print("\nCurrent-to-first-waypoint delta [deg]:")
        print([round(x, 3) for x in start_delta_deg])
        print("First waypoint [deg]:")
        print([round(math.degrees(x), 3) for x in start_q])

        if not args.execute:
            print("\nREAD-ONLY PREFLIGHT COMPLETE. No motion command was sent.")
            print("To enable the two-confirmation execution flow, rerun with --execute.")
            return 0

        require_ready_for_motion(robot)

        print("\nThe path is joint-space data; no Cartesian IK is performed.")
        print(
            "Before proceeding, verify the virtual robot, tool, workcell, "
            "and J6 winding branch."
        )

        if input(
            "\nType BUILD_BUFFER to build the joint path buffer: "
        ).strip() != "BUILD_BUFFER":
            print("Cancelled; no motion command was sent.")
            return 0

        build_joint_path_buffer(motion, waypoints)
        buffer_allocated = True

        # The start move is deliberately explicit because the J6 branch
        # may differ by one full revolution from the current physical state.
        if max(abs(x) for x in start_delta_deg) > START_TOLERANCE_DEG:
            if input(
                "\nThe robot is not at the first waypoint. "
                "A slow moveJoint approach is required. "
                "Type MOVE_TO_START after checking the displayed joint "
                "deltas and the full-turn J6 branch: "
            ).strip() != "MOVE_TO_START":
                print("Cancelled; no motion command was sent.")
                return 0

            if max(abs(x) for x in start_delta_deg) > 120.0:
                if input(
                    "\nWARNING: at least one joint must move more than "
                    "120 degrees. Check for wrist/tool cable or hose "
                    "interference. Type CONFIRM_LARGE_START_MOVE: "
                ).strip() != "CONFIRM_LARGE_START_MOVE":
                    print("Cancelled; no motion command was sent.")
                    return 0

            require_ready_for_motion(robot)
            motion_command_in_progress = True
            rc = motion.moveJoint(
                start_q,
                INITIAL_MOVE_ACCEL_RAD_S2,
                INITIAL_MOVE_VELOCITY_RAD_S,
                0.0,
                0.0,
            )
            check_rc(rc, "Initial moveJoint")
            wait_for_joint_target(
                robot,
                motion,
                start_q,
                START_MOVE_TIMEOUT_S,
                "move to first joint waypoint",
            )
            motion_command_in_progress = False
            print("First joint waypoint reached.")
        else:
            print("Robot is already at the first joint waypoint.")

        require_ready_for_motion(robot)

        if input(
            "\nARCS will execute the complete joint-space path. "
            "Type EXECUTE_JOINT_PATH to continue: "
        ).strip() != "EXECUTE_JOINT_PATH":
            print("Cancelled; path buffer was built but not executed.")
            return 0

        motion_command_in_progress = True
        rc = motion.movePathBuffer(PATH_BUFFER_NAME)
        check_rc(rc, "movePathBuffer")

        wait_for_joint_target(
            robot,
            motion,
            waypoints[-1],
            PATH_EXECUTION_TIMEOUT_S,
            "joint path-buffer execution",
        )

        path_completed = True
        motion_command_in_progress = False

        print("\nJOINT PATH EXECUTION COMPLETED.")
        print("Final joint positions [deg]:")
        final_q = read_state(robot)["joints"]
        print([round(math.degrees(x), 3) for x in final_q])

        return 0

    except Exception as exc:
        print(
            f"\nJOINT PATH ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if motion_command_in_progress and not path_completed:
            print(
                "Motion completion is unconfirmed. Do not send another "
                "motion command. Inspect ARCS safety and joint state first.",
                file=sys.stderr,
            )
        return 1

    finally:
        if buffer_allocated and (path_completed or not motion_command_in_progress):
            try:
                rc = motion.pathBufferFree(PATH_BUFFER_NAME)
                print("Path buffer release result:", rc)
            except Exception as exc:
                print("Path buffer cleanup warning:", exc)
        elif buffer_allocated:
            print(
                "Path buffer retained because motion completion is unconfirmed."
            )

        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print("RPC disconnect warning:", exc)


if __name__ == "__main__":
    raise SystemExit(main())
