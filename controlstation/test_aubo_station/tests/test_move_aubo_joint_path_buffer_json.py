#!/usr/bin/env python3
"""
Execute a precomputed six-axis joint path from F_side_AT4.csv.joints.json.

Input:
    F_side_AT4.csv.joints.json
    One group containing six-axis joint waypoints in radians.

Safety design:
    - Preserves the original joint Path Buffer (type 5) execution logic.
    - Reads physical and active joint limits from ARCS.
    - Checks every waypoint and adjacent waypoint jump.
    - Uses JSON joint values directly; no additional J6 winding offset.
    - Requires MOVE for initial approach and EXECUTE for path motion.
    - Honors JSON executable metadata; executable=false blocks motion.
    - No safety settings or limits are modified.
"""

import getpass
import json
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

JSON_PATH = Path(__file__).with_name("F_side_AT4.csv.joints.json")
PATH_BUFFER_NAME = "F_side_AT4_joint_bspline"

# AUBO PathBuffer_JointBSpline = 5.
# Type 6 is Cartesian input and is NOT used here.
PATH_BUFFER_JOINT_BSPLINE = 5

# Preserve the original Path Buffer timing behavior.
# JSON time_s values are not applied by this script.
PATH_BUFFER_EVAL_TIME_S = 0.0

# Conservative planning limits; units are rad/s^2 and rad/s.
JOINT_ACCEL_LIMITS_RAD_S2 = [0.2] * 6
JOINT_VELOCITY_LIMITS_RAD_S = [0.2] * 6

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


def load_joint_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Joint JSON not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            groups = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read joint JSON: {exc}") from exc

    if not isinstance(groups, list) or len(groups) != 1:
        raise ValueError(
            "Expected exactly one robot group in the joint JSON; "
            f"got {len(groups) if isinstance(groups, list) else type(groups).__name__}"
        )

    group = groups[0]
    if not isinstance(group, dict):
        raise ValueError("Joint JSON group must be an object")

    joint_names = group.get("joint_names")
    if not isinstance(joint_names, list) or len(joint_names) != 6:
        raise ValueError("Joint JSON must declare exactly six joint_names")

    raw_waypoints = group.get("joints")
    if not isinstance(raw_waypoints, list):
        raise ValueError("Joint JSON group has no 'joints' waypoint array")

    waypoints = []
    for row_number, values in enumerate(raw_waypoints, start=1):
        if not isinstance(values, list) or len(values) != 6:
            raise ValueError(
                f"Invalid joint waypoint {row_number}: expected six values"
            )
        try:
            q = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid joint value at JSON waypoint {row_number}: {exc}"
            ) from exc

        if not all(math.isfinite(value) for value in q):
            raise ValueError(
                f"Non-finite joint value at JSON waypoint {row_number}"
            )
        waypoints.append(q)

    if len(waypoints) < 3:
        raise ValueError("Joint B-spline requires at least 3 waypoints")

    time_values = group.get("time_s")
    if time_values is not None and len(time_values) != len(waypoints):
        raise ValueError(
            "JSON time_s count does not match the joint waypoint count"
        )

    metadata = {
        "group_id": group.get("group_id"),
        "velocity": group.get("velocity"),
        "executable": group.get("executable", False),
        "execution_preflight_required": group.get(
            "execution_preflight_required", True
        ),
        "validation_scope": group.get("validation_scope"),
        "robot_name": group.get("robot_name"),
        "robot_family": group.get("robot_family"),
        "joint_names": joint_names,
    }
    return waypoints, metadata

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
    print("Joint values are used exactly as stored in the JSON; no J6 offset.")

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
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    motion_command_in_progress = False
    path_completed = False
    motion = None

    try:
        waypoints, json_metadata = load_joint_json(JSON_PATH)

        print("Joint JSON:", JSON_PATH)
        print("pyaubo-sdk version:", getattr(pyaubo_sdk, "__version__", "unknown"))
        print("Group ID:", json_metadata["group_id"])
        print("Robot metadata:", json_metadata["robot_name"])
        print("Robot family metadata:", json_metadata["robot_family"])
        print("Validation scope:", json_metadata["validation_scope"])
        print("JSON executable flag:", json_metadata["executable"])
        print("JSON waypoints:", len(waypoints))
        print("JSON velocity metadata [m/s]:", json_metadata["velocity"])
        print("JSON time_s is not applied; original Path Buffer timing is preserved.")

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

        if not json_metadata["executable"]:
            print(
                "\nMOTION BLOCKED: JSON metadata has executable=false. "
                "The source trajectory is marked as not executable. "
                "No MOVE or EXECUTE command will be sent."
            )
            return 2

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

        require_ready_for_motion(robot)

        print("\nThe path is joint-space data; no Cartesian IK is performed.")
        print(
            "Before proceeding, verify the virtual robot, tool, workcell, "
            "and joint winding shown above."
        )

        build_joint_path_buffer(motion, waypoints)
        buffer_allocated = True

        if max(abs(x) for x in start_delta_deg) > START_TOLERANCE_DEG:
            if max(abs(x) for x in start_delta_deg) > 120.0:
                print(
                    "\nWARNING: at least one joint must move more than "
                    "120 degrees. Check the displayed joint deltas and "
                    "wrist/tool cable or hose clearance carefully."
                )

            if input(
                "\nARCS will make the initial moveJoint approach to "
                "the first JSON waypoint. Type MOVE to continue: "
            ).strip() != "MOVE":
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
            "\nARCS will execute the complete JSON joint-space path. "
            "Type EXECUTE to continue: "
        ).strip() != "EXECUTE":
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
