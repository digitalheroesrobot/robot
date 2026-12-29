#!/usr/bin/env python3
"""
Execute a joint path from F_side_AT4.csv.joints.json using the group's TCP feed speed.

Input:
    F_side_AT4.csv.joints.json
    One group containing six-axis joint waypoints in radians.

Safety design:
    - Preserves the original connection, state, limit, and confirmation flow.
    - Uses FK-derived TCP arc length to time the joint tracking samples.
    - Reads physical and active joint limits from ARCS.
    - Checks every waypoint and adjacent waypoint jump.
    - Uses JSON joint values directly; no additional J6 winding offset.
    - Streams timed joint samples through ARCS trackJoint.
    - Requires MOVE for initial approach and EXECUTE for path motion.
    - Reads the group's 'velocity' and 'joints' fields; other fields are ignored.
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
# trackJoint consumes timed joint samples. The target TCP feed is read
# from the JSON group velocity in m/s.
TRACK_SAMPLE_PERIOD_S = 0.01
TRACK_SMOOTH_SCALE = 0.5
TRACK_DELAY_SCALE = 1.0

# Additional preflight checks. These are user-defined screening thresholds,
# NOT AUBO safety thresholds and NOT a guarantee against protective stops.
MIN_LIMIT_MARGIN_DEG = 30.0
MAX_ADJACENT_JOINT_STEP_DEG = 5.0

START_TOLERANCE_DEG = 1.0
END_TOLERANCE_DEG = 0.5
SETTLE_TIME_S = 0.5
POLL_PERIOD_S = 0.05
START_MOVE_TIMEOUT_S = 300.0
PATH_EXECUTION_TIMEOUT_S = 1800.0

# Initial approach uses a fraction of the robot's currently active
# joint speed and acceleration limits. Keep both values in the 0.0-1.0 range.
INITIAL_MOVE_ACCEL_RATIO = 0.5
INITIAL_MOVE_VELOCITY_RATIO = 0.5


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
        raise ValueError("Expected one robot group containing velocity and joints")

    group = groups[0]
    if not isinstance(group, dict):
        raise ValueError("JSON robot group must be an object")

    try:
        tcp_velocity = float(group["velocity"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid or missing group velocity: {exc}") from exc
    if not math.isfinite(tcp_velocity) or tcp_velocity <= 0.0:
        raise ValueError("Group TCP velocity must be a positive finite value in m/s")

    raw_waypoints = group.get("joints")
    if not isinstance(raw_waypoints, list):
        raise ValueError("JSON robot group has no 'joints' array")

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
                f"Invalid joint value at waypoint {row_number}: {exc}"
            ) from exc
        if not all(math.isfinite(value) for value in q):
            raise ValueError(f"Non-finite joint value at waypoint {row_number}")
        waypoints.append(q)

    if len(waypoints) < 3:
        raise ValueError("Joint tracking path requires at least 3 waypoints")

    return waypoints, tcp_velocity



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


def get_initial_move_limits(config):
    """Return scalar moveJoint limits from the active per-joint limits."""
    speed_limits = list(config.getLimitJointMaxSpeeds())
    acceleration_limits = list(config.getLimitJointMaxAccelerations())

    if len(speed_limits) != 6 or len(acceleration_limits) != 6:
        raise RuntimeError("Expected six active joint speed and acceleration limits")
    if not all(math.isfinite(x) and x > 0.0
               for x in speed_limits + acceleration_limits):
        raise RuntimeError("ARCS returned invalid active joint speed/acceleration limits")

    if not (0.0 <= INITIAL_MOVE_VELOCITY_RATIO <= 1.0):
        raise ValueError("INITIAL_MOVE_VELOCITY_RATIO must be between 0.0 and 1.0")
    if not (0.0 <= INITIAL_MOVE_ACCEL_RATIO <= 1.0):
        raise ValueError("INITIAL_MOVE_ACCEL_RATIO must be between 0.0 and 1.0")
    if INITIAL_MOVE_VELOCITY_RATIO == 0.0 or INITIAL_MOVE_ACCEL_RATIO == 0.0:
        raise ValueError("Initial move speed and acceleration ratios must be greater than 0.0")

    # moveJoint accepts one scalar speed and acceleration, so use the
    # most restrictive active joint limit across all six axes.
    max_speed = min(speed_limits)
    max_acceleration = min(acceleration_limits)
    return (
        max_acceleration * INITIAL_MOVE_ACCEL_RATIO,
        max_speed * INITIAL_MOVE_VELOCITY_RATIO,
        max_acceleration,
        max_speed,
    )


def preflight_joint_path(waypoints, qmin, qmax):
    min_margin_deg = [float("inf")] * 6
    path_min = [float("inf")] * 6
    path_max = [float("-inf")] * 6
    max_step_deg = [0.0] * 6
    margin_required = math.radians(MIN_LIMIT_MARGIN_DEG)
    step_limit = math.radians(MAX_ADJACENT_JOINT_STEP_DEG)
    margin_warnings = []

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
            margin_deg = math.degrees(margin)
            min_margin_deg[j] = min(min_margin_deg[j], margin_deg)
            path_min[j] = min(path_min[j], q[j])
            path_max[j] = max(path_max[j], q[j])
            if margin < margin_required:
                margin_warnings.append((row_index, j + 1, margin_deg))

    step_warnings = []
    for i in range(1, len(waypoints)):
        for j in range(6):
            step_deg = math.degrees(abs(waypoints[i][j] - waypoints[i - 1][j]))
            max_step_deg[j] = max(max_step_deg[j], step_deg)
            if step_deg > math.degrees(step_limit):
                step_warnings.append((i, j + 1, step_deg))

    print("\n========== JOINT PATH PREFLIGHT ==========")
    print("Waypoints:", len(waypoints))
    print("Joint values: radians")
    print("Path buffer type: 5 (PathBuffer_JointBSpline)")
    print("Only the JSON 'joints' array is used.")

    for j in range(6):
        print(
            f"J{j+1}: path=[{math.degrees(path_min[j]):.3f}, "
            f"{math.degrees(path_max[j]):.3f}] deg, "
            f"active=[{math.degrees(qmin[j]):.3f}, "
            f"{math.degrees(qmax[j]):.3f}] deg, "
            f"minimum margin={min_margin_deg[j]:.3f} deg, "
            f"max adjacent step={max_step_deg[j]:.3f} deg"
        )

    if step_warnings:
        print(
            f"\nWARNING: adjacent waypoint step exceeds the "
            f"{MAX_ADJACENT_JOINT_STEP_DEG:.1f}-degree advisory threshold; "
            "this check does not block execution."
        )
        for index, joint, step in step_warnings[:30]:
            print(f"  Waypoint {index}, J{joint}: step {step:.3f} deg")
        if len(step_warnings) > 30:
            print(f"  ... and {len(step_warnings) - 30} more warnings")

    if margin_warnings:
        print(
            f"\nWARNING: {MIN_LIMIT_MARGIN_DEG:.1f}-degree margin "
            "criterion is advisory only; it does not block execution."
        )
        for index, joint, margin in margin_warnings[:30]:
            print(
                f"  Waypoint {index}, J{joint}: "
                f"limit margin {margin:.3f} deg"
            )
        if len(margin_warnings) > 30:
            print(f"  ... and {len(margin_warnings) - 30} more warnings")
    else:
        print(
            f"All waypoints have at least {MIN_LIMIT_MARGIN_DEG:.1f} "
            "degrees of active-limit margin."
        )

    print("Hard active-position-limit check: PASS")
    print(
        "WARNING: waypoint checks do not prove spline interpolation "
        "stays within limits or avoids collision."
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


def tcp_position_distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def fk_tcp_path(algorithm, waypoints):
    poses = []
    for index, q in enumerate(waypoints):
        pose, error = algorithm.forwardKinematics(q)
        if error != 0:
            raise RuntimeError(
                f"Forward kinematics failed at waypoint {index}: {error}"
            )
        pose = list(pose)
        if len(pose) != 6 or not all(math.isfinite(x) for x in pose):
            raise RuntimeError(f"Invalid FK TCP pose at waypoint {index}")
        poses.append(pose)
    return poses


def build_speed_timed_joint_samples(algorithm, waypoints, tcp_velocity):
    """
    Resample the original joint path by FK-derived TCP translation distance.

    Each tracking interval represents approximately:
        TCP distance / requested TCP feed speed.
    The 10 ms minimum sample period follows the ARCS tracking example.
    """
    original_poses = fk_tcp_path(algorithm, waypoints)

    cumulative = [0.0]
    for i in range(1, len(original_poses)):
        segment = tcp_position_distance(original_poses[i - 1], original_poses[i])
        cumulative.append(cumulative[-1] + segment)

    total_length = cumulative[-1]
    if total_length <= 1e-9:
        raise RuntimeError("TCP translation path length is zero")

    target_step = tcp_velocity * TRACK_SAMPLE_PERIOD_S
    sample_distances = [0.0]
    distance = target_step
    while distance < total_length:
        sample_distances.append(distance)
        distance += target_step
    if total_length - sample_distances[-1] > 1e-9:
        sample_distances.append(total_length)

    samples = []
    segment_index = 1
    for target_distance in sample_distances:
        while (segment_index < len(cumulative) - 1
               and cumulative[segment_index] < target_distance):
            segment_index += 1

        start_distance = cumulative[segment_index - 1]
        end_distance = cumulative[segment_index]
        span = end_distance - start_distance
        ratio = 0.0 if span <= 1e-12 else (
            (target_distance - start_distance) / span
        )
        q0 = waypoints[segment_index - 1]
        q1 = waypoints[segment_index]
        q = [q0[j] + ratio * (q1[j] - q0[j]) for j in range(6)]
        samples.append(q)

    sample_poses = fk_tcp_path(algorithm, samples)
    intervals = []
    actual_steps = []
    for i in range(1, len(sample_poses)):
        step = tcp_position_distance(sample_poses[i - 1], sample_poses[i])
        actual_steps.append(step)
        intervals.append(max(TRACK_SAMPLE_PERIOD_S, step / tcp_velocity))

    if not intervals:
        raise RuntimeError("No timed tracking intervals were generated")

    estimated_duration = sum(intervals)
    estimated_average_speed = total_length / estimated_duration

    print("\n========== TCP SPEED TIMING ==========")
    print(f"JSON group TCP velocity: {tcp_velocity:.9f} m/s")
    print(f"FK TCP translation length: {total_length:.4f} m")
    print(f"Original joint waypoints: {len(waypoints)}")
    print(f"Time-resampled joint samples: {len(samples)}")
    print(f"Tracking sample period minimum: {TRACK_SAMPLE_PERIOD_S:.3f} s")
    print(f"Estimated execution duration: {estimated_duration:.2f} s")
    print(f"Estimated average TCP feed: {estimated_average_speed:.6f} m/s")
    print(
        "Note: start/end acceleration and geometric corners can reduce "
        "instantaneous TCP speed; this is a timed feed target, not a "
        "claim of mathematically constant measured speed."
    )
    print("======================================\n")

    return samples, intervals


def execute_timed_joint_tracking(motion, samples, intervals):
    if not hasattr(motion, "trackJoint"):
        raise RuntimeError("pyaubo_sdk MotionControl has no trackJoint method")

    if len(samples) != len(intervals) + 1:
        raise RuntimeError("Tracking sample/interval count mismatch")

    print(f"Streaming {len(samples) - 1} timed joint tracking samples...")
    for index in range(1, len(samples)):
        rc = motion.trackJoint(
            samples[index],
            intervals[index - 1],
            TRACK_SMOOTH_SCALE,
            TRACK_DELAY_SCALE,
        )
        check_rc(rc, f"trackJoint sample {index}/{len(samples) - 1}")

    print("All timed joint tracking samples submitted.")

def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    motion_command_in_progress = False
    path_completed = False
    motion = None

    try:
        waypoints, tcp_velocity = load_joint_json(JSON_PATH)

        print("Joint JSON:", JSON_PATH)
        print("pyaubo-sdk version:", getattr(pyaubo_sdk, "__version__", "unknown"))
        print("JSON joint waypoints:", len(waypoints))
        print(f"Group TCP velocity: {tcp_velocity:.9f} m/s")
        print("Only the group's 'velocity' and 'joints' fields are used.")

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
        algorithm = robot.getRobotAlgorithm()
        config = robot.getRobotConfig()

        qmin, qmax, physical_min, physical_max, active_min, active_max = (
            read_joint_limits(config)
        )

        preflight_joint_path(waypoints, qmin, qmax)
        tracking_samples, tracking_intervals = build_speed_timed_joint_samples(
            algorithm, waypoints, tcp_velocity
        )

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

        print("\nThe path remains joint-space data; FK is used only to calculate TCP timing.")
        print(
            "Before proceeding, verify the virtual robot, tool, workcell, "
            "and joint winding shown above."
        )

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
            initial_acc, initial_speed, active_max_acc, active_max_speed = (
                get_initial_move_limits(config)
            )
            speed_limits = list(config.getLimitJointMaxSpeeds())
            acceleration_limits = list(config.getLimitJointMaxAccelerations())
            print("\\n========== INITIAL APPROACH LIMITS ==========")
            print(f"Active joint speed limits [rad/s]: {speed_limits}")
            print(f"Active joint acceleration limits [rad/s^2]: {acceleration_limits}")
            print(
                f"Initial approach ratios: speed={INITIAL_MOVE_VELOCITY_RATIO:.2f}, "
                f"acceleration={INITIAL_MOVE_ACCEL_RATIO:.2f}"
            )
            print(
                f"moveJoint scalar limits: speed={initial_speed:.6f} rad/s "
                f"(active min {active_max_speed:.6f}), "
                f"acceleration={initial_acc:.6f} rad/s^2 "
                f"(active min {active_max_acc:.6f})"
            )
            print("============================================\\n")

            motion_command_in_progress = True
            rc = motion.moveJoint(
                start_q,
                initial_acc,
                initial_speed,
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
            print("Cancelled; timed joint tracking was not executed.")
            return 0

        motion_command_in_progress = True
        execute_timed_joint_tracking(
            motion, tracking_samples, tracking_intervals
        )

        wait_for_joint_target(
            robot,
            motion,
            tracking_samples[-1],
            PATH_EXECUTION_TIMEOUT_S,
            "timed joint tracking execution",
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
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print("RPC disconnect warning:", exc)


if __name__ == "__main__":
    raise SystemExit(main())
