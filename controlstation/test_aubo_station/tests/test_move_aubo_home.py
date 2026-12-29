#!/usr/bin/env python3
"""Move all six AUBO i5 joints to the zero-radian home position.

This is an initialization move for an ARCS-connected robot. It does not
power the robot on/off, release brakes, or change controller settings.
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
REQUEST_TIMEOUT_MS = 30000

# Adjust these two ratios independently (0.0-1.0).
INITIAL_MOVE_ACCEL_RATIO = 0.5
INITIAL_MOVE_VELOCITY_RATIO = 0.5

POLL_INTERVAL_S = 0.1
MOTION_TIMEOUT_S = 300.0
TARGET_TOLERANCE_RAD = math.radians(0.5)
SETTLE_TIME_S = 0.5

HOME_JOINTS_RAD = [0.0] * 6


def read_state(robot):
    state = robot.getRobotState()
    return {
        "joints": list(state.getJointPositions()),
        "mode": state.getRobotModeType(),
        "safety": state.getSafetyModeType(),
        "power": bool(state.isPowerOn()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
    }


def get_home_move_limits(config):
    """Scale the robot's configured joint limits for the scalar moveJoint API."""
    if not (0.0 < INITIAL_MOVE_VELOCITY_RATIO <= 1.0):
        raise ValueError("INITIAL_MOVE_VELOCITY_RATIO must be in (0.0, 1.0]")
    if not (0.0 < INITIAL_MOVE_ACCEL_RATIO <= 1.0):
        raise ValueError("INITIAL_MOVE_ACCEL_RATIO must be in (0.0, 1.0]")

    joint_speeds = list(config.getJointMaxSpeeds())
    joint_accelerations = list(config.getJointMaxAccelerations())

    if len(joint_speeds) != 6 or len(joint_accelerations) != 6:
        raise RuntimeError("Expected six joint speed and acceleration limits")
    if not all(
        math.isfinite(value) and value > 0.0
        for value in joint_speeds + joint_accelerations
    ):
        raise RuntimeError("ARCS returned invalid joint speed/acceleration limits")

    # moveJoint takes scalar speed and acceleration values. Use the most
    # restrictive configured joint limit so no axis exceeds its own limit.
    max_speed = min(joint_speeds)
    max_acceleration = min(joint_accelerations)

    return (
        max_acceleration * INITIAL_MOVE_ACCEL_RATIO,
        max_speed * INITIAL_MOVE_VELOCITY_RATIO,
        max_acceleration,
        max_speed,
        joint_speeds,
        joint_accelerations,
    )


def require_ready(robot, motion):
    state = read_state(robot)

    if state["mode"] != pyaubo_sdk.RobotModeType.Running:
        raise RuntimeError(f"Robot mode is not Running: {state['mode']}")
    if state["safety"] != pyaubo_sdk.SafetyModeType.Normal:
        raise RuntimeError(f"Safety mode is not Normal: {state['safety']}")
    if not state["power"]:
        raise RuntimeError("Robot power is OFF")
    if not state["steady"]:
        raise RuntimeError("Robot is not steady")
    if state["collision"] or not state["within_limits"]:
        raise RuntimeError("Collision or safety-limit condition is active")
    if motion.getQueueSize() != 0 or motion.getTrajectoryQueueSize() != 0:
        raise RuntimeError("Motion queue is not empty; refusing to add a move")

    return state


def wait_for_home(robot, motion):
    deadline = time.monotonic() + MOTION_TIMEOUT_S
    settled_since = None

    while time.monotonic() < deadline:
        state = read_state(robot)

        if state["collision"] or not state["within_limits"]:
            raise RuntimeError(
                "Safety condition detected during homing; inspect ARCS state"
            )

        errors = [
            abs(state["joints"][index] - HOME_JOINTS_RAD[index])
            for index in range(6)
        ]
        queues_empty = (
            motion.getQueueSize() == 0
            and motion.getTrajectoryQueueSize() == 0
        )
        settled = (
            state["steady"]
            and queues_empty
            and max(errors) <= TARGET_TOLERANCE_RAD
        )

        if settled:
            if settled_since is None:
                settled_since = time.monotonic()
            elif time.monotonic() - settled_since >= SETTLE_TIME_S:
                return state
        else:
            settled_since = None

        print(
            "Joint errors [deg]:",
            [round(math.degrees(error), 3) for error in errors],
            f"steady={state['steady']}, queues_empty={queues_empty}",
        )
        time.sleep(POLL_INTERVAL_S)

    raise TimeoutError(
        "Home position was not confirmed before timeout. "
        "Do not send another motion command; inspect ARCS state first."
    )


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    motion_command_in_progress = False
    completed = False

    try:
        print(f"Connecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        rc = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"Connect result: {rc}")
        if rc != 0:
            raise RuntimeError(f"RPC connection failed: {rc}")
        connected = True

        rpc.login(USERNAME, getpass.getpass("AUBO password: "))

        robot_names = rpc.getRobotNames()
        print("Available robots:", robot_names)
        if ROBOT_NAME not in robot_names:
            raise RuntimeError(f"Robot {ROBOT_NAME} is not available")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        config = robot.getRobotConfig()
        motion = robot.getMotionControl()

        current = require_ready(robot, motion)
        lower = list(config.getJointMinPositions())
        upper = list(config.getJointMaxPositions())

        if len(current["joints"]) != 6 or len(lower) != 6 or len(upper) != 6:
            raise RuntimeError("Expected six-axis joint state and limits")

        for index, target in enumerate(HOME_JOINTS_RAD):
            if not (lower[index] <= target <= upper[index]):
                raise RuntimeError(
                    f"Zero position for J{index + 1} is outside its "
                    f"configured limits [{lower[index]:.6f}, {upper[index]:.6f}] rad"
                )

        start = current["joints"]
        deltas_deg = [
            math.degrees(HOME_JOINTS_RAD[index] - start[index])
            for index in range(6)
        ]

        (
            move_acceleration,
            move_speed,
            max_acceleration,
            max_speed,
            joint_speeds,
            joint_accelerations,
        ) = get_home_move_limits(config)

        print("\n========== AUBO HOME INITIALIZATION ==========")
        print("Robot:", ROBOT_NAME)
        print("Current joints [deg]:")
        print([round(math.degrees(value), 3) for value in start])
        print("Target joints [deg]: [0, 0, 0, 0, 0, 0]")
        print("Joint movement [deg]:")
        print([round(value, 3) for value in deltas_deg])
        print("Configured joint max speeds [rad/s]:", joint_speeds)
        print("Configured joint max accelerations [rad/s^2]:", joint_accelerations)
        print(
            f"Ratios: velocity={INITIAL_MOVE_VELOCITY_RATIO:.2f}, "
            f"acceleration={INITIAL_MOVE_ACCEL_RATIO:.2f}"
        )
        print(
            f"moveJoint scalar speed={move_speed:.6f} rad/s "
            f"(minimum configured limit {max_speed:.6f})"
        )
        print(
            f"moveJoint scalar acceleration={move_acceleration:.6f} rad/s^2 "
            f"(minimum configured limit {max_acceleration:.6f})"
        )
        print("===============================================\n")

        if max(abs(value) for value in deltas_deg) <= math.degrees(TARGET_TOLERANCE_RAD):
            print("Robot is already at the zero-radian home position.")
            return 0

        confirmation = input(
            "This will move all six joints to 0 rad. Type HOME to continue: "
        ).strip()
        if confirmation != "HOME":
            print("Cancelled. No motion command was sent.")
            return 0

        require_ready(robot, motion)
        motion_command_in_progress = True
        rc = motion.moveJoint(
            HOME_JOINTS_RAD,
            move_acceleration,
            move_speed,
            0.0,
            0.0,
        )
        print("moveJoint return code:", rc)
        if rc != 0:
            raise RuntimeError(f"moveJoint rejected the home command: {rc}")

        print("Home command accepted; monitoring all six joints...")
        final_state = wait_for_home(robot, motion)
        completed = True
        motion_command_in_progress = False

        print("\nPASS: all six joints reached zero and the robot is steady.")
        print("Final joints [deg]:")
        print([round(math.degrees(value), 3) for value in final_state["joints"]])
        return 0

    except Exception as exc:
        print(f"\nHOME INITIALIZATION ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if motion_command_in_progress and not completed:
            print(
                "Motion completion is unconfirmed. Do not issue another "
                "motion command; inspect ARCS state first.",
                file=sys.stderr,
            )
        return 1

    finally:
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print("RPC disconnect warning:", exc, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
