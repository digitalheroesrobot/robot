#!/usr/bin/env python3
"""Small, explicitly confirmed joint-motion test for an ARCS virtual AUBO i5.

Moves joint 1 by +0.02 rad from its measured position. This test is intended
for the ARCS virtual robot only. It does not power on/off or release brakes.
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
REQUEST_TIMEOUT_MS = 3000

JOINT_INDEX = 0
JOINT_STEP_RAD = 0.02
JOINT_ACCEL_RAD_S2 = 0.05
JOINT_SPEED_RAD_S = 0.05
POLL_INTERVAL_S = 0.1
MOTION_TIMEOUT_S = 30.0
TARGET_TOLERANCE_RAD = 0.002


def read_state(robot):
    state = robot.getRobotState()
    return {
        "joints": list(state.getJointPositions()),
        "speeds": list(state.getJointSpeeds()),
        "mode": state.getRobotModeType(),
        "safety": state.getSafetyModeType(),
        "power": state.isPowerOn(),
        "steady": state.isSteady(),
        "collision": state.isCollisionOccurred(),
        "within_limits": state.isWithinSafetyLimits(),
    }


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False

    try:
        print(f"Connecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        result = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"Connect result: {result}")
        if result != 0:
            raise RuntimeError(f"RPC connection failed: {result}")
        connected = True

        password = getpass.getpass("AUBO password: ")
        rpc.login(USERNAME, password)
        print("Login successful")

        names = rpc.getRobotNames()
        print("Robot names:", names)
        if ROBOT_NAME not in names:
            raise RuntimeError(f"{ROBOT_NAME} not found: {names}")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        config = robot.getRobotConfig()
        motion = robot.getMotionControl()

        before = read_state(robot)
        print("\nCurrent state:")
        for key, value in before.items():
            print(f"  {key}: {value}")

        if before["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError(f"Robot mode is not Running: {before['mode']}")
        if before["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError(f"Safety mode is not Normal: {before['safety']}")
        if not before["power"] or not before["steady"]:
            raise RuntimeError("Robot must be powered and steady before this test.")
        if before["collision"] or not before["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition detected.")
        if motion.getQueueSize() != 0 or motion.getTrajectoryQueueSize() != 0:
            raise RuntimeError("Motion queue is not empty; refusing to add a move.")

        current = before["joints"]
        lower = list(config.getJointMinPositions())
        upper = list(config.getJointMaxPositions())
        target = current.copy()
        target[JOINT_INDEX] += JOINT_STEP_RAD

        if not (lower[JOINT_INDEX] <= target[JOINT_INDEX] <= upper[JOINT_INDEX]):
            raise RuntimeError("Calculated target is outside joint limits.")

        print("\nPlanned motion:")
        print(f"  Joint: {JOINT_INDEX + 1}")
        print(f"  Start: {current[JOINT_INDEX]:.6f} rad")
        print(f"  Target: {target[JOINT_INDEX]:.6f} rad")
        print(f"  Delta: {JOINT_STEP_RAD:.6f} rad")
        print(f"  Acceleration: {JOINT_ACCEL_RAD_S2:.3f} rad/s^2")
        print(f"  Speed: {JOINT_SPEED_RAD_S:.3f} rad/s")
        print("  Blend radius: 0.0 m")
        print("  Duration: automatic")

        confirmation = input(
            "\nThis will MOVE the ARCS virtual robot. Type MOVE to continue: "
        ).strip()
        if confirmation != "MOVE":
            print("Cancelled. No motion command was sent.")
            return 0

        result = motion.moveJoint(
            target,
            JOINT_ACCEL_RAD_S2,
            JOINT_SPEED_RAD_S,
            0.0,
            0.0,
        )
        print(f"moveJoint return code: {result}")
        if result != 0:
            raise RuntimeError(f"moveJoint rejected the command: {result}")

        print("Command accepted; monitoring measured joint position...")
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        reached = False

        while time.monotonic() < deadline:
            state = read_state(robot)
            actual = state["joints"][JOINT_INDEX]
            error = abs(target[JOINT_INDEX] - actual)
            print(
                f"joint1={actual:.6f} rad, "
                f"error={error:.6f} rad, "
                f"steady={state['steady']}"
            )

            if state["collision"] or not state["within_limits"]:
                raise RuntimeError("Safety condition changed during motion.")

            if error <= TARGET_TOLERANCE_RAD and state["steady"]:
                reached = True
                break

            time.sleep(POLL_INTERVAL_S)

        if reached:
            print("\nPASS: target reached and robot is steady.")
        else:
            print(
                "\nTIMEOUT: target was not confirmed. "
                "No additional motion command was sent. "
                "Inspect the ARCS state before proceeding."
            )
            return 2

    except Exception as exc:
        print(f"\nTEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    finally:
        if connected:
            try:
                rpc.disconnect()
                print("RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
