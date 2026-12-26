#!/usr/bin/env python3
"""Small, explicitly confirmed TCP linear-motion test for an ARCS virtual AUBO i5.

Moves the measured TCP 10 mm in the base-frame +X direction while keeping
the measured orientation unchanged. Intended for the ARCS virtual robot only.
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

TCP_STEP_M = 0.010
TCP_ACCEL_M_S2 = 0.020
TCP_SPEED_M_S = 0.020
POLL_INTERVAL_S = 0.1
MOTION_TIMEOUT_S = 30.0
POSITION_TOLERANCE_M = 0.001


def read_state(robot):
    state = robot.getRobotState()
    return {
        "joints": list(state.getJointPositions()),
        "tcp_pose": list(state.getTcpPose()),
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
        print("\nCurrent measured state:")
        print("  TCP pose [m, rad]:", before["tcp_pose"])
        print("  mode:", before["mode"])
        print("  safety:", before["safety"])
        print("  power:", before["power"])
        print("  steady:", before["steady"])
        print("  collision:", before["collision"])
        print("  within_limits:", before["within_limits"])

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

        tcp_pose = before["tcp_pose"]
        if len(tcp_pose) != 6:
            raise RuntimeError(f"Expected a 6-element TCP pose, got {tcp_pose}")

        tcp_max_speeds = list(config.getTcpMaxSpeeds())
        tcp_max_accelerations = list(config.getTcpMaxAccelerations())
        if TCP_SPEED_M_S > tcp_max_speeds[0]:
            raise RuntimeError("Configured test speed exceeds the TCP linear speed limit.")
        if TCP_ACCEL_M_S2 > tcp_max_accelerations[0]:
            raise RuntimeError("Configured test acceleration exceeds the TCP linear acceleration limit.")

        target = tcp_pose.copy()
        target[0] += TCP_STEP_M

        print("\nPlanned linear motion:")
        print("  Coordinate frame: robot base")
        print("  Start TCP [m, rad]:", [round(v, 6) for v in tcp_pose])
        print("  Target TCP [m, rad]:", [round(v, 6) for v in target])
        print(f"  Translation: +X {TCP_STEP_M * 1000:.1f} mm")
        print("  Orientation: unchanged")
        print(f"  Linear acceleration: {TCP_ACCEL_M_S2:.3f} m/s^2")
        print(f"  Linear speed: {TCP_SPEED_M_S:.3f} m/s")
        print("  Blend radius: 0.0 m (stop at target)")
        print("  Duration: automatic")

        confirmation = input(
            "\nThis will MOVE the ARCS virtual robot. Type MOVE to continue: "
        ).strip()
        if confirmation != "MOVE":
            print("Cancelled. No motion command was sent.")
            return 0

        result = motion.moveLine(
            target,
            TCP_ACCEL_M_S2,
            TCP_SPEED_M_S,
            0.0,
            0.0,
        )
        print(f"moveLine return code: {result}")
        if result != 0:
            raise RuntimeError(f"moveLine rejected the command: {result}")

        print("Command accepted; monitoring measured TCP pose...")
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        reached = False

        while time.monotonic() < deadline:
            state = read_state(robot)
            actual = state["tcp_pose"]
            position_error = math.sqrt(
                sum((target[i] - actual[i]) ** 2 for i in range(3))
            )
            print(
                f"TCP=({actual[0]:.6f}, {actual[1]:.6f}, {actual[2]:.6f}) m, "
                f"position_error={position_error * 1000:.2f} mm, "
                f"steady={state['steady']}"
            )

            if state["collision"] or not state["within_limits"]:
                raise RuntimeError("Safety condition changed during motion.")

            if position_error <= POSITION_TOLERANCE_M and state["steady"]:
                reached = True
                break

            time.sleep(POLL_INTERVAL_S)

        if reached:
            print("\nPASS: TCP target reached and robot is steady.")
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
