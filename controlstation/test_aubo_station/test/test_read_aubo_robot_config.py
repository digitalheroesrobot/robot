#!/usr/bin/env python3
"""Read-only inspection of AUBO robot configuration and motion limits.

This test connects to ARCS through pyaubo_sdk and reads configuration,
current state, and motion-queue information. It does not issue motion,
power, brake, or configuration-write commands.
"""

import getpass
import sys

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 3000


def print_readonly_values(title, obj, method_names):
    print(f"\n========== {title} ==========")
    for method_name in method_names:
        try:
            value = getattr(obj, method_name)()
            print(f"{method_name}: {value}")
        except Exception as exc:
            print(f"{method_name}: ERROR - {type(exc).__name__}: {exc}")


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False

    try:
        print(f"Connecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)

        result = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"Connect result: {result}")
        if result != 0:
            raise RuntimeError(f"RPC connection failed with code {result}")
        connected = True

        password = getpass.getpass("AUBO password: ")
        rpc.login(USERNAME, password)
        print("Login successful")

        robot_names = rpc.getRobotNames()
        print("Robot names:", robot_names)
        if ROBOT_NAME not in robot_names:
            raise RuntimeError(
                f"Robot '{ROBOT_NAME}' not found. Available robots: {robot_names}"
            )

        robot = rpc.getRobotInterface(ROBOT_NAME)
        config = robot.getRobotConfig()
        state = robot.getRobotState()
        motion = robot.getMotionControl()

        print_readonly_values(
            "ROBOT CONFIGURATION AND LIMITS",
            config,
            [
                "getName",
                "getRobotType",
                "getRobotSubType",
                "getControlBoxType",
                "getDof",
                "getDefaultJointSpeed",
                "getDefaultJointAcc",
                "getDefaultToolSpeed",
                "getDefaultToolAcc",
                "getJointMaxSpeeds",
                "getJointMaxAccelerations",
                "getJointMinPositions",
                "getJointMaxPositions",
                "getTcpMaxSpeeds",
                "getTcpMaxAccelerations",
                "getLimitTcpMaxSpeed",
                "getTcpOffset",
                "getHomePosition",
            ],
        )

        print_readonly_values(
            "CURRENT ROBOT STATE",
            state,
            [
                "getJointPositions",
                "getJointSpeeds",
                "getTcpPose",
                "getRobotModeType",
                "getSafetyModeType",
                "isPowerOn",
                "isSteady",
                "isCollisionOccurred",
                "isWithinSafetyLimits",
            ],
        )

        print_readonly_values(
            "MOTION QUEUE STATUS",
            motion,
            [
                "getQueueSize",
                "getTrajectoryQueueSize",
                "getExecId",
                "getProgress",
                "getSpeedFraction",
            ],
        )

        print("\nRead-only inspection completed.")
        print("No robot motion or configuration changes were requested.")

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
