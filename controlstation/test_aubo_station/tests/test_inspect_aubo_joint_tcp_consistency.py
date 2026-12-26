#!/usr/bin/env python3
"""Read-only diagnostic for AUBO joint/TCP state consistency.

Reads measured joints, TCP pose, target TCP pose, joint history, and forward
kinematics from the current measured joints. It does not allocate or execute
a path buffer and does not command robot motion.
"""

import getpass
import math
import sys

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 5000


def pose_position_error(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def read_optional(label, getter):
    try:
        value = getter()
        print(f"{label}: {value}")
        return value
    except Exception as exc:
        print(f"{label}: ERROR - {type(exc).__name__}: {exc}")
        return None


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False

    try:
        print(f"Connecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        result = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print("Connect result:", result)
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
        state = robot.getRobotState()
        algorithm = robot.getRobotAlgorithm()

        print("\n========== READ-ONLY JOINT / TCP CONSISTENCY ==========")
        joints = read_optional("Measured joint positions [rad]", state.getJointPositions)
        tcp = read_optional("Measured TCP pose [m, rad]", state.getTcpPose)
        target_tcp = read_optional("Target TCP pose [m, rad]", state.getTargetTcpPose)
        tool_pose = read_optional("Tool pose [m, rad]", state.getToolPose)
        actual_offset = read_optional("Actual TCP offset", state.getActualTcpOffset)
        tcp_speed = read_optional("TCP speed", state.getTcpSpeed)
        joint_speeds = read_optional("Joint speeds", state.getJointSpeeds)
        read_optional("Robot steady", state.isSteady)
        read_optional("Collision", state.isCollisionOccurred)
        read_optional("Within safety limits", state.isWithinSafetyLimits)

        print("\n========== FORWARD KINEMATICS CROSS-CHECK ==========")
        if joints is not None and len(joints) == 6:
            try:
                fk_result = algorithm.forwardKinematics(list(joints))
                print("forwardKinematics raw result:", fk_result)
                if isinstance(fk_result, tuple) and len(fk_result) >= 2:
                    fk_pose, error_code = fk_result[0], fk_result[1]
                else:
                    fk_pose, error_code = None, None
                print("FK error code:", error_code)
                if fk_pose is not None and tcp is not None and error_code == 0:
                    print("FK TCP pose [m, rad]:", fk_pose)
                    print(
                        "FK vs measured TCP position error [mm]:",
                        pose_position_error(fk_pose, tcp) * 1000.0,
                    )
                    print(
                        "FK vs measured TCP orientation component delta [rad]:",
                        [float(fk_pose[i]) - float(tcp[i]) for i in range(3, 6)],
                    )
            except Exception as exc:
                print(f"forwardKinematics: ERROR - {type(exc).__name__}: {exc}")
        else:
            print("Skipped FK: measured joint vector is unavailable or not six-axis.")

        print("\n========== JOINT HISTORY ==========")
        read_optional(
            "Recent joint position history (5 samples)",
            lambda: state.getJointPositionsHistory(5),
        )

        print("\n========== INTERPRETATION DATA ==========")
        if joints is not None and tcp is not None and len(joints) == 6 and len(tcp) == 6:
            print(
                "Joint vector numerically equals TCP vector:",
                max(abs(float(joints[i]) - float(tcp[i])) for i in range(6)) < 1e-6,
            )
            if target_tcp is not None and len(target_tcp) == 6:
                print(
                    "Measured TCP vs target TCP position error [mm]:",
                    pose_position_error(tcp, target_tcp) * 1000.0,
                )

        print("\nRead-only diagnostic completed. No motion or configuration changes were requested.")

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
