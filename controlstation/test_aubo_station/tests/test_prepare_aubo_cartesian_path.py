#!/usr/bin/env python3
"""Preflight a tiny Cartesian path with AUBO PathBuffer type 6.

This test allocates a temporary path buffer, appends three measured/nearby TCP
poses, asks ARCS to evaluate the path, checks validity, and frees the buffer.
It NEVER calls movePathBuffer or any other motion command.
"""

import getpass
import os
import sys

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 5000

PATH_TYPE_CARTESIAN_JOINT_BSPLINE = 6
TEST_OFFSET_M = 0.010
TEST_ACCEL_RAD_S2 = 0.05
TEST_SPEED_RAD_S = 0.05


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    motion = None
    buffer_name = f"aubo_cartesian_preflight_{os.getpid()}"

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
        config = robot.getRobotConfig()
        state = robot.getRobotState()
        motion = robot.getMotionControl()

        joints = list(state.getJointPositions())
        tcp_pose = list(state.getTcpPose())

        print("\nCurrent state:")
        print("  joints:", joints)
        print("  TCP pose [m, rad]:", tcp_pose)
        print("  mode:", state.getRobotModeType())
        print("  safety:", state.getSafetyModeType())
        print("  power:", state.isPowerOn())
        print("  steady:", state.isSteady())
        print("  collision:", state.isCollisionOccurred())
        print("  within limits:", state.isWithinSafetyLimits())

        if state.getRobotModeType() != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running.")
        if state.getSafetyModeType() != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal.")
        if not state.isPowerOn() or not state.isSteady():
            raise RuntimeError("Robot must be powered and steady.")
        if state.isCollisionOccurred() or not state.isWithinSafetyLimits():
            raise RuntimeError("Collision or safety-limit condition detected.")
        if motion.getQueueSize() != 0 or motion.getTrajectoryQueueSize() != 0:
            raise RuntimeError("Motion queue is not empty.")
        if len(tcp_pose) != 6 or len(joints) != 6:
            raise RuntimeError("Expected a six-axis robot and a six-element TCP pose.")

        # Three Cartesian poses are required by PathBuffer type 6.
        waypoints = []
        for offset in (0.0, TEST_OFFSET_M / 2.0, TEST_OFFSET_M):
            pose = tcp_pose.copy()
            pose[0] += offset
            waypoints.append(pose)

        joint_max_acc = list(config.getJointMaxAccelerations())
        joint_max_vel = list(config.getJointMaxSpeeds())
        if len(joint_max_acc) != 6 or len(joint_max_vel) != 6:
            raise RuntimeError("Could not read six joint velocity/acceleration limits.")

        accel_limits = [min(TEST_ACCEL_RAD_S2, value) for value in joint_max_acc]
        velocity_limits = [min(TEST_SPEED_RAD_S, value) for value in joint_max_vel]

        existing = list(motion.pathBufferList())
        if buffer_name in existing:
            raise RuntimeError(f"Temporary path buffer already exists: {buffer_name}")

        print("\n========== CARTESIAN PATH BUFFER PREFLIGHT ==========")
        print("Path type: 6 (Joint B-spline with Cartesian pose input)")
        print("Waypoint count:", len(waypoints))
        print("Waypoints [m, rad]:")
        for index, pose in enumerate(waypoints):
            print(f"  {index + 1}: {[round(value, 6) for value in pose]}")
        print("Joint acceleration limits [rad/s^2]:", accel_limits)
        print("Joint velocity limits [rad/s]:", velocity_limits)
        print("Evaluation time: 0.0 (controller default)")

        result = motion.pathBufferAlloc(
            buffer_name,
            PATH_TYPE_CARTESIAN_JOINT_BSPLINE,
            len(waypoints),
        )
        print("pathBufferAlloc return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferAlloc failed: {result}")
        buffer_allocated = True

        result = motion.pathBufferAppend(buffer_name, waypoints)
        print("pathBufferAppend return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferAppend failed: {result}")

        result = motion.pathBufferEval(
            buffer_name,
            accel_limits,
            velocity_limits,
            0.0,
        )
        print("pathBufferEval return code:", result)
        if result != 0:
            raise RuntimeError(f"pathBufferEval failed: {result}")

        valid = motion.pathBufferValid(buffer_name)
        print("pathBufferValid:", valid)
        if not valid:
            raise RuntimeError("ARCS did not mark the evaluated path buffer as valid.")

        print("\nPASS: ARCS accepted and evaluated the 3-point Cartesian path.")
        print("No robot motion command was sent.")

    except Exception as exc:
        print(f"\nPREFLIGHT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    finally:
        if buffer_allocated and motion is not None:
            try:
                result = motion.pathBufferFree(buffer_name)
                print(f"Temporary path buffer released: {result}")
            except Exception as exc:
                print(f"WARNING: Could not release temporary path buffer: {exc}", file=sys.stderr)

        if connected:
            try:
                rpc.disconnect()
                print("RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
