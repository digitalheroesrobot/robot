#!/usr/bin/env python3
"""Explicitly confirmed execution test for AUBO Cartesian PathBuffer type 6.

This test is intended for the ARCS virtual AUBO i5 at localhost.
It plans three nearby Cartesian TCP poses, then optionally executes the
cached path after the operator types MOVE.
"""

import getpass
import math
import os
import sys
import time

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

PATH_TYPE_CARTESIAN_JOINT_BSPLINE = 6
TEST_OFFSET_M = 0.010
TEST_ACCEL_RAD_S2 = 0.05
TEST_SPEED_RAD_S = 0.05
POSITION_TOLERANCE_M = 0.0015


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


def queues_empty(motion):
    return motion.getQueueSize() == 0 and motion.getTrajectoryQueueSize() == 0


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    buffer_allocated = False
    motion = None
    robot = None
    motion_command_sent = False
    motion_completed = False
    buffer_name = f"aubo_cartesian_move_test_{os.getpid()}"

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
        before = read_state(robot)

        print("\nCurrent measured state:")
        print("  joints:", before["joints"])
        print("  TCP pose [m, rad]:", before["tcp_pose"])
        print("  mode:", before["mode"])
        print("  safety:", before["safety"])
        print("  power:", before["power"])
        print("  steady:", before["steady"])
        print("  collision:", before["collision"])
        print("  within_limits:", before["within_limits"])

        if before["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running.")
        if before["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal.")
        if not before["power"] or not before["steady"]:
            raise RuntimeError("Robot must be powered and steady.")
        if before["collision"] or not before["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition detected.")
        if not queues_empty(motion):
            raise RuntimeError("Motion queue is not empty.")
        if len(before["tcp_pose"]) != 6 or len(before["joints"]) != 6:
            raise RuntimeError("Expected a six-axis robot and six-element TCP pose.")

        tcp_start = before["tcp_pose"]
        target = tcp_start.copy()
        target[0] += TEST_OFFSET_M
        waypoints = []
        for fraction in (0.0, 0.5, 1.0):
            pose = tcp_start.copy()
            pose[0] += TEST_OFFSET_M * fraction
            waypoints.append(pose)

        joint_max_acc = list(config.getJointMaxAccelerations())
        joint_max_vel = list(config.getJointMaxSpeeds())
        if len(joint_max_acc) != 6 or len(joint_max_vel) != 6:
            raise RuntimeError("Could not read six joint velocity/acceleration limits.")

        accel_limits = [min(TEST_ACCEL_RAD_S2, value) for value in joint_max_acc]
        velocity_limits = [min(TEST_SPEED_RAD_S, value) for value in joint_max_vel]

        if buffer_name in list(motion.pathBufferList()):
            raise RuntimeError(f"Path buffer already exists: {buffer_name}")

        print("\n========== CARTESIAN PATH BUFFER EXECUTION TEST ==========")
        print("Path type: 6 (Joint B-spline with Cartesian pose input)")
        print("Waypoints [m, rad]:")
        for index, pose in enumerate(waypoints):
            print(f"  {index + 1}: {[round(value, 6) for value in pose]}")
        print("Joint acceleration limits [rad/s^2]:", accel_limits)
        print("Joint velocity limits [rad/s]:", velocity_limits)
        print("Evaluation time: 0.0 (controller default)")
        print("Expected TCP endpoint:", [round(value, 6) for value in target[:3]])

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
            raise RuntimeError("Evaluated path buffer is not valid.")

        print("\nThe next call executes the complete buffered path and is blocking.")
        print("The RPC timeout is set to 60 seconds.")
        print("Do not close ARCS or interrupt this process during execution.")
        confirmation = input(
            "\nThis will MOVE the ARCS virtual robot by approximately +10 mm X. "
            "Type MOVE to continue: "
        ).strip()
        if confirmation != "MOVE":
            print("Cancelled. No motion command was sent.")
            return 0

        motion_command_sent = True
        print("\nCalling movePathBuffer; wait for the call to return...")
        result = motion.movePathBuffer(buffer_name)
        print("movePathBuffer return code:", result)
        if result != 0:
            raise RuntimeError(f"movePathBuffer returned error: {result}")

        after = read_state(robot)
        print("\nMeasured state after movePathBuffer returned:")
        print("  joints:", after["joints"])
        print("  TCP pose [m, rad]:", after["tcp_pose"])
        print("  mode:", after["mode"])
        print("  safety:", after["safety"])
        print("  power:", after["power"])
        print("  steady:", after["steady"])
        print("  collision:", after["collision"])
        print("  within_limits:", after["within_limits"])

        actual = after["tcp_pose"]
        position_error = math.sqrt(
            sum((target[index] - actual[index]) ** 2 for index in range(3))
        )
        print(f"Endpoint position error: {position_error * 1000:.3f} mm")

        if after["collision"] or not after["within_limits"]:
            raise RuntimeError("Safety condition detected after path execution.")
        if after["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal after path execution.")
        if not after["steady"] or not queues_empty(motion):
            raise RuntimeError("Path call returned but robot/queues are not yet steady.")
        if position_error > POSITION_TOLERANCE_M:
            raise RuntimeError(
                "TCP endpoint differs from the requested endpoint; "
                "inspect the measured path before further testing."
            )

        motion_completed = True
        print("\nPASS: PathBuffer executed and the TCP endpoint was reached.")
        print("Inspect RViz to assess the actual path shape and smoothness.")

    except Exception as exc:
        print(f"\nTEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        if motion_command_sent and not motion_completed:
            print(
                "IMPORTANT: A motion command was sent but completion was not "
                "confirmed. Do not rerun this test or send another move until "
                "the ARCS robot state and queues have been inspected.",
                file=sys.stderr,
            )
        return 1

    finally:
        if buffer_allocated and motion is not None:
            safe_to_free = not motion_command_sent or motion_completed
            if motion_command_sent and not motion_completed and robot is not None:
                try:
                    current = read_state(robot)
                    safe_to_free = (
                        current["steady"]
                        and not current["collision"]
                        and current["within_limits"]
                        and queues_empty(motion)
                    )
                except Exception:
                    safe_to_free = False

            if safe_to_free:
                try:
                    result = motion.pathBufferFree(buffer_name)
                    print("Temporary path buffer released:", result)
                except Exception as exc:
                    print(
                        f"WARNING: Could not release path buffer: {exc}",
                        file=sys.stderr,
                    )
            else:
                print(
                    "WARNING: Path buffer was NOT freed because motion completion "
                    "is uncertain. Inspect ARCS before cleanup.",
                    file=sys.stderr,
                )

        if connected:
            try:
                rpc.disconnect()
                print("RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
