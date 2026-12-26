#!/usr/bin/env python3
"""Short measured Cartesian tracking test for the ARCS virtual AUBO i5.

Streams a short +X TCP segment through MotionControl.trackCartesian.
The script never starts motion until the operator types MOVE.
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
REQUEST_TIMEOUT_MS = 60000

PATH_LENGTH_M = 0.010
POINT_COUNT = 51
CALL_INTERVAL_S = 0.010
SMOOTH_SCALE = 0.5
DELAY_SCALE = 1.0
SAMPLE_PERIOD_S = 0.02
SETTLE_TIME_S = 0.5
MOTION_TIMEOUT_S = 10.0
POSITION_TOLERANCE_M = 0.002


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def read_sample(robot):
    state = robot.getRobotState()
    return {
        "time": time.monotonic(),
        "tcp": list(state.getTcpPose()),
        "joints": list(state.getJointPositions()),
        "joint_speeds": list(state.getJointSpeeds()),
        "tcp_speed": list(state.getTcpSpeed()),
        "steady": bool(state.isSteady()),
        "collision": bool(state.isCollisionOccurred()),
        "within_limits": bool(state.isWithinSafetyLimits()),
        "safety": state.getSafetyModeType(),
        "mode": state.getRobotModeType(),
        "power": bool(state.isPowerOn()),
    }


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    command_started = False
    completed = False

    try:
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        rc = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"ARCS RPC connection {ROBOT_IP}:{ROBOT_PORT}: {rc}")
        if rc != 0:
            raise RuntimeError(f"RPC connection failed: {rc}")
        connected = True

        rpc.login(USERNAME, getpass.getpass("AUBO password: "))
        if ROBOT_NAME not in rpc.getRobotNames():
            raise RuntimeError(f"Robot {ROBOT_NAME} is not available")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        motion = robot.getMotionControl()
        start_state = read_sample(robot)

        if start_state["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running")
        if start_state["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal")
        if not start_state["power"] or not start_state["steady"]:
            raise RuntimeError("Robot must be powered and steady")
        if start_state["collision"] or not start_state["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition is active")
        if len(start_state["tcp"]) != 6 or len(start_state["joints"]) != 6:
            raise RuntimeError("Expected six-axis TCP and joint state")

        start = start_state["tcp"][:]
        target = start[:]
        target[0] += PATH_LENGTH_M

        print("\n========== TRACK CARTESIAN TEST ==========")
        print("API: motion.trackCartesian(pose, t, smooth_scale, delay_scale)")
        print("Start measured TCP [m, rad]:",
              [round(value, 7) for value in start])
        print("Target TCP [m, rad]:",
              [round(value, 7) for value in target])
        print(f"Path: +X {PATH_LENGTH_M * 1000:.1f} mm, fixed orientation")
        print(f"Streaming points: {POINT_COUNT}")
        print(f"Requested call interval t: {CALL_INTERVAL_S:.3f} s")
        print(f"smooth_scale: {SMOOTH_SCALE}")
        print(f"delay_scale: {DELAY_SCALE}")
        print("No servo mode change is requested by this test.")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no tracking command was sent.")
            return 0

        samples = [start_state]
        command_started = True
        first_call_time = time.monotonic()
        last_call_time = first_call_time

        for index in range(1, POINT_COUNT + 1):
            fraction = index / POINT_COUNT
            pose = start[:]
            pose[0] = start[0] + PATH_LENGTH_M * fraction

            scheduled_time = first_call_time + index * CALL_INTERVAL_S
            wait_time = scheduled_time - time.monotonic()
            if wait_time > 0:
                time.sleep(wait_time)

            call_time = time.monotonic()
            actual_interval = call_time - last_call_time
            rc = motion.trackCartesian(
                pose, CALL_INTERVAL_S, SMOOTH_SCALE, DELAY_SCALE
            )
            if rc != 0:
                raise RuntimeError(
                    f"trackCartesian rejected point {index}/{POINT_COUNT}: {rc}"
                )
            last_call_time = call_time

            if index == 1 or index == POINT_COUNT or index % 10 == 0:
                sample = read_sample(robot)
                samples.append(sample)
                if sample["collision"] or not sample["within_limits"]:
                    raise RuntimeError(
                        "Safety condition detected while streaming Cartesian points"
                    )
                print(
                    f"Point {index:3d}/{POINT_COUNT}: "
                    f"call interval={actual_interval:.4f}s, "
                    f"TCP={ [round(value, 5) for value in sample['tcp'][:3]] }"
                )

        print("All trackCartesian points were accepted; waiting for settling...")
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        settled_since = None

        while time.monotonic() < deadline:
            sample = read_sample(robot)
            samples.append(sample)
            if sample["collision"] or not sample["within_limits"]:
                raise RuntimeError("Safety condition detected after streaming")

            close_to_target = (
                distance3(sample["tcp"], target) <= POSITION_TOLERANCE_M
            )
            if sample["steady"] and close_to_target:
                if settled_since is None:
                    settled_since = sample["time"]
                elif sample["time"] - settled_since >= SETTLE_TIME_S:
                    completed = True
                    break
            else:
                settled_since = None
            time.sleep(SAMPLE_PERIOD_S)

        final = samples[-1]
        print("\n========== TRACK CARTESIAN MEASUREMENTS ==========")
        print("Final measured TCP [m, rad]:",
              [round(value, 7) for value in final["tcp"]])
        print(
            "Final position error: "
            f"{distance3(final['tcp'], target) * 1000:.3f} mm"
        )
        print("Robot steady:", final["steady"])
        print("Collision detected:", final["collision"])
        print("Within safety limits:", final["within_limits"])
        print("Motion queue size:", motion.getQueueSize())
        print("Trajectory queue size:", motion.getTrajectoryQueueSize())

        passed = (
            completed
            and distance3(final["tcp"], target) <= POSITION_TOLERANCE_M
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
        )
        print("\nTRACK CARTESIAN RESULT:", "PASS" if passed else "FAIL")
        return 0 if passed else 2

    except Exception as exc:
        print(
            f"\nTRACK CARTESIAN ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if command_started and not completed:
            print(
                "Tracking completion is unconfirmed. Do not rerun or send "
                "another motion command; inspect the ARCS state first.",
                file=sys.stderr,
            )
        return 1
    finally:
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
