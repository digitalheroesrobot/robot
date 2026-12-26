#!/usr/bin/env python3
"""Single-command moveCircle2 circular-motion test for the ARCS virtual AUBO i5.

Uses the documented CircleParameters JSON-RPC interface because pyaubo-sdk
0.24.1 does not expose CircleParameters as a Python constructible type.
The original test_move_aubo_circle.py is intentionally left unchanged.
"""
import getpass
import json
import math
import sys
import time

import pyaubo_sdk
import websocket

ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
WEBSOCKET_URL = f"ws://{ROBOT_IP}:9012"
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

# Conservative virtual-robot test settings.
TCP_ACCEL_M_S2 = 0.02
TCP_SPEED_M_S = 0.02
BLEND_RADIUS_M = 0.0
DURATION_S = 0.0
SAMPLE_PERIOD_S = 0.05
SETTLE_TIME_S = 0.5
COMPLETION_TIMEOUT_S = 60.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01
CIRCLE_RADIUS_M = 0.100


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def read_sample(robot, motion):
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
        "queues_empty": motion.getQueueSize() == 0 and motion.getTrajectoryQueueSize() == 0,
    }


def rpc_request(ws, method, params, request_id):
    ws.send(json.dumps({
        "jsonrpc": "2.0",
        "method": method,
        "params": params,
        "id": request_id,
    }))
    response = json.loads(ws.recv())
    if response.get("id") != request_id:
        raise RuntimeError(f"Unexpected JSON-RPC response: {response}")
    if "error" in response:
        raise RuntimeError(f"JSON-RPC error: {response['error']}")
    return response.get("result")


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    ws = None
    command_sent = False
    completed = False
    try:
        rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
        rc = rpc.connect(ROBOT_IP, ROBOT_PORT)
        print(f"RPC connect {ROBOT_IP}:{ROBOT_PORT}: {rc}")
        if rc != 0:
            raise RuntimeError(f"RPC connect failed: {rc}")
        connected = True
        rpc.login(USERNAME, getpass.getpass("AUBO password: "))
        if ROBOT_NAME not in rpc.getRobotNames():
            raise RuntimeError(f"Robot {ROBOT_NAME} is not available")

        robot = rpc.getRobotInterface(ROBOT_NAME)
        motion = robot.getMotionControl()
        start_state = read_sample(robot, motion)
        if start_state["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running")
        if start_state["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal")
        if not start_state["power"] or not start_state["steady"]:
            raise RuntimeError("Robot must be powered and steady")
        if start_state["collision"] or not start_state["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition is active")
        if not start_state["queues_empty"]:
            raise RuntimeError("Motion queues are not empty")

        start = start_state["tcp"][:]
        # Start at the leftmost point; circle center is +X by radius.
        center_x = start[0] + CIRCLE_RADIUS_M
        center_y = start[1]
        via = start[:]
        via[0] = center_x
        via[1] = center_y + CIRCLE_RADIUS_M
        # Returning to the start pose is the only possible single-command
        # full-circle request with this structure; loop_times is documented
        # as unsupported. Controller behavior must be verified on the virtual robot.
        end = start[:]

        print("\n========== SINGLE-COMMAND CIRCLE2 TEST ==========")
        print("API: rob1.MotionControl.moveCircle2 (one JSON-RPC command; full-circle return-to-start request)")
        print(f"Circle diameter: {2.0 * CIRCLE_RADIUS_M * 1000.0:.1f} mm")
        print("Start TCP [m, rad]:", [round(x, 7) for x in start])
        print("Via TCP [m, rad]:", [round(x, 7) for x in via])
        print("Return TCP [m, rad]:", [round(x, 7) for x in end])
        print(f"Acceleration: {TCP_ACCEL_M_S2} m/s^2; speed: {TCP_SPEED_M_S} m/s")
        print("helix=0, spiral=0, direction=0; loop_times=0 (documented unsupported)")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no motion command sent.")
            return 0

        ws = websocket.create_connection(WEBSOCKET_URL, timeout=10)
        ws.settimeout(COMPLETION_TIMEOUT_S)
        # The controller's documented CircleParameters JSON representation.
        # The end pose is the measured start pose to request a closed circle.
        # The controller must confirm whether this degenerate endpoint is accepted as a full revolution.
        params = [{
            "pose_via": via,
            "pose_to": end,
            "a": TCP_ACCEL_M_S2,
            "v": TCP_SPEED_M_S,
            "blend_radius": BLEND_RADIUS_M,
            "duration": DURATION_S,
            "helix": 0.0,
            "spiral": 0.0,
            "direction": 0.0,
            "loop_times": 0,
        }]
        command_sent = True
        result = rpc_request(ws, f"{ROBOT_NAME}.MotionControl.moveCircle2", params, 1)
        print("moveCircle2 JSON-RPC result:", result)
        if result != 0:
            raise RuntimeError(f"moveCircle2 returned error code: {result}")

        # The command may be accepted before or after execution depending on controller behavior.
        # Poll measured state until motion has been observed and the robot settles.
        samples = [start_state]
        deadline = time.monotonic() + COMPLETION_TIMEOUT_S
        movement_seen = False
        settled_since = None
        while time.monotonic() < deadline:
            sample = read_sample(robot, motion)
            samples.append(sample)
            if sample["collision"] or not sample["within_limits"]:
                raise RuntimeError("Safety condition detected during motion")
            if distance3(sample["tcp"], start) > 0.0002:
                movement_seen = True
            idle = sample["steady"] and sample["queues_empty"]
            if idle and movement_seen:
                if settled_since is None:
                    settled_since = sample["time"]
                elif sample["time"] - settled_since >= SETTLE_TIME_S:
                    completed = True
                    break
            else:
                settled_since = None
            time.sleep(SAMPLE_PERIOD_S)
        if not completed:
            raise RuntimeError("Timed out before measured motion settled")

        final = samples[-1]
        endpoint_error_mm = distance3(final["tcp"], start) * 1000.0
        orientation_error = math.sqrt(sum((final["tcp"][i] - start[i]) ** 2 for i in range(3, 6)))
        radial_errors = [abs(math.hypot(s["tcp"][0] - center_x, s["tcp"][1] - center_y) - CIRCLE_RADIUS_M) for s in samples]
        plane_errors = [abs(s["tcp"][2] - start[2]) for s in samples]
        max_circle_error_mm = max((math.hypot(r, z) * 1000.0 for r, z in zip(radial_errors, plane_errors)), default=float("inf"))
        max_joint_speed = max((abs(v) for s in samples for v in s["joint_speeds"]), default=0.0)
        max_tcp_speed = max((math.sqrt(sum(s["tcp_speed"][i] ** 2 for i in range(3))) for s in samples), default=0.0)

        print("\n========== MEASUREMENTS ==========")
        print("Samples:", len(samples))
        print("Final measured TCP:", [round(x, 7) for x in final["tcp"]])
        print(f"Return-to-start position error: {endpoint_error_mm:.3f} mm")
        print(f"Orientation error norm: {orientation_error:.6f} rad")
        print(f"Maximum sampled radial/plane deviation: {max_circle_error_mm:.3f} mm")
        print(f"Maximum measured joint speed: {max_joint_speed:.6f} rad/s")
        print(f"Maximum measured TCP linear speed: {max_tcp_speed:.6f} m/s")
        print("Final steady:", final["steady"], "queues empty:", final["queues_empty"])
        print("Collision:", final["collision"], "within limits:", final["within_limits"])

        passed = (
            endpoint_error_mm <= POSITION_TOLERANCE_M * 1000.0
            and orientation_error <= ORIENTATION_TOLERANCE_RAD
            and max_circle_error_mm <= 1.0
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
            and final["queues_empty"]
            and len(samples) >= 5
        )
        print("\nCIRCLE2 RESULT:", "PASS" if passed else "FAIL")
        if not passed:
            print("Measured motion did not satisfy all acceptance limits.")
            return 2
        return 0

    except Exception as exc:
        print(f"\nCIRCLE2 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if command_sent and not completed:
            print("Motion completion is unconfirmed. Do not rerun; inspect ARCS state first.", file=sys.stderr)
        return 1
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
