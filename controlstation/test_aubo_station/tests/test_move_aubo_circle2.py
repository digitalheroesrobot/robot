#!/usr/bin/env python3
"""Test a complete circle using two queued moveCircle2 half-arcs.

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

ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 60000

# Conservative virtual-robot test settings.
TCP_ACCEL_M_S2 = 0.02
TCP_SPEED_M_S = 0.02
BLEND_RADIUS_M = 0.005
DURATION_S = 0.0
SAMPLE_PERIOD_S = 0.05
SETTLE_TIME_S = 0.5
COMPLETION_TIMEOUT_S = 60.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01
CIRCLE_RADIUS_M = 0.100
SEAM_ANGLE_TOLERANCE_RAD = math.radians(12.0)


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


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


def make_circle_parameters(values):
    """Build the SDK CircleParameters object when this binding exposes it."""
    candidates = [getattr(pyaubo_sdk, "CircleParameters", None)]
    arcs = getattr(pyaubo_sdk, "arcs", None)
    common_interface = getattr(arcs, "common_interface", None)
    if common_interface is not None:
        candidates.append(getattr(common_interface, "CircleParameters", None))

    for parameter_type in candidates:
        if parameter_type is None:
            continue
        try:
            params = parameter_type()
            for name, value in values.items():
                setattr(params, name, value)
            return params
        except Exception:
            continue

    # Some SDK builds may register a dict caster for this struct. If not,
    # pybind11 raises TypeError before any robot motion is submitted.
    return values


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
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
        # Two 180-degree arcs share the opposite point and form one circle.
        # The first arc passes through +Y; the second passes through -Y.
        center_x = start[0] + CIRCLE_RADIUS_M
        center_y = start[1]
        via_first = start[:]
        via_first[0] = center_x
        via_first[1] = center_y + CIRCLE_RADIUS_M
        opposite = start[:]
        opposite[0] = center_x + CIRCLE_RADIUS_M
        opposite[1] = center_y
        via_second = start[:]
        via_second[0] = center_x
        via_second[1] = center_y - CIRCLE_RADIUS_M
        end = start[:]

        print("\n========== MOVE CIRCLE2 TWO-ARC TEST ==========")
        print("API: two consecutive rob1.MotionControl.moveCircle2 calls")
        print(f"Circle radius: {CIRCLE_RADIUS_M * 1000.0:.1f} mm")
        print("Start TCP [m, rad]:", [round(x, 7) for x in start])
        print("First via [m, rad]:", [round(x, 7) for x in via_first])
        print("Shared opposite point [m, rad]:", [round(x, 7) for x in opposite])
        print("Second via [m, rad]:", [round(x, 7) for x in via_second])
        print("Final TCP [m, rad]:", [round(x, 7) for x in end])
        print(f"Acceleration: {TCP_ACCEL_M_S2} m/s^2; speed: {TCP_SPEED_M_S} m/s")
        print(f"Blend radius at the half-circle junction: {BLEND_RADIUS_M * 1000.0:.1f} mm")
        print("Two 180-degree arcs are queued consecutively; loop_times is not used.")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no motion command sent.")
            return 0

        def circle2_params(via_pose, end_pose):
            return make_circle_parameters({
                "pose_via": via_pose,
                "pose_to": end_pose,
                "a": TCP_ACCEL_M_S2,
                "v": TCP_SPEED_M_S,
                "blend_radius": BLEND_RADIUS_M,
                "duration": DURATION_S,
                "helix": 0.0,
                "spiral": 0.0,
                "direction": 0.0,
                "loop_times": 0,
            })

        command_sent = True
        try:
            first_result = motion.moveCircle2(circle2_params(via_first, opposite))
        except TypeError as exc:
            raise RuntimeError(
                "This pyaubo_sdk build does not expose a Python-compatible "
                "CircleParameters object/dict for MotionControl.moveCircle2. "
                "No WebSocket fallback was used; no command was confirmed."
            ) from exc
        print("First direct SDK moveCircle2 result:", first_result)
        print("Queues after first call: instruction={}, trajectory={}".format(
            motion.getQueueSize(), motion.getTrajectoryQueueSize()
        ))
        if first_result != 0:
            raise RuntimeError(f"First moveCircle2 returned error code: {first_result}")

        # Submit the second arc immediately through the same SDK object.
        try:
            second_result = motion.moveCircle2(circle2_params(via_second, end))
        except TypeError as exc:
            raise RuntimeError(
                "Direct SDK moveCircle2 rejected CircleParameters for the second arc."
            ) from exc
        print("Second direct SDK moveCircle2 result:", second_result)
        print("Queues after second call: instruction={}, trajectory={}".format(
            motion.getQueueSize(), motion.getTrajectoryQueueSize()
        ))
        if second_result != 0:
            raise RuntimeError(f"Second moveCircle2 returned error code: {second_result}")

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
        radial_errors = [
            abs(math.hypot(s["tcp"][0] - center_x, s["tcp"][1] - center_y) - CIRCLE_RADIUS_M)
            for s in samples
        ]
        plane_errors = [abs(s["tcp"][2] - start[2]) for s in samples]
        max_circle_error_mm = max(
            (math.hypot(r, z) * 1000.0 for r, z in zip(radial_errors, plane_errors)),
            default=float("inf"),
        )
        angles = [
            math.atan2(s["tcp"][1] - center_y, s["tcp"][0] - center_x)
            for s in samples
        ]
        angular_travel_rad = sum(
            abs(wrap_angle(angles[i] - angles[i - 1]))
            for i in range(1, len(angles))
        )
        max_joint_speed = max(
            (abs(v) for s in samples for v in s["joint_speeds"]),
            default=0.0,
        )
        tcp_linear_speeds = [
            math.sqrt(sum(s["tcp_speed"][i] ** 2 for i in range(3)))
            for s in samples
        ]
        max_tcp_speed = max(tcp_linear_speeds, default=0.0)
        seam_speeds = [
            speed for sample, speed, angle in zip(samples, tcp_linear_speeds, angles)
            if abs(wrap_angle(angle)) <= SEAM_ANGLE_TOLERANCE_RAD
        ]
        min_seam_speed = min(seam_speeds, default=0.0)

        print("\n========== MEASUREMENTS ==========")
        print("Samples:", len(samples))
        print("Final measured TCP:", [round(x, 7) for x in final["tcp"]])
        print(f"Return-to-start position error: {endpoint_error_mm:.3f} mm")
        print(f"Orientation error norm: {orientation_error:.6f} rad")
        print(f"Measured angular travel: {math.degrees(angular_travel_rad):.1f} degrees")
        print(f"Maximum sampled radial/plane deviation: {max_circle_error_mm:.3f} mm")
        print(f"Maximum measured joint speed: {max_joint_speed:.6f} rad/s")
        print(f"Maximum measured TCP linear speed: {max_tcp_speed:.6f} m/s")
        print(f"Minimum TCP speed near the half-circle junction (+/-12 deg): {min_seam_speed:.6f} m/s")
        print(f"Samples near junction: {len(seam_speeds)}")
        print("Final steady:", final["steady"], "queues empty:", final["queues_empty"])
        print("Collision:", final["collision"], "within limits:", final["within_limits"])

        full_revolution = angular_travel_rad >= 2.0 * math.pi * 0.90
        continuous_at_junction = bool(seam_speeds) and min_seam_speed > 0.005
        passed = (
            full_revolution
            and endpoint_error_mm <= POSITION_TOLERANCE_M * 1000.0
            and orientation_error <= ORIENTATION_TOLERANCE_RAD
            and max_circle_error_mm <= 1.0
            and continuous_at_junction
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
            and final["queues_empty"]
            and len(samples) >= 5
        )
        print("\nFULL-CIRCLE TWO-ARC RESULT:", "PASS" if passed else "FAIL")
        if not full_revolution:
            print("The two queued moveCircle2 arcs did not produce a full revolution.")
        if not continuous_at_junction:
            print("TCP speed dropped too low near the half-circle junction, or no junction samples were captured.")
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
        if connected:
            try:
                rpc.disconnect()
                print("ARCS RPC disconnected.")
            except Exception as exc:
                print(f"RPC disconnect warning: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
