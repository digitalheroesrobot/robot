#!/usr/bin/env python3
"""Measured TCP circular-arc move test for the ARCS virtual AUBO i5.

The script issues moveCircle, samples measured TCP/joint states during
execution, and reports endpoint and circular-arc path errors. An API return
code alone is never treated as proof that the motion completed.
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

# Conservative TCP linear limits for the virtual-robot verification.
TCP_ACCEL_M_S2 = 0.02
TCP_SPEED_M_S = 0.02
BLEND_RADIUS_M = 0.0
SAMPLE_PERIOD_S = 0.05
SETTLE_TIME_S = 0.5
COMPLETION_TIMEOUT_S = 30.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01

CURVE_VIA_OFFSET_MM = (50.0, 30.0)
CURVE_END_OFFSET_MM = (100.0, 0.0)


def distance3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def orientation_delta(a, b):
    return [a[i] - b[i] for i in range(3, 6)]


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


def queues_empty(motion):
    return motion.getQueueSize() == 0 and motion.getTrajectoryQueueSize() == 0


def circle_geometry(start, via, end):
    # Fit the unique circle in the XY plane through the three commanded points.
    x1, y1 = start[0], start[1]
    x2, y2 = via[0], via[1]
    x3, y3 = end[0], end[1]
    det = 2.0 * (x1 * (y2-y3) + x2 * (y3-y1) + x3 * (y1-y2))
    if abs(det) < 1e-12:
        raise RuntimeError("The selected circular-arc points are collinear.")
    c1 = x1*x1 + y1*y1
    c2 = x2*x2 + y2*y2
    c3 = x3*x3 + y3*y3
    cx = (c1*(y2-y3) + c2*(y3-y1) + c3*(y1-y2)) / det
    cy = (c1*(x3-x2) + c2*(x1-x3) + c3*(x2-x1)) / det
    radius = math.hypot(x1-cx, y1-cy)
    return cx, cy, radius


def path_error_mm(pose, start, via, end):
    cx, cy, radius = circle_geometry(start, via, end)
    point_angle = math.atan2(pose[1] - cy, pose[0] - cx)
    start_angle = math.atan2(start[1] - cy, start[0] - cx)
    via_angle = math.atan2(via[1] - cy, via[0] - cx)
    end_angle = math.atan2(end[1] - cy, end[0] - cx)

    def ccw_delta(angle_a, angle_b):
        return (angle_b - angle_a) % (2.0 * math.pi)

    via_ccw = ccw_delta(start_angle, via_angle)
    end_ccw = ccw_delta(start_angle, end_angle)
    if via_ccw <= end_ccw:
        progress = ccw_delta(start_angle, point_angle)
        if progress <= end_ccw:
            angular_error = 0.0
        else:
            angular_error = min(
                ccw_delta(point_angle, start_angle),
                ccw_delta(end_angle, point_angle),
            )
    else:
        progress = ccw_delta(point_angle, start_angle)
        clockwise_end = ccw_delta(end_angle, start_angle)
        if progress <= clockwise_end:
            angular_error = 0.0
        else:
            angular_error = min(
                ccw_delta(start_angle, point_angle),
                ccw_delta(point_angle, end_angle),
            )

    radial_error = abs(math.hypot(pose[0] - cx, pose[1] - cy) - radius)
    plane_error = abs(pose[2] - start[2])
    arc_error = 2.0 * radius * math.sin(min(math.pi, angular_error) / 2.0)
    return math.sqrt(radial_error**2 + plane_error**2 + arc_error**2) * 1000.0


def main():
    rpc = pyaubo_sdk.RpcClient()
    connected = False
    command_sent = False
    completed = False
    motion = None
    robot = None
    samples = []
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
        start_state = read_sample(robot)
        if start_state["mode"] != pyaubo_sdk.RobotModeType.Running:
            raise RuntimeError("Robot mode is not Running")
        if start_state["safety"] != pyaubo_sdk.SafetyModeType.Normal:
            raise RuntimeError("Safety mode is not Normal")
        if not start_state["power"] or not start_state["steady"]:
            raise RuntimeError("Robot must be powered and steady")
        if start_state["collision"] or not start_state["within_limits"]:
            raise RuntimeError("Collision or safety-limit condition is active")
        if not queues_empty(motion):
            raise RuntimeError("Motion queues are not empty")
        if len(start_state["tcp"]) != 6 or len(start_state["joints"]) != 6:
            raise RuntimeError("Expected six-axis TCP and joint state")

        start = start_state["tcp"][:]
        target = start[:]
        via = start[:]
        via[0] += CURVE_VIA_OFFSET_MM[0] / 1000.0
        via[1] += CURVE_VIA_OFFSET_MM[1] / 1000.0
        target[0] += CURVE_END_OFFSET_MM[0] / 1000.0
        target[1] += CURVE_END_OFFSET_MM[1] / 1000.0
        circle_geometry(start, via, target)

        print("\n========== TCP CIRCULAR-ARC MOVE ==========")
        print("Motion API: moveCircle")
        print("Start TCP [m, rad]:", [round(x, 7) for x in start])
        print("Via TCP [m, rad]:", [round(x, 7) for x in via])
        print("Target TCP [m, rad]:", [round(x, 7) for x in target])
        print(f"TCP acceleration: {TCP_ACCEL_M_S2} m/s^2")
        print(f"TCP speed: {TCP_SPEED_M_S} m/s")
        print("Blend radius:", BLEND_RADIUS_M, "m; duration: controller-calculated")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no motion command sent.")
            return 0

        samples.append(start_state)
        command_sent = True
        rc = motion.moveCircle(via, target, TCP_ACCEL_M_S2, TCP_SPEED_M_S,
                               BLEND_RADIUS_M, 0.0)
        print("moveCircle API return code:", rc)
        if rc != 0:
            raise RuntimeError(f"moveCircle command failed: {rc}")

        deadline = time.monotonic() + COMPLETION_TIMEOUT_S
        settled_since = None
        movement_seen = False
        while time.monotonic() < deadline:
            sample = read_sample(robot)
            samples.append(sample)
            if sample["collision"] or not sample["within_limits"]:
                raise RuntimeError("Safety condition detected during motion")
            if distance3(sample["tcp"], start) > 0.0002:
                movement_seen = True
            idle = sample["steady"] and queues_empty(motion)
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
            raise RuntimeError("Timed out before motion settled with empty queues")

        final = samples[-1]
        endpoint_mm = distance3(final["tcp"], target) * 1000.0
        orientation_error = orientation_delta(final["tcp"], target)
        orientation_norm = math.sqrt(sum(x*x for x in orientation_error))
        path_errors = [path_error_mm(s["tcp"], start, via, target) for s in samples]
        max_path_error = max(path_errors)
        max_joint_speed = max(
            (abs(v) for s in samples for v in s["joint_speeds"]), default=0.0
        )
        max_tcp_linear_speed = max(
            (math.sqrt(sum(s["tcp_speed"][i]**2 for i in range(3)))
             for s in samples), default=0.0
        )

        print("\n========== CIRCULAR-ARC MOVE MEASUREMENTS ==========")
        print("Samples collected:", len(samples))
        print("Sampling interval target:", SAMPLE_PERIOD_S, "s")
        print("Final measured TCP [m, rad]:", [round(x, 7) for x in final["tcp"]])
        print("Requested TCP [m, rad]:", [round(x, 7) for x in target])
        print(f"Endpoint position error: {endpoint_mm:.3f} mm")
        print("Endpoint orientation component error [rad]:",
              [round(x, 7) for x in orientation_error])
        print(f"Endpoint orientation error norm: {orientation_norm:.6f} rad")
        print(f"Maximum sampled deviation from commanded circular arc: {max_path_error:.3f} mm")
        print(f"Maximum measured joint speed: {max_joint_speed:.6f} rad/s")
        print(f"Maximum measured TCP linear speed: {max_tcp_linear_speed:.6f} m/s")
        print("Final robot steady:", final["steady"])
        print("Final queues empty:", queues_empty(motion))
        print("Collision:", final["collision"])
        print("Within safety limits:", final["within_limits"])

        # Explicit pass/fail is based on measured endpoint and path, not RPC status.
        passed = (
            endpoint_mm <= 1.0
            and orientation_norm <= ORIENTATION_TOLERANCE_RAD
            and max_path_error <= 1.0
            and final["safety"] == pyaubo_sdk.SafetyModeType.Normal
            and not final["collision"]
            and final["within_limits"]
            and final["steady"]
            and queues_empty(motion)
            and len(samples) >= 5
        )
        print("\nCIRCULAR-ARC MOVE RESULT:", "PASS" if passed else "FAIL")
        if not passed:
            print("The measured circular-arc move did not satisfy all acceptance limits.")
            return 2
        return 0

    except Exception as exc:
        print(f"\nCIRCULAR-ARC MOVE ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if command_sent and not completed:
            print("Motion completion is unconfirmed. Do not rerun or issue another move; inspect ARCS state first.",
                  file=sys.stderr)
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
