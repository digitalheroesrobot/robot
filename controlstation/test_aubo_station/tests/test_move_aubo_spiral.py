#!/usr/bin/env python3
"""Measured single-command full-circle moveSpiral test for the ARCS virtual AUBO i5.

The script issues one moveSpiral command configured as a planar circle,
samples measured TCP/joint states during execution, and reports endpoint and
circular-path errors. An API return code alone is never treated as proof that
the motion completed.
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
COMPLETION_TIMEOUT_S = 60.0
POSITION_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = 0.01

CIRCLE_RADIUS_MM = 100.0
CIRCLE_DIAMETER_MM = 2.0 * CIRCLE_RADIUS_MM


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


def full_circle_error_mm(pose, start, via, end):
    # Evaluate the complete commanded circle, not only either semicircle.
    cx, cy, radius = circle_geometry(start, via, end)
    radial_error = abs(math.hypot(pose[0] - cx, pose[1] - cy) - radius)
    plane_error = abs(pose[2] - start[2])
    return math.hypot(radial_error, plane_error) * 1000.0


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
        center_x = start[0] + CIRCLE_RADIUS_MM / 1000.0
        via_upper = start[:]
        via_upper[0] = center_x
        via_upper[1] += CIRCLE_RADIUS_MM / 1000.0
        target[0] = start[0] + CIRCLE_DIAMETER_MM / 1000.0
        via_lower = start[:]
        via_lower[0] = center_x
        via_lower[1] -= CIRCLE_RADIUS_MM / 1000.0
        circle_geometry(start, via_upper, target)
        circle_geometry(target, via_lower, start)

        # SpiralParameters describes a circle when radial and vertical growth are zero.
        # The frame is aligned with the robot base so plane 0 is the base XY plane.
        if not hasattr(motion, "moveSpiral"):
            raise RuntimeError(
                "This installed pyaubo_sdk does not expose MotionControl.moveSpiral; "
                "no motion command was sent."
            )
        if not hasattr(pyaubo_sdk, "SpiralParameters"):
            raise RuntimeError(
                "This installed pyaubo_sdk does not expose SpiralParameters; "
                "no motion command was sent."
            )
        try:
            spiral_params = pyaubo_sdk.SpiralParameters()
            spiral_params.frame = [
                center_x, start[1], start[2], 0.0, 0.0, 0.0
            ]
            spiral_params.plane = 0
            spiral_params.angle = -2.0 * math.pi
            spiral_params.spiral = 0.0
            spiral_params.helix = 0.0
        except Exception as exc:
            raise RuntimeError(
                "The installed SDK exposes moveSpiral but its SpiralParameters "
                f"binding is incompatible: {type(exc).__name__}: {exc}. "
                "No motion command was sent."
            ) from exc

        print("\n========== TCP FULL-CIRCLE MOVE ==========")
        print("Motion API: one moveSpiral command; one clockwise revolution")
        print(f"Circle diameter: {CIRCLE_DIAMETER_MM:.1f} mm; radius: {CIRCLE_RADIUS_MM:.1f} mm")
        print("Start TCP [m, rad]:", [round(x, 7) for x in start])
        print("Upper semicircle via TCP [m, rad]:", [round(x, 7) for x in via_upper])
        print("Opposite TCP [m, rad]:", [round(x, 7) for x in target])
        print("Lower semicircle via TCP [m, rad]:", [round(x, 7) for x in via_lower])
        print("Return TCP [m, rad]:", [round(x, 7) for x in start])
        print("Spiral frame [m, rad]:", [round(x, 7) for x in spiral_params.frame])
        print("Spiral plane: 0 (XY); angle: -2*pi rad; radial/vertical growth: 0")
        print(f"TCP acceleration: {TCP_ACCEL_M_S2} m/s^2")
        print(f"TCP speed: {TCP_SPEED_M_S} m/s")
        print("Blend radius:", BLEND_RADIUS_M, "m; duration: controller-calculated")

        if input("\nARCS virtual robot will move. Type MOVE to continue: ").strip() != "MOVE":
            print("Cancelled; no motion command sent.")
            return 0

        samples.append(start_state)
        command_sent = True
        print("\nStarting one full-circle moveSpiral command")
        rc = motion.moveSpiral(
            spiral_params,
            BLEND_RADIUS_M,
            TCP_SPEED_M_S,
            TCP_ACCEL_M_S2,
            0.0,
        )
        print("Full-circle moveSpiral return code:", rc)
        if rc != 0:
            raise RuntimeError(f"Full-circle moveSpiral command failed: {rc}")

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
                    break
            else:
                settled_since = None
            time.sleep(SAMPLE_PERIOD_S)
        else:
            raise RuntimeError("Timed out before the full-circle motion settled")

        completed = True

        final = samples[-1]
        endpoint_mm = distance3(final["tcp"], start) * 1000.0
        orientation_error = orientation_delta(final["tcp"], target)
        orientation_norm = math.sqrt(sum(x*x for x in orientation_error))
        path_errors = [full_circle_error_mm(s["tcp"], start, via_upper, target) for s in samples]
        max_path_error = max(path_errors)
        max_joint_speed = max(
            (abs(v) for s in samples for v in s["joint_speeds"]), default=0.0
        )
        max_tcp_linear_speed = max(
            (math.sqrt(sum(s["tcp_speed"][i]**2 for i in range(3)))
             for s in samples), default=0.0
        )

        print("\n========== FULL-CIRCLE MOVE MEASUREMENTS ==========")
        print("Samples collected:", len(samples))
        print("Sampling interval target:", SAMPLE_PERIOD_S, "s")
        print("Motion commands issued: 1")
        print("Final measured TCP [m, rad]:", [round(x, 7) for x in final["tcp"]])
        print("Requested return TCP [m, rad]:", [round(x, 7) for x in start])
        print(f"Endpoint position error: {endpoint_mm:.3f} mm")
        print("Endpoint orientation component error [rad]:",
              [round(x, 7) for x in orientation_error])
        print(f"Endpoint orientation error norm: {orientation_norm:.6f} rad")
        print(f"Maximum sampled radial/plane deviation from commanded circle: {max_path_error:.3f} mm")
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
        print("\nFULL-CIRCLE MOVE RESULT:", "PASS" if passed else "FAIL")
        if not passed:
            print("The measured full-circle move did not satisfy all acceptance limits.")
            return 2
        return 0

    except Exception as exc:
        print(f"\nFULL-CIRCLE MOVE ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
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
