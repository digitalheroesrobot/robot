#!/usr/bin/env python3
"""Safely return one robot's seven arm joints to factory zero."""

import argparse
import math
import sys
import time

ROBOT_CAN = {1: "can1", 2: "can0", 3: "can2"}
MOTOR_IDS = tuple(range(1, 8))
COMMAND_HZ = 50
HOME_KP = 10.0
HOME_KD = 1.0


def read_and_validate_start_positions(arm, duration):
    joints = []
    for motor_id in MOTOR_IDS:
        status = arm.get_status(motor_id, timeout=0.5)
        if not status or "angle" not in status:
            raise RuntimeError(f"Motor {motor_id}: feedback unavailable")
        position = float(status["angle"])
        if not math.isfinite(position):
            raise RuntimeError(f"Motor {motor_id}: invalid position")
        limits = arm.get_motor_limits(motor_id)
        p_min, p_max = float(limits["P_MIN"]), float(limits["P_MAX"])
        v_min, v_max = float(limits["V_MIN"]), float(limits["V_MAX"])
        if not (p_min <= position <= p_max and p_min <= 0.0 <= p_max):
            raise RuntimeError(f"Motor {motor_id}: position outside limits")
        peak_velocity = 1.875 * abs(position) / duration
        if peak_velocity > min(abs(v_min), abs(v_max)):
            raise RuntimeError(
                f"Motor {motor_id}: required peak velocity {peak_velocity:.3f} rad/s "
                "exceeds configured limit"
            )
        joints.append((motor_id, position))
    return joints


def move_to_zero(arm, joints, duration):
    steps = max(1, int(round(duration * COMMAND_HZ)))
    start = time.perf_counter()
    for step in range(steps + 1):
        elapsed = min(step / COMMAND_HZ, duration)
        s = elapsed / duration
        smooth = 10*s**3 - 15*s**4 + 6*s**5
        velocity_scale = (30*s**2 - 60*s**3 + 30*s**4) / duration
        for motor_id, initial in joints:
            result = arm.move_joint_mit(
                motor_id, position=initial*(1-smooth),
                velocity=-initial*velocity_scale, torque=0.0,
                kp=HOME_KP, kd=HOME_KD, wait_response=False, verbose=False,
            )
            if result != 0:
                raise RuntimeError(f"Motor {motor_id}: MIT command failed ({result})")
        if step < steps:
            delay = start + (step + 1) / COMMAND_HZ - time.perf_counter()
            if delay > 0:
                time.sleep(delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--can", required=True, choices=("can0", "can1", "can2"))
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()
    expected = ROBOT_CAN[args.robot]
    if args.can != expected:
        parser.error(f"Robot {args.robot} must use {expected}")
    if not math.isfinite(args.duration) or not 1.0 <= args.duration <= 30.0:
        parser.error("--duration must be between 1 and 30 seconds")

    from openarmx_arm_driver.robot import Arm

    arm = None
    enabled = []
    try:
        arm = Arm(can_channel=args.can, side="left", motor_ids=list(MOTOR_IDS),
                  auto_enable_can=False, bitrate=1000000)
        if list(arm.motor_ids) != list(MOTOR_IDS):
            raise RuntimeError("Unexpected motor ID list; ID 8 must remain excluded")
        joints = read_and_validate_start_positions(arm, args.duration)
        for motor_id in MOTOR_IDS:
            result = arm.set_mode("mit", motor_id, timeout=1.0, verbose=False)
            if result != 0:
                raise RuntimeError(f"Motor {motor_id}: MIT mode setup failed ({result})")
        for motor_id in MOTOR_IDS:
            result = arm.enable(motor_id, timeout=1.0, verbose=False)
            if result != 0:
                raise RuntimeError(f"Motor {motor_id}: enable failed ({result})")
            enabled.append(motor_id)
        move_to_zero(arm, joints, args.duration)
        failures = []
        for motor_id in list(enabled):
            result = arm.disable(motor_id, timeout=2.0, verbose=False)
            if result == 0:
                enabled.remove(motor_id)
            else:
                failures.append(f"{motor_id} ({result})")
        if failures:
            raise RuntimeError("Could not disable motor(s): " + ", ".join(failures))
        print(f"Robot {args.robot}: zero calibration completed on seven arm motors.")
        return 0
    finally:
        if arm is not None:
            for motor_id in enabled:
                try:
                    arm.disable(motor_id, timeout=2.0, verbose=False)
                except Exception as exc:
                    print(f"WARNING: motor {motor_id} disable failed: {exc}", file=sys.stderr)
            try:
                arm.close()
            except Exception as exc:
                print(f"WARNING: CAN close failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ZERO CALIBRATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
