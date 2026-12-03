#!/usr/bin/env python3
"""Standalone synchronized MIT zero-correction for both OpenArmX V10 arms.

Controls only arm motor IDs 1-7 on CAN0 (right) and CAN1 (left).
Both grippers (ID 8) are excluded.
"""
import argparse
import math
import sys
import time

HOME_COMMAND_HZ = 50
HOME_KP = 10.0
HOME_KD = 1.0


def move_fourteen_joints_smoothly_to_zero(arms, duration):
    steps = max(1, int(round(duration * HOME_COMMAND_HZ)))
    joints = []

    # Validate all 14 starting positions and limits before moving anything.
    for arm_name, arm in arms:
        for motor_id in range(1, 8):
            status = arm.get_status(motor_id, timeout=0.5)
            if not status or "angle" not in status:
                raise RuntimeError(
                    f"Cannot read {arm_name} arm motor {motor_id}; motion cancelled."
                )
            start_position = float(status["angle"])
            if not math.isfinite(start_position):
                raise RuntimeError(f"Invalid position from {arm_name} arm motor {motor_id}.")

            limits = arm.get_motor_limits(motor_id)
            p_min, p_max = float(limits["P_MIN"]), float(limits["P_MAX"])
            v_min, v_max = float(limits["V_MIN"]), float(limits["V_MAX"])
            if not (p_min <= start_position <= p_max and p_min <= 0.0 <= p_max):
                raise RuntimeError(f"{arm_name} arm motor {motor_id} is outside position limits.")

            peak_velocity = 1.875 * abs(start_position) / duration
            if peak_velocity > min(abs(v_min), abs(v_max)):
                raise RuntimeError(
                    f"{arm_name} arm motor {motor_id} requires {peak_velocity:.3f} rad/s, "
                    f"above its configured velocity limit. Increase duration from {duration:.1f}s."
                )
            joints.append((arm_name, arm, motor_id, start_position))

    start_time = time.perf_counter()
    for step in range(steps + 1):
        elapsed = min(step / HOME_COMMAND_HZ, duration)
        s = elapsed / duration
        smooth = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        smooth_velocity = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / duration

        for arm_name, arm, motor_id, start_position in joints:
            result = arm.move_joint_mit(
                motor_id,
                position=start_position * (1.0 - smooth),
                velocity=-start_position * smooth_velocity,
                torque=0.0, kp=HOME_KP, kd=HOME_KD,
                wait_response=False, verbose=False,
            )
            if result != 0:
                raise RuntimeError(
                    f"MIT command failed: {arm_name} arm motor {motor_id}, "
                    f"elapsed={elapsed:.2f}s, state={result}."
                )

        if step < steps:
            deadline = start_time + (step + 1) / HOME_COMMAND_HZ
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    return len(joints)


def main():
    parser = argparse.ArgumentParser(description="Smoothly return both arms to factory zero.")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="zero-correction duration in seconds (1-30, default 5)")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 1.0 <= args.duration <= 30.0:
        parser.error("--duration must be between 1.0 and 30.0 seconds")

    from openarmx_arm_driver import Robot

    robot = None
    arms = []
    original_motor_ids = []
    try:
        robot = Robot(right_can_channel="can0", left_can_channel="can1")
        right_arm = getattr(robot, "right_arm", None)
        left_arm = getattr(robot, "left_arm", None)
        if (right_arm is None or left_arm is None
                or not hasattr(right_arm, "motor_ids")
                or not hasattr(left_arm, "motor_ids")):
            raise RuntimeError("Cannot verify both arm motor lists; motion blocked.")

        arms = [("right", right_arm), ("left", left_arm)]
        original_motor_ids = [(arm, list(arm.motor_ids)) for _, arm in arms]
        for _, arm in arms:
            arm.motor_ids = list(range(1, 8))
            if list(arm.motor_ids) != list(range(1, 8)):
                raise RuntimeError("Could not restrict arm motors to IDs 1-7.")

        def progress_callback(*_args, **_kwargs):
            pass

        mode_results = robot.set_mode_all("mit", verbose=False, progress_callback=progress_callback)
        if mode_results["summary"]["failed"]:
            raise RuntimeError(f"MIT mode setup failed on {mode_results['summary']['failed']} motor(s).")

        enable_results = robot.enable_all(verbose=False, progress_callback=progress_callback)
        if enable_results["summary"]["failed"]:
            raise RuntimeError(f"Motor enable failed on {enable_results['summary']['failed']} motor(s).")

        moved = move_fourteen_joints_smoothly_to_zero(arms, args.duration)

        disable_results = robot.disable_all(
            verbose=False, timeout=2.0, progress_callback=progress_callback
        )
        if disable_results["summary"]["failed"]:
            raise RuntimeError("Arms reached zero, but some motors could not release holding torque.")

        print(f"Smooth {args.duration:.1f}-second zero correction completed on {moved} arm joints. "
              "Both grippers (ID 8) were excluded.")
        return 0
    finally:
        for arm, motor_ids in original_motor_ids:
            arm.motor_ids = motor_ids
        if robot is not None:
            try:
                robot.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ZERO CORRECTION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
