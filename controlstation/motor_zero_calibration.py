#!/usr/bin/env python3
"""Smoothly return the seven OpenArmX V10 left-arm joints to factory zero.

Uses CAN1 and motor IDs 1-7.
"""
import argparse
import math
import sys
import time

HOME_COMMAND_HZ = 50
HOME_KP = 10.0
HOME_KD = 1.0
LEFT_MOTOR_IDS = tuple(range(1, 8))


def read_and_validate_start_positions(arm, duration):
    joints = []
    for motor_id in LEFT_MOTOR_IDS:
        status = arm.get_status(motor_id, timeout=0.5)
        if not status or "angle" not in status:
            raise RuntimeError(
                f"Cannot read left arm motor {motor_id}; motion cancelled."
            )
        start_position = float(status["angle"])
        if not math.isfinite(start_position):
            raise RuntimeError(f"Invalid position from left arm motor {motor_id}.")

        limits = arm.get_motor_limits(motor_id)
        p_min, p_max = float(limits["P_MIN"]), float(limits["P_MAX"])
        v_min, v_max = float(limits["V_MIN"]), float(limits["V_MAX"])
        if not (p_min <= start_position <= p_max and p_min <= 0.0 <= p_max):
            raise RuntimeError(
                f"Left arm motor {motor_id} is outside position limits."
            )

        peak_velocity = 1.875 * abs(start_position) / duration
        if peak_velocity > min(abs(v_min), abs(v_max)):
            raise RuntimeError(
                f"Left arm motor {motor_id} requires {peak_velocity:.3f} rad/s, "
                f"above its configured velocity limit. Increase duration from {duration:.1f}s."
            )
        joints.append((motor_id, start_position))
    return joints


def move_left_arm_smoothly_to_zero(arm, joints, duration):
    steps = max(1, int(round(duration * HOME_COMMAND_HZ)))
    start_time = time.perf_counter()

    for step in range(steps + 1):
        elapsed = min(step / HOME_COMMAND_HZ, duration)
        s = elapsed / duration
        smooth = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        smooth_velocity = (
            30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4
        ) / duration

        for motor_id, start_position in joints:
            result = arm.move_joint_mit(
                motor_id,
                position=start_position * (1.0 - smooth),
                velocity=-start_position * smooth_velocity,
                torque=0.0,
                kp=HOME_KP,
                kd=HOME_KD,
                wait_response=False,
                verbose=False,
            )
            if result != 0:
                raise RuntimeError(
                    f"MIT command failed: left arm motor {motor_id}, "
                    f"elapsed={elapsed:.2f}s, state={result}."
                )

        if step < steps:
            deadline = start_time + (step + 1) / HOME_COMMAND_HZ
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    return len(joints)


def main():
    parser = argparse.ArgumentParser(
        description="Smoothly return the seven left-arm joints to factory zero."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="zero-correction duration in seconds (1-30, default 5)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 1.0 <= args.duration <= 30.0:
        parser.error("--duration must be between 1.0 and 30.0 seconds")

    from openarmx_arm_driver.robot import Arm

    arm = None
    enabled_ids = []
    try:
        arm = Arm(
            can_channel="can1",
            side="left",
            motor_ids=list(LEFT_MOTOR_IDS),
            auto_enable_can=False,
            bitrate=1000000,
        )
        if list(arm.motor_ids) != list(LEFT_MOTOR_IDS):
            raise RuntimeError("Left-arm motor list is not restricted to IDs 1-7.")

        # Validate every joint before changing any motor mode or enabling torque.
        joints = read_and_validate_start_positions(arm, args.duration)

        for motor_id in LEFT_MOTOR_IDS:
            result = arm.set_mode("mit", motor_id, timeout=1.0, verbose=False)
            if result != 0:
                raise RuntimeError(
                    f"MIT mode setup failed: left arm motor {motor_id}, state={result}."
                )

        for motor_id in LEFT_MOTOR_IDS:
            result = arm.enable(motor_id, timeout=1.0, verbose=False)
            if result != 0:
                raise RuntimeError(
                    f"Motor enable failed: left arm motor {motor_id}, state={result}."
                )
            enabled_ids.append(motor_id)

        moved = move_left_arm_smoothly_to_zero(arm, joints, args.duration)

        disable_failures = []
        for motor_id in list(enabled_ids):
            result = arm.disable(motor_id, timeout=2.0, verbose=False)
            if result == 0:
                enabled_ids.remove(motor_id)
            else:
                disable_failures.append(f"{motor_id} (state={result})")
        if disable_failures:
            raise RuntimeError(
                "Left arm reached zero, but motor disable failed for IDs: "
                + ", ".join(disable_failures)
            )

        print(
            f"Smooth {args.duration:.1f}-second zero correction completed "
            f"on {moved} left-arm joints. Motor ID 8 was excluded."
        )
        return 0
    finally:
        if arm is not None:
            for motor_id in enabled_ids:
                try:
                    result = arm.disable(motor_id, timeout=2.0, verbose=False)
                    if result != 0:
                        print(
                            f"WARNING: Could not disable left motor {motor_id}; state={result}.",
                            file=sys.stderr,
                        )
                except Exception as exc:
                    print(
                        f"WARNING: Could not disable left motor {motor_id}: {exc}",
                        file=sys.stderr,
                    )
            try:
                arm.close()
            except Exception as exc:
                print(f"WARNING: Could not close left CAN1 bus: {exc}", file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ZERO CORRECTION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
