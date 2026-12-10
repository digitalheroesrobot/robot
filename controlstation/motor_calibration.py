#!/usr/bin/env python3
"""Verify and zero the seven OpenArmX V10 left-arm joints through MoveIt control."""

import argparse
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

LEFT_JOINTS = tuple(
    f"openarmx_left_joint{index}" for index in range(1, 8)
)
AUTO_ZERO_TOLERANCE = 0.03
MAX_FEEDBACK_AGE = 0.5
MAX_ATTEMPTS = 3


class LeftArmZeroNode:
    def __init__(self):
        self.node = rclpy.create_node("openarmx_left_arm_auto_zero")
        self.lock = threading.Lock()
        self.positions = {}
        self.last_feedback_time = None
        self.joint_subscription = self.node.create_subscription(
            JointState,
            "/joint_states",
            self._joint_state_callback,
            20,
        )
        self.action_client = ActionClient(
            self.node,
            FollowJointTrajectory,
            "/left_joint_trajectory_controller/follow_joint_trajectory",
        )

    def _joint_state_callback(self, message):
        values = dict(zip(message.name, message.position))
        with self.lock:
            for joint_name in LEFT_JOINTS:
                if joint_name in values:
                    self.positions[joint_name] = float(values[joint_name])
            self.last_feedback_time = time.monotonic()

    def snapshot(self):
        with self.lock:
            return dict(self.positions), self.last_feedback_time

    def feedback_is_ready(self):
        positions, received_at = self.snapshot()
        return (
            received_at is not None
            and time.monotonic() - received_at <= MAX_FEEDBACK_AGE
            and all(
                joint in positions and math.isfinite(positions[joint])
                for joint in LEFT_JOINTS
            )
        )


def wait_for_future(future, deadline, description):
    while not future.done() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not future.done():
        raise TimeoutError(f"Timed out waiting for {description}.")
    return future.result()


def build_zero_goal(duration):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(LEFT_JOINTS)

    point = JointTrajectoryPoint()
    point.positions = [0.0] * len(LEFT_JOINTS)
    whole_seconds = int(duration)
    point.time_from_start.sec = whole_seconds
    point.time_from_start.nanosec = int(
        round((duration - whole_seconds) * 1_000_000_000)
    )
    goal.trajectory.points = [point]
    goal.goal_time_tolerance.sec = 5
    return goal


def run_auto_zero(duration=5.0, timeout=180.0):
    if not math.isfinite(duration) or not 1.0 <= duration <= 30.0:
        raise ValueError("Movement duration must be between 1 and 30 seconds.")
    if not math.isfinite(timeout) or timeout < 10.0:
        raise ValueError("Startup timeout must be at least 10 seconds.")

    rclpy.init()
    zero_node = None
    executor = None
    spin_thread = None
    active_goal = None
    try:
        zero_node = LeftArmZeroNode()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(zero_node.node)
        spin_thread = threading.Thread(
            target=executor.spin,
            name="openarmx-left-zero-executor",
            daemon=True,
        )
        spin_thread.start()

        print(
            "[AUTO ZERO] LEFT ARM ONLY: waiting for fresh feedback on joints 1-7 "
            "and the left trajectory action server.",
            flush=True,
        )

        startup_deadline = time.monotonic() + timeout
        while time.monotonic() < startup_deadline:
            if (
                zero_node.feedback_is_ready()
                and zero_node.action_client.server_is_ready()
            ):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                "Left arm is not ready: fresh feedback for all seven joints "
                "and the left trajectory action server are required."
            )

        goal = build_zero_goal(duration)
        last_failure = "No trajectory attempt completed."
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if not zero_node.feedback_is_ready():
                raise RuntimeError(
                    "Left-arm joint feedback became stale; no further motion command was sent."
                )
            if not zero_node.action_client.server_is_ready():
                raise RuntimeError(
                    "Left-arm trajectory action server became unavailable."
                )

            print(
                f"[AUTO ZERO] LEFT ARM attempt {attempt}/{MAX_ATTEMPTS}: "
                f"commanding joints 1-7 to 0 rad over {duration:.1f} seconds.",
                flush=True,
            )

            send_deadline = time.monotonic() + 10.0
            send_future = zero_node.action_client.send_goal_async(goal)
            active_goal = wait_for_future(
                send_future, send_deadline, "left-arm trajectory goal response"
            )
            if not active_goal.accepted:
                last_failure = "Left-arm trajectory goal was rejected."
                print(f"[AUTO ZERO] {last_failure}", flush=True)
                continue

            result_deadline = time.monotonic() + duration + 15.0
            result_future = active_goal.get_result_async()
            try:
                result = wait_for_future(
                    result_future, result_deadline, "left-arm trajectory result"
                )
            except TimeoutError:
                active_goal.cancel_goal_async()
                raise RuntimeError(
                    "Left-arm trajectory action timed out; the active goal was cancelled."
                )

            active_goal = None
            if result.status != GoalStatus.STATUS_SUCCEEDED:
                last_failure = (
                    f"Left-arm trajectory did not succeed (status={result.status})."
                )
                print(f"[AUTO ZERO] {last_failure}", flush=True)
                continue

            verify_deadline = time.monotonic() + 5.0
            while time.monotonic() < verify_deadline:
                positions, received_at = zero_node.snapshot()
                feedback_fresh = (
                    received_at is not None
                    and time.monotonic() - received_at <= MAX_FEEDBACK_AGE
                    and all(joint in positions for joint in LEFT_JOINTS)
                )
                if feedback_fresh and all(
                    abs(positions[joint]) <= AUTO_ZERO_TOLERANCE
                    for joint in LEFT_JOINTS
                ):
                    print(
                        "[AUTO ZERO] SUCCESS: left-arm joints 1-7 verified "
                        f"within ±{AUTO_ZERO_TOLERANCE:.3f} rad. "
                        "No right-arm command or CAN0 connection was used.",
                        flush=True,
                    )
                    return 0
                time.sleep(0.1)

            last_failure = (
                "Left-arm measured joint positions did not settle within tolerance."
            )
            print(f"[AUTO ZERO] Attempt {attempt} did not pass: {last_failure}", flush=True)

        positions, received_at = zero_node.snapshot()
        if received_at is None or time.monotonic() - received_at > MAX_FEEDBACK_AGE:
            details = "Left-arm joint feedback is stale."
        else:
            details = ", ".join(
                f"{joint}={positions.get(joint, float('nan')):.4f} rad"
                for joint in LEFT_JOINTS
                if joint not in positions
                or abs(positions[joint]) > AUTO_ZERO_TOLERANCE
            )
        raise RuntimeError(
            f"Left-arm zero calibration failed after {MAX_ATTEMPTS} attempts. "
            f"{details or last_failure}"
        )
    finally:
        if active_goal is not None:
            try:
                active_goal.cancel_goal_async()
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(timeout_sec=2.0)
        if zero_node is not None:
            zero_node.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if spin_thread is not None:
            spin_thread.join(timeout=2.0)


def main():
    parser = argparse.ArgumentParser(
        description="OpenArmX left-arm seven-joint automatic zero calibration."
    )
    parser.add_argument(
        "--auto-zero",
        action="store_true",
        help="Wait for fresh left-arm feedback and run the zero-position trajectory.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Zero-position trajectory duration in seconds (1-30, default 5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Maximum wait for environment readiness in seconds (default 180).",
    )
    args = parser.parse_args()

    if not args.auto_zero:
        parser.error("Only --auto-zero is supported by the left-arm-only calibration tool.")
    try:
        return run_auto_zero(args.duration, args.timeout)
    except Exception as exc:
        print(f"[AUTO ZERO] FAILED: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
