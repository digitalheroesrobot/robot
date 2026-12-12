#!/usr/bin/env python3
import argparse
import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MotionPlanRequest,
)
from sensor_msgs.msg import JointState


class BackHome(Node):

    JOINT_STATE_TIMEOUT = 10.0
    JOINT_STATE_MAX_AGE = 1.0
    ACTION_SERVER_TIMEOUT = 20.0
    GOAL_RESPONSE_TIMEOUT = 15.0
    EXECUTION_RESULT_TIMEOUT = 60.0
    MAX_PLANNING_ATTEMPTS = 3
    RETRYABLE_MOVEIT_ERRORS = {
        -1,   # PLANNING_FAILED
        -10,  # START_STATE_IN_COLLISION
    }

    def __init__(self, arm, duration):
        super().__init__("backhome2")

        self.arm = arm
        self.duration = duration

        self.group_name = f"{arm}_arm"
        self.action_client = ActionClient(
            self,
            MoveGroup,
            "/robot2/robot2/move_action"
        )

        self.joint_names = [
            f"openarmx_{arm}_joint{i}"
            for i in range(1, 8)
        ]

        self.current_state = None
        self.current_state_received_at = None
        self.joint_state_sequence = 0
        self.joint_sub = self.create_subscription(
            JointState,
            "/robot2/joint_states",
            self.joint_state_callback,
            10
        )

    def joint_state_callback(self, msg):
        self.current_state = msg
        self.current_state_received_at = time.monotonic()
        self.joint_state_sequence += 1

    def wait_for_joint_state(self, timeout=None):
        timeout = (
            self.JOINT_STATE_TIMEOUT if timeout is None else timeout
        )
        deadline = time.monotonic() + timeout

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)

            msg = self.current_state
            received_at = self.current_state_received_at
            if msg is None or received_at is None:
                continue
            if time.monotonic() - received_at > self.JOINT_STATE_MAX_AGE:
                continue

            positions = dict(zip(msg.name, msg.position))
            if not all(name in positions for name in self.joint_names):
                continue
            if not all(
                math.isfinite(float(positions[name]))
                for name in self.joint_names
            ):
                continue

            return True

        return False

    def verify_home_position(self, timeout=12.0, tolerance=0.03, stable_samples=3):
        """Require fresh post-motion feedback to confirm all seven joints are home."""
        baseline_sequence = self.joint_state_sequence
        deadline = time.monotonic() + timeout
        consecutive_samples = 0
        latest_errors = {}
        last_checked_sequence = baseline_sequence

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            msg = self.current_state
            received_at = self.current_state_received_at
            if (
                msg is None
                or received_at is None
                or self.joint_state_sequence <= last_checked_sequence
                or time.monotonic() - received_at > self.JOINT_STATE_MAX_AGE
            ):
                consecutive_samples = 0
                continue

            last_checked_sequence = self.joint_state_sequence
            positions = dict(zip(msg.name, msg.position))
            if not all(name in positions for name in self.joint_names):
                consecutive_samples = 0
                continue
            if not all(
                math.isfinite(float(positions[name]))
                for name in self.joint_names
            ):
                consecutive_samples = 0
                continue

            latest_errors = {
                name: float(positions[name]) for name in self.joint_names
            }
            if all(abs(value) <= tolerance for value in latest_errors.values()):
                consecutive_samples += 1
                if consecutive_samples >= stable_samples:
                    self.get_logger().info(
                        "HOME VERIFIED: fresh feedback for all seven joints "
                        f"remained within +/-{tolerance:.3f} rad."
                    )
                    return True
            else:
                consecutive_samples = 0

        details = ", ".join(
            f"{name}={value:.4f} rad"
            for name, value in latest_errors.items()
            if abs(value) > tolerance
        )
        if not latest_errors:
            details = "no fresh post-motion feedback for all seven joints"
        self.get_logger().error(
            "Home motion was not verified from measured joint feedback: "
            + details
        )
        return False

    def _build_goal(self):
        goal = MoveGroup.Goal()
        request = MotionPlanRequest()

        request.group_name = self.group_name
        request.num_planning_attempts = 10
        request.allowed_planning_time = 5.0
        request.max_velocity_scaling_factor = 0.1
        request.max_acceleration_scaling_factor = 0.1

        # Ask MoveIt to use the latest monitored robot state at planning time.
        request.start_state.is_diff = True

        constraints = Constraints()
        for joint_name in self.joint_names:
            joint_goal = JointConstraint()
            joint_goal.joint_name = joint_name
            joint_goal.position = 0.0
            joint_goal.tolerance_above = 0.01
            joint_goal.tolerance_below = 0.01
            joint_goal.weight = 1.0
            constraints.joint_constraints.append(joint_goal)

        request.goal_constraints.append(constraints)
        goal.request = request
        return goal

    def _wait_for_future(self, future, timeout):
        rclpy.spin_until_future_complete(
            self, future, timeout_sec=timeout
        )
        return future.done()

    def move_home(self):
        self.get_logger().info(
            f"Selected arm: {self.arm}"
        )
        self.get_logger().info(
            f"Requested duration: {self.duration:.2f} sec"
        )

        self.get_logger().info(
            "Waiting for fresh feedback from all seven arm joints..."
        )
        if not self.wait_for_joint_state():
            self.get_logger().error(
                "Home motion cancelled: fresh feedback for all seven "
                "joints was not received within the timeout."
            )
            return False

        self.get_logger().info(
            "Waiting for MoveIt /robot2/robot2/move_action server..."
        )
        if not self.action_client.wait_for_server(
            timeout_sec=self.ACTION_SERVER_TIMEOUT
        ):
            self.get_logger().error(
                "Home motion cancelled: MoveIt /robot2/robot2/move_action server "
                "was not available within the timeout."
            )
            return False

        for attempt in range(1, self.MAX_PLANNING_ATTEMPTS + 1):
            # Refresh the measured state before every planning attempt.
            if not self.wait_for_joint_state():
                self.get_logger().error(
                    "Home motion cancelled: fresh joint feedback was lost "
                    "before planning."
                )
                return False

            goal = self._build_goal()
            self.get_logger().info(
                f"Planning {self.group_name} -> home "
                f"(attempt {attempt}/{self.MAX_PLANNING_ATTEMPTS})..."
            )

            send_future = self.action_client.send_goal_async(goal)
            if not self._wait_for_future(
                send_future, self.GOAL_RESPONSE_TIMEOUT
            ):
                self.get_logger().error(
                    "Timed out waiting for MoveIt to accept or reject "
                    "the home goal. No further goal will be sent."
                )
                return False

            try:
                goal_handle = send_future.result()
            except Exception as exc:
                self.get_logger().error(
                    f"MoveIt goal response failed: {exc}"
                )
                return False

            if goal_handle is None or not goal_handle.accepted:
                self.get_logger().error(
                    "MoveIt rejected the home goal."
                )
                return False

            self.get_logger().info(
                "Home goal accepted. Waiting for execution result..."
            )
            result_future = goal_handle.get_result_async()

            if not self._wait_for_future(
                result_future, self.EXECUTION_RESULT_TIMEOUT
            ):
                self.get_logger().error(
                    "Timed out waiting for the home motion result. "
                    "Requesting cancellation; check the robot state "
                    "before issuing another motion command."
                )
                cancel_future = goal_handle.cancel_goal_async()
                self._wait_for_future(cancel_future, 3.0)
                return False

            try:
                wrapped_result = result_future.result()
                result = wrapped_result.result if wrapped_result else None
            except Exception as exc:
                self.get_logger().error(
                    f"Could not read MoveIt execution result: {exc}"
                )
                return False

            if result is None:
                self.get_logger().error(
                    "MoveIt returned an empty execution result."
                )
                return False

            error_code = result.error_code.val
            if error_code == 1:
                self.get_logger().info(
                    "MoveIt reported successful home execution. "
                    "Verifying measured joint positions..."
                )
                return self.verify_home_position()

            self.get_logger().error(
                f"MoveIt failed with error code: {error_code}"
            )

            if (
                error_code not in self.RETRYABLE_MOVEIT_ERRORS
                or attempt >= self.MAX_PLANNING_ATTEMPTS
            ):
                return False

            self.get_logger().warning(
                "A transient planning error occurred. Refreshing joint "
                "feedback and retrying once the robot state is current."
            )
            deadline = time.monotonic() + 0.5
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)

        return False


def main():
    parser = argparse.ArgumentParser(
        description="Move selected OpenArmX arm to Home."
    )

    parser.add_argument(
        "--arm",
        choices=["left"],
        required=True
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=5.0
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be greater than zero")

    rclpy.init()
    node = BackHome(
        arm=args.arm,
        duration=args.duration
    )

    try:
        success = node.move_home()
        return 0 if success else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
