#!/usr/bin/env python3
"""Aggregate the three isolated robot joint-state streams for one MoveIt model."""

from copy import deepcopy
from threading import Lock

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


ROBOT_NAMES = ("robot1", "robot2", "robot3")


def merge_joint_states(messages):
    """Merge one latest JointState per robot without changing joint identifiers."""
    if set(messages) != set(ROBOT_NAMES):
        raise ValueError("Joint states from robot1, robot2, and robot3 are required")

    velocity_available = [bool(messages[name].velocity) for name in ROBOT_NAMES]
    effort_available = [bool(messages[name].effort) for name in ROBOT_NAMES]
    if len(set(velocity_available)) != 1:
        raise ValueError("All robot streams must consistently provide velocity values")
    if len(set(effort_available)) != 1:
        raise ValueError("All robot streams must consistently provide effort values")

    merged = JointState()
    stamps = []
    seen_names = set()
    for robot_name in ROBOT_NAMES:
        message = messages[robot_name]
        count = len(message.name)
        if count == 0:
            raise ValueError(robot_name + " published an empty joint state")
        if len(message.position) != count:
            raise ValueError(robot_name + " joint names and positions do not match")
        if message.velocity and len(message.velocity) != count:
            raise ValueError(robot_name + " joint names and velocities do not match")
        if message.effort and len(message.effort) != count:
            raise ValueError(robot_name + " joint names and efforts do not match")
        duplicates = seen_names.intersection(message.name)
        if duplicates:
            raise ValueError("Duplicate joint names: " + ", ".join(sorted(duplicates)))
        seen_names.update(message.name)
        merged.name.extend(message.name)
        merged.position.extend(message.position)
        if velocity_available[0]:
            merged.velocity.extend(message.velocity)
        if effort_available[0]:
            merged.effort.extend(message.effort)
        stamps.append((message.header.stamp.sec, message.header.stamp.nanosec))

    latest_stamp = max(stamps)
    merged.header.stamp.sec = latest_stamp[0]
    merged.header.stamp.nanosec = latest_stamp[1]
    return merged


class ThreeRobotJointStateAggregator(Node):
    """Publish one complete, freshness-checked joint state for the shared model."""

    def __init__(self):
        super().__init__("three_robot_joint_state_aggregator")
        self.declare_parameter("publish_rate", 50.0)
        self.declare_parameter("stale_timeout", 0.5)
        publish_rate = float(self.get_parameter("publish_rate").value)
        self.stale_timeout = float(self.get_parameter("stale_timeout").value)
        if publish_rate <= 0.0 or self.stale_timeout <= 0.0:
            raise ValueError("publish_rate and stale_timeout must be positive")

        self._lock = Lock()
        self._latest = {}
        self._received_at = {}
        self._subscriptions = [
            self.create_subscription(
                JointState,
                "/" + robot_name + "/joint_states",
                lambda message, name=robot_name: self._receive(name, message),
                20,
            )
            for robot_name in ROBOT_NAMES
        ]
        self._publisher = self.create_publisher(JointState, "/joint_states", 20)
        self._timer = self.create_timer(1.0 / publish_rate, self._publish)
        self.get_logger().info(
            "Waiting for fresh joint states from robot1, robot2, and robot3."
        )

    def _receive(self, robot_name, message):
        with self._lock:
            self._latest[robot_name] = deepcopy(message)
            self._received_at[robot_name] = self.get_clock().now()

    def _publish(self):
        now = self.get_clock().now()
        with self._lock:
            if set(self._latest) != set(ROBOT_NAMES):
                return
            stale = [
                name for name in ROBOT_NAMES
                if (now - self._received_at[name]).nanoseconds
                > self.stale_timeout * 1e9
            ]
            if stale:
                return
            messages = deepcopy(self._latest)

        try:
            self._publisher.publish(merge_joint_states(messages))
        except ValueError as error:
            self.get_logger().error("Joint-state aggregation rejected input: " + str(error))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ThreeRobotJointStateAggregator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
