#!/usr/bin/env python3
"""Aggregate the three isolated simulation joint-state streams for MoveIt."""

from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


class ThreeRobotJointStateAggregator(Node):
    """Publish one coherent joint-state message for the combined MoveIt model."""

    ROBOTS = ("robot1", "robot2", "robot3")

    def __init__(self):
        super().__init__("three_robot_joint_state_aggregator")
        self._latest = {}
        self._subscriptions = []
        for robot in self.ROBOTS:
            topic = f"/{robot}/joint_states"
            self._subscriptions.append(
                self.create_subscription(
                    JointState,
                    topic,
                    lambda message, name=robot: self._on_joint_state(name, message),
                    qos_profile_sensor_data,
                )
            )
        self._publisher = self.create_publisher(
            JointState, "/joint_states", qos_profile_sensor_data
        )
        self._timer = self.create_timer(0.02, self._publish)
        self.get_logger().info(
            "Waiting for joint states from robot1, robot2, and robot3."
        )

    def _on_joint_state(self, robot, message):
        if not message.name:
            return
        self._latest[robot] = deepcopy(message)

    def _publish(self):
        if any(robot not in self._latest for robot in self.ROBOTS):
            return
        output = JointState()
        output.header.stamp = self.get_clock().now().to_msg()
        for robot in self.ROBOTS:
            message = self._latest[robot]
            output.name.extend(message.name)
            output.position.extend(message.position)
            if len(message.velocity) == len(message.name):
                output.velocity.extend(message.velocity)
            if len(message.effort) == len(message.name):
                output.effort.extend(message.effort)
        if len(output.name) != len(set(output.name)):
            self.get_logger().error(
                "Duplicate joint names detected in the aggregated robot states."
            )
            return
        self._publisher.publish(output)


def main():
    rclpy.init()
    node = ThreeRobotJointStateAggregator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
