#!/usr/bin/env python3
"""Read-only executed TCP trails for three namespaced simulated robots."""

import math
from collections import deque

import rclpy
import tf2_ros
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray


ROBOTS = ("robot1", "robot2", "robot3")
MAX_POINTS = 20000
MIN_SAMPLE_DISTANCE = 0.0005


class ThreeRobotTcpTrailVisualizer(Node):
    """Observe TF only; this node never publishes motion commands."""

    def __init__(self):
        super().__init__("three_robot_tcp_trail_visualizer")
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(
            self.buffer, self, spin_thread=False
        )
        self.paths = {name: deque(maxlen=MAX_POINTS) for name in ROBOTS}
        self.last_stamp = {name: None for name in ROBOTS}
        self.trail_publishers = {}
        self.trail_subscriptions = []
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name in ROBOTS:
            self.trail_publishers[name] = self.create_publisher(
                MarkerArray, "/" + name + "/actual_tcp_path", 1
            )
            self.trail_subscriptions.append(
                self.create_subscription(
                    JointState,
                    "/" + name + "/joint_states",
                    lambda message, robot=name: self._joint_state(robot, message),
                    qos,
                )
            )
        self.create_timer(0.2, self._publish_all)
        self.get_logger().info("Three-robot read-only TCP trail observer ready.")

    def _joint_state(self, robot, message):
        stamp = message.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            query_time = Time(clock_type=self.get_clock().clock_type)
            stamp_key = None
        else:
            query_time = Time.from_msg(stamp)
            stamp_key = (stamp.sec, stamp.nanosec)
        if stamp_key is not None and stamp_key == self.last_stamp[robot]:
            return
        tcp_frame = "openarmx_" + robot + "_left_hand_tcp"
        try:
            transform = self.buffer.lookup_transform(
                "world", tcp_frame, query_time,
                timeout=Duration(seconds=0.0),
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return
        translation = transform.transform.translation
        point = (float(translation.x), float(translation.y), float(translation.z))
        if not all(math.isfinite(value) for value in point):
            return
        path = self.paths[robot]
        if not path or math.dist(path[-1], point) >= MIN_SAMPLE_DISTANCE:
            path.append(point)
        self.last_stamp[robot] = stamp_key

    def _publish_all(self):
        for robot in ROBOTS:
            path = self.paths[robot]
            if len(path) < 2:
                continue
            marker = Marker()
            marker.header.frame_id = "world"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "actual_tcp_trail"
            marker.id = 0
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.003
            marker.color.a = 1.0
            if robot == "robot1":
                marker.color.r, marker.color.g, marker.color.b = (0.2, 0.85, 1.0)
            elif robot == "robot2":
                marker.color.r, marker.color.g, marker.color.b = (1.0, 0.55, 0.1)
            else:
                marker.color.r, marker.color.g, marker.color.b = (0.3, 1.0, 0.35)
            for x, y, z in path:
                point = Point()
                point.x, point.y, point.z = x, y, z
                marker.points.append(point)
            array = MarkerArray()
            array.markers.append(marker)
            self.trail_publishers[robot].publish(array)


def main():
    rclpy.init()
    node = None
    try:
        node = ThreeRobotTcpTrailVisualizer()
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
