#!/usr/bin/env python3
"""Publish measured TCP paths from live robot-state TF transforms."""

from collections import deque
import math
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray


REFERENCE_FRAME = "world"
TCP_FRAME = "openarmx_left_hand_tcp"
PATH_NAMESPACE = "actual_tcp_path_left"
PATH_TOPIC = "/actual_tcp_path"
SAMPLE_DISTANCE_METERS = 0.0005
MAX_PATH_POINTS = 20000
PUBLISH_PERIOD_SECONDS = 0.05


class ActualTcpPathVisualizer(Node):
    def __init__(self):
        super().__init__("actual_tcp_path_visualizer")
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer, self, spin_thread=False
        )
        self.joint_state_seen = False
        self.last_joint_state_monotonic = 0.0
        self.path = deque(maxlen=MAX_PATH_POINTS)
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, PATH_TOPIC, qos
        )
        self.create_subscription(
            JointState,
            "/joint_states",
            self._joint_state_callback,
            qos_profile_sensor_data,
        )
        self.timer = self.create_timer(
            PUBLISH_PERIOD_SECONDS, self._update_paths
        )
        self._clear_previous_markers()
        self.get_logger().info(
            "Actual TCP path tracker ready; waiting for /joint_states and TF."
        )

    def _joint_state_callback(self, _message):
        self.joint_state_seen = True
        self.last_joint_state_monotonic = time.monotonic()

    def _clear_previous_markers(self):
        array = MarkerArray()
        # Clear the left path and remove any legacy right-arm marker.
        for namespace in (PATH_NAMESPACE, "actual_tcp_path_right"):
            marker = Marker()
            marker.header.frame_id = REFERENCE_FRAME
            marker.ns = namespace
            marker.id = 0
            marker.action = Marker.DELETE
            array.markers.append(marker)
        self.marker_publisher.publish(array)

    def _update_paths(self):
        if not self.joint_state_seen:
            return
        if time.monotonic() - self.last_joint_state_monotonic > 1.0:
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                REFERENCE_FRAME,
                TCP_FRAME,
                Time(),
                timeout=Duration(seconds=0.0),
            )
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return

        translation = transform.transform.translation
        point = (
            float(translation.x),
            float(translation.y),
            float(translation.z),
        )
        if not self.path:
            self.path.append(point)
            self._publish_path()
            return

        previous = self.path[-1]
        distance = math.sqrt(
            (point[0] - previous[0]) ** 2
            + (point[1] - previous[1]) ** 2
            + (point[2] - previous[2]) ** 2
        )
        if distance >= SAMPLE_DISTANCE_METERS:
            self.path.append(point)
            self._publish_path()
        if changed:
            self._publish_paths()

    def _publish_path(self):
        if len(self.path) < 2:
            return

        marker = Marker()
        marker.header.frame_id = REFERENCE_FRAME
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = PATH_NAMESPACE
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.004
        marker.color.r = 0.10
        marker.color.g = 1.00
        marker.color.b = 0.25
        marker.color.a = 1.0

        for x, y, z in self.path:
            point = Point()
            point.x, point.y, point.z = x, y, z
            marker.points.append(point)

        array = MarkerArray()
        array.markers.append(marker)
        self.marker_publisher.publish(array)


def main():
    rclpy.init()
    node = None
    try:
        node = ActualTcpPathVisualizer()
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
