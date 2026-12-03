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
TCP_FRAMES = {
    "left": "openarmx_left_hand_tcp",
    "right": "openarmx_right_hand_tcp",
}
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
        self.paths = {
            arm: deque(maxlen=MAX_PATH_POINTS) for arm in TCP_FRAMES
        }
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
        for arm in TCP_FRAMES:
            marker = Marker()
            marker.header.frame_id = REFERENCE_FRAME
            marker.ns = f"actual_tcp_path_{arm}"
            marker.id = 0
            marker.action = Marker.DELETE
            array.markers.append(marker)
        self.marker_publisher.publish(array)

    def _update_paths(self):
        if not self.joint_state_seen:
            return
        if time.monotonic() - self.last_joint_state_monotonic > 1.0:
            return

        changed = False
        for arm, tcp_frame in TCP_FRAMES.items():
            try:
                transform = self.tf_buffer.lookup_transform(
                    REFERENCE_FRAME,
                    tcp_frame,
                    Time(),
                    timeout=Duration(seconds=0.0),
                )
            except (tf2_ros.LookupException,
                    tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException):
                continue

            translation = transform.transform.translation
            point = (float(translation.x), float(translation.y), float(translation.z))
            path = self.paths[arm]
            if not path:
                path.append(point)
                changed = True
                continue

            previous = path[-1]
            distance = math.sqrt(
                (point[0] - previous[0]) ** 2
                + (point[1] - previous[1]) ** 2
                + (point[2] - previous[2]) ** 2
            )
            if distance >= SAMPLE_DISTANCE_METERS:
                path.append(point)
                changed = True

        if changed:
            self._publish_paths()

    def _publish_paths(self):
        array = MarkerArray()
        colors = {
            "left": (0.10, 1.00, 0.25),
            "right": (1.00, 0.55, 0.05),
        }
        stamp = self.get_clock().now().to_msg()

        for arm, points in self.paths.items():
            if len(points) < 2:
                continue

            marker = Marker()
            marker.header.frame_id = REFERENCE_FRAME
            marker.header.stamp = stamp
            marker.ns = f"actual_tcp_path_{arm}"
            marker.id = 0
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.004
            marker.color.r, marker.color.g, marker.color.b = colors[arm]
            marker.color.a = 1.0

            for x, y, z in points:
                point = Point()
                point.x, point.y, point.z = x, y, z
                marker.points.append(point)

            array.markers.append(marker)

        if array.markers:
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
