#!/usr/bin/env python3
"""Publish a low-priority, read-only TCP path from timestamped robot state."""

from collections import deque
import json
import math
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import Point, TwistStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker, MarkerArray


REFERENCE_FRAME = "openarmx_robot2_body_link0"
TCP_FRAME = "openarmx_robot2_left_hand_tcp"
PATH_NAMESPACE = "actual_tcp_path_robot2_left"
PATH_TOPIC = "/robot2/actual_tcp_path"
SAMPLE_DISTANCE_METERS = 0.0005
MAX_PATH_POINTS = 20000
SAMPLE_PERIOD_SECONDS = 0.025  # 40 Hz, matching the robot control cycle
PUBLISH_PERIOD_SECONDS = 0.2
SPEED_TOPIC = "/robot2/actual_tcp_speed"
TWIST_TOPIC = "/robot2/actual_tcp_twist"


class ActualTcpPathVisualizer(Node):
    """Read-only observer; never publishes robot commands or calls control services."""

    def __init__(self):
        super().__init__("robot2_actual_tcp_path_visualizer")
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer, self, spin_thread=False
        )

        self.pending_stamp = None
        self.pending_sequence = 0
        self.last_processed_sequence = 0
        self.path = deque(maxlen=MAX_PATH_POINTS)
        self.path_dirty = False
        self.last_publish_monotonic = 0.0
        self.show_trajectories = False
        self.previous_speed_point = None
        self.previous_speed_time = None

        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        joint_state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, PATH_TOPIC, marker_qos
        )
        # Telemetry-only outputs; this node never publishes motion commands.
        self.speed_publisher = self.create_publisher(Float32, SPEED_TOPIC, 1)
        self.twist_publisher = self.create_publisher(TwistStamped, TWIST_TOPIC, 1)
        self.create_subscription(
            JointState,
            "/robot2/joint_states",
            self._joint_state_callback,
            joint_state_qos,
        )
        self.create_subscription(
            String,
            "/robot2/monitor_status",
            self._monitor_status_callback,
            10,
        )

        # The joint-state callback only stores a timestamp. TCP speed/path sampling
        # runs on this observer's own 40 Hz timer; RViz path publishing remains
        # independently rate-limited to 5 Hz.
        self.timer = self.create_timer(
            SAMPLE_PERIOD_SECONDS, self._process_latest_state
        )
        self._clear_previous_markers()
        self.get_logger().info(
            "Read-only TCP path observer ready; waiting for /joint_states and TF."
        )

    def _monitor_status_callback(self, message):
        """Start a fresh trace when the painting executor begins recording."""
        try:
            event = json.loads(message.data).get("event")
        except (TypeError, ValueError, AttributeError):
            return

        if event != "RECORD_START":
            return

        self.path.clear()
        self.path_dirty = False
        self.pending_stamp = None
        self.previous_speed_point = None
        self.previous_speed_time = None
        self.last_processed_sequence = self.pending_sequence
        self._clear_previous_markers()
        self.get_logger().info(
            "New recording cycle detected; previous actual TCP path cleared."
        )

    def _joint_state_callback(self, message):
        stamp = message.header.stamp
        self.pending_sequence += 1
        if stamp.sec == 0 and stamp.nanosec == 0:
            # Some drivers leave the stamp unset; use the latest TF in that case.
            self.pending_stamp = Time(clock_type=self.get_clock().clock_type)
        else:
            self.pending_stamp = Time.from_msg(
                stamp, clock_type=self.get_clock().clock_type
            )

    def _clear_previous_markers(self):
        array = MarkerArray()
        for namespace in (PATH_NAMESPACE, "actual_tcp_path_right"):
            marker = Marker()
            marker.header.frame_id = REFERENCE_FRAME
            marker.ns = namespace
            marker.id = 0
            marker.action = Marker.DELETE
            array.markers.append(marker)
        self.marker_publisher.publish(array)

    def _process_latest_state(self):
        visible = self._read_trajectory_visibility()
        if visible != self.show_trajectories:
            self.show_trajectories = visible
            self._publish_path()
        now = time.monotonic()
        if (
            self.pending_stamp is not None
            and self.pending_sequence != self.last_processed_sequence
        ):
            try:
                transform = self.tf_buffer.lookup_transform(
                    REFERENCE_FRAME,
                    TCP_FRAME,
                    self.pending_stamp,
                    timeout=Duration(seconds=0.0),
                )
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ):
                # Retry on the next observer tick; never wait or block.
                transform = None

            if transform is not None:
                translation = transform.transform.translation
                point = (
                    float(translation.x),
                    float(translation.y),
                    float(translation.z),
                )
                self._publish_tcp_speed(point)
                self._append_if_moved(point)
                self.last_processed_sequence = self.pending_sequence

        if (
            self.path_dirty
            and len(self.path) >= 2
            and now - self.last_publish_monotonic >= PUBLISH_PERIOD_SECONDS
        ):
            self._publish_path()
            self.last_publish_monotonic = now
            self.path_dirty = False

    def _publish_tcp_speed(self, point):
        """Publish measured TCP translational velocity; observer-only telemetry."""
        now = time.monotonic()
        linear = (0.0, 0.0, 0.0)
        speed = 0.0
        if self.previous_speed_point is not None and self.previous_speed_time is not None:
            dt = now - self.previous_speed_time
            if dt > 1e-4:
                linear = tuple(
                    (point[index] - self.previous_speed_point[index]) / dt
                    for index in range(3)
                )
                speed = math.sqrt(sum(component * component for component in linear))

        self.previous_speed_point = point
        self.previous_speed_time = now
        twist = TwistStamped()
        twist.header.stamp = self.get_clock().now().to_msg()
        twist.header.frame_id = REFERENCE_FRAME
        twist.twist.linear.x = linear[0]
        twist.twist.linear.y = linear[1]
        twist.twist.linear.z = linear[2]
        self.twist_publisher.publish(twist)
        speed_message = Float32()
        speed_message.data = speed * 1000.0
        self.speed_publisher.publish(speed_message)

    def _append_if_moved(self, point):
        if not self.path:
            self.path.append(point)
            self.path_dirty = True
            return

        previous = self.path[-1]
        distance = math.sqrt(
            (point[0] - previous[0]) ** 2
            + (point[1] - previous[1]) ** 2
            + (point[2] - previous[2]) ** 2
        )
        if distance >= SAMPLE_DISTANCE_METERS:
            self.path.append(point)
            self.path_dirty = True

    def _read_trajectory_visibility(self):
        try:
            with open("/tmp/openarmx_tcp_trajectory_visibility", "r", encoding="utf-8") as stream:
                return stream.read().strip() == "1"
        except OSError:
            return False

    def _publish_path(self):
        marker = Marker()
        marker.header.frame_id = REFERENCE_FRAME
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = PATH_NAMESPACE
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD if self.show_trajectories else Marker.DELETE
        marker.scale.x = 0.0025
        marker.color.r = 0.35
        marker.color.g = 0.85
        marker.color.b = 1.00
        marker.color.a = 1.0

        for x, y, z in (self.path if self.show_trajectories else ()):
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
