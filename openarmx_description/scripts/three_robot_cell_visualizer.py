#!/usr/bin/env python3
"""Read-only RViz bridge for the three-robot simulation cell."""

import csv
import json
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


def quaternion_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rotate_point(point, yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return (
        cosine * point[0] - sine * point[1],
        sine * point[0] + cosine * point[1],
        point[2],
    )


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        if not reader.fieldnames:
            raise ValueError("CSV header is missing")
        reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
        required = {"x", "y", "z", "qx", "qy", "qz", "qw", "group_id"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError("CSV is missing columns: " + ", ".join(sorted(missing)))
        points = []
        for row in reader:
            if not row or not row.get("x"):
                continue
            values = [float(row[key]) for key in ("x", "y", "z", "qx", "qy", "qz", "qw")]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("CSV contains a non-finite waypoint")
            points.append((tuple(values[:3]), tuple(values[3:]), row["group_id"]))
    if not points:
        raise ValueError("CSV contains no waypoints")
    return points


class ThreeRobotCellVisualizer(Node):
    """Publish world-frame previews without issuing robot commands."""

    def __init__(self):
        super().__init__("three_robot_cell_visualizer")
        self.declare_parameter("snapshot_file", "/tmp/openarmx_paint_visualization_snapshot.json")
        self.declare_parameter("placement_radius", 1.0)
        self.declare_parameter("robot_name", "robot1")
        self.declare_parameter("publish_period", 0.2)
        self.snapshot_file = Path(self.get_parameter("snapshot_file").value)
        self.radius = float(self.get_parameter("placement_radius").value)
        self.robot_name = str(self.get_parameter("robot_name").value)
        period = float(self.get_parameter("publish_period").value)
        if self.robot_name not in ("robot1", "robot2", "robot3"):
            raise ValueError("robot_name must be robot1, robot2, or robot3")
        if not math.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("placement_radius must be finite and positive")
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError("publish_period must be finite and positive")

        index = int(self.robot_name[-1]) - 1
        yaw_degrees = (0.0, 120.0, 240.0)[index]
        angle = math.radians(yaw_degrees)
        self.base_x = self.radius * math.cos(angle)
        self.base_y = self.radius * math.sin(angle)
        self.base_yaw = math.atan2(-self.base_y, -self.base_x)
        self.base_quaternion = quaternion_from_rpy(0.0, 0.0, self.base_yaw)
        self.base_frame = "openarmx_" + self.robot_name + "_body_link0"

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.cell_publisher = self.create_publisher(
            MarkerArray, "/cell_visualization", qos
        )
        self.path_publisher = self.create_publisher(
            MarkerArray, "/" + self.robot_name + "/paint_visualization", qos
        )
        self.last_mtime_ns = None
        self.timer = self.create_timer(period, self.refresh)
        self.get_logger().info(
            "Read-only world-frame visualization ready for " + self.robot_name
        )

    def _world_point(self, local):
        rotated = rotate_point(local, self.base_yaw)
        return (
            rotated[0] + self.base_x,
            rotated[1] + self.base_y,
            rotated[2],
        )

    def _publish_product_pose(self, position, orientation):
        marker = Marker()
        marker.header.frame_id = "world"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "product_pose"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
        world_orientation = quaternion_multiply(self.base_quaternion, orientation)
        (
            marker.pose.orientation.x,
            marker.pose.orientation.y,
            marker.pose.orientation.z,
            marker.pose.orientation.w,
        ) = world_orientation
        marker.scale.x = 0.12
        marker.scale.y = 0.008
        marker.scale.z = 0.008
        marker.color.r = 1.0
        marker.color.g = 0.65
        marker.color.b = 0.05
        marker.color.a = 1.0
        array = MarkerArray()
        array.markers.append(marker)
        self.cell_publisher.publish(array)

    def refresh(self):
        try:
            if not self.snapshot_file.is_file():
                return
            mtime_ns = self.snapshot_file.stat().st_mtime_ns
            if mtime_ns == self.last_mtime_ns:
                return
            snapshot = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
            if snapshot.get("frame_id") != "openarmx_body_link0":
                raise ValueError("Snapshot must use the legacy robot base frame")
            csv_path = Path(snapshot["csv_path"]).expanduser().resolve()
            if not csv_path.is_file():
                raise FileNotFoundError(str(csv_path))
            position = tuple(float(value) for value in snapshot["position"])
            rpy_degrees = tuple(float(value) for value in snapshot["rpy"])
            if len(position) != 3 or len(rpy_degrees) != 3:
                raise ValueError("Snapshot pose dimensions are invalid")
            if not all(math.isfinite(value) for value in position + rpy_degrees):
                raise ValueError("Snapshot contains non-finite pose values")
            product_orientation = quaternion_from_rpy(
                *(math.radians(value) for value in rpy_degrees)
            )
            self._publish_product_pose(
                self._world_point(position), product_orientation
            )

            points = read_csv(csv_path)
            grouped = {}
            for point, orientation, group_id in points:
                grouped.setdefault(group_id, []).append((point, orientation))

            array = MarkerArray()
            clear = Marker()
            clear.header.frame_id = "world"
            clear.header.stamp = self.get_clock().now().to_msg()
            clear.action = Marker.DELETEALL
            array.markers.append(clear)

            palette = (
                (1.0, 0.15, 0.1),
                (0.1, 0.8, 1.0),
                (0.2, 1.0, 0.25),
                (1.0, 0.7, 0.1),
                (0.8, 0.2, 1.0),
            )
            for group_index, (group_id, path) in enumerate(grouped.items()):
                color = palette[group_index % len(palette)]
                line = Marker()
                line.header.frame_id = "world"
                line.header.stamp = self.get_clock().now().to_msg()
                line.ns = "paint_path_" + str(group_id)
                line.id = group_index
                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.scale.x = 0.003
                line.color.r, line.color.g, line.color.b = color
                line.color.a = 1.0

                waypoints = Marker()
                waypoints.header = line.header
                waypoints.ns = "paint_waypoints_" + str(group_id)
                waypoints.id = group_index
                waypoints.type = Marker.SPHERE_LIST
                waypoints.action = Marker.ADD
                waypoints.scale.x = waypoints.scale.y = waypoints.scale.z = 0.008
                waypoints.color.r = 0.0
                waypoints.color.g = 1.0
                waypoints.color.b = 0.0
                waypoints.color.a = 1.0

                for local_position, local_orientation in path:
                    world_position = self._world_point(local_position)
                    point_message = Point()
                    point_message.x, point_message.y, point_message.z = world_position
                    line.points.append(point_message)
                    waypoints.points.append(point_message)

                array.markers.extend((line, waypoints))
            self.path_publisher.publish(array)
            self.last_mtime_ns = mtime_ns
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self.get_logger().warning("Visualization snapshot skipped: " + str(error))


def main():
    rclpy.init()
    node = None
    try:
        node = ThreeRobotCellVisualizer()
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
