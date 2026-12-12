#!/usr/bin/env python3
"""Read-only compatibility preview for the legacy single-robot snapshot."""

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


def rotate_point(point, quaternion):
    x, y, z, w = quaternion
    px, py, pz = point
    tx = 2.0 * (y * pz - z * py)
    ty = 2.0 * (z * px - x * pz)
    tz = 2.0 * (x * py - y * px)
    return (
        px + w * tx + (y * tz - z * ty),
        py + w * ty + (z * tx - x * tz),
        pz + w * tz + (x * ty - y * tx),
    )


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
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
            values = [
                float(row[key])
                for key in ("x", "y", "z", "qx", "qy", "qz", "qw")
            ]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("CSV contains a non-finite waypoint")
            points.append((tuple(values[:3]), tuple(values[3:]), row["group_id"]))
    if not points:
        raise ValueError("CSV contains no waypoints")
    return points


class ThreeRobotCellVisualizer(Node):
    """Display the old snapshot only; the shared product state is separate."""

    def __init__(self):
        super().__init__("three_robot_legacy_preview")
        defaults = {
            "snapshot_file": "/tmp/openarmx_paint_visualization_snapshot.json",
            "base_x": 1.0,
            "base_y": 0.0,
            "base_z": 0.0,
            "base_roll": 0.0,
            "base_pitch": 0.0,
            "base_yaw": math.pi,
            "publish_period": 0.2,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.snapshot_file = Path(self.get_parameter("snapshot_file").value)
        self.base_translation = tuple(
            float(self.get_parameter(name).value)
            for name in ("base_x", "base_y", "base_z")
        )
        base_rpy = tuple(
            float(self.get_parameter(name).value)
            for name in ("base_roll", "base_pitch", "base_yaw")
        )
        if not all(math.isfinite(value) for value in self.base_translation + base_rpy):
            raise ValueError("Robot 1 compatibility transform must be finite")
        self.base_quaternion = quaternion_from_rpy(*base_rpy)
        period = float(self.get_parameter("publish_period").value)
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError("publish_period must be finite and positive")

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.cell_publisher = self.create_publisher(
            MarkerArray, "/legacy_cell_visualization", qos
        )
        self.path_publisher = self.create_publisher(
            MarkerArray, "/robot1/paint_visualization", qos
        )
        self.last_mtime_ns = None
        self.timer = self.create_timer(period, self.refresh)
        self.get_logger().info("Legacy single-robot snapshot preview is ready.")

    def _world_point(self, local):
        rotated = rotate_point(local, self.base_quaternion)
        return tuple(
            rotated[index] + self.base_translation[index]
            for index in range(3)
        )

    def _publish_product_pose(self, position, orientation):
        marker = Marker()
        marker.header.frame_id = "world"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "legacy_product_pose"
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
        marker.color.r = 0.55
        marker.color.g = 0.55
        marker.color.b = 0.55
        marker.color.a = 0.8
        self.cell_publisher.publish(MarkerArray(markers=[marker]))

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
                waypoints.color.g = 1.0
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
            self.get_logger().warning("Legacy preview skipped: " + str(error))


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
