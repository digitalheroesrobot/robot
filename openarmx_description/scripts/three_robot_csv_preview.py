#!/usr/bin/env python3
"""Publish a read-only world-frame preview of one assigned robot CSV."""

import argparse
import csv
import math
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from visualization_msgs.msg import Marker, MarkerArray


PALETTE = {
    1: (0.15, 0.85, 1.0),
    2: (0.25, 1.0, 0.45),
    3: (1.0, 0.65, 0.15),
}


def rotate(rotation, point):
    x, y, z = point
    qx, qy, qz, qw = rotation
    tx = 2.0 * (qy * z - qz * y)
    ty = 2.0 * (qz * x - qx * z)
    tz = 2.0 * (qx * y - qy * x)
    return (
        x + qw * tx + qy * tz - qz * ty,
        y + qw * ty + qz * tx - qx * tz,
        z + qw * tz + qx * ty - qy * tx,
    )


class CsvPreview(Node):
    def __init__(self, robot_id, csv_path):
        super().__init__(f"robot{robot_id}_csv_preview")
        self.robot_id = robot_id
        self.csv_path = csv_path
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(
            MarkerArray, f"/robot{robot_id}/paint_visualization", qos
        )
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self, spin_thread=False)
        self.markers = self._build_markers()
        self._first_publish = True
        self.timer = self.create_timer(1.0, self._publish)
        self._publish()
        self.get_logger().info(
            f"Robot {robot_id} CSV preview ready: {csv_path}."
        )

    def _build_markers(self):
        rows = []
        with self.csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {
                "t", "x", "y", "z", "qx", "qy", "qz", "qw",
                "group_id", "product_x", "robot_id",
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("CSV is missing required trajectory columns.")
            for row_number, row in enumerate(reader, start=2):
                if str(row["robot_id"]).strip() != str(self.robot_id):
                    raise ValueError(f"CSV row {row_number} has a mismatched robot_id.")
                values = {
                    key: float(row[key])
                    for key in ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "product_x")
                }
                if not all(math.isfinite(value) for value in values.values()):
                    raise ValueError(f"CSV row {row_number} contains non-finite values.")
                group_id = str(row["group_id"]).strip()
                if not group_id:
                    raise ValueError(f"CSV row {row_number} has an empty group_id.")
                rows.append((values, group_id))
        if len(rows) < 2:
            raise ValueError("CSV preview requires at least two waypoints.")

        # CSV x/y/z values are already expressed in this robot's base frame.
        # Publish them unchanged; do not query TF or apply world/product offsets.
        base_frame = f"openarmx_robot{self.robot_id}_body_link0"
        grouped = []
        current_group = None
        current_points = []
        for values, group_id in rows:
            point = Point()
            point.x = values["x"]
            point.y = values["y"]
            point.z = values["z"]
            if group_id != current_group:
                if current_points:
                    grouped.append((current_group, current_points))
                current_group = group_id
                current_points = []
            current_points.append(point)
        if current_points:
            grouped.append((current_group, current_points))

        markers = []
        color = PALETTE[self.robot_id]
        clear = Marker()
        clear.header.frame_id = base_frame
        clear.action = Marker.DELETEALL
        markers.append(clear)

        for group_index, (group_id, points) in enumerate(grouped):
            line = Marker()
            line.header.frame_id = base_frame
            line.ns = f"robot{self.robot_id}_assigned_csv_path"
            line.id = group_index
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.006
            line.color.r, line.color.g, line.color.b = color
            line.color.a = 1.0
            line.points = points
            markers.append(line)

            waypoints = Marker()
            waypoints.header.frame_id = base_frame
            waypoints.ns = f"robot{self.robot_id}_assigned_csv_waypoints"
            waypoints.id = group_index
            waypoints.type = Marker.SPHERE_LIST
            waypoints.action = Marker.ADD
            waypoints.pose.orientation.w = 1.0
            waypoints.scale.x = 0.014
            waypoints.scale.y = 0.014
            waypoints.scale.z = 0.014
            waypoints.color.r = 1.0
            waypoints.color.g = 0.85
            waypoints.color.b = 0.15
            waypoints.color.a = 1.0
            waypoints.points = points
            markers.append(waypoints)

        return markers

    def _publish(self):
        stamp = self.get_clock().now().to_msg()
        for marker in self.markers:
            marker.header.stamp = stamp
        markers = list(self.markers)
        if self._first_publish:
            delete = Marker()
            delete.header.frame_id = "world"
            delete.header.stamp = stamp
            delete.action = Marker.DELETEALL
            markers.insert(0, delete)
            self._first_publish = False
        self.publisher.publish(MarkerArray(markers=markers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-id", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()
    rclpy.init()
    node = None
    try:
        from pathlib import Path
        csv_path = Path(args.csv).expanduser().resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
        node = CsvPreview(args.robot_id, csv_path)
        rclpy.spin(node)
    except (KeyboardInterrupt, OSError, ValueError, RuntimeError) as error:
        if not isinstance(error, KeyboardInterrupt):
            print("CSV preview error: " + str(error), flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
