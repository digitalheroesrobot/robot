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

        base_frame = f"openarmx_robot{self.robot_id}_body_link0"
        deadline = time.monotonic() + 20.0
        transform = None
        while rclpy.ok() and transform is None:
            try:
                transform = self.buffer.lookup_transform(
                    "world", base_frame, Time(),
                    timeout=Duration(seconds=0.0),
                )
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Timed out waiting for TF world -> {base_frame}.")
                rclpy.spin_once(self, timeout_sec=0.05)
        if transform is None:
            raise RuntimeError("ROS stopped before the robot base transform became available.")

        tr = transform.transform.translation
        rot = transform.transform.rotation
        rotation = (rot.x, rot.y, rot.z, rot.w)
        first_product_x = rows[0][0]["product_x"]
        product_local = (first_product_x, 0.0, 0.0)
        product_rotated = rotate(rotation, product_local)
        product_world = (
            float(tr.x) + product_rotated[0],
            float(tr.y) + product_rotated[1],
            float(tr.z) + product_rotated[2],
        )
        self.get_logger().info(
            "CSV_ASSIGNMENT_FIRST_PRODUCT_POSITION_WORLD "
            f"robot={self.robot_id} file={self.csv_path.name} "
            f"robot_frame_x={first_product_x:.6f} m "
            f"world_x={product_world[0]:.6f} m "
            f"world_y={product_world[1]:.6f} m "
            f"world_z={product_world[2]:.6f} m"
        )
        grouped = []
        current_group = None
        current_points = []
        current_product_x_values = []
        first_point = None
        for values, group_id in rows:
            if group_id != current_group:
                if current_points:
                    grouped.append((
                        current_group, min(current_product_x_values),
                        max(current_product_x_values), first_point, current_points,
                    ))
                current_group = group_id
                current_points = []
                current_product_x_values = []
                first_point = None
            current_product_x_values.append(values["product_x"])
            local = (values["x"], values["y"], values["z"])
            rotated = rotate(rotation, local)
            product_offset_x = values["product_x"] - first_product_x
            point = Point()
            point.x = float(tr.x) + rotated[0] + product_offset_x
            point.y = float(tr.y) + rotated[1]
            point.z = float(tr.z) + rotated[2]
            current_points.append(point)
            if first_point is None:
                first_point = point
        if current_points:
            grouped.append((
                current_group, min(current_product_x_values),
                max(current_product_x_values), first_point, current_points,
            ))

        markers = []
        color = PALETTE[self.robot_id]

        product_marker = Marker()
        product_marker.header.frame_id = "world"
        product_marker.ns = f"robot{self.robot_id}_csv_product_position"
        product_marker.id = 10000
        product_marker.type = Marker.SPHERE
        product_marker.action = Marker.ADD
        product_marker.pose.position.x = product_world[0]
        product_marker.pose.position.y = product_world[1]
        product_marker.pose.position.z = product_world[2]
        product_marker.pose.orientation.w = 1.0
        product_marker.scale.x = 0.045
        product_marker.scale.y = 0.045
        product_marker.scale.z = 0.045
        product_marker.color.r = 1.0
        product_marker.color.g = 0.15
        product_marker.color.b = 0.15
        product_marker.color.a = 1.0
        markers.append(product_marker)

        product_label = Marker()
        product_label.header.frame_id = "world"
        product_label.ns = f"robot{self.robot_id}_csv_product_position"
        product_label.id = 10001
        product_label.type = Marker.TEXT_VIEW_FACING
        product_label.action = Marker.ADD
        product_label.pose.position.x = product_world[0]
        product_label.pose.position.y = product_world[1]
        product_label.pose.position.z = product_world[2] + 0.075
        product_label.pose.orientation.w = 1.0
        product_label.scale.z = 0.055
        product_label.color.r = 1.0
        product_label.color.g = 1.0
        product_label.color.b = 1.0
        product_label.color.a = 1.0
        product_label.text = (
            f"R{self.robot_id} PRODUCT\\n"
            f"X={product_world[0]:.3f} Y={product_world[1]:.3f} Z={product_world[2]:.3f} m"
        )
        markers.append(product_label)
        for index, (group_id, product_x_min, product_x_max, anchor, points) in enumerate(grouped):
            line = Marker()
            line.header.frame_id = "world"
            line.ns = f"robot{self.robot_id}_assigned_csv"
            line.id = index * 2
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.006
            line.color.r, line.color.g, line.color.b = color
            line.color.a = 1.0
            line.points = points
            markers.append(line)

        delete = Marker()
        delete.header.frame_id = "world"
        delete.action = Marker.DELETEALL
        return [delete] + markers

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
