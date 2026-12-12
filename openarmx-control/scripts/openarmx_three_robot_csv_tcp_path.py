#!/usr/bin/env python3
"""Independent three-robot CSV execution using the existing TCP controller."""

import argparse
import csv
import importlib.util
import math
import os
import sys
import time
import traceback
from pathlib import Path

import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time


WORKSPACE = Path.home() / "openarmx_ws"
ORIGINAL_SCRIPT = (
    WORKSPACE / "openarmx-control" / "scripts" / "openarmx_csv_tcp_path.py"
)
ROBOT_CONFIG = {
    "1": {
        "base_frame": "openarmx_robot1_body_link0",
        "tcp_link": "openarmx_robot1_left_hand_tcp",
        "group_name": "robot1_left_arm",
        "joint_prefix": "openarmx_robot1_left_joint",
    },
    "2": {
        "base_frame": "openarmx_robot2_body_link0",
        "tcp_link": "openarmx_robot2_left_hand_tcp",
        "group_name": "robot2_left_arm",
        "joint_prefix": "openarmx_robot2_left_joint",
    },
    "3": {
        "base_frame": "openarmx_robot3_body_link0",
        "tcp_link": "openarmx_robot3_left_hand_tcp",
        "group_name": "robot3_left_arm",
        "joint_prefix": "openarmx_robot3_left_joint",
    },
}


def load_original_controller():
    if not ORIGINAL_SCRIPT.is_file():
        raise FileNotFoundError(
            "The preserved original CSV controller was not found: "
            + str(ORIGINAL_SCRIPT)
        )
    spec = importlib.util.spec_from_file_location(
        "openarmx_original_csv_tcp_path", ORIGINAL_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the original CSV controller module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OpenArmXCSVCircle


OriginalController = load_original_controller()


class IndependentRobotCSVController(OriginalController):
    """Apply a robot-specific frame/group to the preserved controller."""

    def __init__(self, options):
        self.robot_id = str(options.robot_id)
        self.robot_config = ROBOT_CONFIG[self.robot_id]
        self.mode = options.mode
        self.trigger_tolerance = float(options.trigger_tolerance)
        self.product_x_local = self._validate_robot_csv(options.csv_file, self.robot_id)

        super().__init__(
            csv_file=options.csv_file,
            velocity_scale=options.velocity_scale,
            acceleration_scale=options.acceleration_scale,
            verify_position_tolerance_mm=options.verify_position_tolerance_mm,
            verify_orientation_tolerance_degrees=options.verify_orientation_tolerance_deg,
            executed_csv_file=options.executed_csv,
        )

        self.base_frame = self.robot_config["base_frame"]
        self.tcp_link = self.robot_config["tcp_link"]
        self.group_name = self.robot_config["group_name"]
        self.expected_joint_names = [
            self.robot_config["joint_prefix"] + str(index)
            for index in range(1, 8)
        ]
        self.preview_publisher = self.create_publisher(
            MarkerArray, f"/robot{self.robot_id}/paint_visualization", 10
        )
        self._publish_csv_preview()
        self._product_pose = None
        self._product_pose_received_at = None
        self._product_pose_sub = self.create_subscription(
            PoseStamped,
            "/cell/product/pose",
            self._product_pose_callback,
            10,
        )
        self.get_logger().info(
            f"Robot {self.robot_id} selected; "
            f"group={self.group_name}, base={self.base_frame}, "
            f"TCP={self.tcp_link}, mode={self.mode}."
        )

    @staticmethod
    def _validate_robot_csv(csv_file, expected_robot_id):
        path = Path(csv_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError("Assigned CSV file does not exist: " + str(path))

        product_x_values = []
        robot_ids = set()
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {
                "t", "x", "y", "z", "qx", "qy", "qz", "qw",
                "group_id", "product_x", "robot_id",
            }
            if reader.fieldnames is None:
                raise ValueError("CSV file has no header.")
            missing = sorted(required.difference(reader.fieldnames))
            if missing:
                raise ValueError("Missing CSV columns: " + ", ".join(missing))

            for row_number, row in enumerate(reader, start=2):
                raw_robot_id = (row.get("robot_id") or "").strip()
                if not raw_robot_id:
                    raise ValueError(
                        f"CSV row {row_number} has an empty robot_id."
                    )
                robot_ids.add(raw_robot_id)
                try:
                    value = float((row.get("product_x") or "").strip())
                except (TypeError, ValueError):
                    raise ValueError(
                        f"CSV row {row_number} has an invalid product_x."
                    )
                if not math.isfinite(value):
                    raise ValueError(
                        f"CSV row {row_number} has a non-finite product_x."
                    )
                product_x_values.append(value)

        if not product_x_values:
            raise ValueError("CSV contains no trajectory rows.")
        if len(robot_ids) != 1:
            raise ValueError("CSV must contain exactly one robot_id.")
        if robot_ids != {str(expected_robot_id)}:
            raise ValueError(
                "CSV robot_id does not match the selected robot "
                f"{expected_robot_id}."
            )
        reference = product_x_values[0]
        if any(abs(value - reference) > 1e-6 for value in product_x_values[1:]):
            raise ValueError(
                "product_x must remain constant throughout one robot's CSV."
            )
        return reference

    def _publish_csv_preview(self):
        """Publish this robot's assigned CSV centerline in the shared world frame."""
        deadline = time.monotonic() + 20.0
        transform = None
        while rclpy.ok() and transform is None:
            try:
                transform = self.tf_buffer.lookup_transform(
                    "world", self.base_frame, Time()
                )
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Timed out waiting for world transform of {self.base_frame}."
                    )
                rclpy.spin_once(self, timeout_sec=0.05)
        if transform is None:
            raise RuntimeError("ROS stopped before the CSV preview transform became available.")
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        points = []
        with Path(self.csv_file).expanduser().open(
            "r", newline="", encoding="utf-8-sig"
        ) as stream:
            for row in csv.DictReader(stream):
                local = (float(row["x"]), float(row["y"]), float(row["z"]))
                rotated = self._rotate_point(rotation, local)
                point = Point()
                point.x = float(translation.x) + rotated[0]
                point.y = float(translation.y) + rotated[1]
                point.z = float(translation.z) + rotated[2]
                points.append(point)
        if len(points) < 2:
            raise ValueError("CSV preview requires at least two TCP waypoints.")
        line = Marker()
        line.header.frame_id = "world"
        line.header.stamp = self.get_clock().now().to_msg()
        line.ns = f"robot{self.robot_id}_assigned_csv"
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.pose.orientation.w = 1.0
        line.scale.x = 0.006
        palette = {
            "1": (0.15, 0.85, 1.0),
            "2": (0.25, 1.0, 0.45),
            "3": (1.0, 0.65, 0.15),
        }
        line.color.r, line.color.g, line.color.b = palette[self.robot_id]
        line.color.a = 1.0
        line.points = points
        marker_array = MarkerArray()
        marker_array.markers.append(line)
        self.preview_publisher.publish(marker_array)
        self.get_logger().info(
            f"Robot {self.robot_id} CSV preview published with {len(points)} waypoints."
        )

    def _product_pose_callback(self, message):
        self._product_pose = message
        self._product_pose_received_at = time.monotonic()

    @staticmethod
    def _rotate_point(quaternion, point):
        x, y, z, w = (
            float(quaternion.x), float(quaternion.y),
            float(quaternion.z), float(quaternion.w),
        )
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-12:
            raise ValueError("Robot base transform contains an invalid quaternion.")
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        px, py, pz = point
        tx = 2.0 * (y * pz - z * py)
        ty = 2.0 * (z * px - x * pz)
        tz = 2.0 * (x * py - y * px)
        return (
            px + w * tx + (y * tz - z * ty),
            py + w * ty + (z * tx - x * tz),
            pz + w * tz + (x * ty - y * tx),
        )

    def get_product_trigger_world_x(self):
        transform = self.tf_buffer.lookup_transform(
            "world", self.base_frame, Time()
        )
        local_point = (self.product_x_local, 0.0, 0.0)
        rotated = self._rotate_point(
            transform.transform.rotation, local_point
        )
        return (
            float(transform.transform.translation.x) + rotated[0]
        )

    def wait_for_product_arrival(self):
        self._emit_status(
            "PRODUCT_WAIT_START",
            f"Robot {self.robot_id} is waiting independently for its assigned product_x.",
        )
        deadline = time.monotonic() + 30.0
        target_world_x = None
        while rclpy.ok() and target_world_x is None:
            try:
                target_world_x = self.get_product_trigger_world_x()
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
                ValueError,
            ):
                if time.monotonic() >= deadline:
                    self.get_logger().error(
                        "Timed out waiting for the robot-to-world transform."
                    )
                    return False
                rclpy.spin_once(self, timeout_sec=0.05)

        self.get_logger().info(
            f"Robot {self.robot_id} product trigger: local_x="
            f"{self.product_x_local:.6f} m -> world_x={target_world_x:.6f} m."
        )
        self._emit_status(
            "PRODUCT_WAIT_TARGET",
            f"Robot {self.robot_id} waiting at world X={target_world_x:.6f} m.",
            extra=(
                '{"robot_id":"' + self.robot_id
                + '","product_x_local":' + f"{self.product_x_local:.9f}"
                + ',"target_world_x":' + f"{target_world_x:.9f}" + "}"
            ),
        )

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            pose = self._product_pose
            received_at = self._product_pose_received_at
            if pose is None or received_at is None:
                continue
            if time.monotonic() - received_at > 0.5:
                continue
            product_world_x = float(pose.pose.position.x)
            if not math.isfinite(product_world_x):
                continue
            if product_world_x >= target_world_x - self.trigger_tolerance:
                self._emit_status(
                    "PRODUCT_ARRIVED",
                    f"Robot {self.robot_id} reached its independent world-X trigger.",
                    extra=(
                        '{"robot_id":"' + self.robot_id
                        + '","target_world_x":' + f"{target_world_x:.9f}"
                        + ',"product_world_x":' + f"{product_world_x:.9f}" + "}"
                    ),
                )
                return True
        return False

    def run(self):
        if self.mode == "auto" and not self.wait_for_product_arrival():
            self._emit_status(
                "ROBOT_STOP",
                f"Robot {self.robot_id} product wait ended before arrival.",
            )
            return False
        if self.mode == "manual":
            self.get_logger().info(
                f"Robot {self.robot_id} manual mode: bypassing product_x wait."
            )
        return super().run()


def main(args=None):
    parser = argparse.ArgumentParser(
        description="Execute one robot's assigned CSV using the original OpenArmX TCP controller."
    )
    parser.add_argument("--robot-id", required=True, choices=("1", "2", "3"))
    parser.add_argument("--csv", required=True)
    parser.add_argument("--mode", choices=("auto", "manual"), default="manual")
    parser.add_argument("--executed-csv", default=None)
    parser.add_argument("--velocity-scale", type=float, default=1.0)
    parser.add_argument("--acceleration-scale", type=float, default=0.8)
    parser.add_argument("--verify-position-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--verify-orientation-tolerance-deg", type=float, default=3.0)
    parser.add_argument("--trigger-tolerance", type=float, default=0.005)
    options, ros_args = parser.parse_known_args(args)
    if options.trigger_tolerance < 0.0 or not math.isfinite(options.trigger_tolerance):
        parser.error("--trigger-tolerance must be a finite non-negative value")

    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    exit_code = 0
    try:
        node = IndependentRobotCSVController(options)
        if not node.run():
            node._emit_status("ROBOT_STOP", "Independent CSV execution failed.")
            exit_code = 1
    except KeyboardInterrupt:
        if node is not None:
            node._emit_status("ROBOT_STOP", "User interrupt received.")
        exit_code = 130
    except Exception as error:
        if node is not None:
            node._emit_status("ROBOT_STOP", f"Unexpected error: {error}")
            node.get_logger().error(f"Unexpected error: {error}")
        traceback.print_exc()
        exit_code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
