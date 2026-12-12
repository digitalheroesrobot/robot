#!/usr/bin/env python3
"""Independent three-robot CSV execution using the existing TCP controller."""

import argparse
import csv
import importlib.util
import json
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
        self.product_schedule = self._validate_robot_csv(options.csv_file, self.robot_id)
        self._product_schedule_start_monotonic = None
        self._product_schedule_audit_index = 0
        self._product_arrival_confirmed = False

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
        self._world_from_base = self._lookup_world_from_base()
        for item in self.product_schedule:
            item["product_x_robot"] = float(item["product_x"])
            rotated = self._rotate_point(
                self._world_from_base.transform.rotation,
                (item["product_x_robot"], 0.0, 0.0),
            )
            item["product_x"] = (
                float(self._world_from_base.transform.translation.x) + rotated[0]
            )
        self.product_x_start_world = self.product_schedule[0]["product_x"]
        self.get_logger().info(
            f"CSV_FIRST_PRODUCT_X_WORLD robot={self.robot_id} "
            f"robot_frame_x={self.product_schedule[0]['product_x_robot']:.6f} m "
            f"world_x={self.product_x_start_world:.6f} m"
        )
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
        self._product_schedule_audit_timer = self.create_timer(
            0.01, self._audit_product_schedule
        )
        self._product_schedule_audit_timer.cancel()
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

        schedule = []
        robot_ids = set()
        previous_t = None
        previous_group_id = None
        closed_groups = set()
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
                    raise ValueError(f"CSV row {row_number} has an empty robot_id.")
                robot_ids.add(raw_robot_id)
                group_id = (row.get("group_id") or "").strip()
                if not group_id:
                    raise ValueError(f"CSV row {row_number} has an empty group_id.")
                if group_id != previous_group_id:
                    if group_id in closed_groups:
                        raise ValueError(
                            f"CSV group_id {group_id} is split across non-contiguous rows."
                        )
                    if previous_group_id is not None:
                        closed_groups.add(previous_group_id)
                    previous_group_id = group_id

                values = {}
                for column in ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "product_x"):
                    try:
                        value = float((row.get(column) or "").strip())
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"CSV row {row_number} has an invalid {column} value."
                        )
                    if not math.isfinite(value):
                        raise ValueError(
                            f"CSV row {row_number} has a non-finite {column} value."
                        )
                    values[column] = value

                if previous_t is not None and values["t"] <= previous_t:
                    raise ValueError(
                        f"CSV row {row_number}: t must increase strictly; "
                        "CSV timestamps are the execution timeline."
                    )
                previous_t = values["t"]
                schedule.append({
                    "row": row_number,
                    "t": values["t"],
                    "product_x": values["product_x"],
                    "group_id": group_id,
                })

        if not schedule:
            raise ValueError("CSV contains no trajectory rows.")
        if len(robot_ids) != 1:
            raise ValueError("CSV must contain exactly one robot_id.")
        if robot_ids != {str(expected_robot_id)}:
            raise ValueError(
                "CSV robot_id does not match the selected robot "
                f"{expected_robot_id}."
            )
        return schedule

    def _lookup_world_from_base(self):
        """Wait for the transform from this robot's base frame into world."""
        deadline = time.monotonic() + 20.0
        while rclpy.ok():
            try:
                return self.tf_buffer.lookup_transform(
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
        raise RuntimeError("ROS stopped before the robot-to-world transform became available.")

    def _publish_csv_preview(self):
        """Publish this robot's assigned CSV centerline in the shared world frame."""
        transform = self._world_from_base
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

        first_world_point = points[0]
        self.get_logger().info(
            f"CSV_FIRST_WAYPOINT_WORLD robot={self.robot_id} "
            f"file={Path(self.csv_file).expanduser()} csv_row=2 "
            f"x={first_world_point.x:.6f} m "
            f"y={first_world_point.y:.6f} m "
            f"z={first_world_point.z:.6f} m"
        )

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
        """Return the first product X transformed from robot base frame into world."""
        return float(self.product_x_start_world)

    def _audit_product_schedule(self):
        if self._product_schedule_start_monotonic is None:
            return
        elapsed = time.monotonic() - self._product_schedule_start_monotonic
        while self._product_schedule_audit_index < len(self.product_schedule):
            item = self.product_schedule[self._product_schedule_audit_index]
            if item["t"] > elapsed:
                break
            self._product_schedule_audit_index += 1
            pose = self._product_pose
            received_at = self._product_pose_received_at
            actual_x = None
            error_m = None
            if pose is not None and received_at is not None and time.monotonic() - received_at <= 0.5:
                actual_x = float(pose.pose.position.x)
                error_m = actual_x - item["product_x"]
            audit = {
                "robot_id": self.robot_id,
                "csv_row": item["row"],
                "group_id": item["group_id"],
                "t_s": item["t"],
                "expected_product_x_world_m": item["product_x"],
                "actual_product_x_world_m": actual_x,
                "position_error_m": error_m,
                "elapsed_since_trigger_s": elapsed,
                "use_for_motion_trigger": False,
            }
            self.get_logger().info(
                "PRODUCT_X_AUDIT " + json.dumps(audit, sort_keys=True)
            )
            self._emit_status(
                "PRODUCT_X_AUDIT",
                f"Robot {self.robot_id} CSV row {item['row']} product position audit.",
                extra=json.dumps(audit, sort_keys=True),
            )
        if self._product_schedule_audit_index >= len(self.product_schedule):
            self._product_schedule_audit_timer.cancel()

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
            f"Robot {self.robot_id} first-row product trigger: "
            f"world_x={target_world_x:.6f} m; later product_x values are audit-only."
        )
        self._emit_status(
            "PRODUCT_WAIT_TARGET",
            f"Robot {self.robot_id} waiting at world X={target_world_x:.6f} m.",
            extra=(
                '{"robot_id":"' + self.robot_id
                + '","first_product_x_world":' + f"{target_world_x:.9f}"
                + ',"later_product_x_values_are_audit_only":true' + "}"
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
                self._product_schedule_start_monotonic = time.monotonic()
                self._product_schedule_audit_index = 0
                self._product_arrival_confirmed = True
                self._product_schedule_audit_timer.reset()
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

    def execute_trajectory(
        self, trajectory, label, timeline_waypoints=None, timeline_start_wp=None
    ):
        is_csv_segment = (
            timeline_waypoints is not None
            and len(timeline_waypoints) >= 2
            and timeline_start_wp is not None
        )
        if is_csv_segment and self._product_schedule_start_monotonic is None:
            if self.mode == "auto":
                if not self.wait_for_product_arrival():
                    self._emit_status(
                        "ROBOT_STOP",
                        f"Robot {self.robot_id} product wait ended before CSV execution.",
                    )
                    return False
            else:
                self._product_schedule_start_monotonic = time.monotonic()
                self._product_schedule_audit_index = 0
                self._product_arrival_confirmed = True
                self._product_schedule_audit_timer.reset()
                self.get_logger().info(
                    f"Robot {self.robot_id} manual CSV timeline started."
                )

        if is_csv_segment:
            start_index = int(timeline_start_wp)
            end_index = start_index + len(timeline_waypoints) - 1
            if end_index >= len(self.product_schedule):
                self.get_logger().error(
                    f"{label}: CSV time schedule index is outside the loaded CSV."
                )
                return False

            start_t = self.product_schedule[start_index]["t"]
            end_t = self.product_schedule[end_index]["t"]
            segment_duration = end_t - start_t
            if segment_duration <= 0.0:
                self.get_logger().error(
                    f"{label}: CSV segment has a non-positive scheduled duration."
                )
                return False

            scheduled_start = self._product_schedule_start_monotonic + start_t
            remaining = scheduled_start - time.monotonic()
            if remaining < -0.020:
                lateness = -remaining
                self._emit_status(
                    "CSV_TIMING_MISS",
                    f"{label}: execution is {lateness:.4f}s late; refusing to shift the CSV timeline.",
                    extra=json.dumps({
                        "start_waypoint_index": start_index,
                        "scheduled_start_t": start_t,
                        "lateness_s": lateness,
                        "motion_started": False,
                    }),
                )
                return False
            while remaining > 0.0 and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=min(0.005, remaining))
                remaining = scheduled_start - time.monotonic()

            points = trajectory.joint_trajectory.points
            if len(points) < 2:
                self.get_logger().error(
                    f"{label}: planned trajectory has fewer than two timed points."
                )
                return False

            waypoint_times = [
                self.product_schedule[start_index + offset]["t"]
                for offset in range(len(timeline_waypoints))
            ]
            previous_ns = 0
            point_count = len(points)
            for point_index, point in enumerate(points):
                progress = (
                    point_index * (len(waypoint_times) - 1)
                    / float(point_count - 1)
                )
                left = int(math.floor(progress))
                right = min(left + 1, len(waypoint_times) - 1)
                fraction = progress - left
                target_t = (
                    waypoint_times[left]
                    + (waypoint_times[right] - waypoint_times[left]) * fraction
                )
                relative_ns = int(round((target_t - start_t) * 1e9))
                relative_ns = max(previous_ns + 1, relative_ns)
                point.time_from_start.sec = relative_ns // 1000000000
                point.time_from_start.nanosec = relative_ns % 1000000000
                previous_ns = relative_ns

            self.get_logger().info(
                f"{label}: retimed {point_count} joint trajectory points to "
                f"CSV t={start_t:.6f}..{end_t:.6f}s."
            )
            self._emit_status(
                "CSV_TIMING_APPLIED",
                f"{label}: joint trajectory time_from_start mapped to CSV timestamps.",
                extra=json.dumps({
                    "start_waypoint_index": start_index,
                    "end_waypoint_index": end_index,
                    "start_t_s": start_t,
                    "end_t_s": end_t,
                    "joint_trajectory_points": point_count,
                    "timing_mapping": "piecewise_linear_by_waypoint_order",
                }),
            )

        return super().execute_trajectory(
            trajectory, label,
            timeline_waypoints=timeline_waypoints,
            timeline_start_wp=timeline_start_wp,
        )

    def run(self):
        if self.mode == "manual":
            self.get_logger().info(
                f"Robot {self.robot_id} manual mode: product_x is audit-only."
            )
        return super().run()


def main(args=None):
    parser = argparse.ArgumentParser(
        description="Execute one robot's assigned CSV using the original OpenArmX TCP controller."
    )
    parser.add_argument("--robot-id", required=True, choices=("1", "2", "3"))
    parser.add_argument("--csv", dest="csv_file", required=True)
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
