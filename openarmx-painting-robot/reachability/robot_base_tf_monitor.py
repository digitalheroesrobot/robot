#!/usr/bin/env python3
"""Write the three robot base transforms from the active ROS TF tree."""

import argparse
import json
import os
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


ROBOT_FRAMES = {
    "robot1": "openarmx_body_link0",
    "robot2": "openarmx_robot2_body_link0",
    "robot3": "openarmx_robot3_body_link0",
}


def transform_to_matrix(transform):
    translation = transform.transform.translation
    q = transform.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    matrix = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), translation.x],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), translation.y],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), translation.z],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return matrix


class RobotBaseTransformMonitor(Node):
    def __init__(self, output_path):
        super().__init__("openarmx_robot_base_transform_monitor")
        self.output_path = Path(output_path).expanduser().resolve()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.timer = self.create_timer(0.1, self._write_transforms)
        self.last_warning = 0.0
        self.last_transform_key = None
        self.get_logger().info(
            f"Monitoring world transforms for {', '.join(ROBOT_FRAMES.values())}."
        )

    def _write_transforms(self):
        transforms = {}
        missing = []
        for robot_name, frame in ROBOT_FRAMES.items():
            try:
                value = self.buffer.lookup_transform("world", frame, Time())
                transforms[robot_name] = transform_to_matrix(value)
            except Exception:
                missing.append(frame)
        if len(transforms) != len(ROBOT_FRAMES):
            now = time.monotonic()
            if now - self.last_warning > 5.0:
                self.get_logger().warning(
                    "Waiting for robot base TF frames: " + ", ".join(missing)
                )
                self.last_warning = now
            return

        transform_key = json.dumps(
            {
                name: [
                    [round(float(value), 6) for value in row]
                    for row in matrix
                ]
                for name, matrix in transforms.items()
            },
            sort_keys=True,
        )
        if transform_key == self.last_transform_key:
            return

        payload = {
            "timestamp": time.time(),
            "world_frame": "world",
            "transforms": transforms,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, self.output_path)
        self.last_transform_key = transform_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = None
    try:
        node = RobotBaseTransformMonitor(args.output)
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
