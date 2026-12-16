#!/usr/bin/env python3
"""Display saved OpenArmX position maps in the existing RViz MarkerArray display."""

import argparse
import json
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


ROBOT_STYLE = {
    "robot1": (0.12, 0.42, 1.00),
    "robot2": (0.12, 0.88, 0.36),
    "robot3": (1.00, 0.48, 0.08),
}


class ReachabilityMapPublisher(Node):
    def __init__(self, map_dir):
        super().__init__("openarmx_position_reachability_map_publisher")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(MarkerArray, "/paint_visualization", qos)
        self.markers = self._load_markers(map_dir)
        self.timer = self.create_timer(1.0, self._publish)
        self._publish()
        self.get_logger().info("Publishing position reachability markers on /paint_visualization.")

    def _load_markers(self, map_dir):
        markers = []
        for robot_name, color in ROBOT_STYLE.items():
            path = map_dir / f"{robot_name}_position_map.npz"
            if not path.is_file():
                self.get_logger().warning(f"Map file not found; skipping {robot_name}: {path}")
                continue
            with np.load(path, allow_pickle=False) as data:
                indices = np.asarray(data["voxel_indices"], dtype=np.int32)
                origin = np.asarray(data["origin"], dtype=np.float64)
                voxel_size = float(data["voxel_size"])
                metadata = json.loads(str(data["metadata_json"].item()))
            if indices.ndim != 2 or indices.shape[1] != 3 or origin.shape != (3,):
                raise ValueError(f"Invalid voxel map structure: {path}")
            if metadata.get("robot") != robot_name:
                raise ValueError(f"Robot metadata mismatch in {path}")
            base_frame = str(metadata["base_frame"])
            marker = Marker()
            marker.header.frame_id = base_frame
            marker.ns = f"position_reachability_{robot_name}"
            marker.id = 0
            marker.type = Marker.CUBE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = voxel_size * 0.88
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 0.30
            marker.frame_locked = True
            centers = origin + (indices.astype(np.float64) + 0.5) * voxel_size
            marker.points = [
                Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                for p in centers
            ]
            markers.append(marker)
            self.get_logger().info(
                f"Loaded {robot_name}: {len(indices):,} voxels, frame={base_frame}, "
                f"resolution={voxel_size * 1000:.1f} mm"
            )
        return markers

    def _publish(self):
        array = MarkerArray()
        array.markers = self.markers
        self.publisher.publish(array)


def main():
    parser = argparse.ArgumentParser(
        description="Publish saved position reachability voxels into the three-robot RViz."
    )
    parser.add_argument(
        "--map-dir", type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps",
    )
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = None
    try:
        node = ReachabilityMapPublisher(args.map_dir.expanduser().resolve())
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
