#!/usr/bin/env python3
"""Display saved position reachability maps in RViz using streamed POINTS markers."""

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
MARKER_NAMESPACE = {
    name: f"position_reachability_{name}" for name in ROBOT_STYLE
}
MAX_PREVIOUS_CHUNKS = 128


class ReachabilityMapPublisher(Node):
    def __init__(self, map_dir, chunk_size, point_size, publish_period):
        super().__init__("openarmx_position_reachability_map_publisher")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=512,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(
            MarkerArray, "/reachability/position_map", qos
        )
        self.chunk_size = chunk_size
        self.point_size = point_size
        self.publish_period = publish_period
        self.maps = self._load_maps(map_dir)
        self.jobs = []
        for robot_name, data in self.maps.items():
            self._clear_previous_markers(robot_name, data["frame"])
            count = len(data["indices"])
            chunks = (count + self.chunk_size - 1) // self.chunk_size
            for chunk_index in range(chunks):
                self.jobs.append((robot_name, chunk_index))
        self.job_index = 0
        self.timer = self.create_timer(self.publish_period, self._publish_next)
        self.get_logger().info(
            f"Streaming {sum(len(v['indices']) for v in self.maps.values()):,} "
            f"reachability voxels as POINTS on /reachability/position_map "
            f"({len(self.jobs)} chunks, {self.chunk_size:,} points/chunk)."
        )
        self._publish_next()

    def _load_maps(self, map_dir):
        maps = {}
        for robot_name in ROBOT_STYLE:
            path = map_dir / f"{robot_name}_position_map.npz"
            if not path.is_file():
                self.get_logger().warning(
                    f"Map file not found; skipping {robot_name}: {path}"
                )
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
            frame = str(metadata["base_frame"])
            maps[robot_name] = {
                "indices": indices,
                "origin": origin,
                "voxel_size": voxel_size,
                "frame": frame,
            }
            self.get_logger().info(
                f"Loaded {robot_name}: {len(indices):,} voxels, frame={frame}, "
                f"resolution={voxel_size * 1000:.1f} mm"
            )
        if not maps:
            raise RuntimeError(f"No reachability maps found in {map_dir}")
        return maps

    def _clear_previous_markers(self, robot_name, frame):
        array = MarkerArray()
        for marker_id in range(MAX_PREVIOUS_CHUNKS):
            marker = Marker()
            marker.header.frame_id = frame
            marker.ns = MARKER_NAMESPACE[robot_name]
            marker.id = marker_id
            marker.action = Marker.DELETE
            array.markers.append(marker)
        self.publisher.publish(array)

    def _publish_next(self):
        if self.job_index >= len(self.jobs):
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            self.get_logger().info(
                "All reachability-map chunks published. Publisher remains alive "
                "to provide transient-local data to RViz."
            )
            return

        robot_name, chunk_index = self.jobs[self.job_index]
        data = self.maps[robot_name]
        start = chunk_index * self.chunk_size
        stop = min(start + self.chunk_size, len(data["indices"]))
        indices = data["indices"][start:stop]
        centers = data["origin"] + (indices.astype(np.float64) + 0.5) * data["voxel_size"]

        marker = Marker()
        marker.header.frame_id = data["frame"]
        marker.ns = MARKER_NAMESPACE[robot_name]
        marker.id = chunk_index
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.point_size
        marker.scale.y = self.point_size
        marker.color.r, marker.color.g, marker.color.b = ROBOT_STYLE[robot_name]
        marker.color.a = 0.72
        marker.frame_locked = True
        marker.points = [
            Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            for p in centers
        ]
        self.publisher.publish(MarkerArray(markers=[marker]))
        self.job_index += 1

        if self.job_index % 10 == 0 or self.job_index == len(self.jobs):
            self.get_logger().info(
                f"Published {self.job_index}/{len(self.jobs)} chunks "
                f"({robot_name}: {start:,}-{stop:,})."
            )
        if self.job_index >= len(self.jobs):
            self.timer.cancel()
            self.timer = None
            self.get_logger().info(
                "All reachability-map chunks published. Keep this node running "
                "while RViz uses the transient-local topic."
            )


def main():
    parser = argparse.ArgumentParser(
        description="Stream saved position reachability maps to RViz."
    )
    parser.add_argument(
        "--map-dir",
        type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps",
    )
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--point-size", type=float, default=0.006)
    parser.add_argument("--publish-period", type=float, default=0.03)
    args, ros_args = parser.parse_known_args()
    if args.chunk_size < 1 or args.chunk_size > 100000:
        parser.error("--chunk-size must be between 1 and 100000")
    if args.point_size <= 0 or args.publish_period <= 0:
        parser.error("--point-size and --publish-period must be positive")

    rclpy.init(args=ros_args)
    node = None
    try:
        node = ReachabilityMapPublisher(
            args.map_dir.expanduser().resolve(),
            args.chunk_size,
            args.point_size,
            args.publish_period,
        )
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
