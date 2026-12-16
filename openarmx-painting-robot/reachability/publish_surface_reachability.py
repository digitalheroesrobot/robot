#!/usr/bin/env python3
"""Classify sampled product-surface points against the three saved position maps."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlparse, unquote

import numpy as np
import rclpy
import tf2_ros
import trimesh
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import TransformException
from visualization_msgs.msg import Marker, MarkerArray


ROBOT_NAMES = ("robot1", "robot2", "robot3")
ROBOT_COLORS = {
    "robot1": (0.12, 0.42, 1.00),
    "robot2": (0.12, 0.88, 0.36),
    "robot3": (1.00, 0.48, 0.08),
}
CLASS_COLORS = {
    "robot1_only": (0.12, 0.42, 1.00),
    "robot2_only": (0.12, 0.88, 0.36),
    "robot3_only": (1.00, 0.48, 0.08),
    "multiple": (0.72, 0.25, 0.95),
    "none_sampled": (0.95, 0.12, 0.12),
    "uncertain": (0.72, 0.74, 0.78),
}


def quaternion_matrix(x, y, z, w):
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm < 1e-12:
        raise ValueError("Product marker contains an invalid quaternion.")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def mesh_path_from_resource(resource):
    parsed = urlparse(resource)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme == "":
        return Path(resource)
    raise ValueError(
        f"Unsupported mesh URI scheme '{parsed.scheme}'. Expected a file:// URI."
    )


def load_position_map(path):
    with np.load(path, allow_pickle=False) as data:
        indices = np.asarray(data["voxel_indices"], dtype=np.int32)
        counts = np.asarray(data["sample_counts"], dtype=np.uint32)
        origin = np.asarray(data["origin"], dtype=np.float64)
        voxel_size = float(data["voxel_size"])
        metadata = json.loads(str(data["metadata_json"].item()))
    if indices.ndim != 2 or indices.shape[1] != 3 or len(indices) != len(counts):
        raise ValueError(f"Invalid reachability map arrays: {path}")
    return {
        "robot": metadata["robot"],
        "base_frame": metadata["base_frame"],
        "indices": indices,
        "counts": counts,
        "origin": origin,
        "voxel_size": voxel_size,
        "strong": set(map(tuple, indices[counts >= 2].tolist())),
        "weak": set(map(tuple, indices[counts == 1].tolist())),
    }


class ProductSurfaceReachability(Node):
    def __init__(self, map_dir, spacing, max_points):
        super().__init__("openarmx_product_surface_reachability")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(MarkerArray, "/paint_visualization", qos)
        self.subscription = self.create_subscription(
            MarkerArray, "/paint_visualization", self._on_markers, qos
        )
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.maps = {}
        for robot in ROBOT_NAMES:
            path = map_dir / f"{robot}_position_map.npz"
            if path.is_file():
                self.maps[robot] = load_position_map(path)
                self.get_logger().info(
                    f"Loaded {robot} map in {self.maps[robot]['base_frame']} "
                    f"with {len(self.maps[robot]['indices']):,} occupied voxels."
                )
            else:
                self.get_logger().warning(f"Missing map; surface classification disabled for {robot}: {path}")
        self.spacing = spacing
        self.max_points = max_points
        self.mesh_cache = {}
        if set(self.maps) != set(ROBOT_NAMES):
            missing = sorted(set(ROBOT_NAMES) - set(self.maps))
            raise FileNotFoundError(
                "All three position maps are required for surface classification. "
                f"Missing: {', '.join(missing)}"
            )
        self.last_pose_key = None
        self.last_warning = None
        self.latest_product_marker = None
        self.retry_timer = self.create_timer(0.5, self._retry_latest)

    def _sample_mesh(self, resource, scale):
        cache_key = (resource, tuple(float(v) for v in scale))
        if cache_key in self.mesh_cache:
            return self.mesh_cache[cache_key]
        path = mesh_path_from_resource(resource)
        if not path.is_file():
            raise FileNotFoundError(f"Product mesh file not found: {path}")
        mesh = trimesh.load(str(path), force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"Product mesh is empty or unsupported: {path}")
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != (3,) or not np.isfinite(scale).all():
            raise ValueError("Product marker scale is invalid.")
        world_area = float(mesh.area * np.linalg.norm(np.cross(
            np.array([scale[0], 0.0, 0.0]),
            np.array([0.0, scale[1], 0.0]),
        )))
        count = max(500, min(self.max_points, int(math.ceil(world_area / (self.spacing ** 2)))))
        points, _ = trimesh.sample.sample_surface(mesh, count, seed=7)
        points = points * scale[None, :]
        self.mesh_cache[cache_key] = points.astype(np.float64)
        self.get_logger().info(
            f"Sampled product surface: mesh={path.name}, points={len(points):,}, "
            f"spacing_target={self.spacing * 1000:.1f} mm."
        )
        return self.mesh_cache[cache_key]

    def _world_to_base(self, base_frame):
        transform = self.tf_buffer.lookup_transform(
            base_frame, "world", Time(), timeout=Duration(seconds=0.15)
        )
        t = transform.transform.translation
        q = transform.transform.rotation
        return quaternion_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    def _on_markers(self, message):
        product = next((
            marker for marker in message.markers
            if marker.ns == "painting_world_stl_object"
            and marker.type == Marker.MESH_RESOURCE
            and marker.action == Marker.ADD
        ), None)
        if product is None:
            return
        self.latest_product_marker = product
        self._process_product(product)

    def _retry_latest(self):
        if self.latest_product_marker is not None:
            self._process_product(self.latest_product_marker)

    def _process_product(self, product):
        try:
            scale = (product.scale.x, product.scale.y, product.scale.z)
            local_points = self._sample_mesh(product.mesh_resource, scale)
            pose = product.pose
            rotation = quaternion_matrix(
                pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w,
            )
            translation = np.array([
                pose.position.x, pose.position.y, pose.position.z
            ], dtype=np.float64)
            pose_key = (
                product.mesh_resource, tuple(scale), tuple(translation),
                tuple(rotation.reshape(-1)),
            )
            if pose_key == self.last_pose_key:
                return
            world_points = local_points @ rotation.T + translation[None, :]

            reachability = {}
            for robot, data in self.maps.items():
                try:
                    base_rotation, base_translation = self._world_to_base(data["base_frame"])
                except TransformException as error:
                    raise RuntimeError(
                        f"TF unavailable for {robot} base {data['base_frame']}: {error}"
                    ) from error
                base_points = (
                    world_points - base_translation[None, :]
                ) @ base_rotation.T
                voxel_indices = np.floor(
                    (base_points - data["origin"][None, :]) / data["voxel_size"]
                ).astype(np.int32)
                strong = np.fromiter(
                    (tuple(row) in data["strong"] for row in voxel_indices),
                    dtype=bool, count=len(voxel_indices),
                )
                weak = np.fromiter(
                    (tuple(row) in data["weak"] for row in voxel_indices),
                    dtype=bool, count=len(voxel_indices),
                )
                reachability[robot] = (strong, weak)

            class_indices = {name: [] for name in CLASS_COLORS}
            for index in range(len(world_points)):
                strong_robots = [
                    robot for robot in ROBOT_NAMES
                    if robot in reachability and reachability[robot][0][index]
                ]
                weak_robots = [
                    robot for robot in ROBOT_NAMES
                    if robot in reachability
                    and not reachability[robot][0][index]
                    and reachability[robot][1][index]
                ]
                if len(strong_robots) >= 2:
                    category = "multiple"
                elif len(strong_robots) == 1 and not weak_robots:
                    category = f"{strong_robots[0]}_only"
                elif weak_robots:
                    category = "uncertain"
                else:
                    category = "none_sampled"
                class_indices[category].append(index)

            array = MarkerArray()
            for marker_id, (category, color) in enumerate(CLASS_COLORS.items()):
                marker = Marker()
                marker.header.frame_id = "world"
                marker.ns = f"product_surface_reachability_{category}"
                marker.id = marker_id
                marker.type = Marker.SPHERE_LIST
                marker.action = Marker.ADD
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = self.spacing * 0.55
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 0.95
                marker.points = [
                    Point(
                        x=float(world_points[i, 0]),
                        y=float(world_points[i, 1]),
                        z=float(world_points[i, 2]),
                    )
                    for i in class_indices[category]
                ]
                array.markers.append(marker)
            self.publisher.publish(array)
            self.last_pose_key = pose_key
            summary = ", ".join(
                f"{name}={len(indices)}" for name, indices in class_indices.items()
            )
            self.get_logger().info(
                f"Product surface position classification: points={len(world_points)}, {summary}. "
                "This is not an orientation or paintability check."
            )
            self.last_warning = None
        except Exception as error:
            message_text = str(error)
            if message_text != self.last_warning:
                self.get_logger().warning(f"Surface reachability update skipped: {message_text}")
                self.last_warning = message_text


def main():
    parser = argparse.ArgumentParser(
        description="Color product surface samples by sampled position reachability."
    )
    parser.add_argument(
        "--map-dir", type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps",
    )
    parser.add_argument("--spacing", type=float, default=0.015,
                        help="Target surface sample spacing in meters.")
    parser.add_argument("--max-points", type=int, default=60000)
    args, ros_args = parser.parse_known_args()
    if not 0.003 <= args.spacing <= 0.05:
        parser.error("--spacing must be between 0.003 and 0.05 meters.")
    if args.max_points < 500:
        parser.error("--max-points must be at least 500.")

    rclpy.init(args=ros_args)
    node = None
    try:
        node = ProductSurfaceReachability(
            args.map_dir.expanduser().resolve(), args.spacing, args.max_points
        )
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
