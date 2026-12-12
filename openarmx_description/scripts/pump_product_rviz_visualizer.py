#!/usr/bin/env python3
"""Place a selected STL model in the immutable world frame and publish it to RViz."""

import argparse
import math
import re
import struct
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, PoseStamped
from shape_msgs.msg import Mesh, MeshTriangle
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    CollisionObject,
    PlanningScene,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene


TARGET = (0.0, 0.0, 1.4)


def read_stl_triangles(path):
    data = path.read_bytes()
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        if triangle_count > 0 and 84 + triangle_count * 50 <= len(data):
            triangles = []
            offset = 84
            for _ in range(triangle_count):
                values = struct.unpack_from("<12fH", data, offset)
                triangles.append((
                    (values[3], values[4], values[5]),
                    (values[6], values[7], values[8]),
                    (values[9], values[10], values[11]),
                ))
                offset += 50
            return triangles

    text = data.decode("utf-8-sig", errors="strict")
    vertices = [
        tuple(float(value) for value in match)
        for match in re.findall(
            r"\bvertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
            text,
            flags=re.IGNORECASE,
        )
    ]
    if not vertices or len(vertices) % 3:
        raise ValueError("The selected STL contains no complete readable triangles.")
    return [tuple(vertices[index:index + 3]) for index in range(0, len(vertices), 3)]


def read_stl_vertices(path):
    return [vertex for triangle in read_stl_triangles(path) for vertex in triangle]


def rotate_rpy(point, roll, pitch, yaw):
    x, y, z = point
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        cy * cp * x + (cy * sp * sr - sy * cr) * y
        + (cy * sp * cr + sy * sr) * z,
        sy * cp * x + (sy * sp * sr + cy * cr) * y
        + (sy * sp * cr - cy * sr) * z,
        -sp * x + cp * sr * y + cp * cr * z,
    )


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


def calculate_world_placement(vertices, initial_position, rpy):
    if not vertices:
        raise ValueError("The STL has no vertices.")
    if not all(math.isfinite(value) for point in vertices for value in point):
        raise ValueError("The STL contains non-finite vertex coordinates.")

    minimum = tuple(min(point[axis] for point in vertices) for axis in range(3))
    maximum = tuple(max(point[axis] for point in vertices) for axis in range(3))
    extent = max(maximum[axis] - minimum[axis] for axis in range(3))

    # STL has no unit metadata; use the common millimeter export convention
    # for clearly millimeter-sized parts, otherwise preserve meter coordinates.
    mesh_scale = 0.001 if extent > 10.0 else 1.0
    scaled_vertices = [
        tuple(component * mesh_scale for component in point)
        for point in vertices
    ]
    rotated = [rotate_rpy(point, *rpy) for point in scaled_vertices]
    highest = max(rotated, key=lambda point: point[2])
    bounds_min = tuple(min(point[axis] for point in rotated) for axis in range(3))
    bounds_max = tuple(max(point[axis] for point in rotated) for axis in range(3))
    rotated_center = tuple(
        (bounds_min[axis] + bounds_max[axis]) / 2.0 for axis in range(3)
    )

    current_top = tuple(
        initial_position[axis] + highest[axis] for axis in range(3)
    )
    correction = tuple(
        TARGET[axis] - current_top[axis] for axis in range(3)
    )
    translation = tuple(
        initial_position[axis] + correction[axis] for axis in range(3)
    )
    center_world = tuple(
        translation[axis] + rotated_center[axis] for axis in range(3)
    )
    return {
        "scale": mesh_scale,
        "translation": translation,
        "center": center_world,
        "highest_local_rotated": highest,
        "correction": correction,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


def calculate_vertical_hanger_placement(triangles, product_top, product_yaw):
    vertices = [vertex for triangle in triangles for vertex in triangle]
    if not vertices:
        raise ValueError("The hanger STL has no vertices.")
    if not all(math.isfinite(value) for point in vertices for value in point):
        raise ValueError("The hanger STL contains non-finite vertex coordinates.")

    minimum = tuple(min(point[axis] for point in vertices) for axis in range(3))
    maximum = tuple(max(point[axis] for point in vertices) for axis in range(3))
    extent = max(maximum[axis] - minimum[axis] for axis in range(3))
    mesh_scale = 0.001 if extent > 10.0 else 1.0

    # The hanger STL's long axis is local +Y; its local -Y end is the mounting end.
    anchor_tolerance = max(1e-6, (maximum[1] - minimum[1]) * 1e-5)
    anchor_vertices = [
        point for point in vertices
        if point[1] <= minimum[1] + anchor_tolerance
    ]
    anchor_local = tuple(
        sum(point[axis] for point in anchor_vertices) / len(anchor_vertices)
        for axis in range(3)
    )

    # Rotate local +Y onto world +Z. Only product yaw is retained; product roll
    # and pitch must never tilt the hanger away from world vertical.
    hanger_rpy = (math.pi / 2.0, 0.0, product_yaw)
    rotated_anchor = rotate_rpy(anchor_local, *hanger_rpy)
    translation = tuple(
        product_top[axis] - rotated_anchor[axis] * mesh_scale
        for axis in range(3)
    )
    rotated_vertices = [
        rotate_rpy(point, *hanger_rpy) for point in vertices
    ]
    bounds_min = tuple(
        min(point[axis] * mesh_scale for point in rotated_vertices)
        for axis in range(3)
    )
    bounds_max = tuple(
        max(point[axis] * mesh_scale for point in rotated_vertices)
        for axis in range(3)
    )
    center = tuple(
        translation[axis] + (bounds_min[axis] + bounds_max[axis]) / 2.0
        for axis in range(3)
    )
    return {
        "scale": mesh_scale,
        "translation": translation,
        "center": center,
        "rpy": hanger_rpy,
        "anchor_local": anchor_local,
        "anchor_world": product_top,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


class PumpProductVisualizer(Node):
    def __init__(self, mesh_path, placement, rpy, hanger_mesh_path=None):
        super().__init__("pump_product_rviz_visualizer")
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(
            MarkerArray, "/cell_visualization", qos
        )
        self.rpy = tuple(rpy)
        self.hanger_mesh_path = hanger_mesh_path
        self.hanger_rpy = None
        self.product_triangles = read_stl_triangles(mesh_path)
        self.hanger_placement = None
        self.hanger_triangles = None
        self.scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.get_scene_client = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.collision_request_pending = False
        self.collision_request_started_at = 0.0
        self.collision_last_wait_log = 0.0
        self.collision_objects_registered = False
        if hanger_mesh_path is not None:
            self.hanger_triangles = read_stl_triangles(hanger_mesh_path)
            self.hanger_placement = calculate_vertical_hanger_placement(
                self.hanger_triangles, TARGET, rpy[2]
            )
            self.hanger_rpy = self.hanger_placement["rpy"]
            self.collision_timer = self.create_timer(0.5, self.register_collision_objects)
            self.get_logger().info(
                "HANGER MOUNTING END ALIGNED TO PRODUCT TOP; HANGER EXTENDS "
                "VERTICALLY ALONG WORLD +Z."
            )
            self.get_logger().info("Product and hanger collision registration enabled.")
        self.product_placement = placement
        self.base_product_translation = tuple(placement["translation"])
        self.base_hanger_translation = (
            tuple(self.hanger_placement["translation"])
            if self.hanger_placement is not None else None
        )
        # The conveyor pose is already expressed in absolute world coordinates.
        # Do not subtract the first received pose: doing so hides a non-zero
        # configured initial X and makes the model appear stuck at its origin.
        self.current_delta_x = 0.0
        self.last_collision_delta_x = 0.0
        self.collision_move_pending = False
        self.product_pose_subscription = self.create_subscription(
            PoseStamped, "/cell/product/pose", self._product_pose_updated, qos
        )
        self.collision_move_timer = self.create_timer(
            0.2, self.update_collision_object_poses
        )
        self.marker = Marker()
        self.marker.header.frame_id = "world"
        self.marker.ns = "loaded_pump_product"
        self.marker.id = 100
        self.marker.type = Marker.MESH_RESOURCE
        self.marker.action = Marker.ADD
        self.marker.mesh_resource = mesh_path.as_uri()
        self.marker.mesh_use_embedded_materials = False
        self.marker.pose.position.x = placement["translation"][0]
        self.marker.pose.position.y = placement["translation"][1]
        self.marker.pose.position.z = placement["translation"][2]
        (
            self.marker.pose.orientation.x,
            self.marker.pose.orientation.y,
            self.marker.pose.orientation.z,
            self.marker.pose.orientation.w,
        ) = quaternion_from_rpy(*rpy)
        self.marker.scale.x = placement["scale"]
        self.marker.scale.y = placement["scale"]
        self.marker.scale.z = placement["scale"]
        self.marker.color.r = 0.95
        self.marker.color.g = 0.48
        self.marker.color.b = 0.08
        self.marker.color.a = 1.0
        self.timer = self.create_timer(0.5, self.publish_marker)
        self.publish_marker()

    def _collision_mesh(self, triangles, scale):
        mesh = Mesh()
        for triangle in triangles:
            base = len(mesh.vertices)
            for vertex in triangle:
                point = Point()
                point.x = float(vertex[0] * scale)
                point.y = float(vertex[1] * scale)
                point.z = float(vertex[2] * scale)
                mesh.vertices.append(point)
            face = MeshTriangle()
            face.vertex_indices = [base, base + 1, base + 2]
            mesh.triangles.append(face)
        return mesh

    def _collision_object(self, object_id, triangles, placement):
        collision = CollisionObject()
        collision.header.frame_id = "world"
        collision.header.stamp = self.get_clock().now().to_msg()
        collision.id = object_id
        collision.operation = CollisionObject.ADD
        collision.meshes.append(
            self._collision_mesh(triangles, placement["scale"])
        )
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = placement["translation"]
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = quaternion_from_rpy(*placement.get("rpy", self.rpy))
        collision.mesh_poses.append(pose)
        return collision

    @staticmethod
    def _merge_allowed_collision_pair(matrix, first_id, second_id):
        names = list(matrix.entry_names)
        rows = list(matrix.entry_values)
        original_size = len(names)

        for row in rows:
            while len(row.enabled) < original_size:
                row.enabled.append(False)
            while len(row.enabled) < len(names):
                row.enabled.append(False)

        for object_id in (first_id, second_id):
            if object_id not in names:
                names.append(object_id)
                for row in rows:
                    row.enabled.append(False)

        target_size = len(names)
        while len(rows) < target_size:
            row = AllowedCollisionEntry()
            row.enabled = [False] * target_size
            rows.append(row)
        for row in rows:
            while len(row.enabled) < target_size:
                row.enabled.append(False)

        first_index = names.index(first_id)
        second_index = names.index(second_id)
        rows[first_index].enabled[second_index] = True
        rows[second_index].enabled[first_index] = True

        matrix.entry_names = names
        matrix.entry_values = rows
        return matrix

    def register_collision_objects(self):
        if self.collision_objects_registered:
            return
        now = time.monotonic()
        if self.collision_request_pending:
            if now - self.collision_request_started_at < 10.0:
                return
            self.collision_request_pending = False
            self.get_logger().warning(
                "MoveIt planning-scene request timed out; retrying collision registration."
            )
        if (
            not self.get_scene_client.service_is_ready()
            or not self.scene_client.service_is_ready()
        ):
            if now - self.collision_last_wait_log >= 5.0:
                self.collision_last_wait_log = now
                self.get_logger().info(
                    "Waiting for planning-scene services before registering product and hanger."
                )
            return

        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        self.collision_request_pending = True
        self.collision_request_started_at = now
        self.get_logger().info(
            "Requesting MoveIt planning scene for product and hanger collision registration."
        )
        try:
            future = self.get_scene_client.call_async(request)
            future.add_done_callback(self._planning_scene_received)
        except Exception as error:
            self.collision_request_pending = False
            self.get_logger().error(f"Could not request MoveIt planning scene: {error}")

    def _planning_scene_received(self, future):
        try:
            response = future.result()
            scene = PlanningScene()
            scene.is_diff = True
            scene.robot_state.is_diff = True
            product_placement = dict(self.product_placement)
            product_translation = list(self.base_product_translation)
            product_translation[0] += self.current_delta_x
            product_placement["translation"] = tuple(product_translation)
            scene.world.collision_objects.append(
                self._collision_object(
                    "openarmx_product", self.product_triangles, product_placement
                )
            )
            if self.hanger_placement is not None:
                hanger_placement = dict(self.hanger_placement)
                hanger_translation = list(self.base_hanger_translation)
                hanger_translation[0] += self.current_delta_x
                hanger_placement["translation"] = tuple(hanger_translation)
                scene.world.collision_objects.append(
                    self._collision_object(
                        "openarmx_hanger", self.hanger_triangles, hanger_placement
                    )
                )
            scene.allowed_collision_matrix = self._merge_allowed_collision_pair(
                response.scene.allowed_collision_matrix,
                "openarmx_product",
                "openarmx_hanger",
            )
            apply_request = ApplyPlanningScene.Request()
            apply_request.scene = scene
            self.get_logger().info("Submitting product and hanger collision meshes to MoveIt.")
            apply_future = self.scene_client.call_async(apply_request)
            apply_future.add_done_callback(self._collision_objects_result)
        except Exception as error:
            self.collision_request_pending = False
            self.get_logger().error(f"Planning scene collision setup failed: {error}")

    def _collision_objects_result(self, future):
        self.collision_request_pending = False
        try:
            result = future.result()
            if result.success:
                self.collision_objects_registered = True
                self.collision_timer.cancel()
                self.get_logger().info(
                    "PRODUCT AND HANGER COLLISION OBJECTS REGISTERED: "
                    "openarmx_product, openarmx_hanger."
                )
                self.get_logger().info(
                    "INTENDED PRODUCT-HANGER CONTACT ALLOWED; "
                    "ROBOT-TO-OBJECT COLLISIONS REMAIN ENABLED."
                )
                self.publish_marker()
                print("PRODUCT_AND_HANGER_STL_READY", flush=True)
            else:
                self.get_logger().error(
                    "MoveIt rejected product and hanger registration; retrying."
                )
        except Exception as error:
            self.get_logger().error(f"MoveIt collision scene update failed: {error}")

    def _product_pose_updated(self, message):
        product_x = float(message.pose.position.x)
        if not math.isfinite(product_x):
            return
        self.current_delta_x = product_x
        self.marker.pose.position.x = (
            self.base_product_translation[0] + self.current_delta_x
        )
        if self.hanger_placement is not None and self.base_hanger_translation is not None:
            self.hanger_placement["translation"] = (
                self.base_hanger_translation[0] + self.current_delta_x,
                self.base_hanger_translation[1],
                self.base_hanger_translation[2],
            )
        # Publish the new absolute world pose immediately instead of waiting
        # for the periodic visualization timer.
        self.publish_marker()

    def update_collision_object_poses(self):
        if (
            not self.collision_objects_registered
            or self.collision_move_pending
            or abs(self.current_delta_x - self.last_collision_delta_x) < 0.001
        ):
            return
        if not self.scene_client.service_is_ready():
            return
        scene = PlanningScene()
        scene.is_diff = True
        for object_id, placement, object_rpy in (
            ("openarmx_product", self.product_placement, self.rpy),
            ("openarmx_hanger", self.hanger_placement, self.hanger_rpy),
        ):
            if placement is None:
                continue
            collision = CollisionObject()
            collision.header.frame_id = "world"
            collision.header.stamp = self.get_clock().now().to_msg()
            collision.id = object_id
            collision.operation = CollisionObject.MOVE
            pose = Pose()
            pose.position.x = (
                self.base_product_translation[0] + self.current_delta_x
                if object_id == "openarmx_product"
                else self.base_hanger_translation[0] + self.current_delta_x
            )
            pose.position.y = placement["translation"][1]
            pose.position.z = placement["translation"][2]
            (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ) = quaternion_from_rpy(*object_rpy)
            collision.mesh_poses.append(pose)
            scene.world.collision_objects.append(collision)
        request = ApplyPlanningScene.Request()
        request.scene = scene
        self.collision_move_pending = True
        future = self.scene_client.call_async(request)
        future.add_done_callback(self._collision_move_result)

    def _collision_move_result(self, future):
        self.collision_move_pending = False
        try:
            result = future.result()
            if result.success:
                self.last_collision_delta_x = self.current_delta_x
            else:
                self.get_logger().error("MoveIt rejected the moving product and hanger poses.")
        except Exception as error:
            self.get_logger().error(f"MoveIt object pose update failed: {error}")

    def publish_marker(self):
        self.marker.header.stamp = self.get_clock().now().to_msg()
        markers = [self.marker]
        if self.hanger_mesh_path is not None and self.hanger_placement is not None:
            hanger = Marker()
            hanger.header.frame_id = "world"
            hanger.header.stamp = self.marker.header.stamp
            hanger.ns = "loaded_hanger"
            hanger.id = 101
            hanger.type = Marker.MESH_RESOURCE
            hanger.action = Marker.ADD
            hanger.mesh_resource = self.hanger_mesh_path.as_uri()
            hanger.mesh_use_embedded_materials = False
            (
                hanger.pose.position.x,
                hanger.pose.position.y,
                hanger.pose.position.z,
            ) = self.hanger_placement["translation"]
            (
                hanger.pose.orientation.x,
                hanger.pose.orientation.y,
                hanger.pose.orientation.z,
                hanger.pose.orientation.w,
            ) = quaternion_from_rpy(*self.hanger_rpy)
            hanger.scale.x = hanger.scale.y = hanger.scale.z = self.hanger_placement["scale"]
            hanger.color.r, hanger.color.g, hanger.color.b, hanger.color.a = 0.15, 0.72, 0.95, 1.0
            markers.append(hanger)
        self.publisher.publish(MarkerArray(markers=markers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--hanger-mesh", default=None)
    for name, default in (
        ("x", 0.0), ("y", 0.0), ("z", 1.4),
        ("roll", 0.0), ("pitch", 0.0), ("yaw", 0.0),
    ):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()

    mesh_path = Path(args.mesh).expanduser().resolve()
    if not mesh_path.is_file() or mesh_path.suffix.lower() != ".stl":
        raise ValueError("The product model must be an existing STL file.")

    initial_position = (args.x, args.y, args.z)
    rpy = tuple(math.radians(value) for value in (args.roll, args.pitch, args.yaw))
    if not all(math.isfinite(value) for value in initial_position + rpy):
        raise ValueError("The requested world pose must contain finite values.")

    vertices = read_stl_vertices(mesh_path)
    placement = calculate_world_placement(vertices, initial_position, rpy)
    print("PUMP PRODUCT STL PLACEMENT", flush=True)
    print("World frame: world", flush=True)
    print("STL vertex count: " + str(len(vertices)), flush=True)
    print(
        "Detected STL scale: "
        + ("millimeters to meters (0.001)" if placement["scale"] == 0.001 else "meters (1.0)"),
        flush=True,
    )
    print(
        "Highest point after rotation: "
        + ", ".join(f"{value:.6f}" for value in placement["highest_local_rotated"]),
        flush=True,
    )
    print(
        "Applied world translation: "
        + ", ".join(f"{value:.6f}" for value in placement["translation"]),
        flush=True,
    )
    print(
        "PRODUCT CENTER IN WORLD (m): "
        + ", ".join(f"{value:.6f}" for value in placement["center"]),
        flush=True,
    )
    print("Hook point aligned to world X=0.000000, Y=0.000000, Z=1.400000 m.", flush=True)

    hanger_mesh_path = Path(args.hanger_mesh).expanduser().resolve() if args.hanger_mesh else None
    if hanger_mesh_path is not None and not hanger_mesh_path.is_file():
        raise FileNotFoundError("The hanger STL does not exist: " + str(hanger_mesh_path))

    rclpy.init()
    node = None
    try:
        node = PumpProductVisualizer(mesh_path, placement, rpy, hanger_mesh_path)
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
