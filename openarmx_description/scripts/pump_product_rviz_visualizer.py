#!/usr/bin/env python3
"""Place a selected STL model in the immutable world frame and publish it to RViz."""

import argparse
import math
import re
import struct
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose
from shape_msgs.msg import Mesh, MeshTriangle
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene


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
        self.hanger_placement = None
        self.hanger_triangles = None
        self.scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.hanger_collision_pending = False
        self.hanger_collision_registered = False
        if hanger_mesh_path is not None:
            self.hanger_triangles = read_stl_triangles(hanger_mesh_path)
            hanger_vertices = [v for tri in self.hanger_triangles for v in tri]
            self.hanger_placement = calculate_world_placement(hanger_vertices, TARGET, rpy)
            self.hanger_collision_timer = self.create_timer(0.5, self.register_hanger_collision)
            self.get_logger().info("HANGER HOOK POINT ALIGNED TO PRODUCT TOP: (0, 0, 1.4) m")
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

    def register_hanger_collision(self):
        if self.hanger_mesh_path is None or self.hanger_collision_pending or self.hanger_collision_registered:
            return
        if not self.scene_client.service_is_ready():
            return
        collision = CollisionObject()
        collision.header.frame_id = "world"
        collision.header.stamp = self.get_clock().now().to_msg()
        collision.id = "openarmx_hanger"
        collision.operation = CollisionObject.ADD
        mesh = Mesh()
        scale = self.hanger_placement["scale"]
        for triangle in self.hanger_triangles:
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
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = self.hanger_placement["translation"]
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quaternion_from_rpy(*self.rpy)
        collision.meshes.append(mesh)
        collision.mesh_poses.append(pose)
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects.append(collision)
        request = ApplyPlanningScene.Request()
        request.scene = scene
        self.hanger_collision_pending = True
        future = self.scene_client.call_async(request)
        future.add_done_callback(self.hanger_collision_result)

    def hanger_collision_result(self, future):
        self.hanger_collision_pending = False
        try:
            result = future.result()
            if result.success:
                self.hanger_collision_registered = True
                self.get_logger().info("HANGER COLLISION OBJECT REGISTERED: openarmx_hanger in world.")
            else:
                self.get_logger().error("MoveIt rejected the hanger collision object.")
        except Exception as error:
            self.get_logger().error(f"Hanger collision registration failed: {error}")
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
            hanger.pose.position.x, hanger.pose.position.y, hanger.pose.position.z = self.hanger_placement["translation"]
            hanger.pose.orientation.x, hanger.pose.orientation.y, hanger.pose.orientation.z, hanger.pose.orientation.w = quaternion_from_rpy(*self.rpy)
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
