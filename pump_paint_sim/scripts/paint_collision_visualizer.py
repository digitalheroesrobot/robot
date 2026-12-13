
#!/usr/bin/env python3

import argparse
import csv
import json
import math
import sys
import time

from pathlib import Path

import trimesh
import rclpy

from rclpy.node import Node

from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy
)

from geometry_msgs.msg import Point, Pose
from visualization_msgs.msg import Marker, MarkerArray
from shape_msgs.msg import Mesh, MeshTriangle
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene



# ==================================================
# 1. CONFIGURATION
# ==================================================

# CSV trajectories remain in the robot base frame; the shared product pose is in World.
REFERENCE_FRAME = "openarmx_body_link0"
PRODUCT_FRAME = "world"

# Default product center position in World (meters)
PRODUCT_POSITION = (
    0.0, 0.001, 1.2
)
# 0.283423436, 0.227139253, 0.185159724
# Product orientation (degrees)
PRODUCT_RPY = (
    -71.85,
    -23.82,
    180.0
)

# CSV coordinates: m -> m
CSV_POSITION_SCALE = 1

# Original STL scale
VISUAL_MESH_SCALE = 0.001

# Visualization topic
VISUALIZATION_TOPIC = "/paint_visualization"

MESH_SCALE = 0.001
COLLISION_OBJECT_ID = "pump_collision"
APPLY_SCENE_SERVICE = "/apply_planning_scene"



# ==================================================
# 2. QUATERNION FUNCTIONS
# ==================================================

def quaternion_from_rpy(roll_deg, pitch_deg, yaw_deg):

    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)

    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)

    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)

    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)

    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy
    )


def quaternion_multiply(a, b):

    ax, ay, az, aw = a
    bx, by, bz, bw = b

    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz
    )


def normalize_quaternion(q):

    norm = math.sqrt(sum(v * v for v in q))

    if norm < 1e-12:
        raise ValueError("Invalid quaternion")

    return tuple(v / norm for v in q)


Q_BODY_PRODUCT = normalize_quaternion(
    quaternion_from_rpy(*PRODUCT_RPY)
)


# ==================================================
# 3. CSV READER
# ==================================================

def read_csv_points(csv_path):

    points = []

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        sample = f.read(2048)
        f.seek(0)

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t"
            )
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(
            f,
            dialect=dialect
        )

        if not reader.fieldnames:
            raise ValueError("CSV header not found")

        reader.fieldnames = [
            name.strip().lower()
            for name in reader.fieldnames
        ]

        required = {
            "x", "y", "z",
            "qx", "qy", "qz", "qw",
            "group_id"
        }

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                "Missing CSV columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            if not row or not row.get("x"):
                continue

            points.append({

                # CSV mm -> m
                "x": float(row["x"]) * CSV_POSITION_SCALE,
                "y": float(row["y"]) * CSV_POSITION_SCALE,
                "z": float(row["z"]) * CSV_POSITION_SCALE,

                "qx": float(row["qx"]),
                "qy": float(row["qy"]),
                "qz": float(row["qz"]),
                "qw": float(row["qw"]),

                "group_id": str(
                    row["group_id"]
                ).strip()

            })

    if not points:
        raise ValueError("No CSV path points")

    return points


# ==================================================
# 4. MESH VALIDATION
# ==================================================

def load_mesh(mesh_path, process):

    mesh = trimesh.load(
        str(mesh_path),
        force="mesh",
        process=process
    )

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(
            f"Mesh loading failed: {mesh_path}"
        )

    if len(mesh.vertices) == 0:
        raise ValueError(
            f"Mesh has no vertices: {mesh_path}"
        )

    if len(mesh.faces) == 0:
        raise ValueError(
            f"Mesh has no triangles: {mesh_path}"
        )

    if not mesh.is_winding_consistent:
        raise ValueError(
            f"Inconsistent triangle winding: {mesh_path}"
        )

    return mesh


# ==================================================
# 5. MAIN NODE
# ==================================================

class PaintVisualizer(Node):

    def __init__(
        self,
        visual_mesh_path,
        collision_mesh_path,
        csv_path=None,
        product_position=PRODUCT_POSITION,
        product_rpy=PRODUCT_RPY,
        snapshot_file="/tmp/openarmx_paint_visualization_snapshot.json",
        node_name="paint_collision_visualizer",
        additional_scene_services=(),
        hide_product=False,
        disable_collision_object=False,
        product_pose_is_mesh_origin=True,
        collision_ack_file="/tmp/openarmx_product_collision_scene_ack.json",
        collision_only=False,
    ):

        super().__init__(node_name)

        # ------------------------------------------
        # File validation
        # ------------------------------------------

        self.mesh_path = Path(visual_mesh_path).resolve()
        self.collision_mesh_path = (
            Path(collision_mesh_path).resolve()
            if collision_mesh_path else None
        )
        self.csv_path = Path(csv_path).resolve() if csv_path else None
        self.product_position = tuple(float(value) for value in product_position)
        self.product_quaternion = normalize_quaternion(
            quaternion_from_rpy(*product_rpy)
        )
        self.snapshot_file = Path(snapshot_file)
        self.snapshot_mtime = None
        self.snapshot_sequence = None
        self.hide_product = bool(hide_product)
        self.disable_collision_object = bool(disable_collision_object)
        self.product_pose_is_mesh_origin = bool(product_pose_is_mesh_origin)
        self.collision_ack_file = Path(collision_ack_file)
        self.collision_only = bool(collision_only)
        self.show_trajectories = False
        self.additional_scene_services = tuple(additional_scene_services)

        required_paths = [self.mesh_path]
        if not self.disable_collision_object and self.collision_mesh_path is not None:
            required_paths.append(self.collision_mesh_path)
        if self.csv_path is not None:
            required_paths.append(self.csv_path)
        for path in required_paths:

            if not path.is_file():
                raise FileNotFoundError(str(path))

        # ------------------------------------------
        # CSV
        # ------------------------------------------

        self.points = (
            read_csv_points(str(self.csv_path))
            if self.csv_path is not None else []
        )
        if self.csv_path is not None:
            self.get_logger().info(
                f"CSV points loaded: {len(self.points)}"
            )
        else:
            self.get_logger().info("STL-only visualization mode; no CSV path loaded.")

        # ------------------------------------------
        # Original Visual STL
        # ------------------------------------------

        self.stl_mesh = load_mesh(
            self.mesh_path,
            process=False
        )
        mesh_center_mm = self.stl_mesh.bounds.mean(axis=0)
        self.mesh_center_m = tuple(float(value * MESH_SCALE) for value in mesh_center_mm)
        if not self.product_pose_is_mesh_origin:
            self.stl_mesh.vertices -= mesh_center_mm

        self.get_logger().info(
            f"Visual triangles: {len(self.stl_mesh.faces)}"
        )

        self.collision_stl_mesh = None
        if not self.disable_collision_object and self.collision_mesh_path is not None:
            self.collision_stl_mesh = trimesh.load(
                str(self.collision_mesh_path),
                force="mesh",
                process=True,
            )
            if not isinstance(self.collision_stl_mesh, trimesh.Trimesh):
                raise ValueError("Collision STL loading failed")
            if len(self.collision_stl_mesh.vertices) == 0 or len(self.collision_stl_mesh.faces) == 0:
                raise ValueError("Collision STL has no geometry")
            if not self.product_pose_is_mesh_origin:
                self.collision_stl_mesh.vertices -= mesh_center_mm
            self.get_logger().info(
                f"Collision triangles: {len(self.collision_stl_mesh.faces)}"
            )
        self.get_logger().info(
            f"STL FILE: {self.mesh_path}; frame={PRODUCT_FRAME}; "
            f"native_bounds_min={self.stl_mesh.bounds[0].tolist()}; "
            f"native_bounds_max={self.stl_mesh.bounds[1].tolist()}; "
            f"mesh_scale={MESH_SCALE:.9f}"
        )
        self.get_logger().info(
            f"STL FILE ORIGIN IN {PRODUCT_FRAME} FRAME: "
            f"XYZ=({self.product_position[0]:.6f}, "
            f"{self.product_position[1]:.6f}, {self.product_position[2]:.6f}) m; "
            f"RPY=({product_rpy[0]:.3f}, {product_rpy[1]:.3f}, {product_rpy[2]:.3f}) deg"
        )

        # ------------------------------------------
        # RViz publisher
        # ------------------------------------------

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        self.marker_pub = self.create_publisher(
            MarkerArray,
            VISUALIZATION_TOPIC,
            qos
        )

        self.scene_clients = [] if self.disable_collision_object else [
            self.create_client(ApplyPlanningScene, service_name)
            for service_name in (APPLY_SCENE_SERVICE, *self.additional_scene_services)
        ]
        self.collision_registered = False
        self.collision_pending = 0
        self.collision_pending_success = True
        self.collision_request_success_services = set()
        self.collision_registered_services = set()
        self.collision_pose_dirty = True
        self.collision_pose_revision = 0
        self.collision_request_revision = -1
        self.collision_request_snapshot_sequence = -1
        self.service_wait_logged = False
        self.collision_timer = None if self.disable_collision_object else self.create_timer(
            0.1,
            self.register_collision_object,
        )

        # ------------------------------------------
        # Initial visualization
        # ------------------------------------------

        self.publish_visualization()

        self.visualization_timer = self.create_timer(
            1.0,
            self.publish_visualization
        )
        self.snapshot_timer = self.create_timer(
            0.05,
            self.refresh_dynamic_snapshot
        )

        self.get_logger().info(
            "CSV path visualizer initialized; "
            + (
                "MoveIt collision registration is enabled."
                if not self.disable_collision_object and self.collision_stl_mesh is not None
                else "MoveIt collision registration is disabled."
            )
        )



    def _rotate_mesh_center(self):
        x, y, z, w = self.product_quaternion
        vx, vy, vz = self.mesh_center_m
        return (
            (1.0 - 2.0 * (y * y + z * z)) * vx
            + 2.0 * (x * y - z * w) * vy
            + 2.0 * (x * z + y * w) * vz,
            2.0 * (x * y + z * w) * vx
            + (1.0 - 2.0 * (x * x + z * z)) * vy
            + 2.0 * (y * z - x * w) * vz,
            2.0 * (x * z - y * w) * vx
            + 2.0 * (y * z + x * w) * vy
            + (1.0 - 2.0 * (x * x + y * y)) * vz,
        )

    def create_collision_object(self):
        collision_object = CollisionObject()
        collision_object.header.frame_id = PRODUCT_FRAME
        collision_object.header.stamp = self.get_clock().now().to_msg()
        collision_object.id = COLLISION_OBJECT_ID

        pose = Pose()
        if self.product_pose_is_mesh_origin:
            pose.position.x = self.product_position[0]
            pose.position.y = self.product_position[1]
            pose.position.z = self.product_position[2]
        else:
            center_offset = self._rotate_mesh_center()
            pose.position.x = self.product_position[0] - center_offset[0]
            pose.position.y = self.product_position[1] - center_offset[1]
            pose.position.z = self.product_position[2] - center_offset[2]
        pose.orientation.x = self.product_quaternion[0]
        pose.orientation.y = self.product_quaternion[1]
        pose.orientation.z = self.product_quaternion[2]
        pose.orientation.w = self.product_quaternion[3]
        collision_object.mesh_poses.append(pose)

        collision_mesh = Mesh()
        for vertex in self.collision_stl_mesh.vertices:
            point = Point()
            point.x = float(vertex[0] * MESH_SCALE)
            point.y = float(vertex[1] * MESH_SCALE)
            point.z = float(vertex[2] * MESH_SCALE)
            collision_mesh.vertices.append(point)

        for face in self.collision_stl_mesh.faces:
            triangle = MeshTriangle()
            triangle.vertex_indices = [
                int(face[0]),
                int(face[1]),
                int(face[2]),
            ]
            collision_mesh.triangles.append(triangle)

        collision_object.meshes.append(collision_mesh)
        collision_object.operation = CollisionObject.ADD
        return collision_object

    def register_collision_object(self):
        if self.collision_pending:
            return
        ready_service_names = {
            client.srv_name
            for client in self.scene_clients
            if client.service_is_ready()
        }
        lost_services = self.collision_registered_services - ready_service_names
        if lost_services:
            self.collision_registered_services.difference_update(lost_services)
            self.collision_pose_dirty = True
            self.get_logger().warning(
                "MoveIt planning-scene service restarted; re-registering product collision geometry: "
                + ", ".join(sorted(lost_services))
            )
            try:
                self.collision_ack_file.unlink(missing_ok=True)
            except OSError as error:
                self.get_logger().warning(
                    f"Could not clear stale collision acknowledgement: {error}"
                )
        if not self.collision_pose_dirty:
            return
        ready_clients = [
            client for client in self.scene_clients
            if client.srv_name in ready_service_names
            and client.srv_name not in self.collision_registered_services
        ]
        waiting = [client.srv_name for client in self.scene_clients if not client.service_is_ready()]
        if waiting and not self.service_wait_logged:
            self.get_logger().warning(
                "MoveIt scene services not ready; registering the product in available scenes: "
                + ", ".join(waiting)
            )
            self.service_wait_logged = True
        elif not waiting:
            self.service_wait_logged = False
        if not ready_clients:
            if self.collision_registered_services:
                self.collision_request_success_services = set(
                    self.collision_registered_services
                )
                self.collision_request_snapshot_sequence = (
                    -1 if self.snapshot_sequence is None else int(self.snapshot_sequence)
                )
                self.write_collision_acknowledgement()
            self.collision_pose_dirty = bool(
                {client.srv_name for client in self.scene_clients}
                - self.collision_registered_services
            )
            return

        self.collision_pending = len(ready_clients)
        self.collision_pending_success = True
        self.collision_request_success_services = set()
        self.collision_request_revision = self.collision_pose_revision
        self.collision_request_snapshot_sequence = (
            -1 if self.snapshot_sequence is None else int(self.snapshot_sequence)
        )
        for client in ready_clients:
            try:
                scene = PlanningScene()
                scene.is_diff = True
                scene.robot_state.is_diff = True
                scene.world.collision_objects.append(self.create_collision_object())
                request = ApplyPlanningScene.Request()
                request.scene = scene
                future = client.call_async(request)
                future.add_done_callback(
                    lambda result, service_name=client.srv_name:
                    self.collision_result(result, service_name)
                )
            except Exception as error:
                self.get_logger().error(
                    f"Collision registration error for {client.srv_name}: {error}"
                )
                self.collision_pending_success = False
                self.collision_pending = max(0, self.collision_pending - 1)
        if self.collision_pending == 0:
            self.collision_pose_dirty = True

    def collision_result(self, future, service_name):
        try:
            result = future.result()
            if result.success:
                if self.collision_request_revision == self.collision_pose_revision:
                    self.collision_request_success_services.add(service_name)
                    self.collision_registered_services.add(service_name)
            else:
                self.collision_pending_success = False
                self.get_logger().error(
                    f"MoveIt rejected the robot-local product collision object: {service_name}"
                )
        except Exception as error:
            self.collision_pending_success = False
            self.get_logger().error(
                f"MoveIt service response error for {service_name}: {error}"
            )
        finally:
            self.collision_pending = max(0, self.collision_pending - 1)
            if self.collision_pending == 0:
                all_services = {client.srv_name for client in self.scene_clients}
                all_registered = all_services.issubset(
                    self.collision_registered_services
                )
                first_registration = all_registered and not self.collision_registered
                self.collision_registered = self.collision_registered or all_registered
                self.collision_pose_dirty = (
                    not all_registered
                    or self.collision_request_revision != self.collision_pose_revision
                )
                self.collision_request_success_services = set(
                    self.collision_registered_services
                )
                self.write_collision_acknowledgement()
                if first_registration:
                    self.get_logger().info(
                        "Robot-local product collision geometry registered in the selected robot planning scene."
                    )
                if all_registered and self.collision_timer is not None:
                    self.collision_timer.cancel()
                    self.collision_timer = None

    def write_collision_acknowledgement(self):
        sequence = self.collision_request_snapshot_sequence
        if sequence < 0 and self.snapshot_file.is_file():
            try:
                snapshot = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
                if snapshot.get("frame_id") == PRODUCT_FRAME:
                    sequence = int(snapshot.get("sequence", -1))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        payload = {
            "sequence": int(sequence),
            "position": [float(value) for value in self.product_position],
            "scene_services": sorted(self.collision_request_success_services),
            "acknowledged_wall_time": time.time(),
        }
        ack_path = self.collision_ack_file
        temporary = ack_path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            temporary.replace(ack_path)
        except OSError as error:
            self.get_logger().error(f"Could not write collision scene acknowledgement: {error}")

    def refresh_dynamic_snapshot(self):
        """Refresh RViz-only product pose and CSV path from the accepted work snapshot."""
        try:
            if not self.snapshot_file.is_file():
                return
            modified = self.snapshot_file.stat().st_mtime_ns
            if modified == self.snapshot_mtime:
                return
            snapshot = json.loads(self.snapshot_file.read_text(encoding="utf-8"))
            if snapshot.get("frame_id") != PRODUCT_FRAME:
                raise ValueError("Snapshot frame does not match the robot base frame")
            csv_path_value = snapshot.get("csv_path")
            csv_path = None if self.collision_only else (
                Path(csv_path_value).resolve()
                if csv_path_value else self.csv_path
            )
            position = tuple(float(value) for value in snapshot["position"])
            rpy = tuple(float(value) for value in snapshot["rpy"])
            if len(position) != 3 or len(rpy) != 3:
                raise ValueError("Invalid product pose dimensions")
            if not all(math.isfinite(value) for value in position + rpy):
                raise ValueError("Non-finite product pose")
            if csv_path is not None and not csv_path.is_file():
                raise FileNotFoundError(str(csv_path))
            points = (
                read_csv_points(str(csv_path))
                if csv_path is not None and csv_path != self.csv_path
                else self.points
            )
            quaternion = normalize_quaternion(quaternion_from_rpy(*rpy))
            pose_changed = (
                any(abs(a - b) > 1e-5 for a, b in zip(self.product_position, position))
                or abs(sum(a * b for a, b in zip(self.product_quaternion, quaternion))) < 0.9999999
            )
            path_changed = csv_path != self.csv_path
            if path_changed:
                self.points = points
                self.csv_path = csv_path
            if pose_changed:
                self.product_position = position
                self.product_quaternion = quaternion
            # Snapshot polling updates RViz display only. The registered
            # collision mesh is moved explicitly immediately before each run.
            self.snapshot_mtime = modified
            self.snapshot_sequence = int(snapshot["sequence"])
            self.publish_visualization()
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            # Snapshot refresh is RViz-only; skip this frame without flooding runtime logs.
            return

    # ==================================================
    # 9. RVIZ VISUALIZATION
    # ==================================================

    def _read_trajectory_visibility(self):
        try:
            with open("/tmp/openarmx_trajectory_visibility", "r", encoding="utf-8") as stream:
                return stream.read().strip() == "1"
        except OSError:
            return False

    def publish_visualization(self):

        self.show_trajectories = self._read_trajectory_visibility()
        array = MarkerArray()

        # Clear only this node's CSV marker IDs. A global DELETEALL would
        # also erase the independently managed Load STL product marker.
        if self.points:
            marker_groups = {}
            for item in self.points:
                marker_groups.setdefault(item["group_id"], []).append(item)
            for group_index, (group_id, group_points) in enumerate(marker_groups.items()):
                for namespace in (
                    "paint_path_" + group_id,
                    "paint_waypoints_" + group_id,
                    "tcp_orientation_" + group_id,
                ):
                    marker = Marker()
                    marker.header.frame_id = REFERENCE_FRAME
                    marker.header.stamp = self.get_clock().now().to_msg()
                    marker.ns = namespace
                    marker.action = Marker.DELETE
                    if namespace.startswith("tcp_orientation_"):
                        arrow_step = max(1, len(group_points) // 30)
                        for point_index in range(0, len(group_points), arrow_step):
                            marker.id = point_index
                            array.markers.append(marker)
                            marker = Marker()
                            marker.header.frame_id = REFERENCE_FRAME
                            marker.header.stamp = self.get_clock().now().to_msg()
                            marker.ns = namespace
                            marker.action = Marker.DELETE
                    else:
                        marker.id = group_index
                        array.markers.append(marker)

        # ------------------------------------------
        # Original product visualization
        # ------------------------------------------

        # mesh = Marker()

        # mesh.header.frame_id = REFERENCE_FRAME

        # mesh.header.stamp = (
        #     self.get_clock().now().to_msg()
        # )

        # mesh.ns = "pump"
        # mesh.id = 0

        # mesh.type = Marker.MESH_RESOURCE
        # mesh.action = Marker.ADD

        # mesh.mesh_resource = self.mesh_path.as_uri()

        # mesh.mesh_use_embedded_materials = False

        # mesh.pose.position.x = PRODUCT_POSITION[0]
        # mesh.pose.position.y = PRODUCT_POSITION[1]
        # mesh.pose.position.z = PRODUCT_POSITION[2]

        # mesh.pose.orientation.x = Q_BODY_PRODUCT[0]
        # mesh.pose.orientation.y = Q_BODY_PRODUCT[1]
        # mesh.pose.orientation.z = Q_BODY_PRODUCT[2]
        # mesh.pose.orientation.w = Q_BODY_PRODUCT[3]

        # mesh.scale.x = VISUAL_MESH_SCALE
        # mesh.scale.y = VISUAL_MESH_SCALE
        # mesh.scale.z = VISUAL_MESH_SCALE

        # mesh.color.r = 0.65
        # mesh.color.g = 0.68
        # mesh.color.b = 0.72
        # mesh.color.a = 1.0

        # array.markers.append(mesh)

        # ------------------------------------------
        # Product visual mesh
        # ------------------------------------------

        if not self.hide_product:
            product = Marker()
            product.header.frame_id = PRODUCT_FRAME
            product.header.stamp = self.get_clock().now().to_msg()
            product.ns = "pump_product"
            product.id = 0
            product.type = Marker.MESH_RESOURCE
            product.action = Marker.ADD
            product.mesh_resource = self.mesh_path.as_uri()
            product.mesh_use_embedded_materials = False
            if self.product_pose_is_mesh_origin:
                product.pose.position.x = self.product_position[0]
                product.pose.position.y = self.product_position[1]
                product.pose.position.z = self.product_position[2]
            else:
                center_offset = self._rotate_mesh_center()
                product.pose.position.x = self.product_position[0] - center_offset[0]
                product.pose.position.y = self.product_position[1] - center_offset[1]
                product.pose.position.z = self.product_position[2] - center_offset[2]
            product.pose.orientation.x = self.product_quaternion[0]
            product.pose.orientation.y = self.product_quaternion[1]
            product.pose.orientation.z = self.product_quaternion[2]
            product.pose.orientation.w = self.product_quaternion[3]
            product.scale.x = VISUAL_MESH_SCALE
            product.scale.y = VISUAL_MESH_SCALE
            product.scale.z = VISUAL_MESH_SCALE
            product.color.r = 0.65
            product.color.g = 0.68
            product.color.b = 0.72
            product.color.a = 1.0
            array.markers.append(product)

        # ------------------------------------------
        # CSV groups
        # ------------------------------------------

        groups = {}

        for item in self.points:

            group = item["group_id"]

            position = (
                item["x"],
                item["y"],
                item["z"]
            )

            orientation = normalize_quaternion((
                item["qx"],
                item["qy"],
                item["qz"],
                item["qw"]
            ))

            groups.setdefault(
                group,
                []
            ).append(
                (position, orientation)
            )

        colors = [
            (1.0, 0.15, 0.1),
            (0.1, 0.8, 1.0),
            (0.2, 1.0, 0.25),
            (1.0, 0.7, 0.1),
            (0.8, 0.2, 1.0)
        ]

        # ------------------------------------------
        # Draw paths and TCP arrows
        # ------------------------------------------

        if self.show_trajectories:
            for group_index, (group_id, path) in enumerate(
                groups.items()
            ):

                color = colors[
                    group_index % len(colors)
                ]

                # Path
                line = Marker()

                line.header.frame_id = REFERENCE_FRAME
                line.header.stamp = (
                    self.get_clock().now().to_msg()
                )

                line.ns = "paint_path_" + group_id
                line.id = group_index

                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD

                line.scale.x = 0.002

                line.color.r = color[0]
                line.color.g = color[1]
                line.color.b = color[2]
                line.color.a = 1.0

                for position, _ in path:

                    p = Point()

                    p.x, p.y, p.z = position

                    line.points.append(p)

                array.markers.append(line)

                # Green markers identify the individual CSV trajectory waypoints.
                waypoints = Marker()
                waypoints.header.frame_id = REFERENCE_FRAME
                waypoints.header.stamp = self.get_clock().now().to_msg()
                waypoints.ns = "paint_waypoints_" + group_id
                waypoints.id = group_index
                waypoints.type = Marker.SPHERE_LIST
                waypoints.action = Marker.ADD
                waypoints.scale.x = 0.006
                waypoints.scale.y = 0.006
                waypoints.scale.z = 0.006
                waypoints.color.r = 0.0
                waypoints.color.g = 1.0
                waypoints.color.b = 0.0
                waypoints.color.a = 1.0
                for position, _ in path:
                    waypoint = Point()
                    waypoint.x, waypoint.y, waypoint.z = position
                    waypoints.points.append(waypoint)
                array.markers.append(waypoints)

                # TCP arrows
                arrow_step = max(
                    1,
                    len(path) // 30
                )

                for point_index in range(
                    0,
                    len(path),
                    arrow_step
                ):

                    position, orientation = path[point_index]

                    arrow = Marker()

                    arrow.header.frame_id = REFERENCE_FRAME
                    arrow.header.stamp = (
                        self.get_clock().now().to_msg()
                    )

                    arrow.ns = "tcp_orientation_" + group_id
                    arrow.id = point_index

                    arrow.type = Marker.ARROW
                    arrow.action = Marker.ADD

                    arrow.pose.position.x = position[0]
                    arrow.pose.position.y = position[1]
                    arrow.pose.position.z = position[2]

                    # Arrow display correction
                    correction = (
                        0.0,
                        -math.sin(math.pi / 4.0),
                        0.0,
                        math.cos(math.pi / 4.0)
                    )

                    q = normalize_quaternion(
                        quaternion_multiply(
                            orientation,
                            correction
                        )
                    )

                    arrow.pose.orientation.x = q[0]
                    arrow.pose.orientation.y = q[1]
                    arrow.pose.orientation.z = q[2]
                    arrow.pose.orientation.w = q[3]

                    arrow.scale.x = 0.025
                    arrow.scale.y = 0.0025
                    arrow.scale.z = 0.0025

                    arrow.color.r = color[0]
                    arrow.color.g = color[1]
                    arrow.color.b = color[2]
                    arrow.color.a = 1.0

                    array.markers.append(arrow)

        self.marker_pub.publish(array)


# ==================================================
# 10. MAIN
# ==================================================

def main():

    global REFERENCE_FRAME, PRODUCT_FRAME, VISUALIZATION_TOPIC, COLLISION_OBJECT_ID, APPLY_SCENE_SERVICE
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mesh",
        required=True,
        help="Original visualization STL"
    )

    parser.add_argument(
        "--collision-mesh",
        default=None,
        help="Optional collision STL; unused when collision registration is disabled"
    )

    parser.add_argument(
        "--csv",
        default=None,
        help="Optional TCP path CSV"
    )
    parser.add_argument(
        "--product-position",
        nargs=3,
        type=float,
        default=PRODUCT_POSITION,
        metavar=("X", "Y", "Z"),
        help="Product position in the robot base frame, meters",
    )
    parser.add_argument(
        "--snapshot-file",
        default="/tmp/openarmx_paint_visualization_snapshot.json",
        help="Optional RViz-only dynamic work snapshot JSON file",
    )
    parser.add_argument("--reference-frame", default=REFERENCE_FRAME)
    parser.add_argument("--product-frame", default=PRODUCT_FRAME)
    parser.add_argument("--visualization-topic", default=VISUALIZATION_TOPIC)
    parser.add_argument("--collision-object-id", default=COLLISION_OBJECT_ID)
    parser.add_argument("--apply-scene-service", default=APPLY_SCENE_SERVICE)
    parser.add_argument("--additional-scene-service", action="append", default=[])
    parser.add_argument("--hide-product", action="store_true")
    parser.add_argument("--disable-collision-object", action="store_true")
    parser.add_argument(
        "--collision-only", action="store_true",
        help="Manage a visualization-only product without loading CSV trajectories",
    )
    parser.add_argument(
        "--collision-ack-file",
        default="/tmp/openarmx_product_collision_scene_ack.json",
        help="Per-robot file written only after MoveIt accepts the collision object.",
    )
    parser.add_argument(
        "--product-pose-is-mesh-origin",
        action="store_true",
        help="Use the supplied product pose directly as the STL mesh origin.",
    )
    parser.add_argument("--node-name", default="paint_collision_visualizer")
    parser.add_argument(
        "--product-rpy",
        nargs=3,
        type=float,
        default=PRODUCT_RPY,
        metavar=("ROLL", "PITCH", "YAW"),
        help="Product orientation in degrees",
    )

    args = parser.parse_args()

    REFERENCE_FRAME = args.reference_frame
    PRODUCT_FRAME = args.product_frame
    VISUALIZATION_TOPIC = args.visualization_topic
    COLLISION_OBJECT_ID = args.collision_object_id
    APPLY_SCENE_SERVICE = args.apply_scene_service

    rclpy.init()

    node = None

    try:

        node = PaintVisualizer(
            args.mesh,
            args.collision_mesh,
            args.csv,
            args.product_position,
            args.product_rpy,
            args.snapshot_file,
            args.node_name,
            args.additional_scene_service,
            args.hide_product,
            args.disable_collision_object,
            args.product_pose_is_mesh_origin,
            args.collision_ack_file,
            args.collision_only,
        )

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    except Exception as e:

        print(
            f"ERROR: {e}",
            file=sys.stderr
        )

    finally:

        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":

    main()
