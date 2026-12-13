#!/usr/bin/env python3
"""Move the pre-registered shared product collision object to the latest STL pose."""

import argparse
import json
import math
from pathlib import Path

import rclpy
from rclpy.node import Node

import trimesh

from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import Mesh, MeshTriangle


class SharedProductPoseUpdater(Node):
    def __init__(self, snapshot_path, service_name, mesh_path):
        super().__init__("shared_product_collision_pose_updater")
        self.snapshot_path = Path(snapshot_path).expanduser().resolve()
        self.mesh_path = Path(mesh_path).expanduser().resolve()
        get_service = service_name.replace("apply_planning_scene", "get_planning_scene")
        self.apply_client = self.create_client(ApplyPlanningScene, service_name)
        self.scene_client = self.create_client(GetPlanningScene, get_service)

    def _read_pose(self):
        payload = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        if payload.get("frame_id") != "world":
            raise ValueError("The shared product snapshot must use the world frame.")
        position = tuple(float(value) for value in payload["position"])
        rpy = tuple(math.radians(float(value)) for value in payload["rpy"])
        if len(position) != 3 or len(rpy) != 3:
            raise ValueError("The shared product pose must contain XYZ and RPY values.")
        if not all(math.isfinite(value) for value in position + rpy):
            raise ValueError("The shared product pose contains non-finite values.")
        roll, pitch, yaw = rpy
        cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
        cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
        cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = position
        pose.orientation.x = sr * cp * cy - cr * sp * sy
        pose.orientation.y = cr * sp * cy + sr * cp * sy
        pose.orientation.z = cr * cp * sy - sr * sp * cy
        pose.orientation.w = cr * cp * cy + sr * sp * sy
        return pose

    def _load_collision_mesh(self):
        if not self.mesh_path.is_file():
            raise FileNotFoundError(f"Product STL file does not exist: {self.mesh_path}")
        source_mesh = trimesh.load(str(self.mesh_path), force="mesh", process=True)
        if not isinstance(source_mesh, trimesh.Trimesh) or not len(source_mesh.faces):
            raise ValueError("Product STL does not contain a valid triangle mesh.")
        mesh = Mesh()
        for vertex in source_mesh.vertices:
            point = Point()
            point.x = float(vertex[0] * 0.001)
            point.y = float(vertex[1] * 0.001)
            point.z = float(vertex[2] * 0.001)
            mesh.vertices.append(point)
        for face in source_mesh.faces:
            triangle = MeshTriangle()
            triangle.vertex_indices = [int(face[0]), int(face[1]), int(face[2])]
            mesh.triangles.append(triangle)
        return mesh

    def update(self):
        if not self.scene_client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("MoveIt get_planning_scene service is unavailable.")
        if not self.apply_client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("MoveIt apply_planning_scene service is unavailable.")

        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene_future = self.scene_client.call_async(query)
        rclpy.spin_until_future_complete(self, scene_future, timeout_sec=3.0)
        if not scene_future.done():
            raise RuntimeError("Timed out checking the preloaded product collision object.")
        scene_result = scene_future.result()
        existing = None if scene_result is None else next(
            (item for item in scene_result.scene.world.collision_objects
             if item.id == "pump_collision"),
            None,
        )

        collision_object = CollisionObject()
        collision_object.header.frame_id = "world"
        collision_object.header.stamp = self.get_clock().now().to_msg()
        collision_object.id = "pump_collision"
        collision_object.mesh_poses.append(self._read_pose())
        if existing is not None and existing.meshes:
            collision_object.operation = CollisionObject.MOVE
            operation_name = "MOVE"
        else:
            collision_object.meshes.append(self._load_collision_mesh())
            collision_object.operation = CollisionObject.ADD
            operation_name = "ADD"

        update = ApplyPlanningScene.Request()
        update.scene = PlanningScene()
        update.scene.is_diff = True
        update.scene.robot_state.is_diff = True
        update.scene.world.collision_objects.append(collision_object)
        future = self.apply_client.call_async(update)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        if not future.done():
            raise RuntimeError("Timed out moving the shared product collision object.")
        result = future.result()
        if result is None or not result.success:
            raise RuntimeError("MoveIt rejected the shared product collision pose update.")

        verify = self.scene_client.call_async(query)
        rclpy.spin_until_future_complete(self, verify, timeout_sec=3.0)
        if not verify.done():
            raise RuntimeError("Timed out verifying the updated product collision object.")
        verified_scene = verify.result()
        verified = next(
            (item for item in verified_scene.scene.world.collision_objects
             if item.id == "pump_collision"),
            None,
        )
        if verified is None or not verified.meshes or not verified.mesh_poses:
            raise RuntimeError(
                "MoveIt does not contain a complete product collision mesh and pose."
            )
        expected_pose = collision_object.mesh_poses[0]
        actual_pose = verified.mesh_poses[0]
        position_error = math.sqrt(
            (actual_pose.position.x - expected_pose.position.x) ** 2
            + (actual_pose.position.y - expected_pose.position.y) ** 2
            + (actual_pose.position.z - expected_pose.position.z) ** 2
        )
        if position_error > 1e-4:
            raise RuntimeError(
                f"MoveIt product collision pose mismatch: {position_error:.6f} m."
            )
        self.get_logger().info(
            f"Shared product collision object {operation_name} verified in MoveIt "
            f"({len(verified.meshes[0].triangles)} triangles; "
            f"position error={position_error:.6f} m)."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-file", required=True)
    parser.add_argument("--service", required=True)
    parser.add_argument(
        "--mesh",
        default=str(Path(__file__).resolve().parents[1] / "meshes" / "pump_A.STL"),
    )
    args = parser.parse_args()
    rclpy.init()
    node = SharedProductPoseUpdater(args.snapshot_file, args.service, args.mesh)
    try:
        node.update()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"PRODUCT COLLISION POSE UPDATE FAILED: {error}", flush=True)
        raise SystemExit(1)
