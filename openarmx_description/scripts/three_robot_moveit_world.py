#!/usr/bin/env python3
"""Register fixed cell obstacles in the combined three-robot MoveIt scene."""

import math
import time

import rclpy
from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool


class ThreeRobotMoveItWorld(Node):
    """Apply the wall and conveyor as world-frame MoveIt collision objects."""

    def __init__(self):
        super().__init__("three_robot_moveit_world")
        defaults = {
            "conveyor_center_x": 0.0,
            "conveyor_center_y": 0.0,
            "conveyor_center_z": 0.35,
            "conveyor_length": 4.0,
            "conveyor_width": 0.80,
            "conveyor_thickness": 0.08,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.values = {
            name: float(self.get_parameter(name).value)
            for name in defaults
        }
        if not all(math.isfinite(value) for value in self.values.values()):
            raise ValueError("All cell collision geometry values must be finite.")
        for name in (
            "wall_size_x", "wall_thickness", "wall_size_z",
            "conveyor_length", "conveyor_width", "conveyor_thickness",
        ):
            if self.values[name] <= 0.0:
                raise ValueError(name + " must be positive.")

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.ready_publisher = self.create_publisher(
            Bool, "/cell/moveit_world_ready", qos
        )
        self.client = self.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )
        self.get_scene_client = self.create_client(
            GetPlanningScene, "/get_planning_scene"
        )
        self.pending = False
        self.ready = False
        self.last_wait_log = 0.0
        self.timer = self.create_timer(1.0, self._try_register)
        self.get_logger().info(
            "MoveIt world-scene manager waiting for the combined move_group."
        )

    def _box(self, object_id, center, dimensions):
        collision = CollisionObject()
        collision.header.frame_id = "world"
        collision.header.stamp = self.get_clock().now().to_msg()
        collision.id = object_id
        collision.operation = CollisionObject.ADD
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = list(dimensions)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = center
        pose.orientation.w = 1.0
        collision.primitives.append(primitive)
        collision.primitive_poses.append(pose)
        return collision

    def _try_register(self):
        if self.ready or self.pending:
            return
        if (
            not self.client.service_is_ready()
            or not self.get_scene_client.service_is_ready()
        ):
            if time.monotonic() - self.last_wait_log >= 5.0:
                self.last_wait_log = time.monotonic()
                self.get_logger().info(
                    "Waiting for MoveIt planning-scene services."
                )
            return
        self.pending = True
        scene_request = GetPlanningScene.Request()
        scene_request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        future = self.get_scene_client.call_async(scene_request)
        future.add_done_callback(self._on_current_scene)

    def _on_current_scene(self, future):
        try:
            response = future.result()
            world_ids = {item.id for item in response.scene.world.collision_objects}
        except Exception as error:
            self.pending = False
            self.get_logger().error(f"Could not inspect the current MoveIt world: {error}")
            return
        if "openarmx_environment_wall" not in world_ids:
            self.pending = False
            self.get_logger().info("Waiting for the existing world-model wall collision object.")
            return
        self._apply_conveyor_collision()

    def _apply_conveyor_collision(self):
        conveyor_center = (
            self.values["conveyor_center_x"],
            self.values["conveyor_center_y"],
            self.values["conveyor_center_z"],
        )
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [
            self._box(
                "three_robot_cell_conveyor",
                conveyor_center,
                (
                    self.values["conveyor_length"],
                    self.values["conveyor_width"],
                    self.values["conveyor_thickness"],
                ),
            )
        ]
        request = ApplyPlanningScene.Request()
        request.scene = scene
        future = self.client.call_async(request)
        future.add_done_callback(self._on_applied)

    def _on_applied(self, future):
        self.pending = False
        try:
            response = future.result()
            if not response.success:
                self.get_logger().error(
                    "MoveIt rejected the conveyor collision object; retrying."
                )
                return
        except Exception as error:
            self.get_logger().error(
                f"MoveIt world-scene registration failed: {error}"
            )
            return
        self.ready = True
        message = Bool()
        message.data = True
        self.ready_publisher.publish(message)
        self.timer.cancel()
        self.get_logger().info(
            "THREE_ROBOT_MOVEIT_WORLD_READY: wall and conveyor collision objects registered."
        )


def main():
    rclpy.init()
    node = ThreeRobotMoveItWorld()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
