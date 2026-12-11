#!/usr/bin/env python3
"""Publish the authoritative, read-only world-frame cell environment and product state."""

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from moveit_msgs.msg import CollisionObject, PlanningScene
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from shape_msgs.msg import SolidPrimitive
from visualization_msgs.msg import Marker, MarkerArray


MAX_CONVEYOR_SPEED = 0.03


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


class ConveyorWorldModel(Node):
    """Maintain one product state and one shared static collision environment."""

    def __init__(self):
        super().__init__("three_robot_conveyor_world_model")
        defaults = {
            "world_frame": "world",
            "wall_origin_x": 0.0,
            "wall_origin_y": 0.0,
            "wall_origin_z": 0.0,
            "wall_size_x": 5.1,
            "wall_thickness": 0.05,
            "wall_size_z": 2.2,
            "wall_color_r": 0.78,
            "wall_color_g": 0.80,
            "wall_color_b": 0.84,
            "wall_color_a": 0.65,
            "product_initial_x": -1.50,
            "product_initial_y": 0.0,
            "product_initial_z": 0.44,
            "product_roll": 0.0,
            "product_pitch": 0.0,
            "product_yaw": 0.0,
            "product_size_x": 0.25,
            "product_size_y": 0.15,
            "product_size_z": 0.10,
            "conveyor_center_x": 0.0,
            "conveyor_center_y": 0.0,
            "conveyor_center_z": 0.35,
            "conveyor_length": 4.0,
            "conveyor_width": 0.80,
            "conveyor_thickness": 0.08,
            "conveyor_speed": 0.03,
            "publish_rate": 20.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        values = {name: self.get_parameter(name).value for name in defaults}
        self.world_frame = str(values["world_frame"])
        if self.world_frame != "world":
            raise ValueError("world_frame is immutable and must be 'world'")

        numeric_names = set(defaults) - {"world_frame"}
        for name in numeric_names:
            values[name] = float(values[name])
            if not math.isfinite(values[name]):
                raise ValueError(name + " must be finite")

        self.wall_origin = (
            values["wall_origin_x"],
            values["wall_origin_y"],
            values["wall_origin_z"],
        )
        self.wall_size = (
            values["wall_size_x"],
            values["wall_thickness"],
            values["wall_size_z"],
        )
        for name, dimension in zip(
            ("wall_size_x", "wall_thickness", "wall_size_z"), self.wall_size
        ):
            if dimension <= 0.0:
                raise ValueError(name + " must be positive")
        self.wall_color = (
            values["wall_color_r"],
            values["wall_color_g"],
            values["wall_color_b"],
            values["wall_color_a"],
        )
        if any(channel < 0.0 or channel > 1.0 for channel in self.wall_color):
            raise ValueError("wall color channels must be between 0 and 1")

        self.speed = values["conveyor_speed"]
        if not 0.0 <= self.speed <= MAX_CONVEYOR_SPEED:
            raise ValueError("conveyor_speed must be between 0 and 0.03 m/s")

        for name in (
            "product_size_x", "product_size_y", "product_size_z",
            "conveyor_length", "conveyor_width", "conveyor_thickness",
            "publish_rate",
        ):
            if values[name] <= 0.0:
                raise ValueError(name + " must be positive")

        self.initial_x = values["product_initial_x"]
        self.initial_y = values["product_initial_y"]
        self.initial_z = values["product_initial_z"]
        self.product_orientation = quaternion_from_rpy(
            values["product_roll"], values["product_pitch"],
            values["product_yaw"],
        )
        self.product_size = (
            values["product_size_x"], values["product_size_y"],
            values["product_size_z"],
        )
        self.conveyor_center = (
            values["conveyor_center_x"], values["conveyor_center_y"],
            values["conveyor_center_z"],
        )
        self.conveyor_size = (
            values["conveyor_length"], values["conveyor_width"],
            values["conveyor_thickness"],
        )

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pose_publisher = self.create_publisher(
            PoseStamped, "/cell/product/pose", qos
        )
        self.twist_publisher = self.create_publisher(
            TwistStamped, "/cell/product/twist", qos
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, "/cell_visualization", qos
        )
        self.planning_scene_publisher = self.create_publisher(
            PlanningScene, "/planning_scene", qos
        )
        self.start_monotonic = time.monotonic()
        self.timer = self.create_timer(
            1.0 / values["publish_rate"], self.publish_state
        )
        self.publish_static_geometry()
        self.get_logger().info(
            "World wall and conveyor model ready; product moves only along world +X."
        )

    def make_wall_marker(self):
        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "environment_wall"
        marker.id = 2
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = self.wall_origin[0] + self.wall_size[0] / 2.0
        marker.pose.position.y = self.wall_origin[1]
        marker.pose.position.z = self.wall_origin[2] + self.wall_size[2] / 2.0
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = self.wall_size
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = self.wall_color
        return marker

    def publish_wall_collision(self):
        collision = CollisionObject()
        collision.header.frame_id = self.world_frame
        collision.id = "openarmx_environment_wall"

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = list(self.wall_size)

        pose = collision.primitive_poses.append
        from geometry_msgs.msg import Pose

        wall_pose = Pose()
        wall_pose.position.x = self.wall_origin[0] + self.wall_size[0] / 2.0
        wall_pose.position.y = self.wall_origin[1]
        wall_pose.position.z = self.wall_origin[2] + self.wall_size[2] / 2.0
        wall_pose.orientation.w = 1.0
        collision.primitives.append(box)
        collision.primitive_poses.append(wall_pose)
        collision.operation = CollisionObject.ADD

        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects.append(collision)
        self.planning_scene_publisher.publish(scene)

    def publish_static_geometry(self):
        conveyor = Marker()
        conveyor.header.frame_id = self.world_frame
        conveyor.header.stamp = self.get_clock().now().to_msg()
        conveyor.ns = "conveyor"
        conveyor.id = 0
        conveyor.type = Marker.CUBE
        conveyor.action = Marker.ADD
        conveyor.pose.position.x = self.conveyor_center[0]
        conveyor.pose.position.y = self.conveyor_center[1]
        conveyor.pose.position.z = self.conveyor_center[2]
        conveyor.pose.orientation.w = 1.0
        conveyor.scale.x, conveyor.scale.y, conveyor.scale.z = self.conveyor_size
        conveyor.color.r = 0.16
        conveyor.color.g = 0.18
        conveyor.color.b = 0.22
        conveyor.color.a = 0.85
        self.static_markers = [conveyor, self.make_wall_marker()]
        self.marker_publisher.publish(MarkerArray(markers=self.static_markers))
        self.publish_wall_collision()

    def publish_state(self):
        elapsed = max(0.0, time.monotonic() - self.start_monotonic)
        product_x = self.initial_x + self.speed * elapsed
        now = self.get_clock().now().to_msg()

        pose = PoseStamped()
        pose.header.frame_id = self.world_frame
        pose.header.stamp = now
        pose.pose.position.x = product_x
        pose.pose.position.y = self.initial_y
        pose.pose.position.z = self.initial_z
        (
            pose.pose.orientation.x,
            pose.pose.orientation.y,
            pose.pose.orientation.z,
            pose.pose.orientation.w,
        ) = self.product_orientation
        self.pose_publisher.publish(pose)

        twist = TwistStamped()
        twist.header = pose.header
        twist.twist.linear.x = self.speed
        self.twist_publisher.publish(twist)

        product = Marker()
        product.header = pose.header
        product.ns = "authoritative_product"
        product.id = 1
        product.type = Marker.CUBE
        product.action = Marker.ADD
        product.pose = pose.pose
        product.scale.x, product.scale.y, product.scale.z = self.product_size
        product.color.r = 0.95
        product.color.g = 0.48
        product.color.b = 0.08
        product.color.a = 1.0
        for marker in self.static_markers:
            marker.header.stamp = now
        self.marker_publisher.publish(
            MarkerArray(markers=self.static_markers + [product])
        )


def main():
    rclpy.init()
    node = None
    try:
        node = ConveyorWorldModel()
        rclpy.spin(node)
    except (KeyboardInterrupt, ValueError) as error:
        if isinstance(error, ValueError):
            print("Three-robot world model configuration error: " + str(error))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
