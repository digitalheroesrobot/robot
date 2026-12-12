#!/usr/bin/env python3
"""Publish the world-frame cell environment and operator-controlled product state."""

import math
import time

import rclpy
from geometry_msgs.msg import Pose, PoseStamped, TwistStamped
from moveit_msgs.msg import CollisionObject, PlanningScene
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from std_srvs.srv import Trigger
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
            "publish_wall_collision": True,
            "wall_origin_x": 0.0,
            "wall_origin_y": 0.75,
            "wall_origin_z": 0.0,
            "wall_size_x": 5.1,
            "wall_thickness": 0.05,
            "wall_size_z": 2.2,
            "wall_color_r": 0.78,
            "wall_color_g": 0.80,
            "wall_color_b": 0.84,
            "wall_color_a": 0.65,
            "product_initial_x": 0.0,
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

        self.publish_wall_collision_enabled = bool(values["publish_wall_collision"])
        numeric_names = set(defaults) - {"world_frame", "publish_wall_collision"}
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
        self.product_x = self.initial_x
        self.moving = False
        self.last_motion_time = time.monotonic()
        self.stop_x = (
            self.wall_origin[0] + self.wall_size[0] - self.product_size[0] / 2.0
        )
        if self.initial_x > self.stop_x:
            raise ValueError("The initial product position is already beyond the wall boundary")
        if self.initial_x < 0.0:
            raise ValueError("The initial product position must be at or beyond world X=0")
        self.add_on_set_parameters_callback(self._validate_runtime_parameters)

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
        self.start_service = self.create_service(
            Trigger, "/cell/conveyor/start", self.start_conveyor
        )
        self.pause_service = self.create_service(
            Trigger, "/cell/conveyor/pause", self.pause_conveyor
        )
        self.stop_service = self.create_service(
            Trigger, "/cell/conveyor/stop", self.stop_conveyor
        )
        self.status_service = self.create_service(
            Trigger, "/cell/conveyor/status", self.conveyor_status
        )
        self.add_post_set_parameters_callback(self._apply_runtime_parameters)
        self.timer = self.create_timer(
            1.0 / values["publish_rate"], self.publish_state
        )
        self.publish_static_geometry()
        self.get_logger().info(
            "World wall and conveyor model ready; product moves only along world +X."
        )

    def _validate_runtime_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name != "product_initial_x":
                continue
            value = float(parameter.value)
            if not math.isfinite(value) or not 0.0 <= value <= self.stop_x:
                return SetParametersResult(
                    successful=False,
                    reason=f"product_initial_x must be between 0 and {self.stop_x:.6f} m",
                )
            if self.moving:
                return SetParametersResult(
                    successful=False,
                    reason="Product initial position cannot change while the conveyor is running",
                )
        return SetParametersResult(successful=True)

    def _apply_runtime_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == "product_initial_x":
                value = float(parameter.value)
                self.initial_x = value
                self.product_x = value
                self.last_motion_time = time.monotonic()
                self.get_logger().info(
                    f"PRODUCT AND HANGER INITIAL X POSITION SET TO {value:.4f} M."
                )
                # Publish immediately so every visualization subscriber receives
                # the new stopped-product pose without waiting for the next timer.
                self.publish_state()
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
        # Remove the old conveyor marker left by earlier versions of this node.
        remove_conveyor = Marker()
        remove_conveyor.header.frame_id = self.world_frame
        remove_conveyor.header.stamp = self.get_clock().now().to_msg()
        remove_conveyor.ns = "conveyor"
        remove_conveyor.id = 0
        remove_conveyor.action = Marker.DELETE

        remove_product = Marker()
        remove_product.header.frame_id = self.world_frame
        remove_product.header.stamp = self.get_clock().now().to_msg()
        remove_product.ns = "authoritative_product"
        remove_product.id = 1
        remove_product.action = Marker.DELETE

        self.static_markers = [self.make_wall_marker()]
        self.marker_publisher.publish(
            MarkerArray(markers=[
                remove_conveyor, remove_product
            ] + self.static_markers)
        )
        if self.publish_wall_collision_enabled:
            self.publish_wall_collision()
        else:
            self.get_logger().info(
                "Wall remains visible but is excluded from the MoveIt collision scene."
            )

    def start_conveyor(self, request, response):
        if self.moving:
            response.success = True
            response.message = "RUNNING"
            return response
        if self.speed <= 0.0:
            response.success = False
            response.message = "Conveyor speed must be greater than zero."
            return response
        if self.product_x >= self.stop_x - 1e-9:
            self.product_x = self.initial_x
            self.get_logger().info(
                "PRODUCT AND HANGER RESET TO THE CONFIGURED INITIAL POSITION."
            )
        self.moving = True
        self.last_motion_time = time.monotonic()
        response.success = True
        response.message = "RUNNING"
        self.get_logger().info(
            f"CONVEYOR STARTED AT {self.speed:.4f} M/S ALONG WORLD +X."
        )
        return response

    def pause_conveyor(self, request, response):
        self.moving = False
        self.last_motion_time = time.monotonic()
        response.success = True
        response.message = "PAUSED"
        self.get_logger().info("CONVEYOR PAUSED BY OPERATOR.")
        return response

    def stop_conveyor(self, request, response):
        self.moving = False
        self.product_x = self.initial_x
        self.last_motion_time = time.monotonic()
        response.success = True
        response.message = "STOPPED"
        self.get_logger().info(
            "CONVEYOR FULLY STOPPED; PRODUCT AND HANGER RESET TO INITIAL POSITION."
        )
        return response

    def conveyor_status(self, request, response):
        if self.moving:
            response.message = "RUNNING"
        elif self.product_x >= self.stop_x - 1e-9:
            response.message = "COMPLETED"
        elif abs(self.product_x - self.initial_x) <= 1e-9:
            response.message = "STOPPED"
        else:
            response.message = "PAUSED"
        response.success = True
        return response

    def publish_state(self):
        now_monotonic = time.monotonic()
        dt = max(0.0, now_monotonic - self.last_motion_time)
        self.last_motion_time = now_monotonic
        if self.moving and self.speed > 0.0:
            self.product_x = min(self.stop_x, self.product_x + self.speed * dt)
            if self.product_x >= self.stop_x - 1e-9:
                self.product_x = self.stop_x
                self.moving = False
                self.get_logger().info(
                    "CONVEYOR AUTOMATICALLY STOPPED: PRODUCT REACHED THE OUTER WALL BOUNDARY."
                )
        product_x = self.product_x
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
        twist.twist.linear.x = self.speed if self.moving else 0.0
        self.twist_publisher.publish(twist)

        for marker in self.static_markers:
            marker.header.stamp = now
        self.marker_publisher.publish(MarkerArray(markers=self.static_markers))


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
