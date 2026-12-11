#!/usr/bin/env python3
"""Launch three independent OpenArmX V10 description trees for simulation."""

import math
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_INSTANCES = (
    ("robot1", 0.0),
    ("robot2", 120.0),
    ("robot3", 240.0),
)


def _launch_robots(context):
    radius = float(context.perform_substitution(
        LaunchConfiguration("placement_radius")
    ))
    if radius <= 0.0:
        raise RuntimeError("placement_radius must be greater than zero")

    package_share = get_package_share_directory("openarmx_description")
    xacro_path = os.path.join(
        package_share, "urdf", "robot", "v10.urdf.xacro"
    )
    nodes = []

    for robot_name, angle_degrees in ROBOT_INSTANCES:
        angle = math.radians(angle_degrees)
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        yaw = math.atan2(-y, -x)
        instance_prefix = robot_name + "_"
        root_link = "openarmx_" + instance_prefix + "body_link0"

        description = xacro.process_file(
            xacro_path,
            mappings={
                "arm_type": "v10",
                "body_type": "v10",
                "ee_type": "openarmx_hand",
                "bimanual": "true",
                "instance_prefix": instance_prefix,
                "body_connected_to": "",
                "ros2_control": "false",
                "hand": "true",
            },
        ).toxml()

        nodes.extend([
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace=robot_name,
                name="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": description}],
                remappings=[
                    ("tf", "/tf"),
                    ("tf_static", "/tf_static"),
                ],
            ),
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                namespace=robot_name,
                name="joint_state_publisher",
                output="screen",
                parameters=[{"robot_description": description}],
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_" + robot_name + "_base",
                arguments=[
                    "--x", f"{x:.6f}",
                    "--y", f"{y:.6f}",
                    "--z", "0.0",
                    "--yaw", f"{yaw:.6f}",
                    "--pitch", "0.0",
                    "--roll", "0.0",
                    "--frame-id", "world",
                    "--child-frame-id", root_link,
                ],
                output="screen",
            ),
        ])

    rviz_config = os.path.join(
        package_share, "rviz", "three_robot_sim.rviz"
    )
    nodes.append(
        Node(
            package="rviz2",
            executable="rviz2",
            name="three_robot_rviz",
            arguments=["-d", rviz_config],
            output="screen",
        )
    )
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "placement_radius",
            default_value="1.0",
            description=(
                "Provisional distance in meters from the conveyor center "
                "to each robot base. Adjust for the simulated cell layout."
            ),
        ),
        OpaqueFunction(function=_launch_robots),
    ])
