#!/usr/bin/env python3
"""Launch three isolated fake-hardware OpenArmX V10 control stacks."""

import math
import os
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_INSTANCES = (
    ("robot1", 0.0),
    ("robot2", 120.0),
    ("robot3", 240.0),
)


def _write_controller_config(template_path, robot_name):
    """Create a namespace-specific parameter file for one control process."""
    with open(template_path, "r", encoding="utf-8") as template_file:
        content = template_file.read()

    content = content.replace("__ROBOT_NS__", "/" + robot_name)
    content = content.replace("__JOINT_PREFIX__", robot_name + "_")

    descriptor, config_path = tempfile.mkstemp(
        prefix="openarmx_" + robot_name + "_controllers_",
        suffix=".yaml",
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as config_file:
        config_file.write(content)
    return config_path


def _launch_robots(context):
    radius = float(context.perform_substitution(
        LaunchConfiguration("placement_radius")
    ))
    if not math.isfinite(radius) or radius <= 0.0:
        raise RuntimeError("placement_radius must be a finite positive value")

    package_share = get_package_share_directory("openarmx_description")
    xacro_path = os.path.join(
        package_share, "urdf", "robot", "v10.urdf.xacro"
    )
    controller_template = os.path.join(
        package_share, "config", "three_robot_controllers.yaml"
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
                "ros2_control": "true",
                "use_fake_hardware": "true",
                "fake_sensor_commands": "false",
                "hand": "true",
            },
        ).toxml()
        robot_description_param = {"robot_description": description}
        controller_manager = "/" + robot_name + "/controller_manager"
        controller_config = _write_controller_config(
            controller_template, robot_name
        )

        nodes.extend([
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace=robot_name,
                name="robot_state_publisher",
                output="screen",
                parameters=[robot_description_param],
                remappings=[
                    ("tf", "/tf"),
                    ("tf_static", "/tf_static"),
                ],
            ),
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                namespace=robot_name,
                # ros2_control_node already creates its manager node with the
                # name "controller_manager". Avoid a launch-level __node remap:
                # Humble propagates process-global remaps to controller
                # LifecycleNodes and can rename them, preventing their YAML
                # parameter selectors from matching.
                output="both",
                parameters=[robot_description_param, controller_config],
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
            TimerAction(
                period=4.0,
                actions=[
                    Node(
                        package="controller_manager",
                        executable="spawner",
                        namespace=robot_name,
                        name="spawn_simulation_controllers",
                        arguments=[
                            "joint_state_broadcaster",
                            "left_joint_trajectory_controller",
                            "--controller-manager",
                            controller_manager,
                            "--controller-manager-timeout",
                            "60",
                        ],
                        output="screen",
                    )
                ],
            ),
        ])

    nodes.append(
        Node(
            package="openarmx_description",
            executable="three_robot_cell_visualizer.py",
            name="three_robot_cell_visualizer",
            output="screen",
            parameters=[{
                "snapshot_file": "/tmp/openarmx_paint_visualization_snapshot.json",
                "placement_radius": radius,
                "robot_name": "robot1",
                "publish_period": 0.2,
            }],
        )
    )

    nodes.append(
        Node(
            package="openarmx_description",
            executable="three_robot_tcp_trail_visualizer.py",
            name="three_robot_tcp_trail_visualizer",
            output="screen",
        )
    )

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
