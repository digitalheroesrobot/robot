#!/usr/bin/env python3
"""Launch three isolated fake-hardware OpenArmX V10 control stacks."""

import math
import os
import tempfile
import xml.etree.ElementTree as ET

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_NAMES = ("robot1", "robot2", "robot3")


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


def _finite_pose(robot_name, pose):
    required = ("x", "y", "z", "roll", "pitch", "yaw")
    if not isinstance(pose, dict) or any(key not in pose for key in required):
        raise RuntimeError(robot_name + " must define x, y, z, roll, pitch, yaw")
    values = {key: float(pose[key]) for key in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError(robot_name + " pose values must all be finite")
    return values


def _launch_robots(context):
    package_share = get_package_share_directory("openarmx_description")
    config_path = context.perform_substitution(LaunchConfiguration("cell_config"))
    with open(config_path, "r", encoding="utf-8") as config_file:
        cell_config = yaml.safe_load(config_file)

    if not isinstance(cell_config, dict) or cell_config.get("world_frame") != "world":
        raise RuntimeError("The three-robot cell must use the immutable world frame")
    robots = cell_config.get("robots", {})
    if not isinstance(robots, dict):
        raise RuntimeError("robots configuration must be a mapping")
    robot_poses = {
        name: _finite_pose(name, robots.get(name)) for name in ROBOT_NAMES
    }

    wall = cell_config.get("wall", {})
    if not isinstance(wall, dict):
        raise RuntimeError("wall configuration must be a mapping")
    wall_origin = wall.get("origin", {})
    wall_size = wall.get("size", {})
    wall_color = wall.get("color", {})
    if not all(isinstance(value, dict) for value in (wall_origin, wall_size, wall_color)):
        raise RuntimeError("wall origin, size, and color must be mappings")

    conveyor = cell_config.get("conveyor", {})
    product = cell_config.get("product", {})
    if not isinstance(conveyor, dict) or not isinstance(product, dict):
        raise RuntimeError("conveyor and product configuration must be mappings")
    center = conveyor.get("center", {})
    product_pose = product.get("initial_pose", {})
    product_size = product.get("size", {})
    product_initial_x_override = context.perform_substitution(
        LaunchConfiguration("product_initial_x")
    ).strip()
    if not all(isinstance(value, dict) for value in (center, product_pose, product_size)):
        raise RuntimeError("conveyor center, product initial_pose, and product size are required")

    def number(mapping, key, label):
        if key not in mapping:
            raise RuntimeError(label + "." + key + " is required")
        value = float(mapping[key])
        if not math.isfinite(value):
            raise RuntimeError(label + "." + key + " must be finite")
        return value

    xacro_path = os.path.join(package_share, "urdf", "robot", "v10.urdf.xacro")
    controller_template = os.path.join(
        package_share, "config", "three_robot_controllers.yaml"
    )
    nodes = []

    for robot_name in ROBOT_NAMES:
        pose = robot_poses[robot_name]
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
        if robot_name == "robot1":
            fragment = ET.fromstring(description)
            robot1_wrist_link = fragment.find(
                "./link[@name='openarmx_robot1_left_link7']"
            )
            if robot1_wrist_link is None:
                raise RuntimeError("Robot 1 left wrist link is missing from the V10 model")
            wrist_visual_mesh = robot1_wrist_link.find("./visual/geometry/mesh")
            if wrist_visual_mesh is None:
                raise RuntimeError("Robot 1 left wrist visual mesh is missing")
            wrist_visual_mesh.set(
                "filename",
                "package://openarmx_description/meshes/arm/v10/visual/link7_robot1.dae",
            )
            wrist_collision_mesh = robot1_wrist_link.find("./collision/geometry/mesh")
            if wrist_collision_mesh is None:
                raise RuntimeError("Robot 1 left wrist collision mesh is missing")
            wrist_collision_mesh.set(
                "filename",
                "package://openarmx_description/meshes/arm/v10/visual/link7_robot1.dae",
            )
            nozzle_link = fragment.find(
                "./link[@name='openarmx_robot1_left_hand']"
            )
            nozzle_joint = fragment.find(
                "./joint[@name='robot1_left_openarmx_hand_joint']"
            )
            tcp_joint = fragment.find(
                "./joint[@name='openarmx_robot1_left_hand_tcp_joint']"
            )
            if nozzle_link is None or nozzle_joint is None or tcp_joint is None:
                raise RuntimeError(
                    "Robot 1 spray nozzle links or joints are missing from the V10 model"
                )

            # Keep the simulation and MoveIt Robot 1 nozzle model identical.
            nozzle_origin = nozzle_joint.find("origin")
            tcp_origin = tcp_joint.find("origin")
            if nozzle_origin is None or tcp_origin is None:
                raise RuntimeError("Robot 1 spray nozzle fixed-joint origin is missing")
            nozzle_origin.set("xyz", "0.000019 0.0345 0.016584")
            nozzle_origin.set("rpy", "-1.5708 0 0")
            tcp_origin.set("xyz", "0 0 0.1")
            tcp_origin.set("rpy", "0 0 0")

            for geometry_tag in ("visual", "collision"):
                geometry_block = nozzle_link.find(geometry_tag)
                if geometry_block is None:
                    raise RuntimeError(
                        "Robot 1 nozzle is missing its " + geometry_tag + " geometry"
                    )
                geometry_origin = geometry_block.find("origin")
                cylinder = geometry_block.find("./geometry/cylinder")
                if geometry_origin is None or cylinder is None:
                    raise RuntimeError(
                        "Robot 1 nozzle " + geometry_tag + " geometry is incomplete"
                    )
                geometry_origin.set("xyz", "0 0 0.05")
                geometry_origin.set("rpy", "0 0 0")
                cylinder.set("radius", "0.0127")
                cylinder.set("length", "0.1")

            description = ET.tostring(fragment, encoding="unicode")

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
                remappings=[("tf", "/tf"), ("tf_static", "/tf_static")],
            ),
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                namespace=robot_name,
                output="both",
                parameters=[robot_description_param, controller_config],
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_" + robot_name + "_base",
                arguments=[
                    "--x", f"{pose['x']:.9f}",
                    "--y", f"{pose['y']:.9f}",
                    "--z", f"{pose['z']:.9f}",
                    "--yaw", f"{pose['yaw']:.9f}",
                    "--pitch", f"{pose['pitch']:.9f}",
                    "--roll", f"{pose['roll']:.9f}",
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

    conveyor_speed_override = float(
        context.perform_substitution(LaunchConfiguration("conveyor_speed"))
    )
    if not math.isfinite(conveyor_speed_override) or not 0.0 <= conveyor_speed_override <= 0.03:
        raise RuntimeError("Conveyor speed must be between 0 and 0.03 m/s")

    world_parameters = {
        "world_frame": "world",
        "publish_wall_collision": context.perform_substitution(
            LaunchConfiguration("publish_wall_collision")
        ).strip().lower() in ("true", "1", "yes"),
        "wall_origin_x": number(wall_origin, "x", "wall.origin"),
        "wall_origin_y": number(wall_origin, "y", "wall.origin"),
        "wall_origin_z": number(wall_origin, "z", "wall.origin"),
        "wall_size_x": number(wall_size, "x", "wall.size"),
        "wall_thickness": number(wall, "thickness", "wall"),
        "wall_size_z": number(wall_size, "z", "wall.size"),
        "wall_color_r": number(wall_color, "r", "wall.color"),
        "wall_color_g": number(wall_color, "g", "wall.color"),
        "wall_color_b": number(wall_color, "b", "wall.color"),
        "wall_color_a": number(wall_color, "a", "wall.color"),
                "product_initial_x": (
            float(product_initial_x_override)
            if product_initial_x_override
            else number(product_pose, "x", "product.initial_pose")
        ),
        "product_initial_y": number(product_pose, "y", "product.initial_pose"),
        "product_initial_z": number(product_pose, "z", "product.initial_pose"),
        "product_roll": number(product_pose, "roll", "product.initial_pose"),
        "product_pitch": number(product_pose, "pitch", "product.initial_pose"),
        "product_yaw": number(product_pose, "yaw", "product.initial_pose"),
        "product_size_x": number(product_size, "x", "product.size"),
        "product_size_y": number(product_size, "y", "product.size"),
        "product_size_z": number(product_size, "z", "product.size"),
        "conveyor_center_x": number(center, "x", "conveyor.center"),
        "conveyor_center_y": number(center, "y", "conveyor.center"),
        "conveyor_center_z": number(center, "z", "conveyor.center"),
        "conveyor_length": number(conveyor, "length", "conveyor"),
        "conveyor_width": number(conveyor, "width", "conveyor"),
        "conveyor_thickness": number(conveyor, "thickness", "conveyor"),
        "conveyor_speed": conveyor_speed_override,
    }
    for dimension in ("wall_size_x", "wall_thickness", "wall_size_z"):
        if world_parameters[dimension] <= 0.0:
            raise RuntimeError(dimension + " must be positive")
    for channel in ("wall_color_r", "wall_color_g", "wall_color_b", "wall_color_a"):
        if not 0.0 <= world_parameters[channel] <= 1.0:
            raise RuntimeError(channel + " must be between 0 and 1")
    if not 0.0 <= world_parameters["conveyor_speed"] <= 0.03:
        raise RuntimeError("Conveyor speed must be between 0 and 0.03 m/s")
    for dimension in (
        "product_size_x", "product_size_y", "product_size_z",
        "conveyor_length", "conveyor_width", "conveyor_thickness",
    ):
        if world_parameters[dimension] <= 0.0:
            raise RuntimeError(dimension + " must be positive")
    maximum_speed = number(conveyor, "maximum_speed", "conveyor")
    if abs(maximum_speed - 0.03) > 1e-12:
        raise RuntimeError("The Stage 5 conveyor speed limit is fixed at 0.03 m/s")
    if conveyor.get("travel_axis") != "world_x":
        raise RuntimeError("Conveyor travel axis must remain world +X")

    nodes.append(
        Node(
            package="openarmx_description",
            executable="three_robot_conveyor_world_model.py",
            name="three_robot_conveyor_world_model",
            output="screen",
            parameters=[world_parameters],
            respawn=True,
            respawn_delay=2.0,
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

    if context.perform_substitution(
        LaunchConfiguration("start_rviz")
    ).strip().lower() in ("true", "1", "yes"):
        rviz_config = os.path.join(package_share, "rviz", "three_robot_sim.rviz")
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
    package_share = get_package_share_directory("openarmx_description")
    default_config = os.path.join(
        package_share, "config", "three_robot_cell.yaml"
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "cell_config",
            default_value=default_config,
            description=(
                "Simulation-only world, wall, conveyor, product, and robot "
                "placement configuration."
            ),
        ),
        DeclareLaunchArgument(
            "conveyor_speed",
            default_value="0.03",
            description="Simulation conveyor speed in meters per second.",
        ),
        DeclareLaunchArgument(
            "product_initial_x",
            default_value="",
            description="Optional initial world-X position of the product and attached hanger in meters.",
        ),
        DeclareLaunchArgument(
            "publish_wall_collision",
            default_value="true",
            description=(
                "Publish the wall to MoveIt collision checking; "
                "visualization is always retained."
            ),
        ),
        DeclareLaunchArgument(
            "start_rviz",
            default_value="true",
            description=(
                "Start standalone RViz; set false when using the embedded RenderPanel host."
            ),
        ),
        OpaqueFunction(function=_launch_robots),
    ])
