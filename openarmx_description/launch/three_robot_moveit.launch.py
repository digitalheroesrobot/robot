#!/usr/bin/env python3
"""Launch the existing three-robot simulation with one shared MoveIt model."""

import math
import os
import xml.etree.ElementTree as ET

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_NAMES = ("robot1", "robot2", "robot3")


def _robot_pose(name, robots):
    pose = robots.get(name)
    required = ("x", "y", "z", "roll", "pitch", "yaw")
    if not isinstance(pose, dict) or any(key not in pose for key in required):
        raise RuntimeError(name + " must define x, y, z, roll, pitch, yaw")
    values = {key: float(pose[key]) for key in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError(name + " pose values must be finite")
    return values


def _build_combined_robot_description(package_share, robot_poses):
    """Reuse each existing V10 description and attach its base to the shared world."""
    xacro_path = os.path.join(package_share, "urdf", "robot", "v10.urdf.xacro")
    combined = ET.Element("robot", {"name": "openarmx_three_robot_cell"})
    ET.SubElement(combined, "link", {"name": "world"})

    for robot_name in ROBOT_NAMES:
        description = xacro.process_file(
            xacro_path,
            mappings={
                "arm_type": "v10",
                "body_type": "v10",
                "ee_type": "openarmx_hand",
                "bimanual": "true",
                "instance_prefix": robot_name + "_",
                "body_connected_to": "",
                "ros2_control": "false",
                "use_fake_hardware": "false",
                "fake_sensor_commands": "false",
                "hand": "true",
            },
        )
        fragment = ET.fromstring(description.toxml())

        if robot_name == "robot1":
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

            # Apply the updated Robot 1 nozzle mounting and TCP offsets only.
            nozzle_origin = nozzle_joint.find("origin")
            tcp_origin = tcp_joint.find("origin")
            if nozzle_origin is None or tcp_origin is None:
                raise RuntimeError("Robot 1 spray nozzle fixed-joint origin is missing")
            nozzle_origin.set("xyz", "0.000019 -0.0345 0.016584")
            nozzle_origin.set("rpy", "1.5708 0 0")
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

        for material in fragment.iter("material"):
            if "name" in material.attrib:
                material.set("name", robot_name + "_" + material.attrib["name"])
        for element in list(fragment):
            combined.append(element)

        pose = robot_poses[robot_name]
        joint = ET.SubElement(
            combined,
            "joint",
            {"name": "world_to_" + robot_name + "_base", "type": "fixed"},
        )
        ET.SubElement(joint, "parent", {"link": "world"})
        ET.SubElement(
            joint,
            "child",
            {"link": "openarmx_" + robot_name + "_body_link0"},
        )
        ET.SubElement(
            joint,
            "origin",
            {
                "xyz": "{x:.9f} {y:.9f} {z:.9f}".format(**pose),
                "rpy": "{roll:.9f} {pitch:.9f} {yaw:.9f}".format(**pose),
            },
        )

    return ET.tostring(combined, encoding="unicode")


def _launch_shared_moveit(context):
    package_share = get_package_share_directory("openarmx_description")
    cell_config_path = context.perform_substitution(
        LaunchConfiguration("cell_config")
    )
    with open(cell_config_path, "r", encoding="utf-8") as stream:
        cell_config = yaml.safe_load(stream)
    if not isinstance(cell_config, dict) or cell_config.get("world_frame") != "world":
        raise RuntimeError("The shared MoveIt model requires the immutable world frame")

    robots = cell_config.get("robots", {})
    robot_poses = {
        name: _robot_pose(name, robots) for name in ROBOT_NAMES
    }
    robot_description = _build_combined_robot_description(
        package_share, robot_poses
    )

    with open(
        os.path.join(package_share, "srdf", "three_robot_moveit.srdf"),
        "r", encoding="utf-8"
    ) as stream:
        robot_description_semantic = stream.read()
    with open(
        os.path.join(package_share, "config", "three_robot_moveit.yaml"),
        "r", encoding="utf-8"
    ) as stream:
        moveit_parameters = yaml.safe_load(stream)

    simulation_launch = os.path.join(
        package_share, "launch", "three_robot_sim.launch.py"
    )
    include_simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(simulation_launch),
        launch_arguments={
            "cell_config": cell_config_path,
            "conveyor_speed": context.perform_substitution(
                LaunchConfiguration("conveyor_speed")
            ),
            "product_initial_x": context.perform_substitution(
                LaunchConfiguration("product_initial_x")
            ),
            "start_rviz": "false",
            "publish_wall_collision": "false",
        }.items(),
    )

    aggregator = Node(
        package="openarmx_description",
        executable="three_robot_joint_state_aggregator.py",
        name="three_robot_joint_state_aggregator",
        output="screen",
        parameters=[{"publish_rate": 50.0, "stale_timeout": 0.5}],
    )
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        name="move_group",
        output="screen",
        parameters=[
            {"robot_description": robot_description},
            {"robot_description_semantic": robot_description_semantic},
            moveit_parameters,
        ],
    )
    return [include_simulation, aggregator, move_group]


def generate_launch_description():
    package_share = get_package_share_directory("openarmx_description")
    default_config = os.path.join(
        package_share, "config", "three_robot_cell.yaml"
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "cell_config",
            default_value=default_config,
            description="Shared world-frame placement for all three simulation robots.",
        ),
        DeclareLaunchArgument(
            "conveyor_speed",
            default_value="0.03",
            description="Conveyor speed in meters per second.",
        ),
        DeclareLaunchArgument(
            "product_initial_x",
            default_value="",
            description="Optional initial world-X position of the product and attached hanger in meters.",
        ),
        OpaqueFunction(function=_launch_shared_moveit),
    ])
