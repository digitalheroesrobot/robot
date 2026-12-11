#!/usr/bin/env python3
"""Launch one combined MoveIt model for the three isolated Simulation 3 robots."""

import copy
import os
import xml.etree.ElementTree as ET

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOTS = ("robot1", "robot2", "robot3")


def _prefixed_srdf(template_path):
    template = ET.parse(template_path).getroot()
    combined = ET.Element("robot", {"name": "openarmx_three_robot_cell"})
    for robot in ROBOTS:
        for original in list(template):
            item = copy.deepcopy(original)
            for element in item.iter():
                for key, value in list(element.attrib.items()):
                    if key == "name" and value == "left_arm":
                        element.attrib[key] = robot + "_left_arm"
                    elif key == "group" and value == "left_arm":
                        element.attrib[key] = robot + "_left_arm"
                    elif key == "name" and original.tag == "group_state":
                        element.attrib[key] = robot + "_" + value
                    elif value.startswith("openarmx_"):
                        element.attrib[key] = value.replace(
                            "openarmx_", "openarmx_" + robot + "_", 1
                        )
            combined.append(item)
    all_arms = ET.SubElement(combined, "group", {"name": "all_arms"})
    for robot in ROBOTS:
        ET.SubElement(all_arms, "group", {"name": robot + "_left_arm"})
    return ET.tostring(combined, encoding="unicode")


def _combined_urdf(description_path, cell):
    combined = ET.Element("robot", {"name": "openarmx_three_robot_cell"})
    ET.SubElement(combined, "link", {"name": "world"})
    material_names = set()
    for robot in ROBOTS:
        description = xacro.process_file(
            description_path,
            mappings={
                "arm_type": "v10",
                "body_type": "v10",
                "ee_type": "openarmx_hand",
                "bimanual": "true",
                "instance_prefix": robot + "_",
                "body_connected_to": "",
                "ros2_control": "false",
                "use_fake_hardware": "true",
                "fake_sensor_commands": "false",
                "hand": "true",
            },
        )
        root = ET.fromstring(description.toxml())
        for child in list(root):
            if child.tag == "ros2_control":
                continue
            if child.tag == "material":
                name = child.attrib.get("name")
                if name in material_names:
                    continue
                material_names.add(name)
            combined.append(copy.deepcopy(child))

        pose = cell["robots"][robot]
        fixed = ET.SubElement(
            combined,
            "joint",
            {"name": robot + "_world_mount", "type": "fixed"},
        )
        ET.SubElement(fixed, "parent", {"link": "world"})
        ET.SubElement(
            fixed,
            "child",
            {"link": "openarmx_" + robot + "_body_link0"},
        )
        ET.SubElement(
            fixed,
            "origin",
            {
                "xyz": f"{float(pose['x']):.9f} {float(pose['y']):.9f} {float(pose['z']):.9f}",
                "rpy": f"{float(pose['roll']):.9f} {float(pose['pitch']):.9f} {float(pose['yaw']):.9f}",
            },
        )
    return ET.tostring(combined, encoding="unicode")


def _launch_cell(context):
    cell_path = context.perform_substitution(LaunchConfiguration("cell_config"))
    with open(cell_path, "r", encoding="utf-8") as stream:
        cell = yaml.safe_load(stream)
    if not isinstance(cell, dict) or cell.get("world_frame") != "world":
        raise RuntimeError("Simulation 3 MoveIt requires the immutable world frame.")
    if not isinstance(cell.get("robots"), dict):
        raise RuntimeError("The three-robot cell configuration is incomplete.")

    description_share = get_package_share_directory("openarmx_description")
    moveit_share = get_package_share_directory("openarmx_bimanual_moveit_config")
    description_path = os.path.join(
        description_share, "urdf", "robot", "v10.urdf.xacro"
    )
    srdf_path = os.path.join(
        moveit_share, "config", "openarmx_bimanual.srdf"
    )
    kinematics_path = os.path.join(
        moveit_share, "config", "kinematics.yaml"
    )
    joint_limits_path = os.path.join(
        moveit_share, "config", "joint_limits.yaml"
    )

    from moveit_configs_utils import MoveItConfigsBuilder

    base_config = MoveItConfigsBuilder(
        "openarmx_bimanual",
        package_name="openarmx_bimanual_moveit_config",
    ).to_moveit_configs()
    parameters = base_config.to_dict()
    parameters.pop("sensors", None)
    parameters["robot_description"] = _combined_urdf(description_path, cell)
    parameters["robot_description_semantic"] = _prefixed_srdf(srdf_path)

    with open(kinematics_path, "r", encoding="utf-8") as stream:
        kinematics = yaml.safe_load(stream) or {}
    base_solver = kinematics.get("left_arm")
    if not isinstance(base_solver, dict):
        raise RuntimeError("The left-arm KDL solver configuration is missing.")
    parameters["robot_description_kinematics"] = {
        robot + "_left_arm": copy.deepcopy(base_solver) for robot in ROBOTS
    }

    with open(joint_limits_path, "r", encoding="utf-8") as stream:
        limits = yaml.safe_load(stream) or {}
    base_joint_limits = limits.get("joint_limits", {})
    combined_limits = {}
    for robot in ROBOTS:
        for index in range(1, 8):
            source = base_joint_limits.get("openarmx_left_joint" + str(index))
            if not isinstance(source, dict):
                raise RuntimeError("A source V10 joint limit is missing.")
            combined_limits[
                "openarmx_" + robot + "_left_joint" + str(index)
            ] = copy.deepcopy(source)
    planning = dict(parameters.get("robot_description_planning", {}))
    planning.update({
        key: value for key, value in limits.items()
        if key != "joint_limits"
    })
    planning["joint_limits"] = combined_limits
    parameters["robot_description_planning"] = planning

    controller_manager = {
        "moveit_controller_manager":
            "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": [],
        },
    }
    simple = controller_manager["moveit_simple_controller_manager"]
    for robot in ROBOTS:
        controller_name = robot + "/left_joint_trajectory_controller"
        simple["controller_names"].append(controller_name)
        simple[controller_name] = {
            "type": "FollowJointTrajectory",
            "action_ns": "follow_joint_trajectory",
            "default": True,
            "joints": [
                "openarmx_" + robot + "_left_joint" + str(index)
                for index in range(1, 8)
            ],
        }
    parameters.update(controller_manager)

    cell_world = cell.get("wall", {})
    conveyor = cell.get("conveyor", {})
    wall_origin = cell_world.get("origin", {})
    wall_size = cell_world.get("size", {})
    conveyor_center = conveyor.get("center", {})
    world_parameters = {
        "wall_origin_x": float(wall_origin["x"]),
        "wall_origin_y": float(wall_origin["y"]),
        "wall_origin_z": float(wall_origin["z"]),
        "wall_size_x": float(wall_size["x"]),
        "wall_thickness": float(cell_world["thickness"]),
        "wall_size_z": float(wall_size["z"]),
        "conveyor_center_x": float(conveyor_center["x"]),
        "conveyor_center_y": float(conveyor_center["y"]),
        "conveyor_center_z": float(conveyor_center["z"]),
        "conveyor_length": float(conveyor["length"]),
        "conveyor_width": float(conveyor["width"]),
        "conveyor_thickness": float(conveyor["thickness"]),
    }

    return [
        Node(
            package="openarmx_description",
            executable="three_robot_joint_state_aggregator.py",
            name="three_robot_joint_state_aggregator",
            output="screen",
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            name="move_group",
            output="screen",
            parameters=[parameters],
        ),
        Node(
            package="openarmx_description",
            executable="three_robot_moveit_world.py",
            name="three_robot_moveit_world",
            output="screen",
            parameters=[world_parameters],
            respawn=True,
            respawn_delay=2.0,
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "cell_config",
            description="Simulation 3 world, robot, wall, and conveyor configuration.",
        ),
        OpaqueFunction(function=_launch_cell),
    ])
