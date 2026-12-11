#!/usr/bin/env python3
"""Launch the unchanged three-robot simulation with one shared MoveIt planning scene."""

import os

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
    values = [float(pose[key]) for key in required]
    if not all(__import__("math").isfinite(value) for value in values):
        raise RuntimeError(name + " pose values must be finite")
    return values


def _launch_shared_moveit(context):
    package_share = get_package_share_directory("openarmx_description")
    cell_config_path = context.perform_substitution(LaunchConfiguration("cell_config"))
    with open(cell_config_path, "r", encoding="utf-8") as stream:
        cell_config = yaml.safe_load(stream)
    if not isinstance(cell_config, dict) or cell_config.get("world_frame") != "world":
        raise RuntimeError("The shared MoveIt model requires the immutable world frame")
    robots = cell_config.get("robots", {})
    mappings = {}
    for name in ROBOT_NAMES:
        x, y, z, roll, pitch, yaw = _robot_pose(name, robots)
        mappings[name + "_xyz"] = f"{x:.9f} {y:.9f} {z:.9f}"
        mappings[name + "_rpy"] = f"{roll:.9f} {pitch:.9f} {yaw:.9f}"

    description_path = os.path.join(
        package_share, "urdf", "three_robot_moveit.urdf.xacro"
    )
    robot_description = xacro.process_file(
        description_path, mappings=mappings
    ).toxml()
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
        remappings=[
            ("/robot1_left_joint_trajectory_controller/follow_joint_trajectory", "/robot1/left_joint_trajectory_controller/follow_joint_trajectory"),
            ("/robot2_left_joint_trajectory_controller/follow_joint_trajectory", "/robot2/left_joint_trajectory_controller/follow_joint_trajectory"),
            ("/robot3_left_joint_trajectory_controller/follow_joint_trajectory", "/robot3/left_joint_trajectory_controller/follow_joint_trajectory"),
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
        OpaqueFunction(function=_launch_shared_moveit),
    ])
