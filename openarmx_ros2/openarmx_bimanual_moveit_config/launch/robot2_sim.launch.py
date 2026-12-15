#!/usr/bin/env python3
"""Independent simulation stack for OpenArmX Robot 2 (V10_1 left arm)."""

import copy
import json
import os
import re
import subprocess

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def _rename(value):
    if isinstance(value, dict):
        return {_rename(key): _rename(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rename(item) for item in value]
    if isinstance(value, str):
        return (
            value.replace("openarmx_bimanual", "openarmx_robot2")
            .replace("openarmx_left_", "openarmx_robot2_left_")
            .replace("openarmx_body_link0", "openarmx_robot2_body_link0")
            .replace("left_joint_trajectory_controller", "robot2_left_joint_trajectory_controller")
            .replace("left_arm", "robot2_left_arm")
        )
    return value


def _setup(context):
    description_share = get_package_share_directory("openarmx_description")
    config_share = get_package_share_directory("openarmx_bimanual_moveit_config")
    model_path = os.path.join(description_share, "urdf", "robot", "robot2_v10_1.urdf.xacro")
    use_fake_text = context.perform_substitution(LaunchConfiguration("use_fake_hardware")).strip().lower()
    if use_fake_text not in ("true", "false", "1", "0"):
        raise RuntimeError("use_fake_hardware must be true or false")
    use_fake_hardware = use_fake_text in ("true", "1")
    can_interface = context.perform_substitution(LaunchConfiguration("can_interface")).strip()
    can_fd_text = context.perform_substitution(LaunchConfiguration("can_fd")).strip().lower()
    control_mode = context.perform_substitution(LaunchConfiguration("control_mode")).strip().lower()
    if not can_interface:
        raise RuntimeError("can_interface must not be empty")
    if can_fd_text not in ("true", "false", "1", "0"):
        raise RuntimeError("can_fd must be true or false")
    if control_mode not in ("mit", "csp"):
        raise RuntimeError("control_mode must be mit or csp")
    if not use_fake_hardware:
        try:
            result = subprocess.run(
                ["ip", "-details", "link", "show", "dev", can_interface],
                capture_output=True, text=True, check=False, timeout=3.0,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Cannot inspect {can_interface}: {error}") from error
        if result.returncode != 0 or not re.search(r"<[^>]*\\bUP\\b", result.stdout):
            raise RuntimeError(
                f"Real hardware launch blocked: {can_interface} does not exist or is not UP."
            )
    robot_description = xacro.process_file(
        model_path,
        mappings={
            "can_interface": can_interface,
            "use_fake_hardware": "true" if use_fake_hardware else "false",
            "fake_sensor_commands": "true" if use_fake_hardware else "false",
            "can_fd": "true" if can_fd_text in ("true", "1") else "false",
            "control_mode": control_mode,
        },
    ).toprettyxml(indent="  ")

    moveit = MoveItConfigsBuilder(
        "openarmx_bimanual", package_name="openarmx_bimanual_moveit_config"
    ).to_moveit_configs()
    params = _rename(copy.deepcopy(moveit.to_dict()))
    srdf_path = os.path.join(config_share, "config", "openarmx_robot2.srdf")
    with open(srdf_path, "r", encoding="utf-8") as stream:
        params["robot_description_semantic"] = stream.read()
    params["robot_description"] = robot_description
    params.pop("sensors", None)

    acceleration_text = context.perform_substitution(
        LaunchConfiguration("joint_acceleration_limit")
    ).strip()
    try:
        acceleration_value = float(acceleration_text)
    except ValueError as error:
        raise RuntimeError(
            "Robot 2 joint_acceleration_limit must be an integer from 1 to 10."
        ) from error
    if (
        not acceleration_value.is_integer()
        or not 1.0 <= acceleration_value <= 10.0
    ):
        raise RuntimeError(
            "Robot 2 joint_acceleration_limit must be an integer from 1 to 10 rad/s^2."
        )
    acceleration_limit = int(acceleration_value)

    planning_parameters = params.setdefault("robot_description_planning", {})
    limits = planning_parameters.setdefault("joint_limits", {})
    for index in range(1, 8):
        name = f"openarmx_robot2_left_joint{index}"
        if name not in limits:
            raise RuntimeError(f"Robot 2 MoveIt joint limit is missing: {name}")
        joint_limit = dict(limits[name])
        joint_limit["has_acceleration_limits"] = True
        joint_limit["max_acceleration"] = float(acceleration_limit)
        limits[name] = joint_limit
    print(
        "[ROBOT2_ACCELERATION] Applied "
        f"{acceleration_limit} rad/s^2 to all seven Robot 2 joints."
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot2_state_publisher",
        namespace="/robot2",
        output="screen",
        parameters=[{"robot_description": robot_description}],
        remappings=[("joint_states", "/robot2/joint_states")],
    )
    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        namespace="/robot2",
        output="screen",
        parameters=[
            {"robot_description": robot_description},
            os.path.join(config_share, "config", "robot2_ros2_controllers.yaml"),
        ],
        remappings=[("joint_states", "/robot2/joint_states")],
    )
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        name="move_group",
        namespace="/robot2",
        output="screen",
        parameters=[params],
        remappings=[("joint_states", "/robot2/joint_states")],
    )
    world_pose_path = os.path.join(
        os.path.expanduser("~"), ".local", "share",
        "OpenArmXControlStation", "robot2_world_pose.json",
    )
    world_pose = {
        "x": 0.3945, "y": -0.5000, "z": 0.5000,
        "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
    }
    if os.path.isfile(world_pose_path):
        try:
            with open(world_pose_path, "r", encoding="utf-8") as stream:
                saved_pose = json.load(stream)
            for key in world_pose:
                value = float(saved_pose[key])
                if not (-5.0 <= value <= 5.0 if key in ("x", "y", "z") else -360.0 <= value <= 360.0):
                    raise ValueError(f"Robot 2 world pose value out of range: {key}")
                world_pose[key] = value
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not load Robot 2 world pose: {error}") from error

    world_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="robot2_world_transform",
        arguments=[
            "--x", str(world_pose["x"]), "--y", str(world_pose["y"]), "--z", str(world_pose["z"]),
            "--roll", str(world_pose["roll"] * 0.017453292519943295),
            "--pitch", str(world_pose["pitch"] * 0.017453292519943295),
            "--yaw", str(world_pose["yaw"] * 0.017453292519943295),
            "--frame-id", "world", "--child-frame-id", "robot2_world",
        ],
    )
    jsb = Node(
        package="controller_manager",
        executable="spawner",
        namespace="/robot2",
        arguments=[
            "joint_state_broadcaster", "--controller-manager",
            "/robot2/controller_manager",
        ],
    )
    arm = Node(
        package="controller_manager",
        executable="spawner",
        namespace="/robot2",
        arguments=[
            "robot2_left_joint_trajectory_controller",
            "--controller-manager", "/robot2/controller_manager",
            "--param-file", os.path.join(
                config_share, "config",
                "robot2_left_joint_trajectory_controller.yaml",
            ),
        ],
    )
    actions = [robot_state_publisher, control_node, move_group, world_tf, jsb, arm]
    if context.perform_substitution(LaunchConfiguration("start_rviz")).lower() in ("true", "1"):
        actions.append(Node(
            package="rviz2", executable="rviz2", name="robot2_rviz",
            output="screen", parameters=[params],
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "start_rviz", default_value="false",
            description="Start a separate Robot 2 RViz window",
        ),
        DeclareLaunchArgument(
            "use_fake_hardware", default_value="true",
            description="true keeps the existing simulation; false selects physical CAN hardware.",
        ),
        DeclareLaunchArgument(
            "can_interface", default_value="can1",
            description="Dedicated CAN interface for this robot.",
        ),
        DeclareLaunchArgument(
            "can_fd", default_value="false",
            description="Enable CAN-FD only if the connected motor bus supports it.",
        ),
        DeclareLaunchArgument(
            "control_mode", default_value="mit", choices=["mit", "csp"],
            description="Motor control mode for physical hardware.",
        ),
        DeclareLaunchArgument(
            "joint_acceleration_limit",
            default_value="1",
            description="Robot 2 MoveIt joint acceleration limit in rad/s^2 (integer 1 to 10).",
        ),
        OpaqueFunction(function=_setup),
    ])
