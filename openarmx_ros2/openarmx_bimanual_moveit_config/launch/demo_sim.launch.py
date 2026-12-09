# Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
#
# Copyright (c) 2026 Chengdu Changshu Robot Co., Ltd.
# https://www.openarmx.com
#
# This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike
# 4.0 International License (CC BY-NC-SA 4.0).
# To view a copy of the license, visit:
#
# http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.


"""
OpenArm Bimanual MoveIt Demo - Simulation Mode
This launch file starts the bimanual OpenArm in simulation mode without hardware dependencies.
"""

import math
import os
import xacro
from ament_index_python.packages import (
    get_package_share_directory,
)
from launch import LaunchDescription, LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    TimerAction,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder


def generate_robot_description(
    context: LaunchContext,
    description_package,
    description_file,
    arm_type,
    use_fake_hardware,
    can_fd,
    control_mode,
    right_can_interface,
    left_can_interface,
    arm_prefix,
):
    """Render Xacro and return XML string."""
    description_package_str = context.perform_substitution(description_package)
    description_file_str = context.perform_substitution(description_file)
    arm_type_str = context.perform_substitution(arm_type)
    use_fake_hardware_str = context.perform_substitution(use_fake_hardware)
    can_fd_str = context.perform_substitution(can_fd)
    control_mode_str = context.perform_substitution(control_mode)
    right_can_interface_str = context.perform_substitution(right_can_interface)
    left_can_interface_str = context.perform_substitution(left_can_interface)
    arm_prefix_str = context.perform_substitution(arm_prefix)

    xacro_path = os.path.join(
        get_package_share_directory(description_package_str),
        "urdf",
        "robot",
        description_file_str,
    )

    robot_description = xacro.process_file(
        xacro_path,
        mappings={
            "arm_type": arm_type_str,
            "bimanual": "true",
            "use_fake_hardware": use_fake_hardware_str,
            "ros2_control": "true",
            "can_fd": can_fd_str,
            "control_mode": control_mode_str,
            "left_can_interface": left_can_interface_str,
            "right_can_interface": right_can_interface_str,
        },
    ).toprettyxml(indent="  ")

    return robot_description



def simulation_moveit_nodes(context, moveit_params, rviz_config):
    """Start MoveIt with explicit acceleration limits for fake-hardware tests."""
    fake_hardware = context.perform_substitution(
        LaunchConfiguration("use_fake_hardware")
    ).strip().lower()
    if fake_hardware not in ("true", "1"):
        raise RuntimeError(
            "Simulation acceleration overrides require use_fake_hardware:=true."
        )

    acceleration_text = context.perform_substitution(
        LaunchConfiguration("joint_acceleration_limit")
    ).strip()
    legacy_acceleration_text = context.perform_substitution(
        LaunchConfiguration("simulation_acceleration_limit")
    ).strip()
    if legacy_acceleration_text:
        acceleration_text = legacy_acceleration_text
    try:
        acceleration_value = float(acceleration_text)
    except ValueError as error:
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10."
        ) from error

    if (
        not math.isfinite(acceleration_value)
        or not acceleration_value.is_integer()
        or not 1.0 <= acceleration_value <= 10.0
    ):
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10 rad/s^2."
        )
    acceleration_limit = int(acceleration_value)

    parameters = dict(moveit_params)
    planning_parameters = dict(
        parameters.get("robot_description_planning", {})
    )
    joint_limits = dict(planning_parameters.get("joint_limits", {}))

    for side in ("left", "right"):
        for joint_index in range(1, 8):
            joint_name = f"openarmx_{side}_joint{joint_index}"
            if joint_name not in joint_limits:
                raise RuntimeError(
                    f"MoveIt joint limits are missing {joint_name}."
                )
            joint_limit = dict(joint_limits[joint_name])
            joint_limit["has_acceleration_limits"] = True
            joint_limit["max_acceleration"] = float(acceleration_limit)
            joint_limits[joint_name] = joint_limit

    planning_parameters["joint_limits"] = joint_limits
    parameters["robot_description_planning"] = planning_parameters
    print(
        "[MOVEIT_ACCELERATION] Applied joint acceleration limit: "
        f"{acceleration_limit:.2f} rad/s^2 to all 14 fake-hardware arm joints."
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[parameters],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        condition=IfCondition(LaunchConfiguration("start_rviz")),
        arguments=["-d", rviz_config],
        parameters=[parameters],
    )
    return [move_group_node, rviz_node]


def robot_nodes_spawner(
    context: LaunchContext,
    description_package,
    description_file,
    arm_type,
    use_fake_hardware,
    controllers_file,
    can_fd,
    control_mode,
    right_can_interface,
    left_can_interface,
    arm_prefix,
):
    robot_description = generate_robot_description(
        context,
        description_package,
        description_file,
        arm_type,
        use_fake_hardware,
        can_fd,
        control_mode,
        right_can_interface,
        left_can_interface,
        arm_prefix,
    )

    controllers_file_str = context.perform_substitution(controllers_file)
    robot_description_param = {"robot_description": robot_description}

    robot_state_pub_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[robot_description_param],
    )

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        output="both",
        parameters=[robot_description_param, controllers_file_str],
    )

    return [robot_state_pub_node, control_node]


def controller_spawner(context: LaunchContext, robot_controller):
    robot_controller_str = context.perform_substitution(robot_controller)

    if robot_controller_str == "forward_position_controller":
        left = "left_forward_position_controller"
        right = "right_forward_position_controller"
    elif robot_controller_str == "joint_trajectory_controller":
        left = "left_joint_trajectory_controller"
        right = "right_joint_trajectory_controller"
    else:
        raise ValueError(f"Unknown robot_controller: {robot_controller_str}")

    return [
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=[left, right, "-c", "/controller_manager"],
        )
    ]


def generate_launch_description():
    print("\033[92m" + "="*60)
    print("  OpenArm Bimanual MoveIt Demo - SIMULATION MODE")
    print("  Running with fake hardware (no real robot required)")
    print("="*60 + "\033[0m")

    declared_arguments = [
        DeclareLaunchArgument(
            "start_rviz", default_value="true",
            description="Start the standalone RViz window",
        ),
        DeclareLaunchArgument(
            "description_package",
            default_value="openarmx_description",
            description="Package containing robot description files",
        ),
        DeclareLaunchArgument(
            "description_file",
            default_value="v10.urdf.xacro",
            description="URDF/Xacro file name",
        ),
        DeclareLaunchArgument(
            "arm_type",
            default_value="v10",
            description="Robot arm type",
        ),
        DeclareLaunchArgument(
            "use_fake_hardware",
            default_value="true",
            description="Use fake hardware (simulation mode)",
        ),
        DeclareLaunchArgument(
            "joint_acceleration_limit",
            default_value="1",
            description="MoveIt joint acceleration limit in rad/s^2 (integer 1 to 10).",
        ),
        DeclareLaunchArgument(
            "simulation_acceleration_limit",
            default_value="",
            description="Deprecated compatibility alias for joint_acceleration_limit.",
        ),
        DeclareLaunchArgument(
            "robot_controller",
            default_value="joint_trajectory_controller",
            choices=["forward_position_controller", "joint_trajectory_controller"],
            description="Controller type to use",
        ),
        DeclareLaunchArgument(
            "runtime_config_package",
            default_value="openarmx_bringup",
            description="Package containing runtime config files",
        ),
        DeclareLaunchArgument(
            "arm_prefix",
            default_value="",
            description="Prefix for arm joints",
        ),
        DeclareLaunchArgument(
            "right_can_interface",
            default_value="can0",
            description="CAN interface for right arm (unused in simulation)",
        ),
        DeclareLaunchArgument(
            "left_can_interface",
            default_value="can1",
            description="CAN interface for left arm (unused in simulation)",
        ),
        DeclareLaunchArgument(
            "controllers_file",
            default_value="openarmx_v10_bimanual_controllers.yaml",
            description="Controller configuration file",
        ),
        DeclareLaunchArgument(
            "can_fd",
            default_value="false",
            description="Enable CAN-FD (unused in simulation)",
        ),
        DeclareLaunchArgument(
            "control_mode",
            default_value="mit",
            choices=["mit", "csp"],
            description="Control mode (unused in simulation)",
        ),
    ]

    description_package = LaunchConfiguration("description_package")
    description_file = LaunchConfiguration("description_file")
    arm_type = LaunchConfiguration("arm_type")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")
    robot_controller = LaunchConfiguration("robot_controller")
    runtime_config_package = LaunchConfiguration("runtime_config_package")
    controllers_file = LaunchConfiguration("controllers_file")
    right_can_interface = LaunchConfiguration("right_can_interface")
    left_can_interface = LaunchConfiguration("left_can_interface")
    arm_prefix = LaunchConfiguration("arm_prefix")
    can_fd = LaunchConfiguration("can_fd")
    control_mode = LaunchConfiguration("control_mode")

    controllers_file_path = PathJoinSubstitution(
        [FindPackageShare(runtime_config_package), "config",
         "v10_controllers", controllers_file]
    )

    # Robot nodes spawner
    robot_nodes_spawner_func = OpaqueFunction(
        function=robot_nodes_spawner,
        args=[
            description_package,
            description_file,
            arm_type,
            use_fake_hardware,
            controllers_file_path,
            can_fd,
            control_mode,
            right_can_interface,
            left_can_interface,
            arm_prefix,
        ],
    )

    # Joint state broadcaster spawner
    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster",
                   "--controller-manager", "/controller_manager"],
    )

    # Arm controller spawner
    controller_spawner_func = OpaqueFunction(
        function=controller_spawner,
        args=[robot_controller]
    )

    # The painting simulation only needs the two arm trajectory controllers.
    # The optional gripper controller depends on a separate controller plugin
    # that is not required by the spray-painting workflow.
    # Delayed spawners to ensure proper initialization order
    delayed_jsb = TimerAction(period=2.0, actions=[jsb_spawner])
    delayed_arm_ctrl = TimerAction(period=3.0, actions=[controller_spawner_func])

    # MoveIt configuration
    moveit_config = MoveItConfigsBuilder(
        "openarmx_bimanual", package_name="openarmx_bimanual_moveit_config"
    ).to_moveit_configs()

    moveit_params = moveit_config.to_dict()
    # This simulation launch has no depth camera. Omit the optional sensor
    # parameter entirely; an empty list is normalized to an unsupported
    # empty tuple by launch_ros parameter handling on this ROS 2 setup.
    moveit_params.pop("sensors", None)

    # RViz configuration
    rviz_cfg = os.path.join(
        get_package_share_directory("openarmx_bimanual_moveit_config"),
        "config",
        "moveit.rviz"
    )

    moveit_nodes_func = OpaqueFunction(
        function=simulation_moveit_nodes,
        args=[moveit_params, rviz_cfg],
    )

    return LaunchDescription(
        declared_arguments
        + [
            robot_nodes_spawner_func,
            delayed_jsb,
            delayed_arm_ctrl,
            moveit_nodes_func,
        ]
    )
