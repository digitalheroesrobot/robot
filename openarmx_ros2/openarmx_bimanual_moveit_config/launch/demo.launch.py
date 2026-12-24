# Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
#
# Copyright (c) 2026 Chengdu Changshu Robot Co., Ltd.
# https://www.openarmx.com
#
# This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike
# 4.0 International License (CC BY-NC-SA 4.0).
# To view a copy of this license, visit:
#
# http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.


import os
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import (
    get_package_share_directory,
)
from launch import LaunchDescription, LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    TimerAction,
    OpaqueFunction,
    GroupAction,
    EmitEvent,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.conditions import IfCondition
from launch.logging import get_logger
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder

from openarmx_arm_driver.robot import Arm
from math import pi
import tempfile

SIMULATION_ROBOT_WORLD_XYZ = "0.940 0.655 0.800"
SIMULATION_ROBOT_WORLD_RPY = "0.0 0.0 3.141592653589793"


def generate_robot_description(
    context: LaunchContext,
    description_package,
    description_file,
    arm_type,
    use_fake_hardware,
    can_fd,
    control_mode,
    left_can_interface,
    arm_prefix,
):
    """Render the left-arm-only robot description."""
    description_package_str = context.perform_substitution(description_package)
    description_file_str = context.perform_substitution(description_file)
    arm_type_str = context.perform_substitution(arm_type)
    use_fake_hardware_value = context.perform_substitution(
        use_fake_hardware
    ).strip().lower()
    if use_fake_hardware_value not in ("true", "false", "1", "0"):
        raise RuntimeError("use_fake_hardware must be true or false.")
    use_fake_hardware_str = (
        "true" if use_fake_hardware_value in ("true", "1") else "false"
    )
    can_fd_str = context.perform_substitution(can_fd)
    control_mode_str = context.perform_substitution(control_mode)
    left_can_interface_str = context.perform_substitution(left_can_interface)

    xacro_path = os.path.join(
        get_package_share_directory(description_package_str),
        "urdf",
        "robot",
        description_file_str,
    )

    return xacro.process_file(
        xacro_path,
        mappings={
            "arm_type": arm_type_str,
            "bimanual": "true",
            "use_fake_hardware": use_fake_hardware_str,
            "ros2_control": "true",
            "can_fd": can_fd_str,
            "control_mode": control_mode_str,
            "left_can_interface": left_can_interface_str,
            "xyz": SIMULATION_ROBOT_WORLD_XYZ,
            "rpy": SIMULATION_ROBOT_WORLD_RPY,
        },
    ).toprettyxml(indent="  ")

def robot_nodes_spawner(
    context: LaunchContext,
    description_package,
    description_file,
    arm_type,
    use_fake_hardware,
    controllers_file,
    can_fd,
    control_mode,
    left_can_interface,
    arm_prefix,
    moveit_params,
):
    robot_description = generate_robot_description(
        context,
        description_package,
        description_file,
        arm_type,
        use_fake_hardware,
        can_fd,
        control_mode,
        left_can_interface,
        arm_prefix,
    )

    moveit_params["robot_description"] = robot_description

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

def check_motor_status(
    context,
    left_can_interface,
    can_fd,
    use_fake_hardware,
    controllers_file,
    description_package,
    description_file,
    arm_type,
    control_mode,
    arm_prefix,
):
    """Validate the real robot configuration and hardware feedback before startup."""
    fake_hardware = context.perform_substitution(use_fake_hardware).strip().lower()
    if fake_hardware not in ("false", "0"):
        raise RuntimeError(
            "The real-hardware launch requires use_fake_hardware:=false."
        )

    can_interface = context.perform_substitution(left_can_interface).strip()
    if not can_interface:
        raise RuntimeError("left_can_interface must not be empty.")

    can_fd_enabled = context.perform_substitution(can_fd).strip().lower()
    if can_fd_enabled not in ("true", "false", "1", "0"):
        raise RuntimeError("can_fd must be true or false.")
    can_fd_enabled = can_fd_enabled in ("true", "1")

    expected_joints = [f"openarmx_left_joint{index}" for index in range(1, 8)]

    controller_path = Path(
        context.perform_substitution(controllers_file)
    ).expanduser()
    if not controller_path.is_file():
        raise RuntimeError(
            f"Runtime controller configuration not found: {controller_path}"
        )
    try:
        runtime_config = yaml.safe_load(
            controller_path.read_text(encoding="utf-8")
        ) or {}
    except (OSError, yaml.YAMLError) as error:
        raise RuntimeError(
            f"Could not parse runtime controller configuration: {error}"
        ) from error

    manager_parameters = (
        runtime_config.get("controller_manager", {}).get("ros__parameters", {})
    )
    if manager_parameters.get("joint_state_broadcaster", {}).get("type") != (
        "joint_state_broadcaster/JointStateBroadcaster"
    ):
        raise RuntimeError(
            "Runtime configuration has an invalid Joint State Broadcaster type."
        )
    if manager_parameters.get("left_joint_trajectory_controller", {}).get("type") != (
        "joint_trajectory_controller/JointTrajectoryController"
    ):
        raise RuntimeError(
            "Runtime configuration has an invalid left trajectory controller type."
        )

    trajectory_parameters = (
        runtime_config.get("left_joint_trajectory_controller", {})
        .get("ros__parameters", {})
    )
    if trajectory_parameters.get("joints") != expected_joints:
        raise RuntimeError(
            "Runtime trajectory controller must contain exactly left joints 1-7."
        )
    if trajectory_parameters.get("command_interfaces") != ["position"]:
        raise RuntimeError(
            "Runtime trajectory controller must command the position interface only."
        )
    if trajectory_parameters.get("state_interfaces") != ["position", "velocity"]:
        raise RuntimeError(
            "Runtime trajectory controller state interfaces must be position and velocity; "
            "the effort state interface is not valid for this controller."
        )

    moveit_controller_path = (
        Path(get_package_share_directory("openarmx_bimanual_moveit_config"))
        / "config"
        / "moveit_controllers.yaml"
    )
    if not moveit_controller_path.is_file():
        raise RuntimeError(
            f"MoveIt controller configuration not found: {moveit_controller_path}"
        )
    try:
        moveit_controller_config = yaml.safe_load(
            moveit_controller_path.read_text(encoding="utf-8")
        ) or {}
    except (OSError, yaml.YAMLError) as error:
        raise RuntimeError(
            f"Could not parse MoveIt controller configuration: {error}"
        ) from error

    moveit_manager = moveit_controller_config.get(
        "moveit_simple_controller_manager", {}
    )
    if moveit_manager.get("controller_names") != [
        "left_joint_trajectory_controller"
    ]:
        raise RuntimeError(
            "MoveIt must use only left_joint_trajectory_controller."
        )
    moveit_trajectory = moveit_manager.get(
        "left_joint_trajectory_controller", {}
    )
    if (
        moveit_trajectory.get("type") != "FollowJointTrajectory"
        or moveit_trajectory.get("action_ns") != "follow_joint_trajectory"
        or moveit_trajectory.get("joints") != expected_joints
    ):
        raise RuntimeError(
            "MoveIt FollowJointTrajectory configuration does not match left joints 1-7."
        )

    robot_description = generate_robot_description(
        context,
        description_package,
        description_file,
        arm_type,
        use_fake_hardware,
        can_fd,
        control_mode,
        left_can_interface,
        arm_prefix,
    )
    try:
        robot_xml = ET.fromstring(robot_description)
    except ET.ParseError as error:
        raise RuntimeError(
            f"Generated robot description is invalid XML: {error}"
        ) from error

    control_blocks = robot_xml.findall(".//ros2_control")
    if len(control_blocks) != 1:
        raise RuntimeError(
            f"Expected one ros2_control hardware block, found {len(control_blocks)}."
        )
    hardware_block = control_blocks[0]
    plugin = hardware_block.findtext("./hardware/plugin", default="").strip()
    if plugin != "openarmx_hardware/OpenArmX_v10HW":
        raise RuntimeError(
            f"Unexpected real hardware plugin in robot description: {plugin or 'missing'}."
        )

    hardware_parameters = {
        parameter.get("name"): (parameter.text or "").strip()
        for parameter in hardware_block.findall("./hardware/param")
    }
    if hardware_parameters.get("can_interface") != can_interface:
        raise RuntimeError(
            "Robot description CAN interface does not match the preflight interface."
        )
    if hardware_parameters.get("arm_prefix") != "left_":
        raise RuntimeError(
            "Robot description is not configured for the left-arm joint prefix."
        )
    if hardware_parameters.get("hand", "").lower() != "false":
        raise RuntimeError(
            "Real left-arm MoveIt must exclude gripper motor ID 8."
        )

    described_joints = [
        joint.get("name") for joint in hardware_block.findall("./joint")
    ]
    if described_joints != expected_joints:
        raise RuntimeError(
            "Robot description must expose exactly left arm joints 1-7, with no gripper."
        )

    for joint in hardware_block.findall("./joint"):
        command_names = [
            interface.get("name")
            for interface in joint.findall("./command_interface")
        ]
        state_names = [
            interface.get("name")
            for interface in joint.findall("./state_interface")
        ]
        if command_names != ["position", "velocity", "effort"]:
            raise RuntimeError(
                f"{joint.get('name')} has unexpected hardware command interfaces."
            )
        if state_names != ["position", "velocity", "effort"]:
            raise RuntimeError(
                f"{joint.get('name')} has unexpected hardware state interfaces."
            )

    print(
        "[PREFLIGHT] Runtime controller YAML, MoveIt controller mapping, "
        "V10 left-arm Xacro, hardware plugin, CAN selection, and seven-joint "
        "interface mapping: OK."
    )

    try:
        can_result = subprocess.run(
            ["ip", "-details", "link", "show", "dev", can_interface],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Could not inspect SocketCAN interface {can_interface}: {error}"
        ) from error

    can_output = can_result.stdout + can_result.stderr
    if can_result.returncode != 0:
        raise RuntimeError(
            f"SocketCAN interface {can_interface} is unavailable: "
            f"{can_output.strip()}"
        )

    first_line = can_output.splitlines()[0] if can_output.splitlines() else ""
    if (
        not re.search(r"<[^>]*\bUP\b", first_line)
        and not re.search(r"\bstate\s+UP\b", can_output)
    ):
        raise RuntimeError(
            f"SocketCAN interface {can_interface} is not UP."
        )

    bitrate_match = re.search(r"\bbitrate\s+(\d+)\b", can_output)
    if not bitrate_match or int(bitrate_match.group(1)) != 1000000:
        actual_bitrate = bitrate_match.group(1) if bitrate_match else "unknown"
        raise RuntimeError(
            f"{can_interface} nominal bitrate must be 1000000 bit/s; "
            f"detected {actual_bitrate}."
        )

    fd_is_enabled = bool(re.search(r"\bfd\s+on\b", can_output))
    if fd_is_enabled != can_fd_enabled:
        expected = "enabled" if can_fd_enabled else "disabled"
        detected = "enabled" if fd_is_enabled else "disabled"
        raise RuntimeError(
            f"{can_interface} CAN-FD mode mismatch: expected {expected}, "
            f"detected {detected}."
        )

    arm = None
    try:
        arm = Arm(
            can_channel=can_interface,
            side="left",
            motor_ids=list(range(1, 8)),
            auto_enable_can=False,
            bitrate=1000000,
        )
        if list(arm.motor_ids) != list(range(1, 8)):
            raise RuntimeError(
                "Left-arm motor list is not restricted to IDs 1-7."
            )

        for motor_id in range(1, 8):
            status = arm.get_status(motor_id, timeout=0.5)
            if not isinstance(status, dict) or "angle" not in status:
                raise RuntimeError(
                    f"Left motor {motor_id}: no valid position feedback."
                )
            angle = float(status["angle"])
            if not math.isfinite(angle):
                raise RuntimeError(
                    f"Left motor {motor_id}: invalid position feedback."
                )

            limits = arm.get_motor_limits(motor_id)
            p_min = float(limits["P_MIN"])
            p_max = float(limits["P_MAX"])
            if not (math.isfinite(p_min) and math.isfinite(p_max)):
                raise RuntimeError(
                    f"Left motor {motor_id}: invalid configured position limits."
                )
            if not p_min <= angle <= p_max:
                raise RuntimeError(
                    f"Left motor {motor_id}: feedback is outside motor position limits."
                )
            if abs(angle) > 30 * math.pi / 180:
                raise RuntimeError(
                    f"Left motor {motor_id}: angle exceeds 30 degrees from zero."
                )

            print(
                f"[PREFLIGHT] CAN {can_interface}, left motor {motor_id}, "
                f"position={angle:.6f} rad: OK"
            )

        print(
            "[PREFLIGHT] CAN interface and all seven left-arm motor feedback "
            "checks passed. No motor enable or motion command was issued."
        )
    finally:
        if arm is not None:
            arm.close()

    return []

def effort_controller_spawner(context: LaunchContext):
    return [Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "left_forward_effort_controller",
            "-c", "/controller_manager",
        ],
    )]

def gravity_comp_node_launcher(
    context: LaunchContext,
    description_package,
    description_file,
    arm_type,
    use_fake_hardware,
    can_fd,
    control_mode,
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
        left_can_interface,
        arm_prefix,
    )

    urdf_path = "/tmp/v10_left_arm_gravity.urdf"
    with open(urdf_path, "w") as f:
        f.write(robot_description)

    return [Node(
        package="openarmx_gravity_comp",
        executable="gravity_comp_node",
        name="gravity_comp_node",
        output="screen",
        parameters=[{
            "urdf_path": urdf_path,
            "g_scale": 1.05,
            "enable_left": True,
            "verbose": False,
        }],
    )]

def real_hardware_moveit_nodes(context, moveit_params, rviz_config):
    """Apply the selected planning acceleration limit before starting real MoveIt."""
    fake_hardware = context.perform_substitution(
        LaunchConfiguration("use_fake_hardware")
    ).strip().lower()
    if fake_hardware in ("true", "1"):
        raise RuntimeError(
            "The real-hardware acceleration launch requires use_fake_hardware:=false."
        )

    acceleration_text = context.perform_substitution(
        LaunchConfiguration("joint_acceleration_limit")
    ).strip()
    try:
        acceleration_limit = int(acceleration_text)
    except ValueError as error:
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10."
        ) from error
    if not 1 <= acceleration_limit <= 10:
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10 rad/s^2."
        )

    parameters = dict(moveit_params)
    parameters.pop("sensors", None)
    planning_parameters = dict(
        parameters.get("robot_description_planning", {})
    )
    joint_limits = dict(planning_parameters.get("joint_limits", {}))

    for joint_index in range(1, 8):
        joint_name = f"openarmx_left_joint{joint_index}"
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
        f"{acceleration_limit:.2f} rad/s^2 to all seven real-hardware left-arm joints. "
        "The motor driver does not receive a direct acceleration command."
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            parameters,
            # {"capabilities": "move_group/ExecuteTaskSolutionCapability"},
        ],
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


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(
            "start_rviz", default_value="true",
            description="Start the standalone RViz window",
        ),
        DeclareLaunchArgument(
            "description_package",
            default_value="openarmx_description",
        ),
        DeclareLaunchArgument(
            "description_file",
            default_value="v10.urdf.xacro",
        ),
        DeclareLaunchArgument("arm_type", default_value="v10"),
        DeclareLaunchArgument("use_fake_hardware", default_value="false"),
        DeclareLaunchArgument(
            "joint_acceleration_limit",
            default_value="1",
            description="Real-hardware MoveIt joint acceleration limit in rad/s^2 (integer 1 to 10).",
        ),
        DeclareLaunchArgument(
            "robot_controller",
            default_value="joint_trajectory_controller",
            choices=["joint_trajectory_controller"],
        ),
        DeclareLaunchArgument(
            "runtime_config_package", default_value="openarmx_bringup"
        ),
        DeclareLaunchArgument("arm_prefix", default_value=""),
        DeclareLaunchArgument("left_can_interface", default_value="can1"),
        DeclareLaunchArgument(
            "controllers_file",
            default_value="openarmx_v10_bimanual_controllers.yaml",
        ),
        DeclareLaunchArgument(
            "can_fd",
            default_value="false",
            description="Enable CAN-FD for the left arm (true) or use classic CAN (false).",
        ),
        DeclareLaunchArgument(
            "control_mode",
            default_value="mit",
            choices=["mit", "csp"],
            description="Low-level control mode for motors: 'mit' motion-control or 'csp' position mode.",
        ),
        DeclareLaunchArgument(
            "enable_forward_effort",
            default_value="false",
            description="Enable gravity compensation feedforward (effort controllers + gravity_comp_node).",
        ),
    ]

    description_package = LaunchConfiguration("description_package")
    description_file = LaunchConfiguration("description_file")
    arm_type = LaunchConfiguration("arm_type")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")
    robot_controller = LaunchConfiguration("robot_controller")
    runtime_config_package = LaunchConfiguration("runtime_config_package")
    controllers_file = LaunchConfiguration("controllers_file")
    left_can_interface = LaunchConfiguration("left_can_interface")
    arm_prefix = LaunchConfiguration("arm_prefix")
    can_fd = LaunchConfiguration("can_fd")
    control_mode = LaunchConfiguration("control_mode")
    enable_forward_effort = LaunchConfiguration("enable_forward_effort")

    controllers_file = PathJoinSubstitution(
        [FindPackageShare(runtime_config_package), "config",
         "v10_controllers", controllers_file]
    )

    preflight_func = OpaqueFunction(
        function=check_motor_status,
        args=[
        left_can_interface,
        can_fd,
        use_fake_hardware,
        controllers_file,
        description_package,
        description_file,
        arm_type,
        control_mode,
        arm_prefix,
    ],
    )

    moveit_config = MoveItConfigsBuilder(
        "openarmx_bimanual", package_name="openarmx_bimanual_moveit_config"
    ).to_moveit_configs()

    moveit_params = moveit_config.to_dict()

    robot_nodes_spawner_func = OpaqueFunction(
        function=robot_nodes_spawner,
        args=[
            description_package,
            description_file,
            arm_type,
            use_fake_hardware,
            controllers_file,
            can_fd,
            control_mode,
            left_can_interface,
            arm_prefix,
            moveit_params,
        ],
    )

    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30",
            "--service-call-timeout", "10",
        ],
        output="screen",
    )

    trajectory_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "left_joint_trajectory_controller",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30",
            "--service-call-timeout", "10",
        ],
        output="screen",
    )

    delayed_jsb = TimerAction(period=1.0, actions=[jsb_spawner])

    def start_trajectory_after_jsb(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(
                reason="Joint State Broadcaster failed to become active."
            ))]
        return [trajectory_spawner]

    def start_moveit_after_trajectory(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(
                reason="Left joint trajectory controller failed to become active."
            ))]
        return [moveit_nodes_func, forward_effort_group]

    jsb_exit_handler = RegisterEventHandler(
        OnProcessExit(
            target_action=jsb_spawner,
            on_exit=start_trajectory_after_jsb,
        )
    )
    trajectory_exit_handler = RegisterEventHandler(
        OnProcessExit(
            target_action=trajectory_spawner,
            on_exit=start_moveit_after_trajectory,
        )
    )

    effort_controller_spawner_func = OpaqueFunction(
        function=effort_controller_spawner)

    gravity_comp_node_launcher_func = OpaqueFunction(
        function=gravity_comp_node_launcher,
        args=[
            description_package,
            description_file,
            arm_type,
            use_fake_hardware,
            can_fd,
            control_mode,
            left_can_interface,
            arm_prefix,
        ],
    )

    delayed_effort_controller = TimerAction(
        period=3.0, actions=[effort_controller_spawner_func])
    delayed_gravity_comp = TimerAction(
        period=4.0, actions=[gravity_comp_node_launcher_func])

    forward_effort_group = GroupAction(
        condition=IfCondition(enable_forward_effort),
        actions=[
            delayed_effort_controller,
            delayed_gravity_comp,
        ],
    )

    rviz_cfg = os.path.join(
        get_package_share_directory(
            "openarmx_bimanual_moveit_config"), "config", "moveit.rviz"
    )

    moveit_nodes_func = OpaqueFunction(
        function=real_hardware_moveit_nodes,
        args=[moveit_params, rviz_cfg],
    )

    return LaunchDescription(
        declared_arguments
        + [
            preflight_func,
            robot_nodes_spawner_func,
            delayed_jsb,
            jsb_exit_handler,
            trajectory_exit_handler,
        ]
    )