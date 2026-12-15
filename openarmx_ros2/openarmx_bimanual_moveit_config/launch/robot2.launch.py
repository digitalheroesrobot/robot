#!/usr/bin/env python3
"""Physical hardware stack for OpenArmX Robot 2 (V10_1 left arm)."""

import copy
import json
import math
import os
import re
import subprocess

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    EmitEvent,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


ROBOT_NAME = "robot2"
ROBOT_NAMESPACE = "/robot2"
DEFAULT_CAN_INTERFACE = "can1"
JOINT_PREFIX = "openarmx_robot2_left_joint"
TRAJECTORY_CONTROLLER = "robot2_left_joint_trajectory_controller"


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


def generate_robot_description(
    context: LaunchContext,
    description_package,
    description_file,
    can_interface,
    can_fd,
    control_mode,
):
    """Generate the namespaced V10_1 left-arm robot description."""
    package_name = context.perform_substitution(description_package)
    file_name = context.perform_substitution(description_file)
    can_name = context.perform_substitution(can_interface).strip()
    can_fd_value = context.perform_substitution(can_fd).strip().lower()
    control_mode_value = context.perform_substitution(control_mode).strip().lower()

    xacro_path = os.path.join(
        get_package_share_directory(package_name),
        "urdf",
        "robot",
        file_name,
    )
    return xacro.process_file(
        xacro_path,
        mappings={
            "can_interface": can_name,
            "use_fake_hardware": "false",
            "fake_sensor_commands": "false",
            "can_fd": "true" if can_fd_value in ("true", "1") else "false",
            "control_mode": control_mode_value,
        },
    ).toprettyxml(indent="  ")


def check_motor_status(
    context: LaunchContext,
    can_interface,
    can_fd,
):
    """Check the selected CAN interface and seven motor feedback values before startup."""
    can_name = context.perform_substitution(can_interface).strip()
    if not can_name:
        raise RuntimeError("can_interface must not be empty.")

    can_fd_value = context.perform_substitution(can_fd).strip().lower()
    if can_fd_value not in ("true", "false", "1", "0"):
        raise RuntimeError("can_fd must be true or false.")
    can_fd_enabled = can_fd_value in ("true", "1")

    try:
        result = subprocess.run(
            ["ip", "-details", "link", "show", "dev", can_name],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Could not inspect CAN interface {can_name}: {error}") from error

    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError(
            f"CAN interface {can_name} is unavailable: {output.strip()}"
        )

    first_line = output.splitlines()[0] if output.splitlines() else ""
    if (
        not re.search(r"<[^>]*\\bUP\\b", first_line)
        and not re.search(r"\\bstate\\s+UP\\b", output)
    ):
        raise RuntimeError(f"CAN interface {can_name} is not UP.")

    bitrate = re.search(r"\\bbitrate\\s+(\\d+)\\b", output)
    if not bitrate or int(bitrate.group(1)) != 1000000:
        actual = bitrate.group(1) if bitrate else "unknown"
        raise RuntimeError(
            f"{can_name} nominal bitrate must be 1000000 bit/s; detected {actual}."
        )

    fd_enabled = bool(re.search(r"\\bfd\\s+on\\b", output))
    if fd_enabled != can_fd_enabled:
        raise RuntimeError(
            f"{can_name} CAN-FD mode does not match the launch argument."
        )

    from openarmx_arm_driver.robot import Arm

    arm = None
    try:
        arm = Arm(
            can_channel=can_name,
            side="left",
            motor_ids=list(range(1, 8)),
            auto_enable_can=False,
            bitrate=1000000,
        )
        if list(arm.motor_ids) != list(range(1, 8)):
            raise RuntimeError("Motor list must be restricted to IDs 1-7.")

        for motor_id in range(1, 8):
            status = arm.get_status(motor_id, timeout=0.5)
            if not isinstance(status, dict) or "angle" not in status:
                raise RuntimeError(f"Motor {motor_id}: no valid position feedback.")
            angle = float(status["angle"])
            if not math.isfinite(angle):
                raise RuntimeError(f"Motor {motor_id}: invalid position feedback.")

            limits = arm.get_motor_limits(motor_id)
            p_min = float(limits["P_MIN"])
            p_max = float(limits["P_MAX"])
            if not (
                math.isfinite(p_min)
                and math.isfinite(p_max)
                and p_min <= angle <= p_max
            ):
                raise RuntimeError(
                    f"Motor {motor_id}: feedback is outside configured position limits."
                )
            if abs(angle) > math.radians(30):
                raise RuntimeError(
                    f"Motor {motor_id}: position exceeds 30 degrees from zero."
                )
            print(
                f"[PREFLIGHT] {can_name} motor {motor_id}: "
                f"{angle:.6f} rad OK"
            )

        print(
            f"[PREFLIGHT] {can_name}: all seven motors checked. "
            "No enable or motion command was issued."
        )
    finally:
        if arm is not None:
            arm.close()

    return []


def real_hardware_moveit_nodes(context, moveit_params, rviz_config):
    """Apply the planning acceleration limit and create the namespaced MoveIt nodes."""
    acceleration_text = context.perform_substitution(
        LaunchConfiguration("joint_acceleration_limit")
    ).strip()
    try:
        acceleration_value = float(acceleration_text)
    except ValueError as error:
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10."
        ) from error
    if (
        not acceleration_value.is_integer()
        or not 1.0 <= acceleration_value <= 10.0
    ):
        raise RuntimeError(
            "joint_acceleration_limit must be an integer from 1 to 10 rad/s^2."
        )
    acceleration_limit = int(acceleration_value)

    parameters = copy.deepcopy(moveit_params)
    planning_parameters = parameters.setdefault("robot_description_planning", {})
    joint_limits = planning_parameters.setdefault("joint_limits", {})
    for index in range(1, 8):
        joint_name = f"{JOINT_PREFIX}{index}"
        if joint_name not in joint_limits:
            raise RuntimeError(f"MoveIt joint limits are missing {joint_name}.")
        joint_limit = dict(joint_limits[joint_name])
        joint_limit["has_acceleration_limits"] = True
        joint_limit["max_acceleration"] = float(acceleration_limit)
        joint_limits[joint_name] = joint_limit

    print(
        f"[{ROBOT_NAME.upper()}_ACCELERATION] Applied "
        f"{acceleration_limit} rad/s^2 to all seven joints."
    )

    actions = [
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            name="move_group",
            namespace=ROBOT_NAMESPACE,
            output="screen",
            parameters=[parameters],
            remappings=[("joint_states", f"{ROBOT_NAMESPACE}/joint_states")],
        )
    ]
    if context.perform_substitution(
        LaunchConfiguration("start_rviz")
    ).strip().lower() in ("true", "1"):
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name=f"{ROBOT_NAME}_rviz",
                output="screen",
                parameters=[parameters],
            )
        )
    return actions


def robot_nodes_spawner(
    context: LaunchContext,
    description_package,
    description_file,
    can_interface,
    can_fd,
    control_mode,
):
    """Create robot state, ros2_control, world transform, and controller spawners."""
    description = generate_robot_description(
        context,
        description_package,
        description_file,
        can_interface,
        can_fd,
        control_mode,
    )

    description_share = get_package_share_directory(
        context.perform_substitution(description_package)
    )
    config_share = get_package_share_directory("openarmx_bimanual_moveit_config")
    moveit_config = MoveItConfigsBuilder(
        "openarmx_bimanual",
        package_name="openarmx_bimanual_moveit_config",
    ).to_moveit_configs()
    moveit_params = _rename(copy.deepcopy(moveit_config.to_dict()))

    srdf_path = os.path.join(
        config_share, "config", f"openarmx_{ROBOT_NAME}.srdf"
    )
    with open(srdf_path, "r", encoding="utf-8") as stream:
        moveit_params["robot_description_semantic"] = stream.read()
    moveit_params["robot_description"] = description
    moveit_params.pop("sensors", None)

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name=f"{ROBOT_NAME}_state_publisher",
        namespace=ROBOT_NAMESPACE,
        output="screen",
        parameters=[{"robot_description": description}],
        remappings=[("joint_states", f"{ROBOT_NAMESPACE}/joint_states")],
    )
    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        namespace=ROBOT_NAMESPACE,
        output="screen",
        parameters=[
            {"robot_description": description},
            os.path.join(config_share, "config", f"{ROBOT_NAME}_ros2_controllers.yaml"),
        ],
        remappings=[("joint_states", f"{ROBOT_NAMESPACE}/joint_states")],
    )

    world_pose_path = os.path.join(
        os.path.expanduser("~"),
        ".local",
        "share",
        "OpenArmXControlStation",
        f"{ROBOT_NAME}_world_pose.json",
    )
    world_pose = {
        "x": 0.3945,
        "y": -0.5,
        "z": 0.5,
        "roll": 0,
        "pitch": 0,
        "yaw": 60
}
    if os.path.isfile(world_pose_path):
        try:
            with open(world_pose_path, "r", encoding="utf-8") as stream:
                saved_pose = json.load(stream)
            for key in world_pose:
                value = float(saved_pose[key])
                valid = (
                    -5.0 <= value <= 5.0
                    if key in ("x", "y", "z")
                    else -360.0 <= value <= 360.0
                )
                if not valid:
                    raise ValueError(
                        f"{ROBOT_NAME} world pose value out of range: {key}"
                    )
                world_pose[key] = value
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Could not load {ROBOT_NAME} world pose: {error}"
            ) from error

    world_transform = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"{ROBOT_NAME}_world_transform",
        arguments=[
            "--x", str(world_pose["x"]),
            "--y", str(world_pose["y"]),
            "--z", str(world_pose["z"]),
            "--roll", str(math.radians(world_pose["roll"])),
            "--pitch", str(math.radians(world_pose["pitch"])),
            "--yaw", str(math.radians(world_pose["yaw"])),
            "--frame-id", "world",
            "--child-frame-id", f"{ROBOT_NAME}_world",
        ],
    )

    joint_state_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace=ROBOT_NAMESPACE,
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            f"{ROBOT_NAMESPACE}/controller_manager",
            "--controller-manager-timeout",
            "30",
            "--service-call-timeout",
            "10",
        ],
        output="screen",
    )
    trajectory_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace=ROBOT_NAMESPACE,
        arguments=[
            TRAJECTORY_CONTROLLER,
            "--controller-manager",
            f"{ROBOT_NAMESPACE}/controller_manager",
            "--controller-manager-timeout",
            "30",
            "--service-call-timeout",
            "10",
            "--param-file",
            os.path.join(
                config_share,
                "config",
                f"{ROBOT_NAME}_left_joint_trajectory_controller.yaml",
            ),
        ],
        output="screen",
    )

    def start_trajectory_controller(event, launch_context):
        if event.returncode != 0:
            return [
                EmitEvent(
                    event=Shutdown(
                        reason=f"{ROBOT_NAME} Joint State Broadcaster failed."
                    )
                )
            ]
        return [trajectory_spawner]

    def start_moveit_after_controller(event, launch_context):
        if event.returncode != 0:
            return [
                EmitEvent(
                    event=Shutdown(
                        reason=f"{ROBOT_NAME} trajectory controller failed."
                    )
                )
            ]
        return [
            OpaqueFunction(
                function=real_hardware_moveit_nodes,
                args=[moveit_params, None],
            )
        ]

    return [
        robot_state_publisher,
        control_node,
        world_transform,
        RegisterEventHandler(
            OnProcessExit(
                target_action=joint_state_spawner,
                on_exit=start_trajectory_controller,
            )
        ),
        RegisterEventHandler(
            OnProcessExit(
                target_action=trajectory_spawner,
                on_exit=start_moveit_after_controller,
            )
        ),
        joint_state_spawner,
    ]


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(
            "start_rviz",
            default_value="false",
            description="Start a separate RViz window for this robot.",
        ),
        DeclareLaunchArgument(
            "description_package",
            default_value="openarmx_description",
        ),
        DeclareLaunchArgument(
            "description_file",
            default_value="robot2_v10_1.urdf.xacro",
        ),
        DeclareLaunchArgument(
            "can_interface",
            default_value=DEFAULT_CAN_INTERFACE,
            description="Dedicated SocketCAN interface for this robot.",
        ),
        DeclareLaunchArgument(
            "can_fd",
            default_value="false",
            description="Enable CAN-FD only if the connected motor bus supports it.",
        ),
        DeclareLaunchArgument(
            "control_mode",
            default_value="mit",
            choices=["mit", "csp"],
            description="Motor control mode for physical hardware.",
        ),
        DeclareLaunchArgument(
            "joint_acceleration_limit",
            default_value="1",
            description="MoveIt joint acceleration limit in rad/s^2 (integer 1 to 10).",
        ),
    ]

    description_package = LaunchConfiguration("description_package")
    description_file = LaunchConfiguration("description_file")
    can_interface = LaunchConfiguration("can_interface")
    can_fd = LaunchConfiguration("can_fd")
    control_mode = LaunchConfiguration("control_mode")

    return LaunchDescription(
        declared_arguments
        + [
            OpaqueFunction(
                function=check_motor_status,
                args=[can_interface, can_fd],
            ),
            OpaqueFunction(
                function=robot_nodes_spawner,
                args=[
                    description_package,
                    description_file,
                    can_interface,
                    can_fd,
                    control_mode,
                ],
            ),
        ]
    )
