#!/usr/bin/env python3
"""Standalone, hardware-free MoveIt runtime for Robot1 left-arm reachability.

Reachability input poses are expressed in openarmx_body_link0. The URDF also
contains a distinct frame ID named "world". In this default single-robot
model, world -> openarmx_body_link0 is an identity fixed transform, so their
coordinates coincide; keep the explicit body-link frame to avoid ambiguity.
"""

import copy
import math
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


# Operator-approved limit for the isolated, hardware-free analysis model.
# The execution controller independently validates against its own live limits.
ANALYSIS_MAX_ACCELERATION_RAD_S2 = 20.0
# 10 rad/s² passed the numerical hole preflight and matches the existing
# Control Station's selectable maximum. 20 is explicitly opt-in offline.
ANALYSIS_DEFAULT_ACCELERATION_RAD_S2 = 10.0
ANALYSIS_ACCELERATION_ENV = "OPENARMX_ANALYSIS_ACCELERATION_LIMIT"


def analysis_acceleration_limit():
    raw = os.environ.get(ANALYSIS_ACCELERATION_ENV,
                         os.environ.get("OPENARMX_SIMULATION_ACCELERATION_LIMIT",
                                        str(ANALYSIS_DEFAULT_ACCELERATION_RAD_S2)))
    try:
        limit = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{ANALYSIS_ACCELERATION_ENV}: invalid acceleration limit")
    if not math.isfinite(limit) or not 0.0 < limit <= ANALYSIS_MAX_ACCELERATION_RAD_S2:
        raise ValueError(f"{ANALYSIS_ACCELERATION_ENV}: must be in (0, 20] rad/s²")
    return limit


def with_analysis_acceleration_limits(parameters):
    """Supply the analysis-only acceleration ceiling, never widen a live setting.

    The vendor YAML disables acceleration limits (false, 0.0) by default.
    This launch has no hardware/control plugin. Derive a private in-memory
    parameter map so the common YAML and other launches remain untouched.
    A stricter configured positive acceleration is retained.
    """
    requested = analysis_acceleration_limit()
    planning = copy.deepcopy(parameters["robot_description_planning"])
    limits = planning["joint_limits"]
    for i in range(1, 8):
        name = f"openarmx_left_joint{i}"
        joint = limits[name]
        enabled = joint.get("has_acceleration_limits")
        acceleration = joint.get("max_acceleration")
        if (type(enabled) is not bool or isinstance(acceleration, bool)
                or not isinstance(acceleration, (int, float))
                or not math.isfinite(acceleration) or acceleration < 0.0
                or (enabled and acceleration <= 0.0)):
            raise ValueError(f"{name}: invalid configured acceleration limits")
        # 0.0 is the explicit vendor sentinel for disabled limits. Any positive
        # configured value, even with a disabled flag, can only tighten this cap.
        ceiling = (min(float(acceleration), requested)
                   if acceleration > 0.0 else requested)
        joint["has_acceleration_limits"] = True
        joint["max_acceleration"] = ceiling
    return {**parameters, "robot_description_planning": planning}


def generate_launch_description():
    description_share = get_package_share_directory("openarmx_description")
    moveit_share = get_package_share_directory(
        "openarmx_bimanual_moveit_config"
    )
    xacro_file = os.path.join(
        description_share, "urdf", "robot", "v10.urdf.xacro"
    )
    config_share = os.path.join(moveit_share, "config")
    srdf_file = os.path.join(
        config_share, "openarmx_robot1_reachability.srdf"
    )
    kinematics_file = os.path.join(config_share, "kinematics.yaml")
    joint_limits_file = os.path.join(config_share, "joint_limits.yaml")

    # Build the Robot1 model: body + left V10 arm, with no ros2_control or
    # hardware plugin. The right arm and gripper motor are not part of this
    # reachability-only model.
    robot_description = xacro.process_file(
        xacro_file,
        mappings={
            "arm_type": "v10",
            "body_type": "v10",
            "bimanual": "true",
            "ros2_control": "false",
            "hand": "true",
            "ee_type": "openarmx_hand",
            "no_prefix": "false",
            "parent": "world",
            "xyz": "0 0 0",
            "rpy": "0 0 0",
            "left_arm_base_xyz": "0.0 0.031 0.735",
            "left_arm_base_rpy": "-1.5708 0 0",
        },
    ).toxml()

    moveit_config = (
        MoveItConfigsBuilder(
            "openarmx",
            package_name="openarmx_bimanual_moveit_config",
        )
        .robot_description_semantic(file_path=srdf_file)
        .robot_description_kinematics(file_path=kinematics_file)
        .joint_limits(file_path=joint_limits_file)
        .to_moveit_configs()
    )
    moveit_parameters = with_analysis_acceleration_limits(moveit_config.to_dict())
    # This offline reachability runtime has no depth camera; do not load the
    # package placeholder sensor plugins into its planning scene monitor.
    moveit_parameters.pop("sensors", None)
    moveit_parameters["robot_description"] = robot_description

    # Publish a complete zero-valued joint state for planning. This node does
    # not connect to CAN, start controllers, enable motors, or execute motion.
    joint_state_publisher = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        name="robot1_reachability_joint_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_description,
            "rate": 30.0,
        }],
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot1_reachability_robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_description,
            "publish_frequency": 30.0,
        }],
    )

    # MoveIt Humble already constructs its primary node as "move_group".
    # A launch-level name creates a process-wide __node remap and can rename
    # internal MoveIt/TF nodes to the same name, making parameter services
    # ambiguous. Let the executable keep its native node names.
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            moveit_parameters,
            {"use_sim_time": False},
        ],
    )

    required_nodes = (joint_state_publisher, robot_state_publisher, move_group)
    # No half-alive dedicated runtime may retain the inherited launch lock.
    # Register before starting nodes, including failures during initialization.
    shutdown_handlers = [
        RegisterEventHandler(OnProcessExit(
            target_action=node,
            on_exit=[EmitEvent(event=Shutdown(
                reason="Required Robot1 reachability process exited"))],
        ))
        for node in required_nodes
    ]
    return LaunchDescription([*shutdown_handlers, *required_nodes])
