#!/usr/bin/env python3

import os
import yaml

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

from moveit_configs_utils import MoveItConfigsBuilder


def load_yaml(package_name, file_path):
    package_path = get_package_share_directory(package_name)
    absolute_file_path = os.path.join(package_path, file_path)

    with open(absolute_file_path, "r") as file:
        return yaml.safe_load(file)


def generate_launch_description():

    # ============================================================
    # OpenArmX Bimanual MoveIt configuration
    #
    # IMPORTANT:
    # The actual robot description and SRDF in this package are:
    #
    #   openarmx_bimanual.urdf.xacro
    #   openarmx_bimanual.srdf
    #
    # Therefore the MoveItConfigsBuilder robot name MUST be:
    #
    #   openarmx_bimanual
    #
    # Do NOT use "openarm" here.
    # ============================================================

    moveit_config = (
        MoveItConfigsBuilder(
            "openarmx_bimanual",
            package_name="openarmx_bimanual_moveit_config",
        )
        .to_moveit_configs()
    )

    # ============================================================
    # MoveIt Servo configuration
    # ============================================================

    # servo_yaml = load_yaml(
    #     "openarmx_bimanual_moveit_config",
    #     "config/servo/left_servo.yaml",
    # )

    # servo_params = {
    #     "moveit_servo": servo_yaml["moveit_servo"]["ros__parameters"]
    # }

    servo = {
        "move_group_name": "left_arm",
        "planning_frame": "openarmx_body_link0",
        "ee_frame_name": "openarmx_left_hand_tcp",
        "robot_link_command_frame": "openarmx_left_link0",
        "command_in_type": "speed_units",
        "cartesian_command_in_topic": "~/delta_twist_cmds",
        "joint_command_in_topic": "~/delta_joint_cmds",
        "joint_topic": "/joint_states",
        "status_topic": "~/status",
        "command_out_topic": "/left_joint_trajectory_controller/joint_trajectory",
        "command_out_type": "trajectory_msgs/JointTrajectory",
        "publish_period": 0.02,
        "max_expected_latency": 0.1,
        "incoming_command_timeout": 0.15,
        "num_outgoing_halt_msgs_to_publish": 25,
        "scale": {
            "linear": 0.10,
            "rotational": 0.50,
            "joint": 0.50,
        },
        "publish_joint_positions": True,
        "publish_joint_velocities": True,
        "publish_joint_accelerations": False,
        "use_smoothing": True,
        "smoothing_filter_plugin_name":
            "online_signal_smoothing::ButterworthFilterPlugin",
        "low_pass_filter_coeff": 2.0,
        "is_primary_planning_scene_monitor": False,
        "check_octomap_collisions": False,
        "check_collisions": False,
        "collision_check_rate": 10.0,
        "self_collision_proximity_threshold": 0.1,
        "scene_collision_proximity_threshold": 0.2,
        "lower_singularity_threshold": 50.0,
        "hard_stop_singularity_threshold": 150.0,
        "leaving_singularity_threshold_multiplier": 2.0,
        "joint_limit_margins": [0.0],
    }

    # ============================================================
    # MoveIt Servo node
    # ============================================================

    servo_node = Node(
        package="moveit_servo",
        executable="servo_node_main",
        name="servo_node",
        output="screen",
        parameters=[
            moveit_config.to_dict(),
            {"moveit_servo": servo},
        ],
        # parameters=[
        #     moveit_config.to_dict(),
        #     servo_params,

            # Robot description
            # moveit_config.robot_description,

            # Robot semantic description
            # moveit_config.robot_description_semantic,

            # Kinematics
            # moveit_config.robot_description_kinematics,
        # ],
    )

    return LaunchDescription([
        servo_node
    ])