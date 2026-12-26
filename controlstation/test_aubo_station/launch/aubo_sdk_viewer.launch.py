"""AUBO-i5 RViz viewer without a fake joint-state publisher."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_model = LaunchConfiguration("robot_model")
    transmission_hw_interface = LaunchConfiguration("transmission_hw_interface")
    rviz_config = LaunchConfiguration("rviz_config")

    robot_description_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ",
            PathJoinSubstitution(
                [
                    FindPackageShare("aubo_description"),
                    "urdf",
                    "xacro",
                    "inc",
                    "aubo.xacro",
                ]
            ),
            " ",
            "robot_model:=",
            robot_model,
            " ",
            "transmission_hw_interface:=",
            transmission_hw_interface,
        ]
    )
    robot_description = {"robot_description": robot_description_content}

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_model",
                default_value="aubo_i5",
                description="AUBO robot model.",
            ),
            DeclareLaunchArgument(
                "transmission_hw_interface",
                default_value="hardware_interface/PositionJointInterface",
                description="URDF transmission hardware interface.",
            ),
            DeclareLaunchArgument(
                "rviz_config",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("aubo_description"),
                        "rviz",
                        "view_robot.rviz",
                    ]
                ),
                description="RViz configuration file.",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="test_aubo_station_world_tf",
                output="log",
                arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="test_aubo_station_robot_state_publisher",
                output="both",
                parameters=[robot_description],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="test_aubo_station_rviz2",
                output="log",
                arguments=["-d", rviz_config],
                parameters=[robot_description],
            ),
        ]
    )
