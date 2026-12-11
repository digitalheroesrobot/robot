"""Launch the shared joint-state input for the three-robot MoveIt model."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "publish_rate",
            default_value="50.0",
            description="Aggregated joint-state publication rate in Hz.",
        ),
        DeclareLaunchArgument(
            "stale_timeout",
            default_value="0.5",
            description="Stop publishing if any robot joint-state stream is stale.",
        ),
        Node(
            package="openarmx_description",
            executable="three_robot_joint_state_aggregator.py",
            name="three_robot_joint_state_aggregator",
            output="screen",
            parameters=[{
                "publish_rate": LaunchConfiguration("publish_rate"),
                "stale_timeout": LaunchConfiguration("stale_timeout"),
            }],
        ),
    ])
