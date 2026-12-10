"""Compatibility preview launch for the left-arm-only OpenArmX system."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    bringup_share = get_package_share_directory("openarmx_bringup")
    bringup_launch = os.path.join(
        bringup_share,
        "launch",
        "openarmx.bimanual.launch.py",
    )
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(bringup_launch),
            launch_arguments={
                "use_fake_hardware": "true",
                "left_can_interface": "can1",
            }.items(),
        )
    ])
