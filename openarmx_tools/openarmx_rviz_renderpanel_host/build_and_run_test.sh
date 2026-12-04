#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/humble/setup.bash
cd "${HOME}/openarmx_ws"

colcon build --packages-select openarmx_rviz_renderpanel_host
source install/setup.bash

ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host
