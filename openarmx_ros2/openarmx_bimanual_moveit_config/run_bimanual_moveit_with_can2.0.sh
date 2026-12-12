#!/bin/bash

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

# OpenArmX Left-Arm MoveIt Demo with CAN 2.0 Setup Script
# This script configures CAN interfaces and launches the MoveIt demo

set -e  # Exit on any error

# Get the script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Script directory: $SCRIPT_DIR"
echo "Workspace root: $WORKSPACE_ROOT"

# Source ROS2 environment
echo "Sourcing ROS2 environment..."
if [ -f "/opt/ros/humble/setup.bash" ]; then
    source /opt/ros/humble/setup.bash
    echo "ROS2 Humble environment sourced"
else
    echo "Error: ROS2 Humble not found at /opt/ros/humble/"
    exit 1
fi

# Source workspace environment
if [ -f "$WORKSPACE_ROOT/install/local_setup.bash" ]; then
    source "$WORKSPACE_ROOT/install/local_setup.bash"
    echo "Workspace environment sourced"
else
    echo "Error: Workspace not built. Please run 'colcon build' first."
    echo "Expected file: $WORKSPACE_ROOT/install/local_setup.bash"
    exit 1
fi

WALL_VISUALIZER="$WORKSPACE_ROOT/pump_paint_sim/scripts/world_wall_visualizer.py"
if [[ ! -f "$WALL_VISUALIZER" ]]; then
    echo "ERROR: World wall visualizer not found: $WALL_VISUALIZER" >&2
    exit 1
fi
python3 -u "$WALL_VISUALIZER" &
WALL_VISUALIZER_PID=$!
cleanup_world_wall_visualizer() {
    if kill -0 "$WALL_VISUALIZER_PID" 2>/dev/null; then
        kill "$WALL_VISUALIZER_PID" 2>/dev/null || true
        wait "$WALL_VISUALIZER_PID" 2>/dev/null || true
    fi
}
trap cleanup_world_wall_visualizer EXIT INT TERM
echo "World wall visualization started (visualization only)."

JOINT_ACCELERATION_LIMIT="${OPENARMX_JOINT_ACCELERATION_LIMIT:-1}"
if [[ ! "${JOINT_ACCELERATION_LIMIT}" =~ ^([1-9]|10)$ ]]; then
    echo "Error: Joint acceleration limit must be an integer from 1 to 10." >&2
    exit 1
fi
echo "MoveIt joint acceleration limit: ${JOINT_ACCELERATION_LIMIT} rad/s^2 (all seven left-arm joints)"

echo "Setting up CAN interfaces for OpenArmX Bimanual MoveIt Demo..."

# The Control Station configures and verifies the left-arm CAN1 interface.
echo "Verifying the left-arm CAN1 interface..."
if ! ip link show can1 &>/dev/null; then
    echo "ERROR: CAN1 is not available. Connect the left-arm CAN adapter first." >&2
    exit 1
fi
if ! ip -details link show can1 | grep -q "UP"; then
    echo "ERROR: CAN1 is not UP. Configure it from the Control Station Device page." >&2
    exit 1
fi
echo "CAN1 is UP."
echo ""
echo "CAN1 verified. Starting left-arm MoveIt demo with CAN 2.0 (non-FD)..."
echo "Launch command: ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false joint_acceleration_limit:=${JOINT_ACCELERATION_LIMIT}"
echo ""

# Check if launch file exists
if ros2 pkg list 2>/dev/null | grep -q "openarmx_bimanual_moveit_config"; then
    echo "Package openarmx_bimanual_moveit_config found"
    # Launch MoveIt demo with CAN 2.0 configuration
    if [[ "${OPENARMX_EMBEDDED_RVIZ:-0}" == "1" ]]; then
        ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false start_rviz:=false joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}"
    else
        ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}"
    fi
else
    echo "Error: Package 'openarmx_bimanual_moveit_config' not found"
    echo "Available packages:"
    ros2 pkg list 2>/dev/null | grep openarmx || echo "No openarmx packages found"
    exit 1
fi
