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

# OpenArmX Bimanual MoveIt Demo - Simulation Mode
# This script launches the MoveIt demo in simulation mode without hardware dependencies

set -e  # Exit on any error

# Get the script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "=========================================="
echo "  OpenArmX Bimanual MoveIt - Simulation"
echo "=========================================="
echo ""
echo "Script directory: $SCRIPT_DIR"
echo "Workspace root: $WORKSPACE_ROOT"
echo ""

# Source ROS2 environment
echo "Sourcing ROS2 environment..."
if [ -f "/opt/ros/humble/setup.bash" ]; then
    source /opt/ros/humble/setup.bash
    echo "✓ ROS2 Humble environment sourced"
else
    echo "✗ Error: ROS2 Humble not found at /opt/ros/humble/"
    exit 1
fi

# Source workspace environment
if [ -f "$WORKSPACE_ROOT/install/local_setup.bash" ]; then
    source "$WORKSPACE_ROOT/install/local_setup.bash"
    echo "✓ Workspace environment sourced"
else
    echo "✗ Error: Workspace not built. Please run 'colcon build' first."
    echo "  Expected file: $WORKSPACE_ROOT/install/local_setup.bash"
    exit 1
fi

echo ""

JOINT_ACCELERATION_LIMIT="${OPENARMX_SIMULATION_ACCELERATION_LIMIT:-${OPENARMX_JOINT_ACCELERATION_LIMIT:-1}}"
ROBOT2_JOINT_ACCELERATION_LIMIT="${OPENARMX_ROBOT2_JOINT_ACCELERATION_LIMIT:-1}"
ROBOT3_JOINT_ACCELERATION_LIMIT="${OPENARMX_ROBOT3_JOINT_ACCELERATION_LIMIT:-1}"
for entry in "Robot 1:${JOINT_ACCELERATION_LIMIT}" "Robot 2:${ROBOT2_JOINT_ACCELERATION_LIMIT}" "Robot 3:${ROBOT3_JOINT_ACCELERATION_LIMIT}"; do
    value="${entry#*:}"
    maximum=10
    pattern='^([1-9]|10)$'
    if [[ "${entry%%:*}" == "Robot 1" ]]; then
        maximum=20
        pattern='^([1-9]|1[0-9]|20)$'
    fi
    if [[ ! "${value}" =~ ${pattern} ]]; then
        echo "ERROR: ${entry%%:*} joint acceleration limit must be an integer from 1 to ${maximum}." >&2
        exit 1
    fi
done

echo "Starting MoveIt demo in SIMULATION mode..."
echo "  - No hardware required"
echo "  - No CAN interfaces needed"
echo "  - Fake hardware controllers will be used"
echo "  - Robot 1 joint acceleration limit: ${JOINT_ACCELERATION_LIMIT} rad/s^2"
echo "  - Robot 2 joint acceleration limit: ${ROBOT2_JOINT_ACCELERATION_LIMIT} rad/s^2"
echo "  - Robot 3 joint acceleration limit: ${ROBOT3_JOINT_ACCELERATION_LIMIT} rad/s^2"
echo ""
echo "Launch command: ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py use_fake_hardware:=true joint_acceleration_limit:=${JOINT_ACCELERATION_LIMIT}"
echo ""

# Check if package exists
if ros2 pkg prefix openarmx_bimanual_moveit_config &>/dev/null; then
    echo "✓ Package openarmx_bimanual_moveit_config found"

    echo "Starting the independent Robot 2 simulation stack..."
    ros2 launch openarmx_bimanual_moveit_config robot2_sim.launch.py start_rviz:=false joint_acceleration_limit:="${ROBOT2_JOINT_ACCELERATION_LIMIT}" &
    ROBOT2_LAUNCH_PID=$!

    echo "Starting the independent Robot 3 simulation stack..."
    ros2 launch openarmx_bimanual_moveit_config robot3_sim.launch.py start_rviz:=false joint_acceleration_limit:="${ROBOT3_JOINT_ACCELERATION_LIMIT}" &
    ROBOT3_LAUNCH_PID=$!

    cleanup_robots() {
        for launch_pid in "${ROBOT3_LAUNCH_PID}" "${ROBOT2_LAUNCH_PID}"; do
            if [[ -n "${launch_pid}" ]] && kill -0 "${launch_pid}" 2>/dev/null; then
                kill -INT "${launch_pid}" 2>/dev/null || true
                wait "${launch_pid}" 2>/dev/null || true
            fi
        done
    }
    trap cleanup_robots EXIT

    # Launch the existing Robot 1 simulation without changing its configuration.
    if [[ "${OPENARMX_EMBEDDED_RVIZ:-0}" == "1" ]]; then
        ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py use_fake_hardware:=true start_rviz:=false joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}"
    else
        ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py use_fake_hardware:=true joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}"
    fi
else
    echo "✗ Error: Package 'openarmx_bimanual_moveit_config' not found"
    echo "  Available packages:"
    ros2 pkg list 2>/dev/null | grep openarmx || echo "  No openarmx packages found"
    exit 1
fi
