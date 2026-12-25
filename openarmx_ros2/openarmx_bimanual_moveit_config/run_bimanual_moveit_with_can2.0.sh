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


JOINT_ACCELERATION_LIMIT="${OPENARMX_JOINT_ACCELERATION_LIMIT:-1}"
ROBOT2_JOINT_ACCELERATION_LIMIT="${OPENARMX_ROBOT2_JOINT_ACCELERATION_LIMIT:-1}"
ROBOT3_JOINT_ACCELERATION_LIMIT="${OPENARMX_ROBOT3_JOINT_ACCELERATION_LIMIT:-1}"
for entry in "Robot 1:${JOINT_ACCELERATION_LIMIT}" "Robot 2:${ROBOT2_JOINT_ACCELERATION_LIMIT}" "Robot 3:${ROBOT3_JOINT_ACCELERATION_LIMIT}"; do
    value="${entry#*:}"
    if [[ ! "${value}" =~ ^([1-9]|10)$ ]]; then
        echo "Error: ${entry%%:*} joint acceleration limit must be an integer from 1 to 10." >&2
        exit 1
    fi
done
echo "MoveIt acceleration limits: R1=${JOINT_ACCELERATION_LIMIT}, R2=${ROBOT2_JOINT_ACCELERATION_LIMIT}, R3=${ROBOT3_JOINT_ACCELERATION_LIMIT} rad/s^2"

echo "Setting up CAN interfaces for OpenArmX Bimanual MoveIt Demo..."

# Verify all three dedicated SocketCAN interfaces before starting any robot.
for can_if in can1; do # can0 can2
    can_info="$(ip -details link show "${can_if}" 2>/dev/null)" || {
        echo "ERROR: ${can_if} is unavailable." >&2; exit 1;
    }
    if ! grep -q "UP" <<<"${can_info}"; then
        echo "ERROR: ${can_if} is not UP. Configure it from the Control Station Device page." >&2
        exit 1
    fi
    if ! grep -Eq "bitrate 1000000" <<<"${can_info}"; then
        echo "ERROR: ${can_if} must use 1000000 bit/s." >&2; exit 1
    fi
    if grep -Eq "fd on" <<<"${can_info}"; then
        echo "ERROR: ${can_if} must use classic CAN 2.0, not CAN-FD." >&2; exit 1
    fi
    echo "${can_if}: UP, 1 Mbit/s, classic CAN."
done

if ! ros2 pkg list 2>/dev/null | grep -q "openarmx_bimanual_moveit_config"; then
    echo "ERROR: Package openarmx_bimanual_moveit_config not found." >&2
    exit 1
fi

# Preserve Robot 1's established MoveIt launch and add independent Robot 2/3 stacks.
echo "Starting Robot 2 on can0..."
ros2 launch openarmx_bimanual_moveit_config robot2.launch.py \
    use_fake_hardware:=false can_interface:=can0 can_fd:=false \
    start_rviz:=false joint_acceleration_limit:="${ROBOT2_JOINT_ACCELERATION_LIMIT}" &
ROBOT2_LAUNCH_PID=$!

echo "Starting Robot 3 on can2..."
ros2 launch openarmx_bimanual_moveit_config robot3.launch.py \
    use_fake_hardware:=false can_interface:=can2 can_fd:=false \
    start_rviz:=false joint_acceleration_limit:="${ROBOT3_JOINT_ACCELERATION_LIMIT}" &
ROBOT3_LAUNCH_PID=$!

cleanup_robots() {
    for launch_pid in "${ROBOT1_LAUNCH_PID:-}" "${ROBOT3_LAUNCH_PID:-}" "${ROBOT2_LAUNCH_PID:-}"; do
        if [[ -n "${launch_pid}" ]] && kill -0 "${launch_pid}" 2>/dev/null; then
            kill -INT "${launch_pid}" 2>/dev/null || true
            wait "${launch_pid}" 2>/dev/null || true
        fi
    done
}
trap cleanup_robots EXIT
trap 'exit 143' TERM

wait_for_launch_process() {
    local launch_pid="$1"
    local robot_label="$2"
    for attempt in {1..30}; do
        if ! kill -0 "${launch_pid}" 2>/dev/null; then
            echo "ERROR: ${robot_label} MoveIt launch exited during startup." >&2
            exit 1
        fi
        sleep 0.1
    done
}

wait_for_launch_process "${ROBOT2_LAUNCH_PID}" "Robot 2"
wait_for_launch_process "${ROBOT3_LAUNCH_PID}" "Robot 3"

echo "Starting Robot 1 on can1..."
if [[ "${OPENARMX_EMBEDDED_RVIZ:-0}" == "1" ]]; then
    ros2 launch openarmx_bimanual_moveit_config demo.launch.py \
        left_can_interface:=can1 can_fd:=false start_rviz:=false \
        joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}" &
else
    ros2 launch openarmx_bimanual_moveit_config demo.launch.py \
        left_can_interface:=can1 can_fd:=false \
        joint_acceleration_limit:="${JOINT_ACCELERATION_LIMIT}" &
fi
ROBOT1_LAUNCH_PID=$!
wait "${ROBOT1_LAUNCH_PID}"
