#!/usr/bin/env bash
# Display KP/KD ROS parameters for one OpenArmX arm.
# Usage: bash scripts/show_kpkd.sh left|right|both

set -euo pipefail

usage() {
    echo "Usage: $0 {left|right|both}"
    exit 2
}

[[ $# -eq 1 ]] || usage

case "$1" in
    left)
        arms=(left)
        ;;
    right)
        arms=(right)
        ;;
    both)
        arms=(left right)
        ;;
    *)
        usage
        ;;
esac

source /opt/ros/humble/setup.bash
source "$HOME/openarmx_ws/install/setup.bash"

for arm in "${arms[@]}"; do
    node="/openarmx_${arm}_hardware_params"
    echo
    echo "========== ${arm^^} ARM KP/KD (J1-J7) =========="

    if ! ros2 node list | grep -Fxq "$node"; then
        echo "ERROR: ROS node not found: $node" >&2
        echo "Start the Real Robot hardware process and check ROS_DOMAIN_ID." >&2
        exit 1
    fi

    ros2 param dump "$node" |
        grep -E 'kp_joint[1-7]|kd_joint[1-7]' ||
        {
            echo "ERROR: KP/KD parameters were not found on $node" >&2
            exit 1
        }
done
