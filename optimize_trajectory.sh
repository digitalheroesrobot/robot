#!/usr/bin/env bash
set -Eeuo pipefail

# Resolve the repository/workspace root from this script's location.
WORKSPACE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROS_SETUP="/opt/ros/humble/setup.bash"
WS_SETUP="${WORKSPACE_ROOT}/install/setup.bash"
OPTIMIZER="${WORKSPACE_ROOT}/openarmx-control/scripts/openarmx_trajectory_optimizer.py"
INPUT_CSV="${WORKSPACE_ROOT}/openarmx-control/scripts/84.csv"
OUTPUT_CSV="${WORKSPACE_ROOT}/openarmx-control/scripts/84_optimized_interpolated.csv"
REPORT_JSON="${WORKSPACE_ROOT}/openarmx-control/scripts/84_optimized_interpolated_report.json"

if [[ ! -f "${ROS_SETUP}" ]]; then
    echo "[ERROR] ROS 2 Humble setup file not found: ${ROS_SETUP}" >&2
    exit 1
fi

if [[ ! -f "${WS_SETUP}" ]]; then
    echo "[ERROR] Workspace setup file not found: ${WS_SETUP}" >&2
    echo "먼저 colcon build를 실행하여 install/setup.bash를 생성하십시오." >&2
    exit 1
fi

if [[ ! -f "${OPTIMIZER}" ]]; then
    echo "[ERROR] Optimizer script not found: ${OPTIMIZER}" >&2
    exit 1
fi

if [[ ! -f "${INPUT_CSV}" ]]; then
    echo "[ERROR] Input CSV not found: ${INPUT_CSV}" >&2
    exit 1
fi

# Load ROS 2 Humble and this workspace's ROS environment.
source "${ROS_SETUP}"
source "${WS_SETUP}"

cd "${WORKSPACE_ROOT}"

echo "=================================================="
echo " OpenArmX TCP Trajectory Optimizer"
echo " Input : ${INPUT_CSV}"
echo " Output: ${OUTPUT_CSV}"
echo " Report: ${REPORT_JSON}"
echo " Samples=96 | Beam width=16 | Max joint step=25 deg"
echo "=================================================="

# This optimizer computes a joint path only; it does not command robot motion.
exec python3 "${OPTIMIZER}" \
    --csv "${INPUT_CSV}" \
    --output "${OUTPUT_CSV}" \
    --report "${REPORT_JSON}" \
    --samples 96 \
    --beam-width 16 \
    --max-joint-step-deg 25
