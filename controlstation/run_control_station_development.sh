#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$HOME/openarmx_ws"
CONTROLSTATION_DIR="$WORKSPACE_ROOT/controlstation"

source /opt/ros/humble/setup.bash
source "$WORKSPACE_ROOT/install/setup.bash"

export OPENARMX_DEVELOPMENT_MODE=1
cd "$CONTROLSTATION_DIR"
echo "OPENARMX DEVELOPMENT MODE: CAN and motor-zero calibration are disabled."
echo "Only the simulation environment is available."
exec python3 main.py
