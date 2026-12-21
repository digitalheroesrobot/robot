#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$HOME/openarmx_ws"
CONTROLSTATION_DIR="$WORKSPACE_ROOT/controlstation"

source /opt/ros/humble/setup.bash
source "$WORKSPACE_ROOT/install/setup.bash"

cd "$CONTROLSTATION_DIR"
exec python3 operator_hmi.py "$@"
