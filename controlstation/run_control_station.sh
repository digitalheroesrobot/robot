#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$HOME/openarmx_ws"
CONTROLSTATION_DIR="$WORKSPACE_ROOT/controlstation"

source /opt/ros/humble/setup.bash
source "$WORKSPACE_ROOT/install/setup.bash"

unset OPENARMX_DEVELOPMENT_MODE
cd "$CONTROLSTATION_DIR"
exec python3 main.py
