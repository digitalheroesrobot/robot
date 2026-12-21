#!/usr/bin/env bash
set -eo pipefail
WORKSPACE_ROOT="$HOME/openarmx_ws"
source /opt/ros/humble/setup.bash
source "$WORKSPACE_ROOT/install/setup.bash"
cd "$WORKSPACE_ROOT"
exec python3 -m controlstation.operator_station.main
