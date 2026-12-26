#!/usr/bin/env bash
set -euo pipefail
WORKSPACE_ROOT="$HOME/openarmx_ws"
source /opt/ros/humble/setup.bash
if [[ -f "$WORKSPACE_ROOT/install/setup.bash" ]]; then
    source "$WORKSPACE_ROOT/install/setup.bash"
fi
cd "$WORKSPACE_ROOT/controlstation"
exec python3 -m test_aubo_station.main
