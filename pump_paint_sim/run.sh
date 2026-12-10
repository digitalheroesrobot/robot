#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

source /opt/ros/humble/setup.bash

if [[ ! -f "$WORKSPACE_ROOT/install/setup.bash" ]]; then
  echo "ROS 2 workspace is not built: $WORKSPACE_ROOT/install/setup.bash" >&2
  exit 1
fi
source "$WORKSPACE_ROOT/install/setup.bash"

ACTUAL_TRACKER="$SCRIPT_DIR/scripts/actual_tcp_path_visualizer.py"
if [[ ! -f "$ACTUAL_TRACKER" ]]; then
  echo "Actual TCP path tracker not found: $ACTUAL_TRACKER" >&2
  exit 1
fi

cd "$SCRIPT_DIR"
exec nice -n 10 python3 "$ACTUAL_TRACKER"
