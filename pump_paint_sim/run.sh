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

CSV_PATH="${1:-}"
if [[ -z "$CSV_PATH" ]]; then
  echo "A painting CSV path is required." >&2
  exit 2
fi
shift

VISUALIZER="$SCRIPT_DIR/scripts/paint_collision_visualizer.py"
VISUAL_MESH="$SCRIPT_DIR/meshes/pump_A.STL"
COLLISION_MESH="$SCRIPT_DIR/meshes/pump_A_collision.STL"

for required_file in "$VISUALIZER" "$VISUAL_MESH" "$COLLISION_MESH" "$CSV_PATH"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required visualization file not found: $required_file" >&2
    exit 1
  fi
done

cd "$SCRIPT_DIR"
exec nice -n 10 python3 "$VISUALIZER" \
  --mesh "$VISUAL_MESH" \
  --collision-mesh "$COLLISION_MESH" \
  --csv "$CSV_PATH" \
  --snapshot-file /tmp/openarmx_paint_visualization_snapshot.json \
  "$@"
