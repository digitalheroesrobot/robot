#!/usr/bin/env bash
set -e

CSV_PATH="${1:?Usage: bash run.sh /absolute/path/to/trajectory.csv [--product-position X Y Z] [--product-rpy R P Y]}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

source /opt/ros/humble/setup.bash

if [[ ! -f "$WORKSPACE_ROOT/install/setup.bash" ]]; then
  echo "ROS 2 workspace is not built: $WORKSPACE_ROOT/install/setup.bash" >&2
  exit 1
fi
source "$WORKSPACE_ROOT/install/setup.bash"

if [[ ! -f "$CSV_PATH" ]]; then
  echo "CSV file not found: $CSV_PATH" >&2
  exit 1
fi

MESH_PATH="$SCRIPT_DIR/meshes/pump_A.STL"
COLLISION_MESH_PATH="$SCRIPT_DIR/meshes/pump_A_collision.STL"
VISUALIZER="$SCRIPT_DIR/scripts/paint_collision_visualizer.py"

for required in "$MESH_PATH" "$COLLISION_MESH_PATH" "$VISUALIZER"; do
  if [[ ! -f "$required" ]]; then
    echo "Required visualization file not found: $required" >&2
    exit 1
  fi
done

cd "$SCRIPT_DIR"
exec python3 "$VISUALIZER" \
  --mesh "$MESH_PATH" \
  --collision-mesh "$COLLISION_MESH_PATH" \
  --csv "$CSV_PATH" "$@"
