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
if [[ -n "${OPENARMX_PRODUCT_STL:-}" ]]; then
  VISUAL_MESH="$OPENARMX_PRODUCT_STL"
  COLLISION_MESH="$OPENARMX_PRODUCT_STL"
fi

for required_file in "$VISUALIZER" "$VISUAL_MESH" "$COLLISION_MESH" "$CSV_PATH"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required visualization file not found: $required_file" >&2
    exit 1
  fi
done

ACTUAL_TCP_VISUALIZER="$SCRIPT_DIR/scripts/actual_tcp_path_visualizer.py"
if [[ ! -f "$ACTUAL_TCP_VISUALIZER" ]]; then
  echo "Required TCP path visualizer not found: $ACTUAL_TCP_VISUALIZER" >&2
  exit 1
fi

cd "$SCRIPT_DIR"

nice -n 10 python3 "$ACTUAL_TCP_VISUALIZER" &
ACTUAL_TCP_PID=$!

cleanup_visualizers() {
  kill -INT "$ACTUAL_TCP_PID" 2>/dev/null || true
  wait "$ACTUAL_TCP_PID" 2>/dev/null || true
}
trap cleanup_visualizers EXIT INT TERM

nice -n 10 python3 "$VISUALIZER" \
  --mesh "$VISUAL_MESH" \
  --collision-mesh "$COLLISION_MESH" \
  --csv "$CSV_PATH" \
  --snapshot-file /tmp/openarmx_paint_visualization_snapshot.json \
  "$@"
