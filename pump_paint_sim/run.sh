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

CSV_PATH=""
if [[ $# -gt 0 && "$1" != --* ]]; then
  CSV_PATH="$1"
  shift
fi

VISUALIZER="$SCRIPT_DIR/scripts/paint_collision_visualizer.py"
VISUAL_MESH="$SCRIPT_DIR/meshes/pump_A.STL"
if [[ -n "${OPENARMX_PRODUCT_STL:-}" ]]; then
  VISUAL_MESH="$OPENARMX_PRODUCT_STL"
fi

required_files=("$VISUALIZER" "$VISUAL_MESH")
if [[ -n "$CSV_PATH" ]]; then
  required_files+=("$CSV_PATH")
fi
for required_file in "${required_files[@]}"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required visualization file not found: $required_file" >&2
    exit 1
  fi
done

ACTUAL_TCP_VISUALIZER="$SCRIPT_DIR/scripts/actual_tcp_path_visualizer.py"
cd "$SCRIPT_DIR"

ACTUAL_TCP_PID=""
cleanup_visualizers() {
  if [[ -n "$ACTUAL_TCP_PID" ]]; then
    kill -INT "$ACTUAL_TCP_PID" 2>/dev/null || true
    wait "$ACTUAL_TCP_PID" 2>/dev/null || true
  fi
}
trap cleanup_visualizers EXIT INT TERM

if [[ -n "$CSV_PATH" ]]; then
  if [[ ! -f "$ACTUAL_TCP_VISUALIZER" ]]; then
    echo "Required TCP path visualizer not found: $ACTUAL_TCP_VISUALIZER" >&2
    exit 1
  fi
  nice -n 10 python3 "$ACTUAL_TCP_VISUALIZER" &
  ACTUAL_TCP_PID=$!
fi

if [[ -n "$CSV_PATH" ]]; then
  SNAPSHOT=/tmp/openarmx_paint_visualization_snapshot.json
  ACK=/tmp/openarmx_robot1_product_collision_scene_ack.json
else
  SNAPSHOT=/tmp/openarmx_stl_visualization_snapshot.json
  ACK=/tmp/openarmx_robot1_stl_collision_scene_ack.json
fi
VISUALIZER_ARGS=(
  --mesh "$VISUAL_MESH"
  --snapshot-file "$SNAPSHOT"
)
# Register the selected STL even when no CSV has been loaded.
VISUALIZER_ARGS+=(
  --product-pose-is-mesh-origin
  --collision-mesh "$VISUAL_MESH"
  --collision-ack-file "$ACK"
)
if [[ -n "$CSV_PATH" ]]; then
  VISUALIZER_ARGS+=(--csv "$CSV_PATH")
fi

nice -n 10 python3 "$VISUALIZER" "${VISUALIZER_ARGS[@]}" "$@"
