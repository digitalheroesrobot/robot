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
  echo "A Robot 2 painting CSV path is required." >&2
  exit 2
fi
shift

VISUALIZER="$SCRIPT_DIR/scripts/paint_collision_visualizer.py"
VISUAL_MESH="${OPENARMX_PRODUCT_STL:-$SCRIPT_DIR/meshes/pump_A.STL}"
ACTUAL_TCP_VISUALIZER="$SCRIPT_DIR/scripts/actual_tcp_path_visualizer_robot2.py"

echo "ROBOT 2 COLLISION STL: $VISUAL_MESH"

for required_file in "$VISUALIZER" "$VISUAL_MESH" "$ACTUAL_TCP_VISUALIZER" "$CSV_PATH"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required Robot 2 visualization file not found: $required_file" >&2
    exit 1
  fi
done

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
  --csv "$CSV_PATH" \
  --snapshot-file /tmp/openarmx_robot2_paint_visualization_snapshot.json \
  --reference-frame openarmx_robot2_body_link0 \
  --product-frame openarmx_robot2_body_link0 \
  --visualization-topic /robot2/paint_visualization \
  --node-name robot2_csv_path_visualizer \
  --collision-mesh "$VISUAL_MESH" \
  --apply-scene-service /robot2/apply_planning_scene \
  --collision-ack-file /tmp/openarmx_robot2_product_collision_scene_ack.json \
  --product-pose-is-mesh-origin \
  "$@"
