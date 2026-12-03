#!/usr/bin/env bash
set -e

CSV_PATH="${1:?Usage: bash run.sh /absolute/path/to/trajectory.csv [--product-position X Y Z] [--product-rpy R P Y]}"
shift

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash

cd ~/openarmx_ws/src/pump_paint_sim

if [[ ! -f "$CSV_PATH" ]]; then
  echo "CSV file not found: $CSV_PATH" >&2
  exit 1
fi

exec python3 scripts/paint_collision_visualizer.py \
  --mesh ~/openarmx_ws/src/pump_paint_sim/meshes/pump_A.STL \
  --collision-mesh ~/openarmx_ws/src/pump_paint_sim/meshes/pump_A_collision.STL \
  --csv "$CSV_PATH" "$@"
