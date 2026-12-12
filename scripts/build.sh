#!/usr/bin/env bash
set -euo pipefail

cd ~/openarmx_ws

source /opt/ros/humble/setup.bash

rm -rf build install log

colcon build \
  --symlink-install \
  --parallel-workers 4 \
  --event-handlers console_direct+

source install/setup.bash

echo "OpenArmX workspace build completed successfully."