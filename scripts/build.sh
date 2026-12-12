cd ~/openarmx_ws

source /opt/ros/humble/setup.bash

rm -rf build install log

colcon build \
  --symlink-install \
  --parallel-workers 4 \
  --event-handlers console_direct+

source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash