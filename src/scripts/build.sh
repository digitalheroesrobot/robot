cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
rm -rf build/ install/ log/
colcon build
source install/setup.bash