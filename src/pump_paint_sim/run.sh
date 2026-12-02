source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/pump_paint_sim
python3 scripts/paint_collision_visualizer.py \
  --mesh ~/openarmx_ws/src/pump_paint_sim/meshes/pump_A.STL \
  --collision-mesh ~/openarmx_ws/src/pump_paint_sim/meshes/pump_A_collision.STL\
  --csv ~/openarmx_ws/src/openarmx-painting-robot/scene/scripts/84.csv