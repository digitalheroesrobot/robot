# add product to collision object(real)
cd ~/openarmx_ws/pump_paint_sim
python3 scripts/paint_collision_visualizer.py \
  --mesh ~/openarmx_ws/pump_paint_sim/meshes/pump_A.STL \
  --collision-mesh ~/openarmx_ws/pump_paint_sim/meshes/pump_A_collision.STL\
  --csv ~/openarmx_ws/openarmx-painting-robot/scene/scripts/84.csv
  

