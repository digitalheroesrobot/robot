cd ~/openarmx_ws/src/openarmx_tools

rm -rf build install log

/usr/bin/python3 -m colcon build \
  --cmake-args \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 \
  --packages-select \
  openarmx_joint_slider_panel \
  openarmx_gripper_panel \
  openarmx_kp_kd_panel \
  openarmx_ik_control_panel \
  openarmx_teach