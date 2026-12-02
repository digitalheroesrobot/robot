# Prerequirement
OS Ubuntu 22.04

# 1. CAN Communcation Check
```
lsusb
ip -details link show
lsusb
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up

sudo ip link set can1 down
sudo ip link set can1 type can bitrate 1000000
sudo ip link set can1 up

ip -details link show can0
ip -details link show can1
```

Once all of can leds are blue in color, it means succeed.

# 2. Run Simulation Rviz
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash run_bimanual_moveit_sim.sh
```

# 2.1 Run Real Robot Rviz
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config
unset GTK_PATH
bash /home/ubuntu/openarmx_ws/src/openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_with_can2.0.sh
```

# 3. Run Robot and Maker shower service.
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/pump_paint_sim
bash run.sh
```

# 4. Run robot monitor script
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx-control/monitor/
python3 arm_monitor_ui.py
```

# 5. Run robot control script
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx-control/scripts/
python3 openarmx_csv_tcp_path.py
```
# 6. Run Back to Home script
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx-control/scripts/
python3 backhome.py --arm left --duration 5
```

# 7. Run Motor Manager
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/openarmx_motor_manager
python3 GUI_MultiRobot.py
``` 

# 8. Run Motor control script
```
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
cd ~/openarmx_ws/src/controlstation
python3 motor_calibration.py
```