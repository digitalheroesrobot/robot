# OpenArmX ROS 2 工作区

本工作区包含 OpenArmX V10 左臂喷涂系统使用的 ROS 2 Humble 软件包。

## 当前系统配置

- CAN 接口：`can1`
- 波特率：1 Mbps
- 电机 ID：1-7
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`
- 机身坐标：`openarmx_body_link0`
- TCP：`openarmx_left_hand_tcp`

当前 V10 机器人描述和 ros2_control 配置只生成左臂。

## 编译

```bash
cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 仿真

```bash
ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py
```

## 实机

先在 Control Station Device 页面配置并确认 CAN1，然后执行：

```bash
ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false
```

部分软件包名称仍保留历史的 `bimanual` 字样，仅用于兼容现有工作区；实际模型和控制配置均为左臂专用。
