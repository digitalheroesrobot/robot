# OpenArmX V10 左臂 MoveIt 配置

软件包名称和启动文件名称暂时保留，以兼容现有工作区；当前机器人模型、SRDF、规划组和控制器均为左臂专用。

## 规划配置

- 规划组：`left_arm`
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`
- 机身坐标：`openarmx_body_link0`
- TCP：`openarmx_left_hand_tcp`
- Action：`/left_joint_trajectory_controller/follow_joint_trajectory`
- 硬件 CAN：`can1`

当前配置不包含右臂规划组、关节限制、初始位置、控制器或夹爪控制器。

## 编译

```bash
cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select openarmx_description openarmx_hardware openarmx_bringup openarmx_bimanual_moveit_config
source install/setup.bash
```

## 仿真

```bash
ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py
```

## 实机

先确认 CAN1 已配置并启动，然后执行：

```bash
ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false
```
