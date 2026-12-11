# OpenArmX ROS 2 Workspace

This workspace contains the ROS 2 Humble packages for the OpenArmX V10 left-arm-only painting system.

## Active packages

- `openarmx_description`: V10 body and left-arm robot description.
- `openarmx_hardware`: ros2_control hardware interface, configured for CAN1 by default.
- `openarmx_bringup`: left-arm ros2_control bringup and controller configuration.
- `openarmx_bimanual_moveit_config`: historical package name retained for compatibility; its robot model, SRDF, planning group, and controllers are left-arm-only.
- `openarmx_gravity_comp`: optional seven-joint left-arm gravity compensation.
- `openarmx_preview_bringup`: compatibility wrappers that use the left-arm bringup.

## Hardware configuration

- CAN interface: `can1`
- Bitrate: 1 Mbps
- Active motor IDs: 1-7
- Active joint names: `openarmx_left_joint1` through `openarmx_left_joint7`
- Base frame: `openarmx_body_link0`
- TCP frame: `openarmx_left_hand_tcp`

The active V10 description and ros2_control configuration do not create a right arm.

## Build

```bash
cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## Simulation

```bash
ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py
```

## Real hardware

Configure and verify CAN1 from the Control Station Device page, then launch the real MoveIt environment:

```bash
ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false
```

The Control Station also checks the seven left-arm motors and verifies the measured left-arm zero position before enabling painting.
