# OpenArmX Left-Arm MoveIt Notes

The active V10 MoveIt configuration is left-arm-only.

- MoveIt package: `openarmx_bimanual_moveit_config` (historical name retained for compatibility)
- Robot Xacro: `openarmx_description/urdf/robot/v10.urdf.xacro`
- Xacro compatibility mapping: `bimanual:=true` generates the body and left arm only
- Planning group: `left_arm`
- Joint names: `openarmx_left_joint1` through `openarmx_left_joint7`
- Base frame: `openarmx_body_link0`
- TCP: `openarmx_left_hand_tcp`
- Hardware CAN: `can1` at 1 Mbps

## Build

```bash
cd ~/openarmx_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select openarmx_description openarmx_hardware openarmx_bringup openarmx_bimanual_moveit_config
source install/setup.bash
```

## Simulation

```bash
ros2 launch openarmx_bimanual_moveit_config demo_sim.launch.py
```

## Real hardware

Configure and verify CAN1 from the Control Station Device page, then run:

```bash
ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false
```

Do not restore old dual-arm controller or SRDF entries. The left-arm joint names, body frame, and TCP frame are compatibility-critical for the painting workflow.
