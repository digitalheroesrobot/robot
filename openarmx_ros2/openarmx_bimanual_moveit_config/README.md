# OpenArmX V10 Left-Arm MoveIt Configuration

The package name and launch filenames are retained for workspace compatibility. The active MoveIt configuration now describes and controls only the OpenArmX V10 left arm.

## Active planning configuration

- Planning group: `left_arm`
- Joints: `openarmx_left_joint1` through `openarmx_left_joint7`
- Planning base: `openarmx_body_link0`
- End-effector frame: `openarmx_left_hand_tcp`
- ros2_control action: `/left_joint_trajectory_controller/follow_joint_trajectory`
- Hardware interface: CAN1

No right-arm planning group, joint limits, initial positions, controller, or gripper controller is defined.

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

Configure and verify CAN1 at 1 Mbps first, then run:

```bash
ros2 launch openarmx_bimanual_moveit_config demo.launch.py can_fd:=false
```

The Control Station performs its own CAN1 and seven-motor communication checks before automatic left-arm zero verification.

## Compatibility note

The package and launch filenames still contain the historical word `bimanual`. This is retained only to avoid breaking existing workspace and Control Station paths; the generated robot model and MoveIt configuration are left-arm-only.
