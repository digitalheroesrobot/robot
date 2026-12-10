# OpenArmX V10 Left-Arm Bringup

This package starts the left-arm-only OpenArmX V10 system with ROS 2 Humble and ros2_control.

## Active hardware configuration

- CAN interface: `can1`
- Bitrate: 1,000,000 bit/s
- Active joints: `openarmx_left_joint1` through `openarmx_left_joint7`
- Active trajectory controller: `left_joint_trajectory_controller`
- Gripper controller: not launched by the painting system
- Right-arm hardware, joints, and controllers: removed from the active configuration

## Launch

After CAN1 has been configured and verified:

```bash
ros2 launch openarmx_bringup openarmx.bimanual.launch.py \
  left_can_interface:=can1 control_mode:=mit
```

Simulation can be launched by setting `use_fake_hardware:=true`.

## Controller configuration

The controller YAML files retain their existing filenames for compatibility, but define only the left-arm controllers. The namespaced variant follows the same left-only configuration.

## Frames and joint names

The body frame remains `openarmx_body_link0`. The seven left-arm joint names and the existing left TCP frame are preserved for MoveIt, painting trajectory execution, and TCP monitoring.
