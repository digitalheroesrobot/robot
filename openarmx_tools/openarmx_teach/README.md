# OpenArmX Left-Arm Trajectory Playback

This utility replays recorded joint trajectories through ROS 2 action interfaces.

## Supported arm

- Left arm only.
- Joints: `openarmx_left_joint1` through `openarmx_left_joint7`.
- Controller: `/left_joint_trajectory_controller/follow_joint_trajectory`.

Right-arm and dual-arm playback targets are not supported.

## Examples

```bash
ros2 run openarmx_teach play_joint_trajectory.py trajectory.yaml --left-arm
ros2 run openarmx_teach play_joint_trajectory.py trajectory.yaml --all-joints
```

The `--all-joints` option is restricted to left-arm joints present in the recorded file. Use `--joints` only with left-arm joint names.
