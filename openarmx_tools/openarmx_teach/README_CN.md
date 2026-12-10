# OpenArmX 左臂轨迹回放

此工具通过 ROS 2 action 接口回放记录的关节轨迹。

## 支持范围

- 仅支持左臂。
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`。
- 控制器：`/left_joint_trajectory_controller/follow_joint_trajectory`。

不支持右臂或双臂轨迹回放。

## 示例

```bash
ros2 run openarmx_teach play_joint_trajectory.py trajectory.yaml --left-arm
ros2 run openarmx_teach play_joint_trajectory.py trajectory.yaml --all-joints
```

`--all-joints` 只会选择记录文件中的左臂关节。`--joints` 参数也只能指定左臂关节名称。
