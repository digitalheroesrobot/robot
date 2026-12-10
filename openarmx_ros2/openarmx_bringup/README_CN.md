# OpenArmX V10 左臂启动配置

本软件包为 ROS 2 Humble 提供左臂专用 ros2_control 启动配置。

## 硬件配置

- CAN：`can1`
- 波特率：1,000,000 bit/s
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`
- 轨迹控制器：`left_joint_trajectory_controller`
- 当前喷涂末端不启动夹爪控制器。

右臂硬件接口、关节和控制器已从当前启动配置中移除。

## 启动

先在 Control Station 的 Device 页面配置并确认 CAN1，然后执行：

```bash
ros2 launch openarmx_bringup openarmx.bimanual.launch.py left_can_interface:=can1 control_mode:=mit
```

仿真时可设置 `use_fake_hardware:=true`。

为兼容既有工作区，启动文件和控制器 YAML 文件名暂时保留历史名称，但文件内容仅包含左臂。
