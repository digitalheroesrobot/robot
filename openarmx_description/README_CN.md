# OpenArmX V10 机器人描述

本软件包提供 OpenArmX V10 左臂专用机器人模型。

## 当前机器人配置

- 仅使用左臂。
- 机身基坐标：`openarmx_body_link0`。
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`。
- TCP：`openarmx_left_hand_tcp`。
- CAN 接口：`can1`，波特率 1 Mbps。
- 电机 ID：1-7。

当前 V10 Xacro 不再生成右臂连杆、关节、末端执行器或 ros2_control 接口。

## Xacro 入口

`urdf/robot/v10.urdf.xacro` 是当前 V10 入口。为兼容既有启动配置，保留了 `bimanual:=true` 参数名称；该配置现在只生成机身和左臂。

左臂原有几何、关节名称、安装位姿、机身坐标系和 TCP 坐标系保持不变。
