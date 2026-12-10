# OpenArmX 左臂重力补偿

本软件包为 OpenArmX V10 左臂的 7 个关节计算重力前馈力矩。

- 输入：`/joint_states`
- 关节：`openarmx_left_joint1` 至 `openarmx_left_joint7`
- 输出：`/left_forward_effort_controller/commands`
- URDF 基座：`openarmx_left_link0`
- URDF 末端：`openarmx_left_link7`

当前节点只初始化左臂 KDL 动力学模型，只发布 7 个左臂关节的力矩，不包含右臂模型、参数或发布器。

该功能默认关闭。请先在仿真中确认力矩方向和数值，再考虑在实机上启用。
