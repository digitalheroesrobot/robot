# OpenArmX 左臂预览启动

本软件包保留历史预览启动文件名，并将它们转发到左臂专用的 `openarmx_bringup` 配置。

预览模式使用 fake hardware，不创建右臂模型、控制器或硬件接口。

示例：

```bash
ros2 launch openarmx_preview_bringup openarmx.bimanual.launch.py
```

历史启动文件名暂时保留，以兼容既有命令。
