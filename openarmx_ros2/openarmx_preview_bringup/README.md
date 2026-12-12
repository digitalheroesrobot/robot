# OpenArmX Left-Arm Preview Bringup

This package preserves the historical preview launch entry points while forwarding them to the left-arm-only `openarmx_bringup` configuration.

All compatibility launch files use fake hardware and CAN1 naming. They do not create a right-arm model, controller, or hardware interface.

Example:

```bash
ros2 launch openarmx_preview_bringup openarmx.bimanual.launch.py
```

The historical launch filenames remain unchanged so existing launch commands do not need to be renamed.
