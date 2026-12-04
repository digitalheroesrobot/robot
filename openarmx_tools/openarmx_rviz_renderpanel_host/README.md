# OpenArmX RViz RenderPanel Host

This package is an isolated Qt5/C++ proof of concept. It creates an RViz
`rviz_common::RenderPanel` directly and does not launch the standalone RViz
window. The first test includes only the Grid and RobotModel displays.

The package is intentionally separate from Control Station. It does not send
robot commands, publish joint commands, or modify MoveIt configuration.

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- RViz2 and its development packages
- A running OpenArmX MoveIt environment that publishes the `world` TF frame
  and the `robot_description` parameter through robot_state_publisher
- X11 session for the later native-window embedding test

## Build

From the ROS workspace root:

```bash
source /opt/ros/humble/setup.bash
cd ~/openarmx_ws
colcon build --packages-select openarmx_rviz_renderpanel_host
source install/setup.bash
```

## Run

Start the existing simulation or real-robot MoveIt environment first. Then:

```bash
source /opt/ros/humble/setup.bash
source ~/openarmx_ws/install/setup.bash
ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host
```

Expected result: a standalone test window containing only the RViz 3D render
surface, a grid, and the robot model. There is no Displays panel or RViz toolbar.

## Current test boundary

This is stage 1 only. It must be built and run on the target Ubuntu machine
before integration work begins. The next stage will test embedding the host
window into the existing PySide6 Control Station using its X11 native window
ID. Control Station and robot-control source files are not changed by this
package.


## Control Station X11 embedding

The `controlstation/control_station/rviz_embed.py` widget launches this host
after the MoveIt environment has started, locates the native X11 window with
`xdotool`, and embeds that window into the Painting Work 3D viewport.
The standalone RViz window is stopped only after the embedded RenderPanel window
has been found and attached successfully.

Install the X11 helper if needed:

```bash
sudo apt install xdotool
```

The embedding path requires an X11 desktop session. It does not embed the
Qt5 widget directly into the Qt6 process; the Qt5 host remains an isolated
process and only its native X11 window is reparented.
