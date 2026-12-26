# Test AUBO Station

An isolated test application for AUBO-i5 robots with CB-M(L) controllers.
The existing `operator_station` is intentionally not modified or launched.

## Initial scope

1. Validate generated TCP CSV files with columns:
   `t,x,y,z,qx,qy,qz,qw,group_id`.
2. Probe the official `pyaubo_sdk` Python package.
3. Display the AUBO-i5 model in a separate RViz2 window.
4. Add direct SDK controller communication and trajectory execution only after
   the exact controller Server/firmware and matching SDK API have been checked.

The current build supports CSV preview and launches the official AUBO description
viewer. It does not connect to a controller, power on a robot, or issue motion
commands.

## Launch

```bash
cd ~/openarmx_ws
bash controlstation/test_aubo_station/run_test_aubo_station.sh
```

## AUBO-i5 RViz model setup (separate ROS workspace)

The viewer uses the `aubo_description` package from AUBO's ROS 2 repository.
Only the description package is needed for this visualization test; do not
launch the hardware driver or ros2_control for this step.

```bash
mkdir -p ~/aubo_test_ws/src
cd ~/aubo_test_ws/src
git clone https://github.com/AuboRobot/aubo_ros2_driver.git
git -C aubo_ros2_driver submodule update --init --recursive

cd ~/aubo_test_ws
python3 src/aubo_ros2_driver/scripts/prepare_description.py
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/aubo_ros2_driver/aubo_description \
  --ignore-src -r -y --rosdistro humble
colcon build --base-paths src/aubo_ros2_driver \
  --packages-select aubo_description --parallel-workers 2
```

The test station launch script sources `~/aubo_test_ws/install/setup.bash`
when it exists. Start the station and press **START AUBO-i5 RVIZ2**. RViz2 is
opened as a separate process; no Qt/X11 window embedding is used.

## AUBO SDK compatibility gate

AUBO's SDK documentation lists Linux x86_64 Python support for Python 3.6–3.11;
Ubuntu 22.04 system Python 3.10 is within that range. The SDK package version
must match the controller-side Server version. Do not install an arbitrary
latest wheel or infer SDK compatibility from the ARCS version.

The official SDK supports Python and Linux, and the CB-M controller manual lists
SDK access as a supported interface. The exact wheel must still be selected
against the actual controller software/Server version.

Official references:

- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/1_introduction.html
- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/4_dev_preparation/1_running_requirements.html
- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/4_dev_preparation/2_installation.html
- https://developer.aubo-robotics.cn/en/hardware/user_manual/controller_m_user_manual.html
- https://github.com/AuboRobot/aubo_ros2_driver

## Architecture

- `app.py`: standalone PySide6 GUI.
- `services/csv_trajectory.py`: strict CSV parser and offline validation.
- `services/aubo_sdk_adapter.py`: isolated SDK boundary; no guessed SDK calls.
- `services/rviz_manager.py`: starts/stops the standalone AUBO-i5 RViz viewer.
- `robots.yaml`: per-controller address placeholders and enable flags.
- RViz2: separate process; not embedded into the Qt application.

## Milestones

1. Confirm the AUBO-i5 URDF package and display the model in standalone RViz2.
2. Verify SDK version and establish a read-only connection to one CB-M(L).
3. Publish measured joint states to ROS 2 and animate the RViz2 model.
4. Validate CSV offline: timing, quaternion, IK continuity, joint limits,
   velocity, acceleration, and reachable poses.
5. Implement one-robot trajectory execution using the verified direct SDK API.
6. Add Robot 2 and Robot 3 as independent connections, then test synchronization.

Physical tests require a clear workcell, reduced speed, verified safety
configuration, and an accessible safety-rated emergency stop. Software STOP
is not an emergency stop.
