# Test AUBO Station

An isolated test application for AUBO-i5 robots with CB-M(L) controllers.
The existing operator_station is intentionally not modified or launched.

## Initial scope

1. Validate generated TCP CSV files with columns:
   t,x,y,z,qx,qy,qz,qw,group_id.
2. Probe the official pyaubo_sdk Python package.
3. Prepare standalone RViz2 visualization using an AUBO-i5 URDF.
4. Add controller communication and trajectory execution only after the exact
   controller Server/firmware and matching SDK API are confirmed.

The first milestone is preview-only. It must not connect to a controller, power
on a robot, or issue motion commands.

## Launch

From the workspace:
```bash
cd ~/openarmx_ws
bash controlstation/test_aubo_station/run_test_aubo_station.sh
```

## Compatibility

AUBO's current documentation lists Linux x86_64 Python support for Python
3.6 through 3.11; Ubuntu 22.04 system Python 3.10 is within that range.
The SDK package version must match the controller-side Server version. Do not
install an arbitrary latest wheel or infer SDK compatibility from the ARCS
version.

Official references:
- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/1_introduction.html
- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/4_dev_preparation/1_running_requirements.html
- https://docs.aubo-robotics.cn/aubo_sdk_docs/en/guide_sdk/4_dev_preparation/2_installation.html
- https://developer.aubo-robotics.cn/en/hardware/user_manual/controller_m_user_manual.html

## Architecture

- app.py: standalone PySide6 GUI.
- services/csv_trajectory.py: strict CSV parser and offline validation.
- services/aubo_sdk_adapter.py: isolated SDK boundary; no guessed SDK calls.
- robots.yaml: per-controller addresses and enable flags.
- RViz2: separate process initially; no Qt/X11 embedding.

## Milestones

1. Confirm the AUBO-i5 URDF package and display it in standalone RViz2.
2. Verify SDK version and establish read-only connection to one CB-M(L).
3. Publish measured joint states to ROS 2 and animate RViz2.
4. Validate CSV offline: timing, quaternion, IK continuity, joint limits,
   velocity, acceleration, and reachable poses.
5. Implement one-robot trajectory execution using the verified SDK API.
6. Add Robot 2 and Robot 3 as independent connections, then test synchronization.

Physical tests require a clear workcell, reduced speed, verified safety
configuration, and an accessible safety-rated emergency stop. Software STOP
is not an emergency stop.
