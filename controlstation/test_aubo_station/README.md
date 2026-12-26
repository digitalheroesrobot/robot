# Test AUBO Station

An isolated test application for AUBO-i5 robots with CB-M(L) controllers.
The existing operator_station is intentionally not modified or launched.

## Current capabilities

1. Validate generated TCP CSV files with columns:
   t,x,y,z,qx,qy,qz,qw,group_id.
2. Connect directly to the ARCS/AUBO controller through the official
   pyaubo_sdk Python API over RPC (default port 30004).
3. Poll measured joint positions, joint speeds, TCP pose, robot mode, safety
   mode, power, steady, collision, and safety-limit status.
4. Publish measured joint positions and speeds to ROS 2 /joint_states.
5. Display the AUBO-i5 model in a separate RViz2 window using a dedicated
   viewer launch file that does not start a fake joint-state publisher.
6. No power-on, brake release, or motion command is implemented.

## Launch

    cd ~/openarmx_ws
    bash controlstation/test_aubo_station/run_test_aubo_station.sh

The launcher sources ROS 2 Humble and the AUBO description workspace.

## Read-only ARCS test

With ARCS running on the same computer, use these GUI defaults:

- Controller IP: 127.0.0.1
- RPC port: 30004
- Robot name: rob1
- Username: aubo
- Password: enter the password configured on the controller

The password is entered in the GUI and is not stored in the repository.
Press CONNECT AUBO SDK. The station reads state at 10 Hz. Press
START SDK-DRIVEN AUBO RVIZ2 to display the measured pose.

For a controller on another computer, replace the IP with the controller's
network address. The PC and controller must be reachable over the network and
the RPC port must be permitted.

## RViz joint-state source

The dedicated launch file starts only:
- robot_state_publisher
- a fixed world -> base_link transform
- rviz2

It deliberately does not start joint_state_publisher or
joint_state_publisher_gui, so the SDK bridge is the sole publisher of
/joint_states.

Joint ordering follows the official AUBO ROS 2 controller configuration:
shoulder_joint, upperArm_joint, foreArm_joint, wrist1_joint, wrist2_joint,
wrist3_joint.

## Current validation boundary

The local ARCS instance has successfully accepted the installed Python SDK
interface (SDK interface 0.24.0, server interface 0.26.0), authenticated,
returned robot name rob1, and returned six joint positions and other
read-only state values.

This verifies the local ARCS software endpoint. It does not yet prove the
specific purchased CB-M controller's firmware/API compatibility or the
physical robot's calibration. Those must be checked on the actual controller.
No motion commands are sent by the current test station.

## Architecture

- app.py: standalone PySide6 GUI and ROS 2 publisher.
- services/aubo_sdk_adapter.py: isolated read-only SDK worker.
- services/csv_trajectory.py: strict CSV parser and offline validation.
- services/rviz_manager.py: starts/stops the SDK-driven RViz2 viewer.
- launch/aubo_sdk_viewer.launch.py: RViz launch without a fake joint-state
  publisher.
- robots.yaml: per-controller address placeholders and enable flags.

## Next milestone

After the SDK-fed RViz state has been verified in ARCS, test the same
read-only connection against the physical CB-M controller. Motion execution
will be implemented only after the real controller model, firmware/API
compatibility, safety configuration, and stop behavior have been confirmed.
