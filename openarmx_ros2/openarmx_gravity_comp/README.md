# OpenArmX Left-Arm Gravity Compensation

This package computes gravity feedforward torques for the seven-joint OpenArmX V10 left arm.

## Active scope

- URDF base link: `openarmx_left_link0`
- End link: `openarmx_left_link7`
- Joint order: `openarmx_left_joint1` through `openarmx_left_joint7`
- Joint-state input: `/joint_states`
- Effort command output: `/left_forward_effort_controller/commands`

The node loads the supplied URDF, initializes KDL dynamics for the left arm, computes gravity torques, applies the configured scale and per-joint torque limits, and publishes the seven-element effort command.

There is no right-arm dynamics model, parameter, publisher, or controller dependency.

## Launch integration

The optional gravity-compensation launch path is available from the left-arm bringup and MoveIt launch configurations. It is disabled unless explicitly enabled.

Use the same left-arm URDF and controller configuration as the painting system. Verify the sign and magnitude of gravity compensation in simulation before enabling it on hardware.
