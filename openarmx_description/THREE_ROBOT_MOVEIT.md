# Three-Robot Shared MoveIt Simulation

## Launch

Build the workspace, source ROS 2 Humble and the workspace overlay, then run:

```bash
ros2 launch openarmx_description three_robot_moveit.launch.py
```

The Control Station Simulation 3 action launches this integrated entry point. The original `three_robot_sim.launch.py` remains available with its existing behavior and default wall collision publication.

## Planning architecture

- One combined RobotModel is assembled from the same V10 Xacro source used by the three existing simulation robot instances.
- The configured world-frame pose of each robot is attached to the common `world` link as a fixed joint.
- One `move_group` server owns the shared Planning Scene.
- The SRDF exposes three independent groups: `robot1_left_arm`, `robot2_left_arm`, and `robot3_left_arm`.
- A joint-state aggregator merges the three namespaced `/robotN/joint_states` streams into `/joint_states`. It stops publishing if any source is missing or stale.
- `Ros2ControlMultiManager` discovers the three independent controller managers. Planning and execution remain separated: MoveIt plans against the combined model, while each robot keeps its existing trajectory controller.

## Collision policy

- Inter-robot collisions remain enabled because no cross-robot collision pairs are disabled in the SRDF.
- Robot-to-product and robot-to-hanger collision checking remains enabled.
- The product-hanger contact pair remains allowed by the existing product visualizer's Allowed Collision Matrix update. Their relative pose continues to be updated together by the existing product/conveyor workflow.
- The wall remains visible in the world visualization, but the integrated launch disables publishing it as a MoveIt collision object.
- The original standalone Simulation 3 launch retains wall collision publication by default.

## Preservation boundary

The integrated launch includes the existing Simulation 3 launch instead of replacing its robot, controller, conveyor, product, or visualization implementation. Only the integrated entry point adds the shared MoveIt model, shared joint-state stream, and shared planning server.

## Validation

The package includes structural tests for the three SRDF groups, inter-robot collision policy, Humble OMPL configuration, controller-manager plugin selection, and visual-only wall behavior. Run the package tests in the ROS 2 Humble workspace with `colcon test --packages-select openarmx_description`.
