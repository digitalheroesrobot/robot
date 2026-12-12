# Three-Robot OpenArmX V10 Simulation Development Plan

## Scope and operating boundary

This plan adds a simulation-only three-robot environment for the conveyor painting cell. The existing one-robot real-hardware path remains the only hardware path in use.

- Three OpenArmX V10 left-arm robots are placed around the conveyor at 120-degree intervals.
- The robots divide the painting work by assigned spatial sectors.
- The conveyor carries the product in the world X direction at up to 0.03 m/s.
- The shared cell uses one world coordinate frame. Each robot retains its own base frame, connected to the world by a fixed transform.
- Each simulated robot has independent joint state, controller manager, trajectory controller, and namespace.
- One RViz view displays all three robot models and their TF trees. Conveyor/product and painting paths are added in later stages.
- No CAN interface, motor ID, real-hardware launch, hardware calibration, or physical robot configuration is changed by this work.

## Seven implementation stages

### Stage 1 — Architecture and regression boundary

Status: complete. The architecture, coordinate convention, compatibility boundaries, and seven-stage sequence are documented.

### Stage 2 — Three uniquely identified robot models

Status: implementation available for workstation validation.

- Xacro instance-prefix support is merged. An empty prefix preserves established one-robot link/joint names.
- The V10 Xacro accepts an optional body_connected_to argument. The default remains world; the three-robot launch detaches each description root so the shared world transform can be published exactly once per robot.
- three_robot_sim.launch.py expands three V10 descriptions with robot1_, robot2_, and robot3_ prefixes, starts one namespaced robot_state_publisher and joint_state_publisher per robot, and connects each unique body root to the common world frame.
- Robot base origins are placed at 0, 120, and 240 degrees. Each robot yaw is directed toward the cell center.
- placement_radius is a configurable simulation parameter. Its initial 1.0 m default is provisional for visualization only and must be adjusted to the actual simulated cell geometry before reachability or collision conclusions.
- three_robot_sim.rviz displays all three robot descriptions and the common TF tree in one RViz instance.
- The launch explicitly disables ros2_control in all three descriptions. It starts no hardware driver, CAN interface, or controller manager.

Exit criteria:
- [x] Xacro supports three unique model prefixes.
- [x] Existing default single-robot names remain covered by regression tests.
- [x] A separate simulation-only launch and shared RViz configuration are implemented.
- [x] Each robot description can be rooted independently for a common world TF tree.
- [x] User verified all three robot models in one RViz window and supplied a complete three-root TF graph.
- [x] User verified all three TF trees and left TCP frames are connected under the shared world frame.
- [ ] All three expanded descriptions and the launch run successfully in ROS 2 Humble with the updated fake-control configuration.
- [ ] The provisional placement radius is adjusted to the actual simulation cell geometry.

### Stage 3 — Independent simulated control stacks

Status: implementation merged in PR #142 and partially verified on the target ROS 2 Humble workstation.

- Each V10 description uses ros2_control with use_fake_hardware=true; the real OpenArmX hardware plugin is not selected.
- Each robot has its own namespaced controller manager, joint_state_broadcaster, and left_joint_trajectory_controller.
- Controller configuration retains the known-good single-robot V10 trajectory-controller settings and uses unique prefixed joint names.
- User verified all three controllers are active, all three follow_joint_trajectory action endpoints are distinct, and joint_states/dynamic_joint_states topics are namespaced per robot.
- User verified each controller manager exposes only its own seven prefixed left-arm joints; each position command interface is claimed by its trajectory controller, while effort and velocity command interfaces remain unclaimed.
- No real hardware driver, CAN interface, motor ID, calibration, or hardware launch is changed.

Stage 3 exit criteria:
- [x] Each controller manager starts under its own robot namespace.
- [x] Each robot activates its own joint_state_broadcaster and left_joint_trajectory_controller.
- [x] Joint-state topics and trajectory action endpoints are isolated by robot namespace.
- [x] Each controller manager exposes its own prefixed seven-joint control interfaces.
- [ ] A small trajectory sent to one robot is confirmed not to change the other two robots' joint states.
- [ ] Stopping one simulation controller stack is confirmed not to stop the other two.
- [ ] The existing one-robot simulation launch passes its workstation regression test.

### Stage 4 — One shared RViz scene

Status: implemented and verified by the user on ROS 2 Humble. All three robot models, independent simulated control stacks, shared-world CSV/product preview, and all three executed TCP trails render in the same RViz window.

- The three-robot RViz configuration uses `world` as its fixed frame and displays the three robot descriptions, shared product-pose marker, per-robot planned-path topics, and per-robot executed-TCP-trail topics.
- TF names and arrows are disabled; axes remain enabled to reduce clutter.
- A read-only visualization node monitors the existing conveyor painting snapshot and CSV. It converts the legacy single-robot base-frame product pose and CSV waypoints into `world` using robot1's configured 120-degree placement transform. It publishes the product pose as an orientation arrow and the CSV path/waypoints on `/robot1/paint_visualization`.
- The current snapshot format identifies only the legacy `openarmx_body_link0` frame and one CSV. Therefore this preview is explicitly associated with robot1. It does not duplicate the same CSV onto robot2 and robot3, and it does not perform area partitioning.
- A separate observer samples each simulated robot's TCP transform in `world` from its own namespaced joint-state stream and publishes an independent trail topic: `/robotN/actual_tcp_path`.
- The product mesh and conveyor geometry are not yet published by this bridge. The product pose arrow is a position/orientation reference only; shared conveyor/product geometry belongs to Stage 5.
- All nodes are read-only observers. They do not send joint commands, call MoveIt, or change the existing one-robot painting executor, RViz, or embedded RenderPanel.

Exit criteria:
- [x] All three models remain visible simultaneously.
- [x] TF has no duplicate-frame errors.
- [x] The robot1 snapshot and CSV preview appear in the shared world frame.
- [x] Each robot's actual TCP trail appears on its own topic without cross-clearing.
- [x] Existing one-robot RViz and embedded RenderPanel configuration remain unchanged.
- [x] Runtime behavior is verified on the ROS 2 Humble workstation.

### Stage 5 — Shared environment, conveyor and product world model

Status: shared conveyor/product model was verified by the user. The configurable wall and its MoveIt collision-object publication are now implemented on `feature/three-robot-sim-stage-5-world-model`; wall-specific target-workstation build and RViz verification are pending.

- Keep `world` as the immutable cell reference frame. No robot-placement update may move or rotate `world`.
- Keep conveyor travel on world `+X`; positive conveyor speed always means increasing world X.
- Implemented `openarmx_description/config/three_robot_cell.yaml` as the simulation-only source for all three robot base poses (x, y, z, roll, pitch, yaw). The current 120-degree arrangement is only the initial configuration; the launch reads each pose and publishes its world-to-base transform without changing `world` or conveyor direction.
- Implemented a configurable wall in `world`: its X-Z outline starts at X=0, Z=0, extends 5.1 m along +X and 2.2 m along +Z, and its center plane is at world Y=+0.75 m with editable thickness. The suspended product travel centerline is world Y=0. Its light-gray RViz marker and `moveit_msgs/PlanningScene` collision box are generated from the same configuration.
- Implemented one fixed conveyor geometry marker in `world`, with editable center and dimensions in the cell configuration.
- Implemented one authoritative product state in `world`, with configurable initial pose, dimensions/orientation, and scalar conveyor speed. The node enforces `0 <= speed <= 0.03 m/s` and publishes `/cell/product/pose` and `/cell/product/twist`; it creates no per-robot product copies.
- The world model advances product world X by configured positive speed using monotonic elapsed runtime. Product remains on the suspended travel centerline at world Y=0; its Z and orientation remain unchanged.
- The world model publishes wall, conveyor, and product markers on `/cell_visualization` from the shared world configuration and authoritative product state. The static wall collision box is published as a `PlanningScene` diff on `/planning_scene` for a MoveIt planning-scene consumer. The current three-robot launch does not start a shared MoveIt planner; coordinated collision checking remains part of Stage 6. The legacy one-robot snapshot preview is isolated on `/legacy_cell_visualization`.
- Preserve the existing single-robot snapshot/CSV interface as a compatibility-only preview during Stage 5. Do not route it into the shared product state or alter the one-robot executor.
- Stage 6 will consume the world product state and transform targets into each robot base/planning frame immediately before planning; Stage 5 itself does not send robot commands.

Stage 5 exit criteria:
- Product motion is continuous and consistent for all robots.
- The product crosses each robot's work region at the expected world pose.
- Robot base poses can be changed through configuration while the `world` frame and `+X` conveyor direction remain invariant.
- Conveyor speed is bounded at 0.03 m/s.
- Existing single-robot conveyor behavior remains unchanged.

Exit criteria:
- Product motion is continuous and consistent for all robots.
- The product crosses each robot's work region at the expected world pose.
- Existing single-robot conveyor behavior remains unchanged.

### Stage 6 — Area partitioning and coordinated painting simulation

Define three non-overlapping work sectors around the moving product. Assign CSV path segments/waypoints to the responsible robot, apply conveyor-relative TCP motion consistently, and coordinate start/stop/fault states. Add a shared collision model for all robot arms, the product, and the conveyor; independent MoveIt planning scenes alone are not considered sufficient for inter-robot collision safety.

Exit criteria:
- Each robot paints only its assigned sector.
- Sector boundaries have no unintended gaps or duplicate painting.
- Simultaneous trajectories are checked against the shared cell collision model.
- A stop/fault in one robot follows the defined coordinated-cycle policy.

### Stage 7 — Simulation verification and handover

Add repeatable launch/test instructions and automated checks for transforms, topic isolation, controller isolation, conveyor speed, product tracking, sector assignment, collision cases, and regression of the existing one-robot workflow.

Exit criteria:
- All seven stages have recorded pass/fail results.
- Existing single-robot simulation and hardware configuration diffs are clean.
- The three-robot launch is explicitly labeled simulation-only.
- Real multi-robot hardware integration remains a separate future project.

## Coordinate convention

- world: immutable fixed cell reference frame and conveyor reference. Robot placement changes must never redefine or move this frame.
- conveyor: fixed conveyor geometry frame, attached to world; its positive travel axis is world +X.
- product: one authoritative moving product frame, published relative to world; its suspended travel centerline is world Y=0 and its nominal translation is along world +X.
- openarmx_robot1_body_link0, openarmx_robot2_body_link0, openarmx_robot3_body_link0: each robot's unique base/root frame, connected to world by a fixed transform.
- Robot joint and TCP frames: unique descendants of that robot's body root.
- The conveyor's motion and product pose are world quantities. A robot's planning target is transformed from world into that robot's base frame immediately before planning/execution. Robot-local coordinates must not be used as the shared product coordinate system.

## Safety and compatibility rules

1. Never select a real hardware plugin from the three-robot simulation launch.
2. Never change the existing real-robot CAN defaults, motor IDs, calibration sequence, or hardware launch.
3. Preserve current one-robot joint/link/TCP names by default.
4. Keep painting/control execution separate from visualization and monitoring.
5. Do not claim simulation or hardware tests passed unless their results are actually observed.
6. Keep all source comments, logs, and errors added to the OpenArmX repository in English.
