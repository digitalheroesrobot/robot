# Three-Robot OpenArmX V10 Simulation Development Plan

## Scope and operating boundary

This plan adds a simulation-only three-robot environment for the conveyor painting cell. The existing one-robot real-hardware path remains the only hardware path in use.

- Three OpenArmX V10 left-arm robots are placed around the conveyor at 120-degree intervals.
- The robots divide the painting work by assigned spatial sectors.
- The conveyor carries the product in the world X direction at up to 0.03 m/s.
- The shared cell uses one world coordinate frame. Each robot retains its own base frame, connected to the world by a fixed transform.
- Each simulated robot has independent joint state, controller manager, trajectory controller, and namespace.
- One RViz view displays all three robots, the conveyor, product pose, CSV waypoints, planned paths, and actual simulated TCP paths.
- No CAN interface, motor ID, real-hardware launch, hardware calibration, or physical robot configuration is changed by this work.

## Seven implementation stages

### Stage 1 — Architecture and regression boundary

Record the simulation architecture, coordinate conventions, namespace rules, robot placement parameters, and explicit separation from the real-hardware launch. Inspect the existing Xacro, MoveIt, ros2_control, RViz, and painting visualization interfaces before changing them.

Exit criteria:
- The existing one-robot simulation and real-hardware launch paths remain untouched.
- Three-robot simulation has a separate launch entry point and separate simulation configuration.
- The world/base transform convention and topic ownership are documented.

### Stage 2 — Three uniquely identified robot models

Status: Xacro instance-prefix support implemented and merged. The active V10 Xacro now accepts `instance_prefix` (for example, `robot1_`, `robot2_`, or `robot3_`) and applies it to the body, left-arm links/joints, ros2_control joint names, spray nozzle, and TCP frames. An empty prefix remains the default and preserves the established one-robot names. Pytest coverage checks default-name compatibility and pairwise uniqueness for three model instances.

The 120-degree world placements and launch-time translation parameters are intentionally completed with the multi-robot simulation launch integration, rather than embedded as fixed values in the reusable robot description.

Exit criteria:
- [x] Xacro supports three unique model prefixes.
- [x] The existing default single-robot names are covered by regression tests.
- [ ] All three expanded robot descriptions load in ROS 2 Humble.
- [ ] All three TF trees are verified in a shared world frame.
- [ ] The 0/120/240-degree simulation placements are integrated and verified.

### Stage 3 — Independent simulated control stacks

Start three fake-hardware ros2_control instances, each under its own namespace and using its own prefixed joints. Start independent joint-state broadcasters and left-arm trajectory controllers. No hardware plugin or CAN transport is allowed in this launch.

Exit criteria:
- Each robot publishes and accepts commands only within its own namespace.
- Joint commands for one robot cannot move another simulated robot.
- Controller startup and shutdown are deterministic.

### Stage 4 — One shared RViz scene

Provide one RViz instance showing the three robot models and their TF trees in the common world frame. Add distinct displays for each robot's planned and executed TCP paths while retaining the existing CSV product/trajectory visualization topics.

Exit criteria:
- All three models remain visible simultaneously.
- TF has no duplicate-frame errors.
- Existing one-robot RViz and embedded RenderPanel configuration remain unchanged.

### Stage 5 — Shared conveyor and product world model

Represent the conveyor and product once in the world frame. Simulate conveyor motion up to 0.03 m/s and publish one authoritative product pose/velocity stream. Transform product pose and CSV waypoints into each robot's planning frame at execution time; do not create three independent drifting copies of the product.

Exit criteria:
- Product motion is continuous and consistent for all three robots.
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

## Repository findings at the start of Stage 1

The current `openarmx_bimanual_moveit_config/launch/demo_sim.launch.py` starts one robot description, one `/controller_manager`, one left-arm trajectory controller, one MoveIt `move_group`, and one RViz process.

The active `openarmx_description/urdf/robot/v10.urdf.xacro` uses the compatibility mapping `bimanual:=true` to generate the body and left arm. In that branch, the body frame and left-arm link naming are currently fixed (including `openarmx_body_link0` and `openarmx_left_...`). The existing launch's `arm_prefix` argument is not currently applied to that branch. This must be addressed deliberately in Stage 2 rather than trying to run three copies with duplicate frame names.

The current MoveIt configuration is left-arm-only and uses the established `left_arm` planning group and TCP `openarmx_left_hand_tcp`. These names are compatibility-critical for the existing painting workflow and must remain the default for the one-robot path.

## Coordinate convention

- `world`: fixed cell reference frame and conveyor reference.
- `conveyor`: fixed conveyor geometry frame, attached to `world`.
- `product`: one moving product frame, published relative to `world`.
- `robot1/base`, `robot2/base`, `robot3/base`: each robot's base frame, connected to `world` by a fixed transform.
- Robot joint and TCP frames: unique descendants of that robot's base frame.

The conveyor's motion and product pose are world quantities. A robot's planning target is transformed from world into that robot's base frame immediately before planning/execution. Robot-local coordinates must not be used as the shared product coordinate system.

## Safety and compatibility rules

1. Never select a real hardware plugin from the three-robot simulation launch.
2. Never change the existing real-robot CAN defaults, motor IDs, calibration sequence, or hardware launch.
3. Preserve current one-robot joint/link/TCP names by default.
4. Keep painting/control execution separate from visualization and monitoring.
5. Do not claim simulation or hardware tests passed unless their results are actually observed.
6. Keep all source comments, logs, and errors added to the OpenArmX repository in English.
