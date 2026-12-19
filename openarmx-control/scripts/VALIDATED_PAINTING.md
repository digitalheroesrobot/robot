# Robot 1 fixed-X validated painting (experimental simulation branch)

This workflow intentionally does not use Servo, JointJog or hardware motion.
The existing TCP controller and nine-column CSV remain unchanged.

## Use

1. Set the stationary product pose in Painting Robot and run **Analyse
   Trajectory 2**. Review unresolved or geometrically removed points; the
   retained path is not proof of full painted-surface coverage.
2. Export CSV. A complete, unchanged fixed-X result with a closed CAD mesh and
   one pass per group also exports `<filename>.csv.plan.json`. This is selected
   **joint geometry, not an execution certificate**. If the export reports no
   companion plan, the ordinary CSV is still available.
3. Start Robot 1 simulation in Control Station. Load the CSV. With its companion
   present, click **RUN ORIGINAL CSV**. The standalone Robot 1 simulation
   dispatches directly to the new controller, checks the configured World X,
   and asks for confirmation of the stationary product pose. The new controller
   registers and validates the exported product mesh without waiting for the
   legacy default-STL acknowledgement. Refusal or preflight failure does not
   fall back to the legacy controller. Ordinary CSVs without a companion can
   still run with the legacy controller after explicit confirmation. Conveyor
   jobs and Robot 2/3 buttons retain the legacy workflow.
4. For read-only motion preflight from a terminal (registers the product mesh in
   the fake-hardware MoveIt scene, **does not send motion**):

   ```bash
   cd ~/openarmx_ws
   python3 scripts/ros_network.py exec control -- \
     bash -c 'source /opt/ros/humble/setup.bash; source install/setup.bash; \
     python3 openarmx-control/scripts/openarmx_validated_painting.py \
       --csv /absolute/path/route.csv --stationary-world-x 0.59 \
       --velocity-scale 1.0 --acceleration-scale 0.8'
   ```

   Substitute the actual exported World X and actual saved motion scales. Add
   `--execute-simulation` only to execute in a stationary fake-hardware RViz job.

## Design

- Preserve selected seven-joint geometry, section ordering, and earlier
  spray-off transfer paths. The only new planning request is an initial
  spray-off approach from the live state to the first selected joint state.
- Verify the CSV hash, ordered poses, model TCP chain, live enabled limits,
  active fake hardware and spline trajectory controller.
- Register the closed product mesh at the exported robot-base pose and read it
  back from MoveIt. No collision exemptions are added. Product pose is
  operator-confirmed; there is no conveyor or live sensor tracking.
- Retime with joint-position splines and a smooth velocity ramp. Validate the
  quintic controller interpolation against joint position, velocity,
  acceleration and enabled jerk limits, and sample the entire motion against
  MoveIt collision/state checks. No automatic reduction of painting cruise speed.
- Initial experimental acceptance tolerances: 0.5 mm TCP path, 0.5 degrees full
  orientation, +/-5% of the requested cruise speed, 0.001 rad live start-state
  gate. Acceleration/deceleration ramps are required at stationary section
  boundaries; the speed target applies to cruise, not the zero-speed endpoints.
  These are simulation validation parameters, not approved coating tolerances.
- A failed section rejects the entire job before execution. No skipped
  waypoints, alternative IK branch or automatic replan of painting sections.
- Use MoveIt's existing ExecuteTrajectory action. Check the scene, limits and
  measured joint state before each segment and after execution. No physical
  paint-valve/spray commands are issued by this script.

## Limitations

Offline tests exercise export binding, queue construction, retiming and path
validation. Live ROS2 Humble/RViz execution is required before this branch can
be considered ready. Sampled collision checks are not continuous collision
certification. The strict checks may reject previously accepted paths (notably
very short strokes, orientation-only moves, sharp corners, open CAD meshes or
missing live acceleration limits). No automatic corner relaxation is applied.
An external change to product pose must stop the job; do not move the product
during this fixed-X test. Conveyor tracking, real robot execution, measured
coating quality and hardware safety certification are out of scope.
