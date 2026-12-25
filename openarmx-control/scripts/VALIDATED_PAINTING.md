# Robot 1 fixed-X validated painting (experimental commissioning branch)

This workflow intentionally does not use Servo or JointJog. Real hardware motion is
restricted to a separate experimental one-group dry-run CLI, never the normal UI.
The existing TCP controller and nine-column CSV remain unchanged.

## Use

1. Set the stationary product pose in Painting Robot and run **Analyse
   Trajectory 2**. Review unresolved or geometrically removed points; the
   retained path is not proof of full painted-surface coverage.
2. Export CSV. A complete, unchanged fixed-X result with
   one pass per group also exports `<filename>.csv.plan.json`. This is selected
   **joint geometry, not an execution certificate**. If the export reports no
   companion plan, the ordinary CSV is still available. STEP display mesh
   topology is not used for execution collision checks.
3. Start Robot 1 simulation in Control Station. Click **LOAD STL** and select
   the corresponding product STL, in millimetres and with the same CAD origin
   as the STEP used for analysis. This automatically registers the STL in
   Robot 1 MoveIt, even without a CSV. Load the CSV. With its companion
   present, click **RUN ORIGINAL CSV**. The standalone Robot 1 simulation
   dispatches directly to the new controller, checks the configured World X,
   and asks for confirmation of the stationary product pose. The new controller
   waits for the selected STL registration, then independently verifies every
   triangle and the full analysed product pose in the live planning scene. Refusal or preflight failure does not
   fall back to the legacy controller. Ordinary CSVs without a companion can
   still run with the legacy controller after explicit confirmation. Conveyor
   jobs and Robot 2/3 buttons retain the legacy workflow.
4. For read-only motion preflight from a terminal (load the STL in Control
   Station first; **does not send motion**):

   ```bash
   cd ~/openarmx_ws
   python3 scripts/ros_network.py exec control -- \
     bash -c 'source /opt/ros/humble/setup.bash; source install/setup.bash; \
     python3 openarmx-control/scripts/openarmx_validated_painting.py \
       --csv /absolute/path/route.csv --stationary-world-x 0.59 \
       --product-stl /absolute/path/product.stl \
       --velocity-scale 1.0 --acceleration-scale 0.8'
   ```

   Substitute the actual exported World X and actual saved motion scales. Add
   `--execute-simulation` only to execute in a stationary fake-hardware RViz job.

## Real Robot 1: read-only commissioning preflight

This is a separate commissioning step, not permission to execute the
simulation plan on hardware. The real **RUN ORIGINAL CSV** companion-plan
dispatch remains blocked. Do not start or enable the hardware just for this
test unless the site's qualified operator has already made the cell safe
and the normal startup procedure is complete. Keep spray disabled, the
conveyor stationary, guards/interlocks active, and the product physically
registered to the analysed pose.

With the existing real Control Station environment running and the correct
STL registered, collect the driver and controller identities:

```bash
cd ~/openarmx_ws
python3 scripts/ros_network.py exec control -- ros2 control list_hardware_components
python3 scripts/ros_network.py exec control -- ros2 control list_controllers
```

The real launch in this repository expects `openarmx_hardware/OpenArmX_v10HW`.
Confirm the live service reports that same driver before using it below. Use
actual approved real-hardware motion scales, not simulation settings:

```bash
python3 scripts/ros_network.py exec control -- \
  bash -c 'source /opt/ros/humble/setup.bash; source install/setup.bash; \
  python3 openarmx-control/scripts/openarmx_validated_painting.py \
    --preflight-real --expected-hardware-plugin "openarmx_hardware/OpenArmX_v10HW" \
    --csv /absolute/path/route.csv --product-stl /absolute/path/product.stl \
    --stationary-world-x ANALYSED_X \
    --velocity-scale APPROVED_SCALE --acceleration-scale APPROVED_SCALE'
```

Replace the CSV, STL, X and scale placeholders. This mode has no execution action client,
no monitor-status publisher, and no planner-parameter setter. It verifies
the driver identity, active spline controller, live MoveIt model and limits,
fresh stationary joint feedback, selected STL pose/triangles, and preflights
all painting groups and spray-off transitions using the existing configured
OMPL planner and independent collision/dynamics checks. It cannot activate
spray or send motion. Even a successful report does not verify physical
clearances, hardware tracking, braking, safety interlocks or vendor-approved
limits; those require on-site commissioning. No simulation-only acceleration
override may be used as a hardware limit.

### Inconsistent stationary motor velocity feedback

Read-only commissioning starts with a continuous four-second measured feedback
window (extended to six and at most eight seconds only when the mean reported
velocity exceeds the threshold while positions remain bounded, retaining all
previous samples). It verifies every sample against the same 0.001 rad start-state
tolerance, rejects excessive position span or sustained mean reported
velocity over 0.01 rad/s at the final checkpoint, and reports peak velocity.
Position, timestamp and data integrity failures are never retried or discarded. If the raw instantaneous
velocity fails the unchanged 0.01 rad/s threshold despite bounded positions,
the program can assess the plan **without motion** and reports
`REAL PLAN PREFLIGHT PASSED — VELOCITY FEEDBACK UNRESOLVED` only if the
remaining plan checks succeed. This is not a clearance to move, a replacement
for physical stationary monitoring, or an altered hardware limit. The experimental hardware dry run remains blocked whenever this warning is
present. Resolve the velocity sensor/driver discrepancy and perform qualified
on-site commissioning before enabling real motion.

### Initial state outside configured joint position limits

The real preflight rejects an out-of-bounds current planning-scene position
or measured feedback before approach planning rather than repeatedly trying
new spray-off paths. Start-state agreement tolerance is not permission to
exceed a joint limit. For example, the repository's Joint 4 lower bound is
zero, so a measured negative position is reported with its exact value and
the live limit, even if the error is small. The controller does not clamp the
reading, change the joint limit, or command a recovery. A qualified operator
must investigate zero calibration and sensor feedback and establish an
approved, in-bounds starting pose using the site's normal procedure.

### Check Ready Position (real Robot 1)

The Control Station **CHECK READY POSITION** button is independent of
ZERO POSITION and RETURN TO HOME. After the qualified operator establishes
an approved ready posture, load the stationary CSV/companion and matching STL.
The button launches the validated controller with
`--preflight-real --ready-position-only`, using the saved motion settings.
It checks the current state, model, live product geometry, collision state,
fresh feedback and an engineering screening margin of 0.01 rad inside each
position limit (also checked across the feedback window). This is not a
manufacturer clearance or safety-rated standstill determination. The measured
pose and minimum initial margin are printed to the terminal. A noisy velocity
channel is explicitly reported as unresolved. No goal is sent, no pose is
commanded or saved as an execution authorization, and no automatic ready
motion is added to zero calibration or the existing home workflow. Full
trajectory preflight is separate and remains required.

## Experimental real Robot 1 one-group dry run

The new CLI mode `--execute-real-dry-run` is distinct from
`--preflight-real` and `--execute-simulation`. The normal Control Station
run button remains simulation-only for validated companion plans. Never
run this commissioning mode on a production job or use it to recover an
out-of-bounds robot. Requires a qualified on-site operator, documented
risk assessment, safeguards and independent stop, physically isolated
sprayer and stationary conveyor, verified actual product pose and
manufacturer-approved hardware dynamic limits. Software checks do not
establish a safety-rated standstill, stop or physical clearance.

Use one complete exported group (exact CSV and companion), up to the
existing 150 mm/s nominal paint speed. First complete the unchanged real
read-only preflight, with no position or velocity warning. For the
experimental mode the CLI otherwise takes the same CSV/STL/X/actual
approved motion scales and exact hardware plug-in as the read-only
command: replace only `--preflight-real` with `--execute-real-dry-run`.
It additionally requires an interactive terminal. It will **not** execute
until all preflight checks pass, the qualified operator explicitly
confirms the isolated test conditions, and fresh checks pass again.

The original plan is first validated at its recorded speed; every
trajectory is then uniformly slowed by at least 10x in time, with
additional joint velocity/acceleration ceilings of 0.25 rad/s and
0.5 rad/s² (or lower live limits). These are commissioning software
screens, not safety ratings or assumed hardware capabilities. The
position knots and CSV are unchanged; velocities, accelerations and
timestamps are scaled consistently, and exact controller-spline bounds,
TCP corridor and sampled collisions are checked again. Joint margin is
stricter than ordinary preflight for the dry run. No spray event or
monitor publisher is created, but the sprayer must be physically
isolated by the operator.

Only the verified Robot 1 joint trajectory controller receives the
validated approach and one stroke through a dedicated action, with
explicit position tracking/goal tolerances. Fresh controller feedback
and independent joint states are monitored and sampled live collision
and scene/model checks are repeated. The scheduled goal and stamped
feedback permit monitoring on Humble versions that leave the desired
trajectory time field unset. Missing feedback, a changed scene/model,
invalid position, limit violation, tracking errors, rejected goals or
cancellation abort the sequence; there is no retry, legacy fallback or
automatic return home. An unconfirmed cancel requires the independent
stop; software cancel is not a safety function. A successful dry run
does not certify production-speed painting, physical spray or moving
conveyor execution.

Development verification is offline only; ROS/Humble action feedback,
controller configuration, cancellation behavior and hardware tracking
must be tested in a safeguarded commissioning environment before physical
use. The reported Joint 4 negative reading and unresolved velocity
feedback still block motion. No encoder values, limits or calibration
are changed.

## Analyse Trajectory 2 acceleration-aware preflight

The dedicated hardware-free `robot1_reachability.launch.py` supplies the
operator-approved analysis acceleration ceiling (10 rad/s² by default,
optionally up to 20 rad/s²) for each of the
seven left-arm joints. It replaces the vendor YAML's disabled/zero sentinel
only in the standalone launch's in-memory parameter map, retaining any lower
positive configured acceleration. It does **not** modify the common joint-limit
YAML or hardware launch. The controller still verifies its
own live joint limits. Restart the Painting Robot after rebuilding
`openarmx_bimanual_moveit_config` to load the new launch definition; an existing
external MoveIt runtime is not modified. To opt in to the higher hardware-free
analysis ceiling, start Painting Robot from a shell with
`OPENARMX_ANALYSIS_ACCELERATION_LIMIT=20` exported. The environment override
is private to this dedicated launch, accepts values in (0, 20], and cannot
widen a positive lower vendor limit. To use the same opt-in limit for both isolated analysis and Robot 1 fake
hardware in Control Station, launch both applications from shells with
`export OPENARMX_SIMULATION_ACCELERATION_LIMIT=20`. The saved real-robot
settings, Robot 2/3 limits, and the real-robot launcher are unchanged. The
Robot 1 simulation launch explicitly requires fake hardware and retains
stricter positive configured limits. The live controller must still pass
its independent preflight at its actual limits; a numerical pass is not
permission to execute on physical hardware.

The stationary analysis uses the configured painting speed (e.g. 150 mm/s)
and the stored Robot 1 Control Station motion scales. For faster stationary
simulation, set Painting travel speed to 250 mm/s in the painting application's
Robot Settings, run Analyse Trajectory 2, and export a fresh CSV/companion pair.
Existing saved settings and defaults are not silently changed.
At 150 mm/s or below the normal timing and hole recovery sequence is retained;
the additional high-speed alternate-IK recovery is not invoked.
Both retiming policies use the same controller-spline construction and retain
their existing independent validation policies.
Above 150 mm/s, the shared retimer searches independent start/end ramp lengths
and prefers jerk-continuous quintic speed ramps within a 5% timing margin
over cosine ramps. It retains the old certified retimer as fallback. Requested
cruise speed is never lowered. Cruise validation uses both ramp boundaries;
actual ramp speed is also checked against the existing 5% target tolerance,
and high-speed geometry/collision sampling is increased to at most 1 mm of
nominal TCP progress per time sample. Hole-only integrated optimization adds
interior FK corridor collocation with a stricter shaping margin, while the
original 0.5 mm corridor, approved local 2 mm allowance, pose bounds, live
joint limits and collision acceptance remain unchanged. High-speed feasibility
depends on the actual motion settings and geometry; no plan is approved merely
because a numerical target was reached. At high speed only, conservative
Bernstein subdivision can tighten the derivative enclosure of the unchanged
controller spline without relaxing limits. If integrated hole optimization
fails, a bounded recovery uses a separately shaped 150 mm/s numerical seed
and up to two different complete axial IK initializers; each candidate must
still pass certification at the actual requested speed and live limits.
This fallback can increase analysis time. Export rejection diagnostics include
the effective scaled joint limits to distinguish them from raw ROS parameters.
The original Cartesian
and correction hierarchy still runs first. A complete geometry path is tested
with the same strict retimer used by the simulator. If it fails, a bounded
whole-stroke spline optimization searches redundant joint configurations and,
where recorded surface geometry permits it, approved spray-axis tilt/roll
while retaining the selected standoff and intended surface hit. Pose-only and
hole trajectories keep their selected spray direction. Explicit hole-method
corner rounding permits up to 2 mm TCP deviation locally, preserves endpoints,
and is independently checked against the original route corridor.

Optimized source joint knots are retained rather than time-fitting hundreds of
piecewise-linear samples. Both the original dense geometry/collision checks
and the retimed controller-path checks still apply. The reported cruise speed
is not automatically lowered; stationary start/end ramps are included in the
duration. Numerical optimization is bounded and not guaranteed to solve every
stroke. If it fails, the geometry remains available for editing/export, but the
joint companion is withheld and the analysis dialog reports the reason. All
live limits must be available; none are invented or widened. The controller
independently rechecks the selected STL, joint limits, and every segment before
simulation. Analyse Trajectory 1 and conveyor analysis are unchanged.

## Design

- Preserve selected seven-joint painting geometry and section ordering.
  Automatic CAD connection previews are visualization-only. CSVs contain
  only spray poses; new companion plans keep the initial recorded approach
  but omit every inter-group transfer. Later sections explicitly request
  `entry_policy: plan_at_runtime` so the controller plans a fresh spray-off
  path from the exact previous painting endpoint to the next start.
  For these runtime inter-group entries, first try a synchronized scalar
  jerk-limited S-curve directly between the seven-joint endpoints. It is
  rest-to-rest, with continuous acceleration and conservative derivative
  bounds. If no live jerk limit is enabled, a finite design jerk cap is
  applied for smoothness, never to widen a live limit. A colliding direct
  path triggers RRTConnect. Compare the validated baseline detour and up
  to three distinct shorter joint-space shortcut candidates per attempt;
  choose fewer internal stationary knots within 5% of the fastest valid
  duration. Every tested trajectory uses the same live collision gate;
  this is a bounded search, not a global optimality guarantee. Additional
  candidate validation can increase preflight time. Legacy companion plans
  can still reuse their recorded transfer paths.
  Reuse the first recorded entry when the live
  state matches; otherwise connect to its entry and revalidate the remaining
  transfers. In the simulation controller, tighten certified spray-off timing
  using remaining live dynamic headroom and revalidate the actual controller
  spline. If natural smoothing is rejected, try local C2 corner blends with
  successively smaller joint-space radius caps (0.12, 0.04 rad), local timing
  and continuous velocity/acceleration. These are spray-off candidates only
  and must pass the same live collision samples and conservative polynomial
  joint-limit bounds. If both blends fail, retry the same joint
  edges with rest-to-rest quintic interpolation that cannot round corners;
  this fallback can take longer and still requires all live collision checks.
  If the recorded transfer is live-infeasible, try up to three fresh spray-off
  joint plans to the exact next painting state, both for initial entry and
  between consecutive groups. The entire rejected inter-group transfer is
  discarded, including any individually valid prefix, and planning restarts
  from the previous group's exact endpoint. A reverse-search candidate is
  independently retimed and checked in the actual forward direction.
  Disconnected exported paths, service/cancellation failures and failed
  painting preflights remain hard rejections. No painting geometry is
  replanned and no motion starts until the entire job passes.
- Verify the CSV hash, ordered poses, model TCP chain, live enabled limits,
  active fake hardware and spline trajectory controller.
- Register the selected STL at the configured Robot 1 base pose and read it
  back from MoveIt. The STL must itself be closed and nondegenerate for this
  strict simulation controller; STEP tessellation does not affect export. No collision exemptions are added. Product pose is
  operator-confirmed; there is no conveyor or live sensor tracking.
- Retime with joint-position splines and a smooth velocity ramp. Validate the
  quintic controller interpolation against joint position, velocity,
  acceleration and enabled jerk limits, and sample the entire motion against
  MoveIt collision/state checks. No automatic reduction of painting cruise speed.
  Inconclusive position-only Bernstein hulls are subdivided without changing the
  polynomial or limits. If the natural cubic cannot satisfy the position bound,
  a C2 bounded joint interpolant preserves the exact source knots; the actual
  timed controller spline still must pass the same position, dynamic, pose,
  speed and collision checks. If optimization is necessary, sparse or offset
  source matches can use ordered interpolated/arc-length seeds, never a
  substitute for the final geometric and live validation.
- Initial experimental acceptance tolerances: 0.5 mm TCP path, 0.5 degrees full
  orientation, +/-5% of the requested cruise speed, 0.001 rad live start-state
  gate. Acceleration/deceleration ramps are required at stationary section
  boundaries; the speed target applies to cruise, not the zero-speed endpoints.
  These are simulation validation parameters, not approved coating tolerances.
- If the recorded spray-off transfer is infeasible, the controller registers a
  dedicated simulation-only OMPL RRTConnect configuration via the planner
  parameter services (fraction 0.0001, joint state space, range 0.25). It
  reads this configuration back before planning, does not change the default
  planner, and tries a reverse search on the second of three bounded
  candidates. The reverse path is checked in the actual forward direction.
  Collinear interpolated samples are compressed, but all remaining controller
  interpolation samples must pass the unchanged collision and dynamic checks.
- A failed section rejects the entire job before execution. No skipped
  waypoints, alternative IK branch or automatic replan of painting sections.
- Use MoveIt's existing ExecuteTrajectory action. Check the scene, limits and
  measured joint state before each segment and after execution. Read the full
  robot description and joint limits in one service response; compare each
  ROS parameter's declared type and active value rather than unrelated
  variant-storage fields. Report changed limit names and old/new values or
  full-URDF hashes, and reject any real change. During motion,
  check the live collision scene every 0.5 seconds. Scene fingerprints compare
  actual message fields (not serialized ROS padding or publication timestamps).
  Order-independent objects, named transforms, link settings and collision
  matrix entries are canonicalized. Real geometry, frame, collision policy,
  octomap, attached-body or non-controlled joint changes reject the job with
  the changed component named. No numerical pose tolerance or collision
  exemption is added. No physical paint-valve/spray commands are issued by
  this script.

## Limitations

Offline tests exercise export binding, queue construction, retiming and path
validation. Live ROS2 Humble/RViz execution is required before this branch can
be considered ready. Sampled collision checks are not continuous collision
certification. The strict checks may reject previously accepted paths (notably
very short strokes, orientation-only moves, sharp corners, open collision STLs or
missing live acceleration limits). No automatic corner relaxation is applied.
An external change to product pose must stop the job; do not move the product
during this fixed-X test. Conveyor tracking, real robot execution, measured
coating quality and hardware safety certification are out of scope.
