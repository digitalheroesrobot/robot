# Analyse Trajectory 4 — Robot 1 moving conveyor simulation

1. Set product pose, Robot 1 base, conveyor velocity (including zero), World X scan limits and scan resolution in World Robot Settings. Set painting speed, standoff and controller velocity/acceleration scales in the existing settings.
2. Generate Standard Waypoints and confirm a World X for every group. Finish Spray Path.
3. Run AT2 or AT3. All original continuous strokes must pass at their confirmed X. Rerun after upgrading so the original surface constraints are retained in the in-memory preflight result.
4. In the simulation page select **ANALYSE TRAJECTORY 4**. An idle, dedicated hardware-free or verified fake-hardware Robot 1 MoveIt runtime is required, as with AT3. No robot/conveyor action commands are issued.
5. Read the timed group/transfer report and save the single analysis CSV if the entire schedule passes.

Alternatively, export the validated confirmed-X stationary groups using the existing CSV
export button. After saving their CSV and joint-plan pairs, the app offers the same AT4
validation. Approve it to add `robot1_conveyor_compensated.csv` to the new stationary
export directory only when the full moving schedule passes. Declining, cancelling,
or failing AT4 leaves the stationary files intact and produces no moving CSV.

AT4 uses each confirmed X and the solved AT2 joint path as a reference for pose tracking.
It searches initial product placements upstream and downstream of the configured X (within the
configured work area), then schedules forward-only conveyor movement:
`X(t) = X_selected_initial + conveyor_speed * t`. Product orientation and Y/Z remain fixed.
Set the selected initial placement before the job starts; this is not a command to reverse
or reposition a moving product. At zero speed the configured placement is retained.

Groups are considered in ascending confirmed-X order, with strokes within each group retained.
A bounded multiresolution search uses the configured X resolution, reserves the necessary
remaining stroke/transfer time, and backtracks over painting timings and spray-off transfers.
It compares fully passing initial placements by downstream travel remaining after the job,
then elapsed time. This is the best tested result, not a global optimum or exhaustive grid.
The log reports each initial X, rejected stage, deepest complete stroke count and selected X.
AT2 joints seed forward and reverse IK continuation; optional CuPy batched axial seed recovery
proposes additional seeds only if local CPU candidates fail. Exact full-pose CPU IK and all
existing dense geometry, timing, and scene validations still certify the resulting trajectory.
The existing painting retimer and ordered TCP/surface validators run in the product-relative frame.
Every moving joint polynomial is checked against live position/velocity/acceleration/jerk
limits, and every dense sample is checked against the authoritative MoveIt scene with the
product placed at that sample's X. Spray-off transfers are C2-connected, including the initial
approach and final stop; no collision exemptions or validation thresholds are changed.
The existing 150/100 mm/s adaptive exterior timing policy and configured-first bore speed ladder
are retained. Zero conveyor speed cannot reach another confirmed X.

The output contains absolute elapsed time, actual World X, group/stroke, spray state, configured
conveyor speed, target and instantaneous product-relative TCP speed, robot-base pose and joint
positions. Transfers have spray OFF. The CSV deliberately has a distinct schema and no legacy
controller companion; it is **not executable** by the existing painting controller.

Limitations: this is a bounded local search, not a global optimum or proof of infeasibility.
It requires a complete stationary preflight and original surface witnesses. Repeat counts other
than one, explicit source OFF rows, and stationary timings needing unimplemented spray-off lead
recovery are rejected rather than silently omitted. A collision-free direct polynomial transfer
is required; AT4 does not yet search obstacle-detour transfers. The sampled preflight is not a
continuous collision proof, live hardware/controller validation or coating-quality guarantee.

Headless numerical regression:
```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=reachability:openarmx-painting-robot:openarmx-control/scripts \
  python3 -m unittest discover -s reachability -p 'test_at4_planner.py' -v
```
The headless tests use a synthetic robot and simulated collision predicate. Full ROS/MoveIt CAD
tests must be run in the installed Robot 1 simulation.
