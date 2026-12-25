# Analyse Trajectory X (Robot 1)
 
On the Spray Trajectory page choose **Analyse Trajectory X**, then select approved
surfaces and their group IDs. No existing route is replaced. Robot 1's verified
offline MoveIt runtime must be available. ATX temporarily places the product
mesh in the scene at sampled World X stations, verifies the scene and restores
the original product before returning a result. It never sends robot motion.

ATX uses the configured World X minimum, maximum and resolution (not the
current product X as a lower bound). It generates sparse direct CAD samples
based on spray footprint and contour geometry; it does not generate a 5 mm
interpolated motion trajectory. Existing standard geometry checks apply; there
is no coverage-repair or coating-thickness certification in this stage.
The conservative live-URDF reach bound prunes impossible stations. Wide
coarse probes prioritize the detailed scan around better candidates. A bounded
CPU process pool independently solves position and spray-axis IK (free tool
roll), optionally seeded by CuPy on a working CUDA device. Exact CPU FK, joint
position bounds and live full-state MoveIt validity checks are required for
every passed pose. Motion continuity, speed and acceleration are intentionally
not evaluated here. They remain part of the existing AT2/AT3/AT4 workflows.

The report displays discrete X stations, green passed poses, orange unresolved
poses and grey untested or outside-bound poses. JSON includes all sparse
controls, sampled X intervals, actual robot-frame quaternions, solved joints,
and completeness. CSV includes the independently passed pose catalogue only.
Neither export is a validated controller joint plan.

Defaults: four independent CPU IK processes and a 240-second numerical scan
budget, plus bounded scene service/cleanup time. For a larger scan, launch the
application with environment variables set, for example:
 
```bash
export OPENARMX_COMPUTE_BACKEND=auto
export OPENARMX_ATX_WORKERS=6
export OPENARMX_ATX_BUDGET_S=900
```

Workers are capped at eight and available CPU count. The budget is checked
between work chunks, not a hard wall-clock kill. Partial results are explicitly
marked; a missed pose or station is not proof of infeasibility. Sampled
intervals do not certify the space between samples. Run with a larger budget or
coarser configured X resolution if needed.

Offline regression tests (synthetic robot and collision-scene test double):
 
```bash
cd ~/openarmx_ws
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_pose.py
python3 -m unittest discover -s reachability -p test_waypoint_ui_workflow.py -k atx
```

Live ROS simulation and GPU verification require an installed MoveIt2 runtime
and working CuPy/CUDA respectively.

## Fast Engine V2

V2 is the default behind the existing ATX button. It uses the same X grid,
coarse/detail order, ordered seed list, exact CPU FK tolerances and full-state
MoveIt collision checks. Larger GPU seed batches (up to 128), early termination
of the remaining seeds after a validated pass, and bounded batches of up to 32
read-only collision requests reduce overhead. The CAD mesh is moved by pose
only if the existing verified object and MoveIt message support it; otherwise
the original ADD path is retained. Every station still verifies the original
runtime, full background, joint state and CAD geometry before/after scanning.
No collision reply is cached. AT2, AT3 and AT4 are unchanged.

For A/B testing or reverting the scan implementation, start the GUI with
`OPENARMX_ATX_ENGINE=v1` or `OPENARMX_ATX_ENGINE=v2`. The export format is
unchanged. GPU floating-point results may differ; every proposal still passes
the same CPU and MoveIt checks. A fixed time budget may yield more checked
stations in the faster engine; unknown results remain unknown.

Numerical benchmark with an existing local diagnostic archive (no ROS motion
or live CAD collision verification; the collision scene is a deterministic
fixture):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 \
  reachability/benchmark_atx_engine.py /path/to/at4_failure.zip --backend auto
```

## Group availability graph

The result dialog opens on **Group availability vs X**. Select a group in the
dropdown or overview table to see the percentage of its generated sparse poses
confirmed at each sampled World X. Solid green points indicate that all
potentially reachable candidates for that group were checked; amber rings mark
partial results (confirmed lower bounds); gaps mark untested samples. Hover for
actual counts, click an X position, then choose **Show selected X in 3D**.
The table lists the best sampled positions and contiguous sampled runs in
which all generated poses in that group independently passed. These runs do
not establish motion continuity, full selected-area coverage, or execution
readiness. Groups without a generated sparse pose are listed separately.

## ATX Adaptive Painting Speed (Robot 1)

After generating standard waypoints and running ATX, click **ATX ADAPTIVE
PAINTING SPEED**. The planner uses the current matching ATX pose catalogue,
configured forward conveyor speed and the approved painting speed range
(50–300 mm/s). It does not modify AT2, AT3 or AT4.

For a complete sampled group interval from 0.405 to 0.500 m at 30 mm/s,
the available time is 3.1667 s. A 511.8 mm stroke needs at least 161.62 mm/s
average product-relative speed. The planner tests higher cruise speeds as
needed to accommodate ramps and transfers. It generates dense CAD stroke
samples only after ATX, uses the saved IK samples as continuation seeds,
and tests alternative stroke ordering, direction and closed-loop start points.
Groups must fit into their sampled full-availability windows. The conveyor
always moves forward during the candidate job. Existing AT4 moving-geometry,
collision, joint-limit and time-law validation is reused without changing AT4.

The sampled ATX window is only a search prior, not a feasibility guarantee.
Missing or incomplete geometry, a failed final check or an exhausted bounded
search yields no complete schedule. The planner does not fill missing surface
coverage or prove that no other schedule exists. The successful result dialog
shows actual start/end X, stroke length, elapsed time, cruise and average speed,
and allows saving a diagnostic moving CSV; this is not a controller-ready
joint plan. Live controller preflight and execution integration remain separate.

Optional CuPy accelerates numerical seed proposals, with CPU fallback. All
acceptance checks remain on the existing validated path. The default bounded
search is 300 seconds; set `OPENARMX_ATX_ADAPTIVE_BUDGET_S` before starting the
application to change this. After updating the application, rerun ATX to create
a fresh matching catalogue.

Offline moving-conveyor regression (including the circular example):

```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_adaptive.py
```

The test uses a synthetic robot and collision callback with the original AT4
validators, not a live Robot 1 MoveIt scene or a GPU benchmark.

## Load an exported ATX result

Save **Export reusable ATX JSON** in the ATX report. After restarting the
application, load the same CAD model and restore the surface classification,
Robot 1 base pose, product orientation/Y/Z, spray settings, waypoint spacing,
tilt limit and World X range/resolution. On the spray trajectory page click
**LOAD ATX RESULT (JSON)** and choose the export. The availability graph and 3D
pose view reopen, and **ATX ADAPTIVE PAINTING SPEED** becomes available without
rerunning the expensive IK scan. The product's current conveyor X and
painting/conveyor speeds may differ because ATX independently sampled the
configured absolute X range.

New exports include a mesh/classification/settings fingerprint; mismatches
are rejected. Legacy JSON without this fingerprint regenerates only sparse
CAD controls for comparison, not IK. If an older report does not contain
surface methods, Automatic is tried and accepted only when every regenerated
control and rejection count matches. Otherwise rerun ATX once. Legacy files
remain legacy on re-export. CSV cannot be loaded as an ATX catalogue because
it omits unchecked/failed poses and required planning context.

Loaded results are historical pose-feasibility hints, not proof of the current
MoveIt scene. Loading needs no ROS connection and commands no motion.
Adaptive painting planning still uses the current live robot model, joint
limits, geometry and moving-scene collision checks exactly as before. No
controller execution or AT2/AT3/AT4 acceptance checks are bypassed.

Headless loader regression:
```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_catalogue.py
```

### Dense CAD conversion preserves saved ATX anchors

Exterior dense regeneration uses the original sparse contour tessellation and
inserts all saved surface witnesses lying on their original CAD contour before
subdividing the intervening spans. The normal, nozzle and every geometry check
are recomputed; no saved pose bypasses geometry checking. Both the nozzle and
surface target, plus the spray axis, must match every saved exterior anchor
within numerical tolerance. This avoids incorrectly rejecting curved surfaces
where the dense TCP sample lattice is shifted relative to the sparse controls.
Internal bore generation retains its existing dedicated entry/withdrawal and
nearest-sample acceptance checks. Failure still prevents partial exports and
now reports the pose, surface, group and nearest TCP distance.

Existing compatible ATX JSON files can be reused with this change; no new IK
scan is required. Offline regression:

```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_dense_anchors.py
```

Older ATX JSON exports that predate the group availability graph may omit
`selected_group_ids`. The loader reconstructs the list from saved per-pose
group IDs after checking that every originally selected surface has sparse
controls, and rejects conflicting explicitly saved group assignments.

## Partial-coverage adaptive speed planning

If a group has no contiguous 100% ATX window, the adaptive button now
builds candidate continuous paint strokes from adjacent confirmed sparse
anchors. Each candidate uses its own contiguous sampled X window shared
by all of its required anchors. The planner never connects across a failed
or untested anchor or a CAD stroke gap. A single independent pose is not
a paintable continuous stroke. Internal bore strokes are not cut because
their entry/withdrawal geometry must remain intact.

The full dense CAD checks are still required. Candidates must pass the
same live reference IK, moving paint geometry, approved speed, joint
position/velocity/acceleration/jerk, scene and transfer checks, including
the final spray-off stop. The bounded scheduler tries all candidates first,
then smaller complete schedules, maximizing the count of included sparse
poses among successful tested subsets. This is not a proof of optimality.

The report explicitly shows the included/total saved sparse pose count per
source group and uncovered pose IDs, which are not an area coverage metric.
Partial CSVs are marked `PARTIAL_ATX_ANALYSIS_ONLY` in every row and have a
distinct default filename. Save the accompanying coverage report JSON for
the list of uncovered poses. No CSV is produced when no nonempty subset
passes all checks. These remain diagnostic exports, not executable joint
plans. Existing AT2, AT3, AT4 and standard waypoint workflows are unchanged.

Offline regression:
```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_partial.py
```

The reusable ATX JSON default filename is
`robot1_group1_0.405_0.5.json` for Group 1 with a longest full-availability
sampled band of 0.405–0.500 m. If no full band exists, the longest contiguous
band at the highest positive sampled pass count is used. Multiple groups
are named separately, e.g. `robot1_group1_0.405_0.5__group2_0.82_0.9.json`.
A group with no positive sample is named `unavailable`. The filename is only
a representative band; the JSON still contains the entire catalogue with
all sampled X stations and all disjoint bands.

### Recovery from joint position/acceleration rejection

Independently reachable ATX poses can still form a dynamically impossible
joint spline. The adaptive planner first attempts the unchanged exact retimer
at the calculated cruise speed. If rejected, it invokes the existing
whole-stroke redundant-joint spline optimizer with a bounded four-second
numerical fitting budget per candidate. The optimizer keeps the TCP position
and spray axis at the selected knots, allowing axial tool roll to change.
The original surface witness checks, dense selected-pose corridor, measured
cruise speed and live joint bounds must still pass on the recovered spline.

The scheduler tests the centre, earliest and latest confirmed sampled
reference X positions, different stroke directions/start points, and cruise
candidates within the approved range. It caches stationary IK and timing
failures within one run, so changing the transfer/start time does not simply
repeat an identical rejected stationary calculation. Moving IK, moving
geometry, final joint limits, collision and spray-off transfers are still
certified independently. The original AT2/AT3/AT4 algorithms are unchanged.
GPU acceleration is available through the existing batched numerical FK
optimizer when CUDA is usable; CPU fallback remains supported.

The offline ATX adaptive regression now also exercises a redundant joint
with an initially excessive acceleration at 150 mm/s, tests successful
recovery at that same cruise speed and checks the complete moving schedule.
The CSV remains an analysis export, not an executable controller job.

## Rank 1 ATX → editable spray group → AT2

After Analyse Trajectory X (or Load ATX Result JSON), choose the source
group in the availability graph and click **Prepare rank 1 spray group**.
The highest available continuous candidate is selected by the number of
confirmed sparse anchors, then spray length and earliest start X. A full
group is preferred when its sampled common window fits within the approved
speed range; otherwise a contiguous partial fragment may be selected.
Dense CAD regeneration still checks the original geometry, and no missing
anchor is bridged. The preview displays the product and candidate waypoints
at the calculated start X in World coordinates.

The nominal time budget is (end X − start X) / conveyor speed. Target cruise
is path length / time budget, raised only to the approved minimum if needed.
Candidates above the approved maximum are not saved. This is a planning
hypothesis, not a ramp-aware conveyor schedule. The existing ATX Adaptive
Painting Speed simulation remains the separate moving-schedule validator.

Click **Save Group** to set the configured product World X and append the
sparse controls with their checked dense CAD guides. This never commands
hardware. Finish Spray Path materializes the guides exactly as for Standard
Waypoints, and the existing editor can then edit the final route. Each group
retains its confirmed X and calculated speed independently of other groups.
AT2 uses that exact target as both its minimum and maximum for the tagged
group, while ordinary groups retain their existing speed policies. Changes
outside the approved speed range require preparing a new group. All existing
AT2 joint, surface, collision and dynamics validation remains required.
AT2 does not establish that edits, ramps or transfers still fit the moving
window; AT4 must separately validate moving execution.

Offline regression:
```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_atx_route_draft.py
```

## AT4 — direct conveyor compensation (current workflow)

This supersedes earlier AT4 position/speed search behavior. AT4 now accepts
only saved ATX ranked groups with a complete stationary AT2 preflight at
the exact saved target speed. For each AT2-selected TCP pose at elapsed
painting time t, the moving target is the selected pose translated by
(conveyor speed × t) in World +X, projected into Robot 1's base frame.
Within a group, any elapsed spray-off transfer time is included in the
translation. No painting start-X search, speed ladder, stationary retiming
or source stroke reordering is performed by AT4.

AT2 joints are warm starts, not moving certificates. AT4 solves exact
compensated poses, fits a C2 joint path, and if needed smooths joint seeds
and projects them back to those same timed poses. All existing dense pose,
surface, speed, joint position/velocity/acceleration/jerk checks and moving
MoveIt collision checks are required. Transfers and stopping are spray-off.
The deterministic approach starts up to four seconds before the first
calculated painting X, within the configured range. Multiple strokes must
have sufficient unused ATX window time for their spray-off transfers.
Incompatible windows, insufficient transfer time, or failed validation
reject the complete moving export; AT4 never changes saved paint timing.

The exported timed CSV contains compensated TCP coordinates, seven joint
positions, actual product-relative TCP speed, product X and spray state.
It remains a simulation analysis CSV, not an executable controller job.
AT2, AT3 and the standalone ATX adaptive planner are unchanged.

Offline regression:
```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/test_at4_planner.py
```
