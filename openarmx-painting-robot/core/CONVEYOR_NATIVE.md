# Conveyor-native surface coverage (Robot 1)
 
On the Spray Trajectory page use **GENERATE MOVING-CONVEYOR WAYPOINTS**.
Select approved faces, group IDs and methods using the same surface picker.
Set World Robot Settings (product pose, robot pose, conveyor speed, X range and
X resolution), spray profile and robot painting speed/spacing before starting.
A stopped conveyor uses the existing Generate Standard Waypoints instead.
 
The new button is deliberately separate from Generate Standard Waypoints,
Conveyor-Assisted Waypoints, AT2, AT3 and AT4. It never modifies recorded paths,
confirmed-X results, ROS planning scenes or controllers.
 
The planner:
 
- uses area-weighted CAD triangle sampling and the existing standard geometric
  contour, circular, bore and approved surface/border repair algorithms;
- adds fixed-world nozzle strips and forward/reverse or partial continuous
  tracking strokes; evaluates sample-level full-mesh visibility, spray gap,
  neighboring-surface clearance, gun collision and spray tilt;
- represents each stroke in product coordinates and uses the configured
  conveyor speed to compute World TCP and World X at every waypoint;
- restricts start intervals across the entire configured forward X range,
  with a conservative reach envelope from the live Robot 1 URDF if available.
  The offline clock starts at the configured minimum World X, even if the
  current product is already inside or beyond the workspace. Product Y/Z
  and orientation are preserved. The conveyor advances only in positive X
  at the configured speed. The current scene is never repositioned; a stroke
  before the current product X is a proposal for a future product/run, not a
  request to reverse or restart the conveyor;
- selects a shared non-overlapping time schedule using bounded weighted coverage
  search, accounting for estimated inter-stroke transfer time;
- if the running Robot 1 model is available, maps the geometry-screened
  candidate catalogue independently of any final schedule. Round-robin
  numerical workers distribute trials across groups; broad start-X sampling
  covers each candidate's available time window, with exact-time refinement
  at the configured X resolution and in promising schedule gaps.
  A successful neighbour path and optional GPU-batched seed proposals are
  warm starts only. Every moving knot still passes the existing axial IK,
  independent CPU FK, joint bounds and 15-degree continuity check.
  Geometry recovery preserves the earlier clearance, tilt and approved
  exterior standoff rules; CAD queries stay on the owning thread.
- globally optimizes the union of weighted sampled surface area across
  tested placements using a chronological compatibility graph. Multiple
  route histories prioritize unique sampled area, then smaller reserved
  inter-stroke gaps, shorter active time span, finish time and stroke count. When
  supported by the installed SciPy, a bounded mixed-integer path-flow solve
  also competes with the deterministic DAG beam incumbent. Older SciPy
  versions use the beam without changing any acceptance rule.
- separates the geometry union, all exact IK-tested feasible placement
  coverage, and the final scheduled IK coverage. Failed or untested trials
  never enter the screened schedule. The available X range is sampled, not
  a proof of continuous feasible intervals; bounded defaults are 120 seconds,
  up to 8 numerical workers, 768 attempts (including continuations) and
  256 passed placements.
  For diagnosis, launch the app with e.g.
  `OPENARMX_NATIVE_IK_SECONDS=180 OPENARMX_NATIVE_IK_WORKERS=4 bash run.sh`
  to adjust the compute-time budget or worker count (1–8), not process limits.
  Neither the heatmap nor IK-knot success constitutes full path validation.
 
The configured painting speed is the maximum. Tracking proposals use that
speed; stationary TCP sweep proposals use conveyor speed (only if it is no
greater than the configured maximum). Neither is a validated process speed.
Transfers are estimated with the configured painting speed as a TCP-distance
proxy; true approach, transfers, exit and acceleration are not certified.
GPU is optional through the existing CPU/GPU backend. Geometry queries and
numerical verification remain on CPU. Search and sampling budgets are explicit
and the result is not a proof of a globally optimal schedule or infeasibility.
 
**Simulation proposal only**: the current planner does not certify complete
Cartesian joint trajectories, moving robot/product collision, dynamics,
controller execution, spray-on timing or actual coating thickness. The
read-only model request cannot change a robot or scene. If no model is
available, the result explicitly reports X-range-only geometry. It must not
be used to execute real hardware. The exported CSV deliberately has a separate,
non-executable preview schema and no controller sidecar. Existing AT2/3/4
validation remains unchanged; a future native moving-scene certification stage
must retain all those checks before any executable export.
 
Headless tests from the workspace root:
 
```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s reachability -p 'test_conveyor_native.py' -v
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s reachability -p 'test_conveyor_assisted.py' -v
```


## Large CAD selections

The native planner automatically fits its surface quadrature to the sampling
budget if the requested sampling grid is too fine. Every selected positive-area
triangle remains represented, and its area weights are conserved. The nominal
budget grows only if there are more selected triangles than the budget itself.
The log and report show the requested and effective grid spacing and actual
sample count. Group repair sampling uses the same opt-in adaptive policy.
No mesh simplification, waypoint spacing adjustment or collision/visibility
pose-check resolution change is performed. Coarser coverage is less precise;
even 100% sampled coverage is not proof of complete physical coverage.
Other workflows retain their existing strict sampling budgets.

## Export and review

All three native CSVs record the offline clock reference, planning origin,
current product X and whether the reported X precedes the current product.
The report displays the number of proposed strokes beginning before current X.
The timed preview CSV includes stable stroke IDs, the selected surface IDs
whose sampled area each stroke contributes to, proposed spray intent,
interval bounds, checked knot count and validation scope.
For screened strokes it also records the actual numerical joint solutions
(in rad) and their independent FK World poses separately from requested
World poses (axial IK permits free tool roll). Transfer-gap records have
spray intent OFF and an explicitly unplanned time interval, with blank
TCP and joint fields: no transfer motion is fabricated. Initial approach
and final exit remain unplanned. Failed and budget-limited trial placements
are available in a separate diagnostic CSV; they are not schedule rows.
No native CSV can be used for controller execution, and no existing route
or AT2/3/4 validation is changed.

Use **Export IK workspace map CSV** to inspect every tested placement
independently of the chosen schedule, including group/surface IDs, candidate
ID, exact start/end X, full-knot status, candidate area and scheduled flag.
The three area metrics distinguish missing geometric candidates, IK search
losses and schedule conflicts. Candidate area may overlap other strokes;
do not sum the per-placement area column as unique coverage.

The search is bounded, not exhaustive over all continuous X positions.
The final report separates proposed painting time and reserved transfer gaps.
A higher coverage value is not proof of spray deposition or full moving-scene
feasibility. A dedicated full moving-scene Cartesian, collision, dynamics,
transfer and controller preflight remains required before promoting these
proposals to executable trajectories.

## Adaptive Parallel IK Search and Coverage Scheduling V2

The native Robot 1 button now uses V2 automatically, with no controller
changes. Initial round-robin trials cover every group; subsequent worker
allocation favors missing sample area while keeping other groups in the
search. Broad X trials continue alongside exact-time gap refinement and
continuations.

* Each timeout can be continued up to twice at the **same exact X** with a
  larger bounded time slice based on the remaining knots. The saved branch
  is rechecked against the exact current pose targets, independent CPU FK,
  joint bounds and the original continuity limit. No partial branch counts
  as paintable until every knot passes.
* Nearby complete or partial paths are seed hints only, never reused as
  certificates. GPU batching proposes anchors across independent placements
  (up to 16 anchors for long strokes); CPU validates every knot. A repeated
  fixed-world TCP target can reuse its joint vector only after the same FK,
  bounds and continuity checks. Recovery still works without CUDA.
* Difficult exterior strokes can be split near the failing knot, with
  independent geometry admission and IK search of each fragment. No area
  or joint validation is inherited from its parent. Internal bore and
  circular recovery semantics remain unchanged. The original spray angle,
  distance, standoff cap, clearance and gun geometry checks are retained.
* Equal-area schedules prefer lower inter-stroke idle time and a compact
  time span. Global compatibility checks still apply to each pair of
  consecutive strokes. Transfer gaps remain unplanned estimates.
* The report logs total attempts, exact placements, continuation passes and
  split recovery counts. Workspace and diagnostics CSVs expose an
  `attempts` column and one final status per exact candidate/X; a successful
  continuation supersedes its earlier timeout. All global search budgets
  remain bounded; incomplete trials do not establish unreachability.

Synthetic/headless tests cover resumable IK, stale/out-of-bound checkpoint
rejection, repeated fixed TCP checks, split admission, equal-coverage
compact schedules and unchanged forward-only coordinate handling. Real
moving-scene collision, continuous Cartesian dynamics, transfers and
controller execution remain uncertified by the native preview.

## V4 — inverse workspace guided painting proposals (Robot 1)

The existing **Generate Moving-Conveyor Waypoints** button activates V4 when
the runtime Robot 1 URDF chain can be acquired. V3 remains the fallback if
the workspace cannot be built. No MoveIt2, AT2/AT3/AT4 or controller changes.

* A deterministic Sobol joint sample index stores robot-base TCP and spray
  axis plus joint vectors, using the exact runtime chain and limits.
  Forward kinematics is vectorized on CPU or batched on CUDA (CuPy), using
  the existing compute backend and CPU fallback. The map is approximate,
  independent of the CAD collision scene; it cannot declare a pose reachable
  or unreachable. All map proposals must pass the existing checks.
* The cache is keyed by the ordered chain, joint names and position bounds
  plus sample count/algorithm version. It lives in
  `$XDG_CACHE_HOME/openarmx/native_workspace` (default `~/.cache`).
  The cache is checked against independent FK at deterministic sample rows.
  Reuse across product poses is safe for ranking/seeding only.
* Workspace-first exterior surface targets rank short, directional nozzle
  hypotheses by estimated proximity to sampled poses over the eligible
  forward X interval before dense geometry admission. Protected circular
  and bore methods remain separate. The existing full catalogue and
  geometric deficit repair remain.
* For the highest-ranked candidates per group, up to three additional
  exact start positions are prioritized from the full eligible interval.
  Original broad-grid trials are preserved. Sparse map samples never
  exclude X positions. The bounded search is not exhaustive.
* Several joint branch hints are retrieved for each sampled stroke anchor.
  Numerical IK refinement, exact independent CPU FK, joint limits, all-knot
  checks and continuity remain mandatory. Short strokes can recover a
  greedy dead end via a bounded layered graph of independently validated
  joint solutions; no edge can exceed the existing knot continuity limit.
* Surface coverage CSV includes method, standard stroke count, protected
  recovery status, internal generation note and group-level admission/
  probe rejection counts. These are diagnostic events, not area or proof
  that a surface is impossible. Map/cache and ranked candidate counts
  are displayed in the report/log.

Default 131072 samples. Set `OPENARMX_NATIVE_WORKSPACE_SAMPLES=0` to
disable the map, or use a count between 1024 and 2000000 (larger maps
consume more memory/cache). `OPENARMX_COMPUTE_BACKEND=auto` retains existing
CPU/GPU selection; CUDA is optional. No IKFlow network is claimed or
required: an OpenArmX-specific trained model and validation benchmark are
not currently available. A future learned model may only provide additional
seed proposals to this same independently validated pipeline.

Benchmark just the workspace index (not full planning or execution):

```bash
OPENBLAS_NUM_THREADS=1 python3 reachability/benchmark_native_workspace.py --backend both --samples 131072
```

Supply `--urdf /path/to/expanded_robot.urdf` to use the real chain instead
of the synthetic seven-joint benchmark. GPU unavailable is reported
explicitly. Final native exports remain non-executable previews; full
moving-scene collision, Cartesian, dynamic and transfer validation is
still required before any controller use.

## V5 — adaptive annular and surface coverage recovery (Robot 1)

Use the existing **Generate Moving-Conveyor Waypoints** button. Exterior
`planar_circle` patches now have a separate, area-weighted recovery pass even
if the standard generator emits no strokes. Internal bores remain excluded
from this pass. Arc centers are geometric guides only. Every sector or short
radial/tangential strip is clipped to the actual trimmed CAD patch; center
rays must hit that patch, including at ring boundaries. The same gun,
nominal/full-mesh and adjacent clearance, configured tilt, visible spray
footprint and exact moving reach/time checks apply. Only configured exterior
repair distances may be tried. Sector paths do not inherit the whole-circle
void-center exemption.

The geometry pass reserves up to 64 candidates (12 seconds of optional
search) for annular deficits, including separate turns for multiple annuli
in a merged group. IK and scheduling feedback may generate more alternatives
under the existing shared budget. The inverse workspace and optional GPU
batch FK/IK seed generation remain active; geometry admission uses the
existing CPU/GPU cone mask and CPU CAD visibility/collision queries. Exact
numerical IK screening remains mandatory before an IK-screened schedule.
Repeated candidate trials are mildly deprioritized, not removed; exact
placement refinement considers up to 32 largest free windows across the
route, and every new time must be screened again.

The coverage CSV adds `annular_recovery_eligible` and `annular_candidates`.
`protected_recovery` still means excluded from generic exterior repair;
an exterior annulus can be protected there and eligible for the dedicated
pass. The dialog reports distinct candidates explored and annular admissions
by phase. Area percentages remain unique sampled surface area, not waypoint
retention or coating-thickness certification. This is a bounded preview;
an uncovered surface is not proof of impossibility. AT2/AT3/AT4 and
controller certification are not changed.

## V6 — adaptive IK continuation and global coverage scheduling (Robot 1)

The same moving-conveyor button uses V6; no controller or AT2/AT3/AT4
changes. The V5 annular geometry pass is retained. V6 gives small entirely
uncovered exterior patches their own fine-cell proposal pass (up to 4 s),
includes shorter tracks and limits per-target search time. All original
pose, spray footprint, collision and clearance admission still applies.

Numerical IK continuation now retains independently checked forward and
reverse frontiers. They can join only at a continuous edge and every
joint state must pass the original CPU FK, spray axis, bounds and 15-degree
knot-jump gate. A budget-exhausted zero-progress branch rotates to a
different endpoint/seed before attempting it again; productive exact-X
checkpoints can receive up to five slices. Short failed exterior strokes
can be subdivided again down to at least three knots per child; every
child gets independent geometry and IK checks. Bore/whole-circle
restrictions are unchanged.

When CUDA is available, sampled knots receive up to three diverse batched
seed proposals. A proposal can avoid a redundant CPU solve only if the
original CPU FK/bounds/axis/continuity gates already pass. Otherwise CPU
polishing and original branch recovery remain available. CPU-only operation
works without CUDA. Results remain numerical axial-IK previews, not
collision-checked executable joint trajectories.

Global scheduling still maximizes unique sampled coverage. Gap refinement
intersects estimated transfer bounds from both preceding and following
strokes; it prioritizes known feasible candidate shapes, but every new time
is screened independently. Adjacent same-patch exterior strokes in the
incumbent can be proposed as short merged paths if their endpoints and axes
are close; the merged stroke must independently pass full dense admission,
IK and global scheduling. No existing joint paths are stitched and no
transfer gap is certified. Logs and dialog expose bidirectional passes,
direct CPU-checked GPU knots, merge attempts and gap placements passed.

All search remains bounded by configured time and candidate budgets. An
unfinished placement is not an unreachable placement; no untested or
partially solved stroke is credited as IK-feasible.
