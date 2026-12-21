# Saved Robot 1 geometric World X candidates

Generate Standard Waypoints now archives all relevant X grid samples per
surface Group ID after the existing complete geometric scan. It does not
change the existing recommended X, screening, route filtering, settings,
Analyse Trajectory 2, or any of the three execution export files.

Selection:
- If any X has complete sampled surface coverage and 100% waypoint geometry
  and continuous retention, keep every such X.
- Otherwise keep every exact tie for maximum sampled surface coverage and
  then maximum retained-waypoint percentage. Compare unrounded scores, not
  display text; the true all-surface-samples-covered flag takes precedence.
- A group with no generated strokes has no evaluated candidates.
- A sampled range describes consecutive qualifying rows in the tested grid.
  It does not prove feasibility at intermediate, untested X values.

Each completed generation saves a separate JSON file in:
```
${XDG_DATA_HOME:-$HOME/.local/share}/openarmx-painting-robot/world_x_candidates/
```

The result report shows the file path, candidate counts, scores and ranges.
The archive includes exact X values in metres, the scan bounds and resolution,
the configured product and Robot 1 transforms, sprayer settings, geometry
tilt, waypoint spacing, CAD/classification SHA-256, and per-group original
and post-filter route signatures. The private archive ID accompanies generated
records through Finish Spray without adding CSV/plan/joint-array fields.

The status is always GEOMETRIC_CANDIDATES_ONLY. Future analysis must confirm
the source route and context still match (including edits, filtering or
selection of only a subset of strokes), and independently run all the original
Analyse Trajectory 2 checks at each attempted X. No interpolation, automatic
movement or execution permission is provided. The existing Analyse Trajectory
2 button does not search or consume the archives yet.

## Analyse Trajectory 3 (Robot 1)

After generating standard waypoints, select **Finish Spray Path** and
**Analyse Trajectory 3** in the spray simulation page. This new button
uses the existing Analyse Trajectory 2 solver, including its CPU/GPU
backend, original configured speed/approved bore fallback, standoff,
joint position/dynamic limits, approach, transfer and collision checks.
Analyse Trajectory 2 remains available at the configured stationary X.

For each original surface group (archive ID and surface Group ID), try
the current configured World X first, then all eligible exact saved X
samples, nearest first, until the first full preflight pass. Unarchived
manual groups are tested only at current X. The current CAD classification,
Robot 1 installation, product orientation/Y/Z, sprayer/spacing/tilt
settings and group membership/count must match the archive before its
samples are used. Older archive geometry scores are hints, not proof for
possibly edited records; every current row is independently validated.
If no sample passes, the report shows the attempted positions and failures.
There is no interpolation or claim that untested positions cannot pass.

AT3 requires the dedicated idle Robot 1 **hardware-free reachability**
MoveIt runtime (the normal painting-app launch), or verified fake hardware.
The hardware-free launch deliberately has no controller manager: AT3 verifies
one global MoveIt node, both named reachability publishers, exclusive joint-state
publisher, identical live hardware-free URDFs and no controller service or
trajectory action **servers**. MoveIt planning-only action clients are not
controller servers; actual controller endpoints are still blocked and reported
with their owning node. Real, mixed or ambiguous runtimes remain blocked. It temporarily registers the selected CAD mesh at the exact
candidate pose in the Robot 1 frame, reads back and verifies every mesh
triangle and vertex, and checks the remainder of the collision scene and
robot state before and after each AT2 analysis. If a pump_collision object
is already present, its mesh and configured pose must match. The helper
does not change other objects, allowed collisions or robot controllers.
It restores the original product object (or removes its temporary one) on
normal completion, cancellation or error. If restoration cannot be verified
(e.g. abrupt process termination or a concurrent scene change), inspect or
restart the simulation before further analysis.

A group passes only when all source rows and each original continuous
stroke have a complete joint candidate and matching full dynamic preflight.
A group rescued by splitting an original stroke is not a complete AT3 pass.
Previously filtered-out surface samples are not recovered. A source-group
PASS is not a claim of full physical coating coverage or repeated-circle
execution. Different groups may pass at different stationary X values.
AT3 reports independent results without modifying the active route, World
settings, or exporting an executable plan. To export a stationary job,
set the chosen X, ensure the live product collision geometry is at that X,
and re-run AT2 on the intended group(s). A moving-conveyor schedule and
transfers between different X positions require a separate full validation.
