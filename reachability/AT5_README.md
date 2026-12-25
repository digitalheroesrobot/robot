# AT5 — conveyor-aware inter-group transfers

AT5 is an independent **offline simulation** after AT4, available in
Control Station below Analyse Trajectory 4 and beside Merge AT4 Trajectories.
Select Robot 1, 2 or 3, load the intended product CAD and pose, then select
one already merged AT4 CSV or multiple compensated AT4 CSVs. Each must have
its matching `.csv.joints.json`. The operator must confirm that the earlier
exports refer to the selected CAD/orientation; the legacy AT4 files do not
include a CAD fingerprint.

Robot 1 automatically verifies or prepares the dedicated offline MoveIt
runtime after CSV selection and confirmation, using the app-owned readiness
supervisor. The selected job waits without reopening the file dialog and
starts only on verified trajectory readiness. Cancellation or a readiness
failure prevents the pending job from starting. Robot 2/3 retain their
existing isolated worker startup.

AT5 sorts painting groups by product World X, aligns their local clocks at
the configured conveyor speed, and preserves every painting joint, pose and
within-group timestamp. It does not change painting speed, source groups,
ATX/AT2/AT3/AT4 validation or the old timing-only merge. Every positive gap
is filled; overlapping/touching windows are rejected.

The older AT4 exports contain sampled joint positions, not the original
spline or its derivatives. AT5 reconstructs each painting spline, checks
the original joint/TCP matches, bounds the reconstructed joint polynomial,
checks the captured TCP pose corridor and rechecks every dense sample in
the moving CAD scene. It uses AT4's 25 rad/s² simulation envelope for
painting and separately records whether it meets live limits. Transfers
use a **20 rad/s² hypothetical acceleration envelope** for offline simulation
only. Live position, velocity and enabled jerk limits remain in force.
Transfer dynamics are separately checked against the original live
acceleration limits and explicitly flagged if they exceed them. The exact
velocity/acceleration of the final AT5 painting reconstruction is preserved
at each transfer boundary. No ROS joint limit is modified.
A direct C2 joint transfer is tried first. If it fails, AT5 searches
velocity-weighted arc-length guides with a fixed-duration constrained
quintic optimizer. Interior joint positions, velocities and accelerations
are solved with a convex minimax linear program over subdivided Bernstein
control polygons. This limits position, velocity, acceleration and enabled
jerk while minimizing normalized dynamic load and preserving exact C2
boundary states. MoveIt path proposals at multiple conveyor positions and
axial withdrawal/approach paths supply detour guides; several internal
clock distributions are attempted. The solver is intentionally bounded:
the first certified candidate is selected, not a proof of global optimality.
The prior geometric interpolator remains a fallback. Static planning
responses are only proposals; each retimed path is checked against the
actual conveyor position at every dense sample. For transfers, a small
subset of that same sample grid is evaluated first to reject collisions
quickly; accepted candidates must pass every sample at unchanged resolution.
If the *inferred* painting boundary velocity/acceleration exceeds an AT5
transfer analysis limit, AT5 tries local quintic Hermite reconstruction at the affected
end(s). All original sampled joints, TCP poses, timestamps, World X and
assigned painting speed are unchanged. Only inferred derivatives and
between-sample interpolation can change. If a one-interval correction fails,
a constrained local fit optimizes derivatives on up to 20 nearby intervals,
with fixed joint samples, pinned inner C2 joins, unchanged painting analysis
limits and simulation-envelope-compatible transfer endpoints. Every recovered candidate
must pass exact polynomial bounds, C2 continuity, the same TCP corridor
and moving collision checks at the original and new dense sample grids.
Dense or nearly coincident sample timestamps can amplify rounding error
when differentiating absolute Bernstein joint-position coefficients. AT5
therefore constructs the Hermite derivative hulls directly from local joint
differences and shared knot derivatives in extended precision. This avoids
degree-elevation cancellation without relaxing C2 or joint limits. The
underlying interpolation contract is unchanged; a consumer implementing
this contract should similarly evaluate derivatives in local coordinates.
The JSON records `boundary_recovery` and `inferred_painting_derivatives`
for transparency. The full painting segment is separately checked against
live limits; a simulation-only painting segment remains marked as such.
A failed boundary recovery, unavailable transfer, cancellation, scene/limit
change or exhausted budget means no combined export. The scene is restored
before result publication. There is no new minimum transfer duration.

## Export format and integration contract

- CSV retains the original ten AT4 columns and appends only `spray_on`.
  The phase and validation metadata remain in the matched joint JSON, not
  in the CSV. Always keep the matching JSON with the CSV.
- Joint JSON remains an ordered list of phases: painting groups and transfer
  groups (`T1`, `T2`, etc.). It includes shared timestamps, World X, joints,
  TCP poses, velocity and acceleration vectors, group/robot identity,
  live-dynamics result and explicit non-executable metadata. Transfer phases
  also record the analysis and live acceleration vectors and a simulation
  envelope flag. A transfer exceeding live dynamics is not executable and
  is identified in the completion dialog.
- The AT4-style `velocity` string is in m/s: original painting target speed
  for painting groups, sampled robot-base TCP path length divided by the
  complete assigned transfer gap for spray-off groups (including both
  neighbouring painting endpoints). This is a descriptive average, not a
  constant-speed command or joint velocity; it may be zero for a stationary
  TCP or rotation-only transfer. Exact joint derivatives and timing remain
  unchanged. CSV has no velocity column, matching AT4's base schema.
- `spray_on` is **the state for the following interval**. The last painting
  sample switches the spray off; all intermediate transfer samples are off;
  the next painting start switches it on. There are no duplicate timestamps.
- The joint interpolation contract is `QUINTIC_HERMITE_Q_V_A`: reconstruct
  every interval across the *flattened* chronological phase list from the
  two rows' joint position, velocity and acceleration. Transfer boundaries
  are the adjacent painting samples. The transfer JSON's start/end metadata
  identifies those exact boundary times. Do not plan another independent
  MoveGroup transfer between these groups.
- This is intentionally not an automatic replacement for a legacy consumer
  that ignores spray or interpolation metadata. No .plan.json is generated,
  no controller command is sent, and existing exports are never overwritten.

AT5 validates sampled single-robot simulation only, not continuous swept
collision freedom, product tracking uncertainty, multi-robot concurrent
motion, initial approach/final stopping, coating coverage or physical
execution. Existing AT4 simulation results can exceed physical dynamics
and are reported accordingly. Production integration needs independent
controller-side execution validation, synchronized conveyor feedback and
appropriate protective systems. Do not execute directly from these files.

## Analysis performance and completion feedback

AT5 overlaps each read-only planning-scene request with the independent
fresh graph/model verification, completing both before the next mutation or
validity call. Exact repeated product poses avoid redundant scene mutations;
all samples still receive fresh scene and state-validity checks. Byte-identical
mesh payloads reuse decoded numerical geometry only, not collision results.
The time/joint/conveyor sampling grid is unchanged. Numerical spline sampling
and reusable transfer optimization matrices reduce Python overhead. The log
reports elapsed time by scene placement, validity, postcheck and numerical
work; the fixed painting clock is not the wall-clock analysis duration.

AT5 has its own adaptive wall-clock budget rather than AT4's 1800-second
overall ceiling. It reserves time from the actual dense collision grid,
updates its estimate after each completed placement/validity/postcheck,
and keeps headroom for numerical searches and final verification. The
overall ceiling is four hours. A stalled ROS operation is never granted
extra time by a progress update; original per-service timeouts and the
minimum remaining time for scene mutation remain unchanged. Cancellation,
budget exhaustion or a validation failure still restores the original
scene without a partial export. `[AT5 BUDGET]` reports the active reservation.

The live log switches to PASSED or FAILED when the worker returns, and the
stop button becomes Close log. After a pass, the foreground save dialog
writes the matched CSV and joint JSON; cancelling it leaves the completed
result available via Save export until the robot, geometry, pose or conveyor
configuration changes. The status distinguishes completed-but-unsaved from
saved output and identifies simulation-only results exceeding live dynamics.
