# Robot 1: Standard Waypoints / Analyse Trajectory 2 parity

Audit baseline: `b1d1801dd99eeebd1ce53ac542345b082bd86c76` (the
pre-static-migration revision on feature/validated-painting-control).
Audited head: `5e16e3274fd2c47f30b6f8e6c2a9e7b3c1451448`.
This is a source comparison, not a claim that the baseline commit is the
exact revision installed on physical hardware.

| Capability | Generate Standard Waypoints | Analyse Trajectory 2 |
|---|---|---|
| Selected CAD surface coverage, process clearance, occlusion, sampled gun collision | Existing checks, complete configured geometric X grid, coverage-ranked bounded numerical trials | Original analysis of supplied route |
| IK and position limits | Bounded seven-joint IK, intersects live MoveIt position overrides with URDF, FK and sampled Cartesian edge checks | Original live full validation, including joint position limits |
| Pose alternatives | Numerical candidate; original CAD process checks are reapplied | Original nominal pose retained as the reference for the existing correction policy |
| Recovery | Only process-checked numerical witnesses receive an X recommendation; untested/failed candidates not credited | Original Cartesian, constant-roll, axial IK, standoff, Descartes and surface-preserving alternatives; continuation, gap/endpoint recovery and subdivision |
| Full robot/product collision, approach and transfer | Not certified | Original collision-aware planning and validation |
| Painting timing and dynamics | Not certified | Original TCP speed, live dynamic limits, adaptive bore speed policy and candidate cache |
| Export, repeats and execution preflight | Never produces a validated execution plan | Original validated CSV/plan/joint-array export, repeat continuity, live execution preflight |

The two core final-analysis modules, `Cartesian_Analysis.py` and
`Fixed_X_Analysis.py`, are restored byte-for-byte to the baseline. The
independent numerical search in `Standard_Static_X.py` does not need
the temporary static-only branches of the final analyser. The optional
GPU-first helper interfaces in Axial_IK and Waypoint_Alternatives retain
their original CPU-first defaults for the final analyser. The separate
position-only limit resolver does not change the full dynamic resolver.
The controller, export, timing, dynamics and plan files are unchanged
by this audit and were unchanged in the audited migration range.

## Handoff

- Append nominal route for feasible strokes: the recommendation is based
  on the corrected, CAD-rechecked numerical witness; the draft handed to
  Analyse Trajectory 2 contains the original nominal CAD source points.
  The full analyser must solve and validate them again. This prevents
  cumulative tilt and nozzle offsets.
- Prepare full original route (unvalidated): explicitly choose this
  alternative if the stricter numerical preview withheld strokes. It
  includes only the original CAD-process-checked strokes, with no X
  recommendation or kinematic pass status. It is not a validated
  trajectory and does not bypass Finish Spray or the original final
  analysis/export gates. Do not append both alternatives for the same
  surfaces.
- A surface that never produced CAD-process-checked geometry cannot be
  recovered through this handoff. No rejected geometry is resurrected.
- The original Analyse Trajectory 2 is a stationary configured-pose
  analysis. Per-group X recommendations do not automatically reposition
  the product; a moving-conveyor schedule is a different workflow
  (Analyse Trajectory, not Analyse Trajectory 2). This audit intentionally
  does not change either execution policy.

## Verification

The headless regression suite includes the nominal-reference and
recovery-draft handoff, actual numerical FK/IK/edge checks, simulated
controller responses, repeated circles, speed, timing, collision
rejection, export and preflight. The ROS 2/MoveIt and physical GPU
integration require a separately configured installation.
