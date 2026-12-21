# Robot 1 — automatic conveyor waypoint preview

The existing **Generate Standard Waypoints** button remains stationary. In the
same waypoint-generation page, **Generate Conveyor Waypoints (Robot 1)** uses
the selected, paintable CAD surfaces and the existing geometry generator,
including the existing spray gun collision, standoff, visibility, and repair
checks. Earlier pages and all stationary/physical robot export and execution
paths remain unchanged.

## Search

- Read Robot 1's configured world transform, product Y/Z and orientation,
  configured conveyor speed and World X scan bounds/resolution, painting speed
  and spacing, and current robot joint state and the existing live MoveIt
  position/velocity/acceleration/jerk limits and analysis scales.
- Treat configured minimum X as the entry of a hypothetical future product.
  Never schedule backward conveyor travel; configured maximum X is the exit.
  Product-local geometry is not changed. This is not a conveyor control command.
  At 0 mm/s the product stays at its configured World X; groups are scheduled
  in time, including transfer lower bounds, rather than by conveyor displacement.
  The same World Robot Settings apply to the legacy Analyse Trajectory
  conveyor preview and Analyse Painting Workspace. Use **Set 0 (stationary)**
  in World Robot Settings to select zero without incrementing/decrementing
  the speed. Negative or nonfinite speed is rejected.
- In the conveyor-only surface picker, assign a positive **Group ID** to
  every selected surface. Multiple surfaces can share one ID (for example,
  bore = 1, flange = 2, exterior = 3). Standard waypoint generation is unchanged.
- Keep every independently generated continuous stroke intact in the new
  grouped workflow, including circular/internal-bore strokes. A painting
  group is a scheduling block, not one continuous spray-on command: separate
  strokes require separate, spray-off transfers. Report every unscheduled
  original stroke and any surface for which no geometry was generated.
- Collect the existing area-weighted cone/visibility samples for each
  generated stroke. Rank common group-start X anchors by a conservative reach
  envelope (optional CUDA ranking, CPU fallback) and test complete connected
  CPU IK and dynamic screening at the actual time-shifted poses. The search
  uses the configured X step for local refinement; its bounded broad search
  does not exhaustively test every grid point.
- Schedule strokes together inside each user group, accounting for product
  displacement during painting and joint-rate transfer lower bounds. If the
  transfer shifts the starting X, recompute the candidate there; never reuse
  IK from the old position. For zero conveyor speed, only the configured
  reference X is tested and groups are scheduled on the time axis.
- Select among tested group blocks with a bounded global beam search,
  maximizing the union of weighted samples on the assigned surfaces.
  Each group ID appears in at most one contiguous time block; group order
  may change to increase coverage. Duplicate coating samples are counted once.
  Keep every original source waypoint in the coverage accounting.
- Try the configured maximum painting speed first. The existing internal
  bore-only ladder can reduce to 50 mm/s when the configured speed does not
  produce a candidate at a tested position. Exterior strokes retain the
  configured speed; no automatic speed increase is permitted. Equal-coverage
  schedules prefer less speed reduction. All joint, geometric and dynamic
  checks remain in force.
- Recheck geometric coverage for the scheduled strokes using the existing
  product/gun checks. If a stroke is rejected, mark the schedule incomplete
  and do not represent its transfers as validated.
- The report shows each group’s surface IDs, geometric coverage percentage,
  scheduled/total waypoints and strokes, start/end X and time, painting speed
  range, actual nominal paint duration, conveyor gaps and transfer lower
  bounds. Available paint time reserves the next group’s lower-bound transfer
  and excludes internal lower-bound transfers. The minimum average speed is
  an optimistic estimate for the scheduled path length, not a certified
  speed or a guarantee that missing surfaces can be painted. At zero conveyor
  speed there is no conveyor-imposed deadline.

## Scope and validation gate

This is an **analysis-only preview**, not a validated conveyor execution plan.
The report provides X start/end, candidate count, source waypoint and edge
counts, geometric coverage, nominal paint time, transfer lower bounds, and a 3D
preview of each group at its starting X. It never appends to the active route,
exports an executable CSV/JSON, changes the configured product pose, applies a
planning scene, or commands robot or conveyor motion.

A future moving-scene certification layer must evaluate the actual product
collision mesh at every synchronized time, certify the same full arm collision,
TCP pose/standoff and timing checks used by Analyse Trajectory 2 (adapted to the
moving frame without relaxing tolerances), and validate all spray-off
approaches/transfers/withdrawals including conveyor travel. A stationary
planning scene or a finite-difference/polynomial numerical screen cannot
substitute for it. No `PASS` or executable output is generated by this preview.

## Test and use

From the repository root:

    cd reachability
    python3 -m unittest test_automatic_conveyor test_compute_backend -v

The tests simulate numerical Robot 1 planning, a seven-joint FK/IK chain, and
the actual mesh-generation worker with a mock ROS subprocess. A NumPy-backed
CUDA emulator tests the independent-target seed batching and CPU validation
gate; it is not actual CUDA performance or a MoveIt collision test.

On the robot workstation, leave the physical robot idle. Set Robot 1 and the
configured World pose and workspace motion settings. Use the fake-hardware
MoveIt planning runtime, then choose the new button on the waypoint page.
Compare the same CAD/surfaces in CPU-only and Automatic computation modes.
Record the schedule report and progress log for both. Do not execute this
preview on physical hardware. Keep using the stationary validated workflow
for the existing stationary execution path.
