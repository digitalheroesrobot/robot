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
  with a conservative reach envelope from the live Robot 1 URDF if available;
- selects a shared non-overlapping time schedule using bounded weighted coverage
  search, accounting for estimated inter-stroke transfer time;
- if the running Robot 1 model is available, screens scheduled moving knots
  using the existing axial IK solver, independent CPU FK and joint bounds,
  optionally GPU seed batches, then searches alternate start placements;
- keeps candidate-union, scheduled geometry and IK-knot-passed coverage
  distinct. The heatmap shows scheduled geometry, not joint-certified coverage.
 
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
