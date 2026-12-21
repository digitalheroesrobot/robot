# Robot 1 — Conveyor-Assisted Waypoints (experimental)

After completing Surface Identification, open the trajectory page and click
**CONVEYOR-ASSISTED WAYPOINTS** next to **GENERATE STANDARD WAYPOINTS**.
Select the approved surfaces and assign Group IDs using the existing picker.

The new, read-only generator evaluates a fixed nozzle in World coordinates
while the CAD translates along +World X. It uses the configured product and
Robot 1 installation poses, conveyor speed, painting speed maximum, workspace
X range and resolution, waypoint spacing, spray footprint, standoff and tilt.
Station anchors are sampled across transverse strips and normal bins; bounded
fixed-angle alternatives are tried. The reference station X is a heuristic
near Robot 1's installed World X, not an IK-proven workspace optimum.

Each contiguous candidate time window is sampled for full-CAD clearance,
nozzle center-hit approval, spray-axis angle, gun-body collision and first-hit
visibility. Cone arithmetic and triangle quadrature use the existing optional
CuPy backend with automatic CPU fallback; full-mesh queries remain on CPU.
A weighted greedy set-cover selection independently minimizes redundant
stations per group. All selected area stays in the denominator, including
recognized or explicitly requested internal bores, which are deliberately
left for the existing standard generator.

The report shows the area-weighted CAD heatmap, per-group view, each fixed
station's World TCP, start/end X and time from the configured product pose.
Select a table row to show the fixed nozzle at that window's midpoint.
Two time markers describe one fixed TCP proposal; they are not executable
waypoints. No route or CSV is replaced or exported.

**Limits:** This is a sampled geometric coverage *potential* preview, not
coating thickness or an executable schedule. Independent windows can overlap,
and station-to-station approach/transfer, IK, joint limits, whole-arm collision,
continuous sweep collision, dynamics, measured deposition, and AT4 conveyor
timing must still be validated before physical painting. This first milestone
supports fixed positions and alternative fixed angles; continuous linear or
angular robot adjustment is future work. It does not modify AT2, AT3, AT4,
or existing standard generation. At zero conveyor speed, use the existing
standard generator. Fixed TCP is not offered if conveyor speed exceeds the
configured painting maximum. The actual coating rate at slower relative speed
must be calibrated. Bounded anchor/sample search is heuristic, not exhaustive.

Run the headless CAD simulations:

```bash
cd ~/openarmx_ws
OPENBLAS_NUM_THREADS=1 PYTHONPATH=reachability:openarmx-painting-robot:openarmx-control/scripts \
  python3 -m unittest test_conveyor_assisted -v
```

To test the Qt interface on the Robot 1 simulation PC:

```bash
cd ~/openarmx_ws/openarmx-painting-robot
OPENARMX_COMPUTE_BACKEND=auto bash run.sh
```

The tests use VTK on synthetic plates, including a moving panel with one fixed
station, occlusion by an excluded face, limited workspace/time, different
conveyor speeds, a rotated product, grouped selection and bore exclusion.
No ROS or real hardware is commanded.
