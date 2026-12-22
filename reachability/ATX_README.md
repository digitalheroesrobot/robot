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
