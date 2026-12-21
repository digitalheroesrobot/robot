# Optional CPU / NVIDIA CUDA planning acceleration

Robot Arm Settings → Computation backend:
- **Automatic** (default): select CUDA only after a successful device/arithmetic probe.
- **CPU only**: no CUDA import or dependency.
- **NVIDIA GPU**: prefer CUDA; fall back to CPU if unavailable or a kernel fails.

The setting is shared by the desktop application and its analysis subprocesses.
An optional environment override is `OPENARMX_COMPUTE_BACKEND=auto|cpu|gpu`.
No change to required dependencies on CPU-only installations. Restart the
application to retry a CUDA device disabled by a runtime failure.

On a GPU workstation, install CuPy into the Python environment used by the
painting application / analysis subprocess. For a compatible CUDA 12
installation, for example:

    python3 -m pip install cupy-cuda12x

Check the driver/runtime compatibility and choose the matching CuPy package.
Install only one CuPy distribution. Verify with `nvidia-smi` and the benchmark.
Do not change the ROS Python environment's existing NumPy/SciPy versions merely
to install CUDA; use a compatible CuPy release.

## Scope

- Equal-area surface quadrature: same triangle order, subdivisions and weights.
- Fixed-X dynamics source FK seed matching: same chain and chronological matcher.
- World X geometry: batched conservative candidate screening over the entire configured grid.
- Spray cone coverage: large batches use a conservative CUDA shortlist; the original
  CPU cone/facing checks and VTK visibility checks still decide every retained hit.
- Axial IK: Analyse Trajectory 2 keeps its original CPU-first search. Standard
  Waypoints can try batched GPU seeds before discrete roll search, including
  alternative-orientation endpoints, and falls back to CPU. Every candidate
  still needs CPU IK refinement and dense Cartesian checks. Full MoveIt path checks remain in Analyse Trajectory 2.

## Strict Robot 1 Waypoint selection

Generate Standard Waypoints ranks X positions by geometric coverage, then
checks numerical IK and sampled Cartesian continuity with all seven live
joint position bounds (URDF intersected with explicit MoveIt overrides).
No planning scene, collision service, approach/transfer planner, or fake
MoveIt launch is used. Original CAD spray clearance/coverage checks remain.
Only kinematically checked strokes can be appended. The 150-second search
budget leaves untested X positions explicitly untested. This is not a
collision-free trajectory or execution authorization: all robot collision,
approach, transfer, conveyor compensation, joint limits and dynamic checks
remain mandatory in Analyse Trajectory 2.

Small geometry/FK batches remain on CPU to avoid transfer overhead; larger
batches are bounded and use FP64. GPU failures retry the CPU numerical kernel.
The original CPU IK search, VTK visibility and gun collision, MoveIt collision
checking, standoff constraints, joint limits, dynamic retiming, adaptive bore
speed, repeated-circle seam checks, export formats, and real execution
permissions remain as before. GPU results are not motion authorization.

## Benchmark and tests

From the repository root:

    python3 reachability/benchmark_compute_backend.py --backend both --repeat 5
    cd reachability
    python3 -m unittest test_compute_backend -v

The benchmark compares CPU and actual CUDA on identical synthetic workloads
(50,000 quadrature points and 8,192 FK poses), checks numerical parity, and
reports warm-run median wall time including data transfers. No GPU timing or
speedup is reported when CUDA is unavailable. The unit tests use a NumPy-backed
device emulator to exercise dispatch/fallback and IK validation; this does not
measure CUDA performance.

For end-to-end qualification, in the stationary fake-hardware MoveIt
simulation, analyse the same CAD/CSV/job with CPU-only and automatic GPU modes,
export the three files and run the original CSV in simulation. Compare elapsed
time, result status, spray path and coverage, and confirm all final collision,
joint/dynamic and seam validation checks pass. Do not use a physical robot for
this benchmark. A kernel speedup alone is not an end-to-end speedup.
