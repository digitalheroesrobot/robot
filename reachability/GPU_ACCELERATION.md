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
- Spray-cone broad phase: vectorized FP64 axial, radial and facing tests
  for large candidate sets. Near-boundary decisions use the original CPU
  inequalities; every surviving sample still uses the original CPU first-hit
  visibility test. No collision or clearance check is replaced.
- Standard Waypoints World X search: batched geometric reach masks, plus
  sparse footprint unions across distinct X masks. Only large enough batches
  are uploaded; the original CPU weighted area sums, cache, tie-breaking,
  complete grid and exact selected-position geometry recheck are unchanged.
  Sparse counts are exact FP64 integers within the existing association
  budget. A missing cuSPARSE dependency or CUDA error retries on CPU.
- Fixed-X dynamics source FK seed matching: same chain and chronological matcher.
- Optional axial IK recovery: batched proposals only after the existing CPU
  search fails. Every proposal must pass the existing CPU solve, roll, joint
  jump and validity checks. This recovery can increase search time.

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
(50,000 quadrature points, 100,000 cone candidates, 16 sparse footprint unions and 8,192 FK poses), checks numerical parity, and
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
