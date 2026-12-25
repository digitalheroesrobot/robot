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

## Analyse Trajectory 2 optimizer

The existing trajectory recovery methods use bounded batches of full-chain
FP64 forward kinematics and geometric Jacobians for numerical optimizer
proposals. Small batches remain scalar; medium batches use vectorized NumPy;
larger batches can use the selected CUDA backend (256 poses or more, at most
512 per batch). A CUDA failure uses the CPU implementation. The optimizer
also reuses identical residual/Jacobian iterates, constructs spline Jacobians
directly as sparse blocks, and exploits the two-neighbor structure of chord
length derivatives. Fixed-X surface validation reuses immutable edge geometry
and the same scalar FK results rather than evaluating the same pose twice.

Existing candidate methods, search ordering, tolerances, configured speeds,
and complete final CPU geometric, dynamic and MoveIt collision validation
are retained. The physical controller is not changed. FP64 batch operations
can differ from scalar operations by floating-point roundoff, so numerical
optimizer proposals need not be bit-identical; independent certification is
still mandatory.

Measure optimizer kernels separately from the complete workflow:

    python3 reachability/benchmark_at2_optimizer.py --repeat 5

This reports the original scalar FK and new batched implementations, dense
versus sparse spline Jacobian assembly, and dense versus structured chord
chain rule. CUDA measurements are included only on a functioning CUDA
installation. These are kernel measurements, not complete Analyse Trajectory 2
cycle times. Use the same input and settings in fake-hardware MoveIt to
measure complete workflow time and confirm final validation results.

### AT3 candidate search optimization

Analyse Trajectory 3 (Robot 1, stationary) still runs the original full AT2
validation at the current World X first. If that fails, it ranks archived X
positions with a bounded, batched axial IK estimate using the verified live
robot model and a mixture of evenly spaced and failed-row probes. Neighboring
X batches share numerical joint seeds. CPU-only machines use the same NumPy
kernel; CUDA-capable machines use the configured optional CuPy backend.
Ranking is only a priority hint, not a reachability or collision certificate.
No archived candidate is removed by the ranking, even if the ranking budget
expires or the GPU is unavailable.

AT3 requires complete original continuous strokes. Its private complete-only
mode stops a candidate once the existing full-stroke search would commit an
irreversible split, failed row, or failed dynamics/plan capture. AT2 itself
continues to use its existing partial-route recovery. Every accepted AT3
candidate still requires the full AT2 joint, Cartesian, collision, approach,
transfer and timing certification. AT3 remains analysis-only.

The live log prints `[AT3 RANK]`, `[AT3 EARLY REJECTION]`, and
`[AT3 TIMING]` (separate analysis and scene timings). Full MoveIt candidate analysis can also run in independent Linux workers.
Never run multiple AT2 clients against different product placements in one
mutable scene.

### Independent AT3 MoveIt workers (Robot 1)

After the current X fails and candidate ranking completes, AT3 launches up to
two isolated hardware-free MoveIt runtimes by default. The workers test
different archived X positions **within the same group**, dynamically take
new candidates, and are reused for the following group. A passing worker is
only a provisional result: the original MoveIt instance performs the full
AT2 validation again at that X before AT3 reports success. If confirmation
fails, the original sequential candidate list remains available.

Each worker must have private Linux user, network, mount, IPC and PID
namespaces, loopback-only networking and a private /dev/shm. Before candidate
analysis the worker verifies an independently launched hardware-free runtime,
and matches the original MoveIt parameter fingerprint, collision background,
and stationary robot joint state. Checks are repeated around each candidate.
A worker crash, timeout, context mismatch, missing utility or disabled Linux
user namespace causes a sequential fallback for unresolved candidates. No
controller or motion commands are added. No shared scene is written by the
workers; the primary scene is restored normally.

The existing CPU/GPU setting applies to each worker's suitable numerical
kernels; MoveIt itself continues to use its normal CPU planners. To limit
concurrent memory/CPU use, two workers are the default (at least four logical
CPUs required). Optional environment override, capped at four:

```bash
# Existing painting-app launch command, with 4 workers:
OPENARMX_AT3_WORKERS=4 bash run.sh
# Disable parallel workers and use original sequential AT2 search:
OPENARMX_AT3_WORKERS=0 bash run.sh
```

Requires Linux `unshare` (util-linux), `mount`, `ip` (iproute2), and permitted
unprivileged user/network/mount/IPC/PID namespaces. Do not disable OS security
restrictions or run the painting program as root to make workers start.
AT3 automatically falls back when isolation is not available. Worker log lines
show `[AT3 WORKER n]` and `[AT3 PARALLEL]`; full start/stop overhead is included
in the overall `[AT3 TIMING]` line. A worker-only PASS never exports a plan
or authorizes physical execution.

Headless regression:
```bash
cd ~/openarmx_ws/reachability
python3 -m unittest test_at3_parallel test_at3_optimizer test_trajectory_x_search test_compute_backend test_axial_ik
```

The CUDA dispatch test uses an emulated device; an actual GPU/ROS benchmark
must be run on the target Ubuntu workstation. The numerical ranking is not a
measurement of end-to-end AT3 or physical robot performance.


### Shared axial proposal kernel

AT3 numerical X ranking and optional axial IK seed recovery use one FP64
damped least-squares implementation in `Compute_Backend.damped_axial_proposals`.
Fixed transforms and Rodrigues constants are prepared once per batch, not
once per solver iteration. Each caller retains its original iteration count,
seed initialization, damping, clipping and backend dispatch. No cross-scene
cache or new admission rule is introduced. Only the original CPU refinement
and MoveIt/trajectory preflight may admit a result.
