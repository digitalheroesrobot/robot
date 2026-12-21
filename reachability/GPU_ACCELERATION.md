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

## AT3 cuRoboV2-Fast (Robot 1 only)

**Experimental branch: `feature/curobo-primary-planning`.** The stable
`feature/validated-painting-control` branch remains unchanged.

On GPU-equipped systems, the stationary Robot 1 AT2 and AT3 analyses now
try cuRobo v0.9.0 complete-stroke proposals first, including at the current X.
The worker uses batched IK, Cartesian optimization (chunked for long strokes),
coherent roll alternatives within existing settings, and joint-space RRT /
trajectory-optimization proposals for spray-off approaches. AT3 initializes
one GPU worker per search and reuses it across groups and X positions.
After a failed current X, batched IK ranks all archived alternatives without
discarding any. A failed GPU proposal falls back to the original recovery
hierarchy; CPU-only runs retain the existing isolated MoveIt worker pool.

The current branch does not replace the independent MoveIt scene/validation,
real robot controller, geometry-only waypoint generation, or legacy
moving-conveyor preview. The latter retains its original time-dependent
logic. The GPU candidate must pass the original configured-speed preflight;
if it fails, the original adaptive bore-speed policy and recovery remain.

The GPU process has no ROS connection and cannot issue motion commands.
The default model is extracted from the verified live Robot 1 TCP URDF chain.
cuRobo's output consists of candidate joint knots, not a validated trajectory.
Every accepted proposal must first pass the original independent FK, joint
limits, 15-degree joint jump, dense Cartesian and live MoveIt collision checks,
spray-off approach/bridge planning and original dynamics/retiming preflight.
The original complete group/section and scene verification checks also apply.
No GPU result alone can certify a waypoint or position X.

### Installation (separate CUDA environment)

cuRobo V2 is not the CUDA 11 CuPy package. Leave the existing ROS and painting
Python environments, their CUDA 11.x CuPy installation and NumPy versions
untouched. Install cuRobo in a separate Python environment using its CUDA
12.8/PyTorch extra. Check NVIDIA's current driver requirements before installing;
a modern driver compatible with CUDA 12.8 is required (see NVIDIA's upstream
installation guide). A CUDA 11 toolkit can coexist with the newer runtime.
On a CPU-only workstation skip these steps entirely.

Use Python 3.10 for the dedicated cuRobo environment. Follow the complete
[workspace README installation guide](../README.md#optional-curobo-v2-gpu-acceleration-for-at3-python-310),
including the initial `uv` installation and clone. From a fresh setup:

```bash
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
cd ~
git clone --branch v0.9.0 --depth 1 https://github.com/NVlabs/curobo.git curobo-v0.9.0
git -C "$HOME/curobo-v0.9.0" describe --tags --exact-match
cd ~/curobo-v0.9.0 && \
UV_PROJECT_ENVIRONMENT="$HOME/openarmx_ws/.venv-curobo" \
  uv sync --python 3.10 --extra cu12-torch
cd ~/openarmx_ws
.venv-curobo/bin/python --version
.venv-curobo/bin/python -c 'import curobo, torch; print(curobo.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

If the checkout already exists, skip cloning only after confirming it is
v0.9.0. If `cd` fails or `uv` reports a missing `pyproject.toml`, clone
the repository first instead of initializing a new project.

Upstream: https://github.com/NVlabs/curobo/tree/v0.9.0 and
https://nvlabs.github.io/curobo/ .

The existing Automatic/GPU setting discovers this interpreter. Alternatively
set `OPENARMX_CUROBO_PYTHON=/absolute/path/to/venv/bin/python` before starting
the application. CPU mode does not start cuRobo. Set `OPENARMX_CUROBO=0` to
disable this extra accelerator while retaining the previous CuPy backend.
No package installation is automatically performed by the application.

Optional: set `OPENARMX_CUROBO_ROBOT_CONFIG` to an explicitly fitted and
reviewed Robot 1 cuRobo YAML with compatible base, TCP, joint names and collision
spheres. This enables approximate GPU self/product-mesh collision costs in
Cartesian proposals. Without such a config GPU proposals are kinematics-only;
MoveIt still checks all original collision geometry. The optional model does
not replace MoveIt's authoritative scene, attached bodies or allowed collision
matrix. Never change real robot limits to fit the GPU proposal model.

### Benchmark and qualification

    cd ~/openarmx_ws
    OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 reachability/benchmark_at3_curobo.py --backend both --repeat 5 --candidates 101
    cd reachability
    python3 -m unittest test_at3_curobo test_at3_optimizer test_trajectory_x_search test_at3_parallel -v

The benchmark measures ranking on the same synthetic 7-joint model and X grid;
it reports actual device, warm median wall time including IPC, startup and
candidate count. The algorithms use different IK probes and ranking is a
heuristic, so ranking order need not match. No speedup is reported if CUDA is
unavailable. This is not a full AT3 benchmark.

For end-to-end acceptance, run the same saved CAD group/X candidates in the
verified Robot 1 simulation with CPU only and then Automatic/GPU. Compare
`[AT3 TIMING]` and `[AT3 CUROBO]` logs, chosen X, complete source-row
coverage and full preflight status. Cold-start compilation can be slower than
warm searches. No physical robot should be used for this qualification.

## Experimental GPU-first qualification and rollback

After installing the pinned Python 3.10 environment above:

```bash
cd ~/openarmx_ws
git fetch origin
git switch feature/curobo-primary-planning
git pull --ff-only
OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 \
  reachability/benchmark_at3_curobo.py --backend both --repeat 5 --candidates 1001
OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 \
  reachability/benchmark_curobo_primary.py --backend both --waypoints 101 --repeat 5
```

The second benchmark measures whole-stroke synthetic pose proposals against
a CPU numerical IK reference and applies the same independent dense FK check
to both. It is **not** a MoveIt or robot collision/dynamics benchmark. A
reported GPU time without validated runs is not a valid trajectory speedup.

Select Automatic or NVIDIA GPU in Robot Arm Settings. In verified Robot 1
simulation, click AT2 or AT3; review `[CUROBO PRIMARY]` lines describing the
actual planner. AT3 additionally logs worker startup, reuse and ranking.
Check full preflight status, retained source rows and all three exports. Test
the same route with CPU-only settings and identical pose/speed/conveyor
settings. Compare cold and warm time separately. GPU world collision costs
require the optional reviewed Robot 1 YAML/sphere model described above;
without it the GPU engine is kinematics-only, not collision-certified.
The original MoveIt scene and sampled validation always remain active.

Use `OPENARMX_CUROBO_PRIMARY=0 OPENARMX_CUROBO=0 bash run.sh` inside
the painting application directory to exercise original planning without
switching branches. CPU-only settings also disable the worker.
For rollback, stop the application and all analysis sessions safely, preserve
local edits, and run:

```bash
cd ~/openarmx_ws
git switch feature/validated-painting-control
```

This branch is experimental until actual CUDA/MoveIt simulation is qualified
on the target workstation. Do not use it for physical robot execution based
on synthetic or mocked tests alone.

## Expanded GPU stroke search

The primary planner tests exact recorded orientation first. If not certified, it
batches the original configured tool-roll grid on CUDA (the 180-degree grid at
15-degree increments contains 24 distinct rotations). Each pose gets 16 IK
seeds, including the measured/planning start configuration. An unsuccessful
exact search can be refined with preceding/following IK configurations as seeds.
The bounded CPU hypothesis graph compares joint continuity and roll changes,
retaining complete constant-roll and adaptive-roll paths. GPU proposals never
skip waypoints; the original CPU recovery remains unchanged if none pass.
Only complete candidates enter original sampled FK, scene collision, approach,
retiming and dynamic preflight. Cartesian optimization is attempted with the
best available first-waypoint configurations after the batched search.

Look for `[CUROBO PRIMARY] GPU batched`, per-roll IK coverage/missing local rows,
continuous prefix, `CUROBO_CONSTANT_ROLL`, `CUROBO_ADAPTIVE_ROLL`, and
`Original full preflight passed`. GPU IK proposals are kinematics-only;
`GPU collision screening=False` is expected unless an approved sphere model
is supplied for Cartesian/transfer proposals. Do not infer a verified collision
model from these logs. The original MoveIt collision scene is mandatory.

The synthetic benchmark reports per-run rejection reasons and only emits
`validated_speedup` if both backends pass every measured trial. It exercises
the exact-roll batched IK path; actual flange/bore/side-surface validation in
Robot 1 simulation is necessary to qualify the expanded roll search. No
physical execution or real controller safety settings have changed.

## GPU-assisted surface alternatives and recovery

After the exact/roll graph search, eligible stationary Robot 1 strokes are
searched with batched cuRobo IK at the same recorded surface hit point, the
original per-row permitted standoff interval, and the configured spray-axis
tilt and tool-roll limits. A coarse grid is followed by targeted refinement
around missing or disconnected IK rows. Previous roll solutions and forward /
reverse neighbors seed the GPU batches. The bounded CPU graph retains complete
joint paths; GPU numerical success alone is never accepted. Each stage has a
45-second proposal-search budget checked between batches. This is not an AT2
runtime guarantee; the original recovery algorithms remain available.

The ROS-side admission recalculates actual FK and checks the original surface
hit, distance, tilt, roll, joint bounds, continuous sampled surface corridor,
live sampled collisions, approach, and original dynamic preflight. The
original coupled retiming/numerical recovery can consume the GPU-generated
geometry if strict preflight rejects the last-stage initial candidate. The
original common axial-advance fallback is also proposed through cuRobo within
its existing positive distance budget. Internal-bore frozen-pose and hole
restrictions on tilted alternatives stay in place. Known neighbor/endpoint
anchors are preserved exactly during optional GPU gap recovery; original
partition, local and endpoint recovery remain intact. The GPU hypotheses are
not exhaustive and are not an independent collision certificate.

Dedicated surface benchmark (synthetic, excludes collision, ROS and dynamics):

```bash
cd ~/openarmx_ws
OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 \\
  reachability/benchmark_curobo_surface.py --backend both --waypoints 21 --repeat 5
```

Run AT2 in verified Robot 1 simulation with the same 208-waypoint job and
settings. Compare source rows, selected poses, coating speeds, all validation
results and elapsed time against the stable branch. Search for
`[CUROBO SURFACE] stage=`, `[CUROBO STANDOFF]` and
`Original surface, collision and dynamic preflight passed`. Only the last
message confirms successful surface proposal admission. The GPU collision
model still requires actual reviewed Robot 1 geometry before qualification.


## Adaptive surface recovery (cuRobo experimental branch)

`OPENARMX_COMPUTE_BACKEND=auto` uses a bounded CPU local continuation for smooth surface corrections and small anchored gaps; broader searches, low GPU IK coverage, short continuous prefixes, abrupt geometry changes and large unanchored strokes favor cuRobo. Initial scheduling heuristics include eight unknown anchored rows, 55% IK coverage (or below 75% with prefix below 25%), adjacent hit changes over 40 mm or rotations over 30 degrees, and more than 160 unanchored rows. The CPU numerical proposal budget is 0.25–2 seconds; it does not time-limit validation. These values are dispatch heuristics, not safety tolerances or proven CPU/GPU crossover points. Every accepted path still undergoes original dense surface, joint, collision, approach and dynamic checks. Rejected candidates fall through to the other backend and original recovery hierarchy. CPU-only machines retain the original workflow; explicit GPU selection prioritizes GPU with CPU fallback. Logs identify `[COMPUTE DISPATCH]` and the attempted backend order.

Run `OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 reachability/benchmark_curobo_surface.py --backend both --waypoints 101 --repeat 5` to compare CPU reference, GPU, and hybrid (or `--backend hybrid` alone). Timings exclude ROS and controller dynamics, and missing CUDA is reported rather than treated as a GPU result. Test actual AT2/AT3 and live simulation separately before hardware use.
