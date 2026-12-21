# Robot 1 — parallel confirmed-X Analyse Trajectory 2

Generate Standard Waypoints, confirm each surface group's World X, and finish
the spray path. Click **Analyse Trajectory 2**. Independent groups at fixed
confirmed Xs are eligible for parallel analysis automatically.

The same original AT2 pipeline (including recovery, collisions, dense geometry,
joint limits, dynamic preflight, approach and transfer validation within the
group) runs in each isolated MoveIt worker. Each worker must launch its own
hardware-free planner in private network, IPC, mount and PID namespaces and
verify identical MoveIt parameters, robot state and collision background before
and after its full analysis. The primary scene is checked before accepting
results and restored. Results are merged in original source-group order with
the same complete-stroke gate, preserving original source constraints for AT4.
AT3's candidate search and AT4 are unchanged. Legacy AT2 routes with no
confirmed group X retain their original sequential workflow because their
cross-group transfer dependencies must not be separated.

The existing CuPy compute backend is inherited by each worker, including
its CPU fallback. MoveIt collision and motion planning services remain CPU.
Independent CuPy processes may contend for a single GPU; speedup depends on
the actual product, group complexity, system memory and startup cost.

## Settings and logs

From the painting application directory:

```bash
# Default: up to two independent workers (subject to resource checks).
OPENARMX_COMPUTE_BACKEND=auto OPENARMX_AT2_WORKERS=2 bash run.sh

# Original sequential AT2.
OPENARMX_AT2_WORKERS=0 bash run.sh

# Optional live comparison: parallel first, then sequential on identical input.
# Includes private worker startup/cleanup in the parallel wall time.
OPENARMX_COMPUTE_BACKEND=auto OPENARMX_AT2_WORKERS=2 OPENARMX_AT2_BENCHMARK=1 bash run.sh
```

The worker cap is four, with two CPU cores and approximately 2 GiB of available
memory per worker plus 2 GiB reserved for the primary runtime. Fake hardware,
single-group workloads, insufficient resources, isolation restrictions, or
nonmatching scenes fall back to the original sequential AT2; unavailable
individual jobs are retried sequentially. Confirmed-X failures remain retained
for reanalysis. No real robot or conveyor operations are requested.

Look for `[AT2 PARALLEL]`, `[AT2 WORKER n]`, `[COMPUTE]` and
`[AT2 PARALLEL TIMING]`. Each active group streams solver stages, CPU/GPU
selection, rejection reasons and timings live; verbose pose tuples are omitted
from the GUI only. Complete worker logs remain in their temporary directories
while analysis is active. With the optional benchmark switch, `[AT2 BENCHMARK]`
reports measured wall times and same-group coverage; the sequential results
are retained, and no benchmark comparison is reported if the independent
worker set could not complete. This opt-in run takes longer because it executes
both paths; leave it off in ordinary operation.

## Headless regression and benchmark

From the workspace root:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=reachability:openarmx-painting-robot:openarmx-control/scripts \
  python3 -m unittest discover -s reachability -p 'test_at2_parallel.py' -v
OPENBLAS_NUM_THREADS=1 python3 reachability/benchmark_at2_parallel.py --groups 4 --workers 2 --repeat 5
```

The headless test and benchmark use simulated planner service latency, not a
real ROS/MoveIt or GPU runtime. Use the opt-in live benchmark above to measure
your installed Robot 1 hardware-free simulation.
