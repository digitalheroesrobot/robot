"""Measure sequential versus parallel orchestration with simulated ROS latency.

This is not a real MoveIt, CAD, or GPU performance benchmark. Live identical
input benchmarking is available via OPENARMX_AT2_BENCHMARK=1 in the editor.
"""
import argparse
import json
import statistics
import time
from test_at2_parallel import make_jobs, FakeWorker, outcome
from core.at2_parallel import run_workers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",type=int,default=4)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--delay-ms",type=float,default=100.)
    args=p.parse_args()
    if min(args.groups,args.workers,args.repeat)<1 or args.delay_ms<=0:p.error("positive parameters required")
    jobs=make_jobs(args.groups)
    def work(worker,x,req):
        # Simulated independent planner service waits, deliberately varied.
        time.sleep(args.delay_ms/1000.*(1.+.25*(req["job_index"]%3)))
        return outcome(x,req)
    serial=[]; parallel=[]; matches=[]
    for _ in range(args.repeat):
        worker=FakeWorker(0,work)
        start=time.perf_counter()
        a={i:worker.analyse(j["confirmed_x_m"],j["request"]) for i,j in enumerate(jobs)}
        serial.append(time.perf_counter()-start)
        workers=[FakeWorker(i,work) for i in range(min(args.workers,args.groups))]
        start=time.perf_counter()
        b=run_workers(workers,jobs,lambda:False,lambda _:None)
        parallel.append(time.perf_counter()-start)
        matches.append(a==b)
    sm=statistics.median(serial); pm=statistics.median(parallel)
    print(json.dumps(dict(workload="headless simulated independent planning latency; excludes ROS startup, real IK/collision and GPU",
        groups=args.groups,workers=min(args.workers,args.groups),repeat=args.repeat,
        sequential_median_ms=round(sm*1000,3),parallel_median_ms=round(pm*1000,3),
        speedup=round(sm/pm,3),equivalent_results=sum(matches),all_equivalent=all(matches)),indent=2))
    return 0 if all(matches) else 1


if __name__=="__main__":raise SystemExit(main())
