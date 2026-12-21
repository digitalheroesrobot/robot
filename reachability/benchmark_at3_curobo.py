"""Run identical synthetic X-ranking workloads; never benchmark physical motion."""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from AT3_Ranking import rank_positions
from Compute_Backend import ComputeBackend
from test_at3_curobo import fixture,Session,interpreter


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeat",type=int,default=5)
    parser.add_argument("--candidates",type=int,default=101)
    parser.add_argument("--backend",choices=["cpu","gpu","both"],default="both")
    args=parser.parse_args()
    if args.repeat<1 or args.candidates<2:parser.error("positive repeats and >=2 candidates required")
    description,model=fixture()
    q=np.array([-.2,-.5,.2,.7,.1,.1,.2])
    path=[model.fk(q+np.array([v,0,0,0,0,0,0]))[:2] for v in np.linspace(0,.02,16)]
    p,r=map(np.asarray,zip(*path))
    xs=list(np.linspace(-.25,.25,args.candidates))
    axis=np.array([1.,0.,0.])
    results={}
    if args.backend in ("cpu","both"):
        ts=[]
        for _ in range(args.repeat+1):
            start=time.perf_counter()
            ranked,stats=rank_positions(model,q,p,r,xs,0.,axis,ComputeBackend("cpu",log=lambda _:None),
                                       failed=[1,3,5,7],budget_s=3600.)
            assert sorted(ranked)==sorted(xs)
            ts.append(time.perf_counter()-start)
        results["cpu"]=dict(median_ms=1000*statistics.median(ts[1:]),ranked=stats["ranked"],first=ranked[0])
    if args.backend in ("gpu","both"):
        worker=interpreter(Path(__file__).parent)
        if worker is None:results["gpu"]=dict(status="unavailable: CUDA environment is not configured or CPU forced")
        else:
            session=None
            try:
                start=time.perf_counter()
                session=Session(worker,Path(__file__).parent,dict(robot_description=description,joints=q),
                                [],[],lambda _:None,lambda:False)
                startup=time.perf_counter()-start
                ts=[]
                for _ in range(args.repeat+1):
                    start=time.perf_counter()
                    ranked,stats=session.rank(p,r,xs,0.,axis,[1,3,5,7])
                    assert sorted(ranked)==sorted(xs)
                    ts.append(time.perf_counter()-start)
                results["gpu"]=dict(median_ms=1000*statistics.median(ts[1:]),startup_s=startup,
                                    device=session.ready["device"],ranked=stats["ranked"],first=ranked[0])
                if "cpu" in results:results["gpu"]["ranking_speedup"]=results["cpu"]["median_ms"]/results["gpu"]["median_ms"]
            except (RuntimeError,OSError,ValueError,TypeError,KeyError) as exc:
                results["gpu"]=dict(status="unavailable",reason=str(exc))
            finally:
                if session:session.close()
    print(json.dumps(dict(workload="synthetic ranking only; not full AT3 or proof of feasibility",
                          candidates=len(xs),repeat=args.repeat,results=results),indent=2))


if __name__=="__main__":main()
