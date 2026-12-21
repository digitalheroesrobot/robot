"""Synthetic surface-tilt benchmark, independent original FK/surface admission.

Excludes ROS, collisions, physical execution and dynamic timing.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
from CuRobo_Surface_Admission import surface_context,selected_surface
from Waypoint_Alternatives import solve_replacement
from test_curobo_surface import tilted_fixture
from test_at3_curobo import Session,interpreter

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["cpu","gpu","both"],default="both")
    p.add_argument("--waypoints",type=int,default=21)
    p.add_argument("--repeat",type=int,default=5)
    args=p.parse_args()
    if not 2<=args.waypoints<=200 or args.repeat<1:p.error("invalid workload")
    desc,node,targets,_,start=tilted_fixture(args.waypoints)
    ctx=surface_context(node,targets)
    def cpu():
        seed=start;rows=[]
        for target in targets:
            result=solve_replacement(node.axial_model,target,node.alternative_constraints[target.row_index],
                                     seed,tilt_deg=ctx["tilt_deg"])
            if result is None:return [],None
            rows.append(result);seed=result[1]
        return [dict(joints=[v[1].tolist() for v in rows],distances=[v[2] for v in rows])],None
    def measure(fn):
        runs=[]
        for _ in range(args.repeat+1):
            start_t=time.perf_counter();candidates,info=fn();proposal_t=time.perf_counter()
            reasons=[];valid=False
            for c in candidates:
                try:selected_surface(node,targets,c,ctx);valid=True;break
                except ValueError as exc:reasons.append(str(exc))
            if not candidates:reasons.append("no complete graph")
            runs.append(dict(valid=valid,reasons=reasons,proposal_ms=(proposal_t-start_t)*1000,
                             total_ms=(time.perf_counter()-start_t)*1000,search=info))
        runs=runs[1:]
        return dict(valid_runs=sum(x["valid"] for x in runs),repeat=args.repeat,
                    proposal_median_ms=statistics.median(x["proposal_ms"] for x in runs),
                    proposal_and_dense_surface_median_ms=statistics.median(x["total_ms"] for x in runs),runs=runs)
    results={}
    if args.backend in ("both","cpu"):results["cpu_reference"]=measure(cpu)
    if args.backend in ("both","gpu"):
        py=interpreter(Path(__file__).parent);session=None
        if py is None:results["gpu"]={"status":"unavailable"}
        else:
            try:
                t=time.perf_counter();session=Session(py,Path(__file__).parent,
                    dict(robot_description=desc,joints=start),[],[],lambda _:None,lambda:False,allow_collision=False)
                startup=time.perf_counter()-t
                def gpu():
                    data=session.request("surface",**ctx,positions=[[t.x,t.y,t.z] for t in targets],
                        start=start.tolist(),rolls=[0.,45.,-45.,90.,-90.,180.],stage=0)
                    return data["candidates"],data["diagnostics"]
                results["gpu"]=dict(measure(gpu),startup_s=startup,device=session.ready["device"])
                c,g=results.get("cpu_reference"),results["gpu"]
                if c and c["valid_runs"]==g["valid_runs"]==args.repeat:
                    g["validated_speedup"]=c["proposal_and_dense_surface_median_ms"]/g["proposal_and_dense_surface_median_ms"]
            except (ValueError,RuntimeError,OSError,TypeError,KeyError) as exc:
                results["gpu"]={"status":"unavailable","reason":str(exc)}
            finally:
                if session:session.close()
    print(json.dumps(dict(workload="synthetic surface-preserving tilt; excludes ROS, collision and dynamics",waypoints=args.waypoints,results=results),indent=2))
if __name__=="__main__":main()
