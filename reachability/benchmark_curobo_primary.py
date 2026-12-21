"""Synthetic whole-stroke GPU proposal benchmark; no ROS or physical motion.

CPU solves the same exact Cartesian targets with a numerical pose IK reference,
not MoveIt. Both backends use identical independent dense FK acceptance.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from AT3_Proposal import exact_path
from test_at3_curobo import fixture,Session,interpreter


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--backend",choices=["cpu","gpu","both"],default="both")
    parser.add_argument("--waypoints",type=int,default=101)
    parser.add_argument("--repeat",type=int,default=5)
    args=parser.parse_args()
    if not 2<=args.waypoints<=2000 or args.repeat<1:parser.error("invalid workload")
    desc,model=fixture()
    start=np.array([-.2,-.5,.2,.7,.1,.1,.2])
    references=[model.fk(start+np.array([v,0,0,0,0,0,0]))[:2]
                for v in np.linspace(0,.015,args.waypoints)]
    positions,rotations=map(np.asarray,zip(*references))
    targets=[]
    for i,(p,r) in enumerate(references,1):
        x,y,z=p;qx,qy,qz,qw=Rotation.from_matrix(r).as_quat()
        targets.append(SimpleNamespace(row_index=i,x=x,y=y,z=z,qx=qx,qy=qy,qz=qz,qw=qw))
    def validate(joints):
        if joints is None:return False
        path=exact_path(model,targets,{str(i+1):q for i,q in enumerate(joints)},np.deg2rad(15))
        return path is not None and model.checked_samples(targets,path) is not None
    def cpu():
        previous=start.copy();joints=[]
        for p,r in references:
            def residual(q):
                xyz,rot,*_=model.fk(q)
                return np.r_[xyz-p,.25*Rotation.from_matrix(r.T@rot).as_rotvec()]
            result=least_squares(residual,previous,bounds=(model.lower,model.upper),
                                 max_nfev=80,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            previous=result.x;joints.append(previous)
        return joints
    def measure(fn):
        rows=[]
        for _ in range(args.repeat+1):
            t=time.perf_counter();joints=fn();proposed=time.perf_counter()
            valid=validate(joints);end=time.perf_counter()
            rows.append((1000*(proposed-t),1000*(end-t),valid))
        rows=rows[1:]
        return dict(proposal_median_ms=statistics.median(x[0] for x in rows),
                    proposal_and_dense_fk_median_ms=statistics.median(x[1] for x in rows),
                    valid_runs=sum(x[2] for x in rows),repeat=args.repeat)
    results={}
    if args.backend in ("cpu","both"):results["cpu_reference"]=measure(cpu)
    if args.backend in ("gpu","both"):
        python=interpreter(Path(__file__).parent)
        session=None
        if python is None:results["gpu"]=dict(status="unavailable")
        else:
            try:
                t=time.perf_counter()
                session=Session(python,Path(__file__).parent,dict(robot_description=desc,joints=start),
                                [],[],lambda _:None,lambda:False,allow_collision=False)
                startup=time.perf_counter()-t
                methods=[]
                def proposal():
                    result=session.request("propose",positions=positions.tolist(),orientations=rotations.tolist(),
                        start=start.tolist(),product_pose=None)
                    methods.append(result["method"]);return result["joints"]
                results["gpu"]=dict(measure(proposal),startup_s=startup,device=session.ready["device"],methods=methods[1:])
            except (OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
                results["gpu"]=dict(status="unavailable",reason=str(exc))
            finally:
                if session:session.close()
    print(json.dumps(dict(workload="synthetic whole-stroke pose proposals; excludes collision, ROS and dynamics",
                          waypoints=args.waypoints,results=results),indent=2))

if __name__=="__main__":main()
