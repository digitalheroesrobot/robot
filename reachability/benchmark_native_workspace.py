"""Benchmark V4 workspace index only; no ROS, collisions or trajectory claims."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.conveyor_native_inverse_map import load_or_build,batch_pose
from Compute_Backend import ComputeBackend
from Axial_IK import AxialIK


def model_from_args(path):
    if path:
        return AxialIK(Path(path).read_text(encoding="utf-8"),"openarmx_body_link0",
                       "openarmx_left_hand_tcp",[f"openarmx_left_joint{i}" for i in range(1,8)])
    joints=[]
    for i in range(7):
        axis=("0 0 1","0 1 0","1 0 0")[i%3]
        joints.append(f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i+1}"/>'
                      f'<origin xyz="0.1 0 0"/><axis xyz="{axis}"/><limit lower="-2" upper="2"/></joint>')
    return AxialIK("<robot>"+"".join(joints)+"</robot>","l0","l7",[f"j{i}" for i in range(7)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=("cpu","gpu","both"),default="both")
    p.add_argument("--samples",type=int,default=131072)
    p.add_argument("--urdf",help="Expanded Robot 1 URDF; absent uses synthetic chain")
    args=p.parse_args()
    m=model_from_args(args.urdf)
    rng=np.random.default_rng(8)
    q=rng.uniform(m.lower,m.upper,(256,7))
    ref=np.array([np.r_[p,r[:,2]] for p,r,*_ in map(m.fk,q)])
    result={"workload":"sampled FK and inverse seed lookup; excludes ROS, collisions, IK certification, coverage and scheduling",
            "robot":"provided URDF" if args.urdf else "synthetic 7-joint chain","samples":args.samples,"results":{}}
    for mode in ("cpu","gpu") if args.backend=="both" else (args.backend,):
        b=ComputeBackend(mode,log=lambda _:None)
        if mode=="gpu" and b.cp is None:
            result["results"][mode]={"status":"unavailable","reason":b.reason}
            continue
        with tempfile.TemporaryDirectory() as td:
            a=load_or_build(m,b,lambda:None,lambda _:None,count=args.samples,cache_dir=td)
            t=time.monotonic()
            seeds=a.seeds(ref[:,:3],ref[:,3:])
            query=time.monotonic()-t
            c=load_or_build(m,b,lambda:None,lambda _:None,count=args.samples,cache_dir=td)
            err=float(np.max(np.abs(batch_pose(m,q,b,lambda:None)-ref)))
            result["results"][mode]=dict(a.info,active_backend=b.name,device=b.device,
                cache_load_s=c.info["elapsed_s"],query_256_ms=query*1000,
                returned_seeds=sum(map(len,seeds)),max_fk_error=err)
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
