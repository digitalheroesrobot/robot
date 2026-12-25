#!/usr/bin/env python3
"""Headless, reproducible planning-kernel benchmark; never connects to a robot."""
import argparse
import json
import platform
import statistics
import time

import numpy as np
from scipy.spatial.transform import Rotation

from Axial_IK import AxialIK
from Compute_Backend import ComputeBackend, candidate_fk_points, triangle_points, cone_mask, CoverageUnion


def fixture():
    model=AxialIK.__new__(AxialIK)
    model.names=[f"joint{i+1}" for i in range(7)]
    model.lower=np.full(7,-2.)
    model.upper=np.full(7,2.)
    model.center=(model.lower+model.upper)/2
    model.span=model.upper-model.lower
    axes=np.eye(3)[[2,1,0,1,0,1,2]]
    model.chain=[(np.array([.03,.01,.1]),Rotation.from_euler("x",.1*i).as_matrix(),i,a)
                 for i,a in enumerate(axes)]
    model.chain.append((np.array([.02,.01,.09]),np.eye(3),None,None))
    rng=np.random.default_rng(42)
    return model,rng


def benchmark(repeat, batches, mode):
    model,rng=fixture()
    tri=rng.random((2000,3,3))*200.
    uv=rng.random((25,2))
    uv=np.where(uv.sum(axis=1,keepdims=True)>1,1-uv,uv)
    joints=rng.uniform(model.lower,model.upper,size=(batches,7))
    cpu=ComputeBackend("cpu")
    backends=[cpu] if mode=="cpu" else [cpu,ComputeBackend(mode if mode!="both" else "gpu")]
    from scipy import sparse
    delta=rng.uniform(-100.,100.,(100000,3))
    normals=np.broadcast_to([0.,0.,-1.],delta.shape)
    matrix=sparse.random(256,4096,density=.35,random_state=42,format="csr")
    matrix.data[:]=1
    active_masks=rng.random((16,256))>.85
    unions={}
    def union(b):
        if b not in unions: unions[b]=CoverageUnion(matrix,b)
        return unions[b].covered(active_masks).astype(np.uint8)
    jobs={"spray_cone_100000":lambda b:cone_mask(delta,normals,np.array([0.,0.,1.]),.5,100.,b).astype(np.uint8),
          "world_x_coverage_union_16":union,
          "surface_quadrature_50000":lambda b:triangle_points(tri,uv,b),
          f"candidate_fk_{batches}":lambda b:candidate_fk_points(model,joints,b)}
    report={"platform":platform.platform(),"repeat":repeat,"results":{}}
    for name,fn in jobs.items():
        reference=fn(cpu)
        results=[]
        for b in backends:
            if b is not cpu and b.cp is None:
                results.append({"requested":b.requested,"status":"GPU unavailable; not benchmarked","reason":b.reason})
                continue
            before=b.gpu_calls
            cpu_before=b.cpu_calls
            fn(b) # warmup, including CUDA setup
            times=[]
            for _ in range(repeat):
                start=time.perf_counter()
                value=fn(b)
                times.append(time.perf_counter()-start)
            error=float(np.max(np.abs(value.astype(np.float64)-reference.astype(np.float64))))
            np.testing.assert_allclose(value,reference,rtol=1e-11,atol=1e-10)
            used=b.gpu_calls>before and b.cp is not None and b.cpu_calls==cpu_before
            active="GPU" if used else ("mixed/fallback" if b.gpu_calls>before else "CPU")
            results.append({"requested":b.requested,"active":active,
                "device":b.device,"reason":b.reason,"median_ms":round(statistics.median(times)*1000,3),
                "max_abs_error":error,"gpu_calls":b.gpu_calls-before})
        if len(results)==2 and results[1].get("active")=="GPU":
            results[1]["speedup"]=round(results[0]["median_ms"]/results[1]["median_ms"],3)
        report["results"][name]=results
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend",choices=("both","auto","cpu","gpu"),default="both")
    parser.add_argument("--repeat",type=int,default=5)
    parser.add_argument("--fk-samples",type=int,default=8192)
    args=parser.parse_args()
    if args.repeat<1 or args.fk_samples<128:
        parser.error("repeat must be positive, FK samples >=128")
    print(json.dumps(benchmark(args.repeat,args.fk_samples,args.backend),indent=2))
