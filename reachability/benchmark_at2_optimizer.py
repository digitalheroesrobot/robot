#!/usr/bin/env python3
"""Offline proposal-kernel benchmark; never connects to ROS or commands motion."""
import argparse
import json
import statistics
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix
from benchmark_compute_backend import fixture
from Compute_Backend import ComputeBackend, optimizer_fk_batch
from Painting_Dynamics import sparse_pose_jacobian
from Integrated_Painting import chord_chain_rule


def median(fn,repeat):
    value=fn()
    times=[]
    for _ in range(repeat):
        start=time.perf_counter()
        value=fn()
        times.append(time.perf_counter()-start)
    return value,statistics.median(times)*1000


def benchmark(repeat=5):
    model,rng=fixture()
    cpu=ComputeBackend("cpu")
    gpu=ComputeBackend("gpu")
    report={"repeat":repeat,"fk_jacobian":[]}
    for n in (128,512,2048):
        q=rng.uniform(model.lower,model.upper,(n,7))
        expected,scalar_ms=median(lambda:tuple(np.asarray(x) for x in zip(*(model.fk(z) for z in q))),repeat)
        entry={"samples":n,"original_scalar_ms":round(scalar_ms,3)}
        for b in (cpu,gpu):
            if b is gpu and gpu.cp is None:
                entry["gpu"]={"status":"unavailable","reason":gpu.reason}
                continue
            before=b.gpu_calls
            actual,ms=median(lambda:optimizer_fk_batch(model,q,b),repeat)
            for a,e in zip(actual,expected):
                np.testing.assert_allclose(a,e,rtol=0,atol=1e-12)
            entry[b.requested]={"active":("GPU" if b.gpu_calls>before and b.cp is not None else "CPU"),
                "median_ms":round(ms,3),"speedup_vs_original":round(scalar_ms/ms,3),
                "max_abs_error":max(float(np.max(np.abs(a-e))) for a,e in zip(actual,expected)),
                "gpu_batches":b.gpu_calls-before}
        report["fk_jacobian"].append(entry)
    n,count=600,120
    knots=np.r_[[0.]*4,np.linspace(0,1,count-2)[1:-1],[1.]*4]
    B=BSpline(knots,np.eye(count),3)(np.linspace(0,1,n))
    deriv=rng.normal(size=(n,7,7)); basis=csr_matrix(B)
    rows=np.repeat(np.arange(n),np.diff(basis.indptr))
    expected,old=median(lambda:csr_matrix(np.einsum('nkj,nc->nkcj',deriv,B).reshape(n*7,count*7)),repeat)
    actual,new=median(lambda:sparse_pose_jacobian(basis,rows,deriv),repeat)
    for a,e in zip((actual.indptr,actual.indices,actual.data),(expected.indptr,expected.indices,expected.data)):
        np.testing.assert_array_equal(a,e)
    report["sparse_spline_jacobian"]={"source_samples":n,"control_points":count,
        "original_dense_ms":round(old,3),"new_sparse_ms":round(new,3),
        "speedup":round(old/new,3),"identical_entries":True,
        "original_dense_intermediate_bytes":n*count*49*8,
        "new_block_intermediate_bytes":basis.nnz*49*8}
    n,m=100,2000
    derivatives=rng.normal(size=(m,n-1))
    jac=np.zeros((n-1,n,7))
    for i in range(n-1):
        jac[i,i:i+2]=rng.normal(size=(2,7))
    jac=jac.reshape(n-1,n*7)
    expected,old=median(lambda:csr_matrix(derivatives@jac),repeat)
    actual,new=median(lambda:chord_chain_rule(derivatives,jac),repeat)
    np.testing.assert_allclose(actual.toarray(),expected.toarray(),rtol=1e-14,atol=1e-14)
    report["chord_chain_rule"]={"source_knots":n,"derivative_rows":m,
        "original_dense_ms":round(old,3),"new_block_ms":round(new,3),"speedup":round(old/new,3)}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat",type=int,default=5)
    args=parser.parse_args()
    if args.repeat<1: parser.error("repeat must be positive")
    print(json.dumps(benchmark(args.repeat),indent=2))
