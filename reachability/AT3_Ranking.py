"""Bounded CPU/CUDA numerical ordering for AT3; never a feasibility filter."""
import time
import numpy as np
from Compute_Backend import _batch_fk


def probe_indices(n, failed, limit=8):
    # Reserve room for the entire stroke extent as well as failed rows.
    evenly=np.linspace(0,n-1,min(n,limit//2),dtype=int).tolist()
    failed=sorted({int(i) for i in failed if 0<=i<n})
    focus=[failed[i] for i in np.linspace(0,len(failed)-1,min(len(failed),limit//2),dtype=int)] if failed else []
    return sorted(set(evenly+focus))


def rank_positions(model, joints, positions, orientations, candidates, current, axis,
                   backend, *, failed=(), stopped=lambda:False, budget_s=5., log=lambda _:None):
    """Rank all remaining Xs by estimated axial IK fit; retain every X.

    Fixed nozzle probes are only a heuristic: AT2's standoff, tilt, collision,
    branch continuity, transfers, and timing may completely change the outcome.
    Neighboring X batches use prior numerical solutions as extra seeds.
    """
    start=time.perf_counter()
    original=list(candidates)
    if not original or stopped():
        return original,dict(seconds=0.,ranked=0)
    indices=probe_indices(len(positions),failed)
    p=np.asarray(positions,dtype=float)[indices]
    a=np.asarray(orientations,dtype=float)[indices,:,2]
    axis=np.asarray(axis,dtype=float)
    joints=np.asarray(joints,dtype=float)
    if not np.isfinite(np.r_[p.ravel(),a.ravel(),axis,joints]).all():
        raise ValueError("Nonfinite AT3 rank inputs")
    scores={}
    warm=None
    warm_count=0
    # Nearby Xs together make numerical continuation seeds useful. The final
    # candidate order is determined by quality, not by the processing order.
    ordered=sorted(original)
    for begin in range(0,len(ordered),8):
        if stopped() or time.perf_counter()-start>=budget_s:
            break
        xs=ordered[begin:begin+8]
        shape=(len(xs),len(p),3)
        goal=p[None,:,:]+(np.asarray(xs)-current)[:,None,None]*axis
        goal=np.broadcast_to(goal[:,:,None,:],(*shape,3)).reshape(-1,3)
        direction=np.broadcast_to(a[None,:,None,:],(*shape,3)).reshape(-1,3)
        third=warm if warm is not None else np.broadcast_to(model.center,(len(p),7))
        if warm is None:
            third=np.broadcast_to(list(model.seeds(joints,3))[2],(len(p),7))
        else:
            warm_count+=len(xs)*len(p)
        seeds=np.stack((np.broadcast_to(joints,(len(p),7)),
                        np.broadcast_to(model.center,(len(p),7)),third),axis=1)
        seeds=np.broadcast_to(seeds,(len(xs),*seeds.shape)).reshape(-1,7).copy()
        def kernel(xp):
            lo=xp.asarray(model.lower); hi=xp.asarray(model.upper)
            q=xp.clip(xp.asarray(seeds),lo,hi)
            g=xp.asarray(goal); d=xp.asarray(direction)
            damping=1e-4*xp.eye(6,dtype=q.dtype)
            for _ in range(24):
                pos,rot,jp,ja=_batch_fk(xp,model.chain,q)
                j=xp.concatenate((jp,.25*ja),axis=1)
                err=xp.concatenate((g-pos,.25*(d-rot[:,:,2])),axis=1)
                jt=j.transpose(0,2,1)
                dq=(jt@xp.linalg.solve(j@jt+damping,err[:,:,None]))[:,:,0]
                q=xp.clip(q+xp.clip(dq,-.15,.15),lo,hi)
            pos,rot,_,_=_batch_fk(xp,model.chain,q)
            ep=xp.linalg.norm(g-pos,axis=1)
            ea=xp.linalg.norm(d-rot[:,:,2],axis=1)
            margin=xp.min(xp.minimum(q-lo,hi-q)/(hi-lo),axis=1)
            return xp.concatenate((q,ep[:,None],ea[:,None],margin[:,None]),axis=1)
        out=backend.run("AT3 X ranking",lambda:kernel(np),kernel,size=len(seeds),threshold=1,
                        check=lambda z:z.shape==(len(seeds),10) and np.isfinite(z).all())
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite AT3 rank output")
        out=out.reshape(*shape,10)
        err=out[...,7]+.25*out[...,8]
        best=err.argmin(axis=2)
        chosen=np.take_along_axis(out,best[:,:,None,None],axis=2)[:,:,0,:]
        for x,values in zip(xs,chosen):
            ep,ea,margin=values[:,7],values[:,8],values[:,9]
            quality=ep+.25*ea
            scores[x]=(-int(np.count_nonzero((ep<=.002)&(ea<=.02))),
                       float(np.max(quality)),float(np.mean(quality)),
                       -float(np.min(margin)),abs(x-current),x)
        warm=chosen[-1,:,:7].copy()
    ranked=sorted(scores,key=scores.get)
    # Budget exhaustion is not a rejection: test untouched positions too.
    ranked.extend(x for x in original if x not in scores)
    info=dict(seconds=time.perf_counter()-start,ranked=len(scores),probes=len(indices),
              warm_seeds=warm_count,backend=backend.name)
    log(f"[AT3 RANK] {info['ranked']}/{len(original)} X positions, {info['probes']} probes, "
        f"{info['backend']}, {info['seconds']:.3f}s; numerical ordering only, no X discarded.")
    return ranked,info
