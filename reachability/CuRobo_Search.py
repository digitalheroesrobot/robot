"""Numerical GPU IK hypothesis graph; proposals only, never certification."""
import math
import numpy as np


def allowed_rolls(limit,step,max_candidates):
    """Same coherent roll grid as original search, including signed boundaries."""
    limit=float(limit);step=float(step)
    if not math.isfinite(limit) or limit<0 or not math.isfinite(step) or step<=0:
        raise ValueError("Invalid configured roll range")
    limit=min(limit,180.)
    if math.ceil(limit/step)>360:raise ValueError("Roll grid too large for optional GPU search")
    positive=list(np.arange(step,limit+1e-8,step))
    if limit>0 and not any(abs(a-limit)<1e-8 for a in positive):positive.append(limit)
    angles=[];seen=set()
    for x in positive:
        for a in (float(x),-float(x)):
            key=round(a%360.,8)
            if key not in seen:angles.append(a);seen.add(key)
    angles.sort(key=lambda a:(abs(a)%45.>1e-8,abs(a)))
    return [0.]+angles[:max(0,int(max_candidates))]


def graph_paths(q,good,angles,start,jump=math.radians(15),max_paths=3,*,node_penalty=None,return_indices=False):
    """Layered shortest paths; retain distinct terminal branches.

    All candidates are full length. DP never bridges a missing layer or a
    joint discontinuity. No geometric/dynamic/collision claim is made.
    """
    q=np.asarray(q,float);good=np.asarray(good,bool);angles=np.asarray(angles,float)
    if q.ndim!=3 or q.shape[:2]!=good.shape or q.shape[2]!=7 or not len(q) or angles.shape!=good.shape:
        raise ValueError("Invalid IK graph")
    penalty=np.zeros(good.shape) if node_penalty is None else np.asarray(node_penalty,float)
    if penalty.shape!=good.shape:raise ValueError("Invalid graph penalty")
    valid=good&np.isfinite(q).all(axis=-1)&np.isfinite(angles)&np.isfinite(penalty)
    counts=valid.sum(axis=1)
    info={"rows":len(q),"ik_rows":int(np.count_nonzero(counts)),
          "ik_solutions":int(counts.sum()),"missing_rows":(np.flatnonzero(counts==0)+1).tolist(),"longest_prefix":0}
    if not counts[0]:return [],info
    idx=np.flatnonzero(valid[0]);prev=q[0,idx];prev_ang=angles[0,idx]
    cost=np.sum((prev-start)**2,axis=1)+penalty[0,idx]
    layers=[idx];parents=[];info["longest_prefix"]=1
    for row in range(1,len(q)):
        idx=np.flatnonzero(valid[row])
        if not len(idx):return [],info
        nxt=q[row,idx];an=angles[row,idx]
        # Bounded edge blocks avoid materializing a full dense graph for
        # unusual, finer user-configured roll grids.
        parents_block=[];cost_block=[]
        for begin in range(0,len(nxt),128):
            end=min(begin+128,len(nxt))
            delta=nxt[None,begin:end,:]-prev[:,None,:]
            rd=(an[None,begin:end]-prev_ang[:,None]+180.)%360.-180.
            edges=np.sum(delta**2,axis=-1)+.05*np.deg2rad(rd)**2
            trial=cost[:,None]+np.where(np.max(np.abs(delta),axis=-1)<=jump,edges,np.inf)
            parent=trial.argmin(axis=0)
            parents_block.append(parent)
            cost_block.append(trial[parent,np.arange(end-begin)])
        parent=np.concatenate(parents_block);best=np.concatenate(cost_block)+penalty[row,idx]
        reachable=np.isfinite(best)
        if not reachable.any():return [],info
        parents.append(parent[reachable]);idx=idx[reachable];layers.append(idx)
        cost=best[reachable];prev=q[row,idx];prev_ang=angles[row,idx]
        info["longest_prefix"]=row+1
    paths=[]
    for last in np.argsort(cost,kind="stable"):
        j=int(last);indices=[layers[-1][j]]
        for i in range(len(parents)-1,-1,-1):
            j=int(parents[i][j]);indices.append(layers[i][j])
        indices=indices[::-1]
        values=q[np.arange(len(q)),indices];roll=angles[np.arange(len(q)),indices]
        if any(np.max(np.abs(values-p[0]))<1e-4 for p in paths):continue
        paths.append((values,roll,float(cost[last]),indices) if return_indices else (values,roll,float(cost[last])))
        if len(paths)>=max_paths:break
    return paths,info


def neighbor_seeds(q,good,start,reverse=False):
    """Re-seed a batched refinement from adjacent surviving hypotheses."""
    q=np.asarray(q,float);good=np.asarray(good,bool)&np.isfinite(q).all(axis=-1)
    prior=np.asarray(start,float)
    result=np.empty((len(q),7))
    for i in (range(len(q)-1,-1,-1) if reverse else range(len(q))):
        result[i]=prior
        values=q[i,good[i]]
        if len(values):prior=values[np.argmin(np.linalg.norm(values-prior,axis=1))]
    return result
