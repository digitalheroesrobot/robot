"""Area-first zone guidance and AT2 warm starts. Never certifies execution."""
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from core.standard_waypoints import _axis

JOINT_NAMES = [f"openarmx_left_joint{i}" for i in range(1, 8)]


def plan_seeds(plan, limit=256):
    """Only consume the paint knots of an admitted in-session AT2 plan."""
    if not isinstance(plan, dict) or plan.get("robot") != "robot1" or plan.get("status") != "JOINT_GEOMETRY_ONLY" or plan.get("joint_names") != JOINT_NAMES:
        return []
    rows = []
    for section in plan.get("sections", []):
        for segment in section.get("segments", []):
            if segment.get("kind") != "paint":
                continue
            try:
                q = np.asarray(segment["positions"], float)
            except (KeyError, TypeError, ValueError):
                continue
            if q.ndim == 2 and q.shape[1] == 7 and np.isfinite(q).all() and len(q):
                rows.extend(q[np.linspace(0, len(q)-1, min(len(q), limit), dtype=int)].tolist())
    return [rows[i] for i in np.linspace(0,len(rows)-1,min(len(rows),limit),dtype=int)] if rows else []


class JointFeedback:
    def __init__(self, model, seeds):
        self.q=[]; poses=[]
        if list(getattr(model, "names", [])) != JOINT_NAMES:
            seeds=[]
        for seed in seeds:
            q=np.asarray(seed,float)
            if q.shape!=model.center.shape or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper):
                continue
            p,r,*_=model.fk(q)
            if np.isfinite(p).all() and np.isfinite(r).all():
                self.q.append(q.copy()); poses.append(np.r_[p,.2*r[:,2]])
        self.pose=np.asarray(poses)

    def seeds(self, xyz, axes):
        if not self.q: return [() for _ in xyz]
        query=np.concatenate((xyz,.2*axes),axis=1)
        dist=np.linalg.norm(query[:,None,:]-self.pose[None,:,:],axis=2)
        return [[self.q[i] for i in row[:3]] for row in np.argsort(dist,axis=1)]


def joint_quality(model, times, joints, velocity, acceleration, speed, maximum):
    """Ranking proxy only; actual spline bounds are checked separately."""
    q=np.asarray(joints,float); t=np.asarray(times,float)
    span=np.maximum(model.upper-model.lower,1e-9)
    margin=float(np.min(np.minimum(q-model.lower,model.upper-q)/span))
    v=np.diff(q,axis=0)/np.diff(t)[:,None]
    vu=float(np.max(np.abs(v)/velocity))
    a=np.diff(v,axis=0)/((np.diff(t)[1:]+np.diff(t)[:-1])/2)[:,None]
    au=float(np.max(np.abs(a)/acceleration)) if len(a) else 0.
    travel=float(np.mean(np.linalg.norm(np.diff(q,axis=0)/span,axis=1)))
    score=.35*min(1.,max(0.,margin*4))+.30/(1.+vu+au)+.20/(1.+10.*travel)+.15*speed/maximum
    return dict(score=float(score),joint_margin_fraction=margin,velocity_utilization=vu,
                acceleration_utilization=au,mean_normalized_joint_step=travel)


class PaintingZone:
    """Full-range sampled prior; zero evidence never excludes a placement."""
    def __init__(self, times, scores, report):
        self.times=np.asarray(times,float); self.scores=np.asarray(scores,float); self.report=report

    def rank(self, first, last, starts, offsets):
        grid=np.unique(np.r_[starts,first,last,self.times[(self.times>=first)&(self.times<=last)]])
        if not len(grid): return []
        end=grid+float(offsets[-1])
        values=.5*np.interp(grid,self.times,self.scores)+.5*np.interp(end,self.times,self.scores)
        return [float(grid[i]) for i in np.argsort(-values,kind="stable")]


def scan(points, ids, weights, normals, labels, target, surface, clearance, d,
         product, robot, conveyor, duration, xstep, model, workspace, feedback,
         window, cancel, progress, backend, budget=10.):
    """Area-stratified nominal poses; map scores + bounded exact IK spot checks."""
    from Compute_Backend import axial_gpu_seed_batch
    start=time.monotonic(); deadline=start+budget
    count=min(64,len(points))
    cumulative=np.cumsum(weights); total=float(cumulative[-1])
    indices=np.searchsorted(cumulative,(np.arange(count)+.5)*total/count)
    ix,counts=np.unique(indices,return_counts=True)
    local=[]; rotations=[]; mass=[]; intervals=[]
    for i,w in zip(ix,counts):
        cancel()
        p=points[i]; normal=normals[ids[i]]
        nozzle=p+d*normal; direction=-normal
        if surface.collides(nozzle,direction) or clearance.too_close(nozzle,int(labels[ids[i]]),d):
            continue
        hit=surface.first_hit(nozzle,nozzle+direction*(d+0.25))
        if hit is None or not target[hit[1]] or labels[hit[1]]!=labels[ids[i]]:
            continue
        _,_,gap=surface.closest_point(nozzle)
        if gap<d-1e-6 or not math.isfinite(gap) or not surface.visible(nozzle,np.array([p]))[0]:
            continue
        rot=_axis(normal); quat=Rotation.from_matrix(rot).as_quat()
        intervals.append(window(np.array([nozzle]),np.array([quat]),np.array([0.])))
        local.append(nozzle); rotations.append(rot); mass.append(w/count)
    n=max(2,min(101,math.ceil(duration*conveyor/xstep)+1))
    times=np.linspace(0,duration,n); heuristic=np.zeros(n); exact={}; tested={}
    if local:
        inv=np.linalg.inv(robot)
        xyz=np.asarray(local)@product[:3,:3].T/1000.+product[:3,3]
        xyz=np.broadcast_to(xyz,(n,len(local),3)).copy()
        xyz[:,:,0]+=times[:,None]*conveyor/1000.
        xyz=xyz@inv[:3,:3].T+inv[:3,3]
        rot=inv[:3,:3]@product[:3,:3]@np.asarray(rotations)
        intervals=np.asarray(intervals); mass=np.asarray(mass)
        eligible=(times[:,None]>=intervals[:,0])&(times[:,None]<=intervals[:,1])
        quality=np.ones_like(eligible,float)
        if workspace is not None:
            errors=workspace.distances(xyz,np.broadcast_to(rot[:,:,2],xyz.shape))
            quality=1./(1.+(errors/.05)**2)
        heuristic=(eligible*quality)@mass
        # Diverse high-scoring and range-wide positions; never assume untested is infeasible.
        ranks=np.argsort(-heuristic,kind="stable")
        chosen=[]
        for k in ranks:
            if heuristic[k]>0 and all(abs(int(k)-j)>=max(1,n//10) for j in chosen):
                chosen.append(int(k))
            if len(chosen)>=5: break
        chosen=list(dict.fromkeys(chosen+list(np.linspace(0,n-1,min(4,n),dtype=int))))
        for k in chosen:
            cancel()
            if time.monotonic()>=deadline: break
            valid=np.flatnonzero(eligible[k])
            # Boundary stations can have no nominal pose inside the reach
            # envelope. Keep the station in the report, but never query the
            # seed index or launch IK on an empty batch.
            if not len(valid):
                tested[k]=(0,0)
                continue
            sub=valid[np.linspace(0,len(valid)-1,min(8,len(valid)),dtype=int)]
            p=xyz[k,sub]; r=rot[sub]
            hints=feedback.seeds(p,r[:,:,2])
            if workspace is not None:
                hints=[list(a)+list(b) for a,b in zip(hints,workspace.seeds(p,r[:,:,2]))]
            gpu=[]
            if len(p) and getattr(backend,"cp",None) is not None:
                gpu=axial_gpu_seed_batch(model,p,r,np.asarray([h[0] if len(h) else model.center for h in hints]),backend,cancel)
            passed=0; checked=0; comfort=[]
            for i,(point,orientation) in enumerate(zip(p,r)):
                cancel()
                if time.monotonic()>=deadline: break
                checked+=1
                alternatives=list(hints[i])+[model.center]
                if len(gpu)==len(p): alternatives.insert(0,gpu[i])
                for seed in alternatives:
                    if time.monotonic()>=deadline: break
                    solved=model.solve(point,orientation,seed)
                    if solved is None: continue
                    q=np.asarray(solved[0],float)
                    if q.shape!=model.center.shape or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper): continue
                    actual,axis,*_=model.fk(q)
                    if np.linalg.norm(actual-point)<=1e-5 and np.linalg.norm(axis[:,2]-orientation[:,2])<=1e-4:
                        passed+=1
                        comfort.append(float(np.min(np.minimum(q-model.lower,model.upper-q)/np.maximum(model.upper-model.lower,1e-9))))
                        break
            tested[k]=(passed,checked)
            if checked:
                exact[k]=float((passed/checked)*(.8+.2*min(1.,4*np.mean(comfort)))) if passed else 0.
    scores=heuristic.copy()
    for k,rating in exact.items():
        scores[k]=heuristic[k]*(.5+.5*rating)
    best=int(np.argmax(scores)); a=b=best
    if scores[best]>0:
        while a>0 and scores[a-1]>=.8*scores[best]: a-=1
        while b+1<n and scores[b+1]>=.8*scores[best]: b+=1
    x=product[0,3]+times*conveyor/1000.
    report=dict(kind="SAMPLED_ZONE_PRIOR_NOT_COVERAGE_CERTIFICATE",x_m=x.tolist(),
                heuristic=heuristic.tolist(),score=scores.tolist(),spot_checks=[
                    dict(x_m=float(x[k]),passed=v[0],checked=v[1]) for k,v in tested.items()],
                best_x_m=float(x[best]) if scores[best]>0 else None,
                band_x_m=[float(x[a]),float(x[b])] if scores[best]>0 else None,
                representative_count=count,nominal_geometry_fraction=float(sum(mass)),
                feedback_seeds=len(feedback.q),elapsed_s=time.monotonic()-start)
    progress(f"[ZONE V2] {n} X stations; {count} area probes; {len(feedback.q)} AT2 seeds; "
             f"best X={report['best_x_m']}; band={report['band_x_m']}; {sum(v[1] for v in tested.values())} exact IK spot checks. Guidance only.")
    return PaintingZone(times,scores,report)
