"""Feasibility-first moving-stroke proposals; not a controller certificate.

A sparse joint-space preview is evaluated before TCP densification. Exact
dense IK and the same conservative spline-bound routine are then required
at the final moving X/time. Live scene and AT2/3/4 remain authoritative.
"""
import math
import time
from collections import Counter

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.spatial.transform import Rotation

from Painting_Timing import PlanRejected, validate_bounds
from Compute_Backend import axial_gpu_seed_batch


def speed_choices(minimum, maximum):
    if not (math.isfinite(minimum) and math.isfinite(maximum) and 50<=minimum<=maximum<=300):
        raise ValueError("Dynamic preview needs approved painting speed range 50–300 mm/s")
    return tuple(sorted({float(maximum),float(minimum),max(minimum,maximum*.75),
                         max(minimum,maximum*.5)},reverse=True))


def dynamic_bounds(model, times, joints, velocity, acceleration):
    """Bound this candidate's natural-cubic interpolation, not controller motion."""
    try:
        t=np.asarray(times,float); q=np.asarray(joints,float)
        if (t.ndim!=1 or len(t)<2 or q.shape!=(len(t),len(model.center)) or
                not np.isfinite(t).all() or not np.isfinite(q).all() or np.any(np.diff(t)<=1e-9)):
            return False,"Invalid joint/time samples"
        spline=BPoly.from_power_basis(CubicSpline(t-t[0],q,axis=0,bc_type="natural"))
        validate_bounds(spline,model.lower,model.upper,velocity,acceleration,
                        subdivide_derivatives=True)
        return True,"Bounded position, velocity and acceleration spline"
    except (PlanRejected,ValueError) as exc:
        return False,str(exc)


class DynamicFeasibility:
    def __init__(self,model,product,robot,conveyor,minimum,maximum,velocity_scale,
                 acceleration_scale,backend,workspace,window,cancel,progress,budget=25.):
        self.model=model; self.product=product; self.inverse=np.linalg.inv(robot)
        self.conveyor=conveyor; self.speeds=speed_choices(minimum,maximum)
        self.backend=backend; self.workspace=workspace; self.window=window
        self.cancel=cancel; self.progress=progress
        self.deadline=time.monotonic()+budget
        self.stats=Counter()
        self.zone=None; self.feedback=None
        self.velocity=np.asarray(getattr(model,"motion_velocity",[]),float)*velocity_scale
        self.acceleration=np.asarray(getattr(model,"motion_acceleration",[]),float)*acceleration_scale
        for values,scale in ((self.velocity,velocity_scale),(self.acceleration,acceleration_scale)):
            if (values.shape!=model.center.shape or not np.isfinite(values).all() or np.any(values<=0)
                    or not 0<scale<=1):
                raise ValueError("Verified live Robot 1 motion limits and scales required")

    def bounds(self,times,joints):
        return dynamic_bounds(self.model,times,joints,self.velocity,self.acceleration)

    def _targets(self,local,quat,start,offsets):
        world=local@self.product[:3,:3].T/1000.+self.product[:3,3]
        world[:,0]+=self.conveyor*(start+offsets)/1000.
        xyz=world@self.inverse[:3,:3].T+self.inverse[:3,3]
        rot=self.inverse[:3,:3]@self.product[:3,:3]@Rotation.from_quat(quat).as_matrix()
        return xyz,rot

    def _solve(self,xyz,rot,deadline):
        model=self.model
        hints=self.workspace.seeds(xyz,rot[:,:,2]) if self.workspace is not None else [()]*len(xyz)
        if self.feedback is not None:
            hints=[list(a)+list(b) for a,b in zip(self.feedback.seeds(xyz,rot[:,:,2]),hints)]
        gpu=[]
        if getattr(self.backend,"cp",None) is not None and time.monotonic()<deadline:
            seeds=np.array([a[0] if len(a) else model.center for a in hints])
            gpu=axial_gpu_seed_batch(model,xyz,rot,seeds,self.backend,self.cancel)
        out=[]
        for i,(p,r) in enumerate(zip(xyz,rot)):
            self.cancel()
            if time.monotonic()>=deadline: return None
            seed=out[-1] if out else model.center
            alternatives=[seed]
            if len(gpu)==len(xyz): alternatives.append(gpu[i])
            alternatives.extend(hints[i][:2])
            if not out: alternatives.extend(list(model.seeds(seed,4)))
            found=None
            for hint in alternatives:
                self.cancel()
                if time.monotonic()>=deadline: return None
                result=model.solve(p,r,hint)
                if result is None: continue
                q=np.asarray(result[0],float)
                if q.shape!=model.center.shape or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper):
                    continue
                actual,orientation,*_=model.fk(q)
                if np.linalg.norm(actual-p)<=1e-5 and np.linalg.norm(orientation[:,2]-r[:,2])<=1e-4:
                    found=q; break
            if found is None: return None
            out.append(found)
        return np.array(out)

    def select(self,history):
        """A successful sparse trajectory is only a proposal at one exact X."""
        self.cancel()
        if time.monotonic()>=self.deadline:
            self.stats["budget_deferred"]+=1; return None
        local=np.array([p["nozzle"] for p in history]); quat=np.array([p["quat"] for p in history])
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(local,axis=0),axis=1))]
        if np.any(np.diff(distance)<=1e-8): return None
        deadline=min(self.deadline,time.monotonic()+2.)
        best=None; successes=0
        for speed in self.speeds:
            offsets=distance/speed
            first,last=self.window(local,quat,offsets)
            if first>last: continue
            starts=list(dict.fromkeys(float(first+(last-first)*f) for f in (.5,0.,1.,.25,.75)))
            if self.workspace is not None:
                ranked,_=self.workspace.rank_starts(local,quat,offsets,starts,self.product,
                    np.linalg.inv(self.inverse),self.conveyor)
                starts=ranked
            if self.zone is not None:
                ranked=self.zone.rank(first,last,starts,offsets)
                starts=list(dict.fromkeys(ranked[:3]+starts))
            for start in starts:
                self.cancel()
                if time.monotonic()>=deadline:
                    self.stats["budget_deferred"]+=1; return best
                self.stats["sparse_placements_tested"]+=1
                xyz,rot=self._targets(local,quat,float(start),offsets)
                joints=self._solve(xyz,rot,deadline)
                if joints is None:
                    self.stats["sparse_ik_rejected"]+=1; continue
                ok,_=self.bounds(offsets,joints)
                if ok:
                    self.stats["sparse_placements_passed"]+=1
                    candidate=dict(speed_mm_s=speed,start_s=float(start),controls=local,joints=joints)
                    if self.zone is None: return candidate
                    from core.painting_zone import joint_quality
                    candidate["quality"]=joint_quality(self.model,offsets,joints,self.velocity,
                        self.acceleration,speed,self.speeds[0])["score"]
                    if best is None or candidate["quality"]>best["quality"]: best=candidate
                    successes+=1
                    if successes>=3: return best
                    break
                self.stats["sparse_dynamic_rejected"]+=1
        return best
