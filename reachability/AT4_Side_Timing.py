"""Conveyor-aware fixed-window timing proposals for continuous side painting.

Redistribute time only; every source target and its relative spray axis stay
unchanged. After every clock change, recompute IK at the NEW conveyor X.
Proposals are not certificates. AT4 still checks the exact polynomial, all
source witnesses, the spray corridor, the speed cap and live collisions.
"""
import copy
import time
import numpy as np
from scipy.interpolate import BPoly,CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import LinearConstraint,minimize
from scipy.spatial.transform import Rotation


def clock_bounds(poses,clock,velocity,offset,corridor,cap):
    """Necessary per-knot arrival bounds and relative TCP speed floor."""
    poses=np.asarray(poses,float);clock=np.asarray(clock,float)
    velocity=np.asarray(velocity,float);offset=np.asarray(offset,float)
    if (poses.ndim!=2 or poses.shape[1]!=7 or len(poses)<2 or clock.shape!=(len(poses),)
            or not np.isfinite(poses).all() or not np.isfinite(clock).all()
            or clock[0]!=0. or np.any(np.diff(clock)<=0.)
            or velocity.shape!=(3,) or offset.shape!=(3,) or not np.isfinite(velocity).all()
            or not np.isfinite(offset).all() or not np.isfinite(cap) or not 0.<cap<=.350):
        return None
    ds=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    floor=np.maximum(ds/cap,.0001)
    duration=float(clock[-1])
    speed=float(np.linalg.norm(velocity))
    lo=np.zeros(len(clock));hi=np.full(len(clock),duration)
    if corridor is not None and speed>0:
        center,half=corridor
        if not np.isfinite([center,half]).all() or half<=0.:return None
        projected=(poses[:,:3]+offset)@(velocity/speed)
        lo=np.maximum(lo,(center-half-projected)/speed)
        hi=np.minimum(hi,(center+half-projected)/speed)
    # Keep the user's exact selected start/end. Check rather than override a
    # contradictory corridor. Numerical allowance is sub-nanosecond scale.
    if lo[0]>1e-8 or hi[0]<-1e-8 or lo[-1]>duration+1e-8 or hi[-1]<duration-1e-8:
        return None
    lo[0]=hi[0]=0.;lo[-1]=hi[-1]=duration
    for i in range(1,len(clock)):lo[i]=max(lo[i],lo[i-1]+floor[i-1])
    for i in range(len(clock)-2,-1,-1):hi[i]=min(hi[i],hi[i+1]-floor[i])
    if np.any(lo>hi+1e-10):return None
    return lo,hi,floor


def project_clock(proposed,previous,bounds,stop=lambda:None):
    """Convex interval-duration fit with exact finite corridor/time bounds.

    Independent clipping of cumulative arrival times causes short intervals
    at a corridor boundary. Fit all intervals together instead. The current
    input clock is a warm start; never accept an infeasible
    optimizer result, regardless of its success flag.
    """
    lo,hi,floor=bounds
    n=len(previous);duration=previous[-1]
    D=np.diff(np.eye(n),axis=0)
    desired=np.diff(proposed)
    weights=1/np.maximum(desired,.01)**2
    def objective(x):
        stop()
        delta=D@x-desired
        return .5*float(np.sum(weights*delta*delta)),D.T@(weights*delta)
    # scipy's SLSQP solves only a small numerical clock problem; no collision
    # or dynamic admission depends on an optimizer's status.
    result=minimize(objective,np.clip(previous,lo,hi),jac=True,method="SLSQP",
        bounds=list(zip(lo,hi)),constraints=[LinearConstraint(D,floor,np.inf)],
        options=dict(maxiter=80,ftol=1e-9))
    trial=np.asarray(result.x,float)
    if (not np.isfinite(trial).all() or np.any(trial<lo-1e-9) or np.any(trial>hi+1e-9)
            or np.any(np.diff(trial)<floor-1e-9)):
        return None
    trial[0]=0.;trial[-1]=duration
    return trial


def dynamic_demand(curve,limits):
    v,a,j=limits
    ratio=np.maximum(np.max(np.abs(curve.derivative(1).c)/v,axis=(0,2)),
        np.sqrt(np.max(np.abs(curve.derivative(2).c)/a,axis=(0,2))))
    if np.isfinite(j).any():
        ratio=np.maximum(ratio,np.cbrt(np.max(np.abs(curve.derivative(3).c)/j,axis=(0,2))))
    return ratio


def adaptive_clock_candidates(model,poses,clock,seed,limits,velocity,offset,cap,corridor,
                              stop,log,deadline,*,rounds=14):
    """Predict local dynamic demand, reallocate time, reproject exact IK.

    Try an interior joint-bound margin as a numerical hypothesis only. The
    original live bounds remain authoritative and are never relaxed.
    """
    if not hasattr(model,"solve") or len(clock)<4 or len(clock)>512:return
    poses=np.asarray(poses,float);clock=np.asarray(clock,float);seed=np.asarray(seed,float)
    velocity,offset=np.asarray(velocity,float),np.asarray(offset,float)
    bounds=clock_bounds(poses,clock,velocity,offset,corridor,cap)
    if bounds is None:
        log("[AT4 SIDE CLOCK] No valid arrival clock inside the selected baseline and speed cap")
        return
    lo,hi,floor=bounds
    duration=clock[-1];rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    # A bounded search can use an interior margin to avoid cubic overshoot at
    # an active joint bound. No margin is imposed on final certification.
    interior=copy.copy(model)
    margin=np.minimum(.012,(model.upper-model.lower)*.01)
    interior.lower=model.lower+margin;interior.upper=model.upper-margin
    interior.center=(interior.lower+interior.upper)/2;interior.span=interior.upper-interior.lower
    t=clock.copy();q=seed.copy();prior=None
    def check():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("side adaptive clock proposal budget")
    def project(at,guides,solver):
        points=poses[:,:3]+offset+at[:,None]*velocity
        out=[]
        for i,(p,r) in enumerate(zip(points,rotation)):
            check()
            guesses=[guides[i]]
            if i:guesses.append(out[-1]+guides[i]-guides[i-1])
            sol=None
            for guess in guesses:
                sol=solver.solve(p,r,guess)
                if sol is not None:break
            if sol is None:return None
            out.append(sol[0])
        return np.asarray(out)
    try:
        for iteration in range(rounds):
            check()
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
            ratio=dynamic_demand(curve,limits)
            demand=np.maximum(gaussian_filter1d(ratio,1.),ratio*.8)
            dt=np.diff(t)
            weights=np.maximum(dt-floor,1e-5)*np.clip(demand,.3,6.)**.8
            remaining=duration-floor.sum()
            if remaining<=0:return
            revised=floor+remaining*weights/weights.sum()
            proposed=np.r_[0.,np.cumsum(.4*dt+.6*revised)];proposed[-1]=duration
            next_t=project_clock(proposed,t,bounds,check)
            if next_t is None:return
            if prior is not None and np.max(np.abs(next_t-t))<1e-5:return
            prior=t
            next_q=project(next_t,q,interior)
            if next_q is None:next_q=project(next_t,q,model)
            if next_q is None:
                log("[AT4 SIDE CLOCK] Changed clock could not preserve every exact moving pose")
                return
            t,q=next_t,next_q
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
            score=float(np.max(dynamic_demand(curve,limits)))
            log(f"[AT4 SIDE CLOCK] trial {iteration+1}: peak dynamic hull ratio {score:.3f}; "
                f"local chord speed {np.min(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)/np.diff(t))*1000:.1f}–"
                f"{np.max(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)/np.diff(t))*1000:.1f} mm/s; "
                f"window {duration:.6f}s unchanged")
            yield t.copy(),q.copy(),score
            # Redundant-axis smoothing is a seed only; exact moving IK is
            # re-solved after it. Retain the unsmoothed candidate if it fails.
            smoothed=gaussian_filter1d(q,1.2,axis=0,mode="nearest")
            smoothed[[0,-1]]=q[[0,-1]]
            better=project(t,smoothed,interior)
            if better is not None:q=better
    except TimeoutError:
        return
