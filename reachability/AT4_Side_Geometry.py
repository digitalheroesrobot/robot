"""Adaptive intermediate guides for moving side AT4 (proposal only).

The original source TCPs, spray axes, surface witnesses, source identities
and overall conveyor window never change. Between sources the existing
validator measures geometry against *projected* progress along each edge,
not wall-clock interpolation. Insert guides only where that geometry needs
repair, then re-time and re-solve IK at the new conveyor position. The usual
dense AT4 validator is the sole admission gate.
"""
import copy
import time
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, LinearConstraint, minimize
from scipy.spatial.transform import Rotation, Slerp
from AT4_Side_Timing import clock_bounds, project_clock, dynamic_demand
from Waypoint_Alternatives import axial_roll_deg
from Painting_Timing import PlanRejected


def surface_guide_pose(p0,p1,h0,h1,d0,d1,r0,r1,alpha):
    """Aim at the interpolated surface while remaining on the same phase.

    Construct a unit spray axis whose projection on the TCP edge makes
    projected progress exactly alpha. Prefer small axis change and TCP
    offset. Return None if there is no suitable numerical guide; never
    change the source point/distance or widen the original corridor.
    """
    edge=np.asarray(p1)-p0
    length=np.linalg.norm(edge)
    if length<1e-8 or not 0.<alpha<1.:return None
    e=edge/length
    p=p0+alpha*edge
    hit=(1-alpha)*h0+alpha*h1
    distance=(1-alpha)*d0+alpha*d1
    if distance<=0:return None
    base=(r0*Rotation.from_rotvec(alpha*(r0.inv()*r1).as_rotvec())).as_matrix()
    axis0=base[:,2];ideal=(hit-p)/distance
    k=float(ideal@e)
    if abs(k)>1.+1e-10:return None
    k=float(np.clip(k,-1,1))
    rp=axis0-(axis0@e)*e
    gp=ideal-(ideal@e)*e
    if min(np.linalg.norm(rp),np.linalg.norm(gp))<1e-9:return None
    radius=np.sqrt(max(0.,1-k*k))
    a_ref=k*e+radius*rp/np.linalg.norm(rp)
    a_ideal=k*e+radius*gp/np.linalg.norm(gp)
    def angle(a):return np.arccos(np.clip(axis0@a,-1.,1.))
    axis=a_ideal
    desired=np.deg2rad(.30)
    if angle(axis)>desired:
        def blend(x):
            v=(1-x)*a_ref+x*a_ideal
            v=v-(v@e)*e
            return k*e+radius*v/np.linalg.norm(v)
        if angle(a_ref)<desired:
            axis=blend(brentq(lambda x:angle(blend(x))-desired,0.,1.))
        else:
            axis=a_ref
    pp=hit-distance*axis
    # Proposal margins only. Actual AT4 Cartesian/tilt/aim tests are unchanged.
    if np.linalg.norm(pp-p)>.0005 or angle(axis)>np.deg2rad(.5):
        return None
    cross=np.cross(axis0,axis);norm=np.linalg.norm(cross)
    r=Rotation.from_rotvec(cross*np.arctan2(norm,axis0@axis)/max(norm,1e-15)).as_matrix()@base
    return np.r_[pp,Rotation.from_matrix(r).as_quat()]


def balanced_surface_guide(p0,p1,h0,h1,d0,d1,r0,r1,alpha):
    """Side-only proposal: distribute the finite corridor/aim error budget.

    At a major standoff change, insisting on *zero* aim error can require
    more than the allowed angular or positional deviation. Minimize the
    largest normalized residual jointly, without changing any acceptance
    tolerance or any original source witness.
    """
    exact=surface_guide_pose(p0,p1,h0,h1,d0,d1,r0,r1,alpha)
    edge=np.asarray(p1)-p0
    length=np.linalg.norm(edge)
    if length<1e-8 or not 0.<alpha<1.:return None
    e=edge/length
    p=p0+alpha*edge
    hit=(1-alpha)*h0+alpha*h1
    distance=(1-alpha)*d0+alpha*d1
    if distance<=0:return None
    base=(r0*Rotation.from_rotvec(alpha*(r0.inv()*r1).as_rotvec())).as_matrix()
    axis0=base[:,2]
    pos_tol=.0005;angle_tol=np.deg2rad(.5);aim_tol=.0001
    if exact is not None:
        angle=np.linalg.norm(np.cross(axis0,Rotation.from_quat(exact[3:]).as_matrix()[:,2]))
        if max(np.linalg.norm(exact[:3]-p)/pos_tol,angle/np.sin(angle_tol))<.75:
            return exact
    # Parameterize a unit direction in the reference axis tangent plane.
    # For any proposed axis, the best TCP displacement is the projection
    # onto the edge-normal disk, so spatial progress stays exactly alpha.
    def evaluate(x):
        xy=x[:2]*np.sin(angle_tol)
        axis=base@np.r_[xy,np.sqrt(max(0.,1.-xy@xy))]
        difference=hit-p-distance*axis
        perpendicular=difference-e*(difference@e)
        dp=perpendicular*min(1.,pos_tol*x[2]/max(np.linalg.norm(perpendicular),1e-15))
        return axis,dp,np.array([np.linalg.norm(difference-dp)/aim_tol,
                                 np.arcsin(min(1.,np.linalg.norm(xy)))/angle_tol])
    initial=np.r_[0.,0.,max(1.,np.linalg.norm(hit-p-distance*axis0)/aim_tol)]
    if exact is not None:
        aa=Rotation.from_quat(exact[3:]).as_matrix()[:,2]
        initial=np.r_[(base.T@aa)[:2]/np.sin(angle_tol),1.]
    initial[2]=min(initial[2],50.)
    fit=minimize(lambda x:x[2],initial,method="SLSQP",
        bounds=[(-1.,1.),(-1.,1.),(0.,50.)],
        constraints=[{"type":"ineq","fun":lambda x:x[2]-evaluate(x)[2]}],
        options={"ftol":1e-10,"maxiter":80})
    if not np.isfinite(fit.x).all():return exact
    axis,dp,residual=evaluate(fit.x)
    score=max(np.linalg.norm(dp)/pos_tol,float(np.max(residual)))
    if score>=.999:return exact
    cross=np.cross(axis0,axis);norm=np.linalg.norm(cross)
    rotation=Rotation.from_rotvec(cross*np.arctan2(norm,axis0@axis)/max(norm,1e-15)).as_matrix()@base
    return np.r_[p+dp,Rotation.from_matrix(rotation).as_quat()]


def _revised(poses, model, q):
    base=Rotation.from_quat(poses[:,3:])
    roll=np.array([axial_roll_deg(r,model.fk(j)[1]) for r,j in zip(base.as_matrix(),q)])
    return base*Rotation.from_rotvec(np.column_stack((np.zeros((len(roll),2)),np.radians(roll))))


def _insertion_candidates(curve,t,u,poses,reference,hits,dist,velocity,offset,model,stop,max_count,*,dense=False,axial_roll_free=False):
    """Sample every source edge; add at most one local guide per edge."""
    xyz=poses[:,:3]
    original=np.arange(len(poses))
    anchors=np.searchsorted(u,original)
    clock=t[anchors]
    current=Rotation.from_quat(poses[:,3:]) if axial_roll_free else _revised(poses,model,curve(clock))
    candidates=[]
    worst=0.
    for i,(a,b) in enumerate(zip(clock,clock[1:])):
        stop()
        # Include multiple subinterval samples even if the edge is short.
        samples=np.linspace(a,b,13)[1:-1]
        if dense:
            local=t[(t>=a)&(t<=b)]
            middle=np.concatenate([local[:-1]+f*np.diff(local) for f in (.25,.5,.75)])
            samples=np.unique(np.r_[samples,local[1:-1],middle])
        q=curve(samples)
        fk=[model.fk(j) for j in q]
        points=np.array([x[0] for x in fk])-offset-samples[:,None]*velocity
        rotation=Rotation.from_matrix([x[1] for x in fk])
        edge=xyz[i+1]-xyz[i]
        denom=edge@edge
        if denom<1e-16:continue
        alpha=np.clip((points-xyz[i])@edge/denom,0.,1.)
        desired=Slerp([0.,1.],current[i:i+2])(alpha)
        hit=hits[i]+alpha[:,None]*(hits[i+1]-hits[i])
        d=dist[i]+alpha*(dist[i+1]-dist[i])
        if axial_roll_free:
            expected_axis=desired.as_matrix()[:,:,2]
            actual_axis=rotation.as_matrix()[:,:,2]
            angle=np.arctan2(np.linalg.norm(np.cross(expected_axis,actual_axis),axis=1),
                             np.sum(expected_axis*actual_axis,axis=1))
        else:
            angle=(desired.inv()*rotation).magnitude()
        # Same ordered geometry used by final certification, with a small
        # proposal margin. Never use the error metric itself as admission.
        err=np.maximum.reduce([
            np.linalg.norm(points-xyz[i]-alpha[:,None]*edge,axis=1)/.00045,
            angle/np.deg2rad(.45),
            np.linalg.norm(points+d[:,None]*rotation.as_matrix()[:,:,2]-hit,axis=1)/.000085])
        worst=max(worst,float(err.max()))
        for idx in np.argsort(err)[::-1]:
            if err[idx]<.9:break
            sample=samples[idx]
            j=np.searchsorted(t,sample)
            if not 0<j<len(t):continue
            lo,hi=u[j-1:j+1]
            # Keep strictly separated guide clocks and ordered source phase.
            phase=np.clip(i+alpha[idx],lo+.2*(hi-lo),hi-.2*(hi-lo))
            if (min(abs(u-phase))<.025 or min(sample-t[j-1],t[j]-sample)<.002
                    or not i<phase<i+1):
                continue
            factory=balanced_surface_guide if axial_roll_free else surface_guide_pose
            pose=factory(xyz[i],xyz[i+1],hits[i],hits[i+1],
                    dist[i],dist[i+1],reference[i],reference[i+1],phase-i)
            if pose is None:continue
            candidates.append((float(err[idx]),phase,sample,pose,q[idx]))
            break
    candidates.sort(key=lambda v:-v[0])
    return candidates[:max_count],worst


def _targeted_clock(model,t,q,bounds,limits,velocity,stop):
    """Linearized knot-acceleration repair with exact clock inequalities.

    Predict conveyor-induced IK changes locally, then solve a small bounded
    arrival-time problem. The predictor is not accepted as IK or dynamics:
    the caller re-solves every guide and certifies the actual spline.
    """
    n=len(t)
    lo,hi,floor=bounds
    qdot=[]
    for joints in q:
        stop()
        _,_,jp,ja=model.fk(joints)
        qdot.append(np.linalg.lstsq(np.vstack((jp,.25*ja)),np.r_[velocity,np.zeros(3)],rcond=1e-9)[0])
    qdot=np.asarray(qdot)
    acc=CubicSpline(t,q,axis=0)(t,2)/limits[1]
    mask=np.abs(acc.ravel())>.60
    if not mask.any():return None
    residual=acc.ravel()[mask]
    J=np.zeros((len(residual),n))
    for i in range(1,n-1):
        stop()
        eps=min(1e-5,.01*min(t[i]-t[i-1],t[i+1]-t[i]))
        tt=t.copy();qq=q.copy()
        tt[i]+=eps;qq[i]+=eps*qdot[i]
        values=CubicSpline(tt,qq,axis=0)(tt,2)/limits[1]
        J[:,i]=(values.ravel()[mask]-residual)/eps*.001
    D=np.diff(np.eye(n),axis=0)
    def objective(x):
        stop()
        a=residual+J@x
        v=np.maximum(abs(a)-.94,0.)*np.sign(a)
        return .5*(v@v+1e-6*(x@x)),J.T@v+1e-6*x
    # Scale clock differences in milliseconds to condition the solve.
    lb=np.maximum((lo-t)*1000.,-8.)
    ub=np.minimum((hi-t)*1000.,8.)
    if np.any(lb>ub+1e-8):return None
    lb=np.minimum(lb,ub)
    fit=minimize(objective,np.clip(np.zeros(n),lb,ub),method="SLSQP",jac=True,
        bounds=list(zip(lb,ub)),constraints=[LinearConstraint(D,(floor-np.diff(t))*1000.,np.inf)],
        options=dict(maxiter=70,ftol=1e-8))
    trial=t+fit.x*.001
    if (not np.isfinite(trial).all() or np.any(trial<lo-1e-9) or np.any(trial>hi+1e-9)
            or np.any(np.diff(trial)<floor-1e-9) or np.max(abs(trial-t))<1e-8):
        return None
    trial[0]=0.;trial[-1]=t[-1]
    return trial


def _correct_guide_roll(model,poses,t,u,q,full_pose_solver,stop):
    """Reduce only excess roll between witnesses, without moving the nozzle.

    Full-pose solve is a numerical proposal. It does not relax the solver's
    existing 0.5 degree orientation or collision checks.
    """
    if full_pose_solver is None:return None
    anchors=np.searchsorted(u,np.arange(len(poses)))
    ref=_revised(poses,model,q[anchors])
    result=q.copy()
    changed=0
    for i in np.flatnonzero(u!=np.floor(u)):
        stop()
        edge=int(u[i]);phase=u[i]-edge
        expected=Slerp([0.,1.],ref[edge:edge+2])(phase).as_matrix()
        p,r,*_=model.fk(q[i])
        roll=axial_roll_deg(expected,r)
        if abs(roll)<.32:continue
        delta=-np.sign(roll)*(abs(roll)-.28)
        desired=r@Rotation.from_rotvec([0.,0.,np.deg2rad(delta)]).as_matrix()
        try:
            result[i]=full_pose_solver(model,p,desired,q[i])
            changed+=1
        except PlanRejected:
            continue
    return result if changed else None


def geometry_guided_candidates(model,poses,clock,seed,limits,velocity,offset,cap,corridor,
                              surface,stop,log,deadline,*,rounds=75,full_pose_solver=None,axial_roll_free=False):
    """Alternating geometry defect correction and constrained clock proposals."""
    if surface is None or not hasattr(model,"solve") or not 4<=len(clock)<=320:
        return
    poses=np.asarray(poses,float);clock=np.asarray(clock,float);seed=np.asarray(seed,float)
    hits,dist=map(lambda a:np.asarray(a,float),surface)
    if hits.shape!=(len(poses),3) or dist.shape!=(len(poses),) or not np.isfinite(hits).all() or not np.isfinite(dist).all():
        return
    velocity,offset=np.asarray(velocity,float),np.asarray(offset,float)
    duration=clock[-1]
    t=clock.copy();q=seed.copy();guide=poses.copy();u=np.arange(len(poses),dtype=float)
    reference=Rotation.from_quat(poses[:,3:]) if axial_roll_free else _revised(poses,model,q)
    # Interior IK margin avoids active-joint cubic overshoot; never changes
    # the actual limit checks.
    interior=copy.copy(model)
    margin=np.minimum(.012,(model.upper-model.lower)*.01)
    interior.lower=model.lower+margin;interior.upper=model.upper-margin
    interior.span=interior.upper-interior.lower;interior.center=(interior.lower+interior.upper)/2
    def check():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("side geometry guide proposal budget")
    def project(clock,seeds):
        out=[]
        for i,(p,r) in enumerate(zip(guide[:,:3]+offset+clock[:,None]*velocity,
                                     Rotation.from_quat(guide[:,3:]).as_matrix())):
            check()
            guesses=[seeds[i]]
            if i:guesses.append(out[-1]+seeds[i]-seeds[i-1])
            sol=None
            for guess in guesses:
                sol=interior.solve(p,r,guess)
                if sol is None:sol=model.solve(p,r,guess)
                if sol is not None:break
            if sol is None:return None
            out.append(sol[0])
        return np.asarray(out)
    roll_repairs=0
    planning_corridor=corridor
    try:
        for iteration in range(rounds):
            check()
            bounds=clock_bounds(guide,t,velocity,offset,planning_corridor,cap)
            if bounds is None:return
            lo,hi,floor=bounds
            # A newly inserted guide is only a provisional pose, not a
            # witness. Recalculate all moving poses after a clock change.
            q=project(t,q)
            if q is None:return
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
            ratio=dynamic_demand(curve,limits)
            # Source witnesses remain exactly the original source index set.
            anchors=t[np.searchsorted(u,np.arange(len(poses)))]
            peak=float(np.max(ratio))
            log(f"[AT4 SIDE GEOMETRY] trial {iteration+1}: {len(poses)} source witnesses, "
                f"{len(t)-len(poses)} intermediate guides; dynamic hull ratio {peak:.3f}; "
                f"unchanged window {duration:.6f}s")
            if peak<=1.2:
                if peak<=1.00001:
                    yield curve,anchors.copy()
                    # A candidate can pass joint and spray geometry tests
                    # while interpolation crosses the strict baseline at a
                    # sub-knot sample. Reserve a small inward planning margin
                    # only when needed, never widen the admission corridor.
                    if planning_corridor is not None and planning_corridor==corridor:
                        speed=np.linalg.norm(velocity)
                        center,half=corridor
                        if speed>0 and half>.00008:
                            dt=np.diff(t)
                            samples=np.unique(np.concatenate([t]+[t[:-1]+f*dt for f in (.25,.5,.75)]))
                            outside=False
                            for sample in samples:
                                check()
                                point=model.fk(curve(sample))[0]
                                if abs(point@(velocity/speed)-center)>half-1e-9:
                                    outside=True
                                    break
                            if outside:
                                tight_corridor=(center,half-.00008)
                                tight=clock_bounds(guide,t,velocity,offset,tight_corridor,cap)
                                if tight is not None:
                                    proposed=_targeted_clock(model,t,q,tight,limits,velocity,check)
                                    if proposed is None:
                                        proposed=project_clock(t,t,tight,check)
                                    if proposed is not None and np.max(abs(proposed-t))>1e-8:
                                        joints=project(proposed,q)
                                        if joints is not None:
                                            score=float(np.max(dynamic_demand(
                                                BPoly.from_power_basis(CubicSpline(proposed,joints,axis=0)),limits)))
                                            if score<=1.25:
                                                t,q=proposed,joints
                                                planning_corridor=tight_corridor
                                                log("[AT4 SIDE GEOMETRY] inward baseline planning margin; original strict corridor unchanged")
                                                continue
                candidates,worst=_insertion_candidates(curve,t,u,poses,reference,hits,dist,
                                    velocity,offset,model,check,min(15,350-len(t)),axial_roll_free=axial_roll_free)
                # The coarse source-edge samples can miss narrow local
                # defects after a guide insertion. Inspect subintervals too.
                if not candidates or worst<2.:
                    dense_candidates,dense_worst=_insertion_candidates(curve,t,u,poses,reference,hits,dist,
                        velocity,offset,model,check,min(15,350-len(t)),dense=True,axial_roll_free=axial_roll_free)
                    if dense_candidates:candidates=dense_candidates
                    worst=max(worst,dense_worst)
                if not axial_roll_free and not candidates and roll_repairs<3 and worst>.95:
                    corrected=_correct_guide_roll(model,poses,t,u,q,full_pose_solver,check)
                    if corrected is not None:
                        q=corrected;roll_repairs+=1
                        log("[AT4 SIDE GEOMETRY] local axial-roll interpolation repair; original axes preserved")
                        continue
                if candidates:
                    _,phase,at,p,qnew=zip(*candidates)
                    new_u=np.r_[u,phase];order=np.argsort(new_u)
                    t=np.r_[t,at][order];q=np.vstack((q,qnew))[order]
                    guide=np.vstack((guide,p))[order];u=new_u[order]
                    log(f"[AT4 SIDE GEOMETRY] inserted {len(candidates)} ordered guides; "
                        f"worst sampled normalized geometry error {worst:.3f}")
                    continue
            # When only small acceleration peaks remain, a local
            # sensitivity fit is preferable to moving the entire window.
            if 1.00001<peak<=1.25 and len(t)>len(poses):
                proposed=_targeted_clock(model,t,q,bounds,limits,velocity,check)
                if proposed is not None:
                    for fraction in (1.,.5,.25):
                        trial=t+fraction*(proposed-t)
                        joints=project(trial,q)
                        if joints is None:continue
                        test_curve=BPoly.from_power_basis(CubicSpline(trial,joints,axis=0))
                        score=float(np.max(dynamic_demand(test_curve,limits)))
                        if score<peak-1e-5:
                            t,q=trial,joints
                            log(f"[AT4 SIDE GEOMETRY] local acceleration repair {peak:.3f} → {score:.3f}")
                            break
                    else: score=peak
                    if score<peak-1e-5:continue
            if peak<=1.00001:return
            dt=np.diff(t)
            # Retiming still respects the original corridor/time and speed
            # lower bound. Do not independently clip neighboring times.
            demand=np.maximum(gaussian_filter1d(ratio,1.),ratio*.8)
            weights=np.maximum(dt-floor,1e-5)*np.clip(demand,.5,5.)**.70
            remaining=duration-floor.sum()
            if remaining<=0:return
            revised=floor+remaining*weights/weights.sum()
            proposal=np.r_[0.,np.cumsum(.5*dt+.5*revised)];proposal[-1]=duration
            changed=project_clock(proposal,t,bounds,check)
            if changed is None or np.max(abs(changed-t))<1e-7:return
            t=changed
    except TimeoutError:
        return
