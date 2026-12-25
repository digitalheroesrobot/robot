"""Simulation-only moving-product scheduling, separate from stationary AT2/AT3."""
import csv
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BPoly, BSpline, CubicSpline, CubicHermiteSpline
from scipy.optimize import least_squares
from scipy.sparse import bsr_matrix, csr_matrix, eye, kron, vstack
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from AT4_Progress import NullProgress
from Painting_Timing import (PlanRejected,
    validate_bounds, validation_samples, validate_paint_geometry, clean_positions, _bounded_joint_path, bore_surface_distance, surface_path_points, SIDE_ADAPTIVE_PROFILE, SIDE_MAX_SPEED_M_S, EXTERIOR_ADAPTIVE_PROFILE)
from Fixed_X_Dynamics import surface_sample_validator, hole_sample_validator
from Painting_Dynamics import hole_corner_allowance
from Waypoint_Alternatives import SurfaceConstraint, AIM_TOL_M, axial_roll_deg


class Cancelled(RuntimeError):
    pass


def sample_times(plan, conveyor):
    """Never coarsen existing collision sampling; also limit product travel."""
    # Guard very long conveyor wait/transfer proposals before allocating a
    # huge dense sample list; the user can refine the work area and retry.
    if plan["duration"]*max(100.,abs(conveyor)/.001)>30000:
        raise PlanRejected("AT4 phase exceeds dense simulation sample budget")
    base=[]
    for t,_ in validation_samples(plan):
        if len(base)>=30000: raise PlanRejected("AT4 phase exceeds dense simulation sample budget")
        base.append(t)
    result = []
    for a, b in zip(base, base[1:]):
        n = max(1, math.ceil((b-a)*abs(conveyor)/.001))
        if len(result)+n>30000: raise PlanRejected("AT4 phase exceeds dense simulation sample budget")
        result.extend(np.linspace(a, b, n+1)[:-1])
    samples=np.unique(np.r_[result, base[-1], plan.get("_at4_source_times",[])])
    if len(samples)>30000: raise PlanRejected("AT4 phase exceeds dense simulation sample budget")
    return samples


def surface_check(section, source, transform, scale, nominal_mm, tilt, model, stop):
    """Reconstruct the original AT2 source constraints, not corrected targets."""
    poses = np.asarray(section["poses"], float)
    original = []
    constraints = {}
    distances = []
    holes = []
    hits = []
    for i, (r, selected) in enumerate(zip(source, poses)):
        p = transform[:3,:3] @ (np.asarray(r["nozzle_point_product"])*scale) + transform[:3,3]
        rot = transform[:3,:3] @ Rotation.from_quat(r["quaternion_product_xyzw"]).as_matrix()
        quat = Rotation.from_matrix(rot).as_quat()
        original.append(np.r_[p, quat])
        hole = bool(r.get("_hole_route") or r.get("surface_point_source")=="HOLE_INSERTION_PLANE"
                    or (r.get("face_index")==-1 and r.get("surface_point_source")!="INTERNAL_BORE_SURFACE"
                        and np.linalg.norm(np.asarray(r.get("surface_point_product"),float)-
                                           np.asarray(r["nozzle_point_product"],float))*scale<1e-8))
        holes.append(hole)
        if hole:
            continue
        hit = transform[:3,:3] @ (np.asarray(r["surface_point_product"])*scale) + transform[:3,3]
        hits.append(hit)
        offset = rot.T @ (hit-p)
        gap = float(offset[2])
        if not np.isfinite(offset).all() or gap < .05-1e-8 or np.linalg.norm(offset[:2])>AIM_TOL_M:
            raise PlanRejected("AT4 requires an original on-axis surface witness for every non-hole row")
        internal = r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
        gap_connector=r.get("surface_point_source")=="SIDE_SPRAY_ON_CONNECTOR"
        if gap_connector and (not r.get("_atx_side_gap_connector") or r.get("_atx_side_source_group") is None):
            raise PlanRejected("Invalid side spray-on gap connector provenance")
        cap = 0. if internal or gap_connector else max(0.,min(.4*nominal_mm/1000.,gap-max(.05,.6*nominal_mm/1000.)))
        lo, hi = max(.05,gap-cap),max(.05,gap)
        axis = Rotation.from_quat(selected[3:]).as_matrix()[:,2]
        d = float(np.clip((hit-selected[:3])@axis,lo,hi))
        constraints[i] = SurfaceConstraint(tuple(offset),lo,hi,r.get("surface_point_source","RECORDED"))
        distances.append(d)
    if all(holes):
        reference=np.asarray(original)
        check=hole_sample_validator(reference,hole_corner_allowance(reference))
        # Explicit manual Hole provenance only. Axial roll may change as in
        # AT2, but TCP, spray direction, source corridor and all moving
        # collision checks remain mandatory. Internal bores stay full-pose.
        check.at4_manual_hole=(not section.get("internal_bore",False) and
            not any(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in source) and
            all(r.get("_hole_route") or r.get("surface_point_source")=="HOLE_INSERTION_PLANE"
                for r in source))
        check.at4_allow_axial_roll=check.at4_manual_hole
        return check
    if any(holes) or len(constraints)!=len(poses):
        raise PlanRejected("Mixed hole/surface section is not supported by AT4")
    targets=[SimpleNamespace(row_index=i,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
             for i,p in enumerate(original)]
    node=SimpleNamespace(check_stop=stop,args=SimpleNamespace(fixed_x_max_tilt_deg=tilt,orientation_limit_deg=180.))
    check=surface_sample_validator(node,targets,constraints,model,np.asarray(distances))
    # Optimization receives the same immutable original surface witnesses
    # used by dense certification; selected TCP alone is not enough.
    check.at4_surface_fit=(np.asarray(hits),np.asarray(distances))
    # Axial roll recovery is appropriate only for exterior spray surfaces.
    # Hole insertion and internal-bore routes retain exact selected orientation.
    check.at4_allow_axial_roll=(not section.get("internal_bore",False) and
        not any(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in source))
    return check


def full_pose_ik(model, position, rotation, seed):
    """Track the exact selected TCP orientation, including axial roll."""
    seed=np.clip(seed,model.lower+1e-10,model.upper-1e-10)
    def residual(q):
        p,r,_,_=model.fk(q)
        return np.r_[p-position,.25*Rotation.from_matrix(rotation.T@r).as_rotvec(),
                     1e-6*(q-seed)]
    result=least_squares(residual,seed,bounds=(model.lower,model.upper),max_nfev=45,
                         ftol=1e-10,xtol=1e-10,gtol=1e-11)
    p,r,_,_=model.fk(result.x)
    if np.linalg.norm(p-position)>1e-5 or Rotation.from_matrix(rotation.T@r).magnitude()>1e-4:
        raise PlanRejected("Moving pose IK failed")
    return result.x


def check_bounds(spline, model, limits):
    validate_bounds(spline,model.lower,model.upper,*limits,subdivide_derivatives=True)


class RelativeModel:
    """Adapter for the unchanged ordered corridor and speed validator.

    Sample time is an extra coordinate, so the Jacobian includes the exact
    conveyor contribution and the validator measures product-relative speed.
    """
    def __init__(self, model, offset, velocity, progress=None):
        self.model,self.offset,self.velocity=model,offset,velocity
        self.progress=progress
    def fk(self, sample):
        p,r,jac,ja=self.model.fk(sample[:-1])
        if self.progress is not None: self.progress.advance()
        return p-self.offset-self.velocity*sample[-1],r,np.column_stack((jac,-self.velocity)),np.column_stack((ja,np.zeros(3)))


class RelativeSpline:
    def __init__(self,spline):
        self.spline=spline
    def __call__(self,t,order=0):
        return np.r_[self.spline(t,order),1. if order==1 else t if order==0 else 0.]


def _continuation_ik(model, position, rotation, stationary, predicted, previous, stop, ik, log, *, step_budget=None):
    """Try local AT2-derived seeds first; optional CUDA proposals never certify IK."""
    seeds=[predicted]
    if previous is not None:
        seeds.extend([previous, (predicted+previous)/2])
    seeds.append(stationary)
    tested=[]; closest=None; best_ratio=np.inf
    for seed in seeds:
        stop()
        seed=np.clip(seed,model.lower,model.upper)
        if any(np.array_equal(seed,other) for other in tested): continue
        tested.append(seed)
        try:
            candidate=ik(model,position,rotation,seed)
            if step_budget is None or previous is None:
                return candidate
            ratio=float(np.max(np.abs(candidate-previous)/step_budget))
            if ratio<=1.:
                return candidate
            if ratio<best_ratio:
                closest,best_ratio=candidate,ratio
        except PlanRejected:
            pass
    # Keep the least discontinuous feasible seed for global optimization if
    # no local branch meets the necessary velocity condition. Never certify it
    # on IK alone, and avoid expensive GPU retries for every tiny CAD interval.
    if closest is not None:
        return closest
    if ik is full_pose_ik and hasattr(model,"chain") and hasattr(model,"seeds"):
        from Compute_Backend import get_backend, axial_gpu_seeds
        backend=get_backend()
        if backend.cp is not None:
            log("[AT4 IK] GPU recovery proposals; exact CPU pose verification required")
            proposals=axial_gpu_seeds(model,position,rotation,list(model.seeds(predicted,16)),backend,stop)
            for seed in sorted(proposals,key=lambda q:np.linalg.norm(q-predicted)):
                stop()
                try:
                    return ik(model,position,rotation,seed)
                except PlanRejected:
                    pass
    raise PlanRejected("Moving pose IK failed after AT2 seed continuation")


def smooth_compensated_joints(ts,q,targets,model,stop,ik,log):
    """Fixed-time joint smoothing proposals, projected back to exact moving poses.

    Filtering is only a seed generator. Every knot is solved again at its
    unchanged compensated TCP pose; no target position, angle or time changes.
    """
    count=min(6000,max(len(ts),math.ceil(ts[-1]/max(1e-6,float(np.median(np.diff(ts)))))+1))
    uniform=np.linspace(0.,ts[-1],count)
    step=uniform[1]-uniform[0]
    grid=np.column_stack([np.interp(uniform,ts,q[:,j]) for j in range(q.shape[1])])
    for width in (.04,.10,.20,.40):
        stop()
        filtered=gaussian_filter1d(grid,width/step,axis=0,mode="nearest")
        seeds=np.column_stack([np.interp(ts,uniform,filtered[:,j]) for j in range(q.shape[1])])
        joints=[]
        try:
            for i,(p,r) in enumerate(targets):
                stop()
                previous=joints[-1] if joints else None
                joints.append(_continuation_ik(model,p,r,q[i],seeds[i],previous,stop,ik,log))
        except PlanRejected as exc:
            log(f"[AT4 SMOOTH] {width:.2f}s joint seed projection rejected: {exc}")
            continue
        log(f"[AT4 SMOOTH] {width:.2f}s joint seed projected onto fixed moving poses; validating")
        yield np.asarray(joints)


def optimize_fixed_time_spline(ts, targets, seed, model, limits, stop, log, deadline, *, source_times=None, axial=False):
    """Whole-stroke cubic B-spline recovery at immutable ATX times.

    Uniform control knots prevent tiny waypoint intervals from amplifying IK
    noise. Bounded spline coefficients plus dynamic penalties guide proposals;
    the original dense position, velocity, acceleration, jerk, TCP, surface
    and moving-scene certificates still decide acceptance.
    """
    from Compute_Backend import get_backend, optimizer_fk_batch
    ts=np.asarray(ts,float)
    seed=np.asarray(seed,float)
    if len(ts)>1500 or len(ts)<4:
        return
    backend=get_backend()
    xyz=np.asarray([p for p,_ in targets])
    rotations=np.asarray([r for _,r in targets])
    duration=ts[-1]
    # Include intermediate task-space targets to avoid fitting only the knots.
    grid=np.unique(np.r_[ts,ts if source_times is None else source_times,
                         np.linspace(0.,duration,min(1500,max(50,int(duration/.008)+1)))])
    target_p=np.column_stack([np.interp(grid,ts,xyz[:,j]) for j in range(3)])
    target_r=Slerp(ts,Rotation.from_matrix(rotations))(grid).as_matrix()
    seed_grid=np.column_stack([np.interp(grid,ts,seed[:,j]) for j in range(7)])
    counts=list(dict.fromkeys(min(130,max(4,int(np.ceil(duration/step))+3))
                              for step in (.12,.08,.055,.035,.025)))
    # Original guide times may include tightly clustered waypoints. They stay
    # in the fit and the certificate, but not in the spline breakpoints.
    anchors=np.searchsorted(grid,ts if source_times is None else source_times)
    weights=np.ones(len(grid))
    weights[anchors]=2.
    weights[[0,-1]]=5.
    prior=None
    low=model.lower+1e-8; high=model.upper-1e-8
    for stage,count in enumerate(counts):
        stop()
        if time.monotonic()>=deadline: return
        breaks=np.linspace(0.,duration,count-2)
        if prior is not None:
            # Allocate additional knots toward the remaining pose error, with
            # a uniform baseline that prevents near-zero knot intervals.
            p,r,_,_=optimizer_fk_batch(model,prior(grid),backend,stop)
            error=np.linalg.norm(p-target_p,axis=1)/.0002+np.linalg.norm((r-target_r).reshape(-1,9),axis=1)/.002
            weights=np.maximum(weights,np.clip(error,1.,5.))
            weights[[0,-1]]=max(5.,weights[0],weights[-1])
            density=1.+np.minimum(error,8.)
            integrated=np.r_[0.,np.cumsum(np.diff(grid)*(density[1:]+density[:-1])*.5)]
            if integrated[-1]>0.:
                adaptive=np.interp(np.linspace(0.,integrated[-1],len(breaks)),integrated,grid)
                breaks=.6*breaks+.4*adaptive
        knots=np.r_[[0.]*4,breaks[1:-1],[duration]*4]
        basis=BSpline(knots,np.eye(count),3)
        B=basis(grid); sparse=csr_matrix(B)
        rows=np.repeat(np.arange(len(grid)),np.diff(sparse.indptr))
        dynamic_grid=np.unique(np.r_[grid,breaks,(breaks[1:]+breaks[:-1])*.5,np.linspace(0.,duration,count*5)])
        derivatives=[]
        for order,limit,weight in zip((1,2,3),limits,(80.,150.,60.)):
            if not np.isfinite(limit).any(): continue
            D=basis(dynamic_grid,order)
            scale=np.tile(np.where(np.isfinite(limit),limit,np.inf),len(dynamic_grid))
            J=kron(csr_matrix(D),eye(7),format="csr")
            derivatives.append((D,scale,J,weight))
        initial=np.clip(np.linalg.lstsq(B,seed_grid if prior is None else prior(grid),rcond=None)[0],low,high)
        Jref=kron(sparse,eye(7),format="csr")*.03
        cache={}; best={}
        trial_deadline=min(deadline,time.monotonic()+max(5.,(deadline-time.monotonic())/max(1,len(counts)-stage)))
        def evaluate(flat):
            stop()
            if time.monotonic()>trial_deadline:
                raise TimeoutError("fixed-time spline optimization budget")
            if "x" in cache and np.array_equal(flat,cache["x"]):
                return cache["res"],cache["jac"]
            c=flat.reshape(count,7); q=B@c
            # GPU/NumPy batched FK for proposals. Full orientation Jacobian
            # includes axial roll, unlike the axial IK recovery kernel.
            p,r,jp,jr=optimizer_fk_batch(model,q,backend,stop,full_orientation=True)
            if axial:
                local=np.concatenate((jp/.00002,jr[:,[2,5,8],:]/.0004,jr/.15),axis=1)*weights[:,None,None]
                pose=np.column_stack(((p-target_p)/.00002,(r[:,:,2]-target_r[:,:,2])/.0004,(r-target_r).reshape(-1,9)/.15))*weights[:,None]
            else:
                local=np.concatenate((jp/.00005,jr/.001),axis=1)*weights[:,None,None]
                pose=np.column_stack(((p-target_p)/.00005,(r-target_r).reshape(-1,9)/.001))*weights[:,None]
            blocks=local[rows]*sparse.data[:,None,None]
            Jpose=bsr_matrix((blocks,sparse.indices,sparse.indptr),
                             shape=(len(grid)*local.shape[1],count*7)).tocsr()
            residual=[pose.ravel()]; jac=[Jpose]
            for D,scale,J,weight in derivatives:
                ratio=(D@c).ravel()/scale
                residual.append(weight*np.sign(ratio)*np.maximum(np.abs(ratio)-.92,0.))
                jac.append(J.multiply((weight*(np.abs(ratio)>.92)/scale)[:,None]))
                # Mild preference for slow-changing redundant joints.
                residual.append(.08*ratio); jac.append(J.multiply((.08/scale)[:,None]))
            residual.append(((q-seed_grid)*.03).ravel()); jac.append(Jref)
            cache.update(x=flat.copy(),res=np.concatenate(residual),jac=vstack(jac,format="csr"))
            cost=float(cache["res"]@cache["res"])
            if cost<best.get("cost",np.inf):
                best.update(x=flat.copy(),cost=cost)
            return cache["res"],cache["jac"]
        log(f"[AT4 SMOOTH] global fixed-time spline: {count} control points ({backend.name})")
        try:
            fit=least_squares(lambda z:evaluate(z)[0],initial.ravel(),jac=lambda z:evaluate(z)[1],
                bounds=(np.tile(low,count),np.tile(high,count)),max_nfev=120,
                ftol=1e-8,xtol=1e-9,gtol=1e-8)
            coeff=fit.x.reshape(count,7)
        except TimeoutError:
            if "x" not in best: continue
            coeff=best["x"].reshape(count,7)
        curve=BSpline(knots,coeff,3)
        prior=curve
        p,r,_,_=optimizer_fk_batch(model,curve(grid[anchors]),backend,stop)
        position_error=np.linalg.norm(p-target_p[anchors],axis=1)
        worst=int(np.argmax(position_error))
        angle_error=Rotation.from_matrix(target_r[anchors].transpose(0,2,1)@r).magnitude()
        log(f"[AT4 SMOOTH] source error: max {position_error[worst]*1000:.4f} mm "
            f"at waypoint {worst+1}; max orientation {np.degrees(angle_error).max():.4f} deg")
        # Preserve the exact cubic on its own regular knot intervals. All
        # original source times are separately included in dense validation.
        # Do not subdivide into nearly coincident source-time polynomial
        # intervals: cancellation in derivative coefficients can amplify noise.
        breaks=np.unique(knots)
        yield BPoly.from_power_basis(CubicHermiteSpline(breaks,curve(breaks),curve(breaks,1)))


def axial_recovery_reference(poses, source_times, spline, model):
    """Change only axial roll, never source TCP positions or spray directions."""
    revised=np.asarray(poses,float).copy()
    base=Rotation.from_quat(revised[:,3:])
    rolls=np.array([axial_roll_deg(r,model.fk(q)[1])
                    for r,q in zip(base.as_matrix(),spline(source_times))])
    revised[:,3:]=(base*Rotation.from_rotvec(
        np.column_stack((np.zeros((len(rolls),2)),np.radians(rolls))))).as_quat()
    return revised,float(np.max(np.abs(rolls)))


def hole_arc_guide(points,poses,model,duration,speed,stop,*,sample_step=.0175):
    """Smooth AT2 FK guide at the same ATX duration; not a certificate.

    One source joint knot per selected pose is required. The original source
    points and spray axes are still checked by the final AT4 validator.
    """
    from Painting_Timing import _ArcLengthJointPath
    q=clean_positions(points)
    if len(q)!=len(poses) or len(q)<4:
        return None
    fk=[]
    for row in q:
        stop()
        fk.append(model.fk(row))
    xyz=np.array([f[0] for f in fk])
    axes=Rotation.from_quat(np.asarray(poses)[:,3:]).as_matrix()[:,:,2]
    if (np.max(np.linalg.norm(xyz-np.asarray(poses)[:,:3],axis=1))>.0005
            or np.any(np.einsum("ni,ni->n",axes,np.array([f[1][:,2] for f in fk]))<np.cos(np.radians(.5)))):
        return None
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if np.any(np.diff(arc)<1e-8):
        return None
    try:
        guide=_ArcLengthJointPath(CubicSpline(arc,q,axis=0,bc_type="natural"),arc,model)
    except PlanRejected:
        return None
    length=guide.length_grid[-1]
    if abs(length/duration-speed)>speed*.05:
        return None
    source_times=guide.knots/length*duration
    source_times[0],source_times[-1]=0.,duration
    # Uniform breakpoints avoid the amplification of IK noise at nearby
    # source times. Exact original source witnesses are separately sampled.
    count=min(1000,max(41,int(round(duration/sample_step))+1))
    ts=np.linspace(0.,duration,count)
    joints=guide(ts/duration*length)
    derivatives=guide(ts/duration*length,1)*length/duration
    samples=[]
    for row,rate in zip(joints,derivatives):
        stop()
        p,r,jp,ja=model.fk(row)
        samples.append((p,r,jp@rate,ja@rate))
    return ts,source_times,joints,samples


def differential_hole_spline(ts,q,guide_samples,model,velocity,stop):
    """C2 quintic proposal with exact guide TCP/axis derivatives at knots.

    Correct the natural cubic's velocities in the five spray-relevant
    coordinates, retaining its acceleration knots. No limit is relaxed;
    the independent conservative derivative hull and dense geometry/speed
    checks must accept this polynomial.
    """
    cubic=CubicSpline(ts,q,axis=0,bc_type="natural")
    rate=cubic(ts,1)
    for i,(row,(_,_,tcp_rate,axis_rate)) in enumerate(zip(q,guide_samples)):
        stop()
        _,_,jp,ja=model.fk(row)
        J=np.vstack([jp,ja])
        desired=np.r_[tcp_rate+velocity,axis_rate]
        rate[i]+=np.linalg.pinv(J,rcond=1e-5)@(desired-J@rate[i])
    return BPoly.from_derivatives(ts,np.stack([q,rate,cubic(ts,2)],axis=1))


def moving_axial_seeds(model,targets,stationary,ts,limits,stop,log,reverse,*,diverse=False):
    """Trace complete spray-axis branches; never admit a numerical seed."""
    indices=list(range(len(ts)-1,-1,-1) if reverse else range(len(ts)))
    first=indices[0]
    p,r=targets[first]
    seen=[]
    initial=[stationary[first]]
    if diverse and callable(getattr(model,"seeds",None)):
        initial.extend(model.seeds(stationary[first],80))
    solutions=[]
    for seed in initial:
        stop()
        sol=model.solve(p,r,seed)
        if sol is None or any(np.max(np.abs(sol[0]-a))<.05 for a in seen):
            continue
        seen.append(sol[0].copy())
        solutions.append(sol[0])
    solutions.sort(key=lambda x:np.linalg.norm(x-stationary[first]))
    for start in solutions[:8]:
        q=np.empty_like(stationary); q[first]=start; previous=start
        for i in (indices if diverse else indices[1:]):
            stop()
            p,r=targets[i]
            sol=model.solve(p,r,previous)
            if sol is None:
                break
            previous=q[i]=sol[0]
        else:
            ratio=float(np.max(np.abs(np.diff(q,axis=0))/(np.diff(ts)[:,None]*limits[0])))
            log(f"[AT4 AXIAL] complete {'reverse' if reverse else 'forward'} seed; peak knot velocity ratio {ratio:.3f}")
            yield q
    if not solutions:
        log("[AT4 AXIAL] no feasible endpoint on searched axial branches")


def paint_candidate(ref, poses, check, model, limits, offset, velocity, stop, ik, log=lambda _:None, *, candidate_validator=None, progress=None):
    progress=progress if progress is not None else NullProgress()
    # AT2 solved joints and the original retimed C2 stroke are the reference.
    ts=np.asarray(ref["times"])
    # User-approved freedom of roll about the nozzle axis, exclusively for
    # the moving-side profile. TCP position and original spray direction,
    # surface witnesses, joint dynamics and live collisions remain mandatory.
    exterior_adaptive=ref.get("speed_profile")==EXTERIOR_ADAPTIVE_PROFILE
    side_roll_free=bool(ref.get("_at4_moving_side") and
        ref.get("speed_profile")==SIDE_ADAPTIVE_PROFILE and
        getattr(check,"at4_allow_axial_roll",False))
    def certify(spline, source_times=None, revised_poses=None):
        with progress.stage("Candidate joint dynamics validation"):
            check_bounds(spline,model,limits)
        if source_times is None: source_times=ref.get("_at4_ordered_source_times")
        plan=dict(ref,spline=spline,times=spline.x,positions=spline(spline.x),
                  _at4_source_times=np.unique(np.r_[ts,[] if source_times is None else source_times]))
        if source_times is not None:
            plan["_at4_ordered_source_times"]=source_times
        with progress.stage("Preparing dense painting validation samples"):
            samples=[(float(t),np.r_[spline(t),t]) for t in sample_times(plan,np.linalg.norm(velocity))]
        def source_validator(i,alpha,q,p,r):
            check(i,alpha,q[:-1],p,r)
            progress.surface_checked()
        relative=dict(plan,spline=RelativeSpline(spline))
        with progress.stage("Painting geometry / surface / speed validation",len(samples),"FK samples"):
            validate_paint_geometry(relative,RelativeModel(model,offset,velocity,progress),poses if revised_poses is None else revised_poses,samples,
                sample_validator=source_validator,maximum_speed=ref.get("maximum_speed"),
                surface_distance_m=ref.get("paint_surface_distance_m"),
                source_times=source_times,axial_roll_free=side_roll_free)
        if ref.get("_at4_moving_side") or exterior_adaptive:
            for key in ("side_source_times_s","min_cruise_speed","max_cruise_speed"):
                plan[key]=relative[key]
        if candidate_validator is not None:
            candidate_validator(plan)
        return plan
    if np.linalg.norm(velocity)==0 and np.linalg.norm(offset)<1e-12:
        return certify(ref["spline"])
    # The reference is identical across all proposed X positions. Cache
    # exact CPU FK once; moving IK and dense validation are still independent.
    stationary=ref["spline"](ts)
    if "_at4_reference_fk" not in ref:
        fk=[]
        for q in stationary:
            stop()
            fk.append(model.fk(q)[:2])
        ref["_at4_reference_fk"]=fk
    reference_fk=ref["_at4_reference_fk"]
    targets=[(p+offset+velocity*t,r) for (p,r),t in zip(reference_fk,ts)]
    errors=[]
    def constrained_recovery(seed, warp=0.):
        from AT4_Constrained_Recovery import constrained_spline_candidates, warp_clock
        deadline=time.monotonic()+(45. if warp else 90.)
        source_times=ref.get("_at4_ordered_source_times")
        fit_times,fit_targets=ts,targets
        if warp:
            fit_times=warp_clock(ts,warp)
            if source_times is not None: source_times=warp_clock(source_times,warp)
            fit_targets=[(p+offset+velocity*t,r) for (p,r),t in zip(reference_fk,fit_times)]
            log(f"[AT4 CONSTRAINED] smooth within-window source clock redistribution {warp:+.1%}; start/end unchanged")
        for spline in constrained_spline_candidates(fit_times,fit_targets,seed,model,limits,velocity,
                offset,ref["cruise_speed"],stop,log,deadline,
                source_times=source_times,surface=getattr(check,"at4_surface_fit",None),
                **({"adaptive_speed_cap":ref["side_max_speed"]} if exterior_adaptive else {})):
            try:
                return certify(spline,source_times)
            except PlanRejected as exc:
                errors.append(str(exc))
                log(f"[AT4 CONSTRAINED] candidate rejected: {exc}")
        return None
    def axial_recovery(reverse):
        # Solve the five spray-relevant constraints continuously, then fit
        # the entire stroke with bounded C2 coefficients. Only nozzle roll
        # is free; the original XYZ, axis, standoff, timing and speed remain.
        if (exterior_adaptive or ik is not full_pose_ik or not getattr(check,"at4_allow_axial_roll",False)
                or not hasattr(model,"solve") or len(ts)>1500):
            return None
        source_times=ref.get("_at4_ordered_source_times")
        if source_times is None: return None
        manual_hole=getattr(check,"at4_manual_hole",False)
        log("[AT4 AXIAL] whole-stroke nozzle roll recovery; original TCP, spray axis and timing retained")
        def validate_axial(spline):
            revised,roll=axial_recovery_reference(poses,source_times,spline,model)
            try:
                plan=certify(spline,source_times,revised)
            except PlanRejected as exc:
                errors.append(str(exc))
                log(f"[AT4 AXIAL] candidate rejected: {exc}")
                return None
            plan["_at4_revised_poses"]=revised
            log(f"[AT4 AXIAL] approved by unchanged dense checks; maximum axial roll adjustment {roll:.2f} deg")
            return plan
        deadline=time.monotonic()+120.
        for index,q in enumerate(moving_axial_seeds(model,targets,stationary,ts,limits,stop,log,reverse,
                                                  diverse=manual_hole)):
            if time.monotonic()>=deadline: break
            if manual_hole:
                for spline in (BPoly.from_power_basis(CubicSpline(ts,q,axis=0,bc_type="natural")),
                               _bounded_joint_path(ts,q)):
                    plan=validate_axial(spline)
                    if plan is not None: return plan
                from AT4_Constrained_Recovery import constrained_spline_candidates
                for spline in constrained_spline_candidates(ts,targets,q,model,limits,velocity,offset,
                        ref["cruise_speed"],stop,log,min(deadline,time.monotonic()+45.),
                        source_times=source_times,axial=True):
                    plan=validate_axial(spline)
                    if plan is not None: return plan
            if index==0 or not manual_hole:
                for spline in optimize_fixed_time_spline(ts,targets,q,model,limits,stop,log,
                        min(deadline,time.monotonic()+60.),source_times=source_times,axial=True):
                    plan=validate_axial(spline)
                    if plan is not None: return plan
        return None

    axial_attempted=set()
    if (getattr(check,"at4_manual_hole",False) and ik is full_pose_ik
            and hasattr(model,"solve") and "_at4_hole_source_joints" in ref):
        # A new successful AT2 fit can change the shape of the joint
        # reference slightly. Try several uniform grids rather than betting
        # the entire fixed-time certificate on one interpolation resolution.
        guides={}
        for reverse in (True,False):
            for sample_step in (.0175,.025,.020,.035):
                stop()
                if sample_step not in guides:
                    guides[sample_step]=hole_arc_guide(ref["_at4_hole_source_joints"],poses,model,
                        ref["duration"],ref["cruise_speed"],stop,sample_step=sample_step)
                guide=guides[sample_step]
                if guide is None:
                    break
                gt,source_times,gq,guide_samples=guide
                moving=[(p+offset+velocity*t,r) for (p,r,_,_),t in zip(guide_samples,gt)]
                log(f"[AT4 HOLE] smooth AT2 TCP arc guide, {len(gt)} knots; immutable ATX duration and speed")
                for q in moving_axial_seeds(model,moving,gq,gt,limits,stop,log,reverse,diverse=True):
                    for spline in (BPoly.from_power_basis(CubicSpline(gt,q,axis=0,bc_type="natural")),
                                   differential_hole_spline(gt,q,guide_samples,model,velocity,stop)):
                        revised,roll=axial_recovery_reference(poses,source_times,spline,model)
                        try:
                            plan=certify(spline,source_times,revised)
                        except PlanRejected as exc:
                            errors.append(str(exc))
                            log(f"[AT4 HOLE] smooth guide candidate rejected: {exc}")
                            continue
                        plan["_at4_revised_poses"]=revised
                        log(f"[AT4 HOLE] approved by unchanged dense checks; maximum axial roll adjustment {roll:.2f} deg")
                        return plan
    if getattr(check,"at4_manual_hole",False):
        for reverse in (True,False):
            axial_attempted.add(reverse)
            recovered=axial_recovery(reverse)
            if recovered is not None: return recovered
    if ref.get("_at4_moving_side"):
        # Already compensated pose seeds: do not compensate the seed again.
        # Certify each candidate with the original relative geometry and live
        # moving scene, then use the existing independent IK recovery.
        for spline in (ref["spline"],_bounded_joint_path(ts,stationary)):
            try:
                return certify(spline)
            except PlanRejected as exc:
                errors.append(str(exc))
                log(f"[AT4 MOVING SIDE] Initial seed spline rejected: {exc}")
        # The moving side clock is an adaptive profile, not a constant-speed
        # cruise. Allocate local time before attempting expensive spline fits.
        from AT4_Side_Timing import adaptive_clock_candidates
        from AT4_Side_Geometry import geometry_guided_candidates
        from AT4_Constrained_Recovery import constrained_spline_candidates
        best=[(float("inf"),ts,stationary)]
        geometry_seed=None
        geometry_warm=None
        deadline=time.monotonic()+120.
        def certify_side(spline,clock):
            try:
                # Validate against the original spray axis interpolation;
                # do not substitute the solved roll at the source witnesses.
                return certify(spline,clock)
            except PlanRejected as exc:
                errors.append(str(exc))
                log(f"[AT4 SIDE CLOCK] candidate rejected: {exc}")
                return None
        for clock,q,score in adaptive_clock_candidates(model,poses,ts,stationary,
                limits,velocity,offset,ref["side_max_speed"],ref.get("side_corridor"),
                stop,log,deadline):
            best.append((score,clock,q))
            best.sort(key=lambda entry:entry[0])
            best=best[:2]
            for spline in (BPoly.from_power_basis(CubicSpline(clock,q,axis=0)),
                           _bounded_joint_path(clock,q)):
                plan=certify_side(spline,clock)
                if plan is not None:return plan
            if score<=.98 and getattr(check,"at4_surface_fit",None) is not None:
                # Stop retiming an already dynamically viable source spline.
                # Its remaining failure is between the original witnesses.
                geometry_seed=(clock,q)
                break
        if geometry_seed is None:
            geometry_seed=best[0][1:]
        if getattr(check,"at4_allow_axial_roll",False):
            clock,q=geometry_seed
            for spline,witnesses in geometry_guided_candidates(model,poses,clock,q,limits,
                    velocity,offset,ref["side_max_speed"],ref.get("side_corridor"),
                    getattr(check,"at4_surface_fit",None),stop,log,time.monotonic()+230.,
                    axial_roll_free=side_roll_free):
                plan=certify_side(spline,witnesses)
                if plan is not None:return plan
                # Geometry proposals have already repaired intermediate
                # points; keep that work for the final constrained search.
                geometry_warm=(witnesses,spline(witnesses),spline)
        # Fit the best time allocations using a speed CAP objective rather
        # than pulling every sample back to the original mean cruise.
        fits=[(clock,q,None) for _,clock,q in best]
        if geometry_warm is not None and side_roll_free:
            fits=[geometry_warm]+fits[:1]
        for clock,q,warm in fits:
            stop()
            # Use the immutable relative source poses, not FK of a moving
            # seed. This also makes the spatial-phase objective explicit.
            fit_targets=[(p[:3]+offset+velocity*t,r) for p,r,t in
                         zip(poses,Rotation.from_quat(poses[:,3:]).as_matrix(),clock)]
            for spline in constrained_spline_candidates(clock,fit_targets,q,model,limits,
                    velocity,offset,ref["cruise_speed"],stop,log,time.monotonic()+45.,
                    source_times=clock,surface=getattr(check,"at4_surface_fit",None),
                    axial=getattr(check,"at4_allow_axial_roll",False),
                    adaptive_speed_cap=ref["side_max_speed"],
                    spatial_side=side_roll_free and getattr(check,"at4_surface_fit",None) is not None,
                    warm_start=warm):
                plan=certify_side(spline,clock)
                if plan is not None:return plan
        raise PlanRejected("Moving side adaptive search could not certify every source witness "
            "inside the selected window: "+"; ".join(dict.fromkeys(errors[-8:])))
    for reverse in (False,True):
        optimization_deadline=None
        previous=None; old=None; q=np.empty_like(stationary)
        try:
            for i in (range(len(ts)-1,-1,-1) if reverse else range(len(ts))):
                stop()
                joint=stationary[i]; p,r=targets[i]
                seed=joint if previous is None else previous+joint-old
                dt=None if previous is None else abs(ts[i]-ts[i+(1 if reverse else -1)])
                budget=None if dt is None else np.maximum(dt*limits[0],1e-8)
                previous=_continuation_ik(model,p,r,joint,seed,
                                          previous,stop,ik,log,step_budget=budget)
                q[i]=previous; old=joint
            if ref.get("speed_profile") in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE):
                # The already validated stationary guide has continuous
                # derivatives. Fit only the conveyor compensation correction.
                correction=CubicSpline(ts,q-stationary,axis=0,bc_type="natural")
                corrected=BPoly.from_derivatives(ts,np.stack([
                    ref["spline"](ts,k)+correction(ts,k) for k in range(3)],axis=1))
                try:
                    return certify(corrected)
                except PlanRejected as exc:
                    errors.append(str(exc))
            if ref.get("_at4_pose_proposal"):
                def certify_joints(joints):
                    for path in (BPoly.from_power_basis(CubicSpline(ts,joints,axis=0,bc_type="natural")),
                                 _bounded_joint_path(ts,joints)):
                        try:
                            return certify(path)
                        except PlanRejected as exc:
                            errors.append(str(exc))
                    return None
                dt=np.diff(ts)
                ratios=np.abs(np.diff(q,axis=0))/(dt[:,None]*limits[0])
                edge,joint=np.unravel_index(np.argmax(ratios),ratios.shape)
                log(f"[AT4 IK] peak knot velocity ratio={ratios[edge,joint]:.2f}; "
                    f"joint {joint+1}, edge {edge+1}, dt={dt[edge]*1000:.3f}ms")
                result=certify_joints(q)
                if result is not None: return result
                if reverse not in axial_attempted:
                    recovered=axial_recovery(reverse)
                    if recovered is not None: return recovered
                # A first-feasible local IK may switch branches, and densely
                # interpolating it creates velocity spikes. Fit a bounded
                # whole-stroke curve before retrying individual projections.
                if any(e.startswith(("Position limit","Velocity limit","Acceleration limit","Jerk limit",
                                     "Missing ordered source waypoint","Painting endpoints",
                                     "TCP corridor","TCP cruise","TCP speed","Retimed spray geometry"))
                       for e in errors):
                    # First recover using a whole-stroke constrained fit.
                    # Avoid seeding a known discontinuous local IK branch;
                    # the stationary AT2 solution is already continuous.
                    global_seed=stationary if ratios[edge,joint]>2. else q
                    recovered=constrained_recovery(global_seed)
                    if recovered is not None: return recovered
                    if optimization_deadline is None: optimization_deadline=time.monotonic()+60.
                    for spline in optimize_fixed_time_spline(ts,targets,global_seed,model,limits,stop,log,
                                                           optimization_deadline,source_times=ref.get("_at4_ordered_source_times")):
                        try:
                            return certify(spline)
                        except PlanRejected as exc:
                            errors.append(str(exc))
                            log(f"[AT4 SMOOTH] global candidate rejected: {exc}")
                # The painting parameters never change. Only redundant joint
                # configurations are smoothed and exactly reprojected.
                for candidate in smooth_compensated_joints(ts,q,targets,model,stop,ik,log):
                    result=certify_joints(candidate)
                    if result is not None: return result
                raise PlanRejected("Direct moving pose spline failed dense certification")
            # Fit the correction rather than re-fitting the original C2 path.
            correction=CubicSpline(ts,q-stationary,axis=0)
            spline=BPoly.from_derivatives(ts,np.stack([
                ref["spline"](ts,k)+correction(ts,k) for k in range(3)],axis=1))
            return certify(spline)
        except PlanRejected as exc:
            errors.append(str(exc))
            if ref.get("_at4_pose_proposal") and str(exc).startswith("Moving pose IK failed"):
                if reverse not in axial_attempted:
                    recovered=axial_recovery(reverse)
                    if recovered is not None: return recovered
                recovered=constrained_recovery(stationary)
                if recovered is not None: return recovered
                if optimization_deadline is None: optimization_deadline=time.monotonic()+60.
                for spline in optimize_fixed_time_spline(ts,targets,stationary,model,limits,stop,log,
                                                       optimization_deadline,source_times=ref.get("_at4_ordered_source_times")):
                    try:
                        return certify(spline)
                    except PlanRejected as rejected:
                        errors.append(str(rejected))
            if not reverse: log(f"[AT4 IK] Forward continuation rejected: {exc}; trying reverse")
    if ref.get("_at4_pose_proposal") and (ref.get("speed_profile") not in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE) or ref.get("_at4_moving_side")):
        # Try both small timing shifts, not a different start/end X, cruise
        # target, or duration. All exact source witnesses are still checked.
        for warp in (-.03,.03):
            recovered=constrained_recovery(stationary,warp)
            if recovered is not None: return recovered
    raise PlanRejected("Both AT2-joint continuation directions rejected: "+"; ".join(dict.fromkeys(errors)))


def transfer(model,limits,q0,v0,a0,q1,v1,a1,duration):
    if duration<=0:
        raise PlanRejected("No positive transfer time")
    spline=BPoly.from_derivatives([0.,duration],[[q0,v0,a0],[q1,v1,a1]])
    try:
        check_bounds(spline,model,limits)
    except PlanRejected as original:
        # A long single quintic amplifies nonzero spray boundary velocity
        # and acceleration into large excursions. Local C2 entry/exit
        # ramps isolate those derivatives from the rest-to-rest transfer.
        # The original duration and both boundary states stay exact.
        zeros=np.zeros_like(q0)
        fractions=(.04,.065,.10,.15,.22,.30,.40)
        for left in fractions:
            for right in fractions:
                d0,d1=duration*left,duration*right
                p0=q0+.5*d0*v0+d0*d0*a0/12.
                p1=q1-.5*d1*v1+d1*d1*a1/12.
                candidate=BPoly.from_derivatives(
                    [0.,d0,duration-d1,duration],
                    [[q0,v0,a0],[p0,zeros,zeros],[p1,zeros,zeros],[q1,v1,a1]])
                try:
                    check_bounds(candidate,model,limits)
                except PlanRejected:
                    continue
                spline=candidate
                break
            else:
                continue
            break
        else:
            raise original
    # Tighten only the conservative derivative envelopes used by the
    # existing sampler. A quintic is uniquely determined by q/v/a at both
    # ends; subdivision reproduces the same polynomial, not a new path.
    # No larger time, joint-angle or conveyor-motion sampling step is allowed.
    ts=np.r_[np.concatenate([np.linspace(a,b,max(1,math.ceil((b-a)/.1))+1)[:-1]
                             for a,b in zip(spline.x,spline.x[1:])]),spline.x[-1]]
    refined=BPoly.from_derivatives(ts,np.stack([spline(ts,k) for k in range(3)],axis=1))
    try:
        check_bounds(refined,model,limits)
        original=dict(times=spline.x,positions=spline(spline.x),spline=spline,duration=duration,paint=False)
        candidate=dict(times=refined.x,positions=refined(refined.x),spline=refined,duration=duration,paint=False)
        # Compare the same dense angular/time sample rule, without reducing
        # the conveyor-specific refinement later in sample_times.
        if len(sample_times(candidate,0.))<len(sample_times(original,0.)):
            spline=refined
    except PlanRejected:
        pass  # original certified polynomial remains available
    ts=spline.x
    return dict(times=ts,positions=spline(ts),spline=spline,duration=duration,paint=False)


def atx_timing(source, x, settings):
    """Read immutable ATX timing; never infer a missing window from AT2."""
    keys=("_atx_target_speed_mm_s","_atx_end_x_m","_atx_window_s","_atx_painting_time_s")
    if not source or not any(any(k in r for k in keys) for r in source):
        raise PlanRejected("AT4 requires an ATX ranked group with saved start X, painting speed and time; use ATX then AT2")
    try:
        values=np.asarray([[r[k] for k in keys] for r in source],float)
    except (KeyError,ValueError,TypeError) as exc:
        raise PlanRejected("ATX timing metadata incomplete; reload ATX result and regenerate ranked route") from exc
    if not len(values) or not np.isfinite(values).all() or not np.allclose(values,values[0],atol=1e-9,rtol=0):
        raise PlanRejected("Inconsistent ATX timing within group")
    speed,end,window,nominal=values[0]
    conveyor=settings["conveyor"]
    exact=all(r.get("_atx_calculated_speed") is True for r in source)
    if not (0<speed<=350 and (exact or speed>=max(20.,settings.get("atx_min_speed",.02)*1000)) and speed<=settings["paint_speed"]*1000+1e-8
            and conveyor>0 and settings["x_min"]<=x<end<=settings["x_max"]+1e-9
            and 0<nominal<=window+1e-8 and math.isclose((end-x)/conveyor,window,abs_tol=1e-7)):
        raise PlanRejected("ATX window, conveyor or speed policy changed; regenerate ranked route")
    return dict(speed=speed/1000.,end_x=end,window=window,nominal=nominal)


def moving_pose_reference(points, poses, model, duration, speed, stop, spacing=.005, surface_distance_m=None, *, side_clock=None, side_max_speed=None, side_guide=None, adaptive_profile=SIDE_ADAPTIVE_PROFILE):
    """Uncertified task-space proposal: exact selected AT2 poses with joint warm starts.

    The stationary path need not meet the new time law: only the fully
    conveyor-compensated polynomial may be admitted by paint_candidate.
    All selected poses become exact time knots; intermediate knots still
    require the unchanged moving geometry and dynamic preflight.
    """
    q=clean_positions(points)
    poses=np.asarray(poses,float)
    ds=np.linalg.norm(np.diff(surface_path_points(poses,surface_distance_m),axis=0),axis=1)
    if len(q)<2 or not np.isfinite(poses).all() or np.any(ds<1e-8) or duration<=0:
        raise PlanRejected("Degenerate selected AT2 pose path")
    length=float(ds.sum())
    effective=length/duration
    if side_clock is None and abs(effective-speed)>speed*.05+1e-10:
        raise PlanRejected(f"Selected AT2 length {length*1000:.2f} mm requires {effective*1000:.2f} mm/s "
                           f"in assigned {duration:.3f}s (ATX target {speed*1000:.2f} mm/s); "
                           "rerank or revise ATX route")
    u=np.r_[0.,np.cumsum(ds)]
    u/=u[-1]  # same accumulator at both endpoints; Slerp requires exact [0,1]
    if side_clock is not None:
        if adaptive_profile not in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE):
            raise PlanRejected("Unknown adaptive timing profile")
        clock=np.asarray(side_clock,float)
        if (surface_distance_m is not None or clock.shape!=(len(poses),) or not np.isfinite(clock).all()
                or not np.all(np.diff(clock)>0) or abs(clock[0])>1e-9 or abs(clock[-1]-duration)>1e-8
                or side_max_speed is None or not 0<side_max_speed<=SIDE_MAX_SPEED_M_S
                or np.any(ds/np.diff(clock)>side_max_speed+1e-8)):
            raise PlanRejected("Invalid adaptive side source clock or speed cap")
        if not isinstance(side_guide,dict):raise PlanRejected("Missing certified adaptive side joint guide")
        try:
            gt=np.asarray(side_guide["side_joint_times_s"],float)
            gq=np.asarray(side_guide["side_joint_positions_rad"],float)
            gv=np.asarray(side_guide["side_joint_velocities_rad_s"],float)
            ga=np.asarray(side_guide["side_joint_accelerations_rad_s2"],float)
        except (KeyError,ValueError,TypeError) as exc:
            raise PlanRejected("Malformed adaptive side joint guide") from exc
        if (gt.ndim!=1 or not 2<=len(gt)<=2048 or not np.isfinite(gt).all()
                or abs(gt[0])>1e-9 or abs(gt[-1]-duration)>1e-8 or np.any(np.diff(gt)<=0)
                or any(z.shape!=(len(gt),7) or not np.isfinite(z).all() for z in (gq,gv,ga))
                or not np.allclose(gq[[0,-1]],q[[0,-1]],atol=1e-8,rtol=0)):
            raise PlanRejected("Invalid adaptive side joint guide")
        spline=BPoly.from_derivatives(gt,np.stack([gq,gv,ga],axis=1))
        # Preserve every original certified joint and source time. Sample the
        # same exact stationary curve, rather than imposing uniform TCP speed.
        knots=np.unique(np.r_[gt,clock]);ts=np.unique(np.r_[knots,np.linspace(0.,duration,max(2,math.ceil(duration/.005)+1))])
        if len(ts)>30000:raise PlanRejected("Adaptive side moving pose proposal exceeds knot budget")
        seed=spline(ts);fk=[]
        for row in seed:
            stop();fk.append(model.fk(row)[:2])
        return dict(times=ts,positions=seed,spline=spline,duration=duration,paint=True,
            cruise_speed=speed,ramp=0.,speed_profile=adaptive_profile,side_max_speed=side_max_speed,
            _at4_reference_fk=fk,_at4_pose_proposal=True,_at4_ordered_source_times=clock)
    else:
        divisions=[max(1,math.ceil(d/spacing)) for d in ds]
        if sum(divisions)>30000: raise PlanRejected("ATX moving pose proposal exceeds knot budget")
        fractions=np.r_[np.concatenate([np.linspace(a,b,n+1)[:-1] for a,b,n in zip(u,u[1:],divisions)]),1.]
        ts=fractions*duration
        source_times=u*duration
    xyz=np.column_stack([np.interp(fractions,u,poses[:,i]) for i in range(3)])
    rotations=Slerp(u,Rotation.from_quat(poses[:,3:]))(fractions).as_matrix()
    fk=[]
    for row in q:
        stop()
        p,r,*_=model.fk(row)
        fk.append(p if surface_distance_m is None else p+surface_distance_m*r[:,2])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(fk,axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>1e-10]
    if arc[-1]<=1e-8 or keep.sum()<2: raise PlanRejected("Degenerate AT2 seed arc")
    # Preserve exact endpoints even when the timing path contains stationary knots.
    seed=CubicSpline(arc[keep]/arc[-1],q[keep],axis=0,bc_type="natural")(fractions)
    seed[0],seed[-1]=q[0],q[-1]
    spline=BPoly.from_power_basis(CubicSpline(ts,seed,axis=0,bc_type="natural"))
    ref=dict(times=ts,positions=seed,spline=spline,duration=duration,
                paint=True,cruise_speed=speed,ramp=0.,speed_profile="ATX_FIXED_CRUISE",
                _at4_reference_fk=list(zip(xyz,rotations)),_at4_pose_proposal=True,
                _at4_ordered_source_times=source_times)
    return ref


def _settings_values(settings):
    conveyor=float(settings["conveyor"])
    current=float(settings["current_x"])
    low,high=float(settings["x_min"]),float(settings["x_max"])
    axis=np.asarray(settings["axis"],float)
    if not (np.isfinite([conveyor,current,low,high]).all() and conveyor>0
            and low<high and axis.shape==(3,) and np.isfinite(axis).all()
            and np.isclose(np.linalg.norm(axis),1.)):
        raise PlanRejected("AT4 requires positive conveyor speed and a valid World X range")
    return conveyor,current,low,high,axis


def side_corridor(source, transform, x, axis):
    """Return baseline in robot-axis projection, only for strict side routes."""
    if not any("_atx_side_source_group" in r for r in source):return None
    group=source[0].get("_atx_side_source_group")
    if group is None or any(r.get("_atx_side_source_group")!=group for r in source):
        raise PlanRejected("Incomplete or mixed side surface group provenance")
    try:
        values=np.asarray([[r["_atx_side_baseline_world_x_m"],r["_atx_side_corridor_mm"]] for r in source],float)
    except (KeyError,TypeError,ValueError) as exc:
        raise PlanRejected("Side route lacks the strict baseline corridor; rerun OPTIMIZE SIDE SURFACE.") from exc
    if not np.isfinite(values).all() or not np.allclose(values,values[0],atol=1e-9,rtol=0) or not 1<=values[0,1]<=500:
        raise PlanRejected("Invalid or inconsistent side baseline corridor")
    origin=x-float(np.asarray(axis)@transform[:3,3])
    return float(values[0,0]-origin),float(values[0,1]/1000.)

def check_side_corridor(tcp, axis, corridor):
    if corridor is None:return
    projected=float(np.asarray(axis)@np.asarray(tcp))
    center,half=corridor
    if not math.isfinite(projected) or abs(projected-center)>half+1e-9:
        raise PlanRejected(f"Compensated TCP outside strict side baseline by {(abs(projected-center)-half)*1000.:.3f} mm")


def moving_side_reference(section,source,transform,x,settings,model,timing,stop):
    """Build a fresh AT4 proposal from AT2's non-executable moving IK seeds."""
    from AT2_Moving_Side import eligible,source_clock
    if not eligible(source) or section.get("source_rows")!=list(range(1,len(source)+1)):
        raise PlanRejected("Moving side AT2 source group incomplete")
    poses=np.asarray(section["poses"],float)
    clock=source_clock(poses,timing["window"],timing["speed"])
    q=np.asarray(section["moving_seed_rad"],float)
    saved=np.asarray(section["moving_source_times_s"],float)
    if (not np.isclose(timing["window"],timing["nominal"],atol=1e-8,rtol=0)
            or saved.shape!=clock.shape or not np.allclose(saved,clock,atol=1e-8,rtol=0)
            or q.shape!=(len(source),7) or not np.isfinite(q).all()
            or np.any(q<model.lower) or np.any(q>model.upper)):
        raise PlanRejected("Invalid moving side AT2 seed or clock")
    # Check every saved seed against the actual moving source pose again.
    # No trust in the previous process's IK, collision or dynamics outcome.
    axis=np.asarray(settings["axis"],float)
    rotations=Rotation.from_quat(poses[:,3:]).as_matrix()
    for t,j,p,r in zip(clock,q,poses,rotations):
        stop()
        xyz,rot,*_=model.fk(j)
        if (np.linalg.norm(xyz-p[:3]-axis*settings["conveyor"]*t)>1e-5+1e-9
                or np.linalg.norm(rot[:,2]-r[:,2])>1e-4+1e-9):
            raise PlanRejected("Moving side AT2 seed no longer matches source pose")
    spline=BPoly.from_power_basis(CubicSpline(clock,q,axis=0,bc_type="natural"))
    return dict(times=clock,positions=q,spline=spline,duration=timing["window"],paint=True,
        cruise_speed=timing["speed"],ramp=0.,speed_profile=SIDE_ADAPTIVE_PROFILE,
        side_max_speed=min(SIDE_MAX_SPEED_M_S,settings["paint_speed"]),
        _at4_reference_fk=list(zip(poses[:,:3],rotations)),_at4_pose_proposal=True,
        _at4_ordered_source_times=clock,_at4_moving_side=True)


def prepare(groups, model, limits, settings, stop, log=lambda _:None):
    """Build one timed, compensated-pose proposal per complete ATX/AT2 stroke.

    No stationary retiming, speed ladder, alternative X or stroke reordering
    inside a group. Certified side alternatives may finish early at the exact
    saved cruise, without changing the reserved window or subsequent starts. AT2 supplies geometry and warm-start joints, not a moving
    motion certificate.
    """
    _settings_values(settings)
    if not groups or not np.isfinite([settings["paint_speed"],settings["nominal_mm"],settings["scale"]]).all() or min(settings["paint_speed"],settings["nominal_mm"],settings["scale"])<=0:
        raise PlanRejected("Invalid or missing AT4 paint settings")
    if len({g["group_id"] for g in groups})!=len(groups):
        raise PlanRejected("Duplicate painting Group IDs: regenerate or assign distinct IDs; no intra-group transfer allowed")
    prepared=[]
    for g in sorted(groups,key=lambda entry:entry["selected_x_m"]):
        stop()
        job=g["validated_job"]
        sections=job["plan"]["sections"]
        if len(sections)!=1:
            raise PlanRejected(f"Group {g['group_id']}: AT4 requires one continuous spray-on AT2 section; regenerate the ATX group with checked connections.")
        source=job["source_records"]
        transform=np.asarray(job["robot_product_transform"],float)
        x=float(g["selected_x_m"])
        if not np.isclose(job["plan"]["world_x_m"],x,atol=1e-9,rtol=0):
            raise PlanRejected("Confirmed X mismatch")
        if any(int(r.get("_repeat_count",1))!=1 or not r.get("spray_on",True) for r in source):
            raise PlanRejected("AT4 does not yet support repeated or explicit spray-off source strokes")
        timing=atx_timing(source,x,settings)
        corridor=side_corridor(source,transform,x,settings["axis"])
        baseline_first=any(r.get("_atx_side_baseline_first") for r in source)
        if baseline_first:
            # The ROS subprocess is launched from reachability/, while the
            # side-only geometry contract lives in the painting application.
            import sys
            app=str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot")
            if app not in sys.path and Path(app).is_dir():sys.path.insert(0,app)
            from core.atx_side_baseline import audit_baseline_trace
            if not all(r.get("_atx_side_baseline_first") is True for r in source):
                raise PlanRejected("Mixed baseline-first provenance; regenerate side route")
            try:
                if any(not math.isclose(x,float(r["_atx_side_area_start_x_m"]),abs_tol=1e-9,rel_tol=0)
                       or not math.isclose(timing["end_x"],float(r["_atx_side_area_end_x_m"]),abs_tol=1e-9,rel_tol=0)
                       for r in source):
                    raise ValueError("Baseline-first route must use its complete selected conveyor window")
                selected=np.asarray(sections[0]["poses"],float)
                audit_baseline_trace(source,
                    (selected[:,:3]-transform[:3,3])@transform[:3,:3]*1000.,
                    Rotation.from_quat(selected[:,3:]).as_matrix()[:,:,2]@transform[:3,:3],
                    settings["scale"]*1000.)
            except (ValueError,TypeError,KeyError) as exc:
                raise PlanRejected(str(exc)) from exc
        from AT2_Moving_Side import STATUS as MOVING_SIDE_STATUS
        if job["plan"].get("status")==MOVING_SIDE_STATUS:
            if not baseline_first or corridor is None:
                raise PlanRejected("Moving side AT2 cannot be used for a non-side route")
            section=sections[0]
            if not math.isclose(section["painting_speed_mm_s"],timing["speed"]*1000.,abs_tol=1e-7):
                raise PlanRejected("Moving side AT2 speed or timing changed")
            ref=moving_side_reference(section,source,transform,x,settings,model,timing,stop)
            ref["side_corridor"]=corridor
            poses=np.asarray(section["poses"],float)
            check=surface_check(section,source,transform,settings["scale"],settings["nominal_mm"],
                                float(job["approved_tilt_deg"]),model,stop)
            prepared.append(dict(group=g["group_id"],stroke=1,x=x,start_x=x,
                ref=ref,speed=timing["speed"],poses=poses,check=check,rows=len(source),
                end_x=timing["end_x"],side_corridor=corridor))
            log(f"[AT4 MOVING SIDE] {len(source)} moving AT2 pose seeds; independent continuous geometry, dynamics and collision checks required")
            continue
        if any(r.get("_atx_single_station",False) for r in source):
            log(f"[AT4] Group {g['group_id']}: provisional forward timing from one ATX station; "
                "moving geometry, dynamics and collision certification required")
        target=timing["speed"]*1000.
        bounds=job["plan"].get("at2_speed_range_mm_s")
        # Adaptive AT2 may have searched a range, but it must explicitly
        # record its certified common cruise and every section must match.
        certified=job["plan"].get("atx_certified_speed_mm_s")
        if not (isinstance(bounds,list) and len(bounds)==2
                and np.isfinite(bounds).all()
                and (np.allclose(bounds,[target,target],rtol=0,atol=1e-7)
                     or (isinstance(certified,(int,float)) and math.isclose(certified,target,abs_tol=1e-7,rel_tol=0)
                         and bounds[0]-1e-7<=target<=bounds[1]+1e-7))):
            raise PlanRejected("AT2 must pass at the exact ATX speed")
        covered=[]; lengths=[]
        for section in sections:
            ids=section["source_rows"]; covered.extend(ids)
            if len(ids)<2 or len(ids)!=len(section["poses"]) or any(not isinstance(i,int) or not 1<=i<=len(source) for i in ids):
                raise PlanRejected("Incomplete source stroke or invalid source row mapping")
            surface_distance=bore_surface_distance(section)
            if surface_distance is not None:
                if not math.isclose(surface_distance,settings["nominal_mm"]/1000.,abs_tol=1e-7) or any(
                        source[i-1].get("surface_point_source")!="INTERNAL_BORE_SURFACE" for i in ids):
                    raise PlanRejected("AT4 bore surface metric/source mismatch")
                k="surface_point_product"
            else:k="nozzle_point_product"
            p=np.asarray([source[i-1][k] for i in ids],float)
            lengths.append(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())*settings["scale"])
            if not math.isclose(section["painting_speed_mm_s"],target,abs_tol=1e-7):
                raise PlanRejected("AT2 must pass at the exact ATX speed")
        if covered!=list(range(1,len(source)+1)):
            raise PlanRejected("AT4 must cover every original source waypoint exactly once")
        if not lengths or not np.isfinite(lengths).all() or min(lengths)<=0:
            raise PlanRejected("Degenerate ATX source stroke")
        # Verify the immutable timing against the original finalized CAD path,
        # not the stationary AT2 joint spline or robot-world displacement.
        length_mm=sum(lengths)*1000.
        required_mm_s=length_mm/timing["window"]
        effective_mm_s=length_mm/timing["nominal"]
        exact=all(r.get("_atx_calculated_speed") is True for r in source)
        minimum_mm_s=0. if exact else max(20.,settings.get("atx_min_speed",.02)*1000.)
        expected_mm_s=max(minimum_mm_s,required_mm_s)
        if exact and (not math.isclose(target,required_mm_s,rel_tol=1e-6,abs_tol=1e-5)
                      or not math.isclose(timing["nominal"],timing["window"],abs_tol=1e-7)):
            raise PlanRejected("Calculated ATX speed does not match finalized length and assigned slot; regenerate ATX.")
        manual_hole=all(r.get("_hole_route") or
                        r.get("surface_point_source")=="HOLE_INSERTION_PLANE" for r in source)
        log(f"[AT4 TIMING] Group {g['group_id']}: X={x:.6f}..{timing['end_x']:.6f} m, "
            f"conveyor={settings['conveyor']*1000.:.3f} mm/s, "
            f"window={timing['window']:.6f}s, source length={length_mm:.6f} mm, "
            f"required={required_mm_s:.6f} mm/s, min={minimum_mm_s:.3f} mm/s, "
            f"saved={target:.6f} mm/s, length/time={effective_mm_s:.6f} mm/s, "
            f"painting={timing['nominal']:.6f}s, "
            f"actual end X={x+settings['conveyor']*timing['nominal']:.6f} m")
        if manual_hole and (target+max(1e-5,expected_mm_s*1e-6)<expected_mm_s
                or not math.isclose(effective_mm_s,target,rel_tol=1e-6,abs_tol=1e-5)):
            raise PlanRejected(f"Group {g['group_id']}: manual Hole ATX timing mismatch: "
                f"source length {length_mm:.6f} mm requires at least {expected_mm_s:.6f} mm/s "
                f"(saved {target:.6f} mm/s, length/time {effective_mm_s:.6f} mm/s); "
                "regenerate ATX and Finish Spray Path before AT2/AT4.")
        for section,length in zip(sections,lengths):
            stop()
            ids=section["source_rows"]
            poses=np.asarray(section["poses"],float)
            duration=timing["nominal"]*length/sum(lengths)
            selected_distances=np.linalg.norm(np.diff(
                surface_path_points(poses,bore_surface_distance(section)),axis=0),axis=1)
            if len(selected_distances):
                selected_mm=float(selected_distances.sum())*1000.
                log(f"[AT4 TIMING] Group {g['group_id']} stroke {section['section']}: "
                    f"AT2 selected length={selected_mm:.6f} mm, "
                    f"selected length/time={selected_mm/duration:.6f} mm/s, "
                    f"shortest source interval={selected_distances.min()*1000.:.6f} mm, "
                    f"shortest nominal knot dt={selected_distances.min()/max(selected_distances.sum(),1e-20)*duration*1000.:.6f} ms")
            # A certified exterior side alternative can preserve every surface hit
            # while shortening TCP arc length (e.g. common-axis recovery).
            # Retain ATX cruise and the original reserved conveyor slot, rather
            # than slowing the robot or shifting subsequent strokes.
            reserved_duration=duration
            side_timing=section.get("timing") or {}
            side_adaptive=side_timing.get("profile")==SIDE_ADAPTIVE_PROFILE
            exterior_adaptive=side_timing.get("profile")==EXTERIOR_ADAPTIVE_PROFILE
            side_clock=None;side_cap=None
            if exterior_adaptive:
                if (len(sections)!=1 or corridor is not None or baseline_first or section.get("internal_bore",False)
                        or not all(r.get("_atx_curvature_surface") is True and r.get("_atx_calculated_speed") is True
                            and r.get("surface_point_source")=="PICKED_SURFACE" and not r.get("_hole_route")
                            and r.get("_atx_side_source_group") is None for r in source)):
                    raise PlanRejected("Adaptive exterior requires one explicitly tagged calculated exterior stroke")
                try:
                    side_clock=np.asarray(side_timing["side_source_times_s"],float)
                    side_cap=float(side_timing["side_speed_limit_mm_s"])/1000.
                    if (not np.isfinite(side_cap) or not timing["speed"]<=side_cap<=min(.350,settings["paint_speed"])+1e-9
                            or not math.isclose(float(side_timing["duration_s"]),duration,abs_tol=1e-8,rel_tol=0)
                            or not math.isclose(float(side_timing["target_mm_s"]),target,abs_tol=1e-7,rel_tol=0)):
                        raise ValueError("Adaptive exterior clock, target or configured speed cap changed")
                except (KeyError,TypeError,ValueError) as exc:
                    raise PlanRejected(f"Invalid adaptive AT2 exterior clock: {exc}") from exc
                log(f"[AT4 EXTERIOR TIMING] Group {g['group_id']}: adaptive source clock, {duration:.6f}s, unchanged X window; cap {side_cap*1000:.1f} mm/s")
            if side_adaptive:
                if (corridor is None or section.get("internal_bore",False) or any(
                        r.get("_hole_route") or r.get("surface_point_source") in ("INTERNAL_BORE_SURFACE","HOLE_INSERTION_PLANE")
                        for r in source)):
                    raise PlanRejected("Adaptive speed profile is restricted to explicit exterior side groups")
                try:
                    side_clock=np.asarray(side_timing["side_source_times_s"],float)
                    side_cap=min(float(side_timing["side_speed_limit_mm_s"])/1000.,settings["paint_speed"])
                    if not math.isclose(float(side_timing["duration_s"]),duration,abs_tol=1e-8,rel_tol=0):
                        raise ValueError("Adaptive clock duration does not match the selected conveyor slot")
                except (KeyError,TypeError,ValueError) as exc:
                    raise PlanRejected(f"Invalid adaptive AT2 side clock: {exc}") from exc
                log(f"[AT4 SIDE TIMING] Group {g['group_id']}: adaptive source clock, {duration:.6f}s, unchanged X window; cap {side_cap*1000:.1f} mm/s")
            if (not side_adaptive and not baseline_first and corridor is not None and section.get("method")=="SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE"
                    and not section.get("internal_bore",False)
                    and all(not r.get("_hole_route") and r.get("surface_point_source")=="PICKED_SURFACE"
                            for r in source)
                    and len(selected_distances) and np.isfinite(selected_distances).all()
                    and math.isclose(length_mm/duration,target,rel_tol=1e-6,abs_tol=1e-5)):
                selected_duration=float(selected_distances.sum())/timing["speed"]
                if 0<selected_duration<duration-1e-8:
                    duration=selected_duration
                    log(f"[AT4 SIDE TIMING] Group {g['group_id']} stroke {section['section']}: "
                        f"selected TCP arc at unchanged {target:.6f} mm/s = {duration:.6f}s; "
                        f"reserved {reserved_duration:.6f}s; unused spray-off time "
                        f"{reserved_duration-duration:.6f}s; next start X unchanged")
                elif selected_duration>duration+1e-8:
                    raise PlanRejected(f"Group {g['group_id']} stroke {section['section']}: selected side TCP arc "
                                       f"requires {selected_duration:.6f}s, exceeds reserved {duration:.6f}s")
            check=surface_check(section,[source[i-1] for i in ids],transform,
                settings["scale"],settings["nominal_mm"],float(job["approved_tilt_deg"]),model,stop)
            try:
                ref=moving_pose_reference(section["segments"][-1]["positions"],poses,model,
                    duration,timing["speed"],stop,surface_distance_m=bore_surface_distance(section),
                    side_clock=side_clock,side_max_speed=side_cap,side_guide=side_timing if side_adaptive or exterior_adaptive else None,
                    **({"adaptive_profile":EXTERIOR_ADAPTIVE_PROFILE} if exterior_adaptive else {}))
            except PlanRejected as exc:
                raise PlanRejected(f"Group {g['group_id']} stroke {section['section']}: {exc}") from exc
            if getattr(check,"at4_manual_hole",False):
                ref["_at4_hole_source_joints"]=section["segments"][-1]["positions"]
            ref["paint_surface_distance_m"]=bore_surface_distance(section)
            ref["maximum_speed"]=timing["speed"]*1.05 if section["internal_bore"] else None
            prepared.append(dict(group=g["group_id"],stroke=section["section"],x=x,
                start_x=x,ref=ref,speed=timing["speed"],
                poses=poses,check=check,rows=len(ids),end_x=timing["end_x"],side_corridor=corridor))
            if duration<reserved_duration:
                prepared[-1]["reserved_end_x"]=x+settings["conveyor"]*reserved_duration
        log(f"[AT4] Group {g['group_id']}: fixed X={x:.6f}m, {target:.3f} mm/s, "
            f"{duration:.3f}s painting; {'adaptive side clock' if side_adaptive else 'adaptive exterior clock' if exterior_adaptive else 'conveyor compensation only'}")
    return prepared


def schedule_atx(prepared,model,limits,initial,settings,collision_at_x,
                 stop=lambda:None,log=lambda _:None,ik=full_pose_ik, *, progress=None):
    """Solve and validate the compensated trajectory at exactly the saved ATX times."""
    progress=progress if progress is not None else NullProgress()
    conveyor,_,low,high,axis=_settings_values(settings)
    if not prepared: raise PlanRejected("No complete ATX source strokes")
    # Deterministic spray-off approach, separate from the ATX painting start.
    origin=max(low,prepared[0]["start_x"]-conveyor*4.)
    local=dict(settings,current_x=origin)
    velocity=axis*conveyor
    q=np.asarray(initial,float); v=np.zeros_like(q); a=v.copy()
    phases=[]; t=0.
    stop()
    def collision(x,joints):
        progress.collision_started()
        try:
            valid=collision_at_x(x,joints)
        except BaseException:
            progress.collision_failed()
            raise
        progress.collision_finished(valid)
        return valid
    with progress.stage("Initial moving-scene collision check",1):
        if not collision(origin,q):
            raise PlanRejected("AT4 spray-off initial state collision")
    log(f"[AT4] First spray X={prepared[0]['start_x']:.6f}m; approach origin X={origin:.6f}m")
    def checked(plan,start,label):
        samples=sample_times(plan,conveyor)
        with progress.stage(label,len(samples),"collision samples"):
            for sample in samples:
                stop()
                x=origin+conveyor*(start+float(sample))
                if not collision(x,plan["spline"](sample)):
                    raise PlanRejected(f"Moving scene rejected state at X={x:.6f}m, t={start+sample:.4f}s")
    for item in prepared:
        stop()
        start=(item["start_x"]-origin)/conveyor
        duration=item["ref"]["duration"]
        end_x=item["start_x"]+conveyor*duration
        label=f"Group {item['group']} stroke {item['stroke']}"
        if start<t+.25-1e-9 or end_x>min(high,item["end_x"])+1e-9:
            raise PlanRejected(f"{label}: fixed ATX window has insufficient time for painting/transfer")
        accepted_lead=[]
        def check_candidate(paint):
            s=paint["spline"]
            with progress.stage(f"{label}: approach/transfer dynamics validation"):
                lead=transfer(model,limits,q,v,a,s(0.),s(0.,1),s(0.,2),start-t)
            checked(lead,t,f"{label}: approach/transfer collision validation")
            checked(paint,start,f"{label}: painting collision validation")
            accepted_lead[:]=[lead]
        try:
            with progress.stage(f"{label}: moving IK and trajectory optimization"):
                paint=paint_candidate(item["ref"],item["poses"],item["check"],model,limits,
                    axis*(item["start_x"]-item["x"]),velocity,stop,ik,log,
                    candidate_validator=check_candidate,progress=progress)
            s=paint["spline"]; lead=accepted_lead[0]
        except PlanRejected as exc:
            raise PlanRejected(f"{label}: compensated trajectory rejected: {exc}; fixed ATX timing preserved") from exc
        phases.extend([(t,lead,None),(start,paint,item)])
        t=start+duration
        q,v,a=s(duration),s(duration,1),s(duration,2)
        log(f"[AT4] {label}: PASS X={item['start_x']:.6f}..{end_x:.6f}m, "
            f"{duration:.3f}s, {item['speed']*1000:.3f} mm/s")
    # Brake with spray off, without altering any paint times or X.
    errors=[]
    for d in (.25,.5,1.,2.,4.,8.):
        stop()
        try:
            with progress.stage("Final stopping dynamics validation"):
                final=transfer(model,limits,q,v,a,q,np.zeros_like(q),np.zeros_like(q),d)
            checked(final,t,"Final stopping collision validation")
            return phases+[(t,final,None)],local
        except PlanRejected as exc:
            errors.append(str(exc))
    raise PlanRejected("AT4 final spray-off stop rejected: "+"; ".join(dict.fromkeys(errors)))


def schedule_paint_only(prepared,model,limits,settings,collision_at_x,
                        stop=lambda:None,log=lambda _:None,ik=full_pose_ik, *, progress=None, collision_budget=None, search_budget=None):
    """Validate only actual conveyor-compensated spray strokes.

    Each group is an independent painting certificate, NOT a connected robot
    trajectory. Approach, transfers and stop belong to execution preflight.
    Preserve the common forward conveyor clock and reject overlapping groups.
    """
    progress=progress if progress is not None else NullProgress()
    conveyor,_,low,high,axis=_settings_values(settings)
    if not prepared:
        raise PlanRejected("No complete ATX source strokes")
    origin=float(prepared[0]["start_x"])
    local=dict(settings,current_x=origin,at4_paint_only=True)
    velocity=axis*conveyor
    phases=[]
    previous_end=origin
    # Check all assigned windows before spending time on numerical IK.
    for item in prepared:
        stop()
        x=float(item["start_x"])
        duration=float(item["ref"]["duration"])
        end=x+conveyor*duration
        if (not np.isfinite([x,duration,end]).all() or duration<=0
                or x<low-1e-9 or x<previous_end-1e-9
                or end>min(high,item["end_x"])+1e-9):
            raise PlanRejected(f"Group {item['group']}: overlapping or invalid fixed ATX painting window")
        previous_end=max(end,item.get("reserved_end_x",end))
    log(f"[AT4 PAINT ONLY] First spray X={origin:.6f}m; no approach, inter-group transfer or stopping checks")
    log("[AT4 PAINT ONLY] Independent groups; separate execution preflight required")
    for item in prepared:
        stop()
        x=float(item["start_x"])
        start=(x-origin)/conveyor
        label=f"Group {item['group']} stroke {item['stroke']}"
        def check_candidate(paint):
            samples=sample_times(paint,conveyor)
            if collision_budget is not None:
                before,after=collision_budget(len(samples))
                if after>before+1.:log(f"[AT4 BUDGET] {len(samples)} collision samples: remaining {before:.1f}s → {after:.1f}s (bounded)")
            with progress.stage(f"{label}: painting collision validation",len(samples),"collision samples"):
                for sample in samples:
                    stop()
                    position=x+conveyor*float(sample)
                    progress.collision_started()
                    try:
                        q=paint["spline"](sample)
                        if item.get("side_corridor") is not None:
                            check_side_corridor(model.fk(q)[0],axis,item["side_corridor"])
                        valid=collision_at_x(position,q)
                    except BaseException:
                        progress.collision_failed()
                        raise
                    progress.collision_finished(valid)
                    if not valid:
                        raise PlanRejected(f"Moving scene rejected painting state at X={position:.6f}m, t={start+sample:.4f}s")
        try:
            if item["ref"].get("_at4_moving_side") and search_budget is not None:
                before,after=search_budget(item["rows"])
                log(f"[AT4 BUDGET] Moving side numerical search: {before:.1f}s → {after:.1f}s (bounded)")
            with progress.stage(f"{label}: moving IK and trajectory optimization"):
                paint=paint_candidate(item["ref"],item["poses"],item["check"],model,limits,
                    axis*(x-item["x"]),velocity,stop,ik,log,
                    candidate_validator=check_candidate,progress=progress)
        except PlanRejected as exc:
            raise PlanRejected(f"{label}: compensated painting trajectory rejected: {exc}; fixed ATX timing preserved") from exc
        phases.append((start,paint,item))
        if item["ref"].get("_at4_moving_side"):
            log(f"[AT4 MOVING SIDE] certified relative TCP speed "
                f"{paint['min_cruise_speed']*1000:.2f}–{paint['max_cruise_speed']*1000:.2f} mm/s; "
                f"mean target {item['speed']*1000:.2f} mm/s, unchanged conveyor window")
        log(f"[AT4 PAINT ONLY] {label}: PASS X={x:.6f}..{x+conveyor*paint['duration']:.6f}m, "
            f"{paint['duration']:.3f}s, {item['speed']*1000:.3f} mm/s")
    stop()
    return phases,local


def export_csv(path, phases, model, settings):
    """One time-ordered diagnostic CSV, deliberately incompatible with legacy execution."""
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new AT4 filename; an existing controller companion must not be reused")
    paint_only=bool(settings.get("at4_paint_only",False))
    if paint_only and any(item is None for _,_,item in phases):
        raise ValueError("Paint-only export cannot include transfers")
    fields=["at4_time_s","phase","surface_group_id","stroke_id","spray_on","product_world_x_m",
            "conveyor_mm_s","target_paint_mm_s","relative_tcp_mm_s","robot_tcp_x_m","robot_tcp_y_m","robot_tcp_z_m",
            "qx","qy","qz","qw",*[f"joint{i}_rad" for i in range(1,8)]]
    if paint_only:
        fields.extend(["validation_scope","execution_preflight_required"])
    fd,name=tempfile.mkstemp(prefix=".at4-",dir=path.parent,text=True)
    try:
        with os.fdopen(fd,"w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f); writer.writerow(fields)
            for index,(start,plan,item) in enumerate(phases):
                times=sample_times(plan,settings["conveyor"])
                if not paint_only and index<len(phases)-1: times=times[:-1]
                for t in times:
                    q=plan["spline"](t); p,r,jac,_=model.fk(q)
                    rel=np.linalg.norm(jac@plan["spline"](t,1)-np.asarray(settings["axis"])*settings["conveyor"])
                    writer.writerow([f"{start+t:.17g}","PAINT" if item else "TRANSFER",
                        item["group"] if item else "",item["stroke"] if item else "",int(item is not None),
                        f"{settings['current_x']+settings['conveyor']*(start+t):.9f}",
                        settings["conveyor"]*1000,item["speed"]*1000 if item else 0.,rel*1000,
                        *p,*Rotation.from_matrix(r).as_quat(),*q,
                        *(["PAINT_ONLY_SIMULATION",1] if paint_only else [])])
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

