"""Simulation-only moving-product scheduling, separate from stationary AT2/AT3."""
import csv
from collections import Counter, OrderedDict
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from Painting_Timing import (PlanRejected, adaptive_minimum, retime_paint,
    validate_bounds, validation_samples, validate_paint_geometry, clean_positions, _bounded_joint_path)
from Fixed_X_Dynamics import surface_sample_validator, hole_sample_validator
from Painting_Dynamics import hole_corner_allowance
from Waypoint_Alternatives import SurfaceConstraint, AIM_TOL_M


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
    return np.r_[result, base[-1]]


def surface_check(section, source, transform, scale, nominal_mm, tilt, model, stop):
    """Reconstruct the original AT2 source constraints, not corrected targets."""
    poses = np.asarray(section["poses"], float)
    original = []
    constraints = {}
    distances = []
    holes = []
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
        offset = rot.T @ (hit-p)
        gap = float(offset[2])
        if not np.isfinite(offset).all() or gap < .05-1e-8 or np.linalg.norm(offset[:2])>AIM_TOL_M:
            raise PlanRejected("AT4 requires an original on-axis surface witness for every non-hole row")
        internal = r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
        cap = 0. if internal else max(0.,min(.4*nominal_mm/1000.,gap-max(.05,.6*nominal_mm/1000.)))
        lo, hi = max(.05,gap-cap),max(.05,gap)
        axis = Rotation.from_quat(selected[3:]).as_matrix()[:,2]
        d = float(np.clip((hit-selected[:3])@axis,lo,hi))
        constraints[i] = SurfaceConstraint(tuple(offset),lo,hi,r.get("surface_point_source","RECORDED"))
        distances.append(d)
    if all(holes):
        reference=np.asarray(original)
        return hole_sample_validator(reference,hole_corner_allowance(reference))
    if any(holes) or len(constraints)!=len(poses):
        raise PlanRejected("Mixed hole/surface section is not supported by AT4")
    targets=[SimpleNamespace(row_index=i,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
             for i,p in enumerate(original)]
    node=SimpleNamespace(check_stop=stop,args=SimpleNamespace(fixed_x_max_tilt_deg=tilt,orientation_limit_deg=180.))
    return surface_sample_validator(node,targets,constraints,model,np.asarray(distances))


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
    def __init__(self, model, offset, velocity):
        self.model,self.offset,self.velocity=model,offset,velocity
    def fk(self, sample):
        p,r,jac,ja=self.model.fk(sample[:-1])
        return p-self.offset-self.velocity*sample[-1],r,np.column_stack((jac,-self.velocity)),ja


class RelativeSpline:
    def __init__(self,spline):
        self.spline=spline
    def __call__(self,t,order=0):
        return np.r_[self.spline(t,order),1. if order==1 else t if order==0 else 0.]


def _continuation_ik(model, position, rotation, stationary, predicted, previous, stop, ik, log):
    """Try local AT2-derived seeds first; optional CUDA proposals never certify IK."""
    seeds=[predicted, stationary]
    if previous is not None:
        seeds.extend([previous, (predicted+stationary)/2])
    tested=[]
    for seed in seeds:
        stop()
        seed=np.clip(seed,model.lower,model.upper)
        if any(np.array_equal(seed,other) for other in tested): continue
        tested.append(seed)
        try:
            return ik(model,position,rotation,seed)
        except PlanRejected:
            pass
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


def paint_candidate(ref, poses, check, model, limits, offset, velocity, stop, ik, log=lambda _:None):
    # AT2 solved joints and the original retimed C2 stroke are the reference.
    ts=np.asarray(ref["times"])
    def certify(spline):
        check_bounds(spline,model,limits)
        plan=dict(ref,spline=spline,positions=spline(ts))
        samples=[(float(t),np.r_[spline(t),t]) for t in sample_times(plan,np.linalg.norm(velocity))]
        def source_validator(i,alpha,q,p,r):
            check(i,alpha,q[:-1],p,r)
        relative=dict(plan,spline=RelativeSpline(spline))
        validate_paint_geometry(relative,RelativeModel(model,offset,velocity),poses,samples,
            sample_validator=source_validator,maximum_speed=ref.get("maximum_speed"))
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
    errors=[]
    for reverse in (False,True):
        previous=None; old=None; q=np.empty_like(stationary)
        try:
            for i in (range(len(ts)-1,-1,-1) if reverse else range(len(ts))):
                stop()
                joint=stationary[i]; p,r=reference_fk[i]
                seed=joint if previous is None else previous+joint-old
                previous=_continuation_ik(model,p+offset+velocity*ts[i],r,joint,seed,
                                          previous,stop,ik,log)
                q[i]=previous; old=joint
            if ref.get("_at4_pose_proposal"):
                for path in (BPoly.from_power_basis(CubicSpline(ts,q,axis=0,bc_type="natural")),
                             _bounded_joint_path(ts,q)):
                    try:
                        return certify(path)
                    except PlanRejected as exc:
                        errors.append(str(exc))
                raise PlanRejected("Direct moving pose spline failed dense certification")
            # Fit the correction rather than re-fitting the original C2 path.
            correction=CubicSpline(ts,q-stationary,axis=0)
            spline=BPoly.from_derivatives(ts,np.stack([
                ref["spline"](ts,k)+correction(ts,k) for k in range(3)],axis=1))
            return certify(spline)
        except PlanRejected as exc:
            errors.append(str(exc))
            if not reverse: log(f"[AT4 IK] Forward continuation rejected: {exc}; trying reverse")
    raise PlanRejected("Both AT2-joint continuation directions rejected: "+"; ".join(errors))


def transfer(model,limits,q0,v0,a0,q1,v1,a1,duration):
    if duration<=0:
        raise PlanRejected("No positive transfer time")
    spline=BPoly.from_derivatives([0.,duration],
                        [[q0,v0,a0],[q1,v1,a1]])
    check_bounds(spline,model,limits)
    ts=np.array([0.,duration])
    return dict(times=ts,positions=spline(ts),spline=spline,duration=duration,paint=False)


def _reference_speeds(section, plan, maximum):
    """Legacy policy or the intersection of certified AT2 cruise and AT4 cap."""
    from Fixed_X_Candidates import bore_speed_candidates
    selected=section["painting_speed_mm_s"]
    if (isinstance(selected,bool) or not isinstance(selected,(int,float))
            or not math.isfinite(selected)):
        raise PlanRejected("Invalid AT2/AT3 selected painting speed")
    bounds=plan.get("at2_speed_range_mm_s")
    internal=section["internal_bore"]
    if bounds is None:
        speed=selected/1000.
        if not (0<speed<=maximum and (internal or speed==maximum)
                and speed>=min(maximum,.05)):
            raise PlanRejected("AT4 painting speed outside the approved policy")
        return False,list(bore_speed_candidates(maximum*1000.)) if internal else [maximum*1000.]
    from Adaptive_Paint_Speed import speed_range
    try:
        if not isinstance(bounds,list) or len(bounds)!=2:
            raise ValueError("Expected two AT2 speed bounds")
        lower,upper=speed_range(*bounds)
    except (ValueError,TypeError) as exc:
        raise PlanRejected("Invalid AT2 adaptive painting range") from exc
    if "adaptive_min_paint_speed_mm_s" in plan or not lower<=selected<=upper:
        raise PlanRejected("AT2 selected speed outside the certified range")
    cap=min(selected,maximum*1000.)
    if cap<lower:
        raise PlanRejected(f"AT4 maximum {maximum*1000.:.1f} mm/s is below the AT2 minimum {lower:.1f} mm/s")
    # Do not exceed either the stationary certified cruise or moving speed
    # ceiling. Every variant requires new stationary and moving validation.
    return True,list(dict.fromkeys([cap,cap-(cap-lower)/4,cap-(cap-lower)/2,
                                    lower+(cap-lower)/4,lower]))


def atx_timing(source, x, settings):
    """Read immutable ATX timing; never infer a missing window from AT2."""
    keys=("_atx_target_speed_mm_s","_atx_end_x_m","_atx_window_s","_atx_painting_time_s")
    if not any(any(k in r for k in keys) for r in source):
        return None
    try:
        values=np.asarray([[r[k] for k in keys] for r in source],float)
    except (KeyError,ValueError,TypeError) as exc:
        raise PlanRejected("ATX timing metadata incomplete; reload ATX result and regenerate ranked route") from exc
    if not len(values) or not np.isfinite(values).all() or not np.allclose(values,values[0],atol=1e-9,rtol=0):
        raise PlanRejected("Inconsistent ATX timing within group")
    speed,end,window,nominal=values[0]
    conveyor=settings["conveyor"]
    if not (max(50.,settings.get("atx_min_speed",.05)*1000)<=speed<=300 and speed<=settings["paint_speed"]*1000+1e-8
            and conveyor>0 and settings["x_min"]<=x<end<=settings["x_max"]+1e-9
            and 0<nominal<=window+1e-8 and math.isclose((end-x)/conveyor,window,abs_tol=1e-7)):
        raise PlanRejected("ATX window, conveyor or speed policy changed; regenerate ranked route")
    return dict(speed=speed/1000.,end_x=end,window=window,nominal=nominal)


def fixed_cruise_reference(points, model, limits, duration, speed, geometry):
    """Use AT2 solved joints at the assigned time; spray-off phases match C2 endpoints."""
    q=clean_positions(points)
    if len(q)<2 or duration<=0: raise PlanRejected("Invalid ATX timed stroke")
    xyz=np.asarray([model.fk(v)[0] for v in q])
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if np.any(ds<1e-8): raise PlanRejected("Degenerate AT2 TCP stroke")
    ts=np.r_[0.,np.cumsum(ds)]/sum(ds)*duration
    errors=[]
    for bounded in (False,True):
        try:
            path=_bounded_joint_path(ts,q) if bounded else CubicSpline(ts,q,axis=0,bc_type="natural")
            spline=path if bounded else BPoly.from_power_basis(path)
            check_bounds(spline,model,limits)
            ref=dict(times=ts,positions=spline(ts),spline=spline,duration=duration,
                     paint=True,cruise_speed=speed,ramp=0.,speed_profile="ATX_FIXED_CRUISE")
            geometry(ref)
            return ref
        except PlanRejected as exc: errors.append(str(exc))
    raise PlanRejected("ATX fixed-time cruise rejected: "+"; ".join(errors))


def moving_pose_reference(points, poses, model, duration, speed, stop, spacing=.005):
    """Uncertified task-space proposal: exact selected AT2 poses with joint warm starts.

    The stationary path need not meet the new time law: only the fully
    conveyor-compensated polynomial may be admitted by paint_candidate.
    All selected poses become exact time knots; intermediate knots still
    require the unchanged moving geometry and dynamic preflight.
    """
    q=clean_positions(points)
    poses=np.asarray(poses,float)
    ds=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    if len(q)<2 or not np.isfinite(poses).all() or np.any(ds<1e-8) or duration<=0:
        raise PlanRejected("Degenerate selected AT2 pose path")
    length=float(ds.sum())
    effective=length/duration
    if abs(effective-speed)>speed*.05+1e-10:
        raise PlanRejected(f"Selected AT2 length {length*1000:.2f} mm requires {effective*1000:.2f} mm/s "
                           f"in assigned {duration:.3f}s (ATX target {speed*1000:.2f} mm/s); "
                           "rerank or revise ATX route")
    u=np.r_[0.,np.cumsum(ds)]/length
    divisions=[max(1,math.ceil(d/spacing)) for d in ds]
    if sum(divisions)>30000: raise PlanRejected("ATX moving pose proposal exceeds knot budget")
    fractions=np.r_[np.concatenate([np.linspace(a,b,n+1)[:-1] for a,b,n in zip(u,u[1:],divisions)]),1.]
    ts=fractions*duration
    xyz=np.column_stack([np.interp(fractions,u,poses[:,i]) for i in range(3)])
    rotations=Slerp(u,Rotation.from_quat(poses[:,3:]))(fractions).as_matrix()
    fk=[]
    for row in q:
        stop()
        fk.append(model.fk(row)[0])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(fk,axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>1e-10]
    if arc[-1]<=1e-8 or keep.sum()<2: raise PlanRejected("Degenerate AT2 seed arc")
    # Preserve exact endpoints even when the timing path contains stationary knots.
    seed=CubicSpline(arc[keep]/arc[-1],q[keep],axis=0,bc_type="natural")(fractions)
    seed[0],seed[-1]=q[0],q[-1]
    spline=BPoly.from_power_basis(CubicSpline(ts,seed,axis=0,bc_type="natural"))
    return dict(times=ts,positions=seed,spline=spline,duration=duration,
                paint=True,cruise_speed=speed,ramp=0.,speed_profile="ATX_FIXED_CRUISE",
                _at4_reference_fk=list(zip(xyz,rotations)),_at4_pose_proposal=True)


def prepare(groups, model, limits, settings, stop, log=lambda _:None):
    """Require every original continuous stroke and its complete AT2/3 job."""
    prepared=[]
    if not groups or not np.isfinite([settings["paint_speed"],settings["nominal_mm"],settings["scale"]]).all() or min(settings["paint_speed"],settings["nominal_mm"],settings["scale"])<=0:
        raise PlanRejected("Invalid or missing AT4 paint settings")
    for g in groups:
        job=g["validated_job"]
        sections=job["plan"]["sections"]
        source=job["source_records"]
        transform=np.asarray(job["robot_product_transform"],float)
        x=float(g["selected_x_m"])
        if not np.isclose(job["plan"]["world_x_m"],x,atol=1e-9,rtol=0):
            raise PlanRejected("Confirmed X mismatch")
        if any(int(r.get("_repeat_count",1))!=1 or not r.get("spray_on",True) for r in source):
            raise PlanRejected("AT4 does not yet support repeated or explicit spray-off source strokes")
        timing=atx_timing(source,x,settings)
        if timing:
            # Allocate the saved product-relative painting time by original stroke length.
            lengths=[]
            for section in sections:
                ids=section["source_rows"]
                if any(not isinstance(i,int) or not 1<=i<=len(source) for i in ids):
                    raise PlanRejected("Invalid source row mapping")
                p=np.asarray([source[i-1]["nozzle_point_product"] for i in ids],float)
                lengths.append(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())*settings["scale"])
            if not lengths or min(lengths)<=0: raise PlanRejected("Degenerate ATX source stroke")
        covered=[]
        for section_index,section in enumerate(sections):
            stop()
            ids=section["source_rows"]; covered.extend(ids)
            if any(not isinstance(i,int) or not 1<=i<=len(source) for i in ids):
                raise PlanRejected("Invalid source row mapping")
            poses=np.asarray(section["poses"],float)
            if len(ids)!=len(poses) or len(ids)<2:
                raise PlanRejected("Incomplete source stroke")
            maximum=settings["paint_speed"]
            internal=section["internal_bore"]
            adaptive,speeds=_reference_speeds(section,job["plan"],maximum)
            if timing:
                target=timing["speed"]*1000.
                bounds=job["plan"].get("at2_speed_range_mm_s")
                if not (bounds and np.allclose(bounds,[target,target],rtol=0,atol=1e-7)
                        and math.isclose(section["painting_speed_mm_s"],target,abs_tol=1e-7)):
                    raise PlanRejected("AT2 must pass at the exact ATX speed")
                speeds=[target]
            if adaptive:
                log(f"[AT4 SPEED] Group {g['group_id']} stroke {section['section']}: "
                    f"AT2 certified {section['painting_speed_mm_s']:.1f} mm/s; "
                    f"AT4 maximum {maximum*1000.:.1f} mm/s; "
                    f"revalidating cruise candidates {', '.join(f'{v:.1f}' for v in speeds)} mm/s")
            check=surface_check(section,[source[i-1] for i in ids],transform,
                settings["scale"],settings["nominal_mm"],float(job["approved_tilt_deg"]),model,stop)
            variants=[]; failures=[]
            for candidate_speed_mm in speeds:
                stop()
                candidate_speed=candidate_speed_mm/1000.
                def geometry(ref):
                    validate_paint_geometry(ref,model,poses,list(validation_samples(ref)),
                        sample_validator=check,maximum_speed=candidate_speed*1.05 if internal else None)
                try:
                    if timing:
                        duration=timing["nominal"]*lengths[section_index]/sum(lengths)
                        ref=fixed_cruise_reference(section["segments"][-1]["positions"],model,limits,
                            duration,candidate_speed,geometry)
                    else:
                        ref=retime_paint(section["segments"][-1]["positions"],model,*limits[:2],
                        paint_speed=candidate_speed,jerk=limits[2],
                        minimum_speed=None if internal or adaptive else adaptive_minimum(candidate_speed),
                        geometry_check=geometry,short_stroke=len(poses)<=3,
                        fixed_adaptive_speed=adaptive)
                    geometry(ref)
                except PlanRejected as exc:
                    failures.append(str(exc))
                    log(f"[AT4 SPEED] {candidate_speed_mm:.1f} mm/s reference rejected: {exc}")
                    if not timing and not (internal or adaptive): raise
                else:
                    ref["maximum_speed"]=candidate_speed*1.05 if internal else None
                    variants.append((candidate_speed,ref))
                if timing:
                    # A stationary spline at the new time law is only one
                    # proposal. Solve the selected pose corridor directly in
                    # the moving frame if that reference is not suitable.
                    for spacing in (.005,.0025):
                        try:
                            proposal=moving_pose_reference(section["segments"][-1]["positions"],
                                poses,model,duration,candidate_speed,stop,spacing)
                            proposal["maximum_speed"]=candidate_speed*1.05 if internal else None
                            variants.append((candidate_speed,proposal))
                        except PlanRejected as exc:
                            failures.append(str(exc))
                            log(f"[AT4 ATX] Moving pose proposal rejected: {exc}")
                    if variants and variants[0][1].get("_at4_pose_proposal"):
                        log("[AT4 ATX] Using selected AT2 poses and joint seeds directly in moving frame; final checks required")
            if not variants:
                raise PlanRejected(f"Group {g['group_id']} stroke {section['section']}: "
                    "no valid reference timing at approved speeds: "+"; ".join(dict.fromkeys(failures)))
            prepared.append(dict(group=g["group_id"],stroke=section["section"],x=x,
                                 variants=variants,poses=poses,check=check,rows=len(ids),
                                 atx=timing,first=section_index==0))
        if covered!=list(range(1,len(source)+1)):
            raise PlanRejected("AT4 must cover every original source waypoint exactly once")
    if any(item["atx"] for item in prepared) and not all(item["atx"] for item in prepared):
        raise PlanRejected("ATX and legacy groups cannot share a fixed-window schedule; analyse separately")
    return prepared


def _grid_candidates(lo, hi, step, anchors, budget):
    """Bounded multiresolution search, aligned to the configured scan step."""
    if hi<lo-1e-9: return []
    values=[]
    def add(v):
        if lo-1e-9<=v<=hi+1e-9:
            v=float(np.clip(v,lo,hi))
            if not any(abs(v-w)<1e-9 for w in values): values.append(v)
    for v in anchors: add(v)
    add(lo); add(hi)
    # Visit increasingly fine offsets on both sides of each preferred time.
    n=max(0,int(math.floor((hi-lo)/step)))
    stride=1
    while stride*2<=max(1,n): stride*=2
    while stride>=1 and len(values)<budget:
        # Never allocate a vast grid if the resolution is very small.
        count=n//stride+1
        for j in range(min(count,budget*2)):
            if len(values)>=budget: break
            add(lo+j*stride*step)
        stride//=2
    return values[:budget]


def _settings_values(settings):
    conveyor=float(settings["conveyor"]); current=float(settings["current_x"])
    low,high=float(settings["x_min"]),float(settings["x_max"])
    resolution=float(settings["resolution"])
    axis=np.asarray(settings["axis"],float)
    if not (np.isfinite([conveyor,current,low,high,resolution]).all() and
            conveyor>=0 and low<high and resolution>0 and axis.shape==(3,)
            and np.isfinite(axis).all() and np.isclose(np.linalg.norm(axis),1.)):
        raise PlanRejected("Invalid conveyor settings")
    return conveyor,current,low,high,resolution,axis


def _minimum_remaining(prepared):
    """Necessary remaining time only; no pose, collision or dynamics shortcut."""
    suffix=[0.]*(len(prepared)+1)
    for i in range(len(prepared)-1,-1,-1):
        suffix[i]=suffix[i+1]+.25+min(ref["duration"] for _,ref in prepared[i]["variants"])
    return suffix


def schedule(prepared, model, limits, initial, settings, collision, stop=lambda:None,
             log=lambda _:None, ik=full_pose_ik, *, max_attempts=60, stats=None,
             paint_cache=None):
    """Bounded forward scheduling at one candidate initial X. All checks remain mandatory."""
    conveyor,current,low,high,resolution,axis=_settings_values(settings)
    velocity=axis*conveyor
    zeros=np.zeros_like(initial)
    stats={} if stats is None else stats
    stats.update(attempts=0,deepest=0,rejections=Counter())
    paint_cache=OrderedDict() if paint_cache is None else paint_cache
    suffix=_minimum_remaining(prepared)
    def reject(stage,exc):
        text=str(exc)
        stats["rejections"][stage]+=1
        log(f"[AT4] rejected ({stage}): {text}")
        stats["last_reason"]=text
    def checked(plan,start):
        for t in sample_times(plan,conveyor):
            stop()
            if not collision(float(start+t),plan["spline"](t)):
                raise PlanRejected(f"Moving scene rejected state at {start+t:.4f}s")
    def search(index,t,q,v,a,phases):
        stop()
        stats["deepest"]=max(stats["deepest"],index)
        if index==len(prepared):
            for d in (.25,.5,1.,2.,4.,8.):
                stop()
                try:
                    final=transfer(model,limits,q,v,a,q,zeros,zeros,d)
                    checked(final,t)
                    return phases+[(t,final,None)]
                except PlanRejected as exc: reject("final stop",exc)
            return None
        item=prepared[index]; x=item["x"]
        for speed,ref in item["variants"]:
            candidate=dict(item,speed=speed)
            duration=ref["duration"]
            if item.get("atx"):
                timing=item["atx"]
                earliest=(x-current)/conveyor
                latest=(timing["end_x"]-current)/conveyor-duration
                if item["first"]:
                    starts=[earliest] if earliest>=t+.25-1e-9 and earliest<=latest+1e-9 else []
                else:
                    first=max(t+.25,earliest)
                    starts=_grid_candidates(first,latest,resolution/conveyor,[first,latest],12) if first<=latest+1e-9 else []
                if not starts:
                    reject("ATX fixed window",PlanRejected(f"Group {item['group']} cannot fit assigned time and spray-off transfer in confirmed X window"))
                    continue
            elif conveyor==0:
                if not low<=current<=high: raise PlanRejected("Stationary product is outside configured work area")
                if abs(current-x)>1e-8:
                    raise PlanRejected("Zero conveyor speed cannot reach a different confirmed X")
                starts=[t+d for d in (.25,.5,.75,1.,1.5,2.,3.,4.,6.,8.,12.,16.)]
            else:
                earliest=max(t+.25,(low-current)/conveyor)
                latest=(high-current)/conveyor-duration-suffix[index+1]
                if earliest>latest+1e-9:
                    reject("remaining time",PlanRejected(f"Group {item['group']} has no start window: {earliest:.3f}–{latest:.3f}s"))
                    continue
                preferred=(x-current)/conveyor
                center=preferred-duration/2
                step=max(1e-6,resolution/conveyor)
                anchors=[center,earliest,preferred,center-step,center+step,
                         t+.5,t+1.,t+2.,t+4.,preferred-step,preferred+step,
                         center-2*step,center+2*step,t+.75,t+1.5,t+3.,t+6.,t+8.,latest]
                starts=_grid_candidates(earliest,latest,step,anchors,40)
            for start in starts:
                stop()
                if (start-t)*max(100.,conveyor/.001)>30000: continue
                if stats["attempts"]>=max_attempts: return None
                stats["attempts"]+=1
                actual_x=current+conveyor*start
                log(f"[AT4] group {item['group']} stroke {item['stroke']} target {speed*1000:.1f} mm/s start {start:.3f}s X={actual_x:.6f}m")
                # The same absolute X and reference timing define identical
                # moving paint geometry. Never cache dynamic scene validation.
                key=(index,id(ref),float(actual_x))
                try:
                    if key in paint_cache:
                        paint=paint_cache[key]; paint_cache.move_to_end(key)
                    else:
                        paint=paint_candidate(ref,item["poses"],item["check"],model,limits,
                            axis*(actual_x-x),velocity,stop,ik,log)
                        paint_cache[key]=paint
                        if len(paint_cache)>12: paint_cache.popitem(last=False)
                except PlanRejected as exc:
                    reject("painting IK/geometry/dynamics",exc); continue
                s=paint["spline"]
                try:
                    lead=transfer(model,limits,q,v,a,s(0.),s(0.,1),s(0.,2),start-t)
                    checked(lead,t)
                except PlanRejected as exc:
                    reject("transfer",exc); continue
                try: checked(paint,start)
                except PlanRejected as exc:
                    reject("painting collision",exc); continue
                end=start+duration
                result=search(index+1,end,s(duration),s(duration,1),s(duration,2),
                              phases+[(t,lead,None),(start,paint,candidate)])
                if result is not None: return result
        return None
    if not prepared: raise PlanRejected("No complete source strokes")
    result=search(0,0.,np.asarray(initial),zeros,zeros,[])
    if result is None:
        raise PlanRejected(f"No complete moving schedule found in {stats['attempts']} bounded attempts; "
                           f"deepest {stats['deepest']}/{len(prepared)} strokes; "
                           f"rejections {dict(stats['rejections'])}; last reason: {stats.get('last_reason','none')}; not proof of infeasibility")
    return result


def initial_x_candidates(prepared,settings):
    """Candidate placements in either direction; never reverse conveyor execution."""
    conveyor,current,low,high,resolution,_=_settings_values(settings)
    if not prepared: raise PlanRejected("No complete source strokes")
    if conveyor==0:
        # Preserve exact stationary semantics; no simulated reposition at zero.
        return [current]
    latest=high-conveyor*_minimum_remaining(prepared)[0]
    if latest<low-1e-9: return []
    horizon=min(ref["duration"] for _,ref in prepared[0]["variants"])
    preferred=prepared[0]["x"]-conveyor*(horizon/2+1.)
    center=float(np.clip(current,low,latest))
    # Alternating upstream/downstream probes, full-window endpoints and
    # configured-resolution refinements. Prioritize upstream lead-in room.
    anchors=[preferred,center,center-resolution,center+resolution,
             center-2*resolution,center+2*resolution,low,latest,
             center-conveyor,center+conveyor]
    return _grid_candidates(low,latest,resolution,anchors,24)


def schedule_initial_x(prepared,model,limits,initial,settings,collision_at_x,
                       stop=lambda:None,log=lambda _:None,ik=full_pose_ik):
    """Compare feasible initial placements using a bounded, shared search budget.

    Return phases plus the exact selected settings. Scene checks use absolute
    World X, independent of the hypothetical schedule's time origin.
    """
    conveyor,current,low,high,_,_=_settings_values(settings)
    if prepared and all(item.get("atx") for item in prepared):
        # One deterministic spray-off pre-roll, not a search of painting X.
        # The first spray starts at its exact ATX X, independent of UI placement.
        first=prepared[0]["x"]
        origin=max(low,first-conveyor*4.)
        local=dict(settings,current_x=origin)
        log(f"[AT4 ATX] fixed first painting X={first:.6f}m; spray-off pre-roll from X={origin:.6f}m; no X search")
        if not collision_at_x(origin,np.asarray(initial)):
            raise PlanRejected("ATX spray-off initial state collision")
        phases=schedule(prepared,model,limits,initial,local,
            lambda t,q:collision_at_x(origin+conveyor*t,q),stop,log,ik,
            max_attempts=max(60,12*len(prepared)))
        return phases,local
    candidates=initial_x_candidates(prepared,settings)
    log(f"[AT4 X SEARCH] configured X={current:.6f}m; {len(candidates)} initial placements; "
        f"window {low:.6f}..{high:.6f}m; forward speed={conveyor*1000:.3f} mm/s")
    if not candidates:
        raise PlanRejected("No initial X leaves enough configured work area for all source strokes")
    if conveyor==0 and any(abs(current-item["x"])>1e-8 for item in prepared):
        raise PlanRejected("Zero conveyor speed cannot reach a different confirmed X")
    total=0; deepest=0; counts=Counter(); best=None; best_score=None; tested=[]
    cache=OrderedDict()
    # Spread the shared work budget across placements; retain enough attempts
    # for long routes to try at least one proposal per source stroke.
    budget=max(240,12*len(prepared))
    per_candidate=max(30,min(60,4*len(prepared)),len(prepared))
    feasible=0
    for x in candidates:
        stop()
        if total>=budget: break
        local=dict(settings,current_x=float(x))
        stats={}
        tested.append(x)
        log(f"[AT4 X SEARCH] testing initial X={x:.6f}m ({x-current:+.6f}m from configured)")
        # Every lead starts at this exact state. Reject a colliding initial
        # placement once instead of repeating expensive IK for all its times.
        if not collision_at_x(float(x),np.asarray(initial)):
            counts["initial collision"]+=1
            log(f"[AT4 X SEARCH] initial X={x:.6f}m rejected: initial robot state collision")
            continue
        try:
            phases=schedule(prepared,model,limits,initial,local,
                lambda t,q:collision_at_x(x+conveyor*t,q),stop,log,ik,
                max_attempts=min(per_candidate,budget-total),stats=stats,paint_cache=cache)
        except PlanRejected as exc:
            log(f"[AT4 X SEARCH] initial X={x:.6f}m rejected: {exc}")
        else:
            feasible+=1
            end=phases[-1][0]+phases[-1][1]["duration"]
            end_x=x+conveyor*end
            # More downstream room after the entire job, then less elapsed time.
            score=(end_x,end)
            log(f"[AT4 X SEARCH] full PASS X={x:.6f}m; end X={end_x:.6f}m; "
                f"remaining travel={high-end_x:.6f}m; duration={end:.3f}s")
            if best_score is None or score<best_score:
                best=(phases,local); best_score=score
        total+=stats.get("attempts",0)
        deepest=max(deepest,stats.get("deepest",0))
        counts.update(stats.get("rejections",{}))
        # Once both available directions have been probed, compare at least
        # two full passes when possible. No claim of a global optimum.
        up=any(v<current-1e-9 for v in tested) or not any(v<current-1e-9 for v in candidates)
        down=any(v>current+1e-9 for v in tested) or not any(v>current+1e-9 for v in candidates)
        if best is not None and up and down and (feasible>=2 or conveyor==0): break
    stop()
    if best is None:
        raise PlanRejected(f"No complete moving schedule across {len(tested)} initial X placements, "
            f"{total} bounded timing attempts; deepest {deepest}/{len(prepared)} strokes; "
            f"rejections {dict(counts)}; not proof of infeasibility")
    log(f"[AT4 X SEARCH] selected initial X={best[1]['current_x']:.6f}m; "
        f"{feasible} feasible schedules, {len(tested)} placements, {total} timing attempts "
        "(best tested remaining travel; bounded search)")
    return best


def export_csv(path, phases, model, settings):
    """One time-ordered diagnostic CSV, deliberately incompatible with legacy execution."""
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new AT4 filename; an existing controller companion must not be reused")
    fields=["at4_time_s","phase","surface_group_id","stroke_id","spray_on","product_world_x_m",
            "conveyor_mm_s","target_paint_mm_s","relative_tcp_mm_s","robot_tcp_x_m","robot_tcp_y_m","robot_tcp_z_m",
            "qx","qy","qz","qw",*[f"joint{i}_rad" for i in range(1,8)]]
    fd,name=tempfile.mkstemp(prefix=".at4-",dir=path.parent,text=True)
    try:
        with os.fdopen(fd,"w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f); writer.writerow(fields)
            for index,(start,plan,item) in enumerate(phases):
                times=sample_times(plan,settings["conveyor"])
                if index<len(phases)-1: times=times[:-1]
                for t in times:
                    q=plan["spline"](t); p,r,jac,_=model.fk(q)
                    rel=np.linalg.norm(jac@plan["spline"](t,1)-np.asarray(settings["axis"])*settings["conveyor"])
                    writer.writerow([f"{start+t:.17g}","PAINT" if item else "TRANSFER",
                        item["group"] if item else "",item["stroke"] if item else "",int(item is not None),
                        f"{settings['current_x']+settings['conveyor']*(start+t):.9f}",
                        settings["conveyor"]*1000,item["speed"]*1000 if item else 0.,rel*1000,
                        *p,*Rotation.from_matrix(r).as_quat(),*q])
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)
