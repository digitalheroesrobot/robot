"""Simulation-only moving-product scheduling, separate from stationary AT2/AT3."""
import csv
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from Painting_Timing import (PlanRejected, adaptive_minimum, retime_paint,
    validate_bounds, validation_samples, validate_paint_geometry)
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


def paint_candidate(ref, poses, check, model, limits, offset, velocity, stop, ik):
    # Retimed stationary geometry is a reference only. Solve every moving knot,
    # then certify the new polynomial and original source corridor independently.
    ts=np.asarray(ref["times"])
    if np.linalg.norm(velocity)==0 and np.linalg.norm(offset)<1e-12:
        spline=ref["spline"]
    else:
        q=[]; previous=None; old=None
        for t in ts:
            stop()
            stationary=ref["spline"](t)
            p,r,_,_=model.fk(stationary)
            seed=stationary if previous is None else previous+stationary-old
            previous=ik(model,p+offset+velocity*t,r,seed)
            q.append(previous); old=stationary
        # Fit the small conveyor correction, not the entire retimed stroke.
        # This preserves the original C2 ramp law and avoids re-fitting
        # closely spaced stationary timing knots with a noisy cubic.
        correction=CubicSpline(ts,np.asarray(q)-ref["spline"](ts),axis=0)
        spline=BPoly.from_derivatives(ts,np.stack([
            ref["spline"](ts,k)+correction(ts,k) for k in range(3)],axis=1))
    check_bounds(spline,model,limits)
    plan=dict(ref,spline=spline,positions=spline(ts))
    samples=[(float(t),np.r_[spline(t),t]) for t in sample_times(plan,np.linalg.norm(velocity))]
    def source_validator(i,alpha,q,p,r):
        check(i,alpha,q[:-1],p,r)
    relative=dict(plan,spline=RelativeSpline(spline))
    validate_paint_geometry(relative,RelativeModel(model,offset,velocity),poses,samples,
        sample_validator=source_validator,maximum_speed=ref.get("maximum_speed"))
    return plan


def transfer(model,limits,q0,v0,a0,q1,v1,a1,duration):
    if duration<=0:
        raise PlanRejected("No positive transfer time")
    spline=BPoly.from_derivatives([0.,duration],
                        [[q0,v0,a0],[q1,v1,a1]])
    check_bounds(spline,model,limits)
    ts=np.array([0.,duration])
    return dict(times=ts,positions=spline(ts),spline=spline,duration=duration,paint=False)


def prepare(groups, model, limits, settings, stop):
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
        covered=[]
        for section in sections:
            stop()
            ids=section["source_rows"]; covered.extend(ids)
            if any(not isinstance(i,int) or not 1<=i<=len(source) for i in ids):
                raise PlanRejected("Invalid source row mapping")
            poses=np.asarray(section["poses"],float)
            if len(ids)!=len(poses) or len(ids)<2:
                raise PlanRejected("Incomplete source stroke")
            speed=float(section["painting_speed_mm_s"])/1000.
            maximum=settings["paint_speed"]
            internal=section["internal_bore"]
            if not (0<speed<=maximum and (internal or speed==maximum)
                    and speed>=min(maximum,.05)):
                raise PlanRejected("AT4 painting speed outside the approved policy")
            check=surface_check(section,[source[i-1] for i in ids],transform,
                settings["scale"],settings["nominal_mm"],float(job["approved_tilt_deg"]),model,stop)
            # Only the existing bore-only discrete speed ladder is added
            # for moving refinements; no new exterior speed reduction policy.
            from Fixed_X_Candidates import bore_speed_candidates
            speeds=list(bore_speed_candidates(maximum*1000.)) if internal else [maximum*1000.]
            variants=[]
            for candidate_speed_mm in speeds:
                stop()
                candidate_speed=candidate_speed_mm/1000.
                def geometry(ref):
                    validate_paint_geometry(ref,model,poses,list(validation_samples(ref)),
                        sample_validator=check,maximum_speed=candidate_speed*1.05 if internal else None)
                try:
                    ref=retime_paint(section["segments"][-1]["positions"],model,*limits[:2],
                        paint_speed=candidate_speed,jerk=limits[2],
                        minimum_speed=None if internal else adaptive_minimum(candidate_speed),
                        geometry_check=geometry,short_stroke=len(poses)<=3)
                    geometry(ref)
                except PlanRejected:
                    if internal: continue
                    raise
                ref["maximum_speed"]=candidate_speed*1.05 if internal else None
                variants.append((candidate_speed,ref))
            if not variants:
                raise PlanRejected(f"Group {g['group_id']}: no valid reference timing at approved speeds")
            prepared.append(dict(group=g["group_id"],stroke=section["section"],x=x,
                                 variants=variants,poses=poses,check=check,rows=len(ids)))
        if covered!=list(range(1,len(source)+1)):
            raise PlanRejected("AT4 must cover every original source waypoint exactly once")
    return prepared


def schedule(prepared, model, limits, initial, settings, collision, stop=lambda:None,
             log=lambda _:None, ik=full_pose_ik):
    """Bounded forward search, with backtracking across stroke/transfer times.

    First complete feasible schedule from fastest reference speeds and earliest starts; not a proof
    of global optimality. No group or original waypoint may be dropped.
    """
    conveyor=float(settings["conveyor"]); current=float(settings["current_x"])
    low,high=settings["x_min"],settings["x_max"]
    axis=np.asarray(settings["axis"],float); velocity=axis*conveyor
    if not (np.isfinite([conveyor,current,low,high]).all() and conveyor>=0 and low<high
            and axis.shape==(3,) and np.isclose(np.linalg.norm(axis),1.)):
        raise PlanRejected("Invalid conveyor settings")
    zeros=np.zeros_like(initial)
    attempts=0
    max_attempts=60
    def checked(plan,start):
        for t in sample_times(plan,conveyor):
            stop()
            if not collision(float(start+t),plan["spline"](t)):
                raise PlanRejected(f"Moving scene rejected state at {start+t:.4f}s")
    def search(index,t,q,v,a,phases):
        nonlocal attempts
        stop()
        if index==len(prepared):
            # Finish with spray off and a complete, dynamically bounded stop.
            for d in (.25,.5,1.,2.,4.):
                try:
                    final=transfer(model,limits,q,v,a,q,zeros,zeros,d)
                    checked(final,t)
                    return phases+[(t,final,None)]
                except PlanRejected: continue
            return None
        item=prepared[index]; x=item["x"]
        for speed,ref in item["variants"]:
            candidate=dict(item,speed=speed)
            duration=ref["duration"]
            if conveyor==0:
                if not low<=current<=high: raise PlanRejected("Stationary product is outside configured work area")
                if abs(current-x)>1e-8:
                    raise PlanRejected("Zero conveyor speed cannot reach a different confirmed X")
                starts=[t+d for d in (.25,.5,1.,2.,4.,8.)]
            else:
                earliest=max(t+.25,(low-current)/conveyor)
                latest=(high-current)/conveyor-duration
                if earliest>latest: continue
                preferred=(x-current)/conveyor
                center=preferred-duration/2
                # Use configured scan resolution for nearby proposals, as well as
                # the confirmed position and window endpoints.
                step=max(.05,settings["resolution"]/conveyor)
                candidates=[earliest,t+.5,t+1.,t+2.,t+4.,preferred,preferred-step,preferred+step,center,center-step,center+step,latest]
                starts=sorted(set(round(float(s),9) for s in candidates if earliest-1e-9<=s<=latest+1e-9))
            for start in starts:
                stop()
                if (start-t)*max(100.,conveyor/.001)>30000: continue
                if attempts>=max_attempts: return None
                attempts+=1
                log(f"[AT4] group {item['group']} stroke {item['stroke']} target {speed*1000:.1f} mm/s start {start:.3f}s X={current+conveyor*start:.6f}m")
                try:
                    paint=paint_candidate(ref,item["poses"],item["check"],model,limits,
                        axis*(current+conveyor*start-x),velocity,stop,ik)
                    s=paint["spline"]
                    lead=transfer(model,limits,q,v,a,s(0.),s(0.,1),s(0.,2),start-t)
                    checked(lead,t); checked(paint,start)
                except PlanRejected as exc:
                    log(f"[AT4] rejected: {exc}")
                    continue
                end=start+duration
                result=search(index+1,end,s(duration),s(duration,1),s(duration,2),
                              phases+[(t,lead,None),(start,paint,candidate)])
                if result is not None: return result
        return None
    if not prepared: raise PlanRejected("No complete source strokes")
    result=search(0,0.,np.asarray(initial),zeros,zeros,[])
    if result is None:
        raise PlanRejected(f"No complete moving schedule found in {attempts} bounded attempts; not proof of infeasibility")
    return result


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
