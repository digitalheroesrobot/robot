"""ATX-window constrained moving paint scheduling; uses existing AT4 validators."""
import itertools
import math
import time
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from AT4_Planner import (surface_check,paint_candidate,transfer,sample_times,
                         full_pose_ik,check_bounds,PlanRejected)
from Painting_Timing import retime_paint,validate_paint_geometry,validation_samples
from Compute_Backend import axial_gpu_seed_batch,get_backend
from Painting_Dynamics import optimize_configurations


def speed_candidates(length,seconds,minimum,maximum):
    """Cruise must leave room for ramps; average is only a lower bound."""
    if not np.isfinite([length,seconds,minimum,maximum]).all() or length<=0 or seconds<=0 or not 0<minimum<=maximum:
        return []
    average=length/seconds
    if average>=maximum: return []
    return sorted(set([maximum]+([.98*maximum] if .98*maximum>max(average,minimum) else [])+[max(minimum,average*f) for f in (1.06,1.15,1.3,1.5,1.8,2.2)
                                  if max(minimum,average*f)<=maximum]))


def stroke_orders(points):
    """Reverse open strokes and rotate closed loops without adding/removing knots."""
    n=len(points)
    closed=n>=4 and np.linalg.norm(np.asarray(points[0]["nozzle_mm"])-points[-1]["nozzle_mm"])<1e-5
    if not closed:
        yield list(range(n)); yield list(range(n-1,-1,-1)); return
    core=list(range(n-1))
    for shift in dict.fromkeys([0,(n-1)//4,(n-1)//2,3*(n-1)//4]):
        forward=core[shift:]+core[:shift]
        yield forward+[forward[0]]
        reverse=[forward[0]]+list(reversed(forward[1:]))
        yield reverse+[reverse[0]]


def reference_path(stroke,order,xref,request,model,backend,stop):
    """ATX joint hints at a verified station; recompute exact dense IK."""
    points=[stroke["points"][i] for i in order]
    base=np.asarray(request["base"],float).copy()
    settings=request["settings"]; axis=np.asarray(settings["axis"])
    base[:3,3]+=axis*(xref-settings["current_x"])
    local=np.asarray([p["nozzle_mm"] for p in points],float)
    xyz=local@base[:3,:3].T/1000.+base[:3,3]
    orientations=base[:3,:3]@Rotation.from_quat([p["quat_xyzw"] for p in points]).as_matrix()
    catalogue=request["catalogue"]
    station=next(s for s in catalogue["stations"] if abs(s["x_m"]-xref)<1e-9)
    matching=[r for r in station["solutions"] if catalogue["poses"][r["pose_index"]]["group_id"]==stroke["group"]
              and catalogue["poses"][r["pose_index"]]["surface_id"]==stroke["surface"]]
    if not matching: raise PlanRejected("No ATX joint hints for this surface at reference X")
    tree=cKDTree([catalogue["poses"][r["pose_index"]]["nozzle_mm"] for r in matching])
    hints=np.asarray([matching[i]["joints_rad"] for i in tree.query(local)[1]])
    hints=np.clip(hints,model.lower,model.upper)
    gpu=axial_gpu_seed_batch(model,xyz,orientations,hints,backend,stop)
    q=[]; poses=[]
    for i,(p,r) in enumerate(zip(xyz,orientations)):
        stop()
        seeds=([q[-1]] if q else [])+([gpu[i]] if len(gpu)==len(xyz) else [])+[hints[i]]
        seeds+=list(model.seeds(hints[i],4))
        for seed in seeds:
            candidate=model.solve(p,r,np.clip(seed,model.lower+1e-9,model.upper-1e-9))
            if candidate is None: continue
            joints=np.asarray(candidate[0])
            actual,rot,*_=model.fk(joints)
            if (not np.isfinite(joints).all() or np.any(joints<model.lower) or np.any(joints>model.upper)
                    or np.linalg.norm(actual-p)>1e-5 or np.linalg.norm(rot[:,2]-r[:,2])>1e-4
                    or (q and np.max(np.abs(joints-q[-1]))>np.deg2rad(15))): continue
            q.append(joints); poses.append(np.r_[actual,Rotation.from_matrix(rot).as_quat()]); break
        else: raise PlanRejected(f"Dense reference IK/continuity failed at knot {i+1}")
    source=[dict(nozzle_point_product=p["nozzle_mm"],surface_point_product=p["surface_mm"],
        quaternion_product_xyzw=p["quat_xyzw"],face_index=p["face"],
        surface_point_source="INTERNAL_BORE_SURFACE" if stroke.get("internal") else "RECORDED") for p in points]
    check=surface_check(dict(poses=poses),source,base,.001,settings["nominal_mm"],
                        settings["tilt_deg"],model,stop)
    return np.asarray(q),np.asarray(poses),check



def certified_reference(qref, poses, check, model, limits, speed, maximum, stop, log):
    """Keep requested cruise; recover a smooth redundant joint path if needed.

    The optimizer may select axial roll, but not move the original TCP or
    spray axis. The original source-surface validator still checks every
    retimed sample; the moving candidate and live scene are checked later.
    """
    poses=np.asarray(poses,float)
    def certify(q,selected):
        def geometry(plan):
            if plan is None:raise PlanRejected("Empty paint reference")
            validate_paint_geometry(plan,model,selected,list(validation_samples(plan)),
                sample_validator=check,maximum_speed=maximum)
        ref=retime_paint(q,model,*limits[:2],paint_speed=speed,jerk=limits[2],
            geometry_check=geometry,short_stroke=len(selected)<=3,fixed_adaptive_speed=True)
        geometry(ref)
        ref["maximum_speed"]=maximum
        return ref,selected,check
    try:
        return certify(qref,poses)
    except PlanRejected as exc:
        if len(poses)<4:raise
        log(f"[ATX SPEED] {speed*1000:.2f} mm/s reference rejected: {exc}; smoothing joint path")
    targets=[SimpleNamespace(row_index=i,x=p[0],y=p[1],z=p[2],
        qx=p[3],qy=p[4],qz=p[5],qw=p[6]) for i,p in enumerate(poses)]
    accepted=[]
    def validate(q,selected,_distance,_radius):
        accepted.append(certify(q,selected))
    optimize_configurations(model,targets,poses,qref,{},*limits[:2],speed,0.,180.,
        stop=stop,budget=4.,candidate_validator=validate,
        log=lambda message:log(f"[ATX SPEED] {message}"))
    if not accepted:raise PlanRejected("No certified smoothed painting reference")
    return accepted[-1]


def reference_stations(candidates,lo,hi):
    """Try the centre first, then the earliest and latest sampled stations."""
    return list(dict.fromkeys([min(candidates,key=lambda x:abs(x-(lo+hi)/2)),
                                min(candidates),max(candidates)]))


def schedule(request,model,limits,initial,collision,*,stop=lambda:None,log=print,
             backend=None,reference_builder=reference_path,ik=full_pose_ik,budget_s=300.,max_attempts=100):
    """Complete schedule or fail; all strokes inside their own sampled group window."""
    settings=request["settings"]
    conveyor=settings["conveyor"]; low=settings["x_min"]; high=settings["x_max"]
    minimum=settings["min_speed"]; maximum=settings["max_speed"]
    axis=np.asarray(settings["axis"],float)
    if not (np.isfinite([conveyor,low,high,minimum,maximum]).all() and conveyor>0 and low<high
            and .05<=minimum<=maximum<=.3 and np.isclose(np.linalg.norm(axis),1.)):
        raise PlanRejected("Invalid approved moving painting settings")
    backend=backend or get_backend()
    start_time=time.monotonic()
    attempts=0; cache={}; timing_cache={}; last="no feasible timing window"
    groups=request["groups"]
    by_group={int(g["group"]):g for g in groups}
    if not groups or len(by_group)!=len(groups): raise PlanRejected("Missing or duplicate groups")
    if sum(len(g["strokes"]) for g in groups)>128:raise PlanRejected("Adaptive scheduler stroke budget exceeded; split job")
    for g in groups:
        if not g["strokes"] or not g["windows"]: raise PlanRejected("Every group needs a nonempty ATX window and source strokes")
    def guard():
        stop()
        if time.monotonic()-start_time>budget_s or attempts>max_attempts:
            raise PlanRejected(f"ATX adaptive search budget exhausted after {attempts} attempts; no complete schedule")
    def check_collision(plan,x):
        for t in sample_times(plan,conveyor):
            guard()
            if not collision(x+conveyor*float(t),plan["spline"](t)):
                raise PlanRejected(f"Moving collision/state rejected at X={x+conveyor*t:.6f}")
    zeros=np.zeros_like(initial)
    def get_ref(stroke,order,x):
        key=(stroke["id"],tuple(order),x)
        if key not in cache:
            try:
                cache[key]=reference_builder(stroke,order,x,request,model,backend,guard)
            except PlanRejected as exc:
                cache[key]=str(exc)
                log(f"[ATX SPEED] reference rejected at X={x:.6f}: {exc}")
        if isinstance(cache[key],str):raise PlanRejected(cache[key])
        return cache[key]
    def get_timing(stroke,order,x,speed):
        key=(stroke["id"],tuple(order),x,speed)
        if key not in timing_cache:
            try:
                qref,poses,check=get_ref(stroke,order,x)
                timing_cache[key]=certified_reference(qref,poses,check,model,limits,
                    speed,maximum,guard,log)
            except PlanRejected as exc:
                timing_cache[key]=str(exc)
                log(f"[ATX SPEED] stationary timing rejected at X={x:.6f}, {speed*1000:.2f} mm/s: {exc}")
        if isinstance(timing_cache[key],str):raise PlanRejected(timing_cache[key])
        return timing_cache[key]
    def finish(x,q,v,a,phases):
        nonlocal last
        for d in (.25,.5,1.,2.,4.):
            guard()
            if x+conveyor*d>high+1e-9: continue
            try:
                p=transfer(model,limits,q,v,a,q,zeros,zeros,d)
                check_collision(p,x)
                return phases+[(x,p,None)]
            except PlanRejected as exc: last=str(exc)
        return None
    def search(order,gi,si,window,x,q,v,a,phases):
        nonlocal attempts,last
        guard()
        if gi==len(order): return finish(x,q,v,a,phases)
        group=by_group[order[gi]]
        if window is None:
            for lo,hi in group["windows"]:
                lo=max(lo,low); hi=min(hi,high)
                if hi<=max(lo,x): continue
                res=search(order,gi,0,(lo,hi),x,q,v,a,phases)
                if res is not None:return res
            return None
        if si==len(group["strokes"]): return search(order,gi+1,0,None,x,q,v,a,phases)
        lo,hi=window
        stroke=group["strokes"][si]
        remaining=sum(s["length_mm"] for s in group["strokes"][si:])/1000.
        remaining_transfers=.25*(len(group["strokes"])-si-1)
        # Nearest confirmed sampled station, not an interpolated IK catalogue.
        required=set(group.get("required_pose_indices",
            [i for i,p in enumerate(request["catalogue"]["poses"]) if p["group_id"]==group["group"]]))
        candidates=[s["x_m"] for s in request["catalogue"]["stations"] if lo-1e-9<=s["x_m"]<=hi+1e-9
                    and required and required.issubset({r["pose_index"] for r in s["solutions"]})]
        if not candidates:return None
        tested_starts=set()
        for lead in (.25,.5,1.,2.,4.,8.):
            guard()
            start=max(lo,x+conveyor*lead); duration=(start-x)/conveyor
            if start in tested_starts:continue
            tested_starts.add(start)
            available=(hi-start)/conveyor-remaining_transfers
            speeds=speed_candidates(remaining,available,minimum,maximum)
            if not speeds:continue
            for knot_order in stroke_orders(stroke["points"]):
                for xref in reference_stations(candidates,lo,hi):
                    guard()
                    if isinstance(cache.get((stroke["id"],tuple(knot_order),xref)),str):continue
                    for speed in speeds:
                        guard()
                        key=(stroke["id"],tuple(knot_order),xref,speed)
                        # A stationary timing failure cannot be repaired by
                        # repeating the same path at a different conveyor start.
                        if isinstance(cache.get(key[:3]),str):break
                        if isinstance(timing_cache.get(key),str):continue
                        attempts+=1;guard()
                        try:
                            ref,poses,check=get_timing(stroke,knot_order,xref,speed)
                            end=start+conveyor*ref["duration"]
                            if end>hi+1e-9:raise PlanRejected("Actual ramp-aware duration exceeds ATX window")
                            paint=paint_candidate(ref,poses,check,model,limits,axis*(start-xref),axis*conveyor,guard,ik,log)
                            s=paint["spline"]
                            lead_plan=transfer(model,limits,q,v,a,s(0.),s(0.,1),s(0.,2),duration)
                            check_collision(lead_plan,x); check_collision(paint,start)
                            covered=sorted({i for p in stroke["points"] for i in p.get("atx_pose_ids",[])})
                            item=dict(group=stroke["group"],stroke=stroke["id"],speed=speed,rows=len(poses),
                                covered_pose_ids=covered,source_stroke=stroke.get("source_stroke",stroke["id"]),
                                length_mm=stroke["length_mm"],window=[lo,hi],reference_x_m=xref,
                                direction="forward" if knot_order[1]-knot_order[0] in (1,2-len(stroke["points"])) else "reverse")
                            log(f"[ATX SPEED] group {group['group']} stroke {stroke['id']} passed X={start:.6f}–{end:.6f}, {speed*1000:.2f} mm/s")
                        except PlanRejected as exc:
                            last=str(exc);log(f"[ATX SPEED] rejected: {exc}");continue
                        res=search(order,gi,si+1,window,end,s(paint["duration"]),s(paint["duration"],1),s(paint["duration"],2),
                                   phases+[(x,lead_plan,None),(start,paint,item)])
                        if res is not None:return res
        return None
    original=sorted(by_group,key=lambda i:min(w[1] for w in by_group[i]["windows"]))
    orders=[tuple(original)]
    if len(original)<=5:
        orders+=list(itertools.islice((o for o in itertools.permutations(original) if o!=tuple(original)),11))
    else:orders.append(tuple(reversed(original)))
    for order in orders:
        first=by_group[order[0]]
        for lo,_ in first["windows"]:
            for lead in (1.,2.,4.,.5,8.):
                guard()
                origin=max(low,lo-conveyor*lead)
                result=search(order,0,0,None,origin,np.asarray(initial),zeros,zeros,[])
                if result is not None:
                    phases=[((x-origin)/conveyor,p,item) for x,p,item in result]
                    return phases,dict(settings,current_x=origin)
    raise PlanRejected(f"No complete ATX adaptive moving schedule in {attempts} attempts: {last}; not proof of infeasibility")


def schedule_partial(request,model,limits,initial,collision,*,stop=lambda:None,log=print,
                     budget_s=300.,**kwargs):
    """Try all proposed fragments, then bounded subsets; each is a full safe job.

    Never return a prefix of a failed schedule: all lead, between-stroke and
    terminal spray-off transfers must pass the same schedule() certification.
    """
    if not request.get("partial_mode"):
        return schedule(request,model,limits,initial,collision,stop=stop,log=log,budget_s=budget_s,**kwargs)
    started=time.monotonic()
    groups=request["groups"]
    def group_score(g):
        ids={i for s in g["strokes"] for p in s["points"] for i in p.get("atx_pose_ids",[])}
        return len(ids),sum(s["length_mm"] for s in g["strokes"])
    ranked=sorted(groups,key=group_score,reverse=True)
    # Keep bounded hypotheses, favor highest anchor count and total length.
    subsets=[ranked]
    if len(ranked)>1:
        subsets.extend([ranked[:n] for n in dict.fromkeys([max(1,len(ranked)//2),min(4,len(ranked)-1)]) if n<len(ranked)])
        subsets.extend([[g] for g in ranked[:8]])
    best=None;best_score=(-1,-1.);last="No successful candidate"
    seen=set()
    for i,subset in enumerate(subsets):
        stop()
        key=tuple(sorted(g["group"] for g in subset))
        if key in seen:continue
        seen.add(key)
        remaining=budget_s-(time.monotonic()-started)
        if remaining<=0:break
        allowance=remaining if len(subsets)==1 else min(remaining,max(1.,budget_s*(.4 if i==0 else .6/max(1,len(subsets)-1))))
        try:
            phases,chosen=schedule(dict(request,groups=subset),model,limits,initial,collision,
                stop=stop,log=log,budget_s=allowance,**kwargs)
        except PlanRejected as exc:
            last=str(exc);log(f"[ATX SPEED] Partial subset rejected: {last}");continue
        ids={i for _,_,item in phases if item for i in item.get("covered_pose_ids",[])}
        score=(len(ids),sum(item["length_mm"] for _,_,item in phases if item))
        if score>best_score:
            best_score=score;best=(phases,chosen)
        if i==0:break # every candidate scheduled successfully
    if best is None:raise PlanRejected(f"No fully validated partial schedule: {last}")
    return best
