"""Robot 1 automatic conveyor planning: numerical hypotheses, not motion authority.

All lengths are metres internally, except the product-local standard stroke points.
Never modifies a ROS scene, publishes joint commands, or produces execution CSVs.
"""
from dataclasses import replace
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline, BPoly
from Painting_Timing import PlanRejected, validate_bounds
from Fixed_X_Candidates import bore_speed_candidates

from Painting_Workspace import (Target, geometry_envelope, grid, coarse_order,
                                workspace_candidate, screen_motion)
from Conveyor_Search import relative_times
from Compute_Backend import get_backend, axial_gpu_seed_batch

STATUS = "MOVING_NUMERICAL_PREVIEW_ONLY"


def _matrix(value):
    a=np.asarray(value,dtype=float)
    if (a.shape!=(4,4) or not np.isfinite(a).all() or
            not np.allclose(a[3],[0,0,0,1],atol=1e-9) or
            not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-8) or
            abs(np.linalg.det(a[:3,:3])-1)>1e-8):
        raise ValueError("Invalid rigid product/robot pose")
    return a


def source_groups(strokes, product, robot):
    """Preserve every original stroke, point, surface and traversal direction."""
    product,robot=_matrix(product),_matrix(robot)
    transform=np.linalg.inv(robot)@product
    groups=[]; row=0
    for i,stroke in enumerate(strokes):
        targets=[]
        for point in stroke["points"]:
            row+=1
            p=transform[:3,:3]@(np.asarray(point["nozzle"],float)/1000.)+transform[:3,3]
            q=Rotation.from_matrix(transform[:3,:3]@Rotation.from_quat(point["quat"]).as_matrix()).as_quat()
            if not np.isfinite(p).all():
                raise ValueError("Invalid source nozzle point")
            targets.append(Target(row,*map(float,p),*map(float,q),str(i+1)))
        if len(targets)<2:
            raise ValueError("A conveyor stroke needs at least two source samples")
        groups.append(dict(stroke_index=i,patch_id=int(stroke["patch_id"]),pattern=stroke.get("pattern",""),
                           first=0,last=len(targets)-1,targets=targets))
    return groups, float(product[0,3]), np.linalg.inv(robot)[:3,:3]@np.array([1.,0.,0.])


def split_group(group):
    """Only open non-circular exterior strokes; share the boundary, never omit an edge."""
    targets=group["targets"]
    pattern=group["pattern"]
    if (len(targets)<5 or pattern.startswith("internal_") or "circle" in pattern or
            np.linalg.norm(np.array([targets[0].x,targets[0].y,targets[0].z])-
                           [targets[-1].x,targets[-1].y,targets[-1].z])<1e-6):
        return []
    mid=len(targets)//2
    return [dict(group,last=group["first"]+mid,targets=targets[:mid+1]),
            dict(group,first=group["first"]+mid,targets=targets[mid:])]


def _shift(targets, times, x, reference, direction, speed):
    return [replace(t,x=float(t.x+d[0]),y=float(t.y+d[1]),z=float(t.z+d[2]))
            for t,d in zip(targets,(x-reference+speed*times)[:,None]*direction)]


def _candidate_samples(lo,hi,step,reference):
    points=grid(lo,hi,step,reference)
    # Include exact geometric window boundaries, including sub-grid windows.
    return sorted(set([lo,hi,*points]))


def _sample_order(points,reference,step):
    coarse=coarse_order(points,reference,step)
    # Remaining coarse-to-fine ordering: prioritize around an earlier broad
    # sample without inferring that an untested neighbor has passed.
    used=set(coarse)
    return coarse+[p for p in points if p not in used]


def search_windows(model,group,seed,velocity,acceleration,*,reference,direction,speed,
                   painting_speed,spacing,xmin,xmax,step,budget,stop,progress,
                   backend,jerk=None,solver=workspace_candidate,max_candidates=8):
    targets=group["targets"]
    xyz=np.array([[t.x,t.y,t.z] for t in targets])
    if np.any(np.linalg.norm(np.diff(xyz,axis=0),axis=1)<1e-8):
        return [],"DEGENERATE_SOURCE_SEGMENT"
    rel=relative_times(targets,painting_speed,spacing)
    travel=float(rel[-1]*speed)
    envelope=geometry_envelope(model,targets,rel,direction,speed,reference)
    if envelope is None:
        return [],"NO_NOMINAL_GEOMETRIC_WINDOW"
    lo,hi=max(xmin,envelope[0]),min(xmax-travel,envelope[1])
    if hi<lo:
        return [],"NO_NOMINAL_WINDOW_IN_CONFIGURED_RANGE"
    deadline=time.monotonic()+budget
    if speed == 0 and not lo <= reference <= hi:
        return [],"NO_NOMINAL_WINDOW_IN_CONFIGURED_RANGE"
    points=[reference] if speed == 0 else _candidate_samples(lo,hi,step,reference)
    order=_sample_order(points,reference,step)
    candidates=[]; tested=set(); timed_out=False; warm=None; gpu_seeds={}
    # Reuse existing optional CUDA numerical proposal machinery for a batch
    # of independent X positions. Every proposal is refined by CPU IK and
    # undergoes the existing connected path and dynamic screen.
    if backend.cp is not None and len(order)>=4 and budget>=.2:
        stop()
        broad=order[:min(64,len(order))]
        first=targets[0]
        base=np.array([first.x,first.y,first.z])
        positions=base+(np.asarray(broad)-reference)[:,None]*direction
        orient=Rotation.from_quat([first.qx,first.qy,first.qz,first.qw]).as_matrix()
        proposals=axial_gpu_seed_batch(model,positions,np.broadcast_to(orient,(len(broad),3,3)),
                     np.broadcast_to(seed,(len(broad),len(seed))).copy(),backend,stop)
        if len(proposals)==len(broad):
            gpu_seeds=dict(zip(broad,proposals))
    while order and len(candidates)<max_candidates:
        stop()
        if time.monotonic()>=deadline:
            timed_out=True; break
        x=order.pop(0)
        if x in tested: continue
        tested.add(x)
        shifted=_shift(targets,rel,x,reference,direction,speed)
        initial=gpu_seeds.get(x,warm if warm is not None else seed)
        path=None
        try:
            path,_=solver(model,shifted,rel,initial,velocity,acceleration,stop,
                          min(deadline,time.monotonic()+3.),dynamic_only=True)
            if path is None and x in gpu_seeds and time.monotonic()<deadline:
                path,_=solver(model,shifted,rel,seed,velocity,acceleration,stop,
                              min(deadline,time.monotonic()+3.),dynamic_only=True)
        except TimeoutError:
            timed_out=True
        if path is None:
            continue
        motion=screen_motion(path,rel,velocity,acceleration)
        if motion["dynamic_status"]!="DYNAMIC_PASS":
            continue
        q=np.asarray([item[0] for item in path],float)
        if (q.shape!=(len(targets),len(seed)) or not np.isfinite(q).all() or
                np.any(q<model.lower) or np.any(q>model.upper)):
            continue
        # Additional conservative polynomial limit screen; no robot controller
        # has accepted this interpolation or its moving-frame paint corridor.
        try:
            spline=BPoly.from_power_basis(CubicSpline(rel,q))
            validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk,
                            subdivide_derivatives=True)
        except (PlanRejected,ValueError):
            continue
        margin=float(np.min(np.minimum(q-model.lower,model.upper-q)/(model.upper-model.lower)))
        warm=q[0]
        candidates.append(dict(start_x=float(x),end_x=float(x+travel),duration_s=float(rel[-1]),
            speed_mm_s=float(painting_speed*1000),margin=margin,start_q=q[0],end_q=q[-1],
            velocity_limit_ratio=motion["velocity_limit_ratio"],acceleration_limit_ratio=motion["acceleration_limit_ratio"]))
        progress(f"[AUTO X] Surface {group['patch_id']} stroke {group['stroke_index']+1}: "
                 f"{len(targets)}/{len(targets)} numerical samples, X={x:.4f}–{x+travel:.4f} m")
        # Keep broad opportunities and additionally refine the current successful region.
        neighbors=sorted((p for p in points if p not in tested and abs(p-x)<=.010+1e-10),key=lambda p:abs(p-x))
        order=list(dict.fromkeys(order[:2]+neighbors+order[2:]))
    if candidates:
        return candidates,"NUMERICAL_CANDIDATES"
    return [],"SEARCH_BUDGET_OR_TIMEOUT" if timed_out else "NO_NUMERICAL_CANDIDATE_FOUND"


def schedule(groups, *, seed, velocity, speed, entry_x, stop=lambda:None, beam_width=20):
    """Bounded global beam search, not greedy independent X selection.

    Joint-rate transfer times are necessary lower bounds ONLY. Actual moving
    collision-aware transfer and continuous timing remain unvalidated.
    Preserve original stroke order on a patch, but allow inter-patch ordering.
    """
    n=len(groups)
    states=[((),frozenset(),(float(entry_x) if speed else 0.),np.asarray(seed),0.,1.)]
    best=states[0]
    def key(state):
        sequence,done,end,q,_,margin=state
        # Maximize covered source edges first, then count, earliest finish and margin.
        edges=sum(groups[i]["last"]-groups[i]["first"] for i in done)
        return (-edges,-len(done),end,-margin)
    predecessor={}
    for i,g in enumerate(groups):
        if g["candidates"]:
            predecessor[i]=next((k for k in range(i-1,-1,-1)
                if groups[k]["patch_id"]==g["patch_id"] and groups[k]["candidates"]),None)
    deadline=time.monotonic()+3.
    for _ in range(n):
        stop()
        if time.monotonic()>=deadline: break
        expanded=[]
        for seq,done,end,q,_,margin in states:
            stop()
            if time.monotonic()>=deadline: break
            for i,g in enumerate(groups):
                if i in done or not g["candidates"]: continue
                if predecessor[i] is not None and predecessor[i] not in done:
                    continue
                for candidate in g["candidates"]:
                    transfer=float(np.max(np.abs(candidate["start_q"]-q)/velocity))
                    if speed == 0:
                        if not np.isclose(candidate["start_x"],entry_x,atol=1e-9,rtol=0):
                            continue
                        candidate=dict(candidate,start_s=end+transfer,end_s=end+transfer+candidate["duration_s"])
                        finish=candidate["end_s"]
                    else:
                        if candidate["start_x"]+1e-9 < end+speed*transfer:
                            continue
                        finish=candidate["end_x"]
                    expanded.append((seq+((i,candidate,transfer),),done|{i},finish,
                                     candidate["end_q"],transfer,min(margin,candidate["margin"])))
            if len(expanded)>beam_width*10:
                expanded.sort(key=key)
                expanded=expanded[:beam_width]
        if not expanded: break
        expanded.sort(key=key)
        # Retain multiple timings and end groups; do not collapse different IK seeds.
        states=expanded[:beam_width]
        if key(states[0])<key(best): best=states[0]
        if len(best[1])==n: break
    return best[0],best[1]


def plan(model,strokes,product,robot,seed,velocity,acceleration,*,conveyor_speed_mm_s,
         painting_speed_mm_s,spacing_mm,x_min_m,x_max_m,resolution_mm=5.,
         budget_s=110.,jerk=None,stop=lambda:None,progress=lambda _:None,backend=None,solver=workspace_candidate):
    groups,reference,direction=source_groups(strokes,product,robot)
    seed=np.asarray(seed,float); velocity=np.asarray(velocity,float); acceleration=np.asarray(acceleration,float)
    settings=np.array([conveyor_speed_mm_s,painting_speed_mm_s,spacing_mm,resolution_mm,budget_s],float)
    if (not np.isfinite(settings).all() or settings[0]<0 or np.any(settings[1:]<=0) or
            not np.isfinite([x_min_m,x_max_m]).all() or x_min_m>=x_max_m or
            seed.shape!=(7,) or velocity.shape!=seed.shape or acceleration.shape!=seed.shape or
            not all(np.isfinite(v).all() for v in (seed,velocity,acceleration)) or
            np.any(velocity<=0) or np.any(acceleration<=0) or
            np.any(seed<model.lower) or np.any(seed>model.upper)):
        raise ValueError("Invalid conveyor search settings or measured Robot 1 state")
    if jerk is not None:
        jerk=np.asarray(jerk,float)
        if jerk.shape!=seed.shape or np.any(np.isnan(jerk)) or np.any(jerk<=0):
            raise ValueError("Invalid enabled joint jerk limits")
    speed,painting_speed,spacing,step=settings[:4]/1000.
    backend=get_backend() if backend is None else backend
    gpu_before=backend.gpu_calls
    deadline=time.monotonic()+budget_s
    queue=list(groups); evaluated=[]; split_count=0
    while queue:
        stop()
        group=queue.pop(0)
        remaining=deadline-time.monotonic()
        candidates=[]; reason="UNTESTED_SEARCH_BUDGET"
        if remaining>0:
            # Fair budget across all outstanding strokes, not a long scan on the first.
            allocation=min(15.,remaining/max(1,len(queue)+1))
            # Preserve the configured-first bore-only speed policy.
            speeds=list(bore_speed_candidates(painting_speed_mm_s)) if group["pattern"].startswith("internal_") else [painting_speed_mm_s]
            group_deadline=time.monotonic()+allocation
            for index,trial in enumerate(speeds):
                remaining_group=group_deadline-time.monotonic()
                if remaining_group<=0: break
                candidates,reason=search_windows(model,group,seed,velocity,acceleration,
                    reference=reference,direction=direction,speed=speed,painting_speed=trial/1000.,
                    spacing=spacing,xmin=x_min_m,xmax=x_max_m,step=step,
                    budget=remaining_group/max(1,len(speeds)-index),
                    stop=stop,progress=progress,backend=backend,jerk=jerk,solver=solver)
                if candidates: break
        if not candidates and reason in ("NO_NOMINAL_GEOMETRIC_WINDOW","NO_NOMINAL_WINDOW_IN_CONFIGURED_RANGE","NO_NUMERICAL_CANDIDATE_FOUND"):
            children=split_group(group)
            if children and split_count<2*len(groups):
                split_count+=1; queue=children+queue; continue
        evaluated.append(dict(group,candidates=candidates,reason=reason))
    sequence,done=schedule(evaluated,seed=seed,velocity=velocity,speed=speed,entry_x=x_min_m if speed else reference,stop=stop)
    def public(g):
        return {k:g[k] for k in ("stroke_index","patch_id","pattern","first","last")}
    planned=[]
    for i,c,transfer in sequence:
        g=evaluated[i]
        planned.append(dict(public(g),**{k:float(v) for k,v in c.items() if k not in ("start_q","end_q","start_s","end_s")},
            waypoint_count=g["last"]-g["first"]+1,transfer_lower_bound_s=transfer,
            start_s=(c["start_x"]-x_min_m)/speed if speed else c["start_s"],
            end_s=(c["end_x"]-x_min_m)/speed if speed else c["end_s"],
            candidate_count=len(g["candidates"])))
    unresolved=[dict(public(g),reason=g["reason"] if not g["candidates"] else "NO_COMPLETE_FORWARD_SCHEDULE_FOUND",
                     candidate_count=len(g["candidates"])) for i,g in enumerate(evaluated) if i not in done]
    # Split boundary is counted once, using original source identifiers.
    rows={t.row_index for i in done for t in evaluated[i]["targets"]}
    total=sum(len(g["targets"]) for g in groups)
    return dict(status=STATUS,robot="robot1",analysis_only=True,
        collision_status="MOVING_PRODUCT_COLLISIONS_AND_TRANSFERS_NOT_VALIDATED",
        certification_status="ANALYSE_TRAJECTORY_2_MOVING_VALIDATION_REQUIRED",
        dynamics_status="NUMERICAL_POLYNOMIAL_LIMIT_SCREEN_ONLY",
        complete_numerical_schedule=bool(planned) and not unresolved,
        reference_x_m=reference,entry_x_m=float(x_min_m if speed else reference),exit_x_m=float(x_max_m if speed else reference),
        conveyor_speed_mm_s=float(conveyor_speed_mm_s),painting_speed_mm_s=float(painting_speed_mm_s),
        search_budget_s=float(budget_s),elapsed_s=float(budget_s-(deadline-time.monotonic())),
        backend=backend.name,gpu_calls=backend.gpu_calls-gpu_before,groups=planned,unresolved=unresolved,
        source_waypoints=total,scheduled_source_waypoints=len(rows),
        planned_edges=sum(evaluated[i]["last"]-evaluated[i]["first"] for i in done),
        source_edges=sum(len(g["targets"])-1 for g in groups))
