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
                   backend,jerk=None,solver=workspace_candidate,max_candidates=8,launch_x=None):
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
    if launch_x is not None:
        if not lo-1e-10 <= launch_x <= hi+1e-10 or (speed==0 and abs(launch_x-reference)>1e-10):
            return [],"NO_NOMINAL_WINDOW_IN_CONFIGURED_RANGE"
        points=[float(launch_x)]
    else:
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
                          min(deadline,time.monotonic()+(12. if launch_x is not None else 3.)),dynamic_only=True)
            if path is None and x in gpu_seeds and time.monotonic()<deadline:
                path,_=solver(model,shifted,rel,seed,velocity,acceleration,stop,
                              min(deadline,time.monotonic()+(12. if launch_x is not None else 3.)),dynamic_only=True)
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
         budget_s=110.,jerk=None,stop=lambda:None,progress=lambda _:None,backend=None,solver=workspace_candidate,
         painting_groups=None,coverage_evidence=None):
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
    if painting_groups is not None:
        return grouped_plan(model,groups,seed,velocity,acceleration,reference=reference,direction=direction,
            speed=speed,paint_speed=painting_speed,spacing=spacing,xmin=x_min_m,xmax=x_max_m,step=step,
            budget=budget_s,jerk=jerk,stop=stop,progress=progress,backend=backend,solver=solver,
            assignments=painting_groups,coverage_evidence=coverage_evidence)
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


class GroupCoverage:
    """Independent, area-weighted geometric sample union for assigned surfaces.

    These are the existing spray cone/visibility/gun/standoff samples, not a
    collision certificate. Each assigned sample is credited at most once.
    """
    def __init__(self, evidence, strokes, assignments):
        self.assignments=assignments
        self.strokes=strokes
        self.weights=None
        if evidence is not None:
            import base64,zlib
            def unpack(value):
                return zlib.decompress(base64.b64decode(value,validate=True))
            self.weights=np.frombuffer(unpack(evidence["weights"]),dtype="<f8")
            patches=np.frombuffer(unpack(evidence["patches"]),dtype="<i8")
            if (len(self.weights)!=len(patches) or not len(patches) or
                    not np.isfinite(self.weights).all() or np.any(self.weights<=0) or
                    len(evidence["hits"])!=len(strokes) or
                    not set(map(int,np.unique(patches)))<=set(assignments)):
                raise ValueError("Invalid geometric group coverage evidence")
            self.masks=[np.isin(patches,[k for k,v in assignments.items() if v==gid])
                        for gid in sorted(set(assignments.values()))]
            self.mask_by_gid=dict(zip(sorted(set(assignments.values())),self.masks))
            self.hits=[]
            for value in evidence["hits"]:
                packed=np.frombuffer(unpack(value),dtype=np.uint8)
                if len(packed)!=(len(patches)+7)//8:
                    raise ValueError("Invalid stroke coverage mask")
                self.hits.append(packed)
            self.area={gid:float(self.weights[mask].sum()) for gid,mask in self.mask_by_gid.items()}
        else:
            # Numerical-only callers may omit geometric evidence. Never
            # label edge count as painted area.
            self.area={gid:None for gid in set(assignments.values())}

    def score(self,gid,indices):
        if self.weights is None:
            return float(sum(self.strokes[i]["last"]-self.strokes[i]["first"] for i in indices))
        if not indices:
            return 0.
        union=np.zeros_like(self.hits[indices[0]])
        for i in indices:
            union |= self.hits[i]
        mask=np.unpackbits(union,count=len(self.weights)).astype(bool)&self.mask_by_gid[gid]
        return float(self.weights[mask].sum())


def _group_anchors(model,strokes,reference,direction,speed,paint_speed,spacing,xmin,xmax,step,coverage,gid,backend,stop):
    """Rank a broad common-start scan by necessary geometry of whole strokes.

    A GPU/CPU screen only ranks search candidates. It never accepts a stroke.
    """
    if speed==0:
        return [reference] if xmin<=reference<=xmax else []
    windows=[]; elapsed=0.
    for g in strokes:
        stop()
        rel=relative_times(g["targets"],paint_speed,spacing)
        trials=list(bore_speed_candidates(paint_speed*1000.)) if g["pattern"].startswith("internal_") else [paint_speed*1000.]
        for trial in trials:
            timing=relative_times(g["targets"],trial/1000.,spacing)
            env=geometry_envelope(model,g["targets"],timing,direction,speed,reference)
            if env is None:
                continue
            lo=max(xmin,env[0]-elapsed*speed)
            hi=min(xmax-(elapsed+timing[-1])*speed,env[1]-elapsed*speed)
            if lo<=hi:
                idx=g["stroke_index"]
                # Ranking proxy only: independent areas can overlap; final
                # candidate score uses the exact weighted union.
                windows.append((lo,hi,max(1e-9,coverage.score(gid,[idx]))))
                break
            # A partial group can still paint this entire stroke if an
            # earlier stroke is unavailable. Include its independent window.
            lo=max(xmin,env[0]); hi=min(xmax-timing[-1]*speed,env[1])
            if lo<=hi:
                windows.append((lo,hi,max(1e-9,coverage.score(gid,[g["stroke_index"]]))))
                break
        elapsed+=rel[-1]
    if not windows:
        return []
    windows=np.array(windows,dtype=float)
    # Full configured grid only inside the union of useful geometry windows,
    # plus exact endpoints. Coarse sampling prevents huge allocations.
    lo,hi=float(windows[:,0].min()),float(windows[:,1].max())
    stride=max(step,.05, (hi-lo)/600.)
    endpoints=np.unique(windows[:,:2].ravel())
    if len(endpoints)>600:
        endpoints=endpoints[np.linspace(0,len(endpoints)-1,600).astype(int)]
    points=np.array(sorted(set([lo,hi,*endpoints,*grid(lo,hi,stride,reference)])))
    def rank(xp,block):
        x=xp.asarray(block)
        w=xp.asarray(windows)
        return (((x[:,None]>=w[:,0]-1e-10)&(x[:,None]<=w[:,1]+1e-10))*w[:,2]).sum(axis=1)
    blocks=[]
    for begin in range(0,len(points),64):
        stop()
        block=points[begin:begin+64]
        blocks.append(backend.run("painting-group X ranking",lambda:rank(np,block),lambda cp:rank(cp,block),
            size=len(block)*len(windows),check=lambda x:x.shape==block.shape and np.isfinite(x).all()))
    scores=np.concatenate(blocks)
    order=sorted(range(len(points)),key=lambda i:(-scores[i],abs(points[i]-reference),points[i]))
    # Diverse broad candidates before local refinement. Keep early/late
    # opportunities for the global group scheduler.
    anchors=[]
    for i in [order[0],0,len(points)-1,*order]:
        x=float(points[i])
        if scores[i]>0 and all(abs(x-y)>=stride*.6 for y in anchors):
            anchors.append(x)
        if len(anchors)>=6: break
    # Include a fine-grid refinement near the top ranked broad candidate.
    if anchors:
        for x in (anchors[0]-step,anchors[0]+step):
            if lo<=x<=hi and all(abs(x-y)>1e-10 for y in anchors):
                anchors.append(x)
    return anchors


def _try_group(model,gid,strokes,anchor,seed,velocity,acceleration,*,reference,direction,speed,
               paint_speed,spacing,xmin,xmax,step,deadline,coverage,backend,jerk,solver,stop,progress):
    """One contiguous time block, with separate intact spray strokes.

    Each spray-off transfer uses only a necessary joint-rate time bound.
    Re-solve a stroke at the actual later X if its approach needs more time.
    """
    entries=[]; previous_q=np.asarray(seed); end_x=anchor; end_t=0.; reasons={}
    for index,g in enumerate(strokes):
        stop(); i=g["stroke_index"]
        remaining=deadline-time.monotonic()
        if remaining<=0:
            reasons[i]="UNTESTED_GROUP_SEARCH_BUDGET"
            continue
        stroke_deadline=time.monotonic()+remaining/max(1,len(strokes)-index)
        trials=list(bore_speed_candidates(paint_speed*1000.)) if g["pattern"].startswith("internal_") else [paint_speed*1000.]
        found=None; reason="NO_NUMERICAL_CANDIDATE_FOUND"
        for k,trial in enumerate(trials):
            stop()
            remaining=stroke_deadline-time.monotonic()
            if remaining<=0:
                reason="GROUP_SEARCH_BUDGET_OR_TIMEOUT"
                break
            # Configured speed gets the largest share; fallback only if
            # this complete stroke has no candidate at that speed.
            trial_deadline=time.monotonic()+remaining*(.6 if k==0 and len(trials)>1 else 1./(len(trials)-k))
            rel=relative_times(g["targets"],trial/1000.,spacing)
            env=geometry_envelope(model,g["targets"],rel,direction,speed,reference)
            if env is None:
                reason="NO_NOMINAL_GEOMETRIC_WINDOW"
                continue
            lo=max(xmin,env[0],end_x)
            hi=min(xmax-speed*rel[-1],env[1])
            x=reference if speed==0 else lo
            while lo-1e-10<=x<=hi+1e-10 and time.monotonic()<trial_deadline:
                stop()
                options,reason=search_windows(model,g,previous_q,velocity,acceleration,
                    reference=reference,direction=direction,speed=speed,painting_speed=trial/1000.,
                    spacing=spacing,xmin=xmin,xmax=xmax,step=step,
                    budget=max(1e-6,trial_deadline-time.monotonic()),stop=stop,progress=progress,
                    backend=backend,jerk=jerk,solver=solver,max_candidates=1,launch_x=x)
                if options:
                    c=options[0]
                    transfer=float(np.max(np.abs(c["start_q"]-previous_q)/velocity)) if entries else 0.
                    required=end_x+speed*transfer
                    if speed and x+1e-9<required:
                        # Cannot move backwards or reuse IK from a wrong pose.
                        x=max(x+step,required)
                        continue
                    start_t=(x-anchor)/speed if speed else end_t+transfer
                    found=dict(c,stroke_index=i,transfer_lower_bound_s=transfer,
                               relative_start_s=start_t,relative_end_s=start_t+c["duration_s"])
                    break
                if speed==0: break
                # Nearby configured grid samples before trying another group anchor.
                # Bound this local search so one difficult stroke cannot starve others.
                x+=step
                if x>lo+max(.05,3*step): break
            if found is not None:
                break
        if found is None:
            reasons[i]=reason
            continue
        entries.append(found)
        previous_q=found["end_q"]; end_x=found["end_x"]; end_t=found["relative_end_s"]
    if not entries:
        return None,reasons
    # Group X represents the first actual spray start, not an idle search anchor.
    start=entries[0]["start_x"]
    start_offset=entries[0]["relative_start_s"]
    for c in entries:
        c["relative_start_s"]-=start_offset
        c["relative_end_s"]-=start_offset
    indices=[c["stroke_index"] for c in entries]
    return dict(gid=gid,start_x=start,end_x=entries[-1]["end_x"],
                duration_s=entries[-1]["relative_end_s"],start_q=entries[0]["start_q"],
                end_q=entries[-1]["end_q"],margin=min(c["margin"] for c in entries),
                score=coverage.score(gid,indices),entries=entries,reasons=reasons),reasons


def _schedule_painting_groups(candidates,seed,velocity,speed,entry,stop):
    """One noninterleaved block per user group; maximize area across tested schedules."""
    states=[([],frozenset(),float(entry) if speed else 0.,np.asarray(seed),0.,0,0.,1.)]
    best=states[0]
    def key(state):
        return (-state[4],-state[5],state[6],state[2],-state[7])
    end_budget=time.monotonic()+3.
    for _ in candidates:
        expanded=[]
        for seq,done,end,q,area,count,slow,margin in states:
            stop()
            if time.monotonic()>=end_budget: break
            for gid,options in candidates.items():
                if gid in done: continue
                for c in options:
                    transfer=float(np.max(np.abs(c["start_q"]-q)/velocity))
                    if speed:
                        if c["start_x"]+1e-9<end+speed*transfer: continue
                        t=(c["start_x"]-entry)/speed; finish=c["end_x"]
                    else:
                        t=end+transfer; finish=t+c["duration_s"]
                    slower=sum(1/c0["speed_mm_s"] for c0 in c["entries"])
                    expanded.append((seq+[(gid,c,t,transfer)],done|{gid},finish,c["end_q"],
                                     area+c["score"],count+len(c["entries"]),slow+slower,min(margin,c["margin"])))
            if len(expanded)>500:
                expanded=sorted(expanded,key=key)[:40]
        if not expanded: break
        states=sorted(expanded,key=key)[:40]
        if key(states[0])<key(best): best=states[0]
    return best[0]


def grouped_plan(model,strokes,seed,velocity,acceleration,*,reference,direction,speed,paint_speed,
                 spacing,xmin,xmax,step,budget,jerk,stop,progress,backend,solver,assignments,coverage_evidence):
    if not isinstance(assignments,dict) or not assignments:
        raise ValueError("Select surfaces and assign a positive painting group ID")
    mapping={}
    for patch,gid in assignments.items():
        if isinstance(gid,bool) or not isinstance(gid,int) or not 1<=gid<=9999:
            raise ValueError("Invalid painting group ID")
        p=int(patch)
        if p in mapping: raise ValueError("Duplicate surface group assignment")
        mapping[p]=gid
    if any(s["patch_id"] not in mapping for s in strokes):
        raise ValueError("Every generated surface must have a painting group ID")
    by_group={gid:[] for gid in sorted(set(mapping.values()))}
    for stroke in strokes: by_group[mapping[stroke["patch_id"]]].append(stroke)
    coverage=GroupCoverage(coverage_evidence,strokes,mapping)
    started=time.monotonic(); deadline=started+budget; gpu_before=backend.gpu_calls
    candidates={gid:[] for gid in by_group}; failure_reasons={}; scanned={}
    for n,(gid,group) in enumerate(by_group.items()):
        stop()
        if not group: continue
        anchors=_group_anchors(model,group,reference,direction,speed,paint_speed,spacing,xmin,xmax,step,coverage,gid,backend,stop)
        scanned[gid]=len(anchors)
        progress(f"[GROUP X] Group {gid}: {len(group)} continuous source strokes; {len(anchors)} trial X anchors")
        group_deadline=time.monotonic()+max(0.,deadline-time.monotonic())/max(1,len(by_group)-n)
        for k,x in enumerate(anchors):
            stop(); remaining=group_deadline-time.monotonic()
            if remaining<=0: break
            # Prioritize the best-ranked full group attempt, then diversify.
            allocation=remaining*(.5 if k==0 and len(anchors)>1 else 1./(len(anchors)-k))
            candidate,reasons=_try_group(model,gid,group,x,seed,velocity,acceleration,
                reference=reference,direction=direction,speed=speed,paint_speed=paint_speed,spacing=spacing,
                xmin=xmin,xmax=xmax,step=step,deadline=time.monotonic()+allocation,coverage=coverage,
                backend=backend,jerk=jerk,solver=solver,stop=stop,progress=progress)
            failure_reasons.update(reasons)
            if candidate is not None:
                candidates[gid].append(candidate)
                progress(f"[GROUP X] Group {gid}: {len(candidate['entries'])}/{len(group)} whole strokes; "
                         f"X {candidate['start_x']:.4f}–{candidate['end_x']:.4f} m")
    sequence=_schedule_painting_groups(candidates,seed,velocity,speed,xmin if speed else reference,stop)
    planned=[]; summaries=[]; done=set(); previous_end=0.
    for gid,c,start,transfer in sequence:
        entries=c["entries"]; previous_stroke_end=previous_end
        for j,item in enumerate(entries):
            g=strokes[item["stroke_index"]]; done.add(item["stroke_index"])
            t=start+item["relative_start_s"]; end=start+item["relative_end_s"]
            planned.append(dict(**{k:g[k] for k in ("stroke_index","patch_id","pattern","first","last")},
                painting_group_id=gid,waypoint_count=len(g["targets"]),
                **{k:float(item[k]) for k in ("start_x","end_x","duration_s","speed_mm_s","margin","velocity_limit_ratio","acceleration_limit_ratio")},
                start_s=t,end_s=end,transfer_lower_bound_s=transfer if j==0 else item["transfer_lower_bound_s"],
                available_transfer_s=max(0.,t-previous_stroke_end),candidate_count=len(candidates[gid])))
            previous_stroke_end=end
        first_time=start; last_time=start+c["duration_s"]
        summaries.append(dict(group_id=gid,start_x=c["start_x"],end_x=c["end_x"],start_s=first_time,end_s=last_time,
            duration_s=c["duration_s"],paint_time_s=sum(e["duration_s"] for e in entries),
            transfer_lower_bound_s=transfer,available_transfer_s=max(0.,first_time-previous_end),
            internal_transfer_lower_bound_s=sum(e["transfer_lower_bound_s"] for e in entries),
            distance_m=c["end_x"]-c["start_x"],candidate_count=len(candidates[gid])))
        previous_end=last_time
    # The following window calculation reserves the next group's minimum
    # transfer time. It is an optimistic bound, not a controller prediction.
    for i,summary in enumerate(summaries):
        group_strokes=[g for g in planned if g["painting_group_id"]==summary["group_id"]]
        group_length=sum(g["duration_s"]*g["speed_mm_s"] for g in group_strokes)
        summary["paint_path_length_mm"]=group_length
        summary["min_selected_speed_mm_s"]=min(g["speed_mm_s"] for g in group_strokes)
        summary["max_selected_speed_mm_s"]=max(g["speed_mm_s"] for g in group_strokes)
        if i:
            summary["distance_from_previous_end_m"]=summary["start_x"]-summaries[i-1]["end_x"]
        else:
            summary["distance_from_previous_end_m"]=summary["start_x"]-(xmin if speed else reference)
        if speed:
            end_limit=(summaries[i+1]["start_s"]-summaries[i+1]["transfer_lower_bound_s"]
                       if i+1<len(summaries) else (xmax-xmin)/speed)
            available=max(0.,end_limit-summary["start_s"])
            paint_available=max(0.,available-summary["internal_transfer_lower_bound_s"])
            summary["available_group_time_s"]=available
            summary["available_paint_time_s"]=paint_available
            summary["minimum_average_speed_mm_s"]=group_length/paint_available if paint_available>0 else None
        else:
            summary["available_group_time_s"]=None
            summary["available_paint_time_s"]=None
            summary["minimum_average_speed_mm_s"]=None
    unresolved=[dict(**{k:g[k] for k in ("stroke_index","patch_id","pattern","first","last")},
        painting_group_id=mapping[g["patch_id"]],reason=(failure_reasons.get(g["stroke_index"],"NO_GROUP_WINDOW_FOUND")
        if not any(g["stroke_index"] in [e["stroke_index"] for e in c["entries"]] for c in candidates[mapping[g["patch_id"]]])
        else "NO_COMPLETE_FORWARD_GROUP_SCHEDULE_FOUND")) for g in strokes if g["stroke_index"] not in done]
    selected={g["group_id"]:g for g in summaries}
    for gid,group in by_group.items():
        summary=selected.get(gid)
        if summary is None:
            summary=dict(group_id=gid,start_x=None,end_x=None,start_s=None,end_s=None,duration_s=None,candidate_count=len(candidates[gid]))
            summaries.append(summary)
        indices=[g["stroke_index"] for g in group if g["stroke_index"] in done]
        score=coverage.score(gid,indices)
        total=coverage.area[gid]
        patches=sorted(p for p,v in mapping.items() if v==gid)
        missing=sorted(set(patches)-{g["patch_id"] for g in group})
        summary.update(surface_ids=patches,missing_geometry_surfaces=missing,source_strokes=len(group),
            scheduled_strokes=len(indices),source_waypoints=sum(len(g["targets"]) for g in group),
            scheduled_waypoints=sum(len(strokes[i]["targets"]) for i in indices),
            geometric_covered_area_mm2=score if total is not None else None,
            selected_area_mm2=total,geometric_coverage_percent=(100*score/total if total else None),
            trial_anchor_count=scanned.get(gid,0))
    return dict(status=STATUS,robot="robot1",analysis_only=True,
        collision_status="MOVING_PRODUCT_COLLISIONS_AND_TRANSFERS_NOT_VALIDATED",
        certification_status="ANALYSE_TRAJECTORY_2_MOVING_VALIDATION_REQUIRED",
        dynamics_status="NUMERICAL_POLYNOMIAL_LIMIT_SCREEN_ONLY",
        complete_numerical_schedule=bool(planned) and not unresolved and all(not s["missing_geometry_surfaces"] for s in summaries),
        reference_x_m=reference,entry_x_m=float(xmin if speed else reference),exit_x_m=float(xmax if speed else reference),
        conveyor_speed_mm_s=float(speed*1000.),painting_speed_mm_s=float(paint_speed*1000.),
        search_budget_s=float(budget),elapsed_s=float(time.monotonic()-started),
        backend=backend.name,gpu_calls=backend.gpu_calls-gpu_before,groups=planned,unresolved=unresolved,
        painting_group_summaries=summaries,source_waypoints=sum(len(g["targets"]) for g in strokes),
        scheduled_source_waypoints=sum(len(strokes[i]["targets"]) for i in done),
        source_edges=sum(len(g["targets"])-1 for g in strokes),planned_edges=sum(len(strokes[i]["targets"])-1 for i in done))
