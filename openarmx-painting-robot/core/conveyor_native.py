"""Conveyor-native geometry and time-window proposals (Robot 1, no execution).

All candidate paths are in product-local mm. Scheduling uses a single forward
product clock. Geometry, reach envelope and estimated transfer time are not
a substitute for AT2/3/4 joint, dynamic, or moving-scene certification.
"""
import math
import time
from collections import Counter
from dataclasses import dataclass, replace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from core.compute_backend import get_backend, cone_mask
from core.conveyor_preview import rigid_transform
from core.conveyor_assisted import _anchors
from core.internal_bore import detect_bore
from core.fast_paint_coverage import VTKSurface, _triangle_samples
from core.standard_adaptive_standoff import stroke_distance
from core.standard_clearance import AdjacentStandoff, internal_neighbor_standoff
from core.standard_waypoints import generate as standard_generate, validate_surface_groups, progress_event, _axis
from core.standard_coverage import refine_tcp_spacing, optimize_group_coverage

@dataclass
class Stroke:
    group: int
    strategy: str
    local: np.ndarray
    quat: np.ndarray
    offsets: np.ndarray
    hits: np.ndarray
    earliest: float
    latest: float
    relative_speed: float

    @property
    def duration(self):
        return float(self.offsets[-1])


def reach_interval(local, quat, offsets, product, robot, conveyor, earliest, latest, reach):
    """Exact intersection of spherical URDF reach upper bounds at sampled knots.

    This rejects proven-outside candidates; inside is NOT an IK pass.
    """
    if reach is None:
        return earliest, latest
    center, radius, axial = reach
    center = np.asarray(center,float)
    if (center.shape != (3,) or not np.isfinite(np.r_[center,radius,axial]).all() or radius <= 0):
        raise ValueError("Invalid Robot 1 reach envelope")
    rotation = product[:3,:3]
    hand = local/1000. - float(axial)*Rotation.from_quat(quat).apply([0.,0.,1.])
    world = hand @ rotation.T + product[:3,3] - (robot[:3,:3] @ center + robot[:3,3])
    world[:,0] += conveyor/1000.*offsets
    cross = radius**2 - np.sum(world[:,1:]**2,axis=1)
    if np.any(cross < 0):
        return math.inf, -math.inf
    span = np.sqrt(cross)
    low, high = (-span-world[:,0])*1000./conveyor, (span-world[:,0])*1000./conveyor
    return max(earliest,float(low.max())), min(latest,float(high.min()))


def _dense(points, quaternions, step):
    """Preserve source corners; densify both translation and orientation."""
    p=np.asarray(points,float); r=Rotation.from_quat(quaternions)
    result_p=[]; result_q=[]
    for i in range(len(p)-1):
        angle=(r[i].inv()*r[i+1]).magnitude()
        n=max(1,math.ceil(np.linalg.norm(p[i+1]-p[i])/step),
              math.ceil(math.degrees(angle)/2.5))
        t=np.linspace(0.,1.,n+1)[:-1]
        result_p.extend(p[i]+t[:,None]*(p[i+1]-p[i]))
        result_q.extend(Slerp([0.,1.],r[i:i+2])(t).as_quat())
    return np.vstack([result_p,p[-1]]),np.vstack([result_q,r[-1].as_quat()])


def _offsets(local,speed):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(local,axis=0),axis=1))/speed]


def _world(p, offset, product, speed):
    point=product[:3,:3]@p+1000.*product[:3,3]
    point[0]+=speed*offset
    return point


def schedule(candidates, weights, product, conveyor, transfer_speed, first_time, last_time,
             cancel=lambda:None, *, beam_width=8):
    """Bounded multi-policy greedy search with a nonoverlapping single clock.

    Transfer reservation uses a straight TCP-distance / configured speed
    proxy (not a kinematic plan). No collision-free transfer is inferred.
    """
    if transfer_speed<=0:
        raise ValueError("Invalid transfer estimate speed")
    # A few deterministic greedy policies explore area, time, and deadlines.
    # Every trial starts from the same complete candidate catalogue.
    best=[]; best_area=-1.; best_end=math.inf
    all_time=last_time-first_time
    starts=np.array([s.earliest for s in candidates])
    ends=np.array([s.latest for s in candidates])
    durations=np.array([s.duration for s in candidates])
    world_starts=np.asarray([_world(s.local[0],0.,product,conveyor) for s in candidates])
    for policy in range(beam_width):
        cancel()
        used=np.zeros(len(candidates),bool); covered=np.zeros(len(weights),bool)
        placed=[]; now=first_time; prev=None
        for _ in range(len(candidates)):
            cancel()
            if not len(candidates): break
            times=np.maximum(starts,now)
            if prev is not None:
                # Solve the start-time dependent transfer estimate. A delaying
                # product can move the target too; test each resulting gap.
                # If conveyor >= proxy speed, the conservative iteration may
                # rule out a feasible transfer, reported as a search bound.
                for __ in range(12):
                    delta=world_starts-prev
                    delta[:,0]+=conveyor*times
                    need=np.linalg.norm(delta,axis=1)/transfer_speed
                    next_times=np.maximum(starts,now+need)
                    if np.max(np.abs(next_times-times))<1e-7:
                        times=next_times; break
                    times=next_times
                delta=world_starts-prev
                delta[:,0]+=conveyor*times
                transfer_ok=(times-now)+1e-8>=np.linalg.norm(delta,axis=1)/transfer_speed
            else:
                transfer_ok=np.ones(len(candidates),bool)
            good=np.flatnonzero(~used & transfer_ok & (times<=ends+1e-9)
                                & (times+durations<=last_time+1e-9))
            if not len(good): break
            gains=np.array([weights[candidates[i].hits[~covered[candidates[i].hits]]].sum() for i in good])
            if gains.max()<=0: break
            cost=np.maximum(1e-9,times[good]-now+durations[good])
            slack=np.maximum(0.,ends[good]-times[good])
            if policy==0: score=gains/cost
            elif policy==1: score=gains
            elif policy==2: score=gains/(1.+slack/max(all_time,.001))
            elif policy==3: score=gains/np.sqrt(cost)
            elif policy==4: score=gains/(cost*(1.+slack/max(all_time,.001)))
            elif policy==5: score=gains/(1.+cost/max(all_time,.001))
            elif policy==6: score=gains/(cost**.25*(1.+slack/max(all_time,.001)))
            else: score=gains/(cost**.75)
            pick=int(np.argmax(score)); i=int(good[pick]); s=candidates[i]
            if gains[pick]<=0: break
            start=float(times[i]); end=start+s.duration
            placed.append((s,start,float(gains[pick]),start-now))
            used[i]=True; covered[s.hits]=True; now=end
            prev=_world(s.local[-1],end,product,conveyor)
            if covered.all(): break
        area=float(weights[covered].sum())
        if area>best_area+1e-8 or (abs(area-best_area)<=1e-8 and now<best_end):
            best,best_area,best_end=placed,area,now
    return best


def generate(vertices, faces, labels, allowed, selected, profile, spacing_mm, world_product,
             world_robot, motion, painting_speed_mm_s, cancel_event, *, surface_groups=None,
             methods=None, tilt_deg=10., progress_callback=lambda _:None, backend=None,
             reach=None, model_loader=None, anchor_budget=64, sample_budget=500_000,
             max_candidates=1800):
    started=time.monotonic()
    def cancel():
        if cancel_event.is_set(): raise RuntimeError("Conveyor-native generation cancelled")
    cancel()
    v=np.asarray(vertices,float); f=np.asarray(faces,int); labels=np.asarray(labels,int)
    allowed=np.asarray(allowed,bool); selected=set(map(int,selected))
    wp=rigid_transform(world_product); wr=rigid_transform(world_robot)
    groups=validate_surface_groups(selected,surface_groups)
    d=float(profile["standoff_mm"]); cone=float(profile["spray_cone_angle_deg"])
    overlap=float(profile["overlap_percent"]); spacing=float(spacing_mm)
    paint=float(painting_speed_mm_s); conveyor=float(motion["workspace_conveyor_speed_mm_s"])
    tilt=float(tilt_deg); x0=wp[0,3]; lo=max(x0,float(motion["workspace_x_min_m"]))
    hi=float(motion["workspace_x_max_m"]); xstep=float(motion["workspace_x_resolution_mm"])
    if (not np.isfinite([d,cone,overlap,spacing,paint,conveyor,tilt,lo,hi,xstep]).all()
            or d<50. or not 0<cone<150. or not 0<=overlap<100 or spacing<=0
            or paint<=0 or conveyor<0 or not 0<=tilt<=45. or xstep<=0):
        raise ValueError("Invalid configured spray / conveyor settings")
    if conveyor==0: raise ValueError("Conveyor speed is zero; use Generate Standard Waypoints.")
    if hi<=lo: raise ValueError("No remaining forward conveyor work area")
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
        f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v)
        or labels.shape!=(len(f),) or allowed.shape!=(len(f),)):
        raise ValueError("Invalid CAD selection")
    target=allowed&np.isin(labels,list(selected))
    if not selected or not target.any(): raise ValueError("Select approved paintable surfaces")
    t0,t1=1000.*(lo-x0)/conveyor,1000.*(hi-x0)/conveyor
    tangent=math.tan(math.radians(cone/2.)); footprint=2*d*tangent
    resolution=min(5.,spacing/2.,footprint/8.,xstep)
    pitch=min(spacing,footprint*(1-overlap/100.)/2.)
    axis=wp[:3,:3].T@np.array([1.,0.,0.])
    backend=get_backend() if backend is None else backend
    gpu_before=backend.gpu_calls
    progress_callback(f"[NATIVE COMPUTE] {backend.name}: {backend.device}; {backend.reason}")
    reach_reason="No Robot 1 model provided; X range only"
    model=None
    if model_loader is not None and reach is None:
        try:
            from core.conveyor_native_model import hand_reach_bound
            model=model_loader()
            reach=hand_reach_bound(model)
        except (OSError,RuntimeError,TimeoutError,ValueError) as exc:
            cancel()
            model=None
            reach_reason=f"Reach envelope unavailable: {exc}"
            progress_callback(reach_reason)
    if reach is not None: reach_reason="Live URDF outer reach envelope; not IK"
    surface=VTKSurface(v,f,profile,1.,solid_gun=True)
    clearance=AdjacentStandoff(v,f,labels)
    sampling={}
    points,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,cancel_event,sample_budget,
        backend=backend,adaptive=True,sampling_report=sampling)
    progress_callback(f"[NATIVE SAMPLING] {sampling['sample_count']:,} samples across "
        f"{sampling['selected_triangles']:,} triangles; requested {sampling['requested_resolution_mm']:.3f} mm, "
        f"effective {sampling['effective_resolution_mm']:.3f} mm. Pose checks remain {resolution:.3f} mm.")
    if sampling["coarsened"] or sampling["triangle_floor_increased"]:
        progress_callback("[NATIVE SAMPLING] Adaptive budget used; coverage is a sampled estimate, not a proof.")
    if any(not np.any((labels==p)&target&(areas>0)) for p in selected):
        raise ValueError("Selected patch has no approved positive area")
    normals=cross/np.maximum(2*areas[:,None],1e-30); tree=cKDTree(points)
    sample_groups=np.array([groups[int(labels[i])] for i in ids])
    cosine=math.cos(math.radians(tilt))
    rejected=Counter()
    candidates=[]; potential=np.zeros(len(weights),bool)
    sampled_poses=0

    def admit(local,quat,gid,strategy,speed,actual_d,*,internal=False,circular=False):
        nonlocal sampled_poses
        cancel()
        if len(candidates)>=max_candidates:
            rejected["candidate_budget"]+=1; return
        if len(local)<2: return
        offsets=_offsets(local,speed)
        if np.any(np.diff(offsets)<=1e-10) or offsets[-1]<=1e-8 or offsets[-1]>t1-t0:
            rejected["time_window"]+=1; return
        first,last=reach_interval(local,quat,offsets,wp,wr,conveyor,t0,t1-offsets[-1],reach)
        if first>last:
            rejected["reach_or_time_window"]+=1; return
        seen=np.zeros(len(weights),bool)
        axes=Rotation.from_quat(quat).apply([0.,0.,1.])
        axial=actual_d/math.cos(math.atan(tangent))*1.15
        radius=axial*math.sqrt(1+tangent*tangent)
        for p,direction in zip(local,axes):
            cancel()
            sampled_poses+=1
            if sampled_poses>150_000:
                rejected["pose_budget"]+=1; return
            # Existing standard checks are retained for baseline / recovery
            # strokes. Independently screen every sampled pose of every mode.
            if surface.collides(p,direction):
                rejected["gun_collision"]+=1; return
            hit=surface.first_hit(p,p+direction*(actual_d*1.15+.25))
            if hit is None:
                # Annular passes may cross a hole by design; existing standard
                # coverage checked the path but don't credit a void sample.
                if circular: continue
                rejected["center_ray"]+=1; return
            center,face=hit
            if not 0<=face<len(f) or not target[face] or groups[int(labels[face])]!=gid:
                rejected["center_ray"]+=1; return
            center_gap=np.linalg.norm(center-p)
            if (center_gap<d-1e-6 or center_gap>actual_d*1.15+.25
                    or normals[face]@-direction<cosine-1e-10):
                rejected["spray_distance_or_tilt"]+=1; return
            minimum=internal_neighbor_standoff(profile) if internal else d
            if clearance.too_close(p,int(labels[face]),minimum):
                rejected["adjacent_clearance"]+=1; return
            if not internal:
                _,_,gap=surface.closest_point(p)
                if not math.isfinite(gap) or gap<d-1e-6:
                    rejected["minimum_full_mesh_gap"]+=1; return
            near=np.asarray(tree.query_ball_point(p,radius),int)
            near=near[(sample_groups[near]==gid)&~seen[near]]
            if not len(near): continue
            delta=points[near]-p
            mask=cone_mask(delta,normals[ids[near]],direction,tangent,axial,backend)
            dist=np.linalg.norm(delta,axis=1)
            near=near[mask&(dist>=d-1e-6)&(normals[ids[near]]@-direction>=cosine-1e-10)]
            if len(near): seen[near[surface.visible(p,points[near])]]=True
        if seen.any():
            potential[:] |= seen
            candidates.append(Stroke(gid,strategy,local,quat,offsets,np.flatnonzero(seen),first,last,speed))

    # Reuse complete standard patterns + its boundary and approved exterior
    # offset repairs. No changes to the existing generator or rejection rules.
    base=standard_generate(v,f,labels,allowed,selected,profile,spacing,cancel=cancel,
        surface=surface,clearance=clearance,methods=methods,progress=progress_callback,geometry_tilt_deg=tilt)
    raw,splits=refine_tcp_spacing(base["strokes"],v,f,labels,allowed,surface,spacing,d,cancel,clearance=clearance)
    internal_patches={p for p,s in base["patch_summary"].items() if s["method"].startswith("internal_")}
    repairs,report=optimize_group_coverage(v,f,labels,allowed,selected,raw,profile,spacing,base["pitch_mm"],
        surface,cancel,progress_callback,assignments=groups,clearance=clearance,
        circular_patches={p for p,s in base["patch_summary"].items() if s["method"]=="planar_circle"},
        internal_patches=internal_patches,geometry_tilt_deg=tilt,adaptive_sampling=True)
    blocked=set(report["blocked_stroke_indices"])
    rejected.update(base["rejected"])
    rejected["standard_interpolated_rejects"]+=len(blocked)
    rejected["tcp_spacing_split"]+=splits
    strokes=[s for i,s in enumerate(raw) if i not in blocked]+repairs
    for i,s in enumerate(strokes):
        cancel()
        if len(candidates)>=max_candidates or sampled_poses>150_000:
            rejected["catalogue_budget"]+=1; break
        local,quat=_dense([p["nozzle"] for p in s["points"]],[p["quat"] for p in s["points"]],resolution)
        internal=s["patch_id"] in internal_patches
        # Preserve internal entry/withdrawal semantics: no reversal of bores.
        for p,q in [(local,quat)] if internal else [(local,quat),(local[::-1].copy(),quat[::-1].copy())]:
            offsets=_offsets(p,paint)
            world_delta=(p[-1]-p[0])@wp[:3,:3].T+np.array([conveyor*offsets[-1],0.,0.])
            alignment=np.linalg.norm(world_delta)/(max(1e-8,np.linalg.norm(p[-1]-p[0])))
            angular=Rotation.from_quat(q[0]).inv()*Rotation.from_quat(q[-1])
            mode=("FULL_TRACKING" if internal else "ANGULAR_SWEEP" if angular.magnitude()>math.radians(15)
                else "CONVEYOR_ASSISTED_SWEEP" if alignment<.85 else "FULL_TRACKING")
            admit(p,q,groups[int(s["patch_id"])],mode,paint,stroke_distance(s,profile),
                  internal=internal,circular=s["pattern"]=="planar_circle")
        # Additional contiguous halves allow the scheduler to repair time-window
        # holes without requiring an entire long pass to fit at one X interval.
        if not internal and len(local)>=8:
            mid=len(local)//2
            for a,b in ((0,mid+1),(mid,len(local))):
                for p,q in ((local[a:b],quat[a:b]),(local[a:b][::-1],quat[a:b][::-1])):
                    admit(p,q,groups[int(s["patch_id"])],"PARTIAL_TRACKING",paint,stroke_distance(s,profile),
                          circular=s["pattern"]=="planar_circle")
        if i%10==0 or i==len(strokes)-1:
            progress_event(progress_callback,"coverage",f"Native tracking strokes {i+1}/{len(strokes)}; {len(candidates)} candidates",
                           done=i+1,total=len(strokes))

    # Fixed-world TCP sweep: at a world station, the local nozzle moves in
    # -conveyor direction. Generate independent transverse strips across every
    # group rather than relying on the current X or one preferred station.
    bore_patches=set(internal_patches)
    for patch in selected:
        cancel()
        if detect_bore(v,f,np.flatnonzero((labels==patch)&(areas>0)),cross,2*areas) is not None:
            bore_patches.add(patch)
    if conveyor<=paint:
        for gid in sorted(set(groups.values())):
            cancel()
            indices=np.flatnonzero((sample_groups==gid)&~np.isin(labels[ids],list(bore_patches)))
            if not len(indices): continue
            anchors,total=_anchors(points[indices],normals[ids[indices]],labels[ids[indices]],axis,pitch,anchor_budget)
            if total>anchor_budget: rejected["anchor_budget"]+=total-anchor_budget
            for j,ind in enumerate(indices[anchors]):
                cancel()
                if len(candidates)>=max_candidates or sampled_poses>150_000:
                    rejected["catalogue_budget"]+=1; break
                n=normals[ids[ind]]
                p=points[ind]+d*n
                # Find complete valid portions of this moving line across the
                # product. Full CAD queries split at occlusion and invalid gaps.
                projection=(p-points[indices])@axis
                a=float(projection.min()-footprint/2); b=float(projection.max()+footprint/2)
                count=max(2,int(math.ceil((b-a)/resolution))+1)
                if count>3000: rejected["station_sample_budget"]+=1; continue
                rotation=Rotation.from_matrix(_axis(n)).as_quat()
                run=[]
                def flush():
                    if len(run)>=2:
                        arr=np.asarray(run)
                        admit(arr,np.tile(rotation,(len(arr),1)),gid,"STATIONARY_TCP",conveyor,d)
                    run.clear()
                for s in np.linspace(a,b,count):
                    cancel()
                    origin=p-axis*s
                    hit=surface.first_hit(origin,origin-n*(d*1.15+.25))
                    if hit is None or not 0<=hit[1]<len(f) or not target[hit[1]] or groups[int(labels[hit[1]])]!=gid:
                        flush(); continue
                    gap=np.linalg.norm(origin-hit[0])
                    if not d-1e-6<=gap<=d*1.15+.25 or normals[hit[1]]@n<cosine-1e-10:
                        flush(); continue
                    # Split here as well, so clear sub-runs are not discarded.
                    _,_,nearest=surface.closest_point(origin)
                    if nearest<d-1e-6 or surface.collides(origin,-n):
                        flush(); continue
                    run.append(origin)
                flush()
                if j%10==0 or j==len(anchors)-1:
                    progress_event(progress_callback,"coverage",f"Group {gid}: fixed TCP strips {j+1}/{len(anchors)}",
                                   done=j+1,total=len(anchors))
    else:
        rejected["station_speed_exceeds_paint_max"]+=1

    progress_callback(f"[NATIVE] Scheduling {len(candidates)} continuous candidates over {t1-t0:.3f}s")
    def materialize(ordered):
        proposals=[]
        for s,start,gain,reserve in ordered:
            ts=start+s.offsets
            world=s.local@wp[:3,:3].T/1000.+wp[:3,3]
            world[:,0]+=conveyor*ts/1000.
            world_q=(Rotation.from_matrix(wp[:3,:3])*Rotation.from_quat(s.quat)).as_quat()
            proposals.append(dict(group_id=s.group,strategy=s.strategy,start_s=start,end_s=float(ts[-1]),
                start_x_m=float(x0+conveyor*start/1000.),end_x_m=float(x0+conveyor*ts[-1]/1000.),
                earliest_start_s=s.earliest,latest_start_s=s.latest,reserved_before_s=reserve,
                relative_speed_mm_s=s.relative_speed,newly_covered_mm2=gain,world_tcp_m=world,
                world_quat_xyzw=world_q,times_s=ts,ik_status="NOT_CHECKED",ik_knots_checked=0))
        return proposals

    # Replan after numerical failures rather than treating the first start X
    # as final. Failed placements are hypotheses, not proof of unreachability.
    # A bounded alternative search preserves the best IK-covered area found.
    catalogue=list(candidates); cache={}; best_score=(-1.,-1.)
    deadline=time.monotonic()+60.
    ordered=[]; proposals=[]; covered=np.zeros(len(weights),bool)
    ik_covered=np.zeros(len(weights),bool)
    for attempt in range(4 if model is not None else 1):
        cancel()
        if attempt and time.monotonic()>deadline: break
        trial=schedule(catalogue,weights,wp,conveyor,paint,t0,t1,cancel)
        trial_proposals=materialize(trial)
        hits=np.zeros(len(weights),bool); ik_hits=np.zeros(len(weights),bool); failed=[]
        for (s,start,_,_),proposal in zip(trial,trial_proposals):
            cancel()
            hits[s.hits]=True
            if model is not None:
                from core.conveyor_native_model import screen_proposal
                # Clones share unchanged path arrays; cache only exact starts.
                key=(id(s.local),id(s.quat),round(start,9))
                if key not in cache:
                    cache[key]=screen_proposal(proposal,model,wr,backend,cancel,deadline)
                status,count=cache[key]
                proposal.update(ik_status=status,ik_knots_checked=count)
                if status=="IK_KNOTS_PASSED": ik_hits[s.hits]=True
                elif status!="UNTESTED_BUDGET": failed.append((s,start))
                progress_callback(f"[NATIVE IK] Group {s.group}: {status} ({count}/{len(s.local)} knots)")
        score=(float(weights[ik_hits].sum()),float(weights[hits].sum()))
        if score>best_score:
            best_score=score; ordered,proposals,covered,ik_covered=trial,trial_proposals,hits,ik_hits
        if not failed or time.monotonic()>deadline: break
        for s,start in failed:
            # Advance over the tested X and explore a different part of this
            # candidate window; alternate paths/reversals remain available.
            # This finite search is not an exhaustive inverse-kinematic proof.
            catalogue=[c for c in catalogue if c is not s]
            step=max(xstep/conveyor,(s.latest-start)/3.)
            next_start=start+step
            if next_start<=s.latest+1e-9:
                catalogue.append(replace(s,earliest=min(next_start,s.latest)))
        progress_callback(f"[NATIVE IK] Alternative time placement search {attempt+2}/4")
    def stats(mask):
        subset=mask[ids]
        full=covered&subset; possible=potential&subset
        frac=np.divide(np.bincount(ids[full],weights=weights[full],minlength=len(f)),areas,
            out=np.zeros(len(f)),where=areas>0)
        return dict(target_mask=mask,face_fraction=np.clip(frac,0,1),
            target_area_mm2=float(weights[subset].sum()),covered_area_mm2=float(weights[full].sum()),
            potential_area_mm2=float(weights[possible].sum()),ik_area_mm2=float(weights[ik_covered&subset].sum()),all_samples_covered=bool(np.all(covered[subset])),
            uncovered_samples=int(np.sum(subset&~covered)),
            no_candidate_samples=int(np.sum(subset&~potential)))
    result=stats(target)
    result.update(status="TIMED_GEOMETRY_PROPOSAL_ONLY",groups=[
        dict(group_id=gid,**stats(target&np.isin(labels,[p for p,g in groups.items() if g==gid])),
             proposals=[p for p in proposals if p["group_id"]==gid])
        for gid in sorted(set(groups.values()))],proposals=proposals,
        speed_mm_s=conveyor,paint_speed_mm_s=paint,start_x_m=float(x0),
        workspace_min_x_m=lo,workspace_max_x_m=hi,window_start_s=t0,window_end_s=t1,
        resolution_mm=resolution,coverage_sampling=sampling,repair_sampling=report.get("sampling",{}),backend=backend.name,gpu_batches=backend.gpu_calls-gpu_before,
        elapsed_s=time.monotonic()-started,candidates=len(candidates),rejected=dict(rejected),
        reach_envelope_checked=reach is not None,reach_reason=reach_reason)
    cancel()
    return result


def save_preview_csv(path,result):
    """Diagnostic only; deliberately incompatible with execution CSV schemas."""
    import csv
    import os
    import tempfile
    from pathlib import Path
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new filename with no controller companion")
    if result["status"]!="TIMED_GEOMETRY_PROPOSAL_ONLY" or not result["proposals"]:
        raise ValueError("No timed preview to export")
    fd,temp=tempfile.mkstemp(prefix=".native-preview-",dir=path.parent,text=True)
    try:
        with os.fdopen(fd,"w",newline="",encoding="utf-8") as stream:
            writer=csv.writer(stream)
            writer.writerow(["native_preview_time_s","status","group","strategy","product_world_x_m",
                "relative_speed_mm_s","ik_status","preview_world_tcp_x_m","preview_world_tcp_y_m",
                "preview_world_tcp_z_m","preview_world_qx","preview_world_qy","preview_world_qz","preview_world_qw"])
            for p in result["proposals"]:
                for t,xyz,q in zip(p["times_s"],p["world_tcp_m"],p["world_quat_xyzw"]):
                    writer.writerow([t,result["status"],p["group_id"],p["strategy"],
                        result["start_x_m"]+t*result["speed_mm_s"]/1000.,
                        p["relative_speed_mm_s"],p["ik_status"],*xyz,*q])
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)
