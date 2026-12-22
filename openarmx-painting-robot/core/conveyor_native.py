"""Conveyor-native geometry and time-window proposals (Robot 1, no execution).

All candidate paths are in product-local mm. Scheduling uses a single forward
product clock. Geometry, reach envelope and estimated transfer time are not
a substitute for AT2/3/4 joint, dynamic, or moving-scene certification.
"""
import math
import time
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from core.compute_backend import get_backend, cone_mask
from core.conveyor_preview import rigid_transform
from core.conveyor_assisted import _anchors
from core.internal_bore import detect_bore
from core.fast_paint_coverage import VTKSurface, _triangle_samples
from core.standard_adaptive_standoff import stroke_distance, repair_distances, exterior_repair_limit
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
    patch_ids: tuple = ()
    internal: bool = False
    circular: bool = False
    standoff: float = 0.
    maximum_gap: float | None = None
    primary_patch: int | None = None
    exact_gap: float | None = None
    coverage_phase: str = ""
    sparse_indices: tuple = ()
    preferred_start: float | None = None
    preferred_joints: dict | None = None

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


def _placement_window(stroke, now, prev, product, conveyor, transfer_speed):
    """Find exact feasible start interval for the straight-distance proxy.

    In elapsed time u after now, |delta + conveyor*u*ex| <= transfer_speed*u.
    Solving this quadratic avoids repeated fixed-point iteration and also
    handles conveyor speed equal to or greater than the transfer proxy.
    """
    lo=max(stroke.earliest,now)-now; hi=stroke.latest-now
    if lo>hi: return None
    if prev is None: return now+lo,now+hi
    delta=_world(stroke.local[0],now,product,conveyor)-prev
    a=conveyor**2-transfer_speed**2
    b=2*conveyor*delta[0]; c=float(delta@delta)
    eps=1e-12*max(conveyor**2,transfer_speed**2,1.)
    if abs(a)<=eps:
        if b<0: lo=max(lo,-c/b)
        elif b>0: hi=min(hi,-c/b)
        elif c>0: return None
    else:
        disc=b*b-4*a*c
        if disc<0:
            if a>0: return None
            # With a<0 and c>=0, discriminant is nonnegative.
            return None
        else:
            root=math.sqrt(disc)
            # Stable roots even if cancellation would destroy the small root.
            q=-.5*(b+math.copysign(root,b))
            roots=sorted((q/a,c/q)) if q else (0.,0.)
            if a>0: lo=max(lo,roots[0]); hi=min(hi,roots[1])
            else: lo=max(lo,roots[1])
    if lo>hi: return None
    return now+lo,now+hi


def generate(vertices, faces, labels, allowed, selected, profile, spacing_mm, world_product,
             world_robot, motion, painting_speed_mm_s, cancel_event, *, surface_groups=None,
             methods=None, tilt_deg=10., progress_callback=lambda _:None, backend=None,
             reach=None, model_loader=None, anchor_budget=64, sample_budget=500_000,
             max_candidates=1800, ik_search_seconds=None, ik_workers=None, workspace_samples=None, hybrid=False, dynamic=False,
             min_paint_speed_mm_s=50., velocity_scale=1., acceleration_scale=.8, zone=False, at2_seeds=()):
    started=time.monotonic()
    dynamic=dynamic or zone
    hybrid=hybrid or dynamic
    import os
    if ik_search_seconds is None: ik_search_seconds=float(os.environ.get("OPENARMX_NATIVE_IK_SECONDS","120"))
    if ik_workers is None and "OPENARMX_NATIVE_IK_WORKERS" in os.environ:
        ik_workers=int(os.environ["OPENARMX_NATIVE_IK_WORKERS"])
    if not math.isfinite(ik_search_seconds) or ik_search_seconds<=0:
        raise ValueError("Invalid numerical search budget")
    if ik_workers is not None and not 1<=ik_workers<=8: raise ValueError("IK workers must be 1–8")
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
    tilt=float(tilt_deg); current_x=float(wp[0,3]); lo=float(motion["workspace_x_min_m"])
    hi=float(motion["workspace_x_max_m"]); xstep=float(motion["workspace_x_resolution_mm"])
    if (not np.isfinite([d,cone,overlap,spacing,paint,conveyor,tilt,lo,hi,xstep]).all()
            or d<50. or not 0<cone<150. or not 0<=overlap<100 or spacing<=0
            or paint<=0 or conveyor<0 or not 0<=tilt<=45. or xstep<=0):
        raise ValueError("Invalid configured spray / conveyor settings")
    if conveyor==0: raise ValueError("Conveyor speed is zero; use Generate Standard Waypoints.")
    if hi<=lo: raise ValueError("No configured forward conveyor work area")
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
        f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v)
        or labels.shape!=(len(f),) or allowed.shape!=(len(f),)):
        raise ValueError("Invalid CAD selection")
    target=allowed&np.isin(labels,list(selected))
    if not selected or not target.any(): raise ValueError("Select approved paintable surfaces")
    # Offline planning uses the configured entry, not the current conveyor snapshot.
    # rigid_transform returned a private copy: preserve Y/Z, orientation and the input pose.
    x0=lo
    wp[0,3]=x0
    t0,t1=0.,1000.*(hi-x0)/conveyor
    progress_callback(f"[NATIVE] Full offline World X range {lo:.6f}..{hi:.6f} m; "
                      f"time zero at {x0:.6f} m; current product X={current_x:.6f} m. "
                      "Forward-only preview; no conveyor movement commanded.")
    tangent=math.tan(math.radians(cone/2.)); footprint=2*d*tangent
    resolution=min(5.,spacing/2.,footprint/8.,xstep)
    pitch=min(spacing,footprint*(1-overlap/100.)/2.)
    axis=wp[:3,:3].T@np.array([1.,0.,0.])
    backend=get_backend() if backend is None else backend
    gpu_before=backend.gpu_calls
    progress_callback(f"[NATIVE COMPUTE] {backend.name}: {backend.device}; {backend.reason}")
    reach_reason="No Robot 1 model provided; X range only"
    model=None
    if model_loader is not None:
        try:
            from core.conveyor_native_model import hand_reach_bound
            model=model_loader()
            if reach is None: reach=hand_reach_bound(model)
        except (OSError,RuntimeError,TimeoutError,ValueError) as exc:
            cancel()
            model=None
            reach_reason=f"Reach envelope unavailable: {exc}"
            progress_callback(reach_reason)
    if dynamic and model is None:
        raise RuntimeError("Dynamic planner requires live Robot 1 model and joint motion limits; no geometry-only result.\n"+reach_reason)
    if reach is not None: reach_reason="Robot 1 outer reach envelope; not IK"
    inverse_map=None
    map_report={"source":"unavailable","samples":0,"gpu_batches":0}
    if model is not None and hasattr(model,"chain"):
        try:
            from core.conveyor_native_inverse_map import load_or_build
            count=int(os.environ.get("OPENARMX_NATIVE_WORKSPACE_SAMPLES","131072")) if workspace_samples is None else int(workspace_samples)
            if count:
                inverse_map=load_or_build(model,backend,cancel,progress_callback,count=count)
                map_report=inverse_map.info.copy()
            else: map_report["source"]="disabled"
        except (OSError,ValueError,RuntimeError,AttributeError,TypeError) as exc:
            cancel()
            progress_callback(f"[NATIVE V4 MAP] unavailable; existing search retained: {exc}")
            map_report["reason"]=str(exc)
    def guided_starts(local,quat,offsets,first,last,starts):
        if inverse_map is None: return [],0.
        # Cover the full eligible time interval using a denser heuristic grid.
        # Retain every original broad trial and never infer an IK pass.
        grid=np.unique(np.r_[starts,np.linspace(first,last,33)])
        return inverse_map.rank_starts(local,quat,offsets,grid,wp,wr,conveyor)

    feasibility=None
    zone_prior=None; joint_feedback=None
    if dynamic:
        from core.dynamic_waypoints import DynamicFeasibility
        def full_window(local,quat,offsets):
            return reach_interval(local,quat,offsets,wp,wr,conveyor,t0,t1-offsets[-1],reach)
        feasibility=DynamicFeasibility(model,wp,wr,conveyor,float(min_paint_speed_mm_s),paint,
            float(velocity_scale),float(acceleration_scale),backend,inverse_map,full_window,cancel,progress_callback)
        progress_callback(f"[DYNAMIC] Sparse IK first; speeds {feasibility.speeds} mm/s; live motion limits, final dense checks required.")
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
    if zone:
        from core.painting_zone import JointFeedback, scan
        joint_feedback=JointFeedback(model,at2_seeds)
        zone_prior=scan(points,ids,weights,normals,labels,target,surface,clearance,d,
            wp,wr,conveyor,t1,xstep,model,inverse_map,joint_feedback,full_window,
            cancel,progress_callback,backend)
        feasibility.zone=zone_prior
        feasibility.feedback=joint_feedback
        # The zone scan has its own budget; do not consume sparse-search time.
        feasibility.deadline=time.monotonic()+25.
    sample_groups=np.array([groups[int(labels[i])] for i in ids])
    cosine=math.cos(math.radians(tilt))
    rejected=Counter()
    group_rejections={}
    def reject_group(gid,reason):
        rejected[reason]+=1
        group_rejections.setdefault(gid,Counter())[reason]+=1
    candidates=[]; potential=np.zeros(len(weights),bool)
    sampled_poses=0
    catalogue_limit=max_candidates-min(96,max_candidates//10)
    pose_limit=145_000

    def admit(local,quat,gid,strategy,speed,actual_d,*,internal=False,circular=False,maximum_gap=None,
              primary_patch=None,exact_gap=None,required_sample=None,coverage_phase=""):
        nonlocal sampled_poses
        def reject(reason):
            reject_group(gid,reason)
        cancel()
        if len(candidates)>=catalogue_limit:
            reject("candidate_budget"); return
        if len(local)<2: return
        if dynamic and not min_paint_speed_mm_s-1e-8<=speed<=paint+1e-8:
            reject("dynamic_speed_policy"); return
        offsets=_offsets(local,speed)
        if np.any(np.diff(offsets)<=1e-10) or offsets[-1]<=1e-8 or offsets[-1]>t1-t0:
            reject("time_window"); return
        first,last=reach_interval(local,quat,offsets,wp,wr,conveyor,t0,t1-offsets[-1],reach)
        if first>last:
            reject("reach_or_time_window"); return
        seen=np.zeros(len(weights),bool)
        axes=Rotation.from_quat(quat).apply([0.,0.,1.])
        axial=actual_d/math.cos(math.atan(tangent))*1.15
        radius=axial*math.sqrt(1+tangent*tangent)
        for p,direction in zip(local,axes):
            cancel()
            sampled_poses+=1
            if sampled_poses>pose_limit:
                reject("pose_budget"); return
            # Existing standard checks are retained for baseline / recovery
            # strokes. Independently screen every sampled pose of every mode.
            if surface.collides(p,direction):
                reject("gun_collision"); return
            hit=surface.first_hit(p,p+direction*(actual_d*1.15+.25))
            if hit is None:
                # Annular passes may cross a hole by design; existing standard
                # coverage checked the path but don't credit a void sample.
                if circular: continue
                reject("center_ray"); return
            center,face=hit
            if not 0<=face<len(f) or not target[face] or groups[int(labels[face])]!=gid:
                reject("center_ray"); return
            if primary_patch is not None and labels[face]!=primary_patch:
                reject("coverage_wrong_patch"); return
            center_gap=np.linalg.norm(center-p)
            if (center_gap<d-1e-6 or center_gap>actual_d*1.15+.25
                    or (maximum_gap is not None and center_gap>maximum_gap+1e-6)
                    or (exact_gap is not None and abs(center_gap-exact_gap)>.25)
                    or normals[face]@-direction<cosine-1e-10):
                reject("spray_distance_or_tilt"); return
            minimum=internal_neighbor_standoff(profile) if internal else d
            if clearance.too_close(p,int(labels[face]),minimum):
                reject("adjacent_clearance"); return
            if not internal:
                _,_,gap=surface.closest_point(p)
                if not math.isfinite(gap) or gap<d-1e-6:
                    reject("minimum_full_mesh_gap"); return
            near=np.asarray(tree.query_ball_point(p,radius),int)
            near=near[(sample_groups[near]==gid)&~seen[near]]
            if not len(near): continue
            delta=points[near]-p
            mask=cone_mask(delta,normals[ids[near]],direction,tangent,axial,backend)
            dist=np.linalg.norm(delta,axis=1)
            near=near[mask&(dist>=d-1e-6)&(normals[ids[near]]@-direction>=cosine-1e-10)]
            if len(near): seen[near[surface.visible(p,points[near])]]=True
        if required_sample is not None and not seen[required_sample]:
            reject("coverage_target_not_hit"); return
        if seen.any():
            potential[:] |= seen
            candidates.append(Stroke(gid,strategy,local,quat,offsets,np.flatnonzero(seen),first,last,speed,
                tuple(sorted(set(map(int,labels[ids[seen]])))),internal,circular,actual_d,maximum_gap,
                primary_patch,exact_gap,coverage_phase))
            return candidates[-1]

    # Reuse complete standard patterns + its boundary and approved exterior
    # offset repairs. No changes to the existing generator or rejection rules.
    hybrid_stats={}
    if hybrid:
        from core.hybrid_waypoints import HybridContours
        def sparse_window(pose, elapsed):
            return reach_interval(np.array([pose["nozzle"]]),np.array([pose["quat"]]),
                np.array([elapsed]),wp,wr,conveyor,t0,t1-elapsed,reach)
        def sparse_rank(history, offsets, first, last):
            local=np.array([p["nozzle"] for p in history])
            quat=np.array([p["quat"] for p in history])
            _, score=guided_starts(local,quat,np.asarray(offsets),first,last,np.linspace(first,last,9))
            return score if math.isfinite(score) else 0.
        optimizer=HybridContours(profile,spacing,tilt,conveyor,paint,wp,sparse_window,cancel,progress_callback,
            rank=sparse_rank if inverse_map is not None else None,
            feasibility=feasibility.select if dynamic else None)
        progress_callback("[HYBRID] Optimizing sparse CAD controls, nozzle angles and vertical sweeps before interpolation")
        extra=standard_generate(v,f,labels,allowed,selected,profile,spacing,cancel=cancel,
            surface=surface,clearance=clearance,methods=methods,progress=progress_callback,
            geometry_tilt_deg=tilt,hybrid_contour=optimizer,max_points=12000)
        hybrid_stats=dict(optimizer.stats)
        progress_callback(f"[HYBRID] {hybrid_stats}; retaining standard candidates and all existing validation")
    base=standard_generate(v,f,labels,allowed,selected,profile,spacing,cancel=cancel,
        surface=surface,clearance=clearance,methods=methods,progress=progress_callback,geometry_tilt_deg=tilt)
    if hybrid:
        # Reserve the original catalogue and constrain supplemental paths to
        # the existing waypoint budget (leave space for coverage repairs).
        available=max(0,27000-sum(len(s["points"]) for s in base["strokes"]))
        admitted_extra=[]
        for s in extra["strokes"]:
            if len(s["points"])<=available:
                admitted_extra.append(s); available-=len(s["points"])
        hybrid_stats["catalogue_strokes"]=len(admitted_extra)
        base["strokes"]=admitted_extra+base["strokes"]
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
    quarter_paths=[]; deferred_speeds=[]
    for i,s in enumerate(strokes):
        cancel()
        if len(candidates)>=catalogue_limit or sampled_poses>pose_limit:
            rejected["catalogue_budget"]+=1; break
        local,quat=_dense([p["nozzle"] for p in s["points"]],[p["quat"] for p in s["points"]],resolution)
        internal=s["patch_id"] in internal_patches
        # Preserve internal entry/withdrawal semantics: no reversal of bores.
        seed=s.get("dynamic_seed")
        preferred_speed=float(seed["speed_mm_s"]) if seed else paint
        speeds=(preferred_speed,) if not dynamic or internal else tuple(dict.fromkeys(
            [preferred_speed, *feasibility.speeds]))
        for reverse,(p,q) in enumerate([(local,quat)] if internal else [(local,quat),(local[::-1].copy(),quat[::-1].copy())]):
            offsets=_offsets(p,preferred_speed)
            world_delta=(p[-1]-p[0])@wp[:3,:3].T+np.array([conveyor*offsets[-1],0.,0.])
            alignment=np.linalg.norm(world_delta)/(max(1e-8,np.linalg.norm(p[-1]-p[0])))
            angular=Rotation.from_quat(q[0]).inv()*Rotation.from_quat(q[-1])
            mode=("FULL_TRACKING" if internal else "ANGULAR_SWEEP" if angular.magnitude()>math.radians(15)
                else "CONVEYOR_ASSISTED_SWEEP" if alignment<.85 else "FULL_TRACKING")
            if s.get("hybrid"): mode="DYNAMIC_SPARSE_TRACKING" if dynamic else "HYBRID_VERTICAL_TRACKING"
            for speed in speeds:
                if speed!=preferred_speed:
                    deferred_speeds.append((p,q,groups[int(s["patch_id"])],mode,speed,stroke_distance(s,profile),
                        internal,s["pattern"]=="planar_circle"))
                    continue
                candidate=admit(p,q,groups[int(s["patch_id"])],mode,speed,stroke_distance(s,profile),
                    internal=internal,circular=s["pattern"]=="planar_circle")
                if candidate is None: continue
                if s.get("hybrid") and "sparse_nozzles" in s:
                    candidate.sparse_indices=tuple(sorted({int(np.argmin(np.linalg.norm(p-k,axis=1)))
                        for k in s["sparse_nozzles"] if np.min(np.linalg.norm(p-k,axis=1))<1e-6}))
                if seed and not reverse and speed==preferred_speed:
                    candidate.preferred_start=float(seed["start_s"])
                    candidate.preferred_joints={int(np.argmin(np.linalg.norm(p-k,axis=1))):j
                        for k,j in zip(seed["controls"],seed["joints"])
                        if np.min(np.linalg.norm(p-k,axis=1))<1e-6}
        # Additional contiguous halves allow the scheduler to repair time-window
        # holes without requiring an entire long pass to fit at one X interval.
        if not internal and len(local)>=8:
            mid=len(local)//2
            segments=[(0,mid+1),(mid,len(local))]
            if model is not None and len(local)>=32:
                cuts=np.linspace(0,len(local)-1,5,dtype=int)
                quarter_paths.append((s,local,quat,list(zip(cuts,cuts[1:]))))
            for a,b in segments:
                for p,q in ((local[a:b],quat[a:b]),(local[a:b][::-1],quat[a:b][::-1])):
                    admit(p,q,groups[int(s["patch_id"])],"PARTIAL_TRACKING",paint,stroke_distance(s,profile),
                          circular=s["pattern"]=="planar_circle")
        if i%10==0 or i==len(strokes)-1:
            progress_event(progress_callback,"coverage",f"Native tracking strokes {i+1}/{len(strokes)}; {len(candidates)} candidates",
                           done=i+1,total=len(strokes))

    if dynamic and deferred_speeds:
        from collections import deque
        queues={gid:deque(item for item in deferred_speeds if item[2]==gid) for gid in sorted(set(groups.values()))}
        extra_limit=min(catalogue_limit,len(candidates)+max(0,(catalogue_limit-len(candidates))//2))
        while any(queues.values()) and len(candidates)<extra_limit and sampled_poses<pose_limit:
            for queue in queues.values():
                if not queue or len(candidates)>=extra_limit: continue
                cancel()
                p,q,gid,mode,speed,gap,internal,circular=queue.popleft()
                admit(p,q,gid,mode,speed,gap,internal=internal,circular=circular)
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
                if len(candidates)>=catalogue_limit or sampled_poses>pose_limit:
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
                        reject_group(gid,"station_probe_center_ray"); flush(); continue
                    gap=np.linalg.norm(origin-hit[0])
                    if not d-1e-6<=gap<=d*1.15+.25 or normals[hit[1]]@n<cosine-1e-10:
                        reject_group(gid,"station_probe_distance_or_tilt"); flush(); continue
                    # Split here as well, so clear sub-runs are not discarded.
                    _,_,nearest=surface.closest_point(origin)
                    if nearest<d-1e-6 or surface.collides(origin,-n):
                        reject_group(gid,"station_probe_mesh_gap_or_gun"); flush(); continue
                    run.append(origin)
                flush()
                if j%10==0 or j==len(anchors)-1:
                    progress_event(progress_callback,"coverage",f"Group {gid}: fixed TCP strips {j+1}/{len(anchors)}",
                                   done=j+1,total=len(anchors))
    else:
        rejected["station_speed_exceeds_paint_max"]+=1

    # Quarter strokes are optional recovery candidates; don't spend the
    # geometry catalogue budget on them before all normal modes have run.
    # Reserve a small portion of optional catalogue capacity for area deficits.
    reserve=min(96,max_candidates//10)
    catalogue_limit=max(len(candidates),max_candidates-reserve)
    for s,local,quat,segments in quarter_paths:
        cancel()
        if len(candidates)>=catalogue_limit or sampled_poses>pose_limit: break
        for a,b in segments:
            a,b=int(a),int(b)+1
            for p,q in ((local[a:b],quat[a:b]),(local[a:b][::-1],quat[a:b][::-1])):
                admit(p,q,groups[int(s["patch_id"])],"PARTIAL_TRACKING",paint,stroke_distance(s,profile),
                      circular=s["pattern"]=="planar_circle")
    # V3: geometric deficits and later numerical/scheduling deficits use
    # the same physical surface sampling, never a retained-waypoint count.
    from core.conveyor_native_coverage import CoverageTargets, variants
    annular_patches={p for p,s in base["patch_summary"].items()
                     if s["method"]=="planar_circle"}-bore_patches
    protected=bore_patches|annular_patches
    from core.conveyor_native_annular import annular_variants, planar_centers
    annular_centers=planar_centers(v,f,labels,target,areas,annular_patches)
    annular_targets=CoverageTargets(points,labels[ids],labels[ids],weights,
        np.isin(labels[ids],list(annular_centers)),max(pitch,resolution)*2)
    eligible=~np.isin(labels[ids],list(protected))
    targets=CoverageTargets(points,labels[ids],labels[ids],weights,eligible,max(pitch,resolution)*2)
    coverage_stats=Counter()
    fingerprints=set()
    catalogue_limit=max_candidates
    pose_limit=150_000
    def annular_repair(covered,deadline,phase):
        tag="annular_"+phase
        if not annular_centers: return
        coverage_stats[tag+"_rounds"]+=1
        # Separate fair budget for protected planar rings. Recompute the
        # deficit after every admission; retain all ordinary bore restrictions.
        for ind in annular_targets.targets(covered,tag,64):
            if time.monotonic()>=deadline or len(candidates)>=catalogue_limit or sampled_poses>=pose_limit:
                break
            if covered[ind]: continue
            coverage_stats[tag+"_targets"]+=1
            patch=int(labels[ids[ind]])
            stream=annular_variants(points[ind],ids[ind],annular_centers[patch],normals,
                labels,target,surface,pitch,resolution,profile,tilt,paint,cancel)
            admitted=0
            # Bound work per target so another selected annulus still gets a turn.
            target_deadline=min(deadline,time.monotonic()+.8)
            for j,item in enumerate(stream):
                if j>=96 or time.monotonic()>=target_deadline or len(candidates)>=catalogue_limit or sampled_poses>=pose_limit: break
                p,q,mode,speed,gap,patch=item
                key=(mode,tuple(np.round(p,5).ravel()),tuple(np.round(q,7).ravel()))
                if key in fingerprints: continue
                fingerprints.add(key)
                coverage_stats[tag+"_attempts"]+=1
                candidate=admit(p,q,int(sample_groups[ind]),mode,speed,gap,
                    maximum_gap=exterior_repair_limit(profile),primary_patch=int(patch),
                    exact_gap=gap,required_sample=ind,coverage_phase=tag)
                if candidate is not None:
                    admitted+=1; coverage_stats[tag+"_admitted"]+=1
                    if admitted>=2: break
        progress_callback(f"[NATIVE ANNULAR V5] {phase}: {coverage_stats[tag+'_targets']} targets; "
                          f"{coverage_stats[tag+'_admitted']} admitted alternatives")

    def coverage_repair(covered,deadline,phase,selector=None):
        coverage_stats[phase+"_rounds"]+=1
        for ind in (targets if selector is None else selector).targets(covered,phase,20):
            if time.monotonic()>=deadline or len(candidates)>=catalogue_limit or sampled_poses>=pose_limit:
                break
            if covered[ind]: continue
            coverage_stats[phase+"_targets"]+=1
            target_deadline=min(deadline,time.monotonic()+.65)
            # Try the deficit itself and nearby same-group exterior anchors;
            # an alternate center may safely reach a recessed target.
            nearby=tree.query_ball_point(points[ind],footprint/2)
            nearby=[i for i in nearby if eligible[i] and sample_groups[i]==sample_groups[ind] and i!=ind]
            nearby.sort(key=lambda i: (labels[ids[i]]==labels[ids[ind]],np.linalg.norm(points[i]-points[ind]),i))
            anchors=[ind]+nearby[:2]
            streams=[iter(variants(points[a],ids[a],normals,labels,target,surface,axis,pitch,resolution,
                                    profile,tilt,conveyor,paint,cancel)) for a in anchors]
            # Small regions and narrow trimmed boundaries also get short,
            # finer proposal tracks. All original admission rules still apply.
            streams.append(iter(variants(points[ind],ids[ind],normals,labels,target,surface,axis,
                max(resolution,pitch*.5),min(resolution,1.),profile,tilt,conveyor,paint,cancel)))
            admitted=0
            # Surface-first placement hypotheses: prioritize plausible poses and
            # X before a stroke is admitted; no heuristic removes candidates.
            if inverse_map is not None:
                pool=[]
                for _ in range(24):
                    if not streams or time.monotonic()>=target_deadline: break
                    stream=streams.pop(0); item=next(stream,None)
                    if item is None: continue
                    streams.append(stream)
                    p,q,mode,speed,gap,patch=item
                    offsets=_offsets(p,speed)
                    first,last=reach_interval(p,q,offsets,wp,wr,conveyor,t0,t1-offsets[-1],reach)
                    score=float("inf")
                    if first<=last:
                        _,score=guided_starts(p,q,offsets,first,last,[])
                    pool.append((score,item))
                pool.sort(key=lambda a:a[0])
                streams.insert(0,iter(item for _,item in pool))
                coverage_stats[phase+"_map_ranked"]+=len(pool)
            # Round robin anchors, including opposing sides of a boundary.
            for _ in range(48):
                if time.monotonic()>=target_deadline or len(candidates)>=catalogue_limit or sampled_poses>=pose_limit: break
                if not streams: break
                stream=streams.pop(0)
                item=next(stream,None)
                if item is None: continue
                streams.append(stream)
                p,q,mode,speed,gap,patch=item
                # Center patch follows projected anchor, not the target
                # sample: the target itself must be visibly hit.
                hit=surface.first_hit(p[0],p[0]+Rotation.from_quat(q[0]).apply([0.,0.,1.])*(gap+.25))
                if hit is None or not 0<=hit[1]<len(f) or not target[hit[1]] or labels[hit[1]]!=patch:
                    reject_group(int(sample_groups[ind]),"coverage_center_ray")
                    continue
                key=(mode,tuple(np.round(p,5).ravel()),tuple(np.round(q,7).ravel()))
                if key in fingerprints: continue
                fingerprints.add(key)
                coverage_stats[phase+"_attempts"]+=1
                candidate=admit(p,q,int(sample_groups[ind]),mode,speed,gap,
                    maximum_gap=exterior_repair_limit(profile),primary_patch=int(patch),
                    exact_gap=gap,required_sample=ind,coverage_phase=phase)
                if candidate is not None:
                    admitted+=1; coverage_stats[phase+"_admitted"]+=1
                    if admitted>=2: break
        progress_callback(f"[NATIVE COVERAGE V4] {phase}: {coverage_stats[phase+'_targets']} targets; "
                          f"{coverage_stats[phase+'_admitted']} admitted alternatives")
    catalogue_limit=max(len(candidates),max_candidates-min(48,max_candidates//20)) if model is not None else max_candidates
    coverage_stats["baseline_candidates"]=len(candidates)
    baseline_area=float(weights[potential].sum())
    if annular_centers:
        full_limit=catalogue_limit
        catalogue_limit=min(full_limit,len(candidates)+max(1,min(64,max_candidates//20)))
        annular_repair(potential,time.monotonic()+12.,"geometry")
        catalogue_limit=full_limit
    # Prioritize completely uncovered small patches before the larger
    # area-driven catalogue consumes the remaining optional budget.
    micro_patches={p for p in selected-protected
        if areas[target&(labels==p)].sum()<=4*footprint**2
        and not np.any(potential&(labels[ids]==p))}
    if micro_patches:
        micro=CoverageTargets(points,labels[ids],labels[ids],weights,
            np.isin(labels[ids],list(micro_patches)),max(resolution,pitch))
        # Keep the original recovery stage for every patch, even if this
        # smaller cell / shorter path pass does not find an alternative.
        coverage_repair(potential,time.monotonic()+4.,"geometry",selector=micro)
    if inverse_map is not None:
        # Separate phase: even a full geometric union needs IK-friendly short
        # alternatives. One bounded fair round over all eligible surface regions.
        coverage_repair(np.zeros(len(weights),bool),time.monotonic()+8.,"workspace")
    coverage_repair(potential,time.monotonic()+8.,"geometry")
    catalogue_limit=max_candidates
    feedback_remaining=min(12.,ik_search_seconds*.10)
    def feedback(covered,deadline,phase):
        nonlocal feedback_remaining
        if feedback_remaining<=0 or len(candidates)>=catalogue_limit or sampled_poses>=pose_limit: return
        before=time.monotonic()
        end=min(deadline,before+min(2.,feedback_remaining))
        if annular_centers:
            annular_repair(covered,min(end,before+.8),phase)
        coverage_repair(covered,end,phase)
        feedback_remaining-=time.monotonic()-before
    progress_callback(f"[NATIVE] Scheduling {len(candidates)} continuous candidates over {t1-t0:.3f}s")
    def materialize(ordered):
        proposals=[]
        for s,start,gain,reserve in ordered:
            ts=start+s.offsets
            world=s.local@wp[:3,:3].T/1000.+wp[:3,3]
            world[:,0]+=conveyor*ts/1000.
            world_q=(Rotation.from_matrix(wp[:3,:3])*Rotation.from_quat(s.quat)).as_quat()
            record=dict(group_id=s.group,strategy=s.strategy,start_s=start,end_s=float(ts[-1]),
                start_x_m=float(x0+conveyor*start/1000.),end_x_m=float(x0+conveyor*ts[-1]/1000.),
                earliest_start_s=s.earliest,latest_start_s=s.latest,reserved_before_s=reserve,
                relative_speed_mm_s=s.relative_speed,newly_covered_mm2=gain,coverage_phase=s.coverage_phase,world_tcp_m=world,
                world_quat_xyzw=world_q,times_s=ts,ik_status="NOT_CHECKED",ik_knots_checked=0)
            if hybrid:
                record["sparse_indices"]=list(s.sparse_indices)
            proposals.append(record)
        return proposals

    # Model unavailable: retain explicitly labelled geometry-only preview.
    # With a model, unresolved placements never enter the final schedule.
    def screen(s,start,deadline,*,seed_hint=None):
        from core.conveyor_native_model import screen_proposal
        proposal=materialize([(s,start,0.,0.)])[0]
        detail={}
        # Bound expensive branch recovery per placement, including long paths.
        budget=max(2.,min(10.,len(s.local)*.09))
        resume=isinstance(seed_hint,dict) and "resume" in seed_hint
        if resume:
            progress=len(seed_hint["resume"]["path"])
            remaining=max(1,len(s.local)-progress)
            budget=max(4.,min(20.,remaining*.12+3.)) if progress else max(3.,min(8.,remaining*.12+2.))
        status,count=screen_proposal(proposal,model,wr,worker_backend,cancel,
            min(deadline,time.monotonic()+budget),details=detail,seed_hint=seed_hint)
        if dynamic and status=="IK_KNOTS_PASSED":
            passed,reason=feasibility.bounds(proposal["times_s"],detail.get("joint_positions_rad",[]))
            detail["dynamic_preview_status"]="SPLINE_BOUNDS_PASSED" if passed else "SPLINE_BOUNDS_REJECTED"
            detail["dynamic_preview_reason"]=reason
            if passed and zone:
                from core.painting_zone import joint_quality
                detail["zone_quality"]=joint_quality(model,proposal["times_s"],
                    detail["joint_positions_rad"],feasibility.velocity,feasibility.acceleration,s.relative_speed,paint)
            if not passed:
                status="DYNAMIC_SPLINE_REJECTED"
        progress_callback(f"[NATIVE IK] Group {s.group} X={x0+conveyor*start/1000.:.5f}: "
            f"{status} ({count}/{len(s.local)} knots)"
            + (" [resumed exact X]" if resume else ""))
        detail.update(ik_status=status,ik_knots_checked=count)
        return status,count,detail
    # Recover geometry at a failed IK placement only. Preserve the center
    # ray target; every modified pose goes through the same dense admission.
    # Internal bore entry/clearance semantics and fixed-world strips are not
    # changed. Only the configured exterior distance cap can extend standoff.
    recovery_attempts=0
    def recover(s,deadline):
        nonlocal recovery_attempts
        if (s.internal or s.circular or s.strategy in {"STATIONARY_TCP","IK_POSE_ALTERNATIVE"}
                or recovery_attempts>=24 or len(candidates)>=max_candidates
                or time.monotonic()+.5>=deadline): return
        rotations=Rotation.from_quat(s.quat)
        axes=rotations.apply([0.,0.,1.])
        centers=[]; gaps=[]
        for p,axis in zip(s.local,axes):
            cancel()
            hit=surface.first_hit(p,p+axis*(s.standoff*1.15+.25))
            if hit is None: return
            centers.append(hit[0]); gaps.append(np.linalg.norm(hit[0]-p))
        centers=np.asarray(centers); gaps=np.asarray(gaps)
        changes=[]
        if tilt>1e-8:
            angle=min(10.,tilt/2)
            # Tilt toward either local X direction; configured tilt is
            # still checked against the actual surface normal in admit.
            changes.extend([(angle,0.),(-angle,0.)])
        distances=repair_distances(profile)
        if distances and distances[-1]>s.standoff+1e-8:
            changes.append((0.,distances[-1]-s.standoff))
        for angle,extra in changes:
            cancel()
            if recovery_attempts>=24 or time.monotonic()+.5>=deadline: break
            recovery_attempts+=1
            r=rotations*Rotation.from_euler("y",angle,degrees=True)
            gap=gaps+extra
            if extra and np.any(gap>exterior_repair_limit(profile)+1e-6): continue
            local=centers-gap[:,None]*r.apply([0.,0.,1.])
            p,q=_dense(local,r.as_quat(),resolution)
            admit(p,q,s.group,"IK_POSE_ALTERNATIVE",s.relative_speed,s.standoff+extra,
                  maximum_gap=exterior_repair_limit(profile) if extra else s.maximum_gap,
                  primary_patch=s.primary_patch,exact_gap=None if s.exact_gap is None else s.exact_gap+extra,
                  coverage_phase=s.coverage_phase)
    split_attempts=0
    def split(s,failed,deadline):
        nonlocal split_attempts
        # Never split internal entry/bore strokes or special circular paths.
        # A split has its own exact time/X interval and independently checked
        # spray footprint; it cannot inherit parents' credited area or IK.
        if s.internal or s.circular or len(s.local)<6:
            return
        if split_attempts>=40 or time.monotonic()+.5>=deadline: return
        split_attempts+=1
        cut=max(2,min(len(s.local)-3,int(failed)))
        intervals=((0,cut+1),(cut,len(s.local)))
        for a,b in intervals:
            cancel()
            if time.monotonic()+.5>=deadline: break
            mode="STATIONARY_TCP" if s.strategy=="STATIONARY_TCP" else "IK_SPLIT_TRACKING"
            admit(s.local[a:b].copy(),s.quat[a:b].copy(),s.group,mode,
                  s.relative_speed,s.standoff,maximum_gap=s.maximum_gap,
                  primary_patch=s.primary_patch,exact_gap=s.exact_gap,coverage_phase=s.coverage_phase)

    merge_attempts=0
    merged_pairs=set()
    def merge(route,deadline):
        """Propose adjoining exterior strokes; never stitch joint plans."""
        nonlocal merge_attempts
        # Consider nearby endpoints in the incumbent; no bridge over a void
        # or cross-patch connector. Full dense admission precedes fresh IK.
        for (a,*_),(b,*_) in zip(route,route[1:]):
            if time.monotonic()+.3>=deadline or merge_attempts>=12: break
            if (a is b or a.group!=b.group or a.primary_patch is None or
                    a.primary_patch!=b.primary_patch or a.circular or b.circular or
                    a.internal or b.internal or "STATIONARY_TCP" in (a.strategy,b.strategy) or
                    "IK_MERGED_TRACKING" in (a.strategy,b.strategy) or
                    a.relative_speed!=b.relative_speed or a.standoff!=b.standoff or
                    a.exact_gap!=b.exact_gap or a.maximum_gap!=b.maximum_gap or
                    len(a.local)+len(b.local)>128):
                continue
            key=(id(a),id(b))
            if key in merged_pairs: continue
            merged_pairs.add(key)
            gap=np.linalg.norm(a.local[-1]-b.local[0])
            angle=(Rotation.from_quat(a.quat[-1]).inv()*Rotation.from_quat(b.quat[0])).magnitude()
            if gap>resolution or angle>math.radians(5.): continue
            # An identical joint-independent endpoint can be deduplicated;
            # a zero-length rotation is not a paint stroke.
            if gap<1e-8 and angle>1e-8: continue
            start=1 if gap<1e-8 else 0
            merge_attempts+=1
            p,q=_dense(np.vstack((a.local,b.local[start:])),np.vstack((a.quat,b.quat[start:])),resolution)
            candidate=admit(p,q,a.group,"IK_MERGED_TRACKING",a.relative_speed,a.standoff,
                maximum_gap=a.maximum_gap,primary_patch=a.primary_patch,exact_gap=a.exact_gap,
                coverage_phase="merge")
            if candidate is not None:
                coverage_stats["merge_admitted"]+=1

    diagnostics=[]; search={}; workspace_records=[]
    feasible_union=np.zeros(len(weights),bool)
    if model is not None:
        from core.conveyor_native_workspace import map_workspace
        from Compute_Backend import axial_gpu_seed_batch
        import threading
        gpu_lock=threading.Lock()
        class WorkerBackend:
            # One GPU context/bounded kernel at a time, concurrent CPU traces.
            @property
            def cp(self): return backend.cp
            def run(self,*args,**kwargs):
                with gpu_lock: return backend.run(*args,**kwargs)
        worker_backend=WorkerBackend()
        inverse=np.linalg.inv(wr)
        def preseed(tasks,hints,deadline):
            if not tasks or time.monotonic()>=deadline: return hints
            use_gpu=getattr(backend,"cp",None) is not None
            if inverse_map is None and not use_gpu and not dynamic: return hints
            ps=[]; rs=[]; qs=[]; keys=[]; merged={}
            for i,t in tasks:
                s=candidates[i]; p=materialize([(s,t,0.,0.)])[0]
                ix=np.unique(np.linspace(0,len(s.local)-1,min(16,len(s.local)),dtype=int))
                xyz=p["world_tcp_m"][ix]@inverse[:3,:3].T+inverse[:3,3]
                rot=inverse[:3,:3]@Rotation.from_quat(p["world_quat_xyzw"][ix]).as_matrix()
                hint=hints.get((i,t))
                knots=(dict(hint.get("knots",{})) if isinstance(hint,dict)
                       else dict(enumerate(hint)) if hint is not None else {})
                if dynamic and s.preferred_start is not None and abs(t-s.preferred_start)<1e-9:
                    for k,j in (s.preferred_joints or {}).items(): knots.setdefault(k,j)
                alternatives={}
                if inverse_map is not None:
                    for k,choices in zip(ix,inverse_map.seeds(xyz,rot[:,:,2])):
                        alternatives[int(k)]=choices
                        if len(choices): knots.setdefault(int(k),choices[0])
                if joint_feedback is not None:
                    for k,choices in zip(ix,joint_feedback.seeds(xyz,rot[:,:,2])):
                        k=int(k)
                        alternatives[k]=list(choices)+list(alternatives.get(k,()))
                        if len(choices): knots.setdefault(k,choices[0])
                merged[(i,t)]={"knots":knots,"workspace_knots":alternatives,"gpu_knots":{},"gpu_alternatives":{},
                                  "first":knots.get(0),"last":knots.get(len(s.local)-1)}
                # Up to three diverse seed branches per sampled knot.
                # Bounded GPU batches run only until the shared deadline.
                if use_gpu:
                    for k,p,r in zip(ix,xyz,rot):
                        k=int(k)
                        choices=[knots.get(k,model.center)]
                        choices.extend(alternatives.get(k,())[:3])
                        choices.append(model.center)
                        if len(choices)<4 and hasattr(model,"seeds"):
                            choices.extend(model.seeds(model.center,4))
                        unique=[]
                        for q in choices:
                            if not any(np.linalg.norm(q-old)<.05 for old in unique):
                                unique.append(q)
                        for q in unique[:3]:
                            ps.append(p); rs.append(r); qs.append(q); keys.append(((i,t),k))
            if use_gpu and ps:
                # Bound work by 128 proposals per kernel batch, rather
                # than one giant launch. Retain every completed batch.
                for begin in range(0,len(ps),128):
                    if time.monotonic()>=deadline: break
                    sl=slice(begin,begin+128)
                    batch=axial_gpu_seed_batch(model,np.asarray(ps[sl]),np.asarray(rs[sl]),np.asarray(qs[sl]),worker_backend,cancel)
                    if len(batch)!=len(ps[sl]): break
                    for (key,k),seed in zip(keys[sl],batch):
                        entry=merged[key]
                        entry["gpu_alternatives"].setdefault(k,[]).append(seed)
                        entry["gpu_knots"].setdefault(k,seed)
                        entry["knots"].setdefault(k,seed)
                for key,value in merged.items():
                    value["first"]=value["knots"].get(0)
                    value["last"]=value["knots"].get(len(candidates[key[0]].local)-1)
            return merged
        def rank_starts(s,first,last,starts):
            preferred,score=guided_starts(s.local,s.quat,s.offsets,first,last,starts)
            if zone_prior is not None:
                preferred=zone_prior.rank(first,last,list(starts)+list(preferred),s.offsets)
                score=0.
            if dynamic and s.preferred_start is not None and first<=s.preferred_start<=last:
                preferred=[s.preferred_start]+[t for t in preferred if abs(t-s.preferred_start)>1e-9]
            return preferred,score
        search_start=time.monotonic()
        progress_callback(f"[NATIVE WORKSPACE] Parallel moving IK mapping; budget {ik_search_seconds:g}s")
        ordered,diagnostics,search,workspace_records,feasible_union=map_workspace(
            candidates,weights,wp,conveyor,paint,t0,t1,xstep,screen,cancel,
            search_start+ik_search_seconds,recover=recover,preseed=preseed,split=split,
            workers=ik_workers,progress=progress_callback,coverage_repair=feedback,merge=merge,
            rank_starts=rank_starts if inverse_map is not None or dynamic else None)
        search["elapsed_s"]=time.monotonic()-search_start
        proposals=materialize([p[:4] for p in ordered])
        for proposal,placement in zip(proposals,ordered):
            proposal.update(placement[4])
        progress_callback(f"[NATIVE IK SCHEDULE] {search['placements_tested']} placements tested; "
            f"{search['placements_passed']} passed; {len(proposals)} scheduled strokes; {search['optimizer']}")
    else:
        ordered=schedule(candidates,weights,wp,conveyor,paint,t0,t1,cancel)
        proposals=materialize(ordered)
    covered=np.zeros(len(weights),bool); ik_covered=np.zeros(len(weights),bool)
    for index,(placement,proposal) in enumerate(zip(ordered,proposals),1):
        s=placement[0]; covered[s.hits]=True
        proposal.update(stroke_id=index,surface_ids=s.patch_ids)
        if proposal["ik_status"]=="IK_KNOTS_PASSED": ik_covered[s.hits]=True
    transfers=[]
    for a,b in zip(proposals,proposals[1:]):
        transfers.append(dict(from_stroke=a["stroke_id"],to_stroke=b["stroke_id"],
            start_s=a["end_s"],end_s=b["start_s"],duration_s=b["start_s"]-a["end_s"],
            status="UNPLANNED_TRANSFER_GAP"))
    def stats(mask,*,fractions=True):
        subset=mask[ids]
        full=covered&subset; possible=potential&subset
        def fraction(m):
            return np.clip(np.divide(np.bincount(ids[m],weights=weights[m],minlength=len(f)),areas,
                out=np.zeros(len(f)),where=areas>0),0,1)
        heatmaps=dict(target_mask=mask,face_fraction=fraction(full),geometry_face_fraction=fraction(possible),
            workspace_ik_face_fraction=fraction(feasible_union&subset)) if fractions else {}
        return dict(**heatmaps,
            ik_uncovered_samples=int(np.sum(subset&~feasible_union)) if model is not None else None,
            target_area_mm2=float(weights[subset].sum()),covered_area_mm2=float(weights[full].sum()),
            potential_area_mm2=float(weights[possible].sum()),workspace_ik_area_mm2=float(weights[feasible_union&subset].sum()),ik_area_mm2=float(weights[ik_covered&subset].sum()),all_samples_covered=bool(np.all(covered[subset])),
            uncovered_samples=int(np.sum(subset&~covered)),
            no_candidate_samples=int(np.sum(subset&~potential)))
    result=stats(target)
    result.update(status="TIMED_GEOMETRY_PROPOSAL_ONLY",
        coverage_version="ZONE_V2" if zone else "DYNAMIC_V1" if dynamic else "HYBRID_V1" if hybrid else "V6",inverse_workspace=map_report,coverage_repair=dict(coverage_stats),baseline_geometry_area_mm2=baseline_area,
        protected_target_samples=int(np.sum(~eligible)),
        surface_coverage=[dict(surface_id=p,group_id=groups[p],**stats(target&(labels==p),fractions=False),
            generation_method=base["patch_summary"].get(p,{}).get("method","unknown"),
            standard_strokes=base["patch_summary"].get(p,{}).get("groups",0),
            protected_recovery=p in protected,
            annular_recovery_eligible=p in annular_centers,
            annular_candidates=sum(s.primary_patch==p and s.coverage_phase.startswith("annular_") for s in candidates),
            generation_note=base["patch_summary"].get(p,{}).get("internal",{}).get("reason","") or "",
            group_admitted_candidates=sum(s.group==groups[p] for s in candidates),
            group_geometry_rejections="; ".join(f"{k}:{n}" for k,n in group_rejections.get(groups[p],{}).most_common())
                if groups[p] in group_rejections else "") for p in sorted(selected)],
        schedule_kind="IK_SCREENED" if model is not None else "GEOMETRY_ONLY",
        ik_search=search,ik_diagnostics=diagnostics,workspace_records=workspace_records,transfers=transfers,ik_pose_recovery_attempts=recovery_attempts,ik_split_attempts=split_attempts,ik_merge_attempts=merge_attempts,
        paint_time_s=sum(p["end_s"]-p["start_s"] for p in proposals),
        transfer_gap_s=sum(p["duration_s"] for p in transfers),
        groups=[
        dict(group_id=gid,**stats(target&np.isin(labels,[p for p,g in groups.items() if g==gid])),
             proposals=[p for p in proposals if p["group_id"]==gid])
        for gid in sorted(set(groups.values()))],proposals=proposals,
        speed_mm_s=conveyor,paint_speed_mm_s=paint,start_x_m=float(x0),
        planning_origin_x_m=float(x0),current_product_x_m=current_x,
        time_reference="OFFLINE_CONFIGURED_WORKSPACE_START",
        strokes_before_current_x=sum(p["start_x_m"]<current_x-1e-9 for p in proposals),
        workspace_min_x_m=lo,workspace_max_x_m=hi,window_start_s=t0,window_end_s=t1,
        resolution_mm=resolution,coverage_sampling=sampling,repair_sampling=report.get("sampling",{}),backend=backend.name,gpu_batches=backend.gpu_calls-gpu_before,
        elapsed_s=time.monotonic()-started,candidates=len(candidates),rejected=dict(rejected),
        reach_envelope_checked=reach is not None,reach_reason=reach_reason)
    if zone: result["painting_zone"]=zone_prior.report
    if hybrid: result["hybrid_optimization"]=hybrid_stats
    if dynamic:
        result["dynamic_preview"]=dict(feasibility.stats, speeds_mm_s=list(feasibility.speeds),
            scheduled_bounds_passed=sum(p.get("dynamic_preview_status")=="SPLINE_BOUNDS_PASSED" for p in proposals),
            velocity_rad_s=feasibility.velocity.tolist(),acceleration_rad_s2=feasibility.acceleration.tolist(),
            status="SAMPLED_IK_AND_SPLINE_BOUNDS_ONLY")
    cancel()
    return result


_TIME_REFERENCE_FIELDS=("time_reference","planning_origin_x_m","current_product_x_m",
                        "before_current_product_x")


def _time_reference_metadata(result,x):
    current=result.get("current_product_x_m",result["start_x_m"])
    return dict(time_reference=result.get("time_reference","PREVIEW_START"),
                planning_origin_x_m=result["start_x_m"],current_product_x_m=current,
                before_current_product_x=x<current-1e-9)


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
            fields=["native_preview_time_s","status","group","strategy","product_world_x_m",
                "relative_speed_mm_s","ik_status","preview_world_tcp_x_m","preview_world_tcp_y_m",
                "preview_world_tcp_z_m","preview_world_qx","preview_world_qy","preview_world_qz","preview_world_qw",
                "stroke_id","surface_ids","row_kind","preview_spray_intent","interval_start_s","interval_end_s",
                "ik_knots_checked","ik_knots_total","validation_scope","from_stroke","to_stroke",
                "ik_fk_world_tcp_x_m","ik_fk_world_tcp_y_m","ik_fk_world_tcp_z_m",
                "ik_fk_world_qx","ik_fk_world_qy","ik_fk_world_qz","ik_fk_world_qw"]
            joint_names=[f"openarmx_left_joint{i}" for i in range(1,8)]
            writer=csv.DictWriter(stream,fieldnames=fields+[name+"_rad" for name in joint_names]+list(_TIME_REFERENCE_FIELDS)+["coverage_phase"])
            writer.writeheader()
            transfers={t["to_stroke"]:t for t in result.get("transfers",[])}
            for index,p in enumerate(result["proposals"],1):
                stroke_id=p.get("stroke_id",index)
                gap=transfers.get(stroke_id)
                if gap and gap["end_s"]>gap["start_s"]+1e-9:
                    t=(gap["start_s"]+gap["end_s"])/2
                    writer.writerow(dict(native_preview_time_s=t,status=result["status"],
                        product_world_x_m=result["start_x_m"]+t*result["speed_mm_s"]/1000.,
                        row_kind="TRANSFER_GAP",preview_spray_intent="OFF",
                        interval_start_s=gap["start_s"],interval_end_s=gap["end_s"],
                        from_stroke=gap["from_stroke"],to_stroke=stroke_id,
                        ik_status="NOT_CHECKED",validation_scope="UNPLANNED_TRANSFER_GAP",
                        **_time_reference_metadata(result,result["start_x_m"]+t*result["speed_mm_s"]/1000.)))
                for i,(t,xyz,q) in enumerate(zip(p["times_s"],p["world_tcp_m"],p["world_quat_xyzw"])):
                    row=dict(zip(fields[:14],[t,result["status"],p["group_id"],p["strategy"],
                        result["start_x_m"]+t*result["speed_mm_s"]/1000.,
                        p["relative_speed_mm_s"],p["ik_status"],*xyz,*q]))
                    row.update(coverage_phase=p.get("coverage_phase",""),stroke_id=stroke_id,surface_ids=";".join(map(str,p.get("surface_ids",[]))),
                        row_kind="STROKE_KNOT",preview_spray_intent="ON_PROPOSAL",
                        interval_start_s=p["start_s"],interval_end_s=p["end_s"],
                        ik_knots_checked=p["ik_knots_checked"],ik_knots_total=len(p["times_s"]),
                        validation_scope="AXIAL_IK_KNOTS_ONLY" if p["ik_status"]=="IK_KNOTS_PASSED" else "GEOMETRY_ONLY")
                    if "joint_positions_rad" in p:
                        row.update(zip(fields[25:32], [*p["actual_world_tcp_m"][i],*p["actual_world_quat_xyzw"][i]]))
                        row.update({name+"_rad":value for name,value in zip(p["joint_names"],p["joint_positions_rad"][i])
                            if name in joint_names})
                    row.update(_time_reference_metadata(result,row["product_world_x_m"]))
                    writer.writerow(row)
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)

def save_ik_diagnostics_csv(path,result):
    """Failed trial placements are not part of the timed schedule."""
    import csv
    from pathlib import Path
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new filename with no controller companion")
    fields=["record_type","group_id","strategy","start_s","product_world_x_m",
            "ik_status","ik_knots_checked","knots","failed_knot","attempts"]
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields+list(_TIME_REFERENCE_FIELDS))
        writer.writeheader()
        for d in result.get("ik_diagnostics",[]):
            writer.writerow(dict(d,record_type="REJECTED_TRIAL_NOT_SCHEDULED",
                product_world_x_m=result["start_x_m"]+d["start_s"]*result["speed_mm_s"]/1000.,
                **_time_reference_metadata(result,result["start_x_m"]+d["start_s"]*result["speed_mm_s"]/1000.)))

def save_workspace_csv(path,result):
    """Exact tested X placements, not interpolated feasible intervals."""
    import csv
    from pathlib import Path
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new filename with no controller companion")
    fields=["record_type","candidate_id","group_id","surface_ids","strategy","start_s","end_s",
            "product_world_x_m","product_end_x_m","ik_status","ik_knots_checked","knots","failed_knot",
            "candidate_area_mm2","scheduled","attempts"]
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields+list(_TIME_REFERENCE_FIELDS))
        writer.writeheader()
        for d in result.get("workspace_records",[]):
            writer.writerow(dict(d,record_type="EXACT_TESTED_PLACEMENT_NOT_EXECUTABLE",
                product_world_x_m=result["start_x_m"]+d["start_s"]*result["speed_mm_s"]/1000.,
                product_end_x_m=result["start_x_m"]+d["end_s"]*result["speed_mm_s"]/1000.,
                **_time_reference_metadata(result,result["start_x_m"]+d["start_s"]*result["speed_mm_s"]/1000.)))


def save_surface_coverage_csv(path,result):
    """Unique area per selected patch, not a sum of overlapping strokes."""
    import csv
    from pathlib import Path
    from core.standard_x_coverage import coverage_text
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Choose a new filename with no controller companion")
    fields=["status","surface_id","group_id","schedule_kind","target_area_mm2",
            "potential_area_mm2","workspace_ik_area_mm2","covered_area_mm2","ik_area_mm2",
            "geometry_percent","workspace_ik_percent","scheduled_percent",
            "no_candidate_samples","ik_uncovered_samples","uncovered_samples","all_samples_covered",
            "generation_method","standard_strokes","protected_recovery","annular_recovery_eligible","annular_candidates","generation_note",
            "group_admitted_candidates","group_geometry_rejections"]
    checked=result["schedule_kind"]=="IK_SCREENED"
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for s in result["surface_coverage"]:
            area=s["target_area_mm2"]
            def percent(key,complete):
                return coverage_text(100*s[key]/area,complete)
            row=dict(s,status="SAMPLED_COVERAGE_ONLY_NOT_EXECUTABLE",schedule_kind=result["schedule_kind"],
                     geometry_percent=percent("potential_area_mm2",s["no_candidate_samples"]==0),
                     workspace_ik_percent=percent("workspace_ik_area_mm2",s["ik_uncovered_samples"]==0) if checked else "",
                     scheduled_percent=percent("covered_area_mm2",s["all_samples_covered"]))
            if not checked:
                row["workspace_ik_area_mm2"]=row["ik_area_mm2"]=""
            writer.writerow(row)
