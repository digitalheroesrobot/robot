"""Experimental fixed-world-TCP sweep proposals; never an execution route.

All mesh geometry is in product-local millimetres. Product moves in +World X.
Each selected group gets an independent set-cover search; windows may overlap
and must not be treated as a robot schedule. No deposited thickness is inferred.
"""
import math
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.compute_backend import get_backend, cone_mask
from core.conveyor_preview import rigid_transform
from core.fast_paint_coverage import VTKSurface, _triangle_samples
from core.internal_bore import detect_bore
from core.standard_waypoints import validate_surface_groups, progress_event, _axis


def _basis(axis):
    a = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, a)
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(axis, u)))


def _anchors(points, normals, patches, axis, pitch, limit):
    """One representative per transverse strip/normal bin, deterministically."""
    basis = _basis(axis)
    xy = points @ basis
    origin = xy.min(axis=0)
    grid = np.floor((xy-origin)/pitch).astype(np.int64)
    direction = np.rint(normals*3.).astype(np.int64)
    keys = np.column_stack((patches, grid, direction))
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    counts = np.bincount(inv)
    centers = np.column_stack([np.bincount(inv, weights=points[:, k])/counts for k in range(3)])
    dist = np.linalg.norm(points-centers[inv], axis=1)
    order = np.lexsort((np.arange(len(points)), dist, inv))
    ids = order[np.r_[True, np.diff(inv[order]) != 0]]
    total = len(ids)
    if total > limit:
        ids = ids[np.unique(np.linspace(0, total-1, limit).astype(int))]
    return ids, total


def _station_windows(nozzle, direction, axis, xref, lo, hi, points, ids, normals,
                     target_mask, surface, tree, d, tangent, tilt, dx, backend, cancel,
                     rejected, max_samples=2000):
    """Sweep a fixed world nozzle in the product frame, splitting invalid gaps."""
    max_axial = d / math.cos(math.atan(tangent)) * 1.15
    radius = max_axial * math.sqrt(1+tangent*tangent)
    projection = (nozzle-points) @ axis
    begin = max(lo, xref + (float(projection.min())-radius)/1000.)
    end = min(hi, xref + (float(projection.max())+radius)/1000.)
    if end <= begin:
        return []
    count = max(2, math.ceil((end-begin)*1000./dx)+1)
    if count > max_samples:
        rejected["station_sample_budget"] += 1
        return []
    xs = np.linspace(begin, end, count)
    origins = nozzle[None,:] - 1000.*(xs-xref)[:,None]*axis
    windows = []
    run_start = None
    run_end = None
    seen = np.zeros(len(points), bool)
    cos_tilt = math.cos(math.radians(tilt))

    def flush():
        nonlocal run_start, run_end
        if run_start is not None and run_end > run_start and seen.any():
            windows.append((float(run_start), float(run_end), np.flatnonzero(seen)))
        run_start = run_end = None
        seen[:] = False

    # Batch cone arithmetic across many time samples, while exact mesh
    # collision and visibility remain on CPU. Chunk by association count.
    for start in range(0, count, 32):
        cancel()
        chunk = origins[start:start+32]
        nearby = tree.query_ball_point(chunk, radius)
        pairs = sum(map(len, nearby))
        # Avoid an unbounded dense association array on highly tessellated CAD.
        if pairs > 300_000:
            batches = [(i, i+1) for i in range(len(chunk))]
        else:
            batches = [(0, len(chunk))]
        for a,b in batches:
            lengths = np.array([len(n) for n in nearby[a:b]], dtype=int)
            if lengths.sum():
                local = np.repeat(np.arange(a,b), lengths)
                pt = np.concatenate([np.asarray(n,int) for n in nearby[a:b]])
                mask = cone_mask(points[pt]-chunk[local], normals[ids[pt]], direction,
                                 tangent,max_axial,backend)
                # The existing cone check is only broad phase. Enforce the
                # approved axis tilt and nominal distance on every credited hit.
                delta = points[pt]-chunk[local]
                distances = np.linalg.norm(delta,axis=1)
                mask &= ((normals[ids[pt]] @ -direction >= cos_tilt-1e-10) &
                         (distances >= d-1e-6) & (distances <= radius))
                local,pt = local[mask],pt[mask]
            else:
                local,pt = np.empty(0,int),np.empty(0,int)
            for i in range(a,b):
                cancel()
                origin = chunk[i]
                hit_ids = pt[local==i]
                if not len(hit_ids):
                    flush()
                    continue
                _, _, gap = surface.closest_point(origin)
                if not math.isfinite(gap) or gap < d-1e-6:
                    rejected["minimum_full_mesh_gap"] += 1
                    flush()
                    continue
                # The center ray must strike an approved selected face, not
                # an occluder/void; off-axis credit alone cannot admit a pose.
                center = surface.first_hit(origin, origin+direction*d*1.15)
                if center is None:
                    rejected["center_ray"] += 1
                    flush()
                    continue
                point, face = center
                if (not 0 <= face < len(target_mask) or not target_mask[face]
                        or normals[face] @ -direction < cos_tilt-1e-10
                        or not d-1e-6 <= np.linalg.norm(point-origin) <= d*1.15+1e-6):
                    rejected["center_ray"] += 1
                    flush()
                    continue
                if surface.collides(origin,direction):
                    rejected["gun_collision"] += 1
                    flush()
                    continue
                hits = hit_ids[~seen[hit_ids]]
                if len(hits):
                    seen[hits[surface.visible(origin,points[hits])]] = True
                x = xs[start+i]
                if run_start is None:
                    run_start = x
                run_end = x
    flush()
    return windows


def generate(vertices, faces, labels, allowed, selected, profile, spacing_mm,
             world_product, world_robot, motion, painting_speed_mm_s, cancel_event,
             *, surface_groups=None, methods=None, tilt_deg=10.,
             progress_callback=lambda _:None, backend=None, surface_factory=VTKSurface,
             anchor_budget=96, sample_budget=500_000):
    """Return independent, sparse fixed-TCP sweep candidates and CAD heatmap."""
    start = time.monotonic()
    def cancel():
        if cancel_event.is_set():
            raise RuntimeError("Conveyor-assisted generation cancelled")
    cancel()
    v=np.asarray(vertices,float); f=np.asarray(faces,int)
    labels=np.asarray(labels,int); allowed=np.asarray(allowed,bool)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
            f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v)
            or labels.shape!=(len(f),) or allowed.shape!=(len(f),)):
        raise ValueError("Invalid CAD geometry or classifications")
    wp=rigid_transform(world_product); wr=rigid_transform(world_robot)
    selected=set(map(int,selected))
    assignments=validate_surface_groups(selected,surface_groups)
    target=allowed & np.isin(labels,list(selected))
    if not isinstance(anchor_budget,int) or anchor_budget<1 or sample_budget<1:
        raise ValueError("Invalid preview sampling budget")
    if not selected or not target.any():
        raise ValueError("Select approved paintable surfaces first")
    d=float(profile["standoff_mm"]); cone=float(profile["spray_cone_angle_deg"])
    spacing=float(spacing_mm); tilt=float(tilt_deg); paint=float(painting_speed_mm_s)
    speed=float(motion["workspace_conveyor_speed_mm_s"])
    x0=float(wp[0,3]); lo=max(x0,float(motion["workspace_x_min_m"])); hi=float(motion["workspace_x_max_m"])
    xstep=float(motion["workspace_x_resolution_mm"])
    overlap=float(profile.get("overlap_percent", 0.))
    if (not np.isfinite([d,cone,spacing,tilt,paint,speed,lo,hi,xstep,overlap]).all()
            or d<50. or not 0.<cone<150. or spacing<=0 or xstep<=0 or paint<=0
            or speed<0 or not 0<=tilt<=45. or not 0<=overlap<100):
        raise ValueError("Invalid configured spray, conveyor or painting settings")
    if speed==0:
        raise ValueError("Conveyor speed is zero: no conveyor sweep is possible. Use Generate Standard Waypoints.")
    if speed>paint+1e-9:
        raise ValueError("Conveyor speed exceeds the configured painting speed maximum for fixed TCP. Use the existing compensated workflow.")
    if lo>=hi:
        raise ValueError("No forward conveyor workspace remains from the configured product X")
    tangent=math.tan(math.radians(cone/2))
    footprint=2*d*tangent
    resolution=min(5.,spacing,footprint/8)
    pitch=min(spacing,footprint*(1-overlap/100)/2)
    dx=min(resolution,xstep,footprint/8)
    axis=wp[:3,:3].T @ np.array([1.,0.,0.])
    backend=get_backend() if backend is None else backend
    gpu_before=backend.gpu_calls
    progress_callback(f"[CONVEYOR COMPUTE] {backend.name}: {backend.device}; {backend.reason}")
    surface=surface_factory(v,f,profile,1.,solid_gun=True)
    points,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,cancel_event,
                                                    sample_budget,backend=backend)
    normals=cross/np.maximum(2*areas[:,None],1e-30)
    if any(not np.any((labels==p)&target&(areas>0)) for p in selected):
        raise ValueError("Selected surface has no positive approved area")
    methods=methods or {}
    unsupported=set()
    for p in sorted(selected):
        cancel()
        patch_ids=np.flatnonzero((labels==p)&(areas>0))
        if (str(methods.get(p,"")).startswith("internal_") or
                detect_bore(v,f,patch_ids,cross,2*areas) is not None):
            unsupported.add(p)
    result_groups=[]; full_covered=np.zeros(len(points),bool)
    groups=sorted(set(assignments.values()))
    for k,gid in enumerate(groups):
        cancel()
        patch_list=[p for p,g in assignments.items() if g==gid]
        group_target=target & np.isin(labels,patch_list)
        eligible=group_target & ~np.isin(labels,list(unsupported))
        si=np.flatnonzero(group_target[ids])
        local=points[si]; fi=ids[si]; w=weights[si]
        local_eligible=np.flatnonzero(eligible[fi])
        candidates=[]; rejected=Counter(); raw_count=0; tested=0
        covered=np.zeros(len(si),bool)
        if len(local_eligible):
            tree=cKDTree(local)
            chosen,raw_count=_anchors(local[local_eligible],normals[fi[local_eligible]],
                                       labels[fi[local_eligible]],axis,pitch,anchor_budget)
            anchors=local_eligible[chosen]
            for i,index in enumerate(anchors):
                cancel()
                # Normal-aligned and two bounded fixed-angle alternatives.
                n=normals[fi[index]]
                tilt_axis=axis-n*(axis@n)
                l=np.linalg.norm(tilt_axis)
                alternatives=[n]
                angle=math.radians(min(tilt,15.))
                if l>1e-8 and angle>0:
                    alternatives.extend(n*math.cos(angle)+sign*tilt_axis/l*math.sin(angle) for sign in (-1,1))
                for outward in alternatives:
                    cancel()
                    tested+=1
                    nozzle=local[index]+outward*d/float(outward@n)
                    # Heuristic station along World X nearest installed robot X;
                    # this is not a reachability or IK proof.
                    reference=float(np.clip(wr[0,3]-(wp[:3,:3]@nozzle)[0]/1000.,lo,hi))
                    world=wp[:3,:3]@nozzle/1000.+wp[:3,3]
                    world[0]+=reference-x0
                    # Only eligible exterior samples count; keep unsupported
                    # bore samples in denominator (and therefore visibly red).
                    for a,b,hit in _station_windows(nozzle,-outward,axis,reference,lo,hi,
                            local,fi,normals,eligible,surface,tree,d,tangent,tilt,dx,
                            backend,cancel,rejected):
                        hit=hit[eligible[fi[hit]]]
                        if len(hit):
                            candidates.append(dict(start_x_m=a,end_x_m=b,hit=hit,
                                tcp_world_m=world.tolist(),axis_world=(wp[:3,:3]@-outward).tolist(),
                                quaternion_world_xyzw=Rotation.from_matrix(wp[:3,:3] @ _axis(outward)).as_quat().tolist(),
                                tilt_deg=math.degrees(math.acos(np.clip(outward@n,-1.,1.)))))
                if i%5==0 or i==len(anchors)-1:
                    progress_event(progress_callback,"coverage",
                        f"Group {gid}: {i+1}/{len(anchors)} station anchors, {len(candidates)} valid sampled windows",
                        done=i+1,total=len(anchors))
                if sum(len(c["hit"]) for c in candidates)>8_000_000:
                    rejected["association_budget"]+=1
                    break
        # Weighted set cover (independent group potential; no transfer timing).
        proposals=[]
        while candidates:
            cancel()
            gains=[float(w[c["hit"][~covered[c["hit"]]]].sum()) for c in candidates]
            best=int(np.argmax(gains)); gain=gains[best]
            if gain<=0:
                break
            c=candidates.pop(best)
            covered[c["hit"]]=True
            proposal={key:value for key,value in c.items() if key!="hit"}
            proposal.update(group_id=gid, start_s=1000*(c["start_x_m"]-x0)/speed,
                            end_s=1000*(c["end_x_m"]-x0)/speed, newly_covered_mm2=gain)
            proposals.append(proposal)
            if covered.all():
                break
        full_covered[si]=covered
        total=float(w.sum()); area=float(w[covered].sum())
        frac=np.divide(np.bincount(fi[covered],weights=w[covered],minlength=len(f)),areas,
                       out=np.zeros(len(f)),where=areas>0)
        result_groups.append(dict(group_id=gid,patches=patch_list,proposals=proposals,
            target_area_mm2=total,covered_area_mm2=area,all_samples_covered=bool(covered.all()),
            coverage_percent=100*area/total,uncovered_samples=int((~covered).sum()),
            face_fraction=np.clip(frac,0,1),target_mask=group_target,anchors_available=raw_count,
            anchor_budget=anchor_budget,
            pose_candidates_tested=tested,rejected=dict(rejected),unsupported_patches=sorted(unsupported.intersection(patch_list))))
        progress_callback(f"Group {gid}: {len(proposals)} fixed station proposals, {area:.1f}/{total:.1f} mm² sampled coverage")
    fractions=np.divide(np.bincount(ids[full_covered],weights=weights[full_covered],minlength=len(f)),
                        areas,out=np.zeros(len(f)),where=areas>0)
    cancel()
    return dict(status="GEOMETRIC_PREVIEW_ONLY",groups=result_groups,face_fraction=np.clip(fractions,0,1),
        target_mask=target, target_area_mm2=float(weights.sum()),covered_area_mm2=float(weights[full_covered].sum()),
        all_samples_covered=bool(full_covered.all()),speed_mm_s=speed,paint_speed_mm_s=paint,
        start_x_m=x0, workspace_min_x_m=lo, workspace_max_x_m=hi, resolution_mm=resolution,
        sweep_step_mm=dx, backend=backend.name,gpu_batches=backend.gpu_calls-gpu_before,
        elapsed_s=time.monotonic()-start,unsupported_patches=sorted(unsupported))
