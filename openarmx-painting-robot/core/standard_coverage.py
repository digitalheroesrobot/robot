"""Bounded, selected-surface geometric coverage repair for standard strokes."""
import math
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from core.compute_backend import get_backend
from core.standard_adaptive_standoff import stroke_distance,repair_distances
from core.fast_paint_coverage import _triangle_samples,cone_hit_indices,route_samples


def refine_tcp_spacing(strokes,vertices,faces,labels,allowed,surface,spacing,standoff,cancel,*,clearance=None):
    """Keep the configured maximum TCP spacing, including offset curved walls."""
    from core.standard_waypoints import _axis
    labels=np.asarray(labels); allowed=np.asarray(allowed,bool)
    if clearance is None:
        from core.standard_clearance import AdjacentStandoff
        clearance=AdjacentStandoff(vertices,faces,labels)
    output=[]; rejected=0; count=0
    for stroke in strokes:
        points=stroke["points"]
        if stroke.get("pattern","").startswith("internal_"):
            # Entry/exit witness belongs to the whole pass; never synthesize
            # new internal knots or endpoints without another insertion check.
            if all(np.linalg.norm(b["nozzle"]-a["nozzle"])<=spacing+1e-8 for a,b in zip(points,points[1:])):
                output.append(stroke); count+=len(points)
                if count>30000: raise ValueError("Standard TCP sampling budget exceeded")
            else: rejected+=1
            continue
        run=[points[0]]
        def flush():
            nonlocal run,count
            if len(run)>=2:
                output.append(dict(stroke,points=run))
                count+=len(run)
                if count>30000: raise ValueError("Standard TCP sampling budget exceeded")
            run=[]
        for a,b in zip(points,points[1:]):
            cancel()
            gap=np.linalg.norm(b["nozzle"]-a["nozzle"])
            if gap<=spacing+1e-8:
                run.append(b); continue
            angle=math.acos(float(np.clip(a["normal"]@b["normal"],-1,1)))
            bound=np.linalg.norm(b["surface"]-a["surface"])+standoff*angle
            n=max(2,int(math.ceil(bound/(.85*spacing))))
            if n>30000: raise ValueError("Standard TCP sampling budget exceeded")
            added=[]; prev=a
            for t in np.linspace(0,1,n+1)[1:-1]:
                cancel()
                desired=(1-t)*a["surface"]+t*b["surface"]
                p,face,error=surface.closest_point(desired)
                if not 0<=face<len(faces) or not allowed[face] or labels[face]!=stroke["patch_id"] or error>max(.25,spacing*.1):
                    break
                normal=(1-t)*a["normal"]+t*b["normal"]; normal/=np.linalg.norm(normal)
                nozzle=p+standoff*normal
                if (np.linalg.norm(nozzle-prev["nozzle"])>spacing+1e-8 or
                        surface.collides(nozzle,-normal) or not surface.visible(nozzle,[p])[0] or
                        clearance.too_close(nozzle,stroke["patch_id"],standoff)): break
                rot=_axis(normal,Rotation.from_quat(prev["quat"]).as_matrix()[:,0])
                prev=dict(surface=p,normal=normal,nozzle=nozzle,quat=Rotation.from_matrix(rot).as_quat(),face=face)
                added.append(prev)
            if len(added)==n-1 and np.linalg.norm(b["nozzle"]-prev["nozzle"])<=spacing+1e-8:
                run.extend(added); run.append(b)
            else:
                rejected+=1; flush(); run=[b]
        flush()
    return output,rejected


def optimize_coverage(vertices,faces,labels,allowed,selected,strokes,profile,spacing,pitch,
                      surface,cancel,progress,*,max_repairs=32,max_attempts=128,repair_seconds=20.,max_points=30000,clearance=None,circular_patches=None,internal_patches=None,geometry_tilt_deg=45.,boundary_seconds=8.,max_boundary_attempts=32,offset_repair_enabled=True,adaptive_sampling=False):
    """Accumulate coverage once, then admit only safe independent positive-gain strokes."""
    from core.standard_waypoints import _axis,progress_event,generate
    from core.standard_spray_patterns import circular_pattern
    v=np.asarray(vertices,float); f=np.asarray(faces,int); labels=np.asarray(labels,int)
    if clearance is None:
        from core.standard_clearance import AdjacentStandoff
        clearance=AdjacentStandoff(v,f,labels)
    if not np.isfinite(geometry_tilt_deg) or not 0<=geometry_tilt_deg<=45.:
        raise ValueError("Invalid boundary spray-axis tilt limit")
    target=np.asarray(allowed,bool)&np.isin(labels,list(selected))
    # Approved neighboring surfaces are geometric context even if not selected.
    # Only target samples can receive coverage credit or become spray targets.
    boundary_target=np.asarray(allowed,bool)
    from core.standard_clearance import internal_neighbor_standoff
    bore_neighbor_gap=internal_neighbor_standoff(profile)
    d=float(profile["standoff_mm"]); half=math.radians(float(profile["spray_cone_angle_deg"])/2)
    tangent=math.tan(half); resolution=min(5.,spacing,2*d*tangent/8)
    progress_event(progress,"coverage","Sampling selected paintable surfaces")
    class CancelAdapter:
        def is_set(self):
            cancel()
            return False
    backend=get_backend()
    sampling={}
    points,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,CancelAdapter(),1_000_000,
        backend=backend,adaptive=adaptive_sampling,sampling_report=sampling)
    if adaptive_sampling and (sampling["coarsened"] or sampling["triangle_floor_increased"]):
        progress_event(progress,"coverage",f"Repair surface sampling: {sampling['requested_resolution_mm']:.3f} → "
            f"{sampling['effective_resolution_mm']:.3f} mm; {sampling['sample_count']:,} samples. "
            "Original mesh and pose checks unchanged.")
    normals=cross/np.maximum(2*areas[:,None],1e-30)
    tree=cKDTree(points); covered=np.zeros(len(points),bool)
    max_axial=d/math.cos(half)*1.15; radius=max_axial/math.cos(half)
    total=float(weights.sum())
    def percent(): return 100.*float(weights[covered].sum())/total
    def poses(stroke):
        records=[dict(position_mm=p["nozzle"],direction=-p["normal"],spray_on=True,
                      stroke_id=0,group_id=0) for p in stroke["points"]]
        return route_samples(records,min(resolution,spacing/2),angle_deg=2.5)
    patch_masks={}
    def evaluate(stroke):
        # Collision check all sampled poses, including between guide knots.
        # Do not credit a partially blocked stroke or an untested transfer.
        trial=covered.copy()
        patch=stroke["patch_id"]
        planar_circle=stroke.get("pattern")=="planar_circle"
        internal=stroke.get("pattern","").startswith("internal_")
        if planar_circle and patch not in patch_masks:
            patch_masks[patch]=target&(labels==patch)
        boundary=stroke.get("pattern")=="boundary_repair"
        offset_repair=stroke.get("pattern")=="surface_offset_repair"
        actual_d=stroke_distance(stroke,profile)
        actual_axial=actual_d/math.cos(half)*1.15
        actual_radius=actual_axial/math.cos(half)
        neighbor=stroke.get("boundary_neighbor_patch")
        dual=bool(np.any(target&(labels==neighbor))) if boundary else False
        # Only approved, selected surfaces may participate; a neighboring
        # surface in a different group is a clearance constraint, not
        # coverage credit or permission to merge the groups.
        if boundary and (neighbor==patch or not np.any(boundary_target&(labels==neighbor))):
            return None,"boundary_membership"
        for p,axis in poses(stroke):
            cancel()
            if surface.collides(p,axis):
                return None,"gun"
            if clearance.too_close(p,stroke["patch_id"],bore_neighbor_gap if internal else d):
                return None,"standoff"
            if planar_circle and hasattr(surface,"clear_to_plane") and not surface.clear_to_plane(p,p+d*axis,patch_masks[patch]):
                return None,"occluded"
            if internal:
                # Verify the sampled spray ray still reaches the selected wall,
                # allowing only a small tessellation/chord sampling tolerance.
                wall=surface.first_hit(p,p+(d+.25)*axis)
                if (wall is None or not 0<=wall[1]<len(labels) or not target[wall[1]]
                        or labels[wall[1]]!=patch or abs(np.linalg.norm(wall[0]-p)-d)>.25):
                    return None,"occluded"
            if boundary or offset_repair:
                _,nearest,gap=surface.closest_point(p)
                if not 0<=nearest<len(f) or not np.isfinite(gap) or gap<d-1e-6:
                    return None,"standoff"
                wall=surface.first_hit(p,p+(actual_d+.25)*axis)
                tilt=min(float(stroke["boundary_tilt_deg"]),geometry_tilt_deg)
                if (wall is None or not 0<=wall[1]<len(f) or not target[wall[1]]
                        or labels[wall[1]] not in ((patch,neighbor) if boundary else (patch,))
                        or abs(np.linalg.norm(wall[0]-p)-actual_d)>.25
                        or -axis@normals[wall[1]]<math.cos(math.radians(tilt))-1e-8):
                    return None,"occluded"
                # Boundary strokes retain the dual-face witness even on
                # painted samples. Offset strokes have a verified central
                # ray on their primary patch; credit only new cone hits.
                hit=cone_hit_indices(p,axis,points,ids,normals,tree,np.zeros_like(trial) if boundary else trial,
                                     tangent,actual_axial,actual_radius,surface,cancel,backend=backend)
                if boundary:
                    patches=labels[ids[hit]]
                    if not np.any(patches==patch):
                        return None,"boundary_primary"
                    dual &= bool(np.any(patches==neighbor))
            else:
                hit=cone_hit_indices(p,axis,points,ids,normals,tree,trial,tangent,
                                     max_axial,radius,surface,cancel,backend=backend)
            trial[hit]=True
        if boundary and stroke.get("boundary_dual") and not dual:
            return None,"boundary_dual"
        return trial,("dual" if dual else "single") if boundary else None
    blocked=[]; blocked_gun=blocked_standoff=blocked_occluded=0; last=time.monotonic()
    for i,stroke in enumerate(strokes,1):
        trial,reason=evaluate(stroke)
        if trial is None:
            blocked.append(i-1)
            blocked_gun+=reason=="gun"
            blocked_standoff+=reason=="standoff"
            blocked_occluded+=reason=="occluded"
        else: covered[:]=trial
        if time.monotonic()-last>=.5 or i==len(strokes):
            progress_event(progress,"coverage",f"Coverage baseline: {percent():.2f}% · stroke {i}/{len(strokes)}",
                           done=i,total=len(strokes))
            last=time.monotonic()
    before=percent()
    baseline_covered=covered.copy()
    attempts=0; repairs=[]; attempted=np.zeros(len(points),bool)
    count=sum(len(s["points"]) for i,s in enumerate(strokes) if i not in blocked)
    smooth={}
    internal_patches=set(internal_patches or ())|{s["patch_id"] for s in strokes if s.get("pattern","").startswith("internal_")}
    if internal_patches:
        attempted[np.isin(labels[ids],list(internal_patches))]=True
    circular_patches=set(circular_patches or ())|{s["patch_id"] for s in strokes if s.get("pattern")=="planar_circle"}
    circle_patterns={}
    circle_radii={}
    for i,s in enumerate(strokes):
        if i not in blocked and s.get("circle_radius_mm") is not None:
            circle_radii.setdefault(s["patch_id"],[]).append(s["circle_radius_mm"])

    def whole_circle(seed,patch):
        if patch not in circle_patterns:
            shape=np.flatnonzero((labels==patch)&(areas>0))
            eligible=np.flatnonzero(target&(labels==patch)&(areas>0))
            circle_patterns[patch]=circular_pattern(v,f,eligible,cross,2*areas,shape)
        pattern=circle_patterns[patch]
        if pattern is None: return None
        radius=float(np.linalg.norm((seed-pattern["plane_origin"])@pattern["basis"]))
        # Avoid repeated, nearly coincident rings. Missing coverage is
        # reported rather than repaired with fragmented mini-strokes.
        neighboring=circle_radii.setdefault(patch,[])
        if any(abs(radius-r)<pitch*.5 for r in neighboring): return None
        neighboring.append(radius)
        if radius<=1e-6: return None
        # Independent coverage-repair rings share the last accepted seam
        # on this patch; the new ring still undergoes full validation.
        previous=next((s for s in reversed(repairs) if s["patch_id"]==patch),None)
        if previous is None:
            previous=next((s for i,s in reversed(list(enumerate(strokes)))
                           if i not in blocked and s["patch_id"]==patch),None)
        reference={} if previous is None else {patch:previous["points"][-1]["surface"]}
        proposal=generate(v,f,labels,allowed,[patch],profile,spacing,
                          cancel=cancel,surface=surface,clearance=clearance,
                          methods={patch:"circular"},circle_levels={patch:[radius]},
                          circle_start_reference=reference)
        if len(proposal["strokes"])!=1: return None
        stroke=proposal["strokes"][0]
        if np.linalg.norm(stroke["points"][0]["nozzle"]-stroke["points"][-1]["nozzle"])>1e-5:
            return None
        return dict(stroke,coverage_repair=True)
    def normal_at(p,face,patch):
        if patch not in smooth:
            vn=np.zeros_like(v)
            eligible=np.flatnonzero(target&(labels==patch))
            for k in range(3): np.add.at(vn,f[eligible,k],cross[eligible])
            vn/=np.maximum(np.linalg.norm(vn,axis=1)[:,None],1e-20)
            smooth[patch]=vn
        a=v[f[face]]
        b=np.linalg.lstsq((a[1:]-a[0]).T,p-a[0],rcond=None)[0]
        n=np.r_[1-b.sum(),b]@smooth[patch][f[face]]
        return n/np.linalg.norm(n) if np.linalg.norm(n)>1e-9 else normals[face]

    def projected_stroke(seed,face,tangent_axis,sign,*,offset_repair=False,distance_mm=None,spray_axis=None):
        patch=int(labels[face])
        n0=normals[face] if offset_repair else normal_at(seed,face,patch)
        distance=d if distance_mm is None else float(distance_mm)
        # Test a short local paint stroke from the uncovered target in each
        # tangent direction. Project every knot to the *full* mesh first,
        # then require the originally selected and approved CAD patch.
        length=min(40. if offset_repair else 25.,max(5.,pitch*(1.5 if offset_repair else .75)))
        step=min(spacing,resolution,2.)
        run=[]; previous=None
        for offset in np.linspace(0.,length,max(2,int(math.ceil(length/step))+1)):
            cancel()
            query=seed+sign*offset*tangent_axis
            if offset==0:
                p,cell,error=seed,face,0.
            elif hasattr(surface,"closest_point"):
                p,cell,error=surface.closest_point(query)
            else:
                # Test doubles may not have a locator. Only use points proven
                # inside the seed triangle, never guess another surface.
                a=v[f[face]]
                b=np.linalg.lstsq((a[1:]-a[0]).T,query-a[0],rcond=None)[0]
                if min(b[0],b[1],1-b.sum())< -1e-10: break
                p=a[0]+b@(a[1:]-a[0]); cell=face; error=np.linalg.norm(p-query)
            if (not 0<=cell<len(f) or not target[cell] or labels[cell]!=patch
                    or error>max(.25,step*.35)): break
            normal=normals[cell] if offset_repair else normal_at(p,cell,patch)
            if normal@n0<math.cos(math.radians(20)): break
            if spray_axis is not None:
                if spray_axis@normal<math.cos(math.radians(geometry_tilt_deg))-1e-8: break
                normal=spray_axis
            nozzle=p+distance*normal
            if run and (np.linalg.norm(nozzle-run[-1]["nozzle"])>spacing+1e-6
                        or np.linalg.norm(p-run[-1]["surface"])<1e-6
                        or (offset_repair and normal@run[-1]["normal"]<math.cos(math.radians(20)))): break
            if (not surface.visible(nozzle,[p])[0] or surface.collides(nozzle,-normal) or
                    clearance.too_close(nozzle,patch,d)): break
            if offset_repair and surface.closest_point(nozzle)[2]<d-1e-6: break
            rot=_axis(normal,previous); previous=rot[:,0]
            run.append(dict(surface=p.copy(),normal=normal,nozzle=nozzle,
                            quat=Rotation.from_matrix(rot).as_quat(),face=cell))
        if len(run)<2 or np.linalg.norm(run[-1]["nozzle"]-run[0]["nozzle"])<min(5.,pitch*.25):
            return None
        stroke=dict(patch_id=patch,points=run,coverage_repair=True)
        if offset_repair:
            for point in run:
                point["surface_normal"]=normals[point["face"]].copy()
            stroke.update(pattern="surface_offset_repair",boundary_tilt_deg=float(geometry_tilt_deg))
            if distance>d+1e-8: stroke["exterior_standoff_mm"]=distance
        return stroke

    # Offset repair is driven by the missed surface sample, but the spray
    # centre may be on any *selected* surface in this same group. Search
    # real CAD anchors whose cone could reach the seed from a different
    # direction, including already-covered anchors. A seed need not itself
    # have a feasible normal pose. Broad-phase math is proposal-only.
    sample_patches=labels[ids]
    anchor_eligible=~np.isin(sample_patches,list(internal_patches|circular_patches))
    anchor_normals=normals[ids]
    anchor_nozzles=points+d*anchor_normals
    anchor_valid={}
    def offset_candidates(seed_id,expired):
        seed=points[seed_id]
        nearby=np.asarray(tree.query_ball_point(seed,radius+d),int)
        nearby=nearby[anchor_eligible[nearby]]
        if not len(nearby): return
        delta=seed-anchor_nozzles[nearby]
        axial=np.einsum("ij,ij->i",delta,-anchor_normals[nearby])
        length2=np.einsum("ij,ij->i",delta,delta)
        radial2=np.maximum(0.,length2-axial**2)
        facing=(-delta)@anchor_normals[seed_id]
        valid=(axial>0)&(axial<=max_axial)&(radial2<=(axial*tangent)**2)&(facing>.02*np.sqrt(length2))
        nearby=nearby[valid]
        # Prefer candidates near the spray centre, with spatial diversity
        # across anchor patches so one obstructed face cannot monopolize.
        scores=(radial2[valid]/np.maximum(axial[valid]**2,1e-20))
        ordered=nearby[np.argsort(scores,kind="stable")]
        tried=[]; viable=0
        for index in ordered:
            cancel()
            if expired() or viable>=6 or len(tried)>=48: return
            patch=int(sample_patches[index])
            if any(patch==p and np.linalg.norm(points[index]-q)<resolution*1.5 for p,q in tried): continue
            tried.append((patch,points[index]))
            p=points[index]; n=anchor_normals[index]; face=int(ids[index]); nozzle=anchor_nozzles[index]
            if index not in anchor_valid:
                anchor_valid[index]=(not clearance.too_close(nozzle,patch,d)
                    and surface.closest_point(nozzle)[2]>=d-1e-6
                    and surface.visible(nozzle,[p])[0] and not surface.collides(nozzle,-n))
            if not anchor_valid[index] or not surface.visible(nozzle,[seed])[0]: continue
            viable+=1
            # Follow the missed strip rather than moving directly into the
            # obstacle, with both directions and a transverse fallback.
            tangent_axis=seed-p; tangent_axis-=n*(tangent_axis@n)
            if np.linalg.norm(tangent_axis)<1e-8:
                edges=np.roll(v[f[face]],-1,axis=0)-v[f[face]]
                tangent_axis=edges[np.argmax(np.linalg.norm(edges,axis=1))]
                tangent_axis-=n*(tangent_axis@n)
            tangent_axis/=max(np.linalg.norm(tangent_axis),1e-20)
            edges=np.roll(v[f[face]],-1,axis=0)-v[f[face]]
            longitudinal=edges[np.argmax(np.linalg.norm(edges,axis=1))]
            longitudinal-=n*(longitudinal@n)
            longitudinal/=max(np.linalg.norm(longitudinal),1e-20)
            for axis in (longitudinal,np.cross(n,tangent_axis),tangent_axis):
                for sign in (1,-1):
                    cancel()
                    if expired(): return
                    yield projected_stroke(p,face,axis,sign,offset_repair=True)

    # Prioritize uncovered boundary strips before the generic repair pass can
    # consume the shared stroke budget. Keep independent bounded searches and
    # never alter insertion-certified bores or the whole-ring repair policy.
    boundary_attempts=0; boundary_count=0; dual_count=0; boundary_timed_out=False
    if (not covered.all() and len(repairs)<max_repairs and max_attempts>0
            and boundary_seconds>0 and max_boundary_attempts>0
            and len(np.unique(labels[boundary_target]))>1
            and hasattr(surface,"closest_point") and hasattr(surface,"first_hit")):
        from core.standard_boundary import BoundarySearch
        boundary_start=time.monotonic()
        expired=lambda: time.monotonic()-boundary_start>=boundary_seconds
        boundary=BoundarySearch(v,f,labels,target,normals,internal_patches,
                                neighbor_target=boundary_target,primary_excluded=circular_patches,cancel=cancel)
        footprint=2*d*tangent
        # Build separate queues for each oriented patch/neighbour seam.
        # Within a queue revisit the farthest uncovered region first, not the
        # largest triangle repeatedly. Opposite borders get independent turns.
        queues=boundary.seed_queues(points,labels[ids],~covered,footprint,cancel,expired)
        blocked_seeds=np.zeros(len(points),bool)
        separation=np.full(len(points),np.inf)
        cursor=0
        while (queues and not covered.all() and len(repairs)<max_repairs and
                boundary_attempts<max_boundary_attempts and not expired()):
            cancel()
            key, candidates=queues[cursor]
            remaining=candidates[~covered[candidates]&~blocked_seeds[candidates]]
            if not len(remaining):
                queues.pop(cursor)
                if queues: cursor%=len(queues)
                continue
            cursor=(cursor+1)%len(queues)
            if boundary_attempts:
                seed_id=int(remaining[np.argmax(separation[remaining])])
            else:
                seed_id=int(remaining[np.argmax(weights[remaining])])
            seed=points[seed_id]; patch=int(labels[ids[seed_id]])
            # Update minimum seed separation incrementally rather than
            # allocating one distance array per previous attempt.
            np.minimum(separation,np.linalg.norm(points-seed,axis=1),out=separation)
            nearby=np.asarray(tree.query_ball_point(seed,max(resolution,pitch*.15)),int)
            blocked_seeds[nearby[labels[ids[nearby]]==patch]]=True
            boundary_attempts+=1
            best=None; best_rank=(False,0.)
            for stroke in boundary.proposals(seed,patch,surface,clearance,d,spacing,pitch,
                                              footprint,geometry_tilt_deg,cancel,expired,
                                              neighbor_patch=key[1]):
                cancel()
                if expired(): break
                if count+len(stroke["points"])>max_points: continue
                trial,kind=evaluate(stroke)
                if trial is None or not trial[seed_id]: continue
                gain=float(weights[trial&~covered].sum())
                if gain<=1e-9: continue
                rank=(kind=="dual",gain)
                if rank>best_rank:
                    best=(stroke,trial,kind); best_rank=rank
            if best is not None:
                stroke,trial,kind=best
                stroke["boundary_dual"]=kind=="dual"
                covered[:]=trial; repairs.append(stroke); count+=len(stroke["points"])
                boundary_count+=1; dual_count+=int(stroke["boundary_dual"])
                progress_event(progress,"coverage",f"Boundary repair: surfaces {patch} / {stroke['boundary_neighbor_patch']} · {kind}-surface stroke · {percent():.2f}% coverage")
        boundary_timed_out=expired()
    start=time.monotonic()
    offset_count=0; offset_attempts=0
    if (offset_repair_enabled and repair_seconds>0 and hasattr(surface,"closest_point") and hasattr(surface,"first_hit")
            and not covered.all() and len(repairs)<max_repairs):
        # Reserve half the original ordinary-repair time for targeted
        # alternatives. The ordinary fallback retains the remaining time.
        offset_deadline=start+repair_seconds*.5
        expired=lambda:time.monotonic()>=offset_deadline
        queues=[np.flatnonzero((sample_patches==p)&anchor_eligible&~covered) for p in sorted(set(sample_patches))]
        queues.sort(key=lambda q:-float(weights[q].sum()))
        offset_tried=np.zeros(len(points),bool)
        offset_separation=np.full(len(points),np.inf)
        while queues and len(repairs)<max_repairs and offset_attempts<max_attempts//2 and not expired():
            cancel()
            queue=queues.pop(0)
            remaining=queue[~covered[queue]&~offset_tried[queue]]
            if not len(remaining): continue
            queues.append(queue)
            seed_id=int(remaining[np.argmax(offset_separation[remaining])]) if offset_attempts else int(remaining[np.argmax(weights[remaining])])
            np.minimum(offset_separation,np.linalg.norm(points-points[seed_id],axis=1),out=offset_separation)
            nearby=np.asarray(tree.query_ball_point(points[seed_id],max(resolution,pitch*.25)),int)
            offset_tried[nearby[sample_patches[nearby]==sample_patches[seed_id]]]=True
            offset_attempts+=1
            best=None; best_gain=0.
            for stroke in offset_candidates(seed_id,expired):
                cancel()
                if expired(): break
                if stroke is None or count+len(stroke["points"])>max_points: continue
                trial,_=evaluate(stroke)
                if trial is None or not trial[seed_id]: continue
                gain=float(weights[trial&~covered].sum())
                if gain>best_gain+1e-9:
                    best=(stroke,trial); best_gain=gain
                    break
            if best is not None:
                stroke,trial=best
                covered[:]=trial; repairs.append(stroke); count+=len(stroke["points"])
                offset_count+=1
                progress_event(progress,"coverage",f"Offset repair: target surface {sample_patches[seed_id]} from surface {stroke['patch_id']} · {percent():.2f}% coverage")
    attempts+=offset_attempts
    while not covered.all() and len(repairs)<max_repairs and attempts<max_attempts and time.monotonic()-start<repair_seconds:
        cancel()
        remaining=np.flatnonzero(~covered&~attempted)
        if not len(remaining): break
        # Highest quadrature weight first, deterministic tie-break; avoid
        # repeatedly testing indistinguishable seeds on the same patch.
        seed_id=int(remaining[np.argmax(weights[remaining])]); face=int(ids[seed_id]); seed=points[seed_id]
        nearby=np.asarray(tree.query_ball_point(seed,max(resolution,pitch*.15)),int)
        attempted[nearby[labels[ids[nearby]]==labels[face]]]=True
        attempts+=1
        patch=int(labels[face])
        best=None; best_gain=0.
        if patch in circular_patches:
            candidate=whole_circle(seed,patch)
            candidates=() if candidate is None else (candidate,)
        else:
            n=normal_at(seed,face,patch)
            edges=np.roll(v[f[face]],-1,axis=0)-v[f[face]]
            axis=edges[np.argmax(np.linalg.norm(edges,axis=1))]
            axis=axis-n*(axis@n); axis/=max(np.linalg.norm(axis),1e-20)
            candidates=(projected_stroke(seed,face,tangent_axis,sign)
                        for tangent_axis,sign in ((axis,1),(axis,-1),(np.cross(n,axis),1),(np.cross(n,axis),-1)))
        for stroke in candidates:
            cancel()
            if time.monotonic()-start>=repair_seconds: break
            if stroke is None or count+len(stroke["points"])>max_points: continue
            trial,_=evaluate(stroke)
            if trial is None: continue
            gain=float(weights[trial&~covered].sum())
            if gain>best_gain+1e-9:
                best=(stroke,trial); best_gain=gain
        if best is not None:
            stroke,trial=best
            covered[:]=trial; repairs.append(stroke); count+=len(stroke["points"])
        now=time.monotonic()
        if now-last>=.5:
            progress_event(progress,"coverage",f"Coverage repair: {percent():.2f}% · {len(repairs)} added strokes · {attempts} attempts")
            last=now
    adaptive_count=0
    distances=repair_distances(profile)
    if (offset_repair_enabled and distances and repair_seconds>0 and max_repairs>0
            and hasattr(surface,"first_hit") and hasattr(surface,"closest_point") and not covered.all()):
        adaptive_start=time.monotonic()
        deadline=adaptive_start+repair_seconds
        # Coarse anchors keep the angle/distance broad phase bounded even
        # on heavily tessellated curved patches. Actual checks use full mesh.
        keys=np.column_stack((sample_patches,np.floor(points/max(3.,resolution)).astype(np.int64)))
        _,anchor_ids=np.unique(keys,axis=0,return_index=True)
        anchor_ids=anchor_ids[anchor_eligible[anchor_ids]]
        anchor_points=points[anchor_ids]; anchor_tree=cKDTree(anchor_points)
        tried=np.zeros(len(points),bool)
        separation=np.full(len(points),np.inf)
        queues=[np.flatnonzero((sample_patches==p)&anchor_eligible&~covered) for p in sorted(set(sample_patches))]
        queues.sort(key=lambda q:-float(weights[q].sum()))
        cache={}
        attempts_adaptive=0
        def expired(): return time.monotonic()>=deadline
        def adaptive_candidates(seed_id):
            seed=points[seed_id]
            near=np.asarray(anchor_tree.query_ball_point(seed,distances[-1]*1.8),int)
            idx=np.unique(np.r_[seed_id,anchor_ids[near]])
            ps=points[idx]; ns=anchor_normals[idx]
            ref=np.eye(3)[np.argmin(abs(ns),axis=1)]
            u=np.cross(ns,ref); u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-20)
            v2=np.cross(ns,u)
            variants=[ns]
            for tilt in sorted({min(30.,geometry_tilt_deg),geometry_tilt_deg}):
                if tilt<=1e-8: continue
                r=math.radians(tilt)
                for az in np.arange(0.,360.,90.):
                    a=math.radians(az)
                    variants.append(math.cos(r)*ns+math.sin(r)*(math.cos(a)*u+math.sin(a)*v2))
            axes=np.concatenate(variants)
            aid=np.tile(idx,len(variants))
            for distance in distances:
                cancel()
                if expired(): return
                origin=points[aid]+distance*axes
                delta=seed-origin
                axial=np.einsum("ij,ij->i",delta,-axes)
                length2=np.einsum("ij,ij->i",delta,delta)
                radial2=np.maximum(0.,length2-axial**2)
                valid=(axial>0)&(axial<=distance/math.cos(half)*1.15)&(radial2<=(axial*tangent)**2)&((-delta)@anchor_normals[seed_id]>.02*np.sqrt(length2))
                rows=np.flatnonzero(valid)
                # Prefer the requested target/near-centred proposals; check
                # a diverse bounded set before increasing distance.
                score=radial2[rows]/np.maximum(axial[rows]**2,1e-20)+.02*(1-np.einsum("ij,ij->i",axes[rows],anchor_normals[aid[rows]]))
                order=rows[np.argsort(score,kind="stable")]
                checked=0; viable=0
                distinct=set()
                for row in order:
                    cancel()
                    if expired() or checked>=64 or viable>=5: break
                    index=int(aid[row]); variant=int(row//len(idx)); patch=int(sample_patches[index])
                    spatial=(patch,*np.floor(points[index]/max(5.,resolution)).astype(int),variant)
                    if spatial in distinct: continue
                    distinct.add(spatial); checked+=1
                    p=points[index]; face=int(ids[index]); axis=axes[row]; nozzle=origin[row]
                    key=(distance,index,variant)
                    if key not in cache:
                        cache[key]=(surface.closest_point(nozzle)[2]>=d-1e-6
                                    and not clearance.too_close(nozzle,patch,d)
                                    and surface.visible(nozzle,[p])[0] and not surface.collides(nozzle,-axis))
                    if not cache[key] or not surface.visible(nozzle,[seed])[0]: continue
                    viable+=1
                    normal=normals[face]
                    edges=np.roll(v[f[face]],-1,axis=0)-v[f[face]]
                    longitudinal=edges[np.argmax(np.linalg.norm(edges,axis=1))]
                    longitudinal-=normal*(longitudinal@normal)
                    longitudinal/=max(np.linalg.norm(longitudinal),1e-20)
                    for direction in (longitudinal,np.cross(normal,longitudinal)):
                        for sign in (1,-1):
                            if expired(): return
                            yield projected_stroke(p,face,direction,sign,offset_repair=True,
                                                   distance_mm=distance,spray_axis=axis)
        # The ordinary search has its original full budget. The additional
        # adaptive pass has its own bounded repair budget and hard point cap.
        while queues and adaptive_count<max_repairs and attempts_adaptive<max_attempts and not expired():
            cancel()
            queue=queues.pop(0); remaining=queue[~covered[queue]&~tried[queue]]
            if not len(remaining): continue
            queues.append(queue)
            seed_id=int(remaining[np.argmax(separation[remaining])]) if attempts_adaptive else int(remaining[np.argmax(weights[remaining])])
            np.minimum(separation,np.linalg.norm(points-points[seed_id],axis=1),out=separation)
            nearby=np.asarray(tree.query_ball_point(points[seed_id],max(resolution,pitch*.25)),int)
            tried[nearby[sample_patches[nearby]==sample_patches[seed_id]]]=True
            attempts_adaptive+=1
            for stroke in adaptive_candidates(seed_id):
                cancel()
                if expired(): break
                if stroke is None or count+len(stroke["points"])>max_points: continue
                trial,_=evaluate(stroke)
                if trial is None or not trial[seed_id] or not np.any(trial&~covered): continue
                covered[:]=trial; repairs.append(stroke); count+=len(stroke["points"]); adaptive_count+=1
                progress_event(progress,"coverage",f"Exterior repair: surface {sample_patches[seed_id]} · {stroke['exterior_standoff_mm']:.1f} mm · {percent():.2f}% coverage")
                break
    hit_area=np.bincount(ids[covered],weights=weights[covered],minlength=len(f))
    fractions=np.divide(hit_area,areas,out=np.zeros_like(areas),where=areas>0)
    after=percent()
    all_covered=bool(covered.all())
    if all_covered: stop_reason="all selected surface samples covered"
    elif len(repairs)>=max_repairs: stop_reason="repair-stroke budget reached"
    elif attempts>=max_attempts: stop_reason="repair candidate budget reached"
    elif boundary_attempts>=max_boundary_attempts>0: stop_reason="boundary repair candidate budget reached"
    elif time.monotonic()-start>=repair_seconds: stop_reason="repair time budget reached"
    elif boundary_timed_out: stop_reason="boundary repair time budget reached"
    else: stop_reason="no more admissible repair candidates in sampled search"
    patch_stats={}
    for patch in sorted(set(map(int,selected))):
        mask=labels[ids]==patch
        area=float(weights[mask].sum())
        if area>0:
            initial=float(weights[mask&baseline_covered].sum())
            final=float(weights[mask&covered].sum())
            patch_stats[patch]=dict(area_mm2=area,covered_mm2=final)
            progress_event(progress,"coverage",f"Surface {patch}: {100*initial/area:.2f}% → {100*final/area:.2f}% sampled coverage")
    progress_event(progress,"coverage",f"Coverage {before:.2f}% → {after:.2f}% · {len(repairs)} repair strokes ({boundary_count} boundary, {dual_count} dual-surface, {offset_count} offset, {adaptive_count} adaptive distance) · {len(blocked)} blocked baseline strokes",done=1,total=1)
    return repairs,dict(before_percent=before,after_percent=after,all_samples_covered=all_covered,
        target_area_mm2=total,uncovered_area_mm2=float(weights[~covered].sum()),repair_strokes=len(repairs),
        boundary_attempts=boundary_attempts,boundary_repair_strokes=boundary_count,dual_surface_strokes=dual_count,
        offset_repair_strokes=offset_count+adaptive_count,offset_attempts=offset_attempts,adaptive_repair_strokes=adaptive_count,
        attempts=attempts,blocked_baseline_strokes=len(blocked),blocked_stroke_indices=blocked,blocked_gun_strokes=blocked_gun,
        blocked_standoff_strokes=blocked_standoff,blocked_occluded_strokes=blocked_occluded,resolution_mm=resolution,
        face_fraction=np.clip(fractions,0,1),target_mask=target,patches=patch_stats,
        stop_reason=stop_reason,
        **({"sampling":sampling} if adaptive_sampling else {})
        )


def optimize_group_coverage(vertices,faces,labels,allowed,selected,strokes,profile,spacing,pitch,
                            surface,cancel,progress,*,assignments,**kwargs):
    """Repair each group's own selected area, without borrowing other groups' strokes."""
    groups=sorted(set(assignments.values()))
    if len(groups)==1:
        return optimize_coverage(vertices,faces,labels,allowed,selected,strokes,profile,spacing,pitch,
            surface,cancel,progress,**kwargs)
    repairs=[]; reports=[]; blocked=[]
    for gid in groups:
        cancel()
        patches=[p for p in selected if assignments[int(p)]==gid]
        indices=[i for i,s in enumerate(strokes) if assignments[int(s["patch_id"])]==gid]
        added,report=optimize_coverage(vertices,faces,labels,allowed,patches,[strokes[i] for i in indices],
            profile,spacing,pitch,surface,cancel,progress,**kwargs)
        repairs.extend(added); reports.append(report)
        blocked.extend(indices[i] for i in report["blocked_stroke_indices"])
    if sum(len(s["points"]) for i,s in enumerate(strokes) if i not in set(blocked))+sum(len(s["points"]) for s in repairs)>30000:
        raise ValueError("Standard coverage repair exceeds 30,000 waypoint budget")
    combined=dict(reports[0])
    for key in ("target_area_mm2","uncovered_area_mm2","repair_strokes","attempts","boundary_attempts","boundary_repair_strokes","dual_surface_strokes","offset_repair_strokes","offset_attempts","adaptive_repair_strokes","blocked_baseline_strokes",
                "blocked_gun_strokes","blocked_standoff_strokes","blocked_occluded_strokes"):
        combined[key]=sum(r[key] for r in reports)
    for key in ("before_percent","after_percent"):
        combined[key]=sum(r[key]*r["target_area_mm2"] for r in reports)/combined["target_area_mm2"]
    combined["all_samples_covered"]=all(r["all_samples_covered"] for r in reports)
    combined["blocked_stroke_indices"]=sorted(blocked)
    combined["target_mask"]=np.logical_or.reduce([r["target_mask"] for r in reports])
    combined["face_fraction"]=np.maximum.reduce([r["face_fraction"] for r in reports])
    combined["patches"]={p:stats for r in reports for p,stats in r["patches"].items()}
    if kwargs.get("adaptive_sampling"):
        combined["sampling"]={"groups":{gid:r["sampling"] for gid,r in zip(groups,reports)}}
    combined["stop_reason"]="; ".join(f"Group {gid}: {r['stop_reason']}" for gid,r in zip(groups,reports))
    return repairs,combined
