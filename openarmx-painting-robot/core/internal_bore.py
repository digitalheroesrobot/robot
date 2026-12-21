"""Sampled internal cylindrical coating candidates; no robot execution authority."""
import math
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_spray_patterns import _basis, _fit_circle, _boundary_loops, circular_pass_levels


def detect_bore(vertices, faces, ids, cross, norms):
    """Recognize inward-facing cylindrical CAD patches and complete end rims."""
    if len(ids)<6: return None
    pts=vertices[np.unique(faces[ids])]
    normals=cross[ids]/norms[ids,None]
    weights=norms[ids]/norms[ids].sum()
    eig,axes=np.linalg.eigh((normals*weights[:,None]).T@normals)
    if eig[0]>.002 or eig[1]<.04: return None
    axis=axes[:,0]
    if axis[np.argmax(abs(axis))]<0: axis=-axis
    basis=_basis(axis); origin=pts.mean(axis=0)
    fit=_fit_circle((pts-origin)@basis)
    if fit is None: return None
    center,radius=fit; origin=origin+basis@center
    radial=(vertices[faces[ids]].mean(axis=1)-origin)@basis
    outward=radial@basis.T
    outward/=np.maximum(np.linalg.norm(outward,axis=1)[:,None],1e-12)
    if np.max(np.einsum("ij,ij->i",normals,outward))>-.9:
        return None  # exterior wall or ambiguous/inconsistent normals
    depth=(pts-origin)@axis; lo,hi=float(depth.min()),float(depth.max())
    tol=max(.05,.005*radius)
    rims=[]
    loops=list(_boundary_loops(faces[ids]))
    for loop in loops:
        ring=vertices[loop]-origin
        z=ring@axis
        fit=_fit_circle(ring@basis)
        if fit and np.linalg.norm(fit[0])<=tol and abs(fit[1]-radius)<=tol and np.ptp(z)<=tol:
            rims.append(float(z.mean()))
    complete=hi-lo>tol and any(abs(r-lo)<=tol for r in rims) and any(abs(r-hi)<=tol for r in rims)
    return dict(origin=origin,axis=axis,basis=basis,radius=radius,lo=lo,hi=hi,complete=bool(complete),
                interrupted=bool(complete and len(loops)>len(rims)))


def _axis_rotation(normal,previous=None):
    from core.standard_waypoints import _axis
    return _axis(normal,previous)


def generate_bore(vertices, labels, allowed, patch, bore, profile, spacing, footprint, pitch,
                  surface, clearance, method, tilt_limit, max_points, cancel, report):
    """Build complete passes or independently checked arcs on interrupted bores.

    The entry/withdrawal witness is a sampled gun-only path, never exported as
    spray waypoints. Full arm entry and inter-group motion remain unvalidated.
    """
    from core.standard_waypoints import progress_event
    origin,axis,basis=bore["origin"],bore["axis"],bore["basis"]
    radius,lo,hi=bore["radius"],bore["lo"],bore["hi"]
    from core.standard_clearance import internal_neighbor_standoff
    d=float(profile["standoff_mm"])
    neighbor_gap=internal_neighbor_standoff(profile)
    gun_length=float(profile.get("gun_body_length_mm",220.))+float(profile.get("nozzle_length_mm",25.))
    gun_radius=float(profile.get("gun_body_diameter_mm",45.))/2
    margin=max(2.,float(profile.get("gun_collision_clearance_mm",2.)))
    info=dict(diameter_mm=2*radius,depth_mm=hi-lo,open_ends=[],accepted_groups=0,
              max_design_tilt_deg=0.,sampled_depth_range_mm=None,reason="",
              interrupted=bool(bore.get("interrupted")),partial_groups=0,
              neighbor_standoff_mm=neighbor_gap)
    rejected=Counter(); out=[]
    if not bore["complete"]:
        info["reason"]="Incomplete cylindrical end rims; insertion opening not verified"
        return out,info,rejected
    if not np.all(allowed[labels==patch]):
        info["reason"]="Bore contains explicitly excluded triangles; no internal pass generated"
        rejected["internal_missing_or_excluded_surface"]+=1
        return out,info,rejected
    if not hasattr(surface,"first_hit"):
        info["reason"]="Full mesh ray query unavailable"
        return out,info,rejected
    # The nozzle center must remain within the bore (opposite wall is the
    # same CAD patch). At 90 degrees this is equivalent to 2R >= 2d.
    if 2*radius<50.:
        info["reason"]="Bore diameter below the existing 50 mm axial floor"
        return out,info,rejected
    ext=(vertices-origin)@axis
    outside={-1:float(ext.min()-gun_length-gun_radius-margin),
              1:float(ext.max()+gun_length+gun_radius+margin)}
    middle=origin+(lo+hi)/2*axis
    for sign in (-1,1):
        cancel()
        if surface.first_hit(middle,origin+outside[sign]*axis) is None:
            info["open_ends"].append(sign)
    if not info["open_ends"]:
        info["reason"]="Neither axial opening has an unobstructed centerline to the exterior"
        return out,info,rejected

    levels=circular_pass_levels(lo,hi,footprint,pitch)
    # Actual wall knots, not merely ideal cylinder points; small sagitta and
    # half spacing leave room for mesh variation and offset TCP spacing.
    angle_step=min(.8*spacing/radius,math.sqrt(.4/radius),math.radians(3.))
    n_ring=max(13,int(math.ceil(2*math.pi/angle_step)))
    paths=[]
    if method=="internal_helical" and len(levels)>1:
        turns=max(1,int(math.ceil((levels[-1]-levels[0])/pitch)))
        n=max(n_ring*turns,int(math.ceil(math.hypot(2*math.pi*radius*turns,levels[-1]-levels[0])/(.8*spacing))))
        if n+2*n_ring+1>max_points:
            info["reason"]="Internal helix exceeds waypoint budget"; return out,info,rejected
        # Edge rings improve coverage of both axial boundaries, without a
        # separate spray-on connector or duplicate zero-length knots.
        theta=np.r_[np.linspace(0,2*math.pi,n_ring+1),
                    2*math.pi+np.linspace(0,2*math.pi*turns,n+1)[1:],
                    2*math.pi*(turns+1)+np.linspace(0,2*math.pi,n_ring+1)[1:]]
        depths=np.r_[np.full(n_ring+1,levels[0]),
                     np.linspace(levels[0],levels[-1],n+1)[1:],np.full(n_ring,levels[-1])]
        paths.append((theta,depths))
    else:
        if len(levels)*(n_ring+1)>max_points:
            info["reason"]="Internal rings exceed waypoint budget"; return out,info,rejected
        for depth in levels:
            paths.append((np.linspace(0,2*math.pi,n_ring+1),np.full(n_ring+1,depth)))
    angles=sorted(set([0.,float(tilt_limit)]+[float(x) for x in range(5,int(tilt_limit)+1,5)]))
    # Geometry sampling is bounded even on a slow machine. No positive result
    # from an interrupted or exhausted approach search is retained.
    queries=0; max_queries=max(10000,6*max_points)
    def gun_ok(p,direction):
        nonlocal queries
        cancel(); queries+=1
        if queries>max_queries: raise TimeoutError("Internal gun-clearance sample budget exhausted")
        return not surface.collides(p,direction)
    def entry(point,normal,sign):
        # Conservative straight, fixed-orientation axial insertion / reversed
        # withdrawal. Try from beyond the full mesh, not just the local rim.
        end=point+axis*(outside[sign]-float((point-origin)@axis))
        n=max(1,int(math.ceil(np.linalg.norm(end-point)/min(2.5,spacing/2))))
        for t in np.linspace(0,1,n+1):
            if not gun_ok(end+(point-end)*t,-normal): return False
        return True

    def make_stroke(targets, radial, depths, nozzle, normal, tilt, sign, partial=False):
        run=[]; prior=None
        for p,n,r,(hit,face) in zip(nozzle,normal,radial,targets):
            rot=_axis_rotation(n,prior); prior=rot[:,0]
            run.append(dict(nozzle=p,surface=hit,normal=n,surface_normal=-r,
                            quat=Rotation.from_matrix(rot).as_quat(),face=face,
                            internal_tilt_deg=tilt))
        return dict(patch_id=patch,points=run,pattern=method,
                    internal_entry_side=sign,internal_tilt_deg=tilt,internal_partial=partial,
                    internal_depth_range_mm=[float(depths.min()-lo),float(depths.max()-lo)])

    def target_at(r,z):
        center=origin+z*axis
        hit=surface.first_hit(center,center+(radius+max(.1,.01*radius))*r)
        if hit is None or not 0<=hit[1]<len(labels) or labels[hit[1]]!=patch or not allowed[hit[1]]:
            return None
        return hit[0],int(hit[1])

    def pose_ok(p,n,hit):
        if not gun_ok(p,-n):
            rejected["internal_gun_collision"]+=1; return False
        if clearance.too_close(p,patch,neighbor_gap):
            rejected["internal_adjacent_standoff"]+=1; return False
        if not surface.visible(p,[hit])[0]:
            rejected["internal_occlusion"]+=1; return False
        return True

    def partial_pass(theta, depths):
        # No interpolation through missing/excluded wall or colliding samples.
        # Rotate a closed ring to a genuine gap so the seam does not split an arc.
        radial=np.column_stack((np.cos(theta),np.sin(theta)))@basis.T
        targets=[target_at(r,z) for r,z in zip(radial,depths)]
        if all(t is not None for t in targets):
            return []
        if np.ptp(depths)<1e-8 and len(theta)>2:
            gap=next(i for i,t in enumerate(targets[:-1]) if t is None) if any(t is None for t in targets[:-1]) else 0
            order=np.roll(np.arange(len(theta)-1),-gap)
            radial,depths=radial[order],depths[order]
            targets=[targets[i] for i in order]
        best=[]; best_count=0
        for tilt in angles:
            a=math.radians(tilt)
            if d*math.cos(a)>radius: continue
            for sign in info["open_ends"]:
                normal=-radial*math.cos(a)+sign*axis*math.sin(a)
                valid=[]; nozzle=[]
                for i,t in enumerate(targets):
                    cancel()
                    p=None if t is None else t[0]+d*normal[i]
                    nozzle.append(p)
                    valid.append(t is not None and pose_ok(p,normal[i],t[0]))
                runs=[]; current=[]
                for i,ok in enumerate(valid):
                    if not ok or (current and np.linalg.norm(nozzle[i]-nozzle[current[-1]])>spacing+1e-8):
                        if current: runs.append(current)
                        current=[]
                    if ok: current.append(i)
                if current: runs.append(current)
                candidates=[]
                for run in runs:
                    if len(run)<2 or sum(np.linalg.norm(nozzle[j]-nozzle[i]) for i,j in zip(run,run[1:]))<1e-6:
                        continue
                    if not entry(nozzle[run[0]],normal[run[0]],sign):
                        rejected["internal_entry_blocked"]+=1; continue
                    if not entry(nozzle[run[-1]],normal[run[-1]],sign):
                        rejected["internal_withdrawal_blocked"]+=1; continue
                    candidates.append(make_stroke([targets[i] for i in run],radial[run],depths[run],
                        np.asarray([nozzle[i] for i in run]),normal[run],tilt,sign,True))
                count=sum(len(s["points"]) for s in candidates)
                if count>best_count:
                    best,best_count=candidates,count
                # Every existing sampled wall target has a valid witness.
                if best_count==sum(t is not None for t in targets):
                    return best
        return best

    try:
        for path_index,(theta,depths) in enumerate(paths,1):
            cancel()
            progress_event(report,"geometry",f"Internal {method.split('_')[-1]} · Surface {patch} · pass {path_index}/{len(paths)} · testing opening, tilt and gun clearance",
                           done=path_index-1,total=len(paths))
            # Rotate the seam if needed, while preserving the whole circular
            # pass and actual selected triangles. Prefer the minimum tilt.
            accepted=None
            phases=(0.,math.pi/2,math.pi,3*math.pi/2)
            if out and method=="internal_circular":
                # Prefer the nearest permitted seam before checking insertion
                # and withdrawal. Never rotate a previously certified pass.
                previous=out[-1]["points"][-1]["surface"]
                phases=sorted(phases,key=lambda phase:np.linalg.norm(
                    origin+depths[0]*axis+radius*(basis@np.array([math.cos(phase),math.sin(phase)]))-previous))
            for phase in phases:
                radial=np.column_stack((np.cos(theta+phase),np.sin(theta+phase)))@basis.T
                targets=[]
                for r,z in zip(radial,depths):
                    cancel()
                    target=target_at(r,z)
                    if target is None:
                        targets=[]; break
                    targets.append(target)
                if not targets:
                    rejected["internal_missing_or_excluded_surface"]+=1; continue
                for tilt in angles:
                    for sign in info["open_ends"]:
                        cancel()
                        # Gun body points toward the opening, spray points to
                        # the real wall at the exact configured axial gap.
                        a=math.radians(tilt)
                        if d*math.cos(a)>radius: continue
                        normal=-radial*math.cos(a)+sign*axis*math.sin(a)
                        nozzle=np.asarray([p for p,_ in targets])+d*normal
                        if np.linalg.norm(np.diff(nozzle,axis=0),axis=1).max()>spacing+1e-8:
                            rejected["internal_tcp_spacing"]+=1; continue
                        # Check every knot, then the intermediate sampled poses
                        # are independently rechecked by the coverage stage.
                        ok=True
                        for p,n,(hit,_) in zip(nozzle,normal,targets):
                            if not pose_ok(p,n,hit):
                                ok=False; break
                        if not ok: continue
                        if not entry(nozzle[0],normal[0],sign):
                            rejected["internal_entry_blocked"]+=1; continue
                        if (np.linalg.norm(nozzle[-1]-nozzle[0])>1e-7 or
                            np.linalg.norm(normal[-1]-normal[0])>1e-7) and not entry(nozzle[-1],normal[-1],sign):
                            rejected["internal_withdrawal_blocked"]+=1; continue
                        accepted=make_stroke(targets,radial,depths,nozzle,normal,tilt,sign)
                        break
                    if accepted: break
                if accepted: break
            if accepted:
                out.append(accepted)
                info["max_design_tilt_deg"]=max(info["max_design_tilt_deg"],accepted["internal_tilt_deg"])
            else:
                arcs=partial_pass(theta,depths) if info["interrupted"] else []
                if arcs:
                    # Partial arcs have fixed, independently checked entry and
                    # withdrawal endpoints. Reorder, but never reverse or join.
                    if out and method=="internal_circular":
                        previous=out[-1]["points"][-1]["nozzle"]
                        ordered=[]
                        while arcs:
                            index=min(range(len(arcs)),key=lambda i:np.linalg.norm(
                                arcs[i]["points"][0]["nozzle"]-previous))
                            ordered.append(arcs.pop(index))
                            previous=ordered[-1]["points"][-1]["nozzle"]
                        arcs=ordered
                    out.extend(arcs)
                    info["partial_groups"]+=len(arcs)
                    info["max_design_tilt_deg"]=max(info["max_design_tilt_deg"],max(s["internal_tilt_deg"] for s in arcs))
                else:
                    rejected["internal_pass_withheld"]+=1
    except TimeoutError as exc:
        info["reason"]=str(exc)
        # Only completely checked passes already accepted are retained.
    info["accepted_groups"]=len(out)
    if out:
        info["sampled_depth_range_mm"]=[min(s["internal_depth_range_mm"][0] for s in out),
                                        max(s["internal_depth_range_mm"][1] for s in out)]
    if not out and not info["reason"]:
        info["reason"]="No full ring or eligible independent arc with sampled collision-free insertion and withdrawal"
    info["gun_samples"]=queries
    info["rejections"]=dict(rejected)
    return out,info,rejected
