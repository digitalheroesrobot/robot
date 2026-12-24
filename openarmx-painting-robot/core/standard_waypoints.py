"""Product-local standard spray routes. Geometry in mm; no execution authority."""
import math
import json
import time
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_spray_patterns import (METHOD_LABELS,circular_pattern,circular_segments,
    circular_segment_step,circular_pass_levels,orient_circle_chain)


PROGRESS_PREFIX = "STANDARD_PROGRESS_JSON="


def progress_event(callback, stage, message, *, done=None, total=None, remaining_s=None):
    """Structured progress for the GUI, with optional measured stage totals."""
    payload=dict(stage=stage,message=message,done=done,total=total,remaining_s=remaining_s)
    callback(PROGRESS_PREFIX+json.dumps(payload,allow_nan=False))


def preview_world_points(points_mm, world_product):
    """Convert product-local mm to configured World mm, for display only."""
    points=np.asarray(points_mm,float)
    matrix=np.asarray(world_product,float)
    return points@matrix[:3,:3].T+1000.*matrix[:3,3]


def preview_world_camera(camera, actor_transform, mm_per_unit, world_product):
    """Match the main viewport camera after mapping its scene into World mm."""
    actor=np.asarray(actor_transform,float).copy()
    actor[:3,3]*=mm_per_unit
    world=np.asarray(world_product,float).copy()
    world[:3,3]*=1000.
    mapping=world@np.linalg.inv(actor)
    position,focal,up=camera["position"],camera["focal"],camera["up"]
    def point(p):
        return mapping[:3,:3]@(np.asarray(p)*mm_per_unit)+mapping[:3,3]
    direction=mapping[:3,:3]@np.asarray(up)
    direction/=np.linalg.norm(direction)
    return dict(position=point(position),focal=point(focal),up=direction,
                parallel=bool(camera["parallel"]),parallel_scale=float(camera["parallel_scale"])*mm_per_unit,
                angle=float(camera["angle"]))


def visible_patch_ids(selection, actor, labels, allowed):
    """Map depth-tested VTK cell IDs back to approved CAD patch IDs.

    All mesh cells must participate in the visibility pass, including excluded
    faces: an excluded flange can still hide an approved surface behind it.
    None means visibility is unavailable, not that every surface is hidden.
    """
    if selection is None:
        return None
    from vtkmodules.vtkCommonDataModel import vtkSelectionNode
    from vtkmodules.util.numpy_support import vtk_to_numpy
    labels=np.asarray(labels)
    allowed=np.asarray(allowed,bool)
    visible=set()
    for i in range(selection.GetNumberOfNodes()):
        node=selection.GetNode(i)
        if node.GetProperties().Get(vtkSelectionNode.PROP())!=actor:
            continue
        ids=node.GetSelectionList()
        if ids is None:
            continue
        ids=vtk_to_numpy(ids).astype(np.int64,copy=False).ravel()
        ids=ids[(ids>=0)&(ids<len(labels))]
        visible.update(map(int,labels[ids[allowed[ids]]]))
    return visible


def surface_list_state(approved, selected, visible, show_all=False):
    """Stable visible-first order, preserving checked surfaces out of view."""
    approved=set(approved)
    selected=set(selected)&approved
    if visible is None:
        return [(p,"unknown",True) for p in sorted(approved)]
    visible=set(visible)&approved
    return [(p,"visible" if p in visible else "hidden",
             show_all or p in visible or p in selected)
            for p in sorted(approved,key=lambda p:(p not in visible,p not in selected if p not in visible else False,p))]


def patch_neighbors(faces, labels, allowed):
    """Edge-adjacent approved CAD patches, never across excluded faces."""
    edges = defaultdict(set)
    for face, label, ok in zip(faces, labels, allowed):
        if ok:
            for i in range(3):
                edges[tuple(sorted((int(face[i]), int(face[(i+1)%3]))))].add(int(label))
    neighbors = defaultdict(set)
    for group in edges.values():
        for a in group:
            neighbors[a].update(group-{a})
    return neighbors


def connected_patches(seed, neighbors):
    found, todo = {int(seed)}, [int(seed)]
    while todo:
        for neighbor in neighbors.get(todo.pop(), ()):
            if neighbor not in found:
                found.add(neighbor)
                todo.append(neighbor)
    return found


def _axis(normal, previous=None):
    z = -normal
    ref = previous if previous is not None else np.eye(3)[np.argmin(abs(z))]
    x = ref - z*np.dot(ref,z)
    if np.linalg.norm(x)<1e-8:
        ref = np.eye(3)[np.argmin(abs(z))]
        x = ref-z*np.dot(ref,z)
    x /= np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))


def _chains(segments, tol):
    """Trace unbranched section contours; junctions become separate strokes."""
    nodes, adjacency, edges = {}, defaultdict(list), []
    def key(p):
        k = tuple(np.rint(p/tol).astype(np.int64))
        nodes.setdefault(k,p)
        return k
    seen_edges = set()
    for a,b,face in segments:
        ka,kb=key(a),key(b)
        edge=tuple(sorted((ka,kb)))
        if ka==kb or edge in seen_edges:
            continue
        seen_edges.add(edge)
        i=len(edges); edges.append((ka,kb,face))
        adjacency[ka].append(i); adjacency[kb].append(i)
    used=set()
    def walk(start,i):
        k=start; chain=[]
        while i not in used:
            used.add(i)
            a,b,f=edges[i]; other=b if k==a else a
            chain.append((nodes[k],nodes[other],f))
            if len(adjacency[other])!=2:
                break
            options=[e for e in adjacency[other] if e not in used]
            if not options:
                break
            k,i=other,options[0]
        return chain
    for k,items in adjacency.items():
        if len(items)!=2:
            for i in items:
                if i not in used:
                    yield walk(k,i)
    for i,(a,b,f) in enumerate(edges):
        if i not in used:
            yield walk(a,i)


def _anchored_distances(chain,path,lengths,anchors,spacing,tol):
    """Include saved CAD surface witnesses, then subdivide between anchors.
    
    Only anchors on their original face/chord can enter this contour. The
    normal, nozzle and all geometry checks are recomputed by generate().
    """
    distances=[0.,float(path[-1])]
    for k,(a,b,face) in enumerate(chain):
        if face not in anchors:continue
        edge=b-a
        for point in anchors[face]:
            t=float(np.clip(np.dot(point-a,edge)/(lengths[k]**2),0.,1.))
            if np.linalg.norm(point-(a+t*edge))<=tol:
                distances.append(float(path[k]+t*lengths[k]))
    boundaries=[]
    for distance in sorted(distances):
        if not boundaries or distance-boundaries[-1]>1e-8:
            boundaries.append(distance)
    if len(boundaries)<2:return np.asarray(boundaries)
    pieces=[np.linspace(a,b,max(1,int(math.ceil((b-a)/spacing)))+1)[:-1]
            for a,b in zip(boundaries,boundaries[1:])]
    return np.r_[np.concatenate(pieces),boundaries[-1]]


def generate(vertices, faces, labels, allowed, selected, profile, spacing_mm,
             *, cancel=lambda:None, max_points=30000, surface=None, progress=lambda _:None,
             methods=None, clearance=None, circle_levels=None, circle_start_reference=None, geometry_tilt_deg=45., hybrid_contour=None, independent_poses=False, independent_spacing_mm=None, independent_anchors=None, side_vertical=None):
    """Slice approved patches; verified planar circular hole arcs may stay connected.

    Per-patch interpolated normals approximate the original CAD smooth surface;
    distance and perpendicular incidence use the same normal. Mesh visibility
    and gun clearance are screened independently at each generated knot.
    """
    v=np.asarray(vertices,float); f=np.asarray(faces,int)
    labels=np.asarray(labels,int); allowed=np.asarray(allowed,bool)
    from core.standard_clearance import internal_neighbor_standoff
    bore_neighbor_gap=internal_neighbor_standoff(profile)
    d=float(profile["standoff_mm"]); angle=float(profile["spray_cone_angle_deg"])
    overlap=float(profile["overlap_percent"]); spacing=float(spacing_mm)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
        f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v) or
        allowed.shape!=(len(f),) or labels.shape!=(len(f),) or
        not all(map(math.isfinite,(d,angle,overlap,spacing))) or
        d<=0 or not 0<angle<150 or not 0<=overlap<100 or spacing<=0):
        raise ValueError("Invalid mesh or spray parameters")
    if not np.isfinite(geometry_tilt_deg) or not 0<=geometry_tilt_deg<=45.:
        raise ValueError("Invalid internal spray-axis tilt limit")
    if d<50.:
        raise ValueError("Standard surface waypoints require the existing 50 mm minimum standoff")
    footprint=2*d*math.tan(math.radians(angle/2))
    sparse_spacing=max(20.,6*spacing,footprint)
    if independent_anchors is not None and (not independent_poses or independent_spacing_mm is None):
        raise ValueError("ATX anchors require independent dense CAD generation")
    if independent_poses:
        # Direct sparse CAD samples, never a 5 mm trajectory resampling.
        spacing=sparse_spacing if independent_spacing_mm is None else float(independent_spacing_mm)
        if not np.isfinite(spacing) or spacing<=0: raise ValueError("Invalid independent CAD spacing")
    pitch=footprint*(1-overlap/100)
    if pitch<.01:
        raise ValueError("Spray pass spacing too small")
    progress_event(progress,"geometry","Preparing full-mesh gun collision, neighboring-face standoff and visibility checks")
    cancel()
    if surface is None:
        from core.fast_paint_coverage import VTKSurface
        surface=VTKSurface(v,f,profile,1.,solid_gun=True)
    if clearance is None:
        from core.standard_clearance import AdjacentStandoff
        clearance=AdjacentStandoff(v,f,labels)
    tri=v[f]; cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norms=np.linalg.norm(cross,axis=1)
    tol=max(np.linalg.norm(np.ptp(v,axis=0))*1e-9,1e-7)
    strokes=[]; count=0; rejected=defaultdict(int); patch_summary={}
    patches=sorted(set(map(int,selected)))
    methods=dict(methods or {})
    if any(method not in METHOD_LABELS for method in methods.values()):
        raise ValueError("Unknown standard spray method")
    for patch_index,patch in enumerate(patches,1):
        cancel()
        ids=np.flatnonzero(allowed & (labels==patch) & (norms>tol**2))
        if not len(ids):
            progress_event(progress,"geometry",f"Surface {patch_index}/{len(patches)} (ID {patch}): no eligible triangles")
            continue
        patch_faces=allowed&(labels==patch)
        anchors=defaultdict(list)
        if independent_anchors is not None:
            for pose in independent_anchors.get(patch,()):
                anchors[int(pose["face"])].append(np.asarray(pose["surface_mm"],float))
        points=v[np.unique(f[ids])]
        _,eigen=np.linalg.eigh(np.cov(points.T))
        # Planar or shallow patches use long parallel passes; curved elongated
        # patches use cross-sections along their principal direction.
        normal_spread=np.linalg.norm(np.sum(cross[ids],axis=0))/np.sum(norms[ids])
        direction=eigen[:,1] if normal_spread>.90 else eigen[:,2]
        requested=methods.get(patch,"contour")
        from core.internal_bore import detect_bore,generate_bore
        internal_requested=requested in ("internal_circular","internal_helical")
        bore=(detect_bore(v,f,np.flatnonzero((labels==patch)&(norms>tol**2)),cross,norms)
              if requested not in ("contour","side_surface") or hybrid_contour is not None else None)
        if internal_requested or bore is not None:
            if hybrid_contour is not None:
                continue
            method="internal_helical" if requested=="internal_helical" else "internal_circular"
            if bore is None:
                generated=[]; reasons={"internal_unrecognized_bore":1}
                info={"reason":"No verified inward cylindrical CAD patch; select the complete inner bore surface."}
            else:
                generated,info,reasons=generate_bore(v,labels,allowed,patch,bore,profile,spacing,footprint,pitch,
                    surface,clearance,method,geometry_tilt_deg,max_points-count,cancel,progress)
            for key,value in reasons.items(): rejected[key]+=value
            count+=sum(len(s["points"]) for s in generated)
            strokes.extend(generated)
            patch_summary[patch]={"area_mm2":float(norms[ids].sum()/2),"groups":len(generated),
                "requested_method":requested,"method":method,"nominal_passes":len(generated),"internal":info}
            progress_event(progress,"geometry",f"Surface {patch} · {method}: {len(generated)} candidate groups ({info.get('partial_groups',0)} partial arcs) · {info.get('reason') or 'sampled gun entry and withdrawal found'}",
                           done=patch_index,total=len(patches))
            continue
        pattern=(circular_pattern(v,f,ids,cross,norms,np.flatnonzero((labels==patch)&(norms>tol**2)))
                 if requested not in ("contour","side_surface") else None)
        if requested=="circular" and pattern is None:
            raise ValueError(f"Surface {patch}: Circular requires a recognized planar round face or cylindrical wall. Select Contour or Automatic.")
        if requested=="side_surface":
            # The slicing plane contains the configured World vertical.
            # Only this explicit mode changes the original contour direction.
            vertical=np.asarray([0.,0.,1.] if side_vertical is None else side_vertical,float)
            normal=cross[ids].sum(axis=0)
            if (vertical.shape!=(3,) or not np.isfinite(vertical).all()
                    or np.linalg.norm(vertical)<1e-9 or np.linalg.norm(normal)<1e-9):
                raise ValueError(f"Surface {patch}: no reliable side-surface orientation.")
            vertical/=np.linalg.norm(vertical); normal/=np.linalg.norm(normal)
            direction=np.cross(normal,vertical)
            if np.linalg.norm(direction)<.5:
                raise ValueError(f"Surface {patch}: choose a vertical side surface, not a horizontal face.")
            direction/=np.linalg.norm(direction)
        method=pattern["kind"] if pattern is not None else "contour"
        if hybrid_contour is not None and method!="contour":
            continue
        if hybrid_contour is not None:
            direction=hybrid_contour.direction(cross[ids].sum(axis=0),direction)
        progress_event(progress,"geometry",f"Surface {patch} · {METHOD_LABELS[requested]} → {method.replace('_',' ')}")
        if method=="planar_circle":
            face_min,face_max=pattern["lo"],pattern["hi"]
        else:
            if method=="cylindrical_circle":
                direction=pattern["direction"]
            projection=tri[ids]@direction
            face_min,face_max=projection.min(axis=1),projection.max(axis=1)
        lo,hi=float(face_min.min()),float(face_max.max())
        if (hi-lo)/pitch > max_points:
            raise ValueError("Surface pass budget exceeded")
        if method=="planar_circle":
            levels=(np.asarray(circle_levels[patch],float) if circle_levels and patch in circle_levels
                    else circular_pass_levels(lo,hi,footprint,pitch))
            if not np.isfinite(levels).all() or np.any(levels<=tol) or np.any(levels<lo-tol) or np.any(levels>hi+tol):
                raise ValueError("Circular pass outside the selected radial range")
        else:
            steps=max(1,int(math.ceil((hi-lo)/pitch)))
            if steps>max_points:
                raise ValueError("Surface pass budget exceeded")
            levels=lo+(np.arange(steps)+.5)*(hi-lo)/steps
        steps=len(levels)
        if steps>max_points:
            raise ValueError("Surface pass budget exceeded")
        # Weighted smooth vertex normals restricted to this patch.
        vn=np.zeros_like(v)
        for k in range(3):
            np.add.at(vn,f[ids,k],cross[ids])
        lengths=np.linalg.norm(vn,axis=1)
        vn/=np.maximum(lengths[:,None],1e-20)
        start_count=len(strokes)
        circle_reference=(circle_start_reference or {}).get(patch)
        patch_started=time.monotonic()
        last_update=patch_started
        def report_pass(line, sample=None, sample_total=None):
            elapsed=time.monotonic()-patch_started
            remaining=elapsed*(steps-line)/line if line>0 else None
            detail=f"Surface {patch_index}/{len(patches)} (ID {patch}) · {method.replace('_',' ')} · pass {min(line+1,steps)}/{steps}"
            if sample is not None:
                detail+=f" · sample {sample}/{sample_total}"
            detail+=f" · {len(strokes)} completed strokes · {sum(rejected.values())} rejected samples"
            progress_event(progress,"geometry",detail,done=line,total=steps,remaining_s=remaining)
        report_pass(0)
        for line in range(steps):
            cancel()
            level=float(levels[line])
            if method=="planar_circle":
                # Preserve the original ATX contour tessellation when
                # densifying; changing the chord lattice can shift sparse witnesses.
                contour_spacing=sparse_spacing if independent_anchors is not None else spacing
                segments=circular_segments(pattern,tri,ids,level,contour_spacing,tol,cancel)
            else:
                segments=[]
                for j in np.flatnonzero((face_min<=level)&(face_max>=level)):
                    face=int(ids[j]); values=projection[j]-level; hits=[]
                    for k in range(3):
                        l=(k+1)%3
                        if abs(values[k])<=tol:
                            hits.append(tri[face,k])
                        if values[k]*values[l]<-tol**2:
                            hits.append(tri[face,k]+values[k]/(values[k]-values[l])*(tri[face,l]-tri[face,k]))
                    unique=[]
                    for p in hits:
                        if not any(np.linalg.norm(p-q)<=tol for q in unique):
                            unique.append(p)
                    if len(unique)==2:
                        segments.append((*unique,face))
            for chain in _chains(segments,tol*8):
                if all(face<0 for _,_,face in chain):
                    continue  # a circle wholly inside an opening paints no face
                if pattern is not None:
                    chain=orient_circle_chain(chain,pattern,circle_reference,tol*8)
                elif hybrid_contour is not None:
                    ascending=(chain[-1][1]-chain[0][0]) @ hybrid_contour.vertical >= 0
                    if ascending != (line%2==0):
                        chain=[(b,a,k) for a,b,k in reversed(chain)]
                elif line%2:
                    # Only open contour passes use a serpentine traversal.
                    chain=[(b,a,k) for a,b,k in reversed(chain)]
                if independent_poses:
                    chain=[(a,b,k) for a,b,k in chain if np.linalg.norm(b-a)>tol]
                    if not chain: continue
                lengths=np.array([np.linalg.norm(b-a) for a,b,k in chain])
                path=np.r_[0.,np.cumsum(lengths)]
                if path[-1]<tol:
                    continue
                if hybrid_contour is not None:
                    stroke=hybrid_contour.optimize(chain,tri,f,vn,cross,labels,allowed,patch,
                        surface,clearance,max_points-count)
                    if stroke is not None:
                        strokes.append(stroke); count+=len(stroke["points"])
                    continue
                n=max(3 if np.linalg.norm(chain[0][0]-chain[-1][1])<=tol else 2,
                      int(math.ceil(path[-1]/spacing))+1)
                if method=="planar_circle":
                    n=max(n,int(math.ceil(path[-1]/circular_segment_step(level,spacing)))+1)
                elif method=="cylindrical_circle" and np.linalg.norm(chain[0][0]-chain[-1][1])<=tol:
                    n=max(n,13)
                distances=np.linspace(0.,path[-1],n)
                if independent_anchors is not None:
                    step=min(spacing,path[-1]/(n-1))
                    distances=_anchored_distances(chain,path,lengths,anchors,step,max(1e-6,tol*8))
                    n=len(distances)
                elif independent_poses and independent_spacing_mm is None:
                    # Keep native contour vertices plus sparse CAD samples on
                    # long edges, without interpolating a waypoint trajectory.
                    distances=np.unique(np.r_[distances,path])
                    n=len(distances)
                if count+n>max_points:
                    raise ValueError("Standard waypoint budget exceeded; select fewer patches")
                count+=n; current=[]; prior=None
                def flush():
                    nonlocal current,prior,circle_reference
                    if len(current)>=(1 if independent_poses else 2):
                        if any(p["face"]>=0 for p in current):
                            strokes.append(dict(patch_id=patch,points=current,pattern=method,
                                                circle_radius_mm=level if method=="planar_circle" else None))
                            if pattern is not None:
                                circle_reference=current[-1]["surface"]
                    elif current:
                        rejected["isolated"]+=len(current)
                    current=[]; prior=None
                for sample_index,distance in enumerate(distances,1):
                    cancel()
                    now=time.monotonic()
                    if now-last_update>=.5:
                        report_pass(line,sample_index,n)
                        last_update=now
                    k=min(len(chain)-1,int(np.searchsorted(path,distance,side="right")-1))
                    a,b,face=chain[k]
                    point=a+(b-a)*((distance-path[k])/lengths[k])
                    if independent_poses and face<0:
                        flush(); continue
                    if face<0:
                        normal=pattern["normal"].copy()
                    else:
                        A=tri[face]; bary=np.linalg.lstsq((A[1:]-A[0]).T,point-A[0],rcond=None)[0]
                        normal=np.r_[1-bary.sum(),bary]@vn[f[face]]
                        if np.linalg.norm(normal)<1e-9:
                            normal=cross[face].copy()
                    normal/=np.linalg.norm(normal)
                    nozzle=point+d*normal
                    if independent_poses:
                        facet=cross[face]/norms[face]
                        if np.dot(normal,facet)<math.cos(math.radians(geometry_tilt_deg))-1e-9:
                            rejected["incidence"]+=1; flush(); continue
                        if hasattr(surface,"closest_point") and surface.closest_point(nozzle)[2]<d-1e-6:
                            rejected["full_mesh_standoff"]+=1; flush(); continue
                    visible=(surface.clear_to_plane(nozzle,point,patch_faces) if face<0 and hasattr(surface,"clear_to_plane")
                             else surface.visible(nozzle,[point])[0])
                    if not visible:
                        rejected["occluded"]+=1; flush(); continue
                    if surface.collides(nozzle,-normal):
                        rejected["gun_collision"]+=1; flush(); continue
                    if clearance.too_close(nozzle,patch,d):
                        rejected["adjacent_face_standoff"]+=1; flush(); continue
                    # Split discontinuous surface normals rather than bridging a sharp edge.
                    if current and np.dot(normal,current[-1]["normal"])<math.cos(math.radians(35)):
                        flush()
                    rotation=_axis(normal,prior); prior=rotation[:,0]
                    current.append(dict(surface=point,normal=normal,nozzle=nozzle,
                                        quat=Rotation.from_matrix(rotation).as_quat(),face=face))
                flush()
            now=time.monotonic()
            if now-last_update>=.5 or line+1==steps:
                report_pass(line+1)
                last_update=now
        patch_summary[patch]={"area_mm2":float(norms[ids].sum()/2),"groups":len(strokes)-start_count,
                              "requested_method":requested,"method":method,"nominal_passes":steps}
    progress_event(progress,"geometry",f"Geometry complete: {sum(len(s['points']) for s in strokes)} waypoints in {len(strokes)} strokes",done=1,total=1,remaining_s=0.)
    return dict(strokes=strokes, rejected=dict(rejected), patch_summary=patch_summary,pitch_mm=pitch,footprint_mm=footprint,
                control_spacing_mm=max(20.,6*spacing,footprint),standoff_mm=d,
                internal_neighbor_standoff_mm=bore_neighbor_gap)


def default_surface_groups(patches):
    """Fallback for programmatic generation without explicit surface assignments."""
    return {patch:1 for patch in sorted(set(map(int,patches)))}


def sync_surface_groups(selected, assignments):
    """Preserve checked assignments; assign the next free positive ID to new checks."""
    patches=sorted(set(map(int,selected)))
    retained={patch:int(assignments[patch]) for patch in patches if patch in assignments}
    used=set(retained.values())
    next_id=1
    for patch in patches:
        if patch in retained:
            continue
        while next_id in used:
            next_id+=1
        retained[patch]=next_id
        used.add(next_id)
    return retained


def validate_surface_groups(selected, assignments=None):
    selected=set(map(int,selected))
    if assignments is None:
        return default_surface_groups(selected)
    if not isinstance(assignments,dict):
        raise ValueError("Invalid surface Group ID assignments")
    result={}
    for patch,gid in assignments.items():
        patch=int(patch)
        if (patch in result or isinstance(gid,(bool,np.bool_)) or
                not isinstance(gid,(int,np.integer)) or not 1<=gid<=2147483647):
            raise ValueError("Group IDs must be positive integers")
        result[patch]=int(gid)
    if set(result)!=selected:
        raise ValueError("Assign a Group ID to every selected surface")
    return result


def route_records(strokes, mm_per_unit, actor_transform, speed_mm_s):
    """Create native surface-provenance records, not pose-only CSV imports."""
    transform=np.asarray(actor_transform,float); r=transform[:3,:3]; shift=transform[:3,3]
    out=[]; t=0.; previous=None
    for group,stroke in enumerate(strokes,1):
        previous=None
        stroke_speed=speed_mm_s
        for item in stroke["points"]:
            p=np.asarray(item["nozzle"])/mm_per_unit
            h=np.asarray(item["surface"])/mm_per_unit
            n=np.asarray(item["normal"]); sn=np.asarray(item.get("surface_normal",n)); q=np.asarray(item["quat"])
            if previous is not None:
                t+=np.linalg.norm(p-previous)*mm_per_unit/stroke_speed
            out.append(dict(nozzle_point_product=p,surface_point_product=h,surface_normal_product=sn,
                spray_direction_product=-n,quaternion_product_xyzw=q,
                nozzle_point_world=r@p+shift,surface_point_world=r@h+shift,
                surface_normal_world=r@sn,spray_direction_world=-r@n,
                surface_point_source=("CIRCULAR_VOID_PLANE" if item["face"]<0 else
                    "INTERNAL_BORE_SURFACE" if stroke.get("pattern","").startswith("internal_") else "PICKED_SURFACE"),_hole_route=False,face_index=int(item["face"]),
                stroke_id=group-1,group_id=group,spray_on=True,timestamp=t,t_product_s=t,
                _is_control_point=True,_control_group_id=None,_control_point_index=None))
            if "exterior_standoff_mm" in stroke:
                out[-1]["_exterior_standoff_mm"]=float(stroke["exterior_standoff_mm"])
            if "surface_group_id" in stroke:
                out[-1]["surface_group_id"]=int(stroke["surface_group_id"])
                out[-1]["surface_id"]=int(item.get("patch_id",stroke["patch_id"]))
            if "recommended_world_x_m" in stroke:
                out[-1]["_standard_recommended_world_x_m"]=float(stroke["recommended_world_x_m"])
            if "confirmed_world_x_m" in stroke:
                out[-1]["_standard_confirmed_world_x_m"]=float(stroke["confirmed_world_x_m"])
                out[-1]["_standard_confirmed_x_batch_id"]=stroke["confirmed_x_batch_id"]
            if "world_x_candidate_archive_id" in stroke:
                out[-1]["_standard_world_x_candidate_archive_id"]=stroke["world_x_candidate_archive_id"]
            previous=p
        t+=.01
    return out


def prune_geometric_rejections(strokes, groups, spacing, footprint=None):
    """Split spray strokes at proven geometric failures, never bridge removed rows."""
    from core.standard_drafts import control_indices
    if len(strokes)!=len(groups) or any(len(s["points"])!=len(g) for s,g in zip(strokes,groups)):
        raise ValueError("Inconsistent numerical-screen output; cannot safely filter waypoints.")
    kept=[]; statuses=[]; rejected=isolated=internal_withheld=0; by_patch={}
    for stroke,group in zip(strokes,groups):
        if stroke.get("pattern","").startswith("internal_") and "GEOMETRY_REJECTED" in group:
            failures=group.count("GEOMETRY_REJECTED")
            rejected+=failures; internal_withheld+=len(group)-failures
            patch=stroke["patch_id"]
            by_patch[patch]=by_patch.get(patch,0)+failures
            continue
        start=0
        def flush(end):
            nonlocal isolated
            if end-start==1:
                isolated+=1
            elif end-start>=2:
                points=stroke["points"][start:end]
                kept.append(dict(stroke,points=points,control_indices=control_indices(points,spacing,footprint)))
                statuses.append(group[start:end])
        for i,state in enumerate(group):
            if state=="GEOMETRY_REJECTED":
                flush(i)
                rejected+=1
                patch=stroke["patch_id"]
                by_patch[patch]=by_patch.get(patch,0)+1
                start=i+1
        flush(len(group))
    return kept,statuses,dict(rejected=rejected,isolated=isolated,internal_withheld=internal_withheld,by_patch=by_patch)



def generate_standard_geometry(vertices,faces,labels,allowed,selected,profile,spacing,*,
                               cancel,progress_callback,methods=None,geometry_tilt_deg=45.,
                               surface_groups=None,group_coverage=True,side_vertical=None):
    """Shared checked standard geometry and coverage repair, without ROS screening."""
    selected=list(selected)
    assignments=validate_surface_groups(selected,surface_groups)
    from core.fast_paint_coverage import VTKSurface
    from core.standard_coverage import optimize_coverage,refine_tcp_spacing,optimize_group_coverage
    from core.compute_backend import get_backend
    from core.standard_drafts import control_indices
    from core.standard_clearance import AdjacentStandoff
    cancel()
    backend=get_backend()
    gpu_before=backend.gpu_calls
    surface=VTKSurface(vertices,faces,profile,1.,solid_gun=True)
    clearance=AdjacentStandoff(vertices,faces,labels)
    result=generate(vertices,faces,labels,allowed,selected,profile,spacing,cancel=cancel,
                    progress=progress_callback,methods=methods,surface=surface,clearance=clearance,geometry_tilt_deg=geometry_tilt_deg,side_vertical=side_vertical)
    result["strokes"],splits=refine_tcp_spacing(result["strokes"],vertices,faces,labels,allowed,
        surface,spacing,float(profile["standoff_mm"]),cancel,clearance=clearance)
    if splits:
        result["rejected"]["tcp_spacing_split"]=splits
    for patch,summary in result["patch_summary"].items():
        summary["groups"]=sum(s["patch_id"]==patch for s in result["strokes"])
    coverage_optimizer=optimize_coverage
    if group_coverage:
        from functools import partial
        coverage_optimizer=partial(optimize_group_coverage,assignments=assignments)
    repairs,coverage=coverage_optimizer(vertices,faces,labels,allowed,selected,result["strokes"],
        profile,spacing,result["pitch_mm"],surface,cancel,progress_callback,clearance=clearance,
        circular_patches={p for p,s in result["patch_summary"].items() if s["method"]=="planar_circle"},
        internal_patches={p for p,s in result["patch_summary"].items() if s["method"].startswith("internal_")},
        geometry_tilt_deg=geometry_tilt_deg)
    progress_callback(f"[STANDARD COMPUTE] Surface coverage: active={backend.name}; GPU batches={backend.gpu_calls-gpu_before}; {backend.device}")
    blocked=set(coverage["blocked_stroke_indices"])
    if blocked:
        result["rejected"]["interpolated_collision_strokes"]=coverage["blocked_gun_strokes"]
        result["rejected"]["interpolated_adjacent_standoff_strokes"]=coverage["blocked_standoff_strokes"]
        result["rejected"]["interpolated_occluded_strokes"]=coverage["blocked_occluded_strokes"]
        for i in blocked:
            stroke=result["strokes"][i]
            result["patch_summary"][stroke["patch_id"]]["groups"]-=1
        result["strokes"]=[s for i,s in enumerate(result["strokes"]) if i not in blocked]
    result["strokes"].extend(repairs)
    result["coverage"]=coverage
    for stroke in repairs:
        summary=result["patch_summary"][stroke["patch_id"]]
        summary["groups"]+=1
        summary["repair_groups"]=summary.get("repair_groups",0)+1
    for stroke in result["strokes"]:
        stroke["control_indices"]=control_indices(stroke["points"],spacing,result["footprint_mm"])
    result["screen"]=None
    result["surface_groups"]=dict(assignments)
    for patch,summary in result["patch_summary"].items():
        summary["surface_group_id"]=assignments[int(patch)]
    for stroke in result["strokes"]:
        stroke["surface_group_id"]=assignments[int(stroke["patch_id"])]
    return result,surface,clearance,coverage_optimizer


def generate_and_screen(vertices, faces, labels, allowed, selected, profile, spacing,
                        world_product, world_robots, reachability_dir, cancel_event, *, progress_callback=lambda _:None,
                        methods=None,geometry_tilt_deg=45.,surface_groups=None,world_x_search=None,robot_name="robot1"):
    """Run shared geometry and screen the explicitly selected robot."""
    selected=list(selected)
    assignments=validate_surface_groups(selected,surface_groups)
    if robot_name not in ("robot1","robot2","robot3") or robot_name not in world_robots:
        raise ValueError("Standard waypoint generation requires the selected supported robot pose.")
    world_robots={robot_name:world_robots[robot_name]}
    import json
    from pathlib import Path
    import subprocess
    import tempfile
    import time
    def cancel():
        if cancel_event.is_set():
            raise RuntimeError("Standard waypoint generation cancelled")
    result,surface,clearance,coverage_optimizer=generate_standard_geometry(
        vertices,faces,labels,allowed,selected,profile,spacing,cancel=cancel,
        progress_callback=progress_callback,methods=methods,geometry_tilt_deg=geometry_tilt_deg,
        surface_groups=assignments,group_coverage=world_x_search is not None)
    coverage=result["coverage"]
    indexes=None
    def archive_groups(groups):
        from core.standard_x_candidates import make_archive
        return make_archive(vertices,faces,labels,allowed,assignments,result["strokes"],groups,
                            world_product,world_robots[robot_name],world_x_search,dict(profile),spacing,geometry_tilt_deg,robot_name=robot_name)
    if world_x_search is not None:
        from core.standard_x_coverage import build_index,write_index,final_group_coverage
        indexes=build_index(vertices,faces,labels,allowed,assignments,result["strokes"],
                            profile,spacing,surface,cancel,progress_callback)
    if not result["strokes"]:
        if indexes is not None:
            result["group_coverage"]=final_group_coverage(indexes,[])
            from core.standard_x_candidates import finish_archive
            result["world_x_candidate_archive"]=archive_groups({})
            finish_archive(result["world_x_candidate_archive"],[])
        return result
    progress_event(progress_callback,"screen",f"Preparing {robot_name.upper()} numerical workspace request")
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    root=Path(reachability_dir)
    def encode(value):
        if isinstance(value,np.ndarray): return value.tolist()
        raise TypeError(type(value).__name__)
    with tempfile.TemporaryDirectory(prefix="standard_waypoints_") as tmp:
        src,dst,log=[Path(tmp)/name for name in ("request.json","result.json","screen.log")]
        request=dict(strokes=result["strokes"],world_product=world_product,
                     world_robots=world_robots,geometry_tilt_deg=float(geometry_tilt_deg))
        if world_x_search is not None:
            request["world_x_search"]=dict(world_x_search)
            index_path=src.with_suffix(".coverage.npz")
            write_index(index_path,indexes)
            request["world_x_coverage_index"]=str(index_path)
        src.write_text(json.dumps(request,default=encode))
        script=[str(root/"Standard_Workspace.py"),str(src),str(dst)]
        if robot_name in ("robot2","robot3"): script.insert(0,str(root/f"{robot_name.capitalize()}_Analysis.py"))
        command=Robot1ReachabilityRuntime(root.parent).sourced_command(
            ["/usr/bin/python3","-u",*script])
        try:
            with log.open("w") as stream, log.open("r",errors="replace") as reader:
                process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                try:
                    deadline=time.monotonic()+(240 if robot_name in ("robot2","robot3") else 150)
                    progress_event(progress_callback,"model",f"Reading {robot_name.upper()} model")
                    pending=""
                    def drain(final=False):
                        nonlocal pending
                        pending+=reader.read()
                        lines=pending.split("\n")
                        pending=lines.pop()
                        for line in lines:
                            if line: progress_callback(line.rstrip())
                        if final and pending:
                            progress_callback(pending.rstrip()); pending=""
                    while process.poll() is None:
                        cancel()
                        drain()
                        if time.monotonic()>deadline: raise TimeoutError("Numerical screen timed out")
                        time.sleep(.1)
                    drain(final=True)
                    if process.returncode or not dst.is_file():
                        raise RuntimeError(log.read_text()[-600:])
                    response=json.loads(dst.read_text())
                    if robot_name in ("robot2","robot3"):
                        screened=response.get("screen") if world_x_search is not None else response
                        if not isinstance(screened,dict) or set(screened)!={robot_name}:
                            raise RuntimeError("Standard screen returned the wrong robot")
                    if world_x_search is not None:
                        recommendations=response["world_x_groups"]
                        expected={str(s["surface_group_id"]) for s in result["strokes"]}
                        if set(recommendations)!=expected:
                            raise RuntimeError("Incomplete group World X recommendations")
                        from Standard_World_X import verify_coverage_trace
                        for info in recommendations.values():
                            verify_coverage_trace(info,world_x_search,float(world_product[0][3]))
                        result["world_x_groups"]=recommendations
                        result["world_x_candidate_archive"]=archive_groups(recommendations)
                        for stroke in result["strokes"]:
                            x=float(recommendations[str(stroke["surface_group_id"])]["world_x_m"])
                            if not np.isfinite(x) or not world_x_search["workspace_x_min_m"]<=x<=world_x_search["workspace_x_max_m"]:
                                raise RuntimeError("Invalid group World X recommendation")
                            stroke["recommended_world_x_m"]=x
                        result["screen"]=response["screen"]
                    else:
                        result["screen"]=response
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try: process.wait(timeout=25 if robot_name in ("robot2","robot3") else 3)
                        except subprocess.TimeoutExpired: process.kill(); process.wait()
        except (OSError,TimeoutError,RuntimeError) as exc:
            cancel()
            if world_x_search is not None:
                raise RuntimeError(f"Group World X search or screening failed: {exc}") from exc
            result["screen_error"]=str(exc)
            progress_event(progress_callback,"screen","Numerical screening unavailable; ideal geometry remains available")
    groups=(result["screen"] or {}).get(robot_name)
    if groups is not None:
        kept,statuses,filter_info=prune_geometric_rejections(result["strokes"],groups,spacing,result["footprint_mm"])
        result["geometry_filter"]=filter_info
        if filter_info["rejected"]:
            filter_info["coverage_before_percent"]=coverage["after_percent"]
            progress_event(progress_callback,"coverage",
                f"Removed {filter_info['rejected']} geometrically unreachable samples; "
                f"{filter_info['isolated']} isolated samples withheld. Rechecking retained coverage.")
            # Recalculate actual coverage, without introducing any unscreened repairs.
            _,coverage=coverage_optimizer(vertices,faces,labels,allowed,selected,kept,
                profile,spacing,result["pitch_mm"],surface,cancel,progress_callback,max_repairs=0,clearance=clearance,
                geometry_tilt_deg=geometry_tilt_deg)
            blocked=set(coverage["blocked_stroke_indices"])
            if blocked:
                result["rejected"]["post_filter_collision_strokes"]=coverage["blocked_gun_strokes"]
                result["rejected"]["post_filter_adjacent_standoff_strokes"]=coverage["blocked_standoff_strokes"]
                result["rejected"]["post_filter_occluded_strokes"]=coverage["blocked_occluded_strokes"]
            result["strokes"]=[s for i,s in enumerate(kept) if i not in blocked]
            result["screen"][robot_name]=[g for i,g in enumerate(statuses) if i not in blocked]
            result["rejected"][robot_name+"_outside_geometric_envelope"]=filter_info["rejected"]
            for patch,summary in result["patch_summary"].items():
                matching=[s for s in result["strokes"] if s["patch_id"]==patch]
                summary["groups"]=len(matching)
                summary["repair_groups"]=sum(bool(s.get("coverage_repair")) for s in matching)
            coverage["repair_strokes"]=sum(bool(s.get("coverage_repair")) for s in result["strokes"])
            coverage["boundary_repair_strokes"]=sum(s.get("pattern")=="boundary_repair" for s in result["strokes"])
            coverage["offset_repair_strokes"]=sum(s.get("pattern")=="surface_offset_repair" for s in result["strokes"])
            coverage["adaptive_repair_strokes"]=sum("exterior_standoff_mm" in s for s in result["strokes"])
            coverage["dual_surface_strokes"]=sum(s.get("pattern")=="boundary_repair" and bool(s.get("boundary_dual")) for s in result["strokes"])
            coverage["stop_reason"]="coverage recomputed after geometric filtering; no unscreened repairs added"
            result["coverage"]=coverage
    for stroke in result["strokes"]:
        stroke["surface_group_id"]=assignments[int(stroke["patch_id"])]
    if indexes is not None:
        result["group_coverage"]=final_group_coverage(indexes,result["strokes"])
        from core.standard_x_candidates import finish_archive
        finish_archive(result["world_x_candidate_archive"],result["strokes"])
        for gid,info in result["world_x_groups"].items():
            stats=result["group_coverage"][gid]
            info.update({k:v for k,v in stats.items() if k not in ("face_fraction","target_mask")})
    progress_event(progress_callback,"complete","Standard waypoint generation finished",done=1,total=1,remaining_s=0.)
    return result
