"""Production-oriented geometry suggestions; never grant reachability or paint approval."""
from collections import Counter, defaultdict
import numpy as np
from core.standard_spray_patterns import circular_pattern
from core.internal_bore import detect_bore

# Stable colors shared by the viewer and summary, independent of patch id.
TYPES={"hole":("Hole / bore", "#F59E42"), "circle":("Circle / round surface", "#3B9CFF"),
       "side_surface":("Vertical side surface", "#2AC5A0"), "surface":("Automatic surface", "#B59AF5"),
       "review":("Automatic surface (unclassified)", "#F4D35E"), "invalid":("Invalid geometry", "#E65C63")}


def _vertical(value):
    v=np.asarray(value,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-12:
        raise ValueError("Invalid product-local World vertical")
    return v/np.linalg.norm(v)


def _surface_method(normal,coherence,vertical):
    # Use a conservative orientation rule; the actual side planner uses
    # cross(normal, vertical) and independently validates each target.
    if coherence>=.25 and abs(np.dot(normal,vertical))<=.5:
        return "side_surface","side_surface"
    return "surface","auto"


def _automatic_method_fallback(record):
    """Supply a generic planner for unresolved valid geometry, never for invalid CAD."""
    if record.get("type")=="invalid":
        return record
    if record.get("recommended_method") is None:
        if record.get("type")=="review":
            record["type"]="surface"
        record["recommended_method"]="auto"
        record["reason"]=record.get("reason","Unclassified geometry")+"; Automatic method fallback"
    return record


def classify_painting_geometry(vertices_mm,faces,labels,patches,world_vertical=(0.,0.,1.), *, sprayer_diameter_mm=None):
    """Classify each original Stage 1 patch, using the existing ATX detectors.

    Coordinates are a temporary mm view; no source mesh, face IDs, or
    Stage 2 approval flags are changed. Holes must have verified inward
    geometry and complete rims before recommending the bore generator.
    """
    v=np.asarray(vertices_mm,float); f=np.asarray(faces,int); labels=np.asarray(labels,int)
    vertical=_vertical(world_vertical)
    if labels.shape!=(len(f),):raise ValueError("Painting classification labels do not match mesh")
    tri=v[f]; cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); norms=np.linalg.norm(cross,axis=1)
    tol=max(float(np.linalg.norm(np.ptp(v,axis=0)))*1e-9,1e-7)
    report={int(p['patch_id']):p for p in patches}
    order=np.argsort(labels,kind='stable'); splits=np.flatnonzero(np.diff(labels[order]))+1
    records=[]
    for ids in np.split(order,splits):
        if not len(ids):continue
        pid=int(labels[ids[0]]);p=report.get(pid,{})
        record=dict(patch_id=pid,type='review',recommended_method=None,face_count=int(len(ids)),reason='Uncertain geometry')
        if pid<0 or p.get('classification')=='invalid' or not np.all(np.isfinite(norms[ids])) or np.any(norms[ids]<=tol**2):
            record.update(type='invalid',reason='Invalid or degenerate triangle in patch')
        elif p.get('classification') in ('planar','curved'):
            try:
                # Compact the temporary patch so planar projection does not scan
                # the entire product mesh for every patch.
                used,local_faces=np.unique(f[ids],return_inverse=True)
                pv=v[used]; pf=local_faces.reshape(-1,3)
                pc=cross[ids]; pn=norms[ids]; pi=np.arange(len(ids))
                bore=detect_bore(pv,pf,pi,pc,pn)
                fit=p.get('cylindrical_fit',{})
                inward=fit.get('status')=='candidate' and fit.get('surface_type')=='internal_cylindrical_surface'
                if bore is not None or inward:
                    complete=bool(bore and bore['complete'])
                    diameter=2*float(bore['radius']) if bore else None
                    method='internal_circular' if complete and diameter>=50. else None
                    record.update(type='hole',recommended_method=method,diameter_mm=diameter,
                                  reason='Inward cylinder with complete rims' if method else 'Bore requires review: incomplete rims or below generator diameter floor')
                elif fit.get('status')=='candidate' and fit.get('surface_type')=='cylindrical_surface_orientation_uncertain':
                    record.update(reason='Cylinder normal orientation uncertain')
                else:
                    circle=circular_pattern(pv,pf,pi,pc,pn)
                    if circle is not None:
                        outward=True
                        if circle['kind']=='cylindrical_circle':
                            radial=(pv[pf].mean(axis=1)-circle['plane_origin'])@circle['basis']
                            radial=radial@circle['basis'].T
                            radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-12)
                            outward=bool(np.all(np.einsum('ij,ij->i',pc/pn[:,None],radial)>=.9))
                        if outward:
                            record.update(type='circle',recommended_method='circular',reason=circle['kind'])
                        else:
                            record.update(reason='Round wall normal orientation uncertain')
                    else:
                        net=cross[ids].sum(axis=0);coherence=float(np.linalg.norm(net)/norms[ids].sum())
                        normal=net/max(float(np.linalg.norm(net)),1e-30)
                        kind,method=_surface_method(normal,coherence,vertical)
                        record.update(type=kind,recommended_method=method,normal_local=normal.tolist(),normal_coherence=coherence,
                                      reason='World-vertical side candidate' if kind=='side_surface' else 'General surface pattern')
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                record.update(type='review',recommended_method=None,reason='Geometric pattern fit failed')
        records.append(record)
    neighbors=geometry_patch_neighbors(v,f,labels)
    attach_small_circular_holes(records,neighbors,sprayer_diameter_mm)
    assignments=automatic_painting_groups(records,neighbors)
    for r in records:
        r['group_id']=assignments[r['patch_id']]
        _automatic_method_fallback(r)
    return dict(patches=records,counts=dict(Counter(r['type'] for r in records)),world_vertical_local=vertical.tolist(),
                neighbors={str(pid):sorted(adj) for pid,adj in neighbors.items()},
                group_count=len(set(assignments.values())),sprayer_diameter_mm=sprayer_diameter_mm,scope='GEOMETRY_SUGGESTIONS_ONLY')


def recommended_methods(catalogue,world_vertical):
    """Re-evaluate orientation-dependent suggestions using the current pose."""
    vertical=_vertical(world_vertical);result={}
    for r in catalogue.get('patches',[]):
        if r.get('attached_to') is not None:continue
        if r.get('type')=='invalid':continue
        method=r.get('recommended_method') or 'auto'
        # Side designation is pose-dependent; circle and hole are intrinsic.
        if r.get('type') in ('surface','side_surface') and 'normal_local' in r:
            _,method=_surface_method(r['normal_local'],r['normal_coherence'],vertical)
        if method is not None:result[int(r['patch_id'])]=method
    return result


def face_type_colors(labels,catalogue):
    """One RGB per unchanged original face, including unclassified faces."""
    labels=np.asarray(labels,int)
    colors={int(r['patch_id']):TYPES.get(r['type'],TYPES['review'])[1] for r in catalogue.get('patches',[])}
    unique,inverse=np.unique(labels,return_inverse=True)
    palette=np.empty((len(unique),3),np.uint8)
    for j,k in enumerate(unique):
        h=colors.get(int(k),TYPES['review'][1]);palette[j]=[int(h[i:i+2],16) for i in (1,3,5)]
    return palette[inverse]


# This is selection metadata, never a path/collision validation.
METHOD_TYPES={'internal_circular':'hole','internal_helical':'hole','circular':'circle',
              'side_surface':'side_surface','contour':'surface','auto':'surface'}


def geometry_patch_neighbors(vertices,faces,labels):
    """Shared manifold edges on exact-coordinate welded topology, without changing CAD."""
    _,inverse=np.unique(np.asarray(vertices),axis=0,return_inverse=True)
    f=inverse.reshape(-1)[np.asarray(faces,int)]
    labels=np.asarray(labels,int)
    edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    owners=np.tile(labels,3)
    unique,idx,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(idx.reshape(-1),kind='stable')
    starts=np.r_[0,np.cumsum(count)[:-1]]
    result=defaultdict(set)
    for i in np.flatnonzero((count==2)&(unique[:,0]!=unique[:,1])):
        a,b=map(int,owners[order[starts[i]:starts[i]+2]])
        if a>=0 and b>=0 and a!=b:
            result[a].add(b);result[b].add(a)
    return dict(result)


def attach_small_circular_holes(records, neighbors, sprayer_diameter_mm):
    """An undersized verified bore is a member, not an insertion target.

    Only shared CAD edges qualify. Prefer a planar circular rim; a through-hole
    must not glue two otherwise separate circular components together.
    The original recognition is retained for a different sprayer profile.
    """
    by_id={int(r['patch_id']):r for r in records}
    for r in records:
        source=r.pop('bore_source',None)
        if source is not None:
            r.update(source)
        r.pop('attached_to',None)
    if sprayer_diameter_mm is None:return
    threshold=float(sprayer_diameter_mm)
    if not np.isfinite(threshold) or threshold<=0:return
    for r in records:
        diameter=r.get('diameter_mm')
        if r['type']!='hole' or diameter is None or not 0<float(diameter)<threshold-1e-8:
            continue
        parents=[int(p) for p in neighbors.get(r['patch_id'],())
                 if p in by_id and by_id[p]['type']=='circle' and
                 by_id[p].get('attached_to') is None and by_id[p].get('recommended_method')=='circular']
        if not parents:continue
        parent=min(parents,key=lambda p:(by_id[p]['reason']!='planar_circle',p))
        r['bore_source']={k:r[k] for k in ('type','recommended_method','reason')}
        r.update(type='circle',recommended_method='circular',attached_to=parent,
                 reason=f"Small hole Ø{diameter:.2f} mm < gun Ø{threshold:.2f} mm; included with Surface {parent}; no independent bore path")


def independent_painting_targets(labels, allowed, catalogue):
    """Exclude attached bore walls from automatic target selection only."""
    attached=[r['patch_id'] for r in catalogue.get('patches',[]) if r.get('attached_to') is not None]
    return np.asarray(allowed,bool) & ~np.isin(labels,attached)


def automatic_painting_groups(records,neighbors):
    """Deterministic connected components of identical recommended method/type."""
    by_id={int(r['patch_id']):r for r in records}
    def key(p):
        r=by_id[p]
        return r['type'],r.get('recommended_method')
    assignments={}
    gid=0
    rank={kind:i for i,kind in enumerate(TYPES)}
    for seed in sorted(by_id,key=lambda p:(rank.get(by_id[p]['type'],len(rank)),p)):
        if seed in assignments or by_id[seed].get('attached_to') is not None:continue
        gid+=1
        assignments[seed]=gid
        if key(seed)[1] is None:continue  # unresolved patches are individual review groups
        todo=[seed]
        while todo:
            for other in neighbors.get(todo.pop(),()):
                if other in by_id and other not in assignments and by_id[other].get('attached_to') is None and key(other)==key(seed):
                    assignments[other]=gid;todo.append(other)
    for p,r in by_id.items():
        if r.get('attached_to') is not None:assignments[p]=assignments[r['attached_to']]
    return assignments


def effective_painting_catalogue(catalogue, world_vertical=None, overrides=None, *, sprayer_diameter_mm=None):
    """Overlay editable choices; retain original recognition and all original IDs.

    If product orientation changes, reclassify automatic side/general suggestions
    and recompute automatic groups. Explicit group and method edits take priority.
    """
    overrides=overrides or {}
    vertical=_vertical(catalogue.get('world_vertical_local',[0.,0.,1.]) if world_vertical is None else world_vertical)
    records=[dict(r) for r in catalogue.get('patches',[])]
    neighbors={int(p):adj for p,adj in catalogue.get('neighbors',{}).items()}
    old_attachments={r['patch_id']:r.get('attached_to') for r in records}
    threshold=catalogue.get('sprayer_diameter_mm') if sprayer_diameter_mm is None else sprayer_diameter_mm
    attach_small_circular_holes(records,neighbors,threshold)
    attachment_changed=any(old_attachments[r['patch_id']]!=r.get('attached_to') for r in records)
    orientation_changed=False
    for r in records:
        if r['type'] in ('surface','side_surface') and 'normal_local' in r:
            kind,method=_surface_method(r['normal_local'],r['normal_coherence'],vertical)
            orientation_changed|=(kind!=r['type'])
            r.update(type=kind,recommended_method=method)
    if orientation_changed or attachment_changed or any('group_id' not in r for r in records):
        auto=automatic_painting_groups(records,neighbors)
        for r in records:r['group_id']=auto[r['patch_id']]
    # Do not accidentally join a manually reassigned ID to a different automatic
    # component after reclassification. Reserve explicit IDs only when regrouping.
    if orientation_changed or attachment_changed:
        reserved={int(o['group_id']) for o in overrides.values() if 'group_id' in o}
        used=reserved|{int(r['group_id']) for r in records}
        replacements={}
        for r in records:
            gid=r['group_id']
            if gid in reserved and 'group_id' not in overrides.get(str(r['patch_id']),{}):
                if gid not in replacements:
                    new=1
                    while new in used:new+=1
                    used.add(new);replacements[gid]=new
                r['group_id']=replacements[gid]
    for r in records:
        if r.get('attached_to') is not None:continue
        edit=overrides.get(str(r['patch_id']),{})
        if 'group_id' in edit:r['group_id']=int(edit['group_id'])
        if 'method' in edit:
            method=edit['method']
            if r['type']!='invalid' and method is None:
                r.update(type='surface',recommended_method='auto')
            elif method in METHOD_TYPES and r['type']!='invalid':
                r.update(type=METHOD_TYPES[method],recommended_method=method)
    for r in records:
        _automatic_method_fallback(r)
    by_id={r['patch_id']:r for r in records}
    for r in records:
        if r.get('attached_to') is not None:
            parent=by_id[r['attached_to']]
            r.update(group_id=parent['group_id'],type=parent['type'],recommended_method=parent['recommended_method'])
    return {**catalogue,'sprayer_diameter_mm':threshold,'patches':records,'counts':dict(Counter(r['type'] for r in records)),
            'group_count':len({r['group_id'] for r in records}), 'world_vertical_local':vertical.tolist()}


def mixed_painting_groups(assignments,methods):
    by_group=defaultdict(set)
    for pid,gid in assignments.items():
        by_group[int(gid)].add(METHOD_TYPES.get(methods.get(pid), 'review'))
    return sorted(gid for gid,kinds in by_group.items() if len(kinds)>1)


# The central picker retains the geometry classification under its transient
# selection highlight. These are display-only colors, not approval flags.
SURFACE_BACKGROUND_ALPHA=41  # ~16% opacity, as in the original inspection view
SURFACE_EXCLUDED_RGB=(101,108,115)


def surface_picker_rgba(base_rgb, labels, focused=None, excluded=(), *, opaque_selection=False):
    """Focus original surfaces; assignment mode uses opaque contrast instead of fading CAD."""
    base=np.asarray(base_rgb,dtype=np.uint8)
    labels=np.asarray(labels)
    if base.shape!=(len(labels),3):
        raise ValueError("Surface selection colors must match the original face count")
    result=np.empty((len(labels),4),np.uint8)
    result[:,:3]=base
    result[:,3]=255
    excluded=tuple(excluded)
    if excluded:
        result[np.isin(labels,excluded),:3]=SURFACE_EXCLUDED_RGB
    if focused is not None:
        mask=labels==focused if np.isscalar(focused) else np.isin(labels,tuple(focused))
        if mask.any():
            if opaque_selection:
                # Highlight selected cells without obscuring any other surface.
                # White/shared areas are darkened; darker areas are brightened.
                selected=result[mask,:3].astype(float)
                bright=selected.mean(axis=1,keepdims=True)>=200.
                result[mask,:3]=np.rint(np.where(bright,selected*.65,selected*.45+255*.55)).astype(np.uint8)
            else:
                result[~mask,3]=SURFACE_BACKGROUND_ALPHA
    return result


def surface_click_patch(labels,cell_id):
    """Map a picker cell ID to its original surface, rejecting invalid IDs."""
    if labels is None or not 0<=int(cell_id)<len(labels):
        return None
    patch=int(labels[int(cell_id)])
    return patch if patch>=0 else None

# Robot membership is independent of geometry classification and Group ID.
ROBOT_AREA_COLORS = {"robot1": "#4BA8FF", "robot2": "#2AC5A0", "robot3": "#F59E42"}
SHARED_AREA_COLORS = {
    ("robot1", "robot2"): "#34D9ED",
    ("robot1", "robot3"): "#B78AFF",
    ("robot2", "robot3"): "#C5D85A",
    ("robot1", "robot2", "robot3"): "#F0EFF6",
}


def assigned_robots(value):
    """Canonical membership, including legacy files containing one robot string."""
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (tuple, list, set, frozenset)):
        return ()
    return tuple(robot for robot in ROBOT_AREA_COLORS if robot in value)


def robot_area_color(value):
    robots = assigned_robots(value)
    if len(robots) == 1:
        return ROBOT_AREA_COLORS[robots[0]]
    return SHARED_AREA_COLORS.get(robots, "#848F9B")


def robot_area_colors(labels, assignments):
    labels = np.asarray(labels)
    colors = np.tile(np.array([132, 143, 155], dtype=np.uint8), (len(labels), 1))
    by_membership = {}
    for pid, value in assignments.items():
        by_membership.setdefault(assigned_robots(value), []).append(int(pid))
    for robots, ids in by_membership.items():
        color = robot_area_color(robots)
        colors[np.isin(labels, ids)] = [int(color[i:i+2], 16) for i in (1, 3, 5)]
    return colors


def robot_painting_mask(labels, allowed, assignments, robot):
    """Allow shared targets; never remove the complete CAD collision mesh."""
    labels, allowed = np.asarray(labels), np.asarray(allowed, dtype=bool)
    if labels.shape != allowed.shape or robot not in ROBOT_AREA_COLORS:
        raise ValueError("Invalid robot painting area context.")
    return allowed & np.isin(labels, [int(p) for p, members in assignments.items()
                                      if robot in assigned_robots(members)])


def assign_robot_area(assignments, selected, eligible, catalogue, robot):
    """Add a robot without removing others. Linked small holes follow their flange."""
    if robot is not None and robot not in ROBOT_AREA_COLORS:
        raise ValueError("Unknown painting robot.")
    eligible, selected = set(map(int, eligible)), set(map(int, selected))
    pairs = [(int(p["patch_id"]), int(p["attached_to"])) for p in catalogue.get("patches", [])
             if p.get("attached_to") is not None]
    # Close the selection over linked surfaces, not unrelated members of a group.
    for child, parent in pairs:
        if child in selected or parent in selected:
            selected.update((child, parent))
    updated = {int(p): assigned_robots(members) for p, members in assignments.items()
               if int(p) in eligible and assigned_robots(members)}
    for pid in selected & eligible:
        if robot is None:
            updated.pop(pid, None)
        else:
            updated[pid] = assigned_robots(updated.get(pid, ()) + (robot,))
    return updated, selected & eligible


def complete_nearest_painting_areas(vertices, faces, labels, eligible, assignments, catalogue):
    """Fill missing approved patches from the nearest original assigned CAD patch.

    Compare sampled surface points (vertices and triangle centroids); use
    centroid distance and patch ID as deterministic tie-breaks. Never use
    newly assigned patches as seeds, and preserve all existing shared owners.
    """
    from scipy.spatial import cKDTree
    eligible = set(map(int, eligible))
    updated = {int(p): assigned_robots(r) for p,r in assignments.items()
               if int(p) in eligible and assigned_robots(r)}
    missing = eligible - updated.keys()
    if not missing or not updated:
        return updated, set()
    vertices, faces, labels = np.asarray(vertices,float), np.asarray(faces,int), np.asarray(labels,int)
    if labels.shape != (len(faces),):
        raise ValueError("Painting patch labels must match the CAD triangles.")
    # Index samples once per patch; actual boundary samples work better than
    # center-only distance on long or curved CAD faces.
    points, centers = {}, {}
    for pid in sorted(eligible):
        cells = faces[labels == pid]
        if not len(cells):
            raise ValueError(f"No CAD triangles for eligible Surface {pid}.")
        triangles = vertices[cells]
        centroids = triangles.mean(axis=1)
        points[pid] = np.concatenate((vertices[np.unique(cells)], centroids))
        weights = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]),axis=1)
        centers[pid] = np.average(centroids,axis=0,weights=weights) if weights.sum()>0 else centroids.mean(axis=0)
    seeds = sorted(updated)
    trees = {pid:cKDTree(points[pid]) for pid in seeds}
    def nearest(pid):
        # A shared edge gives zero distance; among touching seeds choose
        # the one with the closer area-weighted surface center.
        return min(seeds,key=lambda seed:(
            float(trees[seed].query(points[pid],k=1)[0].min()),
            float(np.linalg.norm(centers[pid]-centers[seed])),seed))
    linked = {int(r["patch_id"]):int(r["attached_to"]) for r in catalogue.get("patches",[])
              if r.get("attached_to") is not None}
    # Keep a small-bore member with its flange when the latter is eligible.
    for pid in sorted(missing):
        if pid in linked and linked[pid] in eligible:
            continue
        children = [c for c,parent in linked.items() if parent==pid and c in updated and c in seeds]
        updated[pid] = updated[min(children)] if children else updated[nearest(pid)]
    for pid in sorted(missing):
        if pid not in updated:
            parent=linked.get(pid)
            updated[pid] = updated[parent] if parent in updated else updated[nearest(pid)]
    return updated, set(missing)


def route_exclusion_rgb(rgb, excluded_mask):
    """Direct opaque color on the original triangle IDs, not an offset overlay."""
    colors = np.asarray(rgb,dtype=np.uint8).copy()
    if excluded_mask is not None:
        mask = np.asarray(excluded_mask,dtype=bool)
        if mask.shape == (len(colors),):
            colors[mask] = (255,48,48)
    return colors


def painting_area_counts(eligible, assignments):
    """Count unique assigned surfaces separately from overlapping robot memberships."""
    eligible = set(eligible)
    members = [assigned_robots(assignments.get(p)) for p in eligible]
    return dict(assigned=sum(bool(r) for r in members),
                overlap=sum(len(r)>1 for r in members),
                unassigned=sum(not r for r in members),
                per_robot={robot:sum(robot in r for r in members) for robot in ROBOT_AREA_COLORS})


def painting_area_fingerprint(vertices, faces, labels, unit):
    """Never reuse surface ownership against a differently indexed mesh."""
    import hashlib
    digest = hashlib.sha256(str(unit).encode("utf-8"))
    for data, dtype in ((vertices, "<f8"), (faces, "<i8"), (labels, "<i8")):
        array = np.ascontiguousarray(data, dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()
