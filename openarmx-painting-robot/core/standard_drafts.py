"""Sparse standard-route review records with private checked geometry guides.

The guide is not an executable record until Finish Spray. Never bridge groups,
resurrect deleted controls, or substitute a stale guide for changed geometry.
"""
from itertools import groupby
import math
import numpy as np


def control_indices(points,spacing,footprint=None):
    """Geometry-aware simplification: straight runs become a few editable knots."""
    n=len(points)
    if n<3: return list(range(n))
    p=np.array([x["nozzle"] for x in points])
    normals=np.array([x["normal"] for x in points])
    surface=np.array([x["surface"] for x in points])
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    limit=max(20.,6*spacing,float(footprint or 0.))
    tolerance=min(1.,spacing*.2)
    keep={0,n-1}; stack=[(0,n-1)]
    while stack:
        a,b=stack.pop()
        if b-a<2: continue
        length=distance[b]-distance[a]
        fraction=(distance[a+1:b]-distance[a])/max(length,1e-20)
        t=fraction[:,None]
        error=np.maximum(np.linalg.norm(p[a+1:b]-(p[a]*(1-t)+p[b]*t),axis=1),
                         np.linalg.norm(surface[a+1:b]-(surface[a]*(1-t)+surface[b]*t),axis=1))
        direction=normals[a]*(1-t)+normals[b]*t
        direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-20)
        angle=np.arccos(np.clip(np.sum(direction*normals[a+1:b],axis=1),-1,1))
        score=np.maximum(error/max(tolerance,1e-9),angle/math.radians(5))
        if score.max()>1:
            split=a+1+int(np.argmax(score))
        elif length>limit:
            segments=math.ceil(length/limit)
            split=a+1+int(np.argmin(abs(fraction-(segments//2)/segments)))
        else:
            continue
        keep.add(split); stack.extend(((a,split),(split,b)))
    return sorted(keep)


def draft_route_records(strokes,mm_per_unit,actor_transform,speed,spacing):
    """Keep only control records in the visible route, with a private guide."""
    from core.standard_waypoints import route_records
    # A static witness is advisory. Restore the original nominal CAD pose
    # before the unchanged full analyser searches its permitted alternatives.
    # Never use an already corrected pose as the new correction reference.
    strokes=[dict(stroke,points=stroke["_analysis_nominal_points"],
                  control_indices=stroke["_analysis_nominal_control_indices"])
             if "_analysis_nominal_points" in stroke else stroke for stroke in strokes]
    dense=route_records(strokes,mm_per_unit,actor_transform,speed)
    drafts=[]
    for stroke,(_,group) in zip(strokes,groupby(dense,key=lambda r:r["stroke_id"])):
        guide=list(group)
        indexes=stroke.get("control_indices")
        if indexes is None:
            indexes=control_indices(stroke["points"],spacing)
        controls=set(indexes)
        for i,r in enumerate(guide):
            r["_is_control_point"]=i in controls
        for j,i in enumerate(indexes):
            r={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in guide[i].items()}
            r["_standard_draft_index"]=i
            r["_standard_draft_count"]=len(indexes)
            r["_standard_draft_spacing_mm"]=float(spacing)
            r["_standard_draft_mm_per_unit"]=float(mm_per_unit)
            if j==0:
                r["_standard_guide"]=guide
                r["_standard_control_indices"]=tuple(indexes)
            drafts.append(r)
    return drafts


def has_standard_drafts(records):
    return any("_standard_draft_index" in r for r in records)


def expand_standard_drafts(records,mm_per_unit,actor_transform,spacing):
    """Materialize accepted guides atomically; unrelated records stay untouched."""
    result=[]
    matrix=np.asarray(actor_transform,float)
    rmat,shift=matrix[:3,:3],matrix[:3,3]
    for _,group in groupby(records,key=lambda r:(r.get("group_id",int(r["stroke_id"])+1),r["stroke_id"])):
        rows=list(group)
        if not has_standard_drafts(rows):
            result.extend(rows); continue
        first=rows[0]
        guide=first.get("_standard_guide")
        indexes=first.get("_standard_control_indices")
        if (guide is None or indexes is None or len(rows)!=len(indexes)
                or [r.get("_standard_draft_index") for r in rows]!=list(indexes)):
            raise ValueError("A standard draft control was deleted or reordered. Remove and regenerate that standard group before Finish Spray.")
        if not math.isclose(float(first["_standard_draft_spacing_mm"]),float(spacing),abs_tol=1e-8,rel_tol=0):
            raise ValueError("Waypoint spacing changed. Remove and regenerate the standard groups before Finish Spray.")
        if not math.isclose(float(first["_standard_draft_mm_per_unit"]),float(mm_per_unit),abs_tol=1e-9,rel_tol=0):
            raise ValueError("CAD units changed. Remove and regenerate the standard groups before Finish Spray.")
        for key in ("nozzle_point_product","surface_point_product","surface_normal_product","spray_direction_product","quaternion_product_xyzw"):
            if not np.allclose([row[key] for row in rows],[guide[i][key] for i in indexes],rtol=0,atol=1e-8):
                raise ValueError("A standard draft control was edited. Regenerate that group before Finish Spray; final waypoint editing is available after Finish.")
        # Apply current group IDs, ordering, repeat and relative timing metadata.
        # Transform local guides with the current product actor, not a stale pose.
        t0=float(first["timestamp"])-float(guide[0]["timestamp"])
        p0=float(first["t_product_s"])-float(guide[0]["t_product_s"])
        transformed={}
        for key in ("nozzle_point","surface_point","surface_normal","spray_direction"):
            values=np.asarray([r[key+"_product"] for r in guide],dtype=float)@rmat.T
            if key in ("nozzle_point","surface_point"):
                values+=shift
            transformed[key+"_world"]=values
        for i,original in enumerate(guide):
            record=dict(original)
            for key in ("stroke_id","group_id","_repeat_count","_draw_order"):
                if key in first: record[key]=first[key]
            for key,values in transformed.items():
                record[key]=values[i].copy()
            record["timestamp"]+=t0; record["t_product_s"]+=p0
            result.append(record)
    return result
