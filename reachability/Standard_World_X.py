"""Robot 1 standard-waypoint World-X geometric search (not motion certification)."""
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from Fixed_X_Analysis import MARGIN_M
from Waypoint_Alternatives import AIM_TOL_M, MAX_FIXED_X_TILT_DEG
from World_X_Search import hand_reach_bound


def search_grid(lo, hi, step_mm, reference):
    lo,hi,step,reference=map(float,(lo,hi,step_mm,reference))
    step/=1000.
    if not np.isfinite([lo,hi,step,reference]).all() or lo>=hi or step<=0:
        raise ValueError("Invalid configured World X search range or resolution")
    count=int(math.floor((hi-lo)/step))+1
    if count>100000:
        raise ValueError("World X search exceeds 100,000 positions; increase configured resolution")
    grid=np.minimum(hi,lo+np.arange(count)*step)
    extra=[hi]
    if lo<=reference<=hi: extra.append(reference)
    return np.unique(np.r_[grid,extra])


def _geometry(strokes, transform, reach, tilt_deg):
    """Same conservative axial and surface-preserving tilt bounds as standard_geometry_diagnostics."""
    points=[p for s in strokes for p in s["points"]]
    rot=transform[:3,:3]; shift=transform[:3,3]
    p=np.asarray([x["nozzle"] for x in points],float)/1000. @ rot.T+shift
    surface=np.asarray([x["surface"] for x in points],float)/1000. @ rot.T+shift
    orientation=rot @ Rotation.from_quat([x["quat"] for x in points]).as_matrix()
    offset=(orientation.transpose(0,2,1)@(surface-p)[:,:,None])[:,:,0]
    distance=np.linalg.norm(offset,axis=1)
    if (not np.isfinite(offset).all() or np.any(offset[:,2]<=0)
            or np.any(np.linalg.norm(offset[:,:2],axis=1)>1e-4) or np.any(distance<.05-1e-8)):
        raise ValueError("Standard World X search requires valid generated surface offsets")
    distance=np.maximum(.05,distance)
    center,radius,axial=reach
    axis=orientation[:,:,2]
    lo=.05+axial; hi=distance+axial
    allowance=np.maximum(abs(lo),abs(hi))*2*math.sin(math.radians(tilt_deg)/2)
    return p-center-axial*axis, surface-center, axis, distance-.05, lo, hi, radius+MARGIN_M, radius+allowance+AIM_TOL_M+MARGIN_M


def _mask(xp, offsets, direction, geom):
    p,s,axis,cap,lo,hi,limit,alt_limit=map(xp.asarray,geom)
    translation=xp.asarray(offsets)[:,None,None]*xp.asarray(direction)[None,None,:]
    def distance(base,low,high):
        v=base[None,:,:]+translation
        a=xp.clip(-xp.sum(v*axis[None,:,:],axis=2),low,high)
        return xp.linalg.norm(v+a[:,:,None]*axis[None,:,:],axis=2)
    original=distance(p,0.,cap)
    alternative=distance(s,-hi,-lo)
    passed=(original<=limit)|(alternative<=alt_limit)
    # Re-evaluate near a decision boundary with the original scalar CPU check.
    borderline=(xp.abs(original-limit)<1e-9)|(xp.abs(alternative-alt_limit)<1e-9)
    return xp.where(borderline,2,passed).astype(xp.uint8)


def _scores(mask, strokes):
    raw=mask.sum(axis=1,dtype=np.int64)
    retained=np.zeros(len(mask),dtype=np.int64)
    start=0
    for stroke in strokes:
        end=start+len(stroke["points"])
        m=mask[:,start:end]
        if stroke.get("pattern","").startswith("internal_"):
            retained+=m.all(axis=1)*(end-start)
        elif end-start>=2:
            # Identical continuous-run rule to the existing geometric pruning.
            neighbors=np.zeros_like(m)
            neighbors[:,1:] |= m[:,:-1]
            neighbors[:,:-1] |= m[:,1:]
            retained+=(m&neighbors).sum(axis=1)
        start=end
    return raw,retained


def optimize_group_x(model, strokes, world_product, world_robot, settings, *,
                     tilt_deg=MAX_FIXED_X_TILT_DEG, backend, stop=lambda:None, progress=lambda _:None):
    """Exhaust configured grid, maximize geometric count, then retainable waypoints and nearest X."""
    from Standard_Workspace import standard_geometry_diagnostics
    if not np.isfinite(tilt_deg) or not 0<=tilt_deg<=MAX_FIXED_X_TILT_DEG:
        raise ValueError("Invalid standard geometry tilt limit")
    product=np.asarray(world_product,float)
    inverse=np.linalg.inv(np.asarray(world_robot,float))
    transform=inverse@product
    reference=float(product[0,3])
    direction=inverse[:3,:3]@np.array([1.,0.,0.])
    reach=hand_reach_bound(model)
    grid=search_grid(settings["workspace_x_min_m"],settings["workspace_x_max_m"],
                     settings["workspace_x_resolution_mm"],reference)
    grouped={}
    for stroke in strokes:
        grouped.setdefault(int(stroke["surface_group_id"]),[]).append(stroke)
    total=sum(len(s["points"]) for s in strokes)
    if len(grid)*total>200_000_000:
        raise ValueError("World X search exceeds 200 million waypoint comparisons; increase configured resolution")
    results={}
    for gid,group in sorted(grouped.items()):
        stop()
        points=[p for s in group for p in s["points"]]
        geom=_geometry(group,transform,reach,tilt_deg)
        batch=max(1,min(128,1_000_000//len(points)))
        best=None
        before=backend.gpu_calls
        for start in range(0,len(grid),batch):
            stop()
            xs=grid[start:start+batch]
            offsets=xs-reference
            mask=backend.run("standard World X geometry",lambda:_mask(np,offsets,direction,geom),
                lambda cp:_mask(cp,offsets,direction,geom),size=len(xs)*len(points),
                check=lambda m:m.shape==(len(xs),len(points)) and np.isin(m,[0,1,2]).all())
            for row,col in np.argwhere(mask==2):
                shifted=transform.copy(); shifted[:3,3]+=offsets[row]*direction
                d=standard_geometry_diagnostics(points[col],shifted,reach,tilt_deg)
                mask[row,col]=int(d is None or not d["outside"])
            raw,retained=_scores(mask.astype(bool),group)
            # Prefer geometrically nonexcluded points, then retainable continuous
            # strokes, then the nearest configured position (lower X breaks ties).
            for x,r,k in zip(xs,raw,retained):
                key=(int(r),int(k),-abs(float(x)-reference),-float(x))
                if best is None or key>best[0]:
                    best=(key,float(x))
        _,x=best
        shifted=product.copy(); shifted[0,3]=x
        exact=inverse@shifted
        # Original scalar geometry proof is authoritative for the chosen X.
        mask=[]
        for point in points:
            stop()
            d=standard_geometry_diagnostics(point,exact,reach,tilt_deg)
            mask.append(d is None or not d["outside"])
        raw,retained=_scores(np.asarray([mask],bool),group)
        if (int(raw[0]),int(retained[0]))!=best[0][:2]:
            raise RuntimeError("World X numerical score disagrees with original geometry validation")
        info=dict(world_x_m=x,total=len(points),geometric_count=int(raw[0]),
                  retained_count=int(retained[0]),percent=100.*int(raw[0])/len(points),
                  retained_percent=100.*int(retained[0])/len(points),tested_positions=len(grid),
                  gpu_batches=backend.gpu_calls-before)
        results[str(gid)]=info
        progress("STANDARD_PROGRESS_JSON="+json.dumps(dict(stage="world_x",done=len(results),total=len(grouped),
            remaining_s=None,message=f"Group {gid}: World X {x:.4f} m · {info['percent']:.2f}% geometric · "
            f"{info['retained_percent']:.2f}% retained continuous samples · {len(grid)} positions · GPU batches {info['gpu_batches']}")))
    return results
