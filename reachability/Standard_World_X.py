"""Robot 1 standard-waypoint World-X geometric search (not motion certification)."""
import json
import math
import time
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
    low=math.ceil((lo-reference)/step); high=math.floor((hi-reference)/step)
    grid=reference+np.arange(low,high+1)*step
    grid=grid[(grid>=lo)&(grid<=hi)]
    grid=np.unique(np.r_[grid,lo,hi])
    return grid[np.lexsort((grid,np.abs(grid-reference)))]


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


def load_coverage_index(path):
    from scipy.sparse import csr_matrix
    result={}
    with np.load(path,allow_pickle=False) as data:
        for key in data.files:
            if not key.endswith("_weights"): continue
            prefix=key[:-8]; gid=prefix[1:]
            weights=data[key]; indices=data[prefix+"_indices"]; indptr=data[prefix+"_indptr"]
            matrix=csr_matrix((np.ones(len(indices),np.uint8),indices,indptr),
                              shape=(len(indptr)-1,len(weights)))
            if not len(weights) or not np.all(np.isfinite(weights)&(weights>0)):
                raise ValueError("Invalid surface area weights")
            result[gid]=(matrix,weights)
    return result


def active_units(mask, strokes):
    parts=[]; start=0
    for stroke in strokes:
        end=start+len(stroke["points"]); m=mask[:,start:end]
        if stroke.get("pattern","").startswith("internal_"):
            parts.append(m.all(axis=1)[:,None] & (end-start>=2))
        else:
            parts.append(m[:,:-1]&m[:,1:])
        start=end
    return np.concatenate(parts,axis=1) if parts else np.empty((len(mask),0),bool)


def coverage_scores(mask, strokes, index, cache, union=None, stop=lambda:None):
    matrix,weights=index
    active=active_units(mask,strokes)
    if active.shape[1]!=matrix.shape[0]:
        raise ValueError("Coverage index does not match generated strokes")
    keys=[np.packbits(row).tobytes() for row in active]
    pending={}
    for key,row in zip(keys,active):
        if key not in cache and key not in pending:
            pending[key]=row
    # Preserve deduplication and the exact original CPU sum order. Only
    # sufficiently large, distinct union batches go to the GPU.
    if union is None or union.backend.cp is None:
        for key,row in pending.items():
            covered=np.zeros(len(weights),bool)
            if row.any(): covered[matrix[row].indices]=True
            cache[key]=(float(weights[covered].sum()),bool(covered.all()))
    else:
        batch=max(1,min(64,1_000_000//max(1,len(weights),matrix.shape[0])))
        items=list(pending.items())
        for start in range(0,len(items),batch):
            stop()
            chunk=items[start:start+batch]
            masks=union.covered(np.asarray([row for _,row in chunk],bool))
            for (key,_),covered in zip(chunk,masks):
                cache[key]=(float(weights[covered].sum()),bool(covered.all()))
    return [cache[key] for key in keys]


def optimize_group_x(model, strokes, world_product, world_robot, settings, *,
                     tilt_deg=MAX_FIXED_X_TILT_DEG, backend, stop=lambda:None, progress=lambda _:None, coverage_index=None):
    """Search around current X; prioritize union of sampled selected surface area."""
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
        index=coverage_index[str(gid)] if coverage_index is not None else None
        cache={}
        from Compute_Backend import CoverageUnion
        union=CoverageUnion(index[0],backend) if index is not None else None
        tested=0
        trace=[]
        last_report=-float("inf")
        area_total=float(index[1].sum()) if index is not None else None
        if index is not None:
            ceiling_area,ceiling_full=coverage_scores(np.ones((1,len(points)),bool),group,index,cache)[0]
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
            area_scores=coverage_scores(mask.astype(bool),group,index,cache,union,stop) if index is not None else None
            tested+=len(xs)
            for j,(x,r,k) in enumerate(zip(xs,raw,retained)):
                key=(int(r),int(k),-abs(float(x)-reference),-float(x))
                if index is not None:
                    area,complete=area_scores[j]
                    key=(bool(complete),area,int(r),int(k),-abs(float(x)-reference),-float(x))
                    # Among complete area candidates prefer the nearest X.
                    if complete:
                        key=(True,area,-abs(float(x)-reference),-float(x),int(r),int(k))
                trace.append([float(x),100.*area/area_total if index is not None else None,
                              100.*int(r)/len(points),100.*int(k)/len(points),
                              bool(complete) if index is not None else None])
                if best is None or key>best[0]:
                    best=(key,float(x))
            # Retain the complete curve even after finding 100%. In particular,
            # a later post-filter coverage reduction must not hide untested Xs.
            now=time.monotonic()
            if now-last_report>=.5 or tested==len(grid):
                last_report=now
                progress("STANDARD_PROGRESS_JSON="+json.dumps(dict(stage="world_x",done=tested,total=len(grid),
                    remaining_s=None,message=f"Group {gid}: checked {tested}/{len(grid)} X positions "
                    f"({float(grid.min()):.4f} to {float(grid.max()):.4f} m)")))
        trace.sort(key=lambda row:row[0])
        if tested!=len(grid) or not np.array_equal(np.array([row[0] for row in trace]),np.sort(grid)):
            raise RuntimeError("Incomplete World X grid evaluation; refusing to recommend a position")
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
        if index is None:
            if (int(raw[0]),int(retained[0]))!=best[0][:2]:
                raise RuntimeError("World X numerical score disagrees with original geometry validation")
        else:
            area,complete=coverage_scores(np.asarray([mask],bool),group,index,{})[0]
            if (complete,area)!=best[0][:2]:
                raise RuntimeError("World X area score disagrees with original geometry validation")
        info=dict(world_x_m=x,total=len(points),geometric_count=int(raw[0]),
                  retained_count=int(retained[0]),percent=100.*int(raw[0])/len(points),
                  retained_percent=100.*int(retained[0])/len(points),tested_positions=tested,
                  gpu_batches=backend.gpu_calls-before,search_complete=True,grid_positions=len(grid),
                  search_min_x_m=float(grid.min()),search_max_x_m=float(grid.max()),
                  search_step_mm=float(settings["workspace_x_resolution_mm"]),reference_x_m=reference,
                  coverage_curve=trace)
        if index is not None:
            info.update(coverage_percent=100.*area/float(index[1].sum()),all_surface_samples_covered=complete,
                        covered_area_mm2=area,target_area_mm2=area_total,
                        search_best_coverage_percent=100.*area/area_total,search_best_complete=complete,
                        generated_surface_ceiling_percent=100.*ceiling_area/area_total,
                        generated_surface_ceiling_complete=ceiling_full)
        results[str(gid)]=info
        progress("STANDARD_PROGRESS_JSON="+json.dumps(dict(stage="world_x",done=len(results),total=len(grouped),
            remaining_s=None,message=f"Group {gid}: World X {x:.4f} m · {info['percent']:.2f}% waypoint geometry · "+(f"{100. if complete else min(99.99,info['coverage_percent']):.2f}% selected surface coverage · " if index is not None else "")+
            f"{info['retained_percent']:.2f}% retained continuous samples · {tested}/{len(grid)} positions (complete grid) · GPU batches {info['gpu_batches']}")))
    return results



def verify_coverage_trace(info, settings, reference):
    """Check the child supplied an actual score for every configured grid point."""
    grid=np.sort(search_grid(settings["workspace_x_min_m"],settings["workspace_x_max_m"],
                             settings["workspace_x_resolution_mm"],reference))
    rows=info["coverage_curve"]
    if (info.get("search_complete") is not True or info.get("grid_positions")!=len(grid)
            or info.get("tested_positions")!=len(grid) or len(rows)!=len(grid)
            or any(len(row)!=5 for row in rows)):
        raise ValueError("Incomplete World X coverage graph")
    if not np.array_equal(np.asarray([row[0] for row in rows],float),grid):
        raise ValueError("World X coverage graph does not match the configured grid")
    values=np.asarray([row[1:4] for row in rows],float)
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>100.000000001):
        raise ValueError("Invalid World X coverage graph scores")
    if any(type(row[4]) is not bool for row in rows):
        raise ValueError("Missing per-position surface completion flag")
    if (info["search_min_x_m"]!=grid[0] or info["search_max_x_m"]!=grid[-1]
            or info["reference_x_m"]!=reference or info["search_step_mm"]!=settings["workspace_x_resolution_mm"]):
        raise ValueError("Inconsistent World X coverage graph settings")
    best=max(rows,key=lambda row:(row[4],row[1],
        -abs(row[0]-reference) if row[4] else row[2],
        -row[0] if row[4] else row[3],
        row[2] if row[4] else -abs(row[0]-reference),
        row[3] if row[4] else -row[0]))
    if (best[0]!=info["world_x_m"] or best[1]!=info["search_best_coverage_percent"]
            or best[4]!=info["search_best_complete"]):
        raise ValueError("World X recommendation is not the best recorded grid score")
