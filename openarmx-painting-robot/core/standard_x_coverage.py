"""Surface-area index for World X search; no collision or execution authority."""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from core.compute_backend import get_backend
from core.standard_adaptive_standoff import stroke_distance
from core.fast_paint_coverage import _triangle_samples, cone_hit_indices, route_samples


def coverage_text(percent, complete, decimals=2):
    # A single missed sample must never round up to 100%.
    return f"{100. if complete else min(float(percent),100.-10.**(-decimals)):.{decimals}f}%"


def build_index(vertices, faces, labels, allowed, assignments, strokes, profile, spacing, surface, cancel, progress):
    """Cache sampled footprint union per continuous edge (whole bore passes).
    The CAD/pose geometry is product-local and invariant under a World X shift.
    All input strokes already passed the existing sampled collision checks.
    """
    from core.standard_waypoints import progress_event
    v=np.asarray(vertices,float); f=np.asarray(faces,int); labels=np.asarray(labels,int)
    d=float(profile["standoff_mm"]); half=math.radians(float(profile["spray_cone_angle_deg"])/2)
    tangent=math.tan(half); resolution=min(5.,spacing,2*d*tangent/8)
    max_axial=d/math.cos(half)*1.15; radius=max_axial/math.cos(half)
    class CancelAdapter:
        def is_set(self):
            cancel()
            return False
    backend=get_backend()
    indexes={}
    ids_by_group=sorted(set(assignments.values()))
    for j,gid in enumerate(ids_by_group,1):
        cancel()
        gpu_before=backend.gpu_calls
        target=np.asarray(allowed,bool)&np.isin(labels,[p for p,g in assignments.items() if g==gid])
        points,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,CancelAdapter(),1_000_000,backend=backend)
        normals=cross/np.maximum(2*areas[:,None],1e-30)
        tree=cKDTree(points); hitmask=np.zeros(len(points),bool)
        indptr=[0]; chunks=[]; lookup={}
        group=[s for s in strokes if s["surface_group_id"]==gid]
        for stroke in group:
            cancel()
            actual_d=stroke_distance(stroke,profile)
            max_axial=actual_d/math.cos(half)*1.15
            radius=max_axial/math.cos(half)
            values=stroke["points"]
            internal=stroke.get("pattern","").startswith("internal_")
            units=[values] if internal else [values[i:i+2] for i in range(len(values)-1)]
            for unit in units:
                cancel()
                key=(id(unit[0]),id(unit[-1]))
                records=[dict(position_mm=p["nozzle"],direction=-p["normal"],spray_on=True,
                              stroke_id=0,group_id=0) for p in unit]
                hits=[]
                for p,axis in route_samples(records,min(resolution,spacing/2),angle_deg=2.5):
                    hit=cone_hit_indices(p,axis,points,ids,normals,tree,hitmask,tangent,
                                         max_axial,radius,surface,cancel,backend=backend)
                    hitmask[hit]=True
                    if len(hit): hits.append(hit)
                row=np.concatenate(hits).astype(np.int32,copy=False) if hits else np.empty(0,np.int32)
                hitmask[row]=False
                lookup[key]=len(indptr)-1
                chunks.append(row); indptr.append(indptr[-1]+len(row))
                if indptr[-1]>30_000_000:
                    raise ValueError("World X footprint index exceeds 30 million associations; increase waypoint spacing")
        indices=np.concatenate(chunks) if chunks else np.empty(0,np.int32)
        matrix=csr_matrix((np.ones(len(indices),np.uint8),indices,np.asarray(indptr,np.int32)),
                          shape=(len(indptr)-1,len(weights)))
        indexes[str(gid)]=dict(matrix=matrix,weights=weights,ids=ids,areas=areas,lookup=lookup)
        progress_event(progress,"coverage",f"Group {gid}: indexed {len(indptr)-1} continuous spray units over {len(weights)} surface samples · {backend.name}, GPU batches {backend.gpu_calls-gpu_before}",
                       done=j,total=len(ids_by_group))
    return indexes


def write_index(path,indexes):
    data={}
    for gid,index in indexes.items():
        matrix=index["matrix"]
        for key,value in (("indices",matrix.indices),("indptr",matrix.indptr),("weights",index["weights"])):
            data[f"g{gid}_{key}"]=value
    np.savez_compressed(path,**data)


def final_group_coverage(indexes,strokes):
    """Recompute from only retained, post-filter checked strokes."""
    results={}
    for gid,index in indexes.items():
        rows=[]
        for stroke in strokes:
            if str(stroke["surface_group_id"])!=gid: continue
            p=stroke["points"]
            units=[p] if stroke.get("pattern","").startswith("internal_") else [p[i:i+2] for i in range(len(p)-1)]
            rows.extend(index["lookup"][(id(unit[0]),id(unit[-1]))] for unit in units)
        covered=np.zeros(len(index["weights"]),bool)
        if rows: covered[index["matrix"][rows].indices]=True
        weights=index["weights"]
        total=float(weights.sum()); hit=float(weights[covered].sum())
        fractions=np.divide(np.bincount(index["ids"][covered],weights=weights[covered],minlength=len(index["areas"])),
                            index["areas"],out=np.zeros_like(index["areas"]),where=index["areas"]>0)
        results[gid]=dict(coverage_percent=100.*hit/total,all_surface_samples_covered=bool(covered.all()),
                          covered_area_mm2=hit,target_area_mm2=total,uncovered_samples=int((~covered).sum()),
                          face_fraction=np.clip(fractions,0,1),target_mask=np.bincount(index["ids"],minlength=len(index["areas"]))>0)
    return results
