"""Production-oriented geometry suggestions; never grant reachability or paint approval."""
from collections import Counter
import numpy as np
from core.standard_spray_patterns import circular_pattern
from core.internal_bore import detect_bore

# Stable colors shared by the viewer and summary, independent of patch id.
TYPES={"hole":("Hole / bore", "#F59E42"), "circle":("Circle / round surface", "#3B9CFF"),
       "side_surface":("Vertical side surface", "#2AC5A0"), "surface":("Automatic surface", "#B59AF5"),
       "review":("Needs review", "#F4D35E"), "invalid":("Invalid geometry", "#E65C63")}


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


def classify_painting_geometry(vertices_mm,faces,labels,patches,world_vertical=(0.,0.,1.)):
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
    return dict(patches=records,counts=dict(Counter(r['type'] for r in records)),world_vertical_local=vertical.tolist(),
                scope='GEOMETRY_SUGGESTIONS_ONLY')


def recommended_methods(catalogue,world_vertical):
    """Re-evaluate orientation-dependent suggestions using the current pose."""
    vertical=_vertical(world_vertical);result={}
    for r in catalogue.get('patches',[]):
        method=r.get('recommended_method')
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
