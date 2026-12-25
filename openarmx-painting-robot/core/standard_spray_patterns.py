"""Geometry-only pattern selection and circular contours in product-local mm."""
import math
from collections import defaultdict
import numpy as np

METHOD_LABELS = {"contour": "Contour", "circular": "Circular", "auto": "Automatic", "internal_circular": "Internal circular", "internal_helical": "Internal helical", "side_surface": "Side surface (vertical)"}


def _basis(normal):
    u=np.eye(3)[np.argmin(abs(normal))]
    u=u-normal*np.dot(u,normal)
    u/=np.linalg.norm(u)
    return np.column_stack((u,np.cross(normal,u)))


def _fit_circle(points):
    """Least-squares circle fit with scale-independent rank and residual checks."""
    points=np.asarray(points,float)
    origin=points.mean(axis=0)
    delta=points-origin
    scale=float(np.max(np.linalg.norm(delta,axis=1)))
    if scale<1e-8 or len(points)<6:
        return None
    p=delta/scale
    a=np.column_stack((2*p,np.ones(len(p))))
    x,_,rank,singular=np.linalg.lstsq(a,np.sum(p*p,axis=1),rcond=None)
    if rank<3 or singular[-1]<singular[0]*1e-3:
        return None
    center=origin+scale*x[:2]
    radii=np.linalg.norm(points-center,axis=1)
    radius=float(radii.mean())
    if radius<1e-8 or np.max(abs(radii-radius))>max(.05,.005*radius):
        return None
    return center,radius


def _boundary_loops(faces):
    edges=np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True)
    adjacent=defaultdict(list)
    for a,b in unique[counts==1]:
        adjacent[int(a)].append(int(b)); adjacent[int(b)].append(int(a))
    seen=set()
    for first in sorted(adjacent):
        if first in seen:
            continue
        component=[]; stack=[first]; seen.add(first)
        while stack:
            p=stack.pop(); component.append(p)
            for q in adjacent[p]:
                if q not in seen:
                    stack.append(q); seen.add(q)
        if len(component)>=6 and all(len(adjacent[p])==2 for p in component):
            # Follow actual edges, rather than DFS order, for hole polygon tests.
            loop=[first]; previous=None; current=first
            while True:
                nxt=next(q for q in adjacent[current] if q!=previous)
                if nxt==first: break
                loop.append(nxt); previous,current=current,nxt
            if len(loop)==len(component):
                yield np.asarray(loop,int)


def _radial_bounds(tri):
    """Exact minimum and maximum distance from the origin to each 2-D triangle."""
    maximum=np.linalg.norm(tri,axis=2).max(axis=1)
    a=tri; b=np.roll(tri,-1,axis=1); e=b-a
    t=np.clip(-np.sum(a*e,axis=2)/np.maximum(np.sum(e*e,axis=2),1e-30),0,1)
    minimum=np.linalg.norm(a+t[:,:,None]*e,axis=2).min(axis=1)
    signs=e[:,:,0]*(-a[:,:,1])-e[:,:,1]*(-a[:,:,0])
    inside=(signs>=0).all(axis=1)|(signs<=0).all(axis=1)
    minimum[inside]=0.
    return minimum,maximum


def circular_pattern(vertices, faces, ids, cross, norms, fit_ids=None):
    """Recognize planar circular boundary or cylindrical surface; never guess a hole."""
    # Identify the parent CAD surface even if only part is paintable. The
    # actual contour is always clipped to the eligible triangle IDs.
    shape=ids if fit_ids is None else fit_ids
    points=vertices[np.unique(faces[shape])]
    normals=cross[shape]/norms[shape,None]
    weights=norms[shape]/norms[shape].sum()
    mean=np.sum(normals*weights[:,None],axis=0)
    spread=np.linalg.norm(mean)
    if spread>.98:
        normal=mean/spread
        if np.min(normals@normal)<.95:
            return None
        basis=_basis(normal)
        origin=points.mean(axis=0)
        diameter=float(np.linalg.norm(np.ptp(points,axis=0)))
        if np.max(abs((points-origin)@normal))>max(.05,.002*diameter):
            return None
        # Use the largest verified circular boundary. Bolt holes cannot become
        # the center because the whole patch must lie inside the fitted rim.
        projected=(vertices-origin)@basis
        loops=list(_boundary_loops(faces[shape]))
        fits=[]
        for loop in loops:
            fit=_fit_circle(projected[loop])
            if fit is not None:
                fits.append((*fit,loop))
        if not fits:
            return None
        center,radius,outer=max(fits,key=lambda f:f[1])
        if np.max(np.linalg.norm((points-origin)@basis-center,axis=1))>radius+max(.05,.005*radius):
            return None
        planar=projected[faces[ids]]-center
        lo,hi=_radial_bounds(planar)
        # Only bridge true inner boundaries of the parent CAD face, never
        # gaps produced by excluded triangles or a nonplanar fit.
        holes=[]
        plane_tol=max(np.linalg.norm(np.ptp(vertices,axis=0))*1e-9,1e-7)
        if np.max(abs((points-origin)@normal))<=plane_tol:
            for loop in loops:
                if loop is outer: continue
                polygon=projected[loop]-center
                if np.linalg.norm(polygon,axis=1).max()<radius-plane_tol:
                    holes.append(polygon)
        return dict(kind="planar_circle",triangles=planar,lo=lo,hi=hi,
                    holes=holes,plane_origin=origin+basis@center,basis=basis,normal=normal)
    # A true cylindrical wall has an axis orthogonal to its surface normals.
    eig,axes=np.linalg.eigh((normals*weights[:,None]).T@normals)
    if eig[0]>.002 or eig[1]<.04:
        return None
    axis=axes[:,0]
    # Eigenvectors have arbitrary sign; use a stable axis for a consistent
    # angular direction and axial pass order on this external cylinder.
    if axis[np.argmax(abs(axis))]<0:
        axis=-axis
    origin=points.mean(axis=0)
    basis=_basis(axis)
    fit=_fit_circle((points-origin)@basis)
    if fit is None:
        return None
    center,_=fit
    return dict(kind="cylindrical_circle",direction=axis,
                plane_origin=origin+basis@center,basis=basis,normal=axis)


def orient_circle_chain(chain, pattern, reference, tol):
    """Consistent positive winding; choose the nearest existing closed seam.

    Work before waypoint sampling/clearance validation, not on an already
    certified joint trajectory. Open arcs keep both endpoints and never join
    across excluded or missing geometry.
    """
    center=np.asarray(pattern["plane_origin"])
    axis=np.asarray(pattern["normal"])
    starts=np.asarray([a for a,_,_ in chain])
    ends=np.asarray([b for _,b,_ in chain])
    winding=float(np.sum(np.cross(starts-center,ends-center)@axis))
    if winding<0.:
        chain=[(b,a,k) for a,b,k in reversed(chain)]
        starts=np.asarray([a for a,_,_ in chain])
    if np.linalg.norm(chain[0][0]-chain[-1][1])<=tol:
        if reference is None:
            # Start on a reproducible radial ray, independent of face order.
            radial=(starts-center)@pattern["basis"]
            radius=float(np.max(np.linalg.norm(radial,axis=1)))
            reference=center+radius*pattern["basis"][:,0]
        seam=int(np.argmin(np.linalg.norm(starts-reference,axis=1)))
        chain=chain[seam:]+chain[:seam]
    return chain


def circular_segment_step(radius,spacing):
    """Chord sagitta <=0.05 mm, additionally respect user waypoint spacing."""
    return min(spacing, math.sqrt(max(8*radius*.05,1e-12)), math.pi*radius/6)


def circular_segments(pattern,triangles,ids,radius,spacing,tol,cancel):
    """Exact circle/triangle arc clipping, then on-triangle chord approximation.

    Real chords stay on their triangle. Verified inner holes may be crossed
    in the parent plane; excluded faces and disconnected patches remain gaps.
    """
    result=[]
    step=circular_segment_step(radius,spacing)/2
    full=2*math.pi
    for local in np.flatnonzero((pattern["lo"]<=radius+tol)&(pattern["hi"]>=radius-tol)):
        cancel()
        tri=pattern["triangles"][local]
        face=int(ids[local])
        angles=[0.,full]
        for a,b in zip(tri,np.roll(tri,-1,axis=0)):
            e=b-a
            aa=float(e@e); bb=float(2*a@e); cc=float(a@a-radius*radius)
            disc=bb*bb-4*aa*cc
            if aa<=1e-30 or disc<0:
                continue
            root=math.sqrt(disc)
            for t in ((-bb-root)/(2*aa),(-bb+root)/(2*aa)):
                if 0<=t<=1:
                    p=a+t*e
                    angles.append(math.atan2(p[1],p[0])%full)
        # Barycentric mapping works for a slightly nonplanar triangulated patch
        # and keeps all emitted 3-D segment endpoints on the original mesh.
        inv=np.linalg.inv((tri[1:]-tri[0]).T)
        angles=sorted(angles)
        for a,b in zip(angles,angles[1:]):
            if b-a<1e-12:
                continue
            mid=(a+b)/2
            weights=inv@(radius*np.array([math.cos(mid),math.sin(mid)])-tri[0])
            if min(weights[0],weights[1],1-weights.sum()) < -1e-10:
                continue
            n=max(1,int(math.ceil((b-a)*radius/step)))
            if len(result)+n>200000:
                raise ValueError("Circular contour tessellation budget exceeded")
            theta=np.linspace(a,b,n+1)
            xy=radius*np.column_stack((np.cos(theta),np.sin(theta)))
            bary=(xy-tri[0])@inv.T
            p=triangles[face,0]+bary@(triangles[face,1:]-triangles[face,0])
            result.extend((x,y,face) for x,y in zip(p,p[1:]))
    # Add circle arcs across verified inner voids. They have no surface
    # triangle and are explicitly marked -1, never as a hole-insertion route.
    for polygon in pattern.get("holes",()):
        cancel()
        angles=[0.,full]
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            e=b-a; aa=float(e@e); bb=float(2*a@e); cc=float(a@a-radius*radius)
            disc=bb*bb-4*aa*cc
            if aa<=1e-30 or disc<0: continue
            root=math.sqrt(disc)
            for t in ((-bb-root)/(2*aa),(-bb+root)/(2*aa)):
                if 0<=t<=1:
                    p=a+t*e; angles.append(math.atan2(p[1],p[0])%full)
        angles=sorted(angles)
        for a,b in zip(angles,angles[1:]):
            if b-a<1e-12: continue
            mid=(a+b)/2; x,y=radius*np.array([math.cos(mid),math.sin(mid)])
            # Ray-crossing point-in-polygon on the ordered inner boundary.
            u=polygon; w=np.roll(u,-1,axis=0)
            crosses=(u[:,1]>y)!=(w[:,1]>y)
            if not np.any(crosses): continue
            u,w=u[crosses],w[crosses]
            if np.count_nonzero(x < u[:,0]+(w[:,0]-u[:,0])*(y-u[:,1])/(w[:,1]-u[:,1]))%2==0:
                continue
            n=max(1,int(math.ceil((b-a)*radius/step)))
            if len(result)+n>200000: raise ValueError("Circular contour tessellation budget exceeded")
            theta=np.linspace(a,b,n+1)
            xy=radius*np.column_stack((np.cos(theta),np.sin(theta)))
            p=pattern["plane_origin"]+xy@pattern["basis"].T
            result.extend((x,y,-1) for x,y in zip(p,p[1:]))
    return result


def circular_pass_levels(lo, hi, footprint, pitch):
    """Use the footprint at edges and configured overlap between passes."""
    width=hi-lo
    margin=.475*footprint  # small edge reserve for sampled coverage
    if width<=2*margin:
        return np.array([(lo+hi)/2])
    intervals=max(1,int(math.ceil((width-2*margin)/pitch)))
    return np.linspace(lo+margin,hi-margin,intervals+1)
