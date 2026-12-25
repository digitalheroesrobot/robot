"""Local shared-edge spray-pose proposals for the standard coverage repair.

All dimensions are product-local mm. Proposals retain a real selected target,
the nominal axial distance and the configured tilt cap. They are not coverage
or collision certificates; the caller certifies the entire sampled stroke.
"""
from collections import defaultdict
import math

import numpy as np
from scipy.spatial.transform import Rotation


class BoundarySearch:
    def __init__(self, vertices, faces, labels, target, normals, excluded_patches=(), *, neighbor_target=None, primary_excluded=(), cancel=lambda:None):
        self.v=np.asarray(vertices,float)
        self.f=np.asarray(faces,int)
        self.labels=np.asarray(labels,int)
        self.target=np.asarray(target,bool)
        self.normals=np.asarray(normals,float)
        excluded=set(excluded_patches)
        primary_excluded=set(primary_excluded)
        neighbor_target=self.target if neighbor_target is None else np.asarray(neighbor_target,bool)
        edges=defaultdict(list)
        # Count the complete mesh, not just the selected faces. Non-manifold
        # edges do not establish an unambiguous pair of paintable surfaces.
        for i,(a,b,c) in enumerate(self.f):
            if i%2048==0: cancel()
            for x,y in ((a,b),(b,c),(c,a)):
                edges[(int(min(x,y)),int(max(x,y)))].append(i)
        self.by_patch=defaultdict(list)
        for index,((a,b),cells) in enumerate(edges.items()):
            if index%2048==0: cancel()
            if len(cells)!=2 or not all(neighbor_target[c] for c in cells):
                continue
            i,j=cells
            p,q=int(self.labels[i]),int(self.labels[j])
            if p==q or p in excluded or q in excluded:
                continue
            edge=self.v[b]-self.v[a]
            length=float(np.linalg.norm(edge))
            if length<=1e-8 or any(np.linalg.norm(self.normals[c])<.99 for c in cells):
                continue
            # Smooth/coplanar CAD seams are handled by standard repair; only
            # genuine changes in orientation need a corner search.
            cosine=float(self.normals[i]@self.normals[j])
            if cosine>math.cos(math.radians(5)) or cosine<-.999:
                continue
            for primary,other in ((i,j),(j,i)):
                if not self.target[primary] or int(self.labels[primary]) in primary_excluded:
                    continue
                self.by_patch[int(self.labels[primary])].append(
                    (self.v[a],edge/length,length,primary,other))
        # Cache vector arrays for the seed-distance broad phase.
        self.arrays={}
        for patch,items in self.by_patch.items():
            self.arrays[patch]=(np.asarray([e[0] for e in items]),
                                np.asarray([e[1] for e in items]),
                                np.asarray([e[2] for e in items]))

    def seed_queues(self, points, patches, uncovered, radius, cancel, expired):
        """Assign uncovered samples to their nearest shared border in batches."""
        buckets=defaultdict(list)
        for patch in sorted(self.arrays):
            origins,axes,lengths=self.arrays[patch]
            candidates=np.flatnonzero(uncovered&(patches==patch))
            # Bound the temporary sample-by-segment distance arrays.
            batch=max(1,min(128,65536//len(origins)))
            for begin in range(0,len(candidates),batch):
                cancel()
                if expired(): return [(k,np.asarray(v,int)) for k,v in sorted(buckets.items())]
                ids=candidates[begin:begin+batch]
                delta=points[ids,None,:]-origins[None,:,:]
                along=np.clip(np.einsum("ijk,jk->ij",delta,axes),0.,lengths)
                distance=np.linalg.norm(delta-along[:,:,None]*axes,axis=2)
                nearest=np.argmin(distance,axis=1)
                for row,edge in enumerate(nearest):
                    if distance[row,edge]<=radius:
                        neighbor=int(self.labels[self.by_patch[patch][edge][4]])
                        buckets[(int(patch),neighbor)].append(int(ids[row]))
        return [(k,np.asarray(v,int)) for k,v in sorted(buckets.items())]

    def nearby(self, seed, patch, radius, neighbor_patch=None):
        if patch not in self.arrays:
            return []
        origins,axes,lengths=self.arrays[patch]
        offsets=np.clip(np.einsum("ij,ij->i",seed-origins,axes),0.,lengths)
        distances=np.linalg.norm(seed-origins-offsets[:,None]*axes,axis=1)
        candidates=np.flatnonzero(distances<=radius)
        if neighbor_patch is not None:
            candidates=[i for i in candidates if self.labels[self.by_patch[patch][i][4]]==neighbor_patch]
        return [(self.by_patch[patch][i],float(offsets[i])) for i in
                sorted(candidates,key=lambda i:(distances[i],-lengths[i],i))[:2]]

    def proposals(self, seed, patch, surface, clearance, d, spacing, pitch,
                  footprint, tilt_deg, cancel, expired, *, neighbor_patch=None):
        from core.standard_waypoints import _axis
        if not hasattr(surface,"closest_point") or not hasattr(surface,"first_hit"):
            return
        step=min(spacing,2.)
        minimum_length=min(5.,pitch*.25)
        for (origin,tangent,length,cell,other),center in self.nearby(seed,patch,footprint,neighbor_patch):
            neighbor=int(self.labels[other])
            n0,n1=self.normals[cell],self.normals[other]
            inward=self.v[self.f[cell]].mean(axis=0)-origin
            inward-=tangent*(inward@tangent)
            inward-=n0*(inward@n0)
            if np.linalg.norm(inward)<1e-8:
                continue
            inward/=np.linalg.norm(inward)
            desired_span=max(5.,min(25.,pitch*.75))
            # Tessellated curved borders can consist of sub-mm edges.
            # Extend a short local tangent and project to the actual primary
            # patch, never extrapolate an unverified surface target.
            span=min(length,desired_span) if length>=minimum_length else desired_span
            start=float(np.clip(center-span/2,0.,length-span)) if span<=length else center-span/2
            path=origin+np.linspace(start,start+span,max(2,int(math.ceil(span/step))+1))[:,None]*tangent
            # Move the aim point inward as well as varying orientation.
            # This allows a valid cone to cover the boundary from an adjacent
            # position, rather than forcing an infeasible exact edge target.
            seed_offset=max(0.,float((seed-origin)@inward))
            offsets=list(dict.fromkeys((0.,min(footprint,seed_offset),footprint*.25,
                                footprint*.5,footprint*.75,footprint,
                                footprint*.125,footprint*.375,footprint*.625,footprint*.875)))
            corner_angle=math.degrees(math.acos(float(np.clip(n0@n1,-1,1))))
            angles=list(dict.fromkeys((min(tilt_deg,corner_angle/2),
                0.,min(tilt_deg,corner_angle/4),min(tilt_deg,corner_angle),
                -min(tilt_deg,corner_angle/2))))
            # The offset-zero bisector is often useful for a convex edge.
            # For a concavity, offset/inward perpendicular candidates can
            # pass where a bisector would violate adjacent clearance.
            for offset in offsets:
                for angle in angles:
                    cancel()
                    if expired(): return
                    knots=[]; previous=None
                    for query in path+offset*inward:
                        cancel()
                        if expired(): return
                        along=float((query-origin)@tangent)
                        if offset<=1e-10 and -1e-8<=along<=length+1e-8:
                            p,face=query,cell
                        else:
                            project=getattr(clearance,"closest_point_on_patch",None)
                            p,face,error=(project(query,patch) if project is not None
                                          else surface.closest_point(query))
                            if (not 0<=face<len(self.f) or not self.target[face]
                                    or self.labels[face]!=patch or error>max(.25,step*.35)):
                                break
                        n=self.normals[face]
                        toward=n1-n*(n@n1)
                        norm=np.linalg.norm(toward)
                        if norm<1e-8 and abs(angle)>1e-8:
                            break
                        axis=n if abs(angle)<1e-8 else (
                            math.cos(math.radians(angle))*n+
                            math.sin(math.radians(angle))*toward/norm)
                        axis/=np.linalg.norm(axis)
                        nozzle=p+d*axis
                        # A tilted proposal must not get closer to ANY face,
                        # including the primary patch. No distance relaxation.
                        _,nearest,gap=surface.closest_point(nozzle)
                        if (not 0<=nearest<len(self.f) or not np.isfinite(gap) or gap<d-1e-6
                                or clearance.too_close(nozzle,patch,d)
                                or not surface.visible(nozzle,[p])[0]
                                or surface.collides(nozzle,-axis)):
                            break
                        if knots and (np.linalg.norm(nozzle-knots[-1]["nozzle"])>spacing+1e-8
                                or np.linalg.norm(nozzle-knots[-1]["nozzle"])<1e-6
                                or axis@knots[-1]["normal"]<math.cos(math.radians(20))):
                            break
                        rot=_axis(axis,previous); previous=rot[:,0]
                        knots.append(dict(surface=p.copy(),surface_normal=n.copy(),normal=axis,
                                          nozzle=nozzle,quat=Rotation.from_matrix(rot).as_quat(),face=int(face)))
                    if (len(knots)==len(path) and
                            np.linalg.norm(knots[-1]["nozzle"]-knots[0]["nozzle"])>=minimum_length-1e-8):
                        yield dict(patch_id=patch,points=knots,coverage_repair=True,
                                   pattern="boundary_repair",boundary_neighbor_patch=neighbor,
                                   boundary_tilt_deg=float(tilt_deg))
