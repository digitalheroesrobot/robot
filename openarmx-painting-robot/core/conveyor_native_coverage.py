"""Area-weighted deficit targets for native proposal generation (not certification)."""
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_waypoints import _axis
from core.standard_adaptive_standoff import repair_distances


class CoverageTargets:
    """Rank uncovered spatial cells, fairly across selected groups."""
    def __init__(self, points, patches, groups, weights, eligible, cell_mm):
        self.points, self.weights = points, weights
        self.indices = np.flatnonzero(eligible)
        keys = np.column_stack((patches[self.indices],
                                np.floor(points[self.indices]/cell_mm).astype(np.int64)))
        _, first, self.cells = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        self.groups = groups[self.indices[first]]
        self.attempted = {}

    def targets(self, covered, phase, limit):
        attempted = self.attempted.setdefault(phase, set())
        ix = self.indices[~covered[self.indices]]
        cells = self.cells[~covered[self.indices]]
        mass = np.bincount(cells, weights=self.weights[ix], minlength=len(self.groups))
        queues = []
        for g in np.unique(self.groups):
            ranked = [int(c) for c in np.flatnonzero((self.groups==g)&(mass>0))
                      if c not in attempted]
            ranked.sort(key=lambda c: (-mass[c], c))
            queues.append(iter(ranked))
        count = 0
        while queues and count < limit:
            for q in queues[:]:
                c = next(q, None)
                if c is None:
                    queues.remove(q)
                    continue
                local = ix[cells==c]
                center = np.average(self.points[local], axis=0, weights=self.weights[local])
                pick = int(local[np.argmin(np.linalg.norm(self.points[local]-center, axis=1))])
                attempted.add(c)
                count += 1
                yield pick
                if count >= limit:
                    return


def variants(point, face, normals, labels, target, surface, axis, pitch, resolution,
             profile, tilt, conveyor, paint, cancel):
    """Short continuous same-patch tracks and conveyor-fixed alternatives.

    Projection finds candidate centers only. The caller must check every
    nozzle pose, first hit, angle, clearance, visibility and actual footprint.
    """
    n = normals[face]
    patch = labels[face]
    t = axis-n*(axis@n)
    if np.linalg.norm(t)<1e-8:
        t = _axis(n)[:,0]
    t /= np.linalg.norm(t)
    b = np.cross(n,t)
    step = min(resolution, 2.)
    length = max(step, min(pitch*1.5, 40.))
    distances = (float(profile["standoff_mm"]), *repair_distances(profile))
    directions = [n]
    for angle in sorted({min(15., tilt), tilt}-{0.}):
        a = np.radians(angle)
        directions.extend(np.cos(a)*n+np.sin(a)*x for x in (t,-t,b,-b))
    # Round-robin pose hypotheses so the bounded caller can test different
    # tilt and approved distance values even when nominal routes fail.
    options=[(n,distances[0])]
    for k in range(1,max(len(directions),len(distances))):
        if k<len(distances): options.append((n,distances[k]))
        if k<len(directions): options.append((directions[k],distances[0]))
    if len(distances)>1:
        options.extend((direction,distances[-1]) for direction in directions[1:])

    def paths(outward,d):
        cancel()
        q = Rotation.from_matrix(_axis(outward)).as_quat()
        for tangent in (t,b,-t,-b):
            centers = [point]
            for u in np.linspace(0.,length,max(2,int(np.ceil(length/step))+1))[1:]:
                cancel()
                ref = point+u*tangent
                p,j,err = surface.closest_point(ref)
                if (j<0 or not target[j] or labels[j]!=patch or
                        err>max(.25,step*.35) or normals[j]@outward<np.cos(np.radians(tilt))-1e-10 or
                        np.linalg.norm(p-centers[-1])<1e-6):
                    break
                centers.append(p)
            if len(centers)>=2:
                p=np.asarray(centers)+d*outward
                yield p,np.tile(q,(len(p),1)),"COVERAGE_TRACKING",paint,d,patch
                yield p[::-1].copy(),np.tile(q,(len(p),1)),"COVERAGE_TRACKING",paint,d,patch
        if conveyor<=paint:
            for sign in (1.,-1.):
                u=np.linspace(0.,sign*length,max(2,int(np.ceil(length/step))+1))
                p=point+d*outward-u[:,None]*axis
                if sign<0: p=p[::-1].copy()
                yield p,np.tile(q,(len(p),1)),"STATIONARY_TCP",conveyor,d,patch
    streams=[iter(paths(outward,d)) for outward,d in options]
    while streams:
        for stream in streams[:]:
            item=next(stream,None)
            if item is None: streams.remove(stream)
            else: yield item
