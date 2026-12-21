"""Trim-aware exterior planar-annular recovery; proposals, never certificates."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_waypoints import _axis
from core.standard_adaptive_standoff import repair_distances


def planar_centers(vertices, faces, labels, target, areas, patches):
    """Area centroids are only arc guides, not assumed paintable."""
    return {p: np.average(vertices[faces[ix]].mean(axis=1), axis=0, weights=areas[ix])
            for p in patches
            if len(ix := np.flatnonzero(target & (labels == p) & (areas > 0)))}


def annular_variants(point, face, center, normals, labels, target, surface,
                     pitch, resolution, profile, tilt, paint, cancel):
    """Clipped arcs and radial/tangent strips through an actual CAD sample.

    Every center stays on its original trimmed patch. No jump across a hole,
    no void-center exemption, no internal-bore distance relaxation. The caller
    runs the full native collision, spray and coverage admission on all knots.
    """
    n = normals[face]
    patch = labels[face]
    radial = point-center
    radial = radial - n*(radial@n)
    radius = np.linalg.norm(radial)
    r = radial/radius if radius > 1e-8 else _axis(n)[:, 0]
    t = np.cross(n, r)
    step = min(resolution, 2.)
    lengths = sorted({max(step, min(pitch*k, cap))
                      for k, cap in ((5., 60.), (2., 30.), (.75, 15.))}, reverse=True)
    distance = float(profile["standoff_mm"])
    distances = (distance, *repair_distances(profile))
    # Tilting cannot evade the full-mesh nominal distance check. Prefer
    # physically plausible combinations; actual checks remain authoritative.
    options = [(n, distance)]
    if len(distances)>1: options.append((n, distances[-1]))
    for a in sorted({min(15., tilt), tilt}-{0.}):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        for d in reversed(distances):
            if d*ca < distance-1e-8:
                continue
            options.extend((ca*n+sa*b, d) for b in (r,-r,t,-t))
    options.extend((n,d) for d in distances[1:-1])

    def clipped(direction, length, arc):
        result = []
        for u in np.linspace(0., length, max(2, int(np.ceil(length/step))+1)):
            cancel()
            if arc:
                angle = direction*u/radius
                ref = point + radius*((math.cos(angle)-1)*r+math.sin(angle)*t)
            else:
                ref = point+u*direction
            p, j, err = surface.closest_point(ref)
            if j < 0 or not target[j] or labels[j] != patch or err > 1e-4:
                break
            if result:
                # Check interior of each chord as well, rather than connecting
                # across a trimmed gap merely because both endpoints are valid.
                _, mid_face, mid_err = surface.closest_point((result[-1]+p)/2)
                if (mid_face < 0 or not target[mid_face] or labels[mid_face] != patch
                        or mid_err > 1e-4 or np.linalg.norm(p-result[-1]) < 1e-8):
                    break
            result.append(p)
        return np.asarray(result)

    # Cache trimmed centerline shapes across angle/distance alternatives.
    # A short run beside a hole remains useful without claiming the whole ring.
    track_sets = []
    for length in lengths:
        tracks = []
        forms = [(r,False),(-r,False),(t,False),(-t,False)]
        if radius > step:
            forms = [(1.,True),(-1.,True)] + forms
        for direction, arc in forms:
            centers = clipped(direction, length, arc)
            if len(centers) >= 2:
                mode = "ANNULAR_SECTOR" if arc else "ANNULAR_RASTER"
                tracks.append((centers,mode))
        track_sets.append(tracks)
    # Cycle distance/tilt options across the same geometry before
    # exhausting every direction at nominal distance. Interleave lengths
    # and directions so tight recesses can try short paths promptly.
    def poses(outward,d):
        q = Rotation.from_matrix(_axis(outward)).as_quat()
        for i in range(max(map(len,track_sets),default=0)):
            for tracks in track_sets:
                if i>=len(tracks):
                    continue
                centers,mode=tracks[i]
                local=centers+d*outward
                quat=np.tile(q,(len(local),1))
                yield local,quat,mode,paint,d,patch
                yield local[::-1].copy(),quat,mode,paint,d,patch
    streams=[iter(poses(outward,d)) for outward,d in options]
    while streams:
        for stream in streams[:]:
            item=next(stream,None)
            if item is None:
                streams.remove(stream)
            else:
                yield item
