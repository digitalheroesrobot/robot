"""Sparse CAD contour optimization before TCP interpolation (preview only).

Small layered searches run on CPU; the caller's existing batched coverage and
inverse-workspace pipeline uses its selected CPU/GPU backend. No IK or motion
certification is inferred from the outer-envelope test.
"""
import math
from collections import Counter

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from core.standard_adaptive_standoff import repair_distances


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-20)


class HybridContours:
    def __init__(self, profile, spacing, tilt, conveyor, paint, product, window,
                 cancel, progress, rank=None, feasibility=None):
        self.profile, self.spacing, self.tilt = profile, spacing, tilt
        self.conveyor, self.paint = conveyor, paint
        self.rotation = product[:3, :3]
        self.vertical = self.rotation.T @ np.array([0., 0., 1.])
        self.window, self.cancel, self.progress = window, cancel, progress
        self.stats = Counter()
        self.rank = rank
        self.feasibility = feasibility

    def direction(self, patch_normal, fallback):
        # Vertical passes on exterior sidewalls; horizontal/degenerate patches
        # retain the standard principal-axis approach.
        across = np.cross(_unit(patch_normal), self.vertical)
        return _unit(across) if np.linalg.norm(across) > .15 else fallback

    def optimize(self, chain, tri, faces, vn, cross, labels, allowed,
                 patch, surface, clearance, remaining):
        from core.standard_waypoints import _axis
        self.stats["contours"] += 1
        d = float(self.profile["standoff_mm"])
        cos_limit = math.cos(math.radians(self.tilt))
        # Preserve original CAD intersection endpoints; no 5 mm samples here.
        vertices = np.array([a for a, _, _ in chain] + [chain[-1][1]])
        lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
        if np.any(lengths <= 1e-9):
            return None
        arc = np.r_[0., np.cumsum(lengths)]
        face_ids = np.array([face for _, _, face in chain])
        if np.any(face_ids < 0):
            return None

        def at(s):
            k = min(len(chain)-1, max(0, int(np.searchsorted(arc, s, side="right")-1)))
            face = face_ids[k]
            p = vertices[k] + (vertices[k+1]-vertices[k]) * ((s-arc[k])/lengths[k])
            a = tri[face]
            bary = np.linalg.lstsq((a[1:]-a[0]).T, p-a[0], rcond=None)[0]
            normal = np.r_[1-bary.sum(), bary] @ vn[faces[face]]
            if np.linalg.norm(normal) < 1e-9:
                normal = cross[face]
            return p, _unit(normal), face

        normals = np.array([at(s)[1] for s in arc])
        keep = [0]
        # Split whenever CAD chord or surface-normal curvature requires it.
        # All selected controls are original section vertices, not resampled points.
        for end in range(2, len(arc)):
            a = keep[-1]
            t = (arc[a+1:end]-arc[a])/(arc[end]-arc[a])
            error = np.linalg.norm(vertices[a+1:end] -
                (vertices[a]+t[:, None]*(vertices[end]-vertices[a])), axis=1)
            if (np.any(error > .5) or arc[end]-arc[a] > 40.
                    or np.any(normals[a:end+1] @ normals[a] < math.cos(math.radians(8.)))):
                keep.append(end-1)
        if keep[-1] != len(arc)-1:
            keep.append(len(arc)-1)
        controls = arc[keep]
        self.stats["sparse_controls"] += len(controls)
        if len(controls) > remaining:
            self.stats["budget_deferred"] += 1
            return None
        if any(normals[a] @ normals[b] < math.cos(math.radians(35))
               for a,b in zip(range(len(normals)-1), range(1,len(normals)))):
            self.stats["sharp_contours_deferred"] += 1
            return None

        def checked(s, normal, distance, previous=None):
            point, _, face = at(s)
            normal = _unit(normal)
            if _unit(cross[face]) @ normal < cos_limit-1e-10:
                return None
            nozzle = point+distance*normal
            if (not surface.visible(nozzle, [point])[0] or surface.collides(nozzle,-normal)
                    or clearance.too_close(nozzle,patch,d)):
                return None
            _, _, gap = surface.closest_point(nozzle)
            if not math.isfinite(gap) or gap < d-1e-6:
                return None
            hit = surface.first_hit(nozzle, nozzle-(distance+.25)*normal)
            if hit is None or not 0<=hit[1]<len(labels) or not allowed[hit[1]] or labels[hit[1]]!=patch:
                return None
            if np.linalg.norm(hit[0]-point)>.25:
                return None
            rot = _axis(normal, previous)
            return dict(surface=point, normal=normal, nozzle=nozzle,
                        quat=Rotation.from_matrix(rot).as_quat(), face=int(face))

        def search(distance):
            beam = []
            for index, s in enumerate(controls):
                self.cancel()
                _, normal, _ = at(s)
                tangent = _unit(self.vertical-normal*(normal @ self.vertical))
                if np.linalg.norm(tangent)<.5:
                    tangent = _axis(normal)[:,0]
                other = _unit(np.cross(normal,tangent))
                directions = [normal]
                for angle in sorted({min(10.,self.tilt), self.tilt} - {0.}):
                    radians = math.radians(angle)
                    for az in np.arange(8)*math.pi/4:
                        directions.append(math.cos(radians)*normal + math.sin(radians)*
                                          (math.cos(az)*tangent+math.sin(az)*other))
                candidates = [p for n in directions if (p:=checked(s,n,distance)) is not None]
                if not candidates:
                    return []
                expanded = []
                for pose in candidates:
                    incidence = 1-float(pose["normal"] @ normal)
                    for cost, history, times, low, high, velocity in (beam if index else [(0.,[],[0.],-math.inf,math.inf,None)]):
                        if history:
                            prev = history[-1]
                            delta = pose["nozzle"]-prev["nozzle"]
                            dt = np.linalg.norm(delta)/self.paint
                            if dt<1e-9 or prev["normal"] @ pose["normal"] < math.cos(math.radians(35)):
                                continue
                            world_v = self.rotation @ delta/dt + np.array([self.conveyor,0.,0.])
                            turn = np.linalg.norm(world_v-velocity)/self.paint if velocity is not None else 0.
                            score = cost + dt*(np.linalg.norm(world_v)/self.paint + 4*incidence) + .15*turn**2
                            score += .5*(1-float(prev["normal"] @ pose["normal"]))
                            elapsed = times[-1]+dt
                        else:
                            world_v=None; score=4*incidence; elapsed=0.
                        # Intersect time windows with accumulated conveyor motion.
                        lo, hi = self.window(pose, elapsed)
                        lo, hi = max(lo,low), min(hi,high)
                        if lo<=hi:
                            expanded.append((score,history+[pose],times+[elapsed] if history else times,lo,hi,world_v))
                if not expanded:
                    return []
                # Retain orientation diversity, not just multiple identical
                # histories ending at the same pose.
                expanded.sort(key=lambda item:(item[0], -(item[4]-item[3])))
                beam=[]; seen=set()
                for item in expanded:
                    key=tuple(np.round(item[1][-1]["normal"],5))
                    if key in seen: continue
                    beam.append(item); seen.add(key)
                    if len(beam)>=12: break
            return beam

        for distance in (d, *repair_distances(self.profile)):
            paths = search(distance)
            if self.rank is not None and paths:
                paths.sort(key=lambda x: x[0]+self.rank(x[1],x[2],x[3],x[4]))
                self.stats["workspace_ranked_sparse_paths"] += len(paths)
            for _, history, _, _, _, _ in paths:
                self.cancel()
                feasibility=self.feasibility(history) if self.feasibility is not None else None
                if self.feasibility is not None and feasibility is None:
                    continue
                # Interpolate optimized angle field smoothly, but evaluate the
                # actual CAD contour (never shortcut across a recess or hole).
                axes=np.array([p["normal"] for p in history])
                field=PchipInterpolator(controls,axes,axis=0)
                step=self.spacing*.8
                for attempt in range(3):
                    samples=np.unique(np.r_[arc, np.linspace(0,arc[-1],
                        max(2,int(math.ceil(arc[-1]/step))+1))])
                    if len(samples)>remaining:
                        self.stats["budget_deferred"] += 1
                        return None
                    dense=[]; previous=None
                    for s in samples:
                        self.cancel()
                        pose=checked(s,field(s),distance,previous)
                        if pose is None:
                            break
                        dense.append(pose)
                        previous=Rotation.from_quat(pose["quat"]).as_matrix()[:,0]
                    if len(dense)!=len(samples):
                        break
                    if all(np.linalg.norm(b["nozzle"]-a["nozzle"])<=self.spacing+1e-8
                           for a,b in zip(dense,dense[1:])):
                        self.stats["optimized_contours"]+=1
                        self.stats["interpolated_waypoints"]+=len(dense)
                        stroke=dict(patch_id=patch,points=dense,pattern="contour",hybrid=True,
                                    sparse_control_count=len(controls),
                                    sparse_nozzles=np.array([p["nozzle"] for p in history]))
                        if feasibility is not None:
                            stroke["dynamic_seed"]=feasibility
                        if distance>d+1e-8:
                            stroke.update(pattern="surface_offset_repair",exterior_standoff_mm=distance,
                                          boundary_tilt_deg=self.tilt)
                        return stroke
                    step*=.5
        self.stats["deferred_contours"]+=1
        return None
