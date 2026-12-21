"""Geometric spray reach; no Qt, rendering, or robot execution.

All geometry is in product-local millimetres. Coverage is estimated by
equal-area triangle quadrature and first-hit visibility. No coating thickness
or actual motion completion is inferred from a hit.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.spatial import cKDTree
from core.compute_backend import get_backend, triangle_points, cone_mask


class CoverageCancelled(Exception):
    pass


def _check(cancel):
    if cancel.is_set():
        raise CoverageCancelled()


@dataclass
class CoverageResult:
    face_fraction: np.ndarray
    target_area_mm2: float
    covered_area_mm2: float
    samples: int
    processed: int
    total: int
    elapsed_s: float
    blocked: bool = False
    all_samples_covered: bool = False
    resolution_mm: float = 0.

    @property
    def percent(self):
        return 100.0 * self.covered_area_mm2 / self.target_area_mm2

    @property
    def percent_text(self):
        # Do not round an uncovered surface to a misleading 100.00%.
        return f"{100. if self.all_samples_covered else min(99.99,self.percent):.2f}%"


def _unit(value):
    v = np.asarray(value, dtype=float)
    n = np.linalg.norm(v)
    if v.shape != (3,) or not np.isfinite(n) or n < 1e-12:
        raise ValueError("Invalid spray direction.")
    return v / n


def route_samples(records, spatial_mm, angle_deg=5.0, budget=100000):
    """Sample within spray groups only; never paint a transfer connector."""
    poses = []
    previous = None
    for r in records:
        active = bool(r["spray_on"]) and int(r["stroke_id"]) >= 0
        if not active:
            previous = None
            continue
        p = np.asarray(r["position_mm"], dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError("Invalid waypoint position.")
        d = _unit(r["direction"])
        group = (r["stroke_id"], r["group_id"])
        if previous is None or previous[0] != group:
            poses.append((p, d))
        else:
            _, p0, d0 = previous
            dot = float(np.clip(d0 @ d, -1., 1.))
            angle = math.acos(dot)
            if dot < -1. + 1e-10:
                raise ValueError("Opposite spray axes require an intermediate waypoint.")
            n = max(1, math.ceil(np.linalg.norm(p-p0)/spatial_mm),
                    math.ceil(math.degrees(angle)/angle_deg))
            if len(poses) + n > budget:
                raise ValueError("Trajectory exceeds the Fast Analysis pose budget.")
            for i in range(1, n+1):
                f = i/n
                direction = ((math.sin((1-f)*angle)*d0 + math.sin(f*angle)*d)
                             / math.sin(angle) if angle > 1e-7 else (1-f)*d0+f*d)
                poses.append((p0+(p-p0)*f, _unit(direction)))
        if len(poses) > budget:
            raise ValueError("Trajectory exceeds the Fast Analysis pose budget.")
        previous = group, p, d
    return poses


def coverage_pose_samples(records, spatial_mm, profile, standoff_mm, budget=100000):
    """Sample each spray run using its approved process distance."""
    from core.standard_adaptive_standoff import stroke_distance
    poses=[]
    run=[]
    previous=None
    def flush():
        if run:
            poses.extend((p,a,previous[1]) for p,a in
                         route_samples(run,spatial_mm,budget=budget-len(poses)))
            run.clear()
    for r in records:
        if not r["spray_on"] or int(r["stroke_id"])<0:
            flush()
            previous=None
            continue
        distance=standoff_mm
        if "_exterior_standoff_mm" in r:
            distance=stroke_distance(dict(pattern="surface_offset_repair",
                exterior_standoff_mm=r["_exterior_standoff_mm"]),
                dict(profile,standoff_mm=standoff_mm))
        identity=(r["group_id"],r["stroke_id"])
        if previous is not None and identity==previous[0] and abs(distance-previous[1])>1e-8:
            raise ValueError("Inconsistent exterior repair distance within a spray stroke.")
        if previous is not None and identity!=previous[0]:
            flush()
        previous=(identity,distance)
        run.append(r)
    flush()
    return poses


def _triangle_samples(vertices, faces, target, resolution, cancel, budget, *, backend=None,
                      adaptive=False, sampling_report=None):
    """Area-weighted quadrature. Adaptive mode is opt-in for large native previews.

    Never drop a selected triangle: the nominal sample budget has a floor of
    one sample per positive-area triangle. Only the quadrature grid changes;
    the original mesh and collision/visibility queries remain intact.
    """
    backend=get_backend() if backend is None else backend
    tris = vertices[faces]
    cross = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    areas = np.linalg.norm(cross, axis=1)/2
    ids = np.flatnonzero(target & (areas > 0))
    if not len(ids):
        raise ValueError("No classified paintable surface area.")
    t = tris[ids]
    longest = np.max(np.stack([np.linalg.norm(t[:, a]-t[:, b], axis=1)
                               for a,b in ((0,1),(1,2),(2,0))]), axis=0)
    requested_resolution = float(resolution)
    requested_budget = int(budget)
    if adaptive:
        if not math.isfinite(resolution) or resolution <= 0 or budget < 1:
            raise ValueError("Invalid adaptive surface sampling settings.")
        budget = max(requested_budget, len(ids))
        # The count is monotone in resolution. Find the finest uniform grid
        # that fits, rather than repeatedly allocating oversized sample arrays.
        with np.errstate(over="ignore", divide="ignore"):
            def counts(step):
                return np.maximum(1., np.ceil(longest/step))
            def fits(step):
                n = counts(step)
                return not np.any(n > math.sqrt(budget)) and float(np.sum(n**2)) <= budget
            if not fits(resolution):
                lo, hi = resolution, max(resolution,float(longest.max()))
                for _ in range(40):
                    _check(cancel)
                    mid = lo+(hi-lo)/2.
                    if fits(mid): hi = mid
                    else: lo = mid
                resolution = hi
    n_float = np.maximum(1., np.ceil(longest/resolution))
    if np.any(n_float > math.sqrt(budget)) or float(np.sum(n_float**2)) > budget:
        raise ValueError("Surface sampling budget exceeded; use a coarser CAD tessellation or larger analysis resolution.")
    ns = n_float.astype(int)
    if sampling_report is not None:
        sampling_report.update(requested_resolution_mm=requested_resolution,
            effective_resolution_mm=float(resolution), requested_budget=requested_budget,
            effective_budget=int(budget), sample_count=int(np.sum(ns**2)),
            selected_triangles=int(len(ids)),
            coarsened=bool(resolution>requested_resolution),
            triangle_floor_increased=bool(budget>requested_budget))
    points, face_ids, weights = [], [], []
    # The n**2 subtriangles have identical areas within each source triangle.
    # Batch triangles of the same subdivision count, in bounded chunks.
    for n in np.unique(ns):
        _check(cancel)
        i,j = np.triu_indices(n, 0)
        # Re-index the triangular grid to i+j <= n-1.
        u = i.astype(float)
        v = (j-i).astype(float)
        a = np.column_stack(((u+1/3)/n, (v+1/3)/n))
        valid = u+v < n-1
        b = np.column_stack(((u[valid]+2/3)/n, (v[valid]+2/3)/n))
        uv = np.vstack((a,b))
        selected = ids[ns == n]
        for begin in range(0, len(selected), max(1, 50000//(n*n))):
            _check(cancel)
            f = selected[begin:begin+max(1,50000//(n*n))]
            tri = tris[f]
            p = triangle_points(tri,uv,backend)
            points.append(p.reshape(-1,3))
            face_ids.append(np.repeat(f,n*n))
            weights.append(np.repeat(areas[f]/(n*n),n*n))
    return np.concatenate(points), np.concatenate(face_ids), np.concatenate(weights), cross, areas


def cone_hit_indices(origin,axis,points,ids,normals,tree,covered,tangent,max_axial,radius,surface,cancel,*,backend=None):
    """The original fast-analysis cone, facing and first-hit visibility test."""
    candidates=np.asarray(tree.query_ball_point(origin,radius),dtype=np.int64)
    candidates=candidates[~covered[candidates]]
    if not len(candidates):
        return candidates
    delta=points[candidates]-origin
    # Only large arithmetic batches use CUDA. Visibility is still checked
    # by the identical CPU mesh locator, in the same candidate order.
    candidates=candidates[cone_mask(delta,normals[ids[candidates]],axis,tangent,max_axial,backend if backend is not None else get_backend())]
    hits=[]
    for offset in range(0,len(candidates),2048):
        cancel()
        sub=candidates[offset:offset+2048]
        hits.append(sub[surface.visible(origin,points[sub])])
    return np.concatenate(hits) if hits else np.empty(0,dtype=np.int64)


class VTKSurface:
    """One private full-resolution locator and reusable collision filter per job."""
    def __init__(self, vertices, faces, profile, source_mm_factor, *, solid_gun=False):
        from vtkmodules.vtkCommonCore import vtkPoints, reference
        from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray, vtkStaticCellLocator
        from vtkmodules.vtkCommonMath import vtkMatrix4x4
        from vtkmodules.vtkFiltersSources import vtkCylinderSource
        from vtkmodules.vtkFiltersCore import vtkAppendPolyData, vtkTriangleFilter
        from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(vertices), deep=True))
        cells = vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(
            np.column_stack((np.full(len(faces),3),faces)).astype(np.int64).ravel(), deep=True))
        self.mesh = vtkPolyData()
        self.mesh.SetPoints(pts)
        self.mesh.SetPolys(cells)
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(self.mesh)
        self.locator.BuildLocator()
        self.tol = max(float(np.linalg.norm(np.ptp(vertices,axis=0)))*1e-8, 1e-7)
        self.ref = reference
        self.t = reference(0.)
        self.sub = reference(0)
        self.cell = reference(0)
        self.hit = [0.,0.,0.]
        self.pcoord = [0.,0.,0.]

        # The existing GUI uses two capped cylinders behind the nozzle.
        # Use the same configured dimensions, with circumscribed facets so
        # a tessellation approximation does not shrink the collision envelope.
        def value(key, default):
            v = float(profile.get(key, default))
            if not math.isfinite(v) or v < 0:
                raise ValueError("Invalid sprayer collision profile: " + key)
            return v
        length = value("gun_body_length_mm",220.)
        diameter = value("gun_body_diameter_mm",45.)
        nozzle = value("nozzle_length_mm",25.)
        orifice = value("nozzle_orifice_mm",1.4)
        append = vtkAppendPolyData()
        self.gun_sections = []
        for height, radius, center, sides in (
            (nozzle, max(orifice, diameter*.09, .2*source_mm_factor), -nozzle/2,16),
            (length, max(diameter/2,.5*source_mm_factor), -nozzle-length/2,24)):
            if height <= 0 or radius <= 0:
                continue
            cylinder = vtkCylinderSource()
            cylinder.SetCenter(0,center,0)
            cylinder.SetHeight(height)
            outer_radius = radius/math.cos(math.pi/sides)
            cylinder.SetRadius(outer_radius)
            self.gun_sections.append((height, outer_radius, center))
            cylinder.SetResolution(sides)
            cylinder.CappingOn()
            cylinder.Update()
            append.AddInputData(cylinder.GetOutput())
        append.Update()
        if not append.GetOutput().GetNumberOfCells():
            raise ValueError("Sprayer collision envelope is empty.")
        triangle = vtkTriangleFilter()
        triangle.SetInputConnection(append.GetOutputPort())
        triangle.Update()
        self.gun = vtkPolyData()
        self.gun.DeepCopy(triangle.GetOutput())
        self.matrix = vtkMatrix4x4()
        self.identity = vtkMatrix4x4()
        self.collision = vtkCollisionDetectionFilter()
        self.collision.SetInputData(0,self.mesh)
        self.collision.SetInputData(1,self.gun)
        self.collision.SetMatrix(0,self.identity)
        self.collision.SetMatrix(1,self.matrix)
        clearance = max(value("gun_collision_clearance_mm",2.), 1e-4*source_mm_factor)
        self.collision.SetBoxTolerance(clearance)
        self.collision.SetCellTolerance(clearance)
        self.collision.SetCollisionModeToFirstContact()
        self.collision_error = False
        # Mesh/mesh surface intersection misses an entirely enclosed product
        # triangle. Standard generation additionally tests the gun volume.
        self.product_vertex_tree = None
        if solid_gun:
            self.product_vertex_tree = cKDTree(np.asarray(vertices)[np.unique(faces)])
        self.collision.AddObserver('ErrorEvent', self._on_collision_error)

    def _on_collision_error(self, *_):
        self.collision_error = True

    def closest_point(self,point):
        """Nearest full-mesh triangle; caller must check approval and patch."""
        closest=[0.,0.,0.]
        cell=self.ref(0); sub=self.ref(0); dist2=self.ref(0.)
        self.locator.FindClosestPoint(point,closest,cell,sub,dist2)
        return np.asarray(closest),int(cell),math.sqrt(max(0.,float(dist2)))

    def collides(self, origin, axis):
        ref = np.array([0.,0.,1.]) if abs(axis[2]) < .9 else np.array([1.,0.,0.])
        u = _unit(np.cross(axis,ref))
        rot = np.column_stack((u,axis,np.cross(u,axis)))
        for i in range(3):
            for j in range(3):
                self.matrix.SetElement(i,j,float(rot[i,j]))
            self.matrix.SetElement(i,3,float(origin[i]))
        self.collision_error = False
        self.collision.Update()
        if self.collision_error:
            raise RuntimeError('Sprayer collision query failed.')
        if self.collision.GetNumberOfContacts() > 0:
            return True
        if self.product_vertex_tree is not None:
            for height, radius, center in self.gun_sections:
                midpoint = origin + center*axis
                ids = self.product_vertex_tree.query_ball_point(midpoint, math.hypot(height/2,radius))
                if not ids:
                    continue
                delta = self.product_vertex_tree.data[ids] - midpoint
                axial = delta @ axis
                radial2 = np.maximum(0., np.einsum("ij,ij->i",delta,delta)-axial**2)
                # Circumscribed cylinder is conservative at polygon facets.
                if np.any((np.abs(axial)<=height/2+self.tol)&(radial2<=(radius+self.tol)**2)):
                    return True
        return False

    def first_hit(self, origin, end):
        """First intersection against the complete mesh (product-local mm)."""
        if np.linalg.norm(np.asarray(end)-origin)<=self.tol: return None
        if self.locator.IntersectWithLine(origin,end,self.tol,self.t,
                                           self.hit,self.pcoord,self.sub,self.cell):
            return np.asarray(self.hit,float).copy(),int(self.cell)
        return None

    def clear_to_plane(self, origin, target, allowed_faces=None):
        """Allow a true opening, but not a mesh obstruction before its plane."""
        delta=target-origin
        length=np.linalg.norm(delta)
        if length<=self.tol: return False
        end=target+delta/length*(4*self.tol)
        hit=self.locator.IntersectWithLine(origin,end,self.tol,self.t,
                                          self.hit,self.pcoord,self.sub,self.cell)
        if not hit: return True
        face=int(self.cell)
        return (float(self.t)*(length+4*self.tol)>=length-4*self.tol
                and (allowed_faces is None or (0<=face<len(allowed_faces) and allowed_faces[face])))

    def visible(self, origin, targets):
        # A ray must reach the sampled surface before any other triangle.
        # The tiny endpoint extension ensures exact boundary hits are tested.
        out = np.zeros(len(targets),dtype=bool)
        for i, target in enumerate(targets):
            delta = target-origin
            length = np.linalg.norm(delta)
            if length <= self.tol:
                continue
            end = target + delta/length * (4*self.tol)
            hit = self.locator.IntersectWithLine(origin,end,self.tol,self.t,
                                                  self.hit,self.pcoord,self.sub,self.cell)
            if hit:
                travelled = float(self.t)*(length+4*self.tol)
                out[i] = abs(travelled-length) <= 4*self.tol
        return out


def analyse(vertices, faces, excluded, records, profile, source_mm_factor,
            spacing_mm, cone_deg, standoff_mm, cancel, report=lambda r: None,
            sample_budget=1_000_000, surface_factory=VTKSurface):
    """Compute area-weighted coverage; halt before a colliding sampled pose."""
    start = time.monotonic()
    if not (np.isfinite(cone_deg) and 0 < cone_deg < 150 and
            np.isfinite(standoff_mm) and standoff_mm > 0 and
            np.isfinite(spacing_mm) and spacing_mm > 0 and
            np.isfinite(source_mm_factor) and source_mm_factor > 0):
        raise ValueError("Invalid spray geometry or coordinate units.")
    vertices = np.asarray(vertices,dtype=float)
    faces = np.asarray(faces,dtype=np.int64)
    excluded = np.asarray(excluded,dtype=bool)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.all(np.isfinite(vertices))
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or np.min(faces)<0 or np.max(faces)>=len(vertices)
            or excluded.shape != (len(faces),)):
        raise ValueError("Invalid CAD geometry or missing target classification.")
    if len(faces) > 2_000_000:
        raise ValueError("CAD mesh exceeds the Fast Analysis input budget.")
    half = math.radians(cone_deg/2)
    tangent = math.tan(half)
    # Conservative core footprint, not the enlarged cosmetic overspray tail.
    resolution = min(5.,spacing_mm,2*standoff_mm*tangent/8)
    poses = coverage_pose_samples(records,resolution,profile,standoff_mm)
    if not poses:
        raise ValueError("No active spray waypoints.")
    _check(cancel)
    backend=get_backend()
    points, ids, weights, cross, areas = _triangle_samples(
        vertices,faces,~excluded,resolution,cancel,sample_budget,backend=backend)
    normals = cross / np.maximum(2*areas[:,None],1e-30)
    target_area = float(np.sum(areas[~excluded]))
    tree = cKDTree(points)
    surface = surface_factory(vertices,faces,profile,source_mm_factor)
    covered = np.zeros(len(points),dtype=bool)
    covered_per_face = np.zeros(len(faces),dtype=float)
    last_report = 0.
    processed = 0

    def result(blocked=False):
        fraction = np.divide(covered_per_face, areas, out=np.zeros_like(areas), where=areas>0)
        all_hit = bool(np.all(covered))
        return CoverageResult(np.clip(fraction,0.,1.),target_area,
                              target_area if all_hit else min(target_area,float(covered_per_face.sum())),
                              len(points),processed,len(poses),time.monotonic()-start,blocked,all_hit,resolution)

    for origin,axis,distance in poses:
        max_axial = distance / math.cos(half) * 1.15
        radius = max_axial / math.cos(half)
        _check(cancel)
        if surface.collides(origin,axis):
            return result(True)
        hit=cone_hit_indices(origin,axis,points,ids,normals,tree,covered,tangent,
                             max_axial,radius,surface,lambda:_check(cancel),backend=backend)
        covered[hit] = True
        np.add.at(covered_per_face,ids[hit],weights[hit])
        processed += 1
        if time.monotonic()-last_report >= .15:
            report(result())
            last_report = time.monotonic()
    _check(cancel)
    return result()


class CoverageJob:
    """Single background calculation; latest-only bounded progress mailbox."""
    def __init__(self, **snapshot):
        from threading import Event, Thread
        from queue import Queue, Empty, Full
        self.cancel = Event()
        self._mailbox = Queue(maxsize=1)

        def publish(kind, value):
            try:
                self._mailbox.get_nowait()
            except Empty:
                pass
            try:
                self._mailbox.put_nowait((kind,value))
            except Full:
                pass

        def run():
            try:
                result = analyse(**snapshot,cancel=self.cancel,
                                 report=lambda r: publish("progress",r))
                publish("done",result)
            except CoverageCancelled:
                publish("cancelled",None)
            except Exception as exc:
                publish("error",f"{type(exc).__name__}: {exc}")

        self.thread = Thread(target=run,name="painting-coverage",daemon=True)
        self.thread.start()

    def poll(self):
        from queue import Empty
        try:
            return self._mailbox.get_nowait()
        except Empty:
            return None
