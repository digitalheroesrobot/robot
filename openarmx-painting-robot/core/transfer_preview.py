"""CAD-only spray-OFF transfer previews; never create painting or controller rows."""
from dataclasses import dataclass
import heapq
import itertools
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class TransferPreview:
    positions_mm: np.ndarray
    quaternions_xyzw: np.ndarray
    method: str
    spray_on: bool = False
    collision_mode: str = "SOLID"


def transfer_arrow_markers(points):
    """Arrow origins, unit travel directions and sizes in display coordinates.

    A forward segment belongs to its starting waypoint. Ignore duplicate
    positions (in-place rotation) because they have no travel direction.
    Keep arrow tips within their own segment, including short curve samples.
    This is visualization only and never changes the planned path.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("Expected finite Nx3 transfer display points.")
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    valid = lengths > 1e-12
    directions = segments[valid] / lengths[valid, None]
    return points[:-1][valid], directions, .85 * lengths[valid]


def transfer_endpoints(records, first, second):
    """Only connect the end of a group to the next group's start, in route order."""
    if first is None or not (0 <= first < second < len(records)):
        raise ValueError("Invalid consecutive group endpoints.")
    def on(r):
        return bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0))
    def group(r):
        return int(r.get("group_id", int(r.get("stroke_id", 0))+1))
    a, b = records[first], records[second]
    if not on(a) or not on(b) or group(a) == group(b):
        raise ValueError("Endpoints must belong to different painting groups.")
    if any(on(r) for r in records[first+1:second]):
        raise ValueError("Transfer previews connect consecutive painting groups only.")
    if any(on(r) and group(r)==group(a) for r in records[first+1:]):
        raise ValueError("The first selected point must be the end of its painting group.")
    if any(on(r) and group(r)==group(b) for r in records[:second]):
        raise ValueError("The second selected point must be the start of its painting group.")
    if any(int(r.get("_repeat_count",1)) != 1 for r in records
           if on(r) and group(r) in (group(a),group(b))):
        raise ValueError("Automatic transfers currently require single-pass groups.")
    return first, second


def ordered_group_connections(records):
    """Boundary pairs in recorded order, skipping legacy spray-OFF markers."""
    previous = None
    pairs = []
    for i, r in enumerate(records):
        if not bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0)):
            continue
        group = int(r.get("group_id", int(r.get("stroke_id", 0))+1))
        if previous is not None and previous[1] != group:
            pairs.append((previous[0], i))
        previous = (i, group)
    return pairs


def is_hole_record(record):
    return bool(record.get("_hole_route", False) or
                record.get("surface_point_source") == "HOLE_INSERTION_PLANE")


def plan_group_connections(records, mesh, profile, spacing_mm, budget_s=20., *, cancel=None):
    """Plan independent preview-only boundary paths; report every failed pair."""
    pairs = ordered_group_connections(records)
    previews, failures = {}, {}
    deadline = time.monotonic() + budget_s
    # Index group limits in one pass rather than scanning the whole dense
    # route separately for every boundary. Ordered pairs already guarantee
    # consecutive spray-on rows with distinct group IDs.
    limits={}
    for i,r in enumerate(records):
        if not bool(r.get("spray_on",int(r.get("stroke_id",0))>=0)):
            continue
        group=int(r.get("group_id",int(r.get("stroke_id",0))+1))
        entry=limits.setdefault(group,[i,i,False])
        entry[1]=i
        entry[2]|=int(r.get("_repeat_count",1))!=1

    def pose(r):
        return (np.asarray(r["nozzle_point_product"], dtype=float)*mesh.mm_per_unit,
                r["quaternion_product_xyzw"])

    for first, second in pairs:
        if cancel is not None and cancel.is_set():
            return {},{}
        try:
            a,b=records[first],records[second]
            ga=int(a.get("group_id",int(a.get("stroke_id",0))+1))
            gb=int(b.get("group_id",int(b.get("stroke_id",0))+1))
            if limits[ga][1]!=first:
                raise ValueError("The first selected point must be the end of its painting group.")
            if limits[gb][0]!=second:
                raise ValueError("The second selected point must be the start of its painting group.")
            if limits[ga][2] or limits[gb][2]:
                raise ValueError("Automatic transfers currently require single-pass groups.")
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Automatic transfer batch time budget exceeded.")
            a, b = records[first], records[second]
            preview = plan_transfer(pose(a), pose(b), mesh, profile, spacing_mm,
                                    min(8., remaining), start_hole=is_hole_record(a),
                                    end_hole=is_hole_record(b))
            if preview is None:
                raise ValueError("No smooth transfer passed CAD clearance checks.")
            previews[first, second] = preview
        except (ValueError, TypeError, KeyError, RuntimeError, TimeoutError) as exc:
            failures[first, second] = str(exc)
    return previews, failures


class TransferPreviewJob:
    """Single background CAD preview worker; no GUI actors or live mesh shared."""
    def __init__(self, *, vertices, faces, records, profile, mm_per_unit, spacing_mm, context):
        from threading import Event,Thread
        from queue import Queue
        self.context=context
        self.cancel=Event()
        self.mailbox=Queue(maxsize=1)

        def run():
            mesh=None
            try:
                if self.cancel.is_set():
                    return
                pairs=ordered_group_connections(records)
                if pairs:
                    # VTK data and locators are owned exclusively by this worker.
                    from vtkmodules.vtkCommonCore import vtkPoints
                    from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
                    from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
                    poly=vtkPolyData()
                    points=vtkPoints(); points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices),deep=True))
                    poly.SetPoints(points)
                    cells=vtkCellArray()
                    indices=np.ascontiguousarray(faces,dtype=np.int64).ravel()
                    offsets=np.arange(0,len(indices)+1,3,dtype=np.int64)
                    cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),
                                  numpy_to_vtkIdTypeArray(indices,deep=True))
                    poly.SetPolys(cells)
                    mesh=MeshClearance(poly,mm_per_unit)
                    previews,failures=plan_group_connections(records,mesh,profile,spacing_mm,cancel=self.cancel)
                else:
                    previews,failures={},{}
                if not self.cancel.is_set():
                    details=[]
                    for first,second in pairs:
                        label=f"Group {records[first]['group_id']} → {records[second]['group_id']}"
                        if (first,second) in failures:
                            details.append(f"{label}: UNPLANNED — {failures[first,second]}")
                        else:
                            preview=previews[first,second]
                            distance=float(np.linalg.norm(np.diff(preview.positions_mm,axis=0),axis=1).sum())
                            details.append(f"{label}: {preview.method}, {distance:.1f} mm, {preview.collision_mode}")
                    self.mailbox.put_nowait(("done",(previews,failures,pairs,details)))
            except Exception as exc:
                if not self.cancel.is_set():
                    self.mailbox.put_nowait(("error",f"{type(exc).__name__}: {exc}"))
            finally:
                if mesh is not None:
                    mesh.close()

        self.thread=Thread(target=run,name="painting-transfer-preview",daemon=True)
        self.thread.start()

    def poll(self):
        from queue import Empty
        try:
            return self.mailbox.get_nowait()
        except Empty:
            return None


def gun_spheres(profile, mm_per_unit=1.):
    """Conservative union of spheres covering the editor's coaxial cylinders."""
    defaults = dict(gun_body_length_mm=220.,gun_body_diameter_mm=45.,
                    nozzle_length_mm=25.,nozzle_orifice_mm=1.4,
                    gun_collision_clearance_mm=2.)
    p = {k: float(profile.get(k,v)) for k,v in defaults.items()}
    if any(not math.isfinite(v) or v < 0 for v in p.values()):
        raise ValueError("Invalid sprayer geometry or clearance.")
    body, nozzle = p["gun_body_length_mm"], p["nozzle_length_mm"]
    body_r = max(p["gun_body_diameter_mm"]/2, .5*mm_per_unit)
    nozzle_r = max(p["nozzle_orifice_mm"], p["gun_body_diameter_mm"]*.09, .2*mm_per_unit)
    spheres = []
    for start,length,radius in ((0.,nozzle,nozzle_r),(nozzle,body,body_r)):
        if length <= 0:
            continue
        count = max(1,math.ceil(length/max(radius,1.)))
        if count > 2000:
            raise ValueError("Sprayer dimensions exceed preview limits.")
        width = length/count
        cover = math.hypot(radius,width/2)
        spheres.extend((start+(i+.5)*width,cover) for i in range(count))
    if not spheres or p["gun_body_diameter_mm"] <= 0:
        raise ValueError("A configured sprayer envelope is required.")
    return np.asarray(spheres),p["gun_collision_clearance_mm"]


class MeshClearance:
    """Swept-surface checks on CAD triangles; containment only when closed.

    Try tolerance-limited seam welding on a temporary copy. Never fill holes
    or modify the product. Preserve the original triangles for distance checks
    even when welding succeeds, and identify remaining open meshes explicitly.
    """
    def __init__(self, surface, mm_per_unit):
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
        from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkTriangleFilter
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints
        if surface is None or not math.isfinite(mm_per_unit) or mm_per_unit <= 0:
            raise ValueError("A product mesh and valid CAD units are required.")
        if surface.GetNumberOfPoints()==0 or surface.GetNumberOfPolys()==0:
            raise ValueError("Product mesh has no valid surface triangles.")
        self.mm_per_unit=mm_per_unit
        transform=vtkTransform();transform.Scale(mm_per_unit,mm_per_unit,mm_per_unit)
        scale=vtkTransformPolyDataFilter();scale.SetTransform(transform);scale.SetInputData(surface)
        clean=vtkCleanPolyData();clean.SetInputConnection(scale.GetOutputPort())
        clean.SetToleranceIsAbsolute(True);clean.SetAbsoluteTolerance(0.)
        triangles=vtkTriangleFilter();triangles.SetInputConnection(clean.GetOutputPort())
        triangles.PassLinesOff();triangles.PassVertsOff();triangles.Update()
        self.mesh=triangles.GetOutput()
        if not self.mesh.GetNumberOfPolys():
            raise ValueError("Product mesh has no valid surface triangles.")
        bounds=np.asarray(self.mesh.GetBounds(),dtype=float).reshape(3,2)
        if not np.all(np.isfinite(bounds)):
            raise ValueError("Invalid CAD mesh bounds.")
        self.lo,self.hi=bounds[:,0],bounds[:,1]
        self.collision_mode="SURFACE_ONLY"
        solid_mesh=None
        if vtkSelectEnclosedPoints.IsSurfaceClosed(self.mesh):
            solid_mesh=self.mesh
            self.collision_mode="SOLID"
        else:
            # At most 10 micrometers, reduced for very small parts. Do not
            # invent caps across holes or use a large tolerance on CAD gaps.
            tolerance=min(.01,float(np.linalg.norm(self.hi-self.lo))*1e-4)
            if tolerance>0:
                weld=vtkCleanPolyData();weld.SetInputData(self.mesh)
                weld.SetToleranceIsAbsolute(True);weld.SetAbsoluteTolerance(tolerance)
                weld.ConvertPolysToLinesOff();weld.ConvertLinesToPointsOff()
                weld.Update()
                repaired=weld.GetOutput()
                if (repaired.GetNumberOfPolys()==self.mesh.GetNumberOfPolys()
                        and vtkSelectEnclosedPoints.IsSurfaceClosed(repaired)):
                    solid_mesh=repaired
                    self.collision_mode="REPAIRED_SOLID"
        self.locators=[]
        for checked in [self.mesh]+([solid_mesh] if self.collision_mode=="REPAIRED_SOLID" else []):
            locator=vtkStaticCellLocator();locator.SetDataSet(checked);locator.BuildLocator()
            self.locators.append(locator)
        self.inside=None
        if solid_mesh is not None:
            self.inside=vtkSelectEnclosedPoints();self.inside.Initialize(solid_mesh)

    def close(self):
        if self.inside is not None:
            self.inside.Complete()
            self.inside=None

    def free(self, center, radius, check_inside=False):
        from vtkmodules.vtkCommonCore import reference
        delta=np.maximum(np.maximum(self.lo-center,center-self.hi),0.)
        if np.linalg.norm(delta)>radius:
            return True
        for locator in self.locators:
            closest=[0.,0.,0.];cell=reference(-1);sub=reference(0);dist2=reference(float("inf"))
            locator.FindClosestPoint(center,closest,cell,sub,dist2)
            d2=float(dist2)
            if int(cell)<0 or not math.isfinite(d2) or d2<=radius*radius:
                return False
        # An open mesh has no reliable interior. Its surface-only preview
        # remains explicitly unvalidated for containment and execution.
        return self.inside is None or not check_inside or not bool(self.inside.IsInsideSurface(center))


def interpolate_poses(controls, spacing, angular_step=math.radians(5), max_samples=20000):
    """Include both endpoints and enforce maximum translation and rotation step."""
    if not math.isfinite(spacing) or spacing<=0 or angular_step<=0:
        raise ValueError("Invalid waypoint resolution.")
    positions,quats=[],[]
    for (a,qa),(b,qb) in zip(controls[:-1],controls[1:]):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        qa,qb=Rotation.from_quat(qa),Rotation.from_quat(qb)
        if a.shape!=(3,) or b.shape!=(3,) or not np.all(np.isfinite([a,b])):
            raise ValueError("Invalid transfer position.")
        angle=(qa.inv()*qb).magnitude()
        count=max(1,math.ceil(np.linalg.norm(b-a)/spacing),math.ceil(angle/angular_step))
        if len(positions)+count+1>max_samples:
            raise ValueError("Transfer preview exceeds the sampling budget.")
        t=np.linspace(0,1,count+1)
        p=a+(b-a)*t[:,None]
        q=Slerp([0,1],Rotation.concatenate([qa,qb]))(t).as_quat()
        offset=1 if positions else 0
        positions.extend(p[offset:]);quats.extend(q[offset:])
    return np.asarray(positions),np.asarray(quats)


def swept_clear(controls, mesh, spheres, clearance, spacing, deadline):
    """Cover continuous swept cylinders using sampled spheres + motion bound.

    Each center between samples moves at most translation plus lever-arm times
    angular motion. Inflate sample spheres by half the maximum adjacent bound;
    if those spheres miss the surface, the entire interpolated sweep misses it.
    Test the initial centers for solid containment as well.
    """
    extent=float(np.max(spheres[:,0]))
    step=min(spacing,2.)
    angle_step=min(math.radians(2),1./max(extent,1.))
    p,q=interpolate_poses(controls,step,angle_step)
    r=Rotation.from_quat(q)
    movement=np.linalg.norm(np.diff(p,axis=0),axis=1)+extent*(r[:-1].inv()*r[1:]).magnitude()
    allowance=np.zeros(len(p))
    allowance[:-1]=movement/2
    allowance[1:]=np.maximum(allowance[1:],movement/2)
    axes=r.as_matrix()[:,:,2]
    for i,(pos,axis) in enumerate(zip(p,axes)):
        if time.monotonic()>deadline:
            raise TimeoutError("Transfer preview collision-check budget exceeded.")
        for along,radius in spheres:
            if not mesh.free(pos-axis*along,radius+clearance+allowance[i],check_inside=i==0):
                return False
    return True


def outside_point(p,direction,lo,hi):
    """Withdraw along the tool axis to beyond the expanded product box."""
    if np.any(p<lo) or np.any(p>hi):
        return p.copy()
    distances=[((hi[i] if d>0 else lo[i])-p[i])/d
               for i,d in enumerate(direction) if abs(d)>1e-10]
    return p+direction*(min(distances)+1.)


def avoids_box(a,b,lo,hi):
    """Reject segments entering the closed inner box (outer-corner paths clear it)."""
    enter,exit=0.,1.
    for x,d,l,h in zip(a,b-a,lo,hi):
        if abs(d)<1e-12:
            if x<l or x>h:return True
        else:
            u,v=sorted(((l-x)/d,(h-x)/d))
            enter,exit=max(enter,u),min(exit,v)
            if enter>exit:return True
    return False


def outside_route(a,b,lo,hi, *, edge_samples=False):
    """Shortest visibility-graph polyline outside the clearance box.

    Additional edge nodes let routes cross a box face near the endpoints'
    heights rather than taking an unnecessary trip to a distant corner.
    """
    if avoids_box(a,b,lo,hi):
        return [a,b]
    pad=1.
    lower,upper=lo-pad,hi+pad
    corners=[np.asarray(p) for p in itertools.product(*zip(lower,upper))]
    nodes=[a,b,*corners]
    if edge_samples:
        for axis in range(3):
            others=[i for i in range(3) if i != axis]
            values=np.unique(np.clip([a[axis],b[axis],(a[axis]+b[axis])/2],
                                     lower[axis],upper[axis]))
            for fixed in itertools.product(*[(lower[i],upper[i]) for i in others]):
                for value in values:
                    point=np.empty(3)
                    point[axis]=value
                    point[others]=fixed
                    if lower[axis]+1e-8 < value < upper[axis]-1e-8:
                        nodes.append(point)
    best={0:0.};queue=[(0.,0,[])]
    while queue:
        cost,index,path=heapq.heappop(queue)
        if cost>best[index]+1e-9:continue
        if index==1:return [nodes[i] for i in path+[1]]
        for j,point in enumerate(nodes):
            if j==index or not avoids_box(nodes[index],point,lo,hi):continue
            new=cost+float(np.linalg.norm(nodes[index]-point))
            if new<best.get(j,math.inf):
                best[j]=new;heapq.heappush(queue,(new,j,path+[index]))
    return None


def rounded_polyline(points, radius, spacing):
    """Sample tangent quadratic fillets, preserving the two end positions."""
    unique = []
    for p in points:
        p = np.asarray(p, dtype=float)
        if not unique or np.linalg.norm(p-unique[-1]) > 1e-8:
            unique.append(p)
    if len(unique) < 3:
        return unique
    out = [unique[0]]
    for a, b, c in zip(unique, unique[1:], unique[2:]):
        incoming, outgoing = b-a, c-b
        l0, l1 = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        trim = min(radius, .25*l0, .25*l1)
        x = b-incoming/l0*trim
        y = b+outgoing/l1*trim
        n = max(8, math.ceil(2*trim/min(spacing, 2.)))
        for t in np.linspace(0., 1., n+1):
            out.append((1-t)**2*x+2*t*(1-t)*b+t*t*y)
    out.append(unique[-1])
    return out


def plan_transfer(start,end,mesh,profile,spacing_mm,budget_s=8., *,
                  start_hole=False,end_hole=False):
    """Check direct motion or a rounded exterior route with axial bore motion."""
    p0,q0=start;p1,q1=end
    p0,p1=np.asarray(p0,dtype=float),np.asarray(p1,dtype=float)
    q0,q1=Rotation.from_quat(q0).as_quat(),Rotation.from_quat(q1).as_quat()
    if not np.all(np.isfinite([p0,p1])) or p0.shape!=(3,) or p1.shape!=(3,):
        raise ValueError("Invalid transfer endpoints.")
    if not math.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("Invalid waypoint resolution.")
    spheres,clearance=gun_spheres(profile,getattr(mesh,"mm_per_unit",1.))
    deadline=time.monotonic()+budget_s
    direct=[(p0,q0),(p1,q1)]
    if not (start_hole or end_hole) and swept_clear(direct,mesh,spheres,clearance,spacing_mm,deadline):
        p,q=interpolate_poses(direct,spacing_mm)
        return TransferPreview(p,q,"DIRECT",collision_mode=mesh.collision_mode)
    extent=float(np.max(spheres[:,0]+spheres[:,1]))+clearance+4.
    lo,hi=mesh.lo-extent,mesh.hi+extent
    d0=-Rotation.from_quat(q0).as_matrix()[:,2]
    d1=-Rotation.from_quat(q1).as_matrix()[:,2]
    # Always preserve the complete conservative axial withdrawal/insertion
    # for hole-method poses. A non-hole path can try tighter exterior boxes,
    # but only the same full swept-sprayer test can accept those candidates.
    method="HOLE_AXIS_TRANSFER" if start_hole or end_hole else "OUTSIDE_PRODUCT_DETOUR"
    best=None
    best_length=math.inf

    def evaluate_box(box_lo,box_hi,lead,edge_samples):
        nonlocal best,best_length
        a=outside_point(p0,d0,box_lo,box_hi)
        b=outside_point(p1,d1,box_lo,box_hi)
        axial_length=float(np.linalg.norm(a-p0)+np.linalg.norm(b-p1))
        if axial_length+np.linalg.norm(b-a) >= best_length-1e-8:
            return
        # If an endpoint is already outside the chosen envelope it has no
        # protected axial leg to blend into. Avoid artificial backtracking.
        lead_a=0. if edge_samples and np.linalg.norm(a-p0)<1e-8 else lead
        lead_b=0. if edge_samples and np.linalg.norm(b-p1)<1e-8 else lead
        a2=a+lead_a*d0
        b2=b+lead_b*d1
        if not avoids_box(a,a2,box_lo,box_hi): a2=a
        if not avoids_box(b,b2,box_lo,box_hi): b2=b
        path=outside_route(a2,b2,box_lo,box_hi,edge_samples=edge_samples)
        if path is None:
            return
        # A tighter box must also pass its own straight axial legs.
        for controls in ([(p0,q0),(a,q0)],[(b,q1),(p1,q1)]):
            if not swept_clear(controls,mesh,spheres,clearance,spacing_mm,deadline):
                return
        for radius in (20.,10.,5.,2.):
            if time.monotonic()>deadline:
                raise TimeoutError("Transfer preview distance-search budget exceeded.")
            outer=rounded_polyline([a,*path,b],radius,spacing_mm)
            lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(outer,axis=0),axis=1))]
            distance=axial_length+float(lengths[-1])
            if distance >= best_length-1e-8:
                continue
            if lengths[-1]>1e-8:
                rotations=Slerp([0,1],Rotation.from_quat([q0,q1]))(
                    lengths/lengths[-1]).as_quat()
                middle=list(zip(outer,rotations))
            else:
                middle=[(a,q0),(a,q1)]
            controls=[(p0,q0),*middle,(p1,q1)]
            # Every improvement must pass the exact same continuous swept
            # geometry test, with original gun shape and clearance.
            if swept_clear(controls,mesh,spheres,clearance,spacing_mm,deadline):
                p,q=interpolate_poses(controls,spacing_mm)
                best=TransferPreview(p,q,method,collision_mode=mesh.collision_mode)
                best_length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())

    try:
        # Establish the existing validated solution first. This ensures the
        # distance optimization cannot make an existing completed preview longer.
        evaluate_box(lo,hi,20.,False)
        # Try shorter tangent leads and face-height-aware visibility paths.
        # The full conservative envelope is mandatory for hole transitions.
        for lead in (2.,5.,10.,20.):
            if time.monotonic()>deadline:
                raise TimeoutError("Transfer preview distance-search budget exceeded.")
            evaluate_box(lo,hi,lead,True)
        if not (start_hole or end_hole):
            # Explore less conservative routing envelopes only for exterior
            # transitions. They are NOT collision margins; actual clearance
            # remains unchanged and is checked on the final interpolant.
            for scale in (.5,.25):
                margin=max(clearance+4.,extent*scale)
                for lead in (2.,10.):
                    if time.monotonic()>deadline:
                        raise TimeoutError("Transfer preview distance-search budget exceeded.")
                    evaluate_box(mesh.lo-margin,mesh.hi+margin,lead,True)
    except TimeoutError:
        if best is None:
            raise
        # Never discard an already validated path merely because a shorter
        # candidate could not be checked before the deadline.
    return best
