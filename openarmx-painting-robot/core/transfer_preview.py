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


def transfer_endpoints(records, first, second):
    """Only connect the end of a group to the next group's start, in route order."""
    if first is None or not (0 <= first < second < len(records)):
        raise ValueError("Select a group's end first, then Ctrl-click the next group's start.")
    def on(r):
        return bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0))
    def group(r):
        return int(r.get("group_id", int(r.get("stroke_id", 0))+1))
    a, b = records[first], records[second]
    if not on(a) or not on(b) or group(a) == group(b):
        raise ValueError("Select endpoints of two different painting groups.")
    if any(on(r) for r in records[first+1:second]):
        raise ValueError("Transfer previews connect consecutive painting groups only.")
    if any(on(r) and group(r)==group(a) for r in records[first+1:]):
        raise ValueError("The first selected point must be the end of its painting group.")
    if any(on(r) and group(r)==group(b) for r in records[:second]):
        raise ValueError("The second selected point must be the start of its painting group.")
    if any(int(r.get("_repeat_count",1)) != 1 for r in records
           if on(r) and group(r) in (group(a),group(b))):
        raise ValueError("Use single-pass groups for explicit transfer previews.")
    return first, second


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
    """Closest-surface and solid-interior queries on a closed CAD mesh, in mm."""
    def __init__(self, surface, mm_per_unit):
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
        from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkTriangleFilter
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints
        if surface is None or not math.isfinite(mm_per_unit) or mm_per_unit <= 0:
            raise ValueError("A product mesh and valid CAD units are required.")
        self.mm_per_unit=mm_per_unit
        transform=vtkTransform();transform.Scale(mm_per_unit,mm_per_unit,mm_per_unit)
        scale=vtkTransformPolyDataFilter();scale.SetTransform(transform);scale.SetInputData(surface)
        clean=vtkCleanPolyData();clean.SetInputConnection(scale.GetOutputPort())
        triangles=vtkTriangleFilter();triangles.SetInputConnection(clean.GetOutputPort());triangles.Update()
        self.mesh=triangles.GetOutput()
        if self.mesh.GetNumberOfCells()==0 or not vtkSelectEnclosedPoints.IsSurfaceClosed(self.mesh):
            raise ValueError("Product mesh must be closed for solid collision checking; no transfer preview created.")
        bounds=np.asarray(self.mesh.GetBounds(),dtype=float).reshape(3,2)
        if not np.all(np.isfinite(bounds)):
            raise ValueError("Invalid CAD mesh bounds.")
        self.lo,self.hi=bounds[:,0],bounds[:,1]
        self.locator=vtkStaticCellLocator();self.locator.SetDataSet(self.mesh);self.locator.BuildLocator()
        self.inside=vtkSelectEnclosedPoints();self.inside.Initialize(self.mesh)

    def close(self):
        self.inside.Complete()

    def free(self, center, radius, check_inside=False):
        from vtkmodules.vtkCommonCore import reference
        delta=np.maximum(np.maximum(self.lo-center,center-self.hi),0.)
        if np.linalg.norm(delta)>radius:
            return True
        closest=[0.,0.,0.];cell=reference(0);sub=reference(0);dist2=reference(0.)
        self.locator.FindClosestPoint(center,closest,cell,sub,dist2)
        d2=float(dist2)
        if int(cell)<0 or not math.isfinite(d2) or d2<=radius*radius:
            return False
        return not check_inside or not bool(self.inside.IsInsideSurface(center))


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


def outside_route(a,b,lo,hi):
    pad=1.
    corners=[np.asarray(p) for p in itertools.product(*zip(lo-pad,hi+pad))]
    nodes=[a,b,*corners]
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


def plan_transfer(start,end,mesh,profile,spacing_mm,budget_s=8.):
    """Try direct interpolation, then withdraw, route outside box, and approach."""
    p0,q0=start;p1,q1=end
    p0,p1=np.asarray(p0,dtype=float),np.asarray(p1,dtype=float)
    q0,q1=Rotation.from_quat(q0).as_quat(),Rotation.from_quat(q1).as_quat()
    if not np.all(np.isfinite([p0,p1])) or p0.shape!=(3,) or p1.shape!=(3,):
        raise ValueError("Invalid transfer endpoints.")
    spheres,clearance=gun_spheres(profile,getattr(mesh,"mm_per_unit",1.))
    deadline=time.monotonic()+budget_s
    direct=[(p0,q0),(p1,q1)]
    if swept_clear(direct,mesh,spheres,clearance,spacing_mm,deadline):
        p,q=interpolate_poses(direct,spacing_mm)
        return TransferPreview(p,q,"DIRECT")
    extent=float(np.max(spheres[:,0]+spheres[:,1]))+clearance+4.
    lo,hi=mesh.lo-extent,mesh.hi+extent
    a=outside_point(p0,-Rotation.from_quat(q0).as_matrix()[:,2],lo,hi)
    b=outside_point(p1,-Rotation.from_quat(q1).as_matrix()[:,2],lo,hi)
    path=outside_route(a,b,lo,hi)
    if path is None:return None
    # Keep insertion orientation during withdrawal and approach; rotate only
    # outside the expanded box. A duplicate-position control means rotation in place.
    controls=[(p0,q0),(a,q0),(a,q1),*[(p,q1) for p in path[1:]],(p1,q1)]
    if not swept_clear(controls,mesh,spheres,clearance,spacing_mm,deadline):
        return None
    p,q=interpolate_poses(controls,spacing_mm)
    return TransferPreview(p,q,"OUTSIDE_PRODUCT_DETOUR")
