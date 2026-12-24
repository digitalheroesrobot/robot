"""Actual world-X compression of continuous side-surface paths.

The unchanged original CAD target and orientation of every dense waypoint
remain coverage requirements. New product-relative nozzle coordinates are
computed from the *same* arc-length conveyor clock used by AT2/AT4.
"""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from core.atx_side_continuous import _arc, verify_chain


def projected_clock(xyz, travel_mm, alpha):
    """Return X offsets relative to baseline center and normalized arrival arc.

    For alpha=1, the moving-world nozzle X is exactly fixed. For a partial
    projection x'_i=(1-alpha)x_i+alpha*(B-start-D*f_i), the segment length
    solves l^2=((1-alpha)dx-alpha*D*l/L)^2+dy^2+dz^2.
    Recompute the clock analytically, not from the old timestamps.
    """
    xyz=np.asarray(xyz,float)
    d=np.diff(xyz,axis=0)
    yz=np.linalg.norm(d[:,1:],axis=1)
    if len(d)==0 or not np.isfinite(d).all() or not 0<=alpha<=1:return None
    if alpha==1.:
        length=float(yz.sum())
        if length<=1e-8 or np.any(yz<=1e-8):return None
        fractions=np.r_[0.,np.cumsum(yz)]/length
        return -travel_mm*fractions,fractions
    a=(1-alpha)*d[:,0]
    b=yz
    if alpha==0.:
        lens=np.hypot(a,b)
    else:
        def lengths(k):
            root=np.sqrt(a*a+(1-k*k)*b*b)
            # Stable positive root, avoiding cancellation for a>=0.
            return np.where(a>=0,(a*a+b*b)/np.maximum(root+k*a,1e-30),
                            (root-k*a)/(1-k*k))
        goal=alpha*travel_mm
        upper=1.-1e-10
        if upper*lengths(upper).sum()<goal:return None
        k=brentq(lambda k:k*lengths(k).sum()-goal,0.,upper,xtol=1e-13)
        lens=lengths(k)
    if np.any(lens<=1e-8) or not np.isfinite(lens).all():return None
    fractions=np.r_[0.,np.cumsum(lens)]/lens.sum()
    # Baseline center is added separately. The old local X contribution
    # retains a (1-alpha) fraction rather than being visually flattened.
    return (1-alpha)*xyz[:,0]-alpha*travel_mm*fractions,fractions


def target_covered(original, nozzle, witness, search, profile):
    """Original selected CAD point must remain in the visible spray cone."""
    target=np.asarray(original["surface_mm"],float)
    face=int(original["face"])
    if not 0<=face<len(search.ok) or not search.ok[face] or search.labels[face]!=original["surface_id"]:
        return False
    # Unchanged center-ray hit is already checked by witness().
    if np.linalg.norm(target-witness["surface_mm"])<=1e-6:return True
    cone=profile.get("spray_cone_angle_deg")
    if cone is None or not np.isfinite(cone) or not 0<float(cone)<150:return False
    origin=np.asarray(nozzle,float)
    axis=Rotation.from_quat(original["quat_xyzw"]).as_matrix()[:,2]
    delta=target-origin;axial=float(delta@axis)
    if axial<=0:return False
    radius=axial*math.tan(math.radians(float(cone)/2))
    if np.linalg.norm(delta-axial*axis)>radius+1e-8:return False
    if axial>getattr(search,"maximum",float(profile["standoff_mm"]))/math.cos(math.radians(float(cone)/2))+1e-8:return False
    if -delta@search.normal[face]<=0:return False
    surface=getattr(search,"surface",None)
    if surface is None or not hasattr(surface,"visible"):return False
    return bool(surface.visible(origin,np.asarray([target]))[0])


def audit_fixed_baseline(part, points, search, profile, product, conveyor, stop=lambda:None):
    """Recheck coverage and actual full-window world-X path at Finish."""
    metadata=part.get("fixed_baseline")
    if metadata is None:raise ValueError("Side route lacks a fixed-baseline certificate; optimize again")
    originals=part["fixed_baseline_source_points"]
    if len(originals)!=len(points):raise ValueError("Fixed-baseline source waypoint count changed")
    xyz=np.asarray([p["nozzle_mm"] for p in points],float)
    original=np.asarray([p["nozzle_mm"] for p in originals],float)
    rotation=np.asarray(product,float)[:3,:3]
    if not np.allclose(rotation,metadata["product_rotation"],rtol=0,atol=1e-8):
        raise ValueError("Product orientation changed; reoptimize fixed baseline")
    # Only World X changes. Y/Z and orientation are not silently altered.
    if not np.allclose(((xyz-original)@rotation.T)[:,1:],0.,rtol=0,atol=1e-6):
        raise ValueError("Fixed-baseline Y/Z geometry changed")
    for p,ref in zip(points,originals):
        stop()
        if (p.get("atx_pose_ids",[])!=ref.get("atx_pose_ids",[]) or
                not np.allclose(p["quat_xyzw"],ref["quat_xyzw"],rtol=0,atol=1e-6)):
            raise ValueError("Fixed-baseline waypoint identity or orientation changed")
        old=search.witness(ref["nozzle_mm"],ref["quat_xyzw"])
        if old is None or np.linalg.norm(np.asarray(old["surface_mm"])-ref["surface_mm"])>1e-4:
            raise ValueError("Original fixed-baseline CAD target changed")
        w=search.witness(p["nozzle_mm"],p["quat_xyzw"])
        if (w is None or np.linalg.norm(np.asarray(w["surface_mm"])-p["surface_mm"])>1e-4
                or not target_covered(ref,p["nozzle_mm"],w,search,profile)):
            raise ValueError("Fixed-baseline waypoint lost its visible CAD spray coverage")
    if any(search.segment(a,b) is None for a,b in zip(points,points[1:])):
        raise ValueError("Fixed-baseline connecting path is blocked")
    arc=_arc(points)
    duration=(part["end_x_m"]-part["start_x_m"])/conveyor
    if (arc[-1]<=1e-8 or np.any(np.diff(arc)<=1e-8)
            or not math.isclose(arc[-1]/part["speed_mm_s"],duration,abs_tol=1e-7)):
        raise ValueError("Fixed-baseline conveyor clock changed")
    world=xyz@rotation[0]+1000.*(part["start_x_m"]+conveyor*arc/part["speed_mm_s"])
    center=float(metadata["world_x_m"])*1000.
    half=float(metadata["half_width_mm"])
    if not (0<half<=500 and np.max(np.abs(world-center))<=half+1e-6):
        raise ValueError("Actual compensated path leaves the fixed vertical baseline corridor")
    verify_chain(part,points,conveyor)
    return world


def fit_fixed_baseline(part, points, search, profile, product, conveyor, maximum, corridor_mm, stop):
    """Choose strongest feasible compression, then minimum actual deviation.

    No original targets are removed. If not even a bounded deviation can
    preserve all target hits, return None rather than widening the corridor.
    """
    source=list(points)
    xyz=np.asarray([p["nozzle_mm"] for p in source],float)
    rotation=np.asarray(product,float)[:3,:3]
    world=xyz@rotation.T
    start,end=part["start_x_m"],part["end_x_m"]
    duration=(end-start)/conveyor
    if duration<=0 or len(source)<2:return None
    travel=1000.*(end-start)
    proposals=[]
    # Exact first, then small departures. No arbitrary minimum painting speed
    # or gap; each computed path consumes the full selected window.
    for alpha in (1.,.95,.9,.8,.7,.6,.5,.4,.3,.2,.1,0.):
        stop()
        if alpha and profile.get("spray_cone_angle_deg") is None:continue
        result=projected_clock(world,travel,alpha)
        if result is None:continue
        relative,fractions=result
        original_world=world[:,0]+1000.*start+travel*fractions
        midpoint=(original_world.min()+original_world.max())/2
        centers=(midpoint,float(original_world[0]),float(np.median(original_world))) if alpha else (midpoint,)
        for center in dict.fromkeys(centers):
            x=relative+alpha*(center-1000.*start)
            candidate_world=x+1000.*start+travel*fractions
            deviation=float(np.max(np.abs(candidate_world-center)))
            if deviation>corridor_mm+1e-7:continue
            candidate=world.copy();candidate[:,0]=x
            local=candidate@rotation
            length=float(np.linalg.norm(np.diff(local,axis=0),axis=1).sum())
            speed=length/duration
            if not 0<speed<=maximum+1e-7:continue
            # Audit arc fractions explicitly: projected_clock must match the
            # AT4 uniform product-relative arclength convention exactly.
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(local,axis=0),axis=1))]
            if np.any(np.diff(arc)<=1e-8) or not np.allclose(arc/length,fractions,rtol=0,atol=1e-8):continue
            shift=float(np.max(np.linalg.norm(local-xyz,axis=1)))
            proposals.append((deviation,shift,-alpha,center,local,length,speed))
    proposals.sort(key=lambda p:(round(p[0],7),*p[1:4]))
    for deviation,shift,negative_alpha,center,local,length,speed in proposals:
        stop()
        result=dict(part,length_mm=length,speed_mm_s=speed,window_s=duration,painting_time_s=duration,
                    fixed_baseline=dict(world_x_m=center/1000.,half_width_mm=float(corridor_mm),
                        max_deviation_mm=deviation,max_tcp_shift_mm=shift,compression=-negative_alpha,
                        product_rotation=rotation.tolist()),
                    fixed_baseline_source_points=source)
        # Original anchor availability still describes the old poses; validate
        # their new arrival clock, and leave shifted TCP IK to fresh AT2/AT4.
        try:
            shifted=[]
            for ref,point in zip(source,local):
                stop()
                w=search.witness(point,ref["quat_xyzw"])
                if w is None or not target_covered(ref,point,w,search,profile):break
                shifted.append(dict(w,nozzle_mm=point.tolist(),quat_xyzw=list(ref["quat_xyzw"]),
                                    atx_pose_ids=list(ref.get("atx_pose_ids",[]))))
            else:
                result["connected_points"]=shifted
                result["baseline_first"]=True
                if shift>1e-6:result["stationary_start_checked"]=False
                audit_fixed_baseline(result,shifted,search,profile,product,conveyor,stop)
                return result
        except ValueError:
            continue
    return None
