"""Path-preserving candidate retiming and sampled controller-path validation.

All joints use radians and TCP geometry uses metres. No ROS dependencies.
Strict retime preserves requested cruise speed. The explicit adaptive policy
may use a bounded 100–150 mm/s cruise profile, never relaxed joint limits.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline, BPoly, PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp


STANDARD_PAINT_SPEED_M_S = 0.15


class PlanRejected(ValueError):
    pass


def clean_positions(points):
    q = np.asarray(points, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
        raise PlanRejected("Invalid seven-joint path")
    return q[np.r_[True,np.max(np.abs(np.diff(q,axis=0)),axis=1)>1e-10]]


def _profile(t, duration, ramp, speed):
    """Continuous acceleration, zero endpoint velocity; sinusoidal ramps."""
    elapsed = np.minimum(t, duration-t)
    a = np.minimum(elapsed/ramp, 1.)
    v = speed*.5*(1-np.cos(np.pi*a))
    acc = np.where(elapsed < ramp, speed*.5*np.pi/ramp*np.sin(np.pi*a), 0.)
    acc = np.where(t<=duration*.5,acc,-acc)
    progress = np.where(t<ramp, speed*.5*(t-ramp/np.pi*np.sin(np.pi*t/ramp)),
                        speed*(t-ramp*.5))
    tail = duration-t
    progress = np.where(t>duration-ramp,
        speed*(duration-ramp)-speed*.5*(tail-ramp/np.pi*np.sin(np.pi*tail/ramp)),progress)
    return progress,v,acc


def _ramp_shape(u, smooth):
    u=np.clip(np.asarray(u,float),0.,1.)
    if smooth:
        # Quintic speed ramp: acceleration AND jerk vanish at its ends.
        return (u**4*(2.5+u*(-3.+u)),u**3*(10.+u*(-15.+6*u)),
                30*u**2*(1-u)**2)
    return (.5*(u-np.sin(np.pi*u)/np.pi),.5*(1-np.cos(np.pi*u)),
            .5*np.pi*np.sin(np.pi*u))


def asymmetric_paint_profile(t,length,speed,start_ramp,end_ramp,*,smooth=True):
    """Independent start/end ramps, exactly requested cruise speed and distance."""
    t=np.asarray(t,float)
    duration=length/speed+.5*(start_ramp+end_ramp)
    tail=duration-t
    x,v,a=_ramp_shape(t/start_ramp,smooth)
    y,w,b=_ramp_shape(tail/end_ramp,smooth)
    leading=t<start_ramp
    trailing=tail<end_ramp
    pos=np.where(leading,speed*start_ramp*x,speed*(t-.5*start_ramp))
    pos=np.where(trailing,length-speed*end_ramp*y,pos)
    vel=np.where(leading,speed*v,np.where(trailing,speed*w,speed))
    acc=np.where(leading,speed*a/start_ramp,np.where(trailing,-speed*b/end_ramp,0.))
    return pos,vel,acc


def _paint_knot_times(s,speed,first,last,smooth):
    """Vectorized monotonic inverse of the independent ramp profile."""
    s=np.asarray(s,float)
    total=s[-1]
    duration=total/speed+.5*(first+last)
    out=s/speed+.5*first
    def invert(fraction):
        low=np.zeros_like(fraction); high=np.ones_like(fraction)
        for _ in range(40):
            mid=.5*(low+high)
            if smooth:
                value=mid**4*(2.5+mid*(-3.+mid))
            else:
                value=.5*(mid-np.sin(np.pi*mid)/np.pi)
            low=np.where(value<fraction,mid,low)
            high=np.where(value<fraction,high,mid)
        return .5*(low+high)
    leading=s<.5*speed*first; trailing=total-s<.5*speed*last
    out[leading]=first*invert(s[leading]/(speed*first))
    out[trailing]=duration-last*invert((total-s[trailing])/(speed*last))
    out[0],out[-1]=0.,duration
    return out


def _controller_spline(path, times, progress, speed, accel, length):
    """Construct the exact controller polynomial from a geometric path and time law.

    Both timing policies use the same chain rule and rest-to-rest endpoints;
    the caller must still certify the complete polynomial against live limits.
    """
    u=np.clip(progress,0.,length)
    u[0],u[-1]=0.,length
    speed[0]=speed[-1]=accel[0]=accel[-1]=0.
    pos=path(u)
    tangent=path(u,1)
    vel=tangent*speed[:,None]
    acc=path(u,2)*speed[:,None]**2+tangent*accel[:,None]
    return pos,vel,acc,BPoly.from_derivatives(times,np.stack((pos,vel,acc),axis=1))


def _high_speed_paint_retime(path,s,model,velocity,acceleration,speed,jerk,mode, *, short_stroke=False):
    """Bounded high-speed timing search without reordering or moving joint knots."""
    length=float(s[-1]); cruise_time=length/speed
    if cruise_time<=(.003 if short_stroke else .025):
        raise PlanRejected("Insufficient distance for high-speed ramps")
    fractions=(.035,.06,.10,.16,.24,.35,.50,.70,.90,1.15,1.40,1.65)
    floor=max(.001,min(.025,.035*cruise_time)) if short_stroke else .025
    ramps=np.unique(np.maximum(floor,np.asarray(fractions)*cruise_time))
    pairs=sorted([(a,b) for a in ramps for b in ramps if a+b<=1.8*cruise_time],
                 key=lambda ab:(sum(ab),abs(ab[0]-ab[1])))
    # At high speed, use independent ramps to spend available time where the
    # arm needs it. Prefer jerk-continuous quintic ramps over cosine ramps
    # at comparable duration, with the same full polynomial certification.
    grid=np.unique(np.r_[s,(s[:-1]+s[1:])*.5])
    deriv=path(grid,1); second=path(grid,2)
    last_error="No high-speed asymmetric ramp met dynamic limits"
    best=None
    for first,last in pairs:
        duration=length/speed+.5*(first+last)
        if best is not None and duration>best["duration"]*1.05+1e-9:
            return best
        for smooth in (True,False):
            # Quick necessary test at spatial collocation points, before
            # constructing the expensive controller polynomial.
            gt=_paint_knot_times(grid,speed,first,last,smooth)
            _,gv,ga=asymmetric_paint_profile(gt,length,speed,first,last,smooth=smooth)
            if (np.any(np.abs(deriv*gv[:,None])>velocity+1e-9) or
                    np.any(np.abs(second*gv[:,None]**2+deriv*ga[:,None])>acceleration+1e-9)):
                continue
            duration=length/speed+.5*(first+last)
            if duration>.02*30000:
                raise PlanRejected("Trajectory exceeds simulation sample budget")
            knots=_paint_knot_times(s,speed,first,last,smooth)
            # Required breakpoints are kept; add uniform samples only when
            # well separated to avoid ill-conditioned tiny spline intervals.
            extra=[(first+duration-last)*.5] if short_stroke else []
            mandatory=np.unique(np.round(np.r_[knots,first,duration-last,extra]*1e9).astype(np.int64))
            period=.002 if short_stroke else .01
            count=max(2,int(math.ceil(duration/period)))+1
            if count>30001:
                raise PlanRejected("Trajectory exceeds simulation sample budget")
            uniform=np.round(np.linspace(0.,duration,count)*1e9).astype(np.int64)
            insert=np.searchsorted(mandatory,uniform)
            gap=np.minimum(np.abs(uniform-mandatory[np.clip(insert-1,0,len(mandatory)-1)]),
                           np.abs(uniform-mandatory[np.clip(insert,0,len(mandatory)-1)]))
            times=np.union1d(mandatory,uniform[gap>=200000])/1e9
            if len(times)>30001:
                raise PlanRejected("Trajectory exceeds simulation sample budget")
            u,v,a=asymmetric_paint_profile(np.clip(times,0.,duration),length,speed,first,last,smooth=smooth)
            pos,vel,acc,spline=_controller_spline(path,times,u,v,a,length)
            try:
                validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk,
                                subdivide_derivatives=True)
            except PlanRejected as exc:
                last_error=str(exc); continue
            candidate={"times":times,"positions":pos,"velocities":vel,"accelerations":acc,
                    "spline":spline,"ramp":first,"ramp_end":last,"duration":times[-1],
                    "cruise_speed":speed,"paint":True,"path_mode":mode,
                    "speed_profile":"ASYMMETRIC_QUINTIC" if smooth else "ASYMMETRIC_COSINE"}
            if smooth:
                return candidate
            if best is None:
                best=candidate
    if best is not None:
        return best
    raise PlanRejected(last_error+"; requested painting speed preserved")


def _bounded_joint_path(s,q):
    """C2 quintics through the exact knots, with bounded Bernstein hulls.

    PCHIP supplies local tangent directions. Limit each tangent so all six
    quintic coefficients lie between its adjacent joint positions. Zero
    second derivatives at knots give C2 continuity without clipping joints.
    """
    tangents=PchipInterpolator(s,q,axis=0)(s,1)
    slopes=np.diff(q,axis=0)/np.diff(s)[:,None]
    cap=np.empty_like(q)
    cap[0]=2.5*np.abs(slopes[0]); cap[-1]=2.5*np.abs(slopes[-1])
    cap[1:-1]=2.5*np.minimum(np.abs(slopes[:-1]),np.abs(slopes[1:]))
    tangents=np.clip(tangents,-cap,cap)
    return BPoly.from_derivatives(s,np.stack((q,tangents,np.zeros_like(q)),axis=1))


def retime(points, model, velocity, acceleration, *, paint_speed=None, jerk=None,
           _bounded_path=False, tight_derivatives=False):
    """Fit the selected geometry; validate exact quintic controller interpolation.

    For painting use measured TCP chord lengths, then verify actual TCP speed
    and the reference poses separately. For spray-off transfers choose a slower
    duration if necessary. No claim of globally time-optimal motion.
    """
    q = clean_positions(points)
    if len(q)<2:
        return None
    velocity, acceleration = np.asarray(velocity),np.asarray(acceleration)
    if any(a.shape!=(7,) or not np.isfinite(a).all() or np.any(a<=0)
           for a in (velocity,acceleration)):
        raise PlanRejected("Missing live velocity or acceleration limits")
    if paint_speed is not None:
        invalid=np.argwhere((q<model.lower-1e-9)|(q>model.upper+1e-9))
        if len(invalid):
            knot,joint=invalid[0]
            raise PlanRejected(f"Position limit exceeded at source joint knot {knot+1}, "
                               f"joint {joint+1}; requested painting speed preserved")
        p = np.array([model.fk(x)[0] for x in q])
        lengths = np.linalg.norm(np.diff(p,axis=0),axis=1)
        if np.any(lengths<1e-8):
            raise PlanRejected("Pure rotation/zero TCP translation requires a separately designed stroke")
    else:
        lengths = np.linalg.norm(np.diff(q,axis=0),axis=1)
    s = np.r_[0.,np.cumsum(lengths)]
    path = (_bounded_joint_path(s,q) if _bounded_path else
            CubicSpline(s,q,axis=0,bc_type="natural"))
    length = s[-1]
    if paint_speed is not None:
        if not math.isfinite(paint_speed) or paint_speed<=0:
            raise PlanRejected("Invalid painting speed")
        # Candidate ramp lengths: preserve requested cruise speed, require a
        # nonempty cruise region, and reject rather than silently slowing down.
        ramps = np.geomspace(.025, max(.025,.9*length/paint_speed), 18)
        trials = [(paint_speed,float(r)) for r in ramps if r<length/paint_speed]
    else:
        # Transfer only: progressively lower joint-path speed.
        trials = [(length/d, .3*d) for d in np.geomspace(.25, max(60.,length*30.),24)]
    last_error = "No feasible acceleration ramp"
    position_failed=False
    if paint_speed is not None and paint_speed>STANDARD_PAINT_SPEED_M_S:
        mode="BOUNDED_C2" if _bounded_path else "NATURAL_CUBIC"
        if not _bounded_path and _position_violations(BPoly.from_power_basis(path).c,model.lower,model.upper):
            position_failed=True
        else:
            try:
                return _high_speed_paint_retime(path,s,model,velocity,acceleration,paint_speed,jerk,mode)
            except PlanRejected as exc:
                last_error=str(exc)
    for speed,ramp in trials:
        duration = length/speed+ramp
        n = max(2,int(math.ceil(duration/.02)))
        if n>30000:
            raise PlanRejected("Trajectory exceeds simulation sample budget")
        times = np.linspace(0.,duration,n+1)
        # Incorporate exact spline breakpoints and ramp boundaries in time.
        from scipy.optimize import brentq
        knots = [brentq(lambda t: float(_profile(t,duration,ramp,speed)[0])-x,0.,duration)
                 for x in s[1:-1]]
        times = np.unique(np.round(np.r_[times,knots,ramp,duration-ramp]*1e9).astype(np.int64))/1e9
        times[-1]=round(duration*1e9)/1e9
        u,v,a = _profile(np.clip(times,0.,duration),duration,ramp,speed)
        pos,vel,acc,spline=_controller_spline(path,times,u,v,a,length)
        try:
            validate_bounds(spline, model.lower,model.upper,velocity,acceleration,jerk,
                            subdivide_derivatives=paint_speed is not None and (tight_derivatives or paint_speed>STANDARD_PAINT_SPEED_M_S))
        except PlanRejected as exc:
            last_error=str(exc)
            if last_error.startswith("Position limit exceeded"):
                position_failed=True
                # A real geometric joint overshoot cannot be solved by a
                # different time ramp. Stop wasting trials and try bounded
                # interpolation instead, only for painting.
                if paint_speed is not None and not _bounded_path:
                    if _position_violations(BPoly.from_power_basis(path).c,model.lower,model.upper):
                        break
            continue
        return {"times":times,"positions":pos,"velocities":vel,"accelerations":acc,
                "spline":spline,"ramp":ramp,"duration":times[-1],"cruise_speed":speed,
                "paint":paint_speed is not None,
                "path_mode":"BOUNDED_C2" if _bounded_path else "NATURAL_CUBIC"}
    if paint_speed is not None and position_failed and not _bounded_path:
        try:
            return retime(q,model,velocity,acceleration,paint_speed=paint_speed,jerk=jerk,
                          _bounded_path=True,tight_derivatives=tight_derivatives)
        except PlanRejected as exc:
            last_error+=f"; bounded C2 interpolation rejected: {exc}"
    if paint_speed is not None and paint_speed <= STANDARD_PAINT_SPEED_M_S and not _bounded_path:
        # Preserve the existing standard-speed fast path, including its bounded
        # C2 fallback. Only a rejected paint path reaches the additional timing
        # search. The same 150 mm/s command and live limits are used throughout.
        candidates = []
        if not _position_violations(BPoly.from_power_basis(path).c, model.lower, model.upper):
            candidates.append((path,"NATURAL_CUBIC"))
        candidates.append((_bounded_joint_path(s,q),"BOUNDED_C2"))
        for candidate,mode in candidates:
            try:
                return _high_speed_paint_retime(candidate,s,model,velocity,acceleration,paint_speed,jerk,mode)
            except PlanRejected as exc:
                last_error+=f"; stable asymmetric {mode} rejected: {exc}"
    raise PlanRejected(last_error+"; requested painting speed preserved" if paint_speed is not None else last_error)


MIN_ADAPTIVE_PAINT_SPEED_M_S = .10


def adaptive_minimum(speed):
    """Apply the approved policy only to jobs requesting the standard 150 mm/s."""
    return MIN_ADAPTIVE_PAINT_SPEED_M_S if speed == STANDARD_PAINT_SPEED_M_S else None


def paint_timing_summary(plan):
    """JSON-safe timing diagnostics, not an execution certificate."""
    target = float(plan.get("target_speed", plan["cruise_speed"]))
    summary=dict(profile=plan.get("speed_profile", "SYMMETRIC_COSINE"),
                target_mm_s=target*1000.,
                min_cruise_mm_s=float(plan.get("min_cruise_speed", plan["cruise_speed"]))*1000.,
                max_cruise_mm_s=float(plan.get("max_cruise_speed", plan["cruise_speed"]))*1000.,
                duration_s=float(plan["duration"]))
    if "cruise_reference_knots" in plan:
        summary["cruise_reference_knots"]=plan["cruise_reference_knots"]
    if plan.get("speed_profile") in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE):
        summary["side_source_times_s"]=list(plan["side_source_times_s"])
        summary["side_speed_limit_mm_s"]=float(plan["side_max_speed"])*1000.
        # Store the exact validated C2 guide, not just an average speed or
        # a new interpolation of the selected TCP waypoints.
        for key,name in (("times","side_joint_times_s"),("positions","side_joint_positions_rad"),
                         ("velocities","side_joint_velocities_rad_s"),("accelerations","side_joint_accelerations_rad_s2")):
            summary[name]=np.asarray(plan[key],float).tolist()
    if "paint_window" in plan:
        summary["paint_window_s"]=list(plan["paint_window"])
    return summary


def _adaptive_warp(base, model, velocity, acceleration, jerk, target, minimum):
    """Compress easy parts of a certified minimum-speed spline.

    Clock rate dt/du is a C2 bounded quintic in original time u. Its integral
    defines the new timestamps. Chain-rule velocity/acceleration specify the
    *actual* controller interpolant, which is certified independently.
    """
    u = np.asarray(base["times"])
    duration = float(u[-1])
    baseline = base["spline"]
    cruise_first, cruise_last = base["ramp"], duration-base.get("ramp_end",base["ramp"])
    if cruise_last <= cruise_first:
        raise PlanRejected("No adaptive cruise region")
    # Conservative local rate estimates from full derivative control polygons.
    # Include both neighboring windows so rate changes have room to blend.
    need = np.maximum(np.max(np.abs(baseline.derivative(1).c)/velocity,axis=(0,2)),
                      np.sqrt(np.max(np.abs(baseline.derivative(2).c)/acceleration,axis=(0,2))))
    if jerk is not None:
        need = np.maximum(need,np.cbrt(np.max(np.abs(baseline.derivative(3).c)/jerk,axis=(0,2))))
    # Coarse, bounded number of C2 clock-rate segments, independent of input density.
    grid = np.unique(np.r_[np.linspace(0.,duration,max(2,min(401,int(math.ceil(duration/.25))+1))),
                           cruise_first,cruise_last])
    insert=np.searchsorted(u,grid)
    left=u[np.clip(insert-1,0,len(u)-1)]
    right=u[np.clip(insert,0,len(u)-1)]
    near=np.where(np.abs(grid-left)<np.abs(grid-right),left,right)
    grid=np.unique(np.where(np.abs(grid-near)<.0002,near,grid))
    radius = max(.25, duration/400.)
    rate_floor = minimum/target
    caps = np.array([max(rate_floor,min(1.,1.04*float(np.max(need[
        (u[:-1]<x+radius)&(u[1:]>x-radius)])))) for x in grid])
    # Try progressively less time compression. Never stretch below minimum speed.
    for alpha in (1.,.8,.6,.4,.2):
        rate_nodes = 1.-alpha*(1.-caps)
        rate = BPoly.from_derivatives(grid, np.column_stack((rate_nodes,np.zeros_like(grid),np.zeros_like(grid))))
        clock = rate.antiderivative()
        source_times = np.union1d(u,grid)
        times = np.round((clock(source_times)-clock(0.))*1e9)/1e9
        if np.any(np.diff(times)<=0.) or len(times)>30001:
            continue
        r = rate(source_times)
        rp = rate(source_times,1)
        pos = baseline(source_times)
        vel = baseline(source_times,1)/r[:,None]
        acc = baseline(source_times,2)/r[:,None]**2-baseline(source_times,1)*rp[:,None]/r[:,None]**3
        spline = BPoly.from_derivatives(times,np.stack((pos,vel,acc),axis=1))
        try:
            validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk,
                            subdivide_derivatives=True)
        except PlanRejected:
            continue
        if times[-1]>=duration-1e-6:
            continue
        ramp = float(clock(cruise_first)-clock(0.))
        ramp_end = float(clock(duration)-clock(cruise_last))
        in_cruise = (source_times>=cruise_first)&(source_times<=cruise_last)
        reference = np.clip(minimum/r,minimum,target)
        cruise_grid=np.unique(np.r_[cruise_first,grid[(grid>cruise_first)&(grid<cruise_last)],cruise_last])
        reference_knots=[[float(t),float(speed)*1000.] for t,speed in zip(
            clock(cruise_grid)-clock(0.),np.clip(minimum/rate(cruise_grid),minimum,target))]
        # Reference is a smooth rate law, sampled only for reporting and FK
        # speed checks. All joint bounds apply to the exact new interpolant.
        return dict(times=times,positions=pos,velocities=vel,accelerations=acc,
                    spline=spline,duration=float(times[-1]),ramp=ramp,ramp_end=ramp_end,
                    paint=True,cruise_speed=target,target_speed=target,
                    min_cruise_speed=float(np.min(reference[in_cruise])),
                    max_cruise_speed=float(np.max(reference[in_cruise])),
                    minimum_allowed_speed=minimum,adaptive_reference_times=times,
                    adaptive_reference_speeds=reference,cruise_reference_knots=reference_knots,
                    path_mode=base["path_mode"],speed_profile="ADAPTIVE_LOCAL_C2")
    raise PlanRejected("No bounded local speed increase certified")


def _short_stroke_retime(points,model,velocity,acceleration,speed,jerk,geometry_check=None):
    """Retiming only: no extra paint points or unverified lead-in/out."""
    q=clean_positions(points)
    v,a=np.asarray(velocity),np.asarray(acceleration)
    if (len(q)<2 or any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0) for x in (v,a))
            or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper)
            or not np.isfinite(speed) or speed<=0):
        raise PlanRejected("Invalid short-stroke geometry or live limits")
    lengths=np.linalg.norm(np.diff([model.fk(x)[0] for x in q],axis=0),axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths<1e-8):
        raise PlanRejected("Degenerate short stroke")
    s=np.r_[0.,np.cumsum(lengths)]
    path=CubicSpline(s,q,axis=0,bc_type="natural")
    candidates=[]
    if not _position_violations(BPoly.from_power_basis(path).c,model.lower,model.upper):
        candidates.append((path,"NATURAL_CUBIC"))
    candidates.append((_bounded_joint_path(s,q),"BOUNDED_C2"))
    errors=[]
    for path,mode in candidates:
        try:
            candidate=_high_speed_paint_retime(path,s,model,v,a,speed,jerk,
                                                "SHORT_STROKE_"+mode,short_stroke=True)
            if geometry_check is not None:
                geometry_check(candidate)
            return candidate
        except PlanRejected as exc:
            errors.append(str(exc))
    raise PlanRejected("Short-stroke ramps not certified: "+"; ".join(errors))


def bore_surface_distance(section):
    """Explicit, verified constant axial distance. Legacy plans use TCP speed."""
    distance=section.get("paint_surface_distance_m")
    if distance is None:
        return None
    if (section.get("internal_bore") is not True or isinstance(distance,bool)
            or not isinstance(distance,(int,float)) or not math.isfinite(distance) or distance<.05-1e-9):
        raise PlanRejected("Invalid internal bore surface speed metric")
    return float(distance)


def surface_path_points(poses,distance):
    poses=np.asarray(poses,float)
    return poses[:,:3] if distance is None else poses[:,:3]+distance*Rotation.from_quat(poses[:,3:]).as_matrix()[:,:,2]


class SurfaceSpeedModel:
    """Timing-only FK adapter: measured axial impact point and its Jacobian.
    Never use this adapter for IK or original TCP corridor validation.
    """
    def __init__(self,model,distance):
        self.model,self.distance=model,distance
    def __getattr__(self,name):
        return getattr(self.model,name)
    def fk(self,q):
        p,r,jac,axis_jac=self.model.fk(q)
        return p+self.distance*r[:,2],r,jac+self.distance*axis_jac,axis_jac


class _ArcLengthJointPath:
    """Reparameterize an unchanged joint curve by measured FK arclength."""
    def __init__(self,path,parameter,model):
        # Dense quadrature samples include every original joint knot. The
        # inverse is strictly monotone; ordered Cartesian geometry is
        # independently checked after retiming.
        counts=[max(12,int(math.ceil((b-a)/.00025))) for a,b in zip(parameter,parameter[1:])]
        if sum(counts)>20000:
            raise PlanRejected("TCP arc-length timing exceeds numerical sample budget")
        grids=[np.linspace(a,b,n+1)[:-1] for a,b,n in zip(parameter,parameter[1:],counts)]
        t=np.r_[np.concatenate(grids),parameter[-1]]
        q=path(t); dq=path(t,1)
        g=np.asarray([np.linalg.norm(model.fk(x)[2]@v) for x,v in zip(q,dq)])
        if not np.isfinite(g).all() or np.min(g)<1e-4:
            raise PlanRejected("Cannot invert a stationary TCP arc-length segment")
        length=np.r_[0.,np.cumsum(.5*(g[1:]+g[:-1])*np.diff(t))]
        inverse=CubicSpline(length,t,bc_type=((1,1./g[0]),(1,1./g[-1])))
        # Derivative polynomial must be positive over every interval.
        if np.any(BPoly.from_power_basis(inverse.derivative()).c<=0.):
            raise PlanRejected("Nonmonotone TCP arc-length clock")
        self.path=path
        self.inverse=inverse
        self.knots=length[np.searchsorted(t,parameter)]
        self.length_grid=length
    def __call__(self,u,nu=0):
        t=np.clip(self.inverse(u),self.inverse(self.length_grid[0]),self.inverse(self.length_grid[-1]))
        if nu==0:return self.path(t)
        d=self.inverse(u,1)[...,None]
        if nu==1:return self.path(t,1)*d
        if nu==2:return self.path(t,2)*d**2+self.path(t,1)*self.inverse(u,2)[...,None]
        raise ValueError("Unsupported arc-length path derivative")


def retime_actual_tcp_arc(points,model,velocity,acceleration,*,paint_speed,jerk=None,geometry_check):
    """Exact-speed numerical alternatives; every candidate passes original checks."""
    velocity,acceleration=np.asarray(velocity,float),np.asarray(acceleration,float)
    if any(a.shape!=(7,) or not np.isfinite(a).all() or np.any(a<=0)
           for a in (velocity,acceleration)):
        raise PlanRejected("Missing live velocity or acceleration limits")
    if not math.isfinite(paint_speed) or paint_speed<=0 or not callable(geometry_check):
        raise PlanRejected("Invalid exact TCP arc-length timing request")
    if jerk is not None:
        jerk=np.asarray(jerk,float)
        if jerk.shape!=(7,) or np.isnan(jerk).any() or np.any(jerk<=0):
            raise PlanRejected("Invalid live jerk limits")
    q=clean_positions(points)
    xyz=np.asarray([model.fk(a)[0] for a in q])
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if len(q)<2 or np.any(np.diff(s)<1e-8):
        raise PlanRejected("Degenerate TCP arc-length path")
    if np.any(q<model.lower-1e-9) or np.any(q>model.upper+1e-9):
        raise PlanRejected("TCP arc-length path source knot exceeds position limits")
    errors=[]
    for mode,path in (("NATURAL_CUBIC",CubicSpline(s,q,axis=0,bc_type="natural")),
                      ("BOUNDED_C2",_bounded_joint_path(s,q))):
        try:
            if mode=="NATURAL_CUBIC" and _position_violations(BPoly.from_power_basis(path).c,model.lower,model.upper):
                raise PlanRejected("Joint geometry exceeds position limits")
            arc=_ArcLengthJointPath(path,s,model)
            # Include inverse-map knots to avoid crossing a derivative-polynomial
            # boundary in the controller interpolation; keep exact source knots.
            candidate=_high_speed_paint_retime(arc,arc.length_grid,model,
                np.asarray(velocity),np.asarray(acceleration),paint_speed,jerk,"TCP_ARC_"+mode)
            geometry_check(candidate)
            return candidate
        except PlanRejected as exc:
            errors.append(f"{mode}: {exc}")
    raise PlanRejected("Actual TCP arc-length retiming rejected: "+"; ".join(errors))


SIDE_ADAPTIVE_PROFILE = "SIDE_ADAPTIVE_WINDOW_C2"
SIDE_MAX_SPEED_M_S = .350
EXTERIOR_ADAPTIVE_PROFILE = "EXTERIOR_ADAPTIVE_WINDOW_C2"


def retime_side_window(points, model, velocity, acceleration, *, paint_speed, window,
                       jerk=None, geometry_check, maximum_speed=SIDE_MAX_SPEED_M_S):
    """Side-only fallback: redistribute a fixed conveyor window across a joint path.

    Each candidate interpolates every joint knot exactly, with C2 continuity
    and rest endpoints. Locally demanding intervals get more time, borrowed
    from easier intervals, never from a different group. Only the final
    Bernstein bounds and unchanged geometry/scene checks admit a candidate.
    """
    q=clean_positions(points)
    v,a=np.asarray(velocity,float),np.asarray(acceleration,float)
    j=None if jerk is None else np.asarray(jerk,float)
    if (len(q)<2 or len(q)>2048 or not callable(geometry_check)
            or not np.isfinite([paint_speed,window,maximum_speed]).all()
            or not 0<paint_speed<=maximum_speed<=SIDE_MAX_SPEED_M_S or window<=0
            or any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0) for x in (v,a))
            or (j is not None and (j.shape!=(7,) or np.isnan(j).any() or np.any(j<=0)))
            or np.any(q<model.lower-1e-9) or np.any(q>model.upper+1e-9)):
        raise PlanRejected("Invalid side adaptive window or joint path")
    xyz=np.asarray([model.fk(x)[0] for x in q])
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if not np.isfinite(lengths).all() or lengths.sum()<=1e-8:
        raise PlanRejected("Degenerate side TCP path")
    delta=np.abs(np.diff(q,axis=0))
    # Necessary interval lower bounds: joint displacement and TCP chord.
    floor=np.maximum.reduce((lengths/maximum_speed,np.max(delta/v,axis=1),np.full(len(lengths),.0001)))
    if floor.sum()>=window:
        raise PlanRejected(f"Side adaptive necessary time {floor.sum():.3f}s exceeds {window:.3f}s window")
    def distribute(weights):
        weights=np.maximum(weights,1e-12)
        return floor+(window-float(floor.sum()))*weights/weights.sum()
    errors=[]
    # Multiple deterministic starting clocks: distance-driven and joint-driven.
    for weights in (lengths, np.maximum(lengths,paint_speed*np.max(delta/v,axis=1)),
                    np.sqrt(np.maximum(lengths,1e-8))):
        dt=distribute(weights)
        for _ in range(36):
            t=np.r_[0.,np.cumsum(dt)];t[-1]=window
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0,bc_type=((1,np.zeros(7)),(1,np.zeros(7)))))
            ratios=np.maximum(np.max(np.abs(curve.derivative(1).c)/v,axis=(0,2)),
                              np.sqrt(np.max(np.abs(curve.derivative(2).c)/a,axis=(0,2))))
            if j is not None:
                ratios=np.maximum(ratios,np.cbrt(np.max(np.abs(curve.derivative(3).c)/j,axis=(0,2))))
            # Actual FK speed probes guide redistribution; admission also checks
            # every dense geometry sample on the exact same spline.
            if np.max(ratios)<=1.05:
                probe=t[:-1,None]+np.diff(t)[:,None]*np.array([0.,.25,.5,.75,1.])
                speed_ratios=np.array([max(np.linalg.norm(model.fk(curve(x))[2]@curve(x,1))
                                                 for x in row)/maximum_speed for row in probe])
                ratios=np.maximum(ratios,speed_ratios)
            if np.max(ratios)<=1.000001:
                try:
                    validate_bounds(curve,model.lower,model.upper,v,a,j,subdivide_derivatives=True)
                    plan=dict(times=t,positions=q,velocities=curve(t,1),accelerations=curve(t,2),
                        spline=curve,duration=window,ramp=0.,paint=True,cruise_speed=paint_speed,
                        target_speed=paint_speed,side_max_speed=maximum_speed,
                        min_cruise_speed=float(np.min(lengths/dt)),max_cruise_speed=float(np.max(lengths/dt)),
                        path_mode="SIDE_EXACT_KNOT_C2",speed_profile=SIDE_ADAPTIVE_PROFILE)
                    geometry_check(plan)
                    return plan
                except PlanRejected as exc:
                    errors.append(str(exc))
                    break
            # Smooth neighboring timing demands to avoid simply moving an
            # acceleration spike to the next short segment. Keep the sum exact.
            demand=np.maximum(ratios,.12)
            demand=np.maximum(demand,np.r_[demand[0],demand[:-1]]*.7)
            demand=np.maximum(demand,np.r_[demand[1:],demand[-1]]*.7)
            revised=distribute(np.maximum(dt-floor,1e-7)*np.clip(demand,.35,4.)**.8)
            if np.max(np.abs(revised-dt))<1e-7:
                break
            dt=.2*dt+.8*revised
        errors.append(f"peak local dynamic/speed ratio {float(np.max(ratios)):.3f}")
    raise PlanRejected(f"Side adaptive timing not certified in {window:.3f}s: "+"; ".join(dict.fromkeys(errors)))


def exterior_proposal_clock(q,xyz,v,a,window,cap,stop=lambda:None):
    """Allocate source time by local joint curvature; proposal, not validation."""
    length=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    delta=np.abs(np.diff(q,axis=0))
    floor=np.maximum.reduce((length/cap,np.max(delta/v,axis=1),np.full(len(length),.0001)))
    if not np.isfinite(floor).all() or floor.sum()>=window:
        raise PlanRejected("Exterior clock has insufficient available time")
    def distribute(w):
        w=np.maximum(w,1e-12)
        return floor+(window-floor.sum())*w/w.sum()
    dt=distribute(length)
    best=None
    for _ in range(25):
        stop()
        t=np.r_[0.,np.cumsum(dt)];t[-1]=window
        c=CubicSpline(t,q,axis=0,bc_type=((1,np.zeros(7)),(1,np.zeros(7))))
        probe=t[:-1,None]+np.diff(t)[:,None]*np.array([0.,.5,1.])
        ratios=np.maximum(np.max(np.abs(c(probe,1))/v,axis=(1,2)),
                          np.sqrt(np.max(np.abs(c(probe,2))/a,axis=(1,2))))
        ratios=np.maximum(ratios,length/dt/cap)
        score=float(np.max(ratios))
        if best is None or score<best[0]:best=score,t.copy()
        if score<=.90:break
        demand=np.maximum(ratios,.2)
        demand=np.maximum(demand,np.r_[demand[0],demand[:-1]]*.8)
        demand=np.maximum(demand,np.r_[demand[1:],demand[-1]]*.8)
        dt=.2*dt+.8*distribute(np.maximum(dt-floor,1e-7)*np.clip(demand,.35,4.)**.8)
    return best[1]


def retime_exterior_window(points, model, velocity, acceleration, *, paint_speed, window,
                           jerk=None, geometry_check, maximum_speed=SIDE_MAX_SPEED_M_S,
                           stop=lambda:None, preferred_clock=None):
    """Adaptive exterior-only time law, with full pose/geometry and exact limits.

    Unlike fixed-cruise timing, the clock redistributes time between original
    joints while preserving the exact total ATX painting slot. Neither the
    source poses nor the controller limits are modified.
    """
    q=clean_positions(points)
    v,a=np.asarray(velocity,float),np.asarray(acceleration,float)
    j=None if jerk is None else np.asarray(jerk,float)
    if (not 2<=len(q)<=2048 or not callable(geometry_check)
            or not np.isfinite([paint_speed,window,maximum_speed]).all()
            or not 0<paint_speed<=maximum_speed<=SIDE_MAX_SPEED_M_S or window<=0
            or any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0) for x in (v,a))
            or (j is not None and (j.shape!=(7,) or np.isnan(j).any() or np.any(j<=0)))
            or np.any(q<model.lower-1e-9) or np.any(q>model.upper+1e-9)):
        raise PlanRejected("Invalid exterior adaptive window or joint path")
    xyz=np.asarray([model.fk(x)[0] for x in q])
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    delta=np.abs(np.diff(q,axis=0))
    if not np.isfinite(lengths).all() or lengths.sum()<=1e-8:
        raise PlanRejected("Degenerate exterior TCP path")
    floor=np.maximum.reduce((lengths/maximum_speed,np.max(delta/v,axis=1),np.full(len(lengths),.0001)))
    if floor.sum()>=window:
        raise PlanRejected(f"Exterior adaptive necessary time {floor.sum():.3f}s exceeds {window:.3f}s window")
    def distribute(weights):
        weights=np.maximum(weights,1e-12)
        return floor+(window-float(floor.sum()))*weights/weights.sum()
    def certify(curve,t):
        validate_bounds(curve,model.lower,model.upper,v,a,j,subdivide_derivatives=True)
        plan=dict(times=t,positions=q,velocities=curve(t,1),accelerations=curve(t,2),
            spline=curve,duration=window,ramp=0.,paint=True,cruise_speed=paint_speed,
            target_speed=paint_speed,side_max_speed=maximum_speed,
            path_mode="EXTERIOR_EXACT_KNOT_C2",speed_profile=EXTERIOR_ADAPTIVE_PROFILE)
        geometry_check(plan)
        if "side_source_times_s" not in plan:
            raise PlanRejected("Exterior adaptive geometry must certify ordered source times")
        return plan
    errors=[]
    weights_list=[lengths,np.maximum(lengths,paint_speed*np.max(delta/v,axis=1)),
                  np.sqrt(np.maximum(lengths,1e-8))]
    # A curvature-biased alternative gives additional time to sharp turns.
    edge=np.diff(xyz,axis=0)
    if len(edge)>1:
        tang=edge/np.maximum(lengths[:,None],1e-12)
        turns=np.sqrt(np.maximum(0.,(1.-np.sum(tang[:-1]*tang[1:],axis=1))*.5))
        demand=np.maximum(np.r_[0.,turns],np.r_[turns,0.])
        weights_list.append(lengths*(1.+3.*demand))
    starts=[np.diff(exterior_proposal_clock(q,xyz,v,a,window,maximum_speed,stop))]+[distribute(w) for w in weights_list]
    if preferred_clock is not None:
        clock=np.asarray(preferred_clock,float)
        if (clock.shape== (len(q),) and np.isfinite(clock).all() and abs(clock[0])<1e-9
                and abs(clock[-1]-window)<1e-8 and np.all(np.diff(clock)>0)):
            starts.insert(0,np.diff(clock))
    for start in starts:
        dt=start.copy()
        for iteration in range(32):
            stop()
            t=np.r_[0.,np.cumsum(dt)];t[-1]=window
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0,bc_type=((1,np.zeros(7)),(1,np.zeros(7)))))
            # Use actual extrema of polynomial derivatives for clock guidance.
            # The final Bernstein subdivision remains the hard certificate.
            probe=t[:-1,None]+np.diff(t)[:,None]*np.array([0.,.25,.5,.75,1.])
            ratios=np.maximum(np.max(np.abs(curve(probe,1))/v,axis=(1,2)),
                              np.sqrt(np.max(np.abs(curve(probe,2))/a,axis=(1,2))))
            if j is not None:
                ratios=np.maximum(ratios,np.cbrt(np.max(np.abs(curve(probe,3))/j,axis=(1,2))))
            if np.max(ratios)<=1.05:
                speed_ratios=np.array([max(np.linalg.norm(model.fk(curve(x))[2]@curve(x,1))
                                                 for x in row)/maximum_speed for row in probe])
                ratios=np.maximum(ratios,speed_ratios)
            if np.max(ratios)<=1.000001:
                try:
                    return certify(curve,t)
                except PlanRejected as exc:
                    errors.append(str(exc))
                # Only repair joints whose cubic hull exceeds a position
                # limit. Applying bounded interpolation to all seven joints
                # needlessly creates acceleration peaks on smooth axes.
                violations=_position_violations(curve.c,model.lower,model.upper)
                if violations:
                    changed=sorted({k for _,k in violations})
                    bounded=_bounded_joint_path(t,q)
                    vel=curve(t,1);acc=curve(t,2)
                    vel[:,changed]=bounded(t,1)[:,changed]
                    acc[:,changed]=0.
                    vel[[0,-1]]=0.
                    mixed=BPoly.from_derivatives(t,np.stack((q,vel,acc),axis=1))
                    try:
                        return certify(mixed,t)
                    except PlanRejected as exc:
                        errors.append(str(exc))
                # Bounded C2 with zero endpoint velocity: a different
                # candidate, never a clipped joint spline.
                bounded=_bounded_joint_path(t,q)
                deriv=bounded(t,1);deriv[[0,-1]]=0.
                bounded=BPoly.from_derivatives(t,np.stack((q,deriv,np.zeros_like(q)),axis=1))
                try:
                    return certify(bounded,t)
                except PlanRejected as exc:
                    errors.append(str(exc))
                break
            demand=np.maximum(ratios,.12)
            demand=np.maximum(demand,np.r_[demand[0],demand[:-1]]*.8)
            demand=np.maximum(demand,np.r_[demand[1:],demand[-1]]*.8)
            revised=distribute(np.maximum(dt-floor,1e-7)*np.clip(demand,.35,4.)**.8)
            if np.max(np.abs(revised-dt))<1e-7:break
            dt=.2*dt+.8*revised
        errors.append(f"peak local dynamic/speed ratio {float(np.max(ratios)):.3f}")
    raise PlanRejected(f"Exterior adaptive timing not certified in {window:.3f}s: "+"; ".join(dict.fromkeys(errors)))


def retime_paint(points, model, velocity, acceleration, *, paint_speed, jerk=None, surface_distance_m=None,
                 minimum_speed=None, geometry_check=None, short_stroke=False, spray_off_leads=False, lead_check=None, fixed_adaptive_speed=False,
                 actual_tcp_arc=False, side_window=None, tight_derivatives=False):
    """Strict legacy path first, then opt-in adaptive timing on identical knots.

    geometry_check must check the same reference pose corridor for each candidate.
    Collision validation remains at the caller, on the selected exact spline.
    """
    if surface_distance_m is not None:
        model=SurfaceSpeedModel(model,bore_surface_distance(dict(internal_bore=True,
            paint_surface_distance_m=surface_distance_m)))
        # Existing lead planner assumes TCP targets. Do not apply it to a
        # surface-metric path; rest-to-rest timing still uses all joint bounds.
        spray_off_leads=False
    if minimum_speed is not None and (paint_speed != STANDARD_PAINT_SPEED_M_S or
            minimum_speed != MIN_ADAPTIVE_PAINT_SPEED_M_S):
        raise PlanRejected("Unsupported adaptive painting speed range")
    # Existing strict-only companions and other requested speeds retain
    # their original timing policy.
    short_stroke=bool(short_stroke and (minimum_speed is not None or fixed_adaptive_speed))
    try:
        candidate=retime(points,model,velocity,acceleration,paint_speed=paint_speed,jerk=jerk,
                         **({"tight_derivatives":True} if tight_derivatives else {}))
        if (actual_tcp_arc or side_window is not None) and candidate is not None and geometry_check is not None:
            geometry_check(candidate)
        return candidate
    except PlanRejected as strict:
        first_error = str(strict)
        if side_window is not None and surface_distance_m is None and geometry_check is not None:
            try:
                return retime_side_window(points,model,velocity,acceleration,paint_speed=paint_speed,
                    window=side_window,jerk=jerk,geometry_check=geometry_check)
            except PlanRejected as exc:
                first_error+=f"; {exc}"
        # Manual Hole only: fix actual FK speed on the same joint curve, not
        # the tolerance. Geometry/limits must be independently rechecked.
        if actual_tcp_arc and surface_distance_m is None and geometry_check is not None:
            try:
                return retime_actual_tcp_arc(points,model,velocity,acceleration,
                    paint_speed=paint_speed,jerk=jerk,geometry_check=geometry_check)
            except PlanRejected as exc:
                first_error+=f"; {exc}"
        if short_stroke:
            try:
                return _short_stroke_retime(points,model,velocity,acceleration,paint_speed,jerk,geometry_check)
            except PlanRejected as exc:
                first_error+=f"; {exc}"
        if minimum_speed is None:
            if fixed_adaptive_speed and short_stroke and spray_off_leads and geometry_check is not None:
                from Painting_Leads import lead_candidates
                try:
                    for candidate in lead_candidates(points,model,velocity,acceleration,jerk,
                                                     speeds=(paint_speed,), fixed_adaptive_speed=True):
                        try:
                            geometry_check(candidate)
                            if lead_check is not None:
                                lead_check(candidate)
                            return candidate
                        except PlanRejected:
                            continue
                except PlanRejected as exc:
                    first_error+=f"; {exc}"
            raise PlanRejected(first_error) from strict
    # A valid baseline guarantees rest-to-rest ramps and a nonempty minimum-speed
    # cruise. We never accept a lower cruise or bypass geometric position bounds.
    try:
        try:
            base = retime(points,model,velocity,acceleration,paint_speed=minimum_speed,jerk=jerk)
        except PlanRejected:
            if not short_stroke:
                raise
            base = _short_stroke_retime(points,model,velocity,acceleration,minimum_speed,jerk,geometry_check)
        if base is None:
            raise PlanRejected("Empty adaptive painting segment")
        if geometry_check is not None:
            geometry_check(base)
    except PlanRejected as exc:
        if short_stroke and spray_off_leads and geometry_check is not None:
            from Painting_Leads import lead_candidates
            lead_error="No dynamically feasible bounded lead"
            try:
                for candidate in lead_candidates(points,model,velocity,acceleration,jerk):
                    try:
                        geometry_check(candidate)
                        if lead_check is not None:
                            lead_check(candidate)
                        return candidate
                    except PlanRejected as rejected:
                        lead_error=str(rejected)
                        continue
            except PlanRejected as rejected:
                lead_error=str(rejected)
            raise PlanRejected(f"{first_error}; 100 mm/s minimum not certified: {exc}; spray-off leads not certified: {lead_error}") from exc
        raise PlanRejected(f"{first_error}; 100 mm/s minimum not certified: {exc}") from exc
    try:
        local = _adaptive_warp(base,model,np.asarray(velocity),np.asarray(acceleration),
                               jerk,paint_speed,minimum_speed)
        if geometry_check is not None:
            geometry_check(local)
        return local
    except PlanRejected:
        # A continuously painted uniform minimum-speed path is the conservative
        # fallback, not an unchecked partial result or an even slower stroke.
        base.update(target_speed=paint_speed,min_cruise_speed=minimum_speed,
                    max_cruise_speed=minimum_speed,speed_profile="ADAPTIVE_UNIFORM_MINIMUM")
        return base


class TransferPathRejected(PlanRejected):
    """A transfer candidate violates a motion or collision constraint."""


def retime_transfer_exact(points, model, velocity, acceleration, *, jerk=None):
    """Rest-to-rest quintics on the original joint-space edges, without rounding
    corners. Each coordinate shares the same scalar progress, so interpolation
    stays on its original straight joint-space segment. No spray speed changes.
    """
    q=clean_positions(points)
    if len(q)<2:
        return None
    velocity,acceleration=np.asarray(velocity),np.asarray(acceleration)
    if any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0)
           for x in (velocity,acceleration)):
        raise TransferPathRejected("Missing live velocity or acceleration limits")
    if jerk is not None:
        jerk=np.asarray(jerk)
        if jerk.shape!=(7,) or np.isnan(jerk).any() or np.any(jerk<=0):
            raise TransferPathRejected("Invalid live jerk limits")
    # Subdivide the single scalar quintic for tight Bernstein derivative bounds,
    # preserving exactly the same polynomial (not approximating its geometry).
    u=np.linspace(0.,1.,5)
    progress=10*u**3-15*u**4+6*u**5
    rate=30*u**2*(1-u)**2
    accel=60*u*(1-u)*(1-2*u)
    unit=BPoly.from_derivatives(u,np.stack((progress,rate,accel),axis=1))
    factors=[float(np.max(np.abs(unit.derivative(k).c))) for k in (1,2,3)]
    delta=np.diff(q,axis=0)
    distance=np.abs(delta)
    duration=np.maximum(.02,np.max(factors[0]*distance/velocity,axis=1))
    duration=np.maximum(duration,np.sqrt(np.max(factors[1]*distance/acceleration,axis=1)))
    if jerk is not None:
        duration=np.maximum(duration,np.cbrt(np.max(factors[2]*distance/jerk,axis=1)))
    # Quantize to nanoseconds divisible by four, exactly matching controller
    # timestamps. A tiny time margin avoids floating-point boundary rejection.
    if not np.isfinite(duration).all() or np.sum(duration)>599.999:
        raise TransferPathRejected("Exact transfer exceeds simulation sample budget")
    duration_ns=np.ceil(duration*1.000001*1e9/4).astype(np.int64)*4
    if len(q)*4>30000 or np.sum(duration_ns)>600e9:
        raise TransferPathRejected("Exact transfer exceeds simulation sample budget")
    times_ns=np.r_[0,np.cumsum(np.repeat(duration_ns//4,4))]
    times=times_ns/1e9
    dt=duration_ns/1e9
    pos=np.concatenate((q[:1],(q[:-1,None,:]+progress[None,1:,None]*delta[:,None,:]).reshape(-1,7)))
    vel=np.concatenate((np.zeros((1,7)),(rate[None,1:,None]*delta[:,None,:]/dt[:,None,None]).reshape(-1,7)))
    acc=np.concatenate((np.zeros((1,7)),(accel[None,1:,None]*delta[:,None,:]/dt[:,None,None]**2).reshape(-1,7)))
    # Use exact recorded endpoints rather than roundoff from floating addition.
    pos[::4]=q
    spline=BPoly.from_derivatives(times,np.stack((pos,vel,acc),axis=1))
    validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk)
    return {"times":times,"positions":pos,"velocities":vel,"accelerations":acc,
            "spline":spline,"duration":times[-1],"paint":False,
            "transfer_mode":"EXACT_JOINT_EDGES"}


def retime_transfer_scurve(points, model, velocity, acceleration, *, jerk=None):
    """Synchronized, jerk-limited scalar S-curve on a single joint-space edge.

    An optional finite design jerk cap supplies a smooth ramp even when MoveIt
    has no enabled jerk limit. It never raises a configured limit. All seven
    joints share progress; original endpoints and straight geometry are kept.
    """
    q=clean_positions(points)
    if len(q)!=2:
        raise TransferPathRejected("S-curve requires two distinct joint states")
    velocity,acceleration=np.asarray(velocity),np.asarray(acceleration)
    if any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0)
           for x in (velocity,acceleration)):
        raise TransferPathRejected("Missing live velocity or acceleration limits")
    if jerk is not None:
        jerk=np.asarray(jerk)
        if jerk.shape!=(7,) or np.isnan(jerk).any() or np.any(jerk<=0):
            raise TransferPathRejected("Invalid live jerk limits")
    delta=q[1]-q[0]
    active=np.abs(delta)>0.
    distance=np.abs(delta[active])
    vmax=float(np.min(velocity[active]/distance))
    amax=float(np.min(acceleration[active]/distance))
    # Design a minimum nominal 50 ms acceleration ramp if jerk is unbounded.
    jmax=amax/.05
    if jerk is not None:
        jmax=min(jmax,float(np.min(jerk[active]/distance)))
    if not all(math.isfinite(x) and x>0 for x in (vmax,amax,jmax)):
        raise TransferPathRejected("Invalid scalar transfer limits")
    tj=min(amax/jmax,math.sqrt(vmax/jmax))
    ta=max(0.,vmax/(jmax*tj)-tj)
    tv=0.
    d_at_v=vmax*(2*tj+ta)
    if d_at_v<=1.:
        tv=(1.-d_at_v)/vmax
    else:
        tj_triangle=np.cbrt(1./(2*jmax))
        if tj_triangle<=amax/jmax:
            tj=float(tj_triangle); ta=0.
        else:
            tj=amax/jmax
            ta=max(0.,(-3*tj+math.sqrt(tj*tj+4./amax))/2)
    durations=(tj,ta,tj,tv,tj,ta,tj)
    jerks=(jmax,0.,-jmax,0.,-jmax,0.,jmax)
    ts=[0.]; ps=[0.]; vs=[0.]; acc=[0.]
    for h,k in zip(durations,jerks):
        if h<=1e-12:
            continue
        ps.append(ps[-1]+vs[-1]*h+.5*acc[-1]*h*h+k*h**3/6)
        vs.append(vs[-1]+acc[-1]*h+.5*k*h*h)
        acc.append(acc[-1]+k*h)
        ts.append(ts[-1]+h)
    if (not np.isclose(ps[-1],1.,atol=1e-9,rtol=0) or
            abs(vs[-1])>1e-8 or abs(acc[-1])>1e-8):
        raise TransferPathRejected("S-curve endpoint integration mismatch")
    ps[-1],vs[-1],acc[-1]=1.,0.,0.
    # Uniform time margin and quantization, followed by exact polynomial
    # validation. If quantization prevents certification, caller can fall back.
    dilation=max(1.005,.02/ts[-1])
    times=np.round(np.asarray(ts)*dilation*1e9).astype(np.int64)/1e9
    if times[-1]>600. or np.any(np.diff(times)<=0):
        raise TransferPathRejected("S-curve exceeds simulation sample budget")
    pos=q[0]+np.asarray(ps)[:,None]*delta
    pos[[0,-1]]=q
    vel=np.asarray(vs)[:,None]*delta/dilation
    accel=np.asarray(acc)[:,None]*delta/dilation**2
    spline=BPoly.from_derivatives(times,np.stack((pos,vel,accel),axis=1))
    # Re-certify also the design jerk cap when no hardware jerk is enabled.
    design_jerk=np.where(active,jmax*np.abs(delta),np.inf)
    effective_jerk=design_jerk if jerk is None else np.minimum(design_jerk,jerk)
    validate_bounds(spline,model.lower,model.upper,velocity,acceleration,effective_jerk)
    return {"times":times,"positions":pos,"velocities":vel,"accelerations":accel,
            "spline":spline,"duration":times[-1],"paint":False,"transfer_mode":"SYNC_SCURVE"}


def retime_transfer_blended(points, model, velocity, acceleration, *, jerk=None,
                           blend_radius=.12):
    """Locally round spray-off corners with continuously changing joint velocity.

    Each corner's quintic is confined to the convex hull of its trimmed
    incident edges. Straight pieces stay straight. The original path endpoints
    and zero endpoint derivatives are exact; the modified path must still be
    checked against the full live collision scene before use.
    """
    q=clean_positions(points)
    if len(q)<3:
        raise TransferPathRejected("No intermediate corner to blend")
    velocity,acceleration=np.asarray(velocity),np.asarray(acceleration)
    if any(x.shape!=(7,) or not np.isfinite(x).all() or np.any(x<=0)
           for x in (velocity,acceleration)):
        raise TransferPathRejected("Missing live velocity or acceleration limits")
    if jerk is not None:
        jerk=np.asarray(jerk)
        if jerk.shape!=(7,) or np.isnan(jerk).any() or np.any(jerk<=0):
            raise TransferPathRejected("Invalid live jerk limits")
    if not math.isfinite(blend_radius) or blend_radius<=0 or np.any(q<model.lower-1e-9) or np.any(q>model.upper+1e-9):
        raise TransferPathRejected("Invalid blend radius or source joint position")
    delta=np.diff(q,axis=0)
    length=np.linalg.norm(delta,axis=1)
    direction=delta/length[:,None]
    knots=[q[0]]
    tangent=[np.zeros(7)]
    # (maximum endpoint control displacement, weighted joint travel)
    pieces=[]
    previous=q[0]
    for i in range(1,len(q)-1):
        radius=min(blend_radius,.4*length[i-1],.4*length[i])
        entry=q[i]-radius*direction[i-1]
        leave=q[i]+radius*direction[i]
        straight=float(np.linalg.norm(entry-previous))
        pieces.append((1.25*straight,np.abs(entry-previous)))
        knots.append(entry); tangent.append(direction[i-1])
        pieces.append((2.5*radius,radius*(np.abs(direction[i-1])+np.abs(direction[i]))))
        knots.append(leave); tangent.append(direction[i])
        previous=leave
    straight=float(np.linalg.norm(q[-1]-previous))
    pieces.append((1.25*straight,np.abs(q[-1]-previous)))
    knots.append(q[-1]); tangent.append(np.zeros(7))
    knots,tangent=np.asarray(knots),np.asarray(tangent)
    cap=np.asarray([p[0] for p in pieces])
    travel=np.asarray([p[1] for p in pieces])
    duration=np.maximum(.02,np.max(travel/velocity,axis=1))
    duration=np.maximum(duration,np.sqrt(np.max(travel/acceleration,axis=1)))
    if jerk is not None:
        duration=np.maximum(duration,np.cbrt(np.max(travel/jerk,axis=1)))
    if 4*(len(knots)-1)+1>30000:
        raise TransferPathRejected("Blended transfer exceeds simulation sample budget")
    # Local timing updates preserve speed on long straight portions instead
    # of slowing the entire transfer to accommodate one tight corner.
    for _ in range(16):
        if not np.isfinite(duration).all() or duration.sum()>599.999:
            raise TransferPathRejected("Blended transfer exceeds simulation sample budget")
        ns=np.ceil(duration*1e9/4).astype(np.int64)*4
        times=np.r_[0,np.cumsum(ns)]/1e9
        dt=np.diff(times)
        rate=np.zeros(len(knots))
        rate[1:-1]=np.minimum((cap/dt)[:-1],(cap/dt)[1:])
        # Both entering and leaving velocities share the same knot tangent.
        vel=tangent*rate[:,None]
        acc=np.zeros_like(knots)
        curve=BPoly.from_derivatives(times,np.stack((knots,vel,acc),axis=1))
        # Exact subdivision tightens derivative bounds without changing
        # geometry or controller interpolation (same degree-five curve).
        sample_times=np.r_[0,np.cumsum(np.repeat(ns//4,4))]/1e9
        p,v,a=(curve(sample_times,k) for k in (0,1,2))
        p[::4],v[::4],a[::4]=knots,vel,acc
        spline=BPoly.from_derivatives(sample_times,np.stack((p,v,a),axis=1))
        ratios=np.maximum(1.,np.max(np.abs(spline.derivative(1).c)/velocity,axis=(0,2)))
        ratios=np.maximum(ratios,np.sqrt(np.max(np.abs(spline.derivative(2).c)/acceleration,axis=(0,2))))
        if jerk is not None:
            ratios=np.maximum(ratios,np.cbrt(np.max(np.abs(spline.derivative(3).c)/jerk,axis=(0,2))))
        ratios=np.max(ratios.reshape(-1,4),axis=1)
        if np.max(ratios)<=1.:
            validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk)
            return {"times":sample_times,"positions":p,"velocities":v,"accelerations":a,
                    "spline":spline,"duration":sample_times[-1],"paint":False,
                    "transfer_mode":"LOCAL_C2_BLEND","blend_radius":blend_radius}
        duration=dt*np.where(ratios>1.,ratios*1.02,1.)
    raise TransferPathRejected("Local corner blend did not converge to dynamic limits")


def tighten_transfer_timing(plan, model, velocity, acceleration, *, jerk=None):
    """Use remaining dynamic headroom on an already bounded spray-off spline.

    The same knots and uniform time scaling retain its geometry; quantized
    controller timestamps are independently re-certified. Never use for paint.
    """
    if plan is None or plan.get("paint"):
        return plan
    velocity,acceleration=np.asarray(velocity),np.asarray(acceleration)
    spline=plan["spline"]
    factor=max(float(np.max(np.abs(spline.derivative(1).c)/velocity)),
               math.sqrt(float(np.max(np.abs(spline.derivative(2).c)/acceleration))))
    if jerk is not None:
        factor=max(factor,np.cbrt(np.max(np.abs(spline.derivative(3).c)/np.asarray(jerk))))
    scale=max(.05,factor*1.005)
    if not math.isfinite(scale) or scale>=.995:
        return plan
    times=np.round(plan["times"]*scale*1e9).astype(np.int64)/1e9
    if np.any(np.diff(times)<=0):
        return plan
    vel=plan["velocities"]/scale
    acc=plan["accelerations"]/scale**2
    revised=BPoly.from_derivatives(times,np.stack((plan["positions"],vel,acc),axis=1))
    try:
        validate_bounds(revised,model.lower,model.upper,velocity,acceleration,jerk)
    except PlanRejected:
        # Nanosecond quantization or a tight position limit may defeat the
        # faster candidate; fall back to the already certified original.
        return plan
    result=dict(plan,times=times,velocities=vel,accelerations=acc,spline=revised,
                duration=times[-1])
    if "ramp" in result:
        result["ramp"]*=scale
    if "cruise_speed" in result:
        result["cruise_speed"]/=scale
    return result


def checked_transfer(points, model, velocity, acceleration, *, jerk=None,
                     check, log=lambda _:None, smooth_corners=False):
    """Prefer a smooth transfer, optionally try local blends, then exact edges.

    The controller opts into the new timing and local blends; analysis retains
    its original transfer certification path. The check callback raises TransferPathRejected only for infeasible samples.
    Service errors, cancellation and other PlanRejected failures propagate.
    Both candidates must pass the same actual interpolation collision checks.
    """
    try:
        try:
            candidate=retime(points,model,velocity,acceleration,jerk=jerk)
        except PlanRejected as exc:
            raise TransferPathRejected(str(exc)) from exc
        if candidate is not None:
            if smooth_corners:
                faster=tighten_transfer_timing(candidate,model,velocity,acceleration,jerk=jerk)
                if faster is not candidate:
                    log(f"Transfer time optimized: {candidate['duration']:.3f}s → {faster['duration']:.3f}s.")
                    candidate=faster
            check(candidate)
        return candidate
    except TransferPathRejected as smooth_error:
        log(f"Smooth transfer rejected: {smooth_error}.")
        if smooth_corners and len(clean_positions(points))>2:
            # Try bounded local rounds, shrinking toward the original joint
            # edges when clearance is tight. Never relax a collision check.
            for radius in (.12,.04):
                try:
                    try:
                        candidate=retime_transfer_blended(points,model,velocity,acceleration,
                                                          jerk=jerk,blend_radius=radius)
                    except PlanRejected as exc:
                        raise TransferPathRejected(str(exc)) from exc
                    check(candidate)
                    log(f"Local C2 blend passed: {candidate['duration']:.3f}s, radius cap {radius:.3f} rad.")
                    return candidate
                except TransferPathRejected as exc:
                    log(f"Local C2 blend rejected ({radius:.3f} rad): {exc}")
        log("Checking exact joint edges.")
        try:
            candidate=retime_transfer_exact(points,model,velocity,acceleration,jerk=jerk)
        except PlanRejected as exc:
            raise TransferPathRejected(f"Exact joint-edge transfer rejected: {exc}") from exc
        if candidate is not None:
            check(candidate)
            log("Exact joint-edge transfer passed.")
        return candidate


def _position_violations(coeff,lower,upper):
    """Return only position hulls that cannot be certified by subdivision.

    de Casteljau subdivision preserves the exact polynomial. Each child hull
    is a rigorous enclosure; endpoints outside limits reject immediately.
    The original 1e-9 numerical comparison allowance is unchanged.
    """
    lower=np.asarray(lower)-1e-9
    upper=np.asarray(upper)+1e-9
    bad=np.any((coeff<lower)|(coeff>upper),axis=0)
    def certified(c,lo,hi,depth):
        if np.min(c)>=lo and np.max(c)<=hi:
            return True
        if min(c[0],c[-1])<lo or max(c[0],c[-1])>hi or depth==0:
            return False
        levels=[c]
        while len(levels[-1])>1:
            a=levels[-1]
            levels.append((a[:-1]+a[1:])*.5)
        left=np.array([a[0] for a in levels])
        right=np.array([a[-1] for a in reversed(levels)])
        return certified(left,lo,hi,depth-1) and certified(right,lo,hi,depth-1)
    return [(i,j) for i,j in np.argwhere(bad)
            if not certified(coeff[:,i,j],lower[j],upper[j],12)]



def validate_bounds(spline, lower, upper, velocity, acceleration, jerk=None, *, subdivide_derivatives=False):
    # Bernstein control points bound the full polynomial on each interval,
    # including between trajectory points. Subdivision provides a tighter
    # enclosure of the SAME polynomial and never changes the actual limits.
    # High-speed paint can opt in for derivatives; legacy certification is unchanged.
    for order,lo,hi in [(0,lower,upper),(1,-velocity,velocity),(2,-acceleration,acceleration)] + (
            [(3,-jerk,jerk)] if jerk is not None else []):
        coeff=spline.derivative(order).c
        label=("Position","Velocity","Acceleration","Jerk")[order]
        if not np.isfinite(coeff).all():
            raise PlanRejected(f"{label} interpolation contains a nonfinite coefficient")
        if np.any(coeff < lo-1e-9) or np.any(coeff > hi+1e-9):
            violation=np.maximum(lo-coeff,coeff-hi)
            if order==0 or subdivide_derivatives:
                bad=_position_violations(coeff,lo,hi)
                if not bad:
                    continue
                interval,joint=max(bad,key=lambda item:float(np.max(violation[:,item[0],item[1]])))
                excess=float(np.max(violation[:,interval,joint]))
            else:
                _,interval,joint=np.unravel_index(np.argmax(violation),violation.shape)
                excess=float(np.max(violation))
            raise PlanRejected(f"{label} limit exceeded in conservative spline bound: "
                               f"joint {joint+1}, interval {interval+1}, "
                               f"coefficient outside allowed range by {excess:.6g}")


def validation_samples(plan):
    """Dense samples of the exact position/velocity/acceleration interpolation."""
    times=plan["times"]
    q=plan["positions"]
    derivative=plan["spline"].derivative()
    for i,(a,b) in enumerate(zip(times,times[1:])):
        # Use derivative control polygon to cover excursion even with equal endpoints.
        vbound=float(np.max(np.abs(derivative.c[:,i,:])))
        dt=.01
        if plan.get("paint") and plan.get("cruise_speed",0.)>STANDARD_PAINT_SPEED_M_S:
            dt=min(dt,.001/plan["cruise_speed"])
        n=max(1,math.ceil((b-a)/dt),math.ceil(vbound*(b-a)/math.radians(.25)))
        for t in np.linspace(a,b,n+1)[:-1]:
            yield float(t),plan["spline"](t)
    yield float(times[-1]),q[-1]


def validate_paint_geometry(plan, model, poses, samples, *, position_tol=.0005,
                            orientation_tol=math.radians(.5), speed_tol=.05, sample_validator=None, maximum_speed=None, source_times=None, surface_distance_m=None, axial_roll_free=False):
    """Require ordered coverage, full pose corridor and cruise TCP speed.

    Match every source waypoint to a monotonically ordered sample, then validate
    every intervening sample against its *own* source segment (not another
    nearby loop or hole). Zero-length/rotation-only segments are rejected.
    """
    poses=np.asarray(poses,dtype=float)
    if poses.ndim!=2 or poses.shape[1]!=7 or len(poses)<2 or not np.isfinite(poses).all():
        raise PlanRejected("Invalid source poses")
    if "paint_window" in plan:
        # Collision certification still consumes ALL original samples; only
        # spray geometry/speed is windowed. Both boundary knots must exist.
        a,b=plan["paint_window"]
        if not 0.<a<b<plan["duration"]:
            raise PlanRejected("Invalid spray-off lead paint window")
        samples=[(t,q) for t,q in samples if a-1e-10<=t<=b+1e-10]
        if len(samples)<2 or abs(samples[0][0]-a)>1e-9 or abs(samples[-1][0]-b)>1e-9:
            raise PlanRejected("Missing exact paint-window boundaries")
    xyz=poses[:,:3]
    orientations=Rotation.from_quat(poses[:,3:])
    side_adaptive=plan.get("speed_profile")==SIDE_ADAPTIVE_PROFILE
    exterior_adaptive=plan.get("speed_profile")==EXTERIOR_ADAPTIVE_PROFILE
    window_adaptive=side_adaptive or exterior_adaptive
    # Explicitly scoped to conveyor-aware side-surface painting. A caller
    # cannot enable this policy on a circle, edge, hole or stationary plan.
    if axial_roll_free and (not side_adaptive or not plan.get("_at4_moving_side")):
        raise PlanRejected("Axial roll freedom requires a moving side profile")
    def orientation_error(expected,actual):
        if not axial_roll_free:
            return (expected.inv()*actual).magnitude()
        a,b=expected.as_matrix()[...,2],actual.as_matrix()[...,2]
        return np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1))
    fk=[model.fk(q) for _,q in samples]
    points=np.array([x[0] for x in fk])
    rotations=Rotation.from_matrix(np.array([x[1] for x in fk]))
    matched=[0]
    def match(index, sample):
        return (np.linalg.norm(points[sample]-xyz[index])<=position_tol and
                orientation_error(orientations[index],rotations[sample])<=orientation_tol)
    if not match(0,0) or not match(len(xyz)-1,len(points)-1):
        raise PlanRejected("Painting endpoints do not match selected poses")
    # AT4 knows the original arc-time correspondence. Prefer these distinct
    # sampled witnesses so a nearest-match cannot consume a later, clustered
    # waypoint. This is an alternative correspondence, not a looser tolerance.
    explicit_source_clock=source_times is not None
    if not explicit_source_clock and window_adaptive and len(plan["times"])==len(xyz):
        source_times=plan["times"]
    if source_times is not None:
        requested=np.asarray(source_times,float)
        actual=np.asarray([t for t,_ in samples],float)
        if (requested.shape!=(len(xyz),) or not np.isfinite(requested).all()
                or np.any(np.diff(requested)<=0.)):
            raise PlanRejected("Invalid ordered source-time correspondence")
        indices=np.searchsorted(actual,requested)
        if (np.all(indices<len(actual)) and indices[0]==0 and indices[-1]==len(actual)-1
                and np.all(np.diff(indices)>0)
                and np.allclose(actual[indices],requested,rtol=0,atol=1e-12)
                and all(match(i,j) for i,j in enumerate(indices))):
            matched=indices.tolist()
    if window_adaptive and explicit_source_clock and len(matched)==1:
        if side_adaptive and plan.get("_at4_moving_side"):
            # Distinguish an absent clock sample from an existing sample
            # whose pose fails. Both remain hard rejections.
            for i,(t,j) in enumerate(zip(requested,indices)):
                if j>=len(actual) or abs(actual[j]-t)>1e-12:
                    raise PlanRejected(f"Missing exact adaptive side source-time witness {i+1} at {t:.9f}s")
                if not match(i,j):
                    pos=float(np.linalg.norm(points[j]-xyz[i]))
                    ang=float(orientation_error(orientations[i],rotations[j]))
                    raise PlanRejected(f"Adaptive side source-time witness {i+1} at {t:.9f}s fails pose: "
                        f"position {pos*1000:.3f}/{position_tol*1000:.3f} mm; "
                        f"{'spray axis' if axial_roll_free else 'orientation'} "
                        f"{math.degrees(ang):.3f}/{math.degrees(orientation_tol):.3f} deg")
        raise PlanRejected("Missing exact adaptive side source-time witnesses" if side_adaptive else "Missing exact adaptive exterior source-time witnesses")
    if len(matched)==1:
        for i in range(1,len(xyz)-1):
            # First chronological local match, selecting the nearest within its
            # contiguous matching window. Avoid searching ahead across a loop.
            start=matched[-1]+1
            window=[]
            for j in range(start,len(points)-1):
                if match(i,j):
                    window.append(j)
                elif window:
                    break
            if not window:
                raise PlanRejected(f"Missing ordered source waypoint {i+1}")
            matched.append(min(window,key=lambda j: np.linalg.norm(points[j]-xyz[i])))
        matched.append(len(points)-1)
    for i,(a,b) in enumerate(zip(matched,matched[1:])):
        edge=xyz[i+1]-xyz[i]
        norm=float(edge@edge)
        if norm<1e-16 or b<=a:
            raise PlanRejected("Degenerate source segment")
        sl=Slerp([0.,1.],orientations[i:i+2])
        fractions=np.clip((points[a:b+1]-xyz[i])@edge/norm,0.,1.)
        if window_adaptive:
            position_error=float(np.max(np.linalg.norm(
                points[a:b+1]-(xyz[i]+fractions[:,None]*edge),axis=1)))
            angle_error=float(np.max(orientation_error(sl(fractions),rotations[a:b+1])))
            backward=float(max(0.,-np.min(np.diff(fractions))))
            if backward>.05 or position_error>position_tol or angle_error>orientation_tol:
                raise PlanRejected(f"TCP corridor deviation on source segment {i+1}: "
                    f"position {position_error*1000:.3f}/{position_tol*1000:.3f} mm; "
                    f"{'spray axis' if axial_roll_free else 'orientation'} {math.degrees(angle_error):.3f}/{math.degrees(orientation_tol):.3f} deg; "
                    f"backward phase {backward:.4f}/0.0500")
        elif (np.any(np.diff(fractions)<-.05) or
              np.max(np.linalg.norm(points[a:b+1]-(xyz[i]+fractions[:,None]*edge),axis=1))>position_tol or
              np.max((sl(fractions).inv()*rotations[a:b+1]).magnitude())>orientation_tol):
            raise PlanRejected(f"TCP corridor deviation on source segment {i+1}")
        if sample_validator is not None:
            for j,alpha in enumerate(fractions,a):
                sample_validator(i,float(alpha),samples[j][1],fk[j][0],fk[j][1])
    target=plan["cruise_speed"]
    if window_adaptive:
        cap=float(plan.get("side_max_speed",0.))
        if not 0<cap<=SIDE_MAX_SPEED_M_S or surface_distance_m is not None or maximum_speed is not None:
            raise PlanRejected("Invalid adaptive side speed cap or metric" if side_adaptive else "Invalid adaptive exterior speed cap or metric")
        actual=np.array([np.linalg.norm(jac@plan["spline"](t,1))
                         for (t,_),(_,_,jac,_) in zip(samples,fk)])
        if not np.isfinite(actual).all() or np.max(actual)>cap+1e-8:
            raise PlanRejected(f"Adaptive {'side' if side_adaptive else 'exterior'} TCP speed exceeds {cap*1000:.1f} mm/s cap")
        witnesses=np.asarray([samples[i][0] for i in matched],float)
        if np.any(np.diff(witnesses)<=0.) or not np.isclose(witnesses[-1],plan["duration"],atol=1e-9,rtol=0):
            raise PlanRejected("Invalid adaptive side waypoint clock" if side_adaptive else "Invalid adaptive exterior waypoint clock")
        plan["side_source_times_s"]=witnesses.tolist()
        plan["min_cruise_speed"]=float(np.min(actual))
        plan["max_cruise_speed"]=float(np.max(actual))
        return
    cruise=0
    metric="TCP"
    if surface_distance_m is not None:
        surface_distance_m=bore_surface_distance(dict(internal_bore=True,paint_surface_distance_m=surface_distance_m))
        metric="surface"
    for (t,q),(_,_,jac,axis_jac) in zip(samples,fk):
        if surface_distance_m is not None:
            # Keep the original bore TCP speed cap as well as the new surface
            # cruise requirement. TCP position/orientation checks above are unchanged.
            if maximum_speed is not None and np.linalg.norm(jac@plan["spline"](t,1))>maximum_speed+1e-10:
                raise PlanRejected("Internal bore TCP speed exceeds existing cap")
            jac=jac+surface_distance_m*axis_jac
        if maximum_speed is not None:
            actual=float(np.linalg.norm(jac@plan["spline"](t,1)))
            if not math.isfinite(actual) or actual>maximum_speed+1e-10:
                raise PlanRejected(f"Internal bore {metric} speed {actual*1000:.3f} mm/s exceeds {maximum_speed*1000:.3f} mm/s cap")
        in_cruise=("paint_window" in plan or
                   plan["ramp"] <= t <= plan["duration"]-plan.get("ramp_end",plan["ramp"]))
        if plan.get("speed_profile")=="ADAPTIVE_LOCAL_C2":
            actual=float(np.linalg.norm(jac@plan["spline"](t,1)))
            if actual>target*(1.+speed_tol):
                raise PlanRejected(f"Adaptive {metric} speed {actual*1000:.2f} mm/s exceeds target tolerance")
            if in_cruise:
                cruise+=1
                expected=float(np.interp(t,plan["adaptive_reference_times"],plan["adaptive_reference_speeds"]))
                if abs(actual-expected)>speed_tol*expected:
                    raise PlanRejected(f"Adaptive {metric} speed {actual*1000:.2f} mm/s outside local target {expected*1000:.2f} mm/s tolerance")
            continue
        if target>STANDARD_PAINT_SPEED_M_S or in_cruise:
            actual=float(np.linalg.norm(jac@plan["spline"](t,1)))
            if target>STANDARD_PAINT_SPEED_M_S and actual>target*(1.+speed_tol):
                raise PlanRejected(f"{metric} speed {actual*1000:.2f} mm/s exceeds target tolerance")
        if in_cruise:
            cruise+=1
            if abs(actual-target)>speed_tol*target:
                raise PlanRejected(f"{metric} cruise speed {actual*1000:.2f} mm/s outside target tolerance")
    if not cruise:
        raise PlanRejected("No measurable constant-speed section")

