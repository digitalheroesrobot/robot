"""Simulation-only short-stroke lead-in/out, with unchanged external endpoints.

The spray-off loops start and finish at the original joint states at rest.
One continuous C2 polynomial traverses the painting interval at cruise speed;
the two loops allow acceleration without adding any spray waypoints to CSV.
The caller must collision-check the ENTIRE polynomial, not only its paint window.
"""
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from Painting_Timing import (PlanRejected, clean_positions, validate_bounds,
                             _bounded_joint_path)


def lead_candidates(points, model, velocity, acceleration, jerk, *, speeds=(.15,.125,.10), fixed_adaptive_speed=False):
    q=clean_positions(points)
    velocity=np.asarray(velocity,float); acceleration=np.asarray(acceleration,float)
    if (len(q)<2 or len(q)>120 or np.any(q<model.lower) or np.any(q>model.upper)
            or any(a.shape!=(7,) or not np.isfinite(a).all() or np.any(a<=0)
                   for a in (velocity,acceleration))):
        raise PlanRejected("Invalid short-stroke lead geometry or limits")
    lengths=np.linalg.norm(np.diff([model.fk(x)[0] for x in q],axis=0),axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths<1e-8):
        raise PlanRejected("Degenerate short-stroke lead geometry")
    s=np.r_[0.,np.cumsum(lengths)]
    if s[-1]>.03:
        raise PlanRejected("Lead fallback restricted to short strokes (<=30 mm)")
    zero=np.zeros(7)
    for speed in speeds:
        if not ((.05<=speed<=.30) if fixed_adaptive_speed else (.10<=speed<=.15)):
            raise PlanRejected("Lead cruise outside adaptive policy")
        for mode,path in (("NATURAL_CUBIC",CubicSpline(s,q,axis=0,bc_type="natural")),
                          ("BOUNDED_C2",_bounded_joint_path(s,q))):
            # Preserve exact source knots with a dense constant-speed core.
            u=np.unique(np.r_[s,np.linspace(0.,s[-1],max(3,int(np.ceil(s[-1]/speed/.004))+1))])
            core_t=u/speed
            core_q=path(u); core_v=path(u,1)*speed; core_a=path(u,2)*speed**2
            if (np.any(np.abs(core_v)>velocity) or np.any(np.abs(core_a)>acceleration)):
                continue
            # Independently select the two ramps; each returns to the same
            # boundary joint pose but changes velocity. Restrict excursion to
            # the existing small-joint-motion neighborhood (0.15 rad).
            def ramp(i,leading):
                for duration in np.geomspace(.025,1.,24):
                    states=[[core_q[i],zero,zero],[core_q[i],core_v[i],core_a[i]]]
                    if not leading:
                        states.reverse()
                    spline=BPoly.from_derivatives([0.,duration],states)
                    if np.max(np.abs(spline.c[:,0]-core_q[i]))>.15:
                        continue
                    try:
                        validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk,
                                        subdivide_derivatives=True)
                    except PlanRejected:
                        continue
                    return float(duration)
                return None
            first,last=ramp(0,True),ramp(-1,False)
            if first is None or last is None:
                continue
            end=first+core_t[-1]
            times=np.r_[0.,first+core_t,end+last]
            pos=np.vstack([q[0],core_q,q[-1]])
            vel=np.vstack([zero,core_v,zero]); acc=np.vstack([zero,core_a,zero])
            spline=BPoly.from_derivatives(times,np.stack((pos,vel,acc),axis=1))
            try:
                validate_bounds(spline,model.lower,model.upper,velocity,acceleration,jerk,
                                subdivide_derivatives=True)
            except PlanRejected:
                continue
            yield dict(times=times,positions=pos,velocities=vel,accelerations=acc,spline=spline,
                       duration=float(times[-1]),ramp=first,ramp_end=last,
                       cruise_speed=speed,target_speed=speed if fixed_adaptive_speed else .15,min_cruise_speed=speed,max_cruise_speed=speed,
                       paint=True,path_mode=mode,speed_profile="SPRAY_OFF_LEADS_C2",
                       paint_window=(float(first),float(end)))
