"""Live analysis-only integration of the shared stationary controller retimer."""
import copy
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from Painting_Plan import capture_section
from Painting_Timing import (PlanRejected, TransferPathRejected, clean_positions, retime, validation_samples,
                             validate_paint_geometry, checked_transfer, retime_paint, adaptive_minimum, paint_timing_summary, bore_surface_distance, surface_path_points, SIDE_ADAPTIVE_PROFILE, retime_side_window, EXTERIOR_ADAPTIVE_PROFILE, retime_exterior_window)
from Painting_Dynamics import optimize_configurations, hole_corner_allowance
from Painting_Leads import short_surface_stroke, interior_surface_seeds
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Waypoint_Alternatives import (pose_geometry, SurfaceConstraint,
                                   axial_roll_deg, validate_alternative_path,
                                   _valid_joint_distance, _valid_surface_pose)


def source_seeds(model, points, poses, stop=lambda:None, log=lambda _:None):
    """Find ordered IK initializers, not certified waypoint solutions.

    Prefer the first chronological local match on the selected joint route.
    If MoveIt's samples are sparse, subdivide its joint edges before matching.
    If the selected geometry itself is offset, use ordered arc-length seeds
    for the whole stroke rather than jumping to a different loop or failing
    before the pose-constrained optimizer can run.
    """
    q=clean_positions(points)
    poses=np.asarray(poses,float)
    if (len(q)<2 or poses.ndim!=2 or poses.shape[1]!=7 or len(poses)<2
            or not np.isfinite(poses).all()):
        raise PlanRejected("Invalid source geometry for dynamics seeds")
    source=poses[:,:3]
    from Compute_Backend import get_backend, candidate_fk_points
    backend=get_backend()
    def fk_points(path):
        return candidate_fk_points(model,path,backend,stop)
    def match(path,xyz):
        indices=[0]
        for i,p in enumerate(source[1:-1],1):
            stop()
            error=np.linalg.norm(xyz[indices[-1]:]-p,axis=1)
            window=np.flatnonzero(error<=.002)
            if not len(window):
                return None,i+1,float(np.min(error))
            end=np.flatnonzero(np.diff(window)>1)
            window=window[:end[0]+1] if len(end) else window
            indices.append(indices[-1]+int(window[np.argmin(error[window])]))
        indices.append(len(path)-1)
        return path[indices],None,None
    xyz=fk_points(q)
    seeds,missing,error=match(q,xyz)
    if seeds is not None:
        return seeds
    log(f"Source waypoint {missing}: nearest remaining recorded sample {error*1000:.3f} mm; searching joint edges")
    steps=np.maximum(1,np.maximum(np.ceil(np.max(np.abs(np.diff(q,axis=0)),axis=1)/np.radians(.25)),
                                  np.ceil(np.linalg.norm(np.diff(xyz,axis=0),axis=1)/.001))).astype(int)
    if int(np.sum(steps))<=30000:
        dense=np.vstack([q[0],*[a+u[:,None]*(b-a) for a,b,n in zip(q,q[1:],steps)
                              for u in [np.arange(1,n+1)/n]]])
        dense_xyz=fk_points(dense)
        seeds,missing,error=match(dense,dense_xyz)
        if seeds is not None:
            log("Recovered ordered source seeds between recorded joint samples")
            return seeds
        q,xyz=dense,dense_xyz
    # Approximate only: preserve overall traversal order and endpoints.
    # All resulting configurations must subsequently satisfy the exact pose /
    # surface constraints, live collision checks and dynamic preflight.
    path_s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    source_s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(source,axis=0),axis=1))]
    if path_s[-1]<=1e-8 or source_s[-1]<=1e-8:
        raise PlanRejected("Degenerate TCP length for ordered dynamics seeds")
    progress=source_s/source_s[-1]*path_s[-1]
    keep=np.r_[True,np.diff(path_s)>1e-12]
    seeds=np.column_stack([np.interp(progress,path_s[keep],q[keep,j]) for j in range(7)])
    seeds[0],seeds[-1]=q[0],q[-1]
    delta=np.linalg.norm(fk_points(seeds)-source,axis=1)
    log(f"Using approximate ordered arc-length seeds; max TCP deviation {np.max(delta)*1000:.3f} mm (not certified)")
    return seeds


def get_limits(node):
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    model=copy.copy(node.axial_model)
    req=GetParameters.Request()
    req.names=[f"robot_description_planning.joint_limits.{j}.{k}"
               for j in model.names for k in LIMIT_KEYS]
    values=node.call(node.move_group_param_client,req,timeout=10.).values
    velocity,acceleration,jerk,_=resolve_joint_limits(model,values,ParameterType,
        node.args.fixed_x_velocity_scale,node.args.fixed_x_acceleration_scale)
    node.get_logger().info("[FIXED X DYNAMICS] Effective joint velocity limits (rad/s): "+
                           ", ".join(f"{v:.6g}" for v in velocity))
    node.get_logger().info("[FIXED X DYNAMICS] Effective joint acceleration limits (rad/s²): "+
                           ", ".join(f"{a:.6g}" for a in acceleration))
    node.get_logger().info("[FIXED X DYNAMICS] Effective joint jerk limits (rad/s³; inf=disabled): "+
                           ", ".join(f"{j:.6g}" for j in jerk))
    return model,velocity,acceleration,jerk


def _robot3_side(model,node,rows):
    return (list(getattr(model,"names",[])) in ([f"openarmx_{r}_left_joint{i}" for i in range(1,8)] for r in ("robot2","robot3"))
        and bool(rows) and all(i in getattr(node,"fixed_x_side_windows",{}) for i in rows)
        and not any(i in getattr(node,"fixed_x_hole_rows",set()) or
                    i in getattr(node,"fixed_x_internal_rows",set()) for i in rows))


def _robot2_exterior_arc(model,node,rows):
    """Only scoped Robot 2 exterior recovery; preserve the requested cruise."""
    return (list(getattr(model,"names",[]))==[f"openarmx_robot2_left_joint{i}" for i in range(1,8)]
        and bool(rows) and all(i in getattr(node,"alternative_constraints",{}) for i in rows)
        and not any(i in getattr(node,"fixed_x_hole_rows",set()) or
                    i in getattr(node,"fixed_x_internal_rows",set()) for i in rows))


def _exterior_surface_arc(model,node,rows):
    """All three robots can retry the same exact-speed exterior arc clock.

    Explicit recorded surface provenance is required; hole/bore and mixed
    routes keep their own geometry/speed policies.
    """
    joint_names=([f"{prefix}_left_joint{i}" for i in range(1,8)]
                 for prefix in ("openarmx","openarmx_robot1","openarmx_robot2","openarmx_robot3"))
    return (list(getattr(model,"names",[])) in joint_names
        and bool(rows) and all(i in getattr(node,"alternative_constraints",{}) for i in rows)
        and not any(i in getattr(node,"fixed_x_hole_rows",set()) or
                    i in getattr(node,"fixed_x_internal_rows",set()) for i in rows))


def _curvature_surface_enabled(model,node,rows):
    """Explicit general surface opt-in; never infer a method from geometry."""
    constraints=getattr(node,"alternative_constraints",{})
    return (_exterior_surface_arc(model,node,rows)
            and all(i in getattr(node,"fixed_x_curvature_rows",set())
                    and i not in getattr(node,"fixed_x_side_windows",{})
                    and constraints[i].source=="PICKED_SURFACE" for i in rows))


def _exterior_adaptive_window(model,node,rows,speed):
    """A complete tagged calculated ATX stroke, not a global speed-policy change."""
    windows=getattr(node,"fixed_x_exterior_windows",{})
    if (not _curvature_surface_enabled(model,node,rows) or len(rows)<2
            or len(rows)!=len(set(rows)) or set(rows)!=set(windows)):
        return None
    values=np.asarray([windows[i] for i in rows],float)
    if (values.shape!=(len(rows),2) or not np.isfinite(values).all()
            or not np.allclose(values,values[0],atol=1e-9,rtol=0)
            or not 0<speed<=values[0,1]<=.350 or values[0,0]<=0):
        return None
    return tuple(values[0])


def _side_adaptive_window(node,rows):
    """Only complete, explicitly identified exterior ATX side slots opt in."""
    windows=getattr(node,"fixed_x_side_windows",{})
    if (not 2<=len(rows)<=2048 or len(rows)!=len(set(rows)) or set(rows)!=set(windows)
            or any(i not in getattr(node,"alternative_constraints",{}) or i in getattr(node,"fixed_x_hole_rows",set())
                   or i in getattr(node,"fixed_x_internal_rows",set()) for i in rows)):
        return None
    lo=getattr(node.args,"fixed_x_min_paint_speed_mm_s",None)
    hi=getattr(node.args,"fixed_x_paint_speed_mm_s",None)
    values=np.asarray([windows[i] for i in rows],float)
    if (lo is None or hi is None or not np.isfinite([lo,hi]).all() or not 0<lo<=hi<=350
            or abs(lo-hi)>1e-8 or not np.isfinite(values).all() or np.any(values<=0) or np.ptp(values)>1e-8):
        return None
    return float(values[0])


def certify(node,start,section,limits,speed,sample_validator=None,lead_sample_validator=None,*,exterior_clock=None):
    from Reachability_Search import set_left_positions, left_positions
    model,v,a,j=limits
    # The controller requires exact connectivity, including inter-group transfers.
    current=np.asarray(left_positions(start))
    for segment in section["segments"]:
        points=clean_positions(segment["positions"])
        if np.max(np.abs(current-points[0]))>1e-8:
            raise PlanRejected("Disconnected selected joint path")
        current=points[-1]
    timing = None
    internal=section.get("internal_bore",False)
    hole=not internal and bool(section.get("source_rows")) and all(
        i in getattr(node,"fixed_x_hole_rows",set()) and i not in getattr(node,"alternative_constraints",{})
        for i in section["source_rows"])
    robot3_side=not internal and not hole and _robot3_side(model,node,section.get("source_rows",[]))
    side_window=None if internal or hole else _side_adaptive_window(node,section.get("source_rows",[]))
    exterior_window=None if internal or hole else _exterior_adaptive_window(model,node,section.get("source_rows",[]),speed)
    maximum_speed=speed*1.05 if internal else None
    surface_distance=bore_surface_distance(section)
    short_surface=(not internal and not hole and _adaptive_enabled(node)
        and bool(section.get("source_rows")) and all(
            i in getattr(node,"alternative_constraints",{}) for i in section["source_rows"])
        and short_surface_stroke(section["poses"],speed))
    # Check painting before potentially costly transfers.
    for segment in reversed(section["segments"]):
        paint=segment["kind"]=="paint"
        checked_lead=None
        def check(plan):
            nonlocal checked_lead
            samples=list(validation_samples(plan))
            if paint:
                validate_paint_geometry(plan,model,section["poses"],samples,maximum_speed=maximum_speed,surface_distance_m=surface_distance,
                                        sample_validator=(lead_sample_validator if "paint_window" in plan
                                            and lead_sample_validator is not None else
                                            (sample_validator or lead_sample_validator) if plan.get("speed_profile") in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE) else sample_validator))
            for t,q in samples:
                node.check_stop()
                good,detail=node.state_valid(set_left_positions(start,q.tolist()))
                if not good:
                    contacts=sorted({f"{c.contact_body_1} / {c.contact_body_2}"
                                     for c in getattr(detail,"contacts",[])})
                    error=PlanRejected if paint else TransferPathRejected
                    raise error(f"{segment['kind']} collision or invalid state at {t:.4f}s: "
                                + ("; ".join(contacts[:8]) or "no contact details"))
            node.get_logger().info(f"[FIXED X DYNAMICS] {segment['kind']} certified: "
                                   f"{plan['duration']:.3f}s, {len(samples)} collision samples"
                                   + (f", {plan.get('path_mode','NATURAL_CUBIC')}, "
                                      f"{plan.get('speed_profile','SYMMETRIC_COSINE')}, "
                                      f"cruise {paint_timing_summary(plan)['min_cruise_mm_s']:.1f}–{paint_timing_summary(plan)['max_cruise_mm_s']:.1f} mm/s, "
                                      f"ramps {plan['ramp']:.3f}/{plan.get('ramp_end',plan['ramp']):.3f}s" if paint else ""))
            if "paint_window" in plan:
                checked_lead=plan
        if paint:
            def geometry_check(candidate):
                validate_paint_geometry(candidate,model,section["poses"],list(validation_samples(candidate)),maximum_speed=maximum_speed,surface_distance_m=surface_distance,
                                        sample_validator=(lead_sample_validator if "paint_window" in candidate
                                            and lead_sample_validator is not None else
                                            (sample_validator or lead_sample_validator) if candidate.get("speed_profile") in (SIDE_ADAPTIVE_PROFILE,EXTERIOR_ADAPTIVE_PROFILE) else sample_validator))
            try:
                if exterior_window is not None and exterior_clock is not None:
                    plan=retime_exterior_window(segment["positions"],model,v,a,paint_speed=speed,
                        window=exterior_window[0],maximum_speed=exterior_window[1],jerk=j,
                        geometry_check=geometry_check,stop=node.check_stop,preferred_clock=exterior_clock)
                else:
                    plan=retime_paint(segment["positions"],model,v,a,paint_speed=speed,jerk=j,surface_distance_m=surface_distance,
                                  minimum_speed=None if internal or _adaptive_enabled(node) else adaptive_minimum(speed),geometry_check=geometry_check,
                                  short_stroke=len(section["poses"])<=3 or short_surface,spray_off_leads=True,lead_check=check,
                                  fixed_adaptive_speed=_adaptive_enabled(node),actual_tcp_arc=hole or robot3_side or _exterior_surface_arc(model,node,section.get("source_rows",[])),side_window=side_window,
                                  **({"tight_derivatives":True} if _curvature_surface_enabled(model,node,section.get("source_rows",[])) else {}))
            except PlanRejected as original:
                if exterior_window is not None:
                    # Use ordered source knots first. Dense MoveIt samples
                    # are only a second hypothesis, not extra coating targets.
                    failures=[]
                    try:
                        seeds=source_seeds(model,segment["positions"],section["poses"],node.check_stop)
                    except PlanRejected as exc:
                        failures.append(str(exc));seeds=None
                    for path in ([seeds,segment["positions"]] if seeds is not None else [segment["positions"]]):
                        try:
                            plan=retime_exterior_window(path,model,v,a,paint_speed=speed,
                                window=exterior_window[0],maximum_speed=exterior_window[1],jerk=j,
                                geometry_check=geometry_check,stop=node.check_stop,preferred_clock=exterior_clock)
                            break
                        except PlanRejected as exc:
                            failures.append(str(exc))
                    else:
                        raise PlanRejected(f"{original}; adaptive exterior: {'; '.join(dict.fromkeys(failures))}") from original
                elif side_window is None:raise
                else:
                    try:
                        # Dense MoveIt samples may contain redundant joint knots.
                        # Source-pose seeds are only a proposal; every original
                        # waypoint, surface edge and live collision is rechecked.
                        seeds=source_seeds(model,segment["positions"],section["poses"],node.check_stop)
                        plan=retime_side_window(seeds,model,v,a,paint_speed=speed,window=side_window,
                                                jerk=j,geometry_check=geometry_check)
                    except PlanRejected as exc:
                        raise PlanRejected(f"{original}; adaptive source-knot retry: {exc}") from exc
            if plan is None:
                raise PlanRejected("Empty painting segment")
            # Lead candidates are already checked before selection. Other
            # profiles retain the original single full collision check.
            if checked_lead is not plan:
                check(plan)
            timing=paint_timing_summary(plan)
            if surface_distance is not None:
                timing["speed_metric"]="BORE_SURFACE"
                timing["paint_surface_distance_m"]=surface_distance
        else:
            checked_transfer(segment["positions"],model,v,a,jerk=j,check=check,
                             log=lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}"))
    node._fixed_x_timing_profile=timing


def hole_sample_validator(reference,allowance):
    """Enforce the original hole TCP/axis corridor, not just new poses."""
    reference=np.asarray(reference,float)
    allowance=np.asarray(allowance,float)
    rotation=Rotation.from_quat(reference[:,3:])
    edges=[Slerp([0.,1.],rotation[i:i+2]) for i in range(len(reference)-1)]
    def check(i,alpha,joints,p,r):
        hit=(1-alpha)*reference[i,:3]+alpha*reference[i+1,:3]
        radius=max(.0005,(1-alpha)*allowance[i]+alpha*allowance[i+1])
        axis=edges[i](alpha).as_matrix()[:,2]
        error=float(np.linalg.norm(p-hit))
        angle=float(np.degrees(np.arccos(np.clip(axis@r[:,2],-1.,1.))))
        if error>radius or angle>.5:
            raise PlanRejected(f"Retimed hole path violates original TCP/axis corridor on edge {i+1}: "
                               f"{error*1000:.4f} mm (max {radius*1000:.4f}), {angle:.4f} deg")
    return check


def surface_sample_validator(node,targets,constraints,model,distance,hole_check=None):
    """Apply the same original surface/roll constraints to retimed samples."""
    edge_cache={}
    def check_surface(i,alpha,joints,p,r):
        node.check_stop()
        ta,tb=targets[i:i+2]
        ca,cb=constraints.get(ta.row_index),constraints.get(tb.row_index)
        if ca is None or cb is None:
            if ca is not None or cb is not None:
                raise PlanRejected("Mixed surface/pose-only edge cannot certify changed geometry")
            if hole_check is not None:
                hole_check(i,alpha,joints,p,r)
            return
        # Immutable source-edge geometry/interpolator reused for every dense
        # validation sample. No scene result or validity outcome is cached.
        if i not in edge_cache:
            ha,ra=pose_geometry(ta,ca); hb,rb=pose_geometry(tb,cb)
            edge_cache[i]=(ha,hb,Slerp([0.,1.],Rotation.from_matrix([ra,rb])))
        ha,hb,interpolate=edge_cache[i]
        hit=(1-alpha)*ha+alpha*hb
        orientation=interpolate(alpha).as_matrix()
        d=(1-alpha)*distance[i]+alpha*distance[i+1]
        c=SurfaceConstraint((0.,0.,d),(1-alpha)*ca.minimum_m+alpha*cb.minimum_m,
                            (1-alpha)*ca.maximum_m+alpha*cb.maximum_m,"INTERPOLATED")
        # validate_paint_geometry supplies the original scalar FK p/r for
        # these exact joints. Apply the identical joint, standoff, source-hit,
        # tilt and roll predicates without recomputing the same FK.
        if (not _valid_joint_distance(model,joints,d,c)
                or _valid_surface_pose(p,r,d,hit,orientation,node.args.fixed_x_max_tilt_deg) is None
                or abs(axial_roll_deg(orientation,r))>node.args.orientation_limit_deg+1e-6):
            raise PlanRejected(f"Retimed spray geometry violates source surface on edge {i+1}")
    return check_surface


def _live_smoothed_candidate(node,start,targets,reference,q,poses,distance,radius,
                             limits,speed,*,hole,strict_bore,exterior_clock=None):
    """Accept only after dense geometry, approach and exact live retiming checks."""
    model=limits[0]
    constraints=node.alternative_constraints
    hole_check=hole_sample_validator(reference,np.zeros(len(reference)) if strict_bore else radius) if hole or strict_bore else None
    selected=[replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
              for t,p in zip(targets,poses)]
    if all(t.row_index in constraints for t in targets):
        if not validate_alternative_path(model,targets,constraints,
                [(p,x,d,0.,0.) for p,x,d in zip(selected,q,distance)],node.check_stop,
                tilt_deg=node.args.fixed_x_max_tilt_deg):
            raise PlanRejected("Smoothed joint path violates original surface corridor")
    node.check_stop()
    candidate=node.sampled_axial_stroke(start,selected,[(x,0.,0.,0.) for x in q],source_knots=True)
    if candidate is None:
        raise PlanRejected("Smoothed geometry or live approach/collision checks failed: "+
                           str(getattr(node,"last_failure_reason","no detailed failure code")))
    candidate=(*candidate[:3],"SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE",selected)
    check_surface=surface_sample_validator(node,targets,constraints,model,distance,hole_check)
    certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),limits,speed,check_surface,
            **({"exterior_clock":exterior_clock} if exterior_clock is not None else {}))
    if hole and np.any(radius>0.):
        deviation=np.linalg.norm(poses[:,:3]-reference[:,:3],axis=1)
        node.get_logger().info(f"[FIXED X DYNAMICS] Explicit HOLE corner adjustment: "
                               f"max TCP deviation {np.max(deviation)*1000:.4f} mm; "
                               f"{np.count_nonzero(deviation>1e-5)} changed points")
    return candidate


def recover_unplanned_hole(node,start,targets):
    """Try full-stroke numerical seeds when no live geometry candidate exists.
    
    Seeds are NEVER recorded as geometry or exported. Only the same live
    admission checks as ordinary optimized candidates can produce a result.
    Restricted to explicit, non-bore Hole paths with one fixed ATX speed.
    """
    if (len(targets)<4 or getattr(node.args,"fixed_x_min_paint_speed_mm_s",None)!=node.args.fixed_x_paint_speed_mm_s
            or any(t.row_index not in getattr(node,"fixed_x_hole_rows",set())
                   or t.row_index in getattr(node,"fixed_x_internal_rows",set())
                   or t.row_index in node.alternative_constraints for t in targets)):
        return None
    from Reachability_Search import left_positions
    from time import monotonic
    node._fixed_x_selected_speed_mm_s=None
    node._fixed_x_timing_profile=None
    speed=node.args.fixed_x_paint_speed_mm_s/1000.
    def log(msg):
        node.get_logger().info(f"[FIXED X WHOLE HOLE] {msg}")
    try:
        if not hasattr(node,"_fixed_x_live_limits"):
            node._fixed_x_live_limits=get_limits(node)
        limits=node._fixed_x_live_limits
        model,v,a,j=limits
        reference=np.asarray([[t.x,t.y,t.z,t.qx,t.qy,t.qz,t.qw] for t in targets],float)
        initial=np.asarray(left_positions(start))
        deadline=monotonic()+15.
        def bounded_stop():
            node.check_stop()
            if monotonic()>deadline:
                raise TimeoutError("Whole-hole axial seed search budget exhausted")
        paths=model.candidates(targets,initial,count=12,
            roll_limit=node.args.orientation_limit_deg,jump_limit=node.MAX_CARTESIAN_JUMP_RAD,
            stop=bounded_stop,log=log)
        log(f"Numerical whole-stroke seeds: {len(paths)}; not live geometry")
        accepted={}
        def preflight(q,poses,distance,radius):
            corridor=hole_sample_validator(reference,radius)
            def geometry_check(plan):
                validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),
                                        sample_validator=corridor)
            plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,
                minimum_speed=None,geometry_check=geometry_check,short_stroke=False,
                spray_off_leads=True,fixed_adaptive_speed=True,actual_tcp_arc=True)
            if plan is None:
                raise PlanRejected("Empty optimized painting segment")
            geometry_check(plan)
            accepted["candidate"]=_live_smoothed_candidate(
                node,start,targets,reference,q,poses,distance,radius,limits,speed,
                hole=True,strict_bore=False)
        # One bounded whole-stroke recovery before the existing diagnostic
        # subdivision; no extra speed search or change of limits.
        if paths:
            seed=np.asarray([item[0] for item in paths[0]])
            optimize_configurations(model,targets,reference,seed,{},v,a,speed,
                node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,node.check_stop,
                corner_allowance=hole_corner_allowance(reference),candidate_validator=preflight,
                branch_start=initial,log=log)
            candidate=accepted["candidate"]
            node._fixed_x_selected_speed_mm_s=node.args.fixed_x_paint_speed_mm_s
            log("Complete original stroke passed live preflight")
            return candidate
    except (ValueError,RuntimeError,TimeoutError) as exc:
        log(f"Whole-stroke recovery rejected: {exc}")
    node._fixed_x_timing_profile=None
    return None


def recover_exact_side(node,start,targets,seeds=None,limits=None):
    """Full-length stationary side recovery, including unplanned dense strokes.

    Keep every original source TCP and spray axis. No changed conveyor slot,
    relaxed dynamics, or detached geometric subrun can be certified here.
    """
    from Side_Surface_Recovery import side_recovery_window,exact_side_candidates
    window=side_recovery_window(node,targets,maximum_rows=2048)
    if window is None:return None
    from Reachability_Search import left_positions
    log=lambda msg:node.get_logger().info(f"[FIXED X SIDE EXACT] {msg}")
    speed=node.args.fixed_x_paint_speed_mm_s/1000.
    reference=None;last_q=None;failures=[]
    try:
        if limits is None:
            if not hasattr(node,"_fixed_x_live_limits"):node._fixed_x_live_limits=get_limits(node)
            limits=node._fixed_x_live_limits
        model,v,a,j=limits
        reference=np.asarray([[t.x,t.y,t.z,t.qx,t.qy,t.qz,t.qw] for t in targets],float)
        if np.linalg.norm(np.diff(reference[:,:3],axis=0),axis=1).sum()/speed>window+1e-5:
            return None
        initial=np.asarray(left_positions(start))
        # Avoid repeating the same long branch search for each retry of the
        # same geometry and speed in this stationary analysis process.
        key=(tuple(t.row_index for t in targets),speed,tuple(np.round(initial,6)))
        attempts=getattr(node,"_side_exact_attempts",set())
        if key in attempts:return None
        attempts.add(key);node._side_exact_attempts=attempts
        distance=np.array([node.alternative_constraints[t.row_index].tool_offset_m[2] for t in targets])
        check=surface_sample_validator(node,targets,node.alternative_constraints,model,distance)
        log(f"Predictive exact-axis continuation on {len(targets)} source rows; fixed {speed*1000:.3f} mm/s, {window:.3f}s moving slot")
        for path in exact_side_candidates(model,targets,seeds,initial,v,a,speed,
                node.args.orientation_limit_deg,node.MAX_CARTESIAN_JUMP_RAD,node.check_stop):
            try:
                q=np.asarray([p[0] for p in path])
                last_q=q
                fk=[model.fk(p) for p in q]
                poses=np.asarray([[*p,*Rotation.from_matrix(r).as_quat()] for p,r,*_ in fk])
                def geometry_check(plan):
                    validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),sample_validator=check)
                plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,
                    geometry_check=geometry_check,fixed_adaptive_speed=True,
                    actual_tcp_arc=_robot3_side(model,node,[t.row_index for t in targets]),
                    side_window=_side_adaptive_window(node,[t.row_index for t in targets]))
                if plan is None:raise PlanRejected("Empty exact side timing")
                geometry_check(plan)
                candidate=node.sampled_axial_stroke(start,targets,path,source_knots=True)
                if candidate is None:raise PlanRejected("Exact side live geometry or approach rejected")
                candidate=(*candidate[:3],"SIDE_EXACT_CONTINUITY_COMPLETE")
                certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),limits,speed,check)
                node._fixed_x_selected_speed_mm_s=node.args.fixed_x_paint_speed_mm_s
                log("Complete original side stroke certified within the original side slot (adaptive speed when needed)")
                return candidate
            except (PlanRejected,TimeoutError) as exc:
                node._fixed_x_timing_profile=None
                failures.append(str(exc))
                log(f"Exact candidate rejected: {exc}")
    except (ValueError,RuntimeError,TimeoutError) as exc:
        failures.append(str(exc))
        log(f"Exact side continuation unavailable: {exc}")
    node._fixed_x_timing_profile=None
    # Preserve full source numerical evidence, not merely the last six-row
    # diagnostic subdivision. Never place this data in an execution export.
    if len(targets)>=24 and reference is not None and limits is not None and getattr(node.args,"report_csv",None):
        try:
            from AT2_Diagnostics import save_failure
            reason="; ".join(failures) or "No complete exact TCP/axis branch found"
            archive=save_failure(node,targets,dict(poses=reference,segments=[]),limits,seeds,last_q,
                speed,"SIDE_EXACT_CONTINUITY_UNSOLVED","Full original stationary side route not certified",
                "Side-only exact recovery",reason,failures)
            paths=getattr(node,"_side_exact_failure_archives",{})
            paths[tuple(t.row_index for t in targets)]=archive
            node._side_exact_failure_archives=paths
            log(f"Full source diagnostic archive: {archive}")
        except Exception as exc:
            log(f"Could not save full source diagnostic: {exc}")
    log("No exact continuous branch certified; original side route retained, export blocked")
    return None


def recover_side_surface(node,start,targets,reference,seeds,limits,speed):
    """Keep original side hits, fixed speed and slot; certify every candidate."""
    from Side_Surface_Recovery import side_recovery_window, common_axis_candidates
    window=side_recovery_window(node,targets)
    if window is None:
        return None
    model,v,a,j=limits
    constraints=node.alternative_constraints
    # AT4 exports painting-only motion. Stationary AT2 includes its own
    # acceleration/deceleration ramps, which are NOT scheduled on the
    # conveyor. Apply the same contract to Robot 3 side recovery as to the
    # normal AT2 fast path; never skip its full stationary dynamic checks.
    robot3=list(getattr(model,"names",[])) in ([f"openarmx_{r}_left_joint{i}" for i in range(1,8)] for r in ("robot2","robot3"))
    log=lambda msg:node.get_logger().info(f"[FIXED X SIDE] {msg}")
    for q,poses,distance in common_axis_candidates(model,targets,reference,seeds,constraints,
            node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
            node.MAX_CARTESIAN_JUMP_RAD,node.check_stop):
        try:
            check_surface=surface_sample_validator(node,targets,constraints,model,distance)
            def geometry_check(plan):
                validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),
                                        sample_validator=check_surface)
            plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,geometry_check=geometry_check,
                              fixed_adaptive_speed=True,actual_tcp_arc=robot3,
                              side_window=_side_adaptive_window(node,[t.row_index for t in targets]))
            cruise_duration=float(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1).sum())/speed
            if (plan is None or (plan["duration"] if plan.get("speed_profile")==SIDE_ADAPTIVE_PROFILE else cruise_duration if robot3 else plan["duration"])>window+1e-8):
                raise PlanRejected("Common-axis paint duration exceeds the original ATX slot")
            geometry_check(plan)
            candidate=_live_smoothed_candidate(node,start,targets,reference,q,poses,distance,
                np.zeros(len(reference)),limits,speed,hole=False,strict_bore=False)
            timing=node._fixed_x_timing_profile
            adaptive_timing=timing and timing.get("profile")==SIDE_ADAPTIVE_PROFILE
            if (not timing or (timing["duration_s"] if adaptive_timing or not robot3 else cruise_duration)>window+1e-8
                    or (not adaptive_timing and (abs(timing["min_cruise_mm_s"]-speed*1000.)>1e-7
                    or abs(timing["max_cruise_mm_s"]-speed*1000.)>1e-7))):
                node._fixed_x_timing_profile=None
                raise PlanRejected("Live common-axis timing does not fit the original fixed ATX slot")
            log("Common-axis surface-hit recovery certified within the original ATX slot")
            return candidate
        except (PlanRejected,TimeoutError) as exc:
            node._fixed_x_timing_profile=None
            log(f"Common-axis candidate rejected: {exc}")
    return None


def _certify_at_speed(node,start,targets,result,method=None,*,optimize=True):
    node._fixed_x_timing_profile=None
    method=method or (result[3] if len(result)>3 else "CARTESIAN_COMPLETE")
    speed=node.args.fixed_x_paint_speed_mm_s/1000.
    # Bore fallback selects discrete, strictly certified cruise speeds.
    # Ordinary 150 mm/s jobs retain their existing adaptive local profile.
    internal=any(t.row_index in getattr(node,"fixed_x_internal_rows",set()) for t in targets)
    try:
        if not hasattr(node,"_fixed_x_live_limits"):
            node._fixed_x_live_limits=get_limits(node)
        limits=node._fixed_x_live_limits
        section=capture_section(node,targets,result,1,method)
        surface_distance=bore_surface_distance(section) if internal else None
    except (ValueError,TypeError,RuntimeError,TimeoutError,AttributeError) as exc:
        return result,method,str(exc)
    try:
        constraints=getattr(node,"alternative_constraints",{})
        surface_check=None
        if targets and all(t.row_index in constraints for t in targets):
            model=limits[0]
            selected=np.asarray(section["poses"],float)
            axes=Rotation.from_quat(selected[:,3:]).as_matrix()[:,:,2]
            distance=np.array([np.clip((pose_geometry(t,constraints[t.row_index])[0]-p[:3])@axis,
                                      constraints[t.row_index].minimum_m,constraints[t.row_index].maximum_m)
                               for t,p,axis in zip(targets,selected,axes)])
            surface_check=surface_sample_validator(node,targets,constraints,model,distance)
        if method in ("ENDPOINT_REVERSE_COMPLETE","REUSED_CERTIFIED_COMPLETE","DYNAMIC_ALTERNATE_COMPLETE"):
            if surface_check is None:
                raise PlanRejected("Missing original surface constraints for recovery candidate")
            certify(node,start,section,limits,speed,surface_check)
        elif method in ("ANCHORED_GAP_COMPLETE","NEIGHBOR_SEEDED_COMPLETE") and surface_check is not None:
            certify(node,start,section,limits,speed,surface_check)
        elif surface_check is not None:
            certify(node,start,section,limits,speed,lead_sample_validator=surface_check)
        else:
            certify(node,start,section,limits,speed)
        return result,method,None
    except (PlanRejected,TimeoutError) as exc:
        original_error=str(exc)
        if not optimize or method in ("ENDPOINT_REVERSE_COMPLETE","REUSED_CERTIFIED_COMPLETE"):
            # Reject rather than globally alter a preserved suffix/cache.
            # Other candidate methods may be attempted by the caller.
            tag="ENDPOINT" if method=="ENDPOINT_REVERSE_COMPLETE" else "CACHE" if method=="REUSED_CERTIFIED_COMPLETE" else "CANDIDATES"
            node.get_logger().info(f"[FIXED X {tag}] Forward dynamic/scene preflight rejected: {exc}")
            return result,method,original_error
        node.get_logger().info(f"[FIXED X DYNAMICS] Fast path at {speed*1000:.1f} mm/s: {exc}; optimizing")
    seeds=alternate_seed=None
    strict_bore=False
    bore_detail="Strict bore recovery not reached"
    recovery_trace=[]
    def bore_log(msg):
        recovery_trace.append(str(msg))
        node.get_logger().info(f"[FIXED X BORE] {msg}")
    try:
        model,v,a,j=limits
        constraints=node.alternative_constraints
        side_window=_side_adaptive_window(node,[t.row_index for t in targets])
        try:
            seeds=source_seeds(model,section["segments"][-1]["positions"],section["poses"],
                               node.check_stop,lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}"))
        except PlanRejected:
            exact=recover_exact_side(node,start,targets,limits=limits)
            if exact is not None:return exact,exact[3],None
            raise
        exact=recover_exact_side(node,start,targets,seeds,limits)
        if exact is not None:return exact,exact[3],None
        reference=np.asarray(section["poses"],float)
        # Explicit exterior Side Surface only; all other methods retain the
        # original optimizer and timing. The failed original fast path is
        # always tried first.
        side_candidate=recover_side_surface(node,start,targets,reference,seeds,limits,speed)
        if side_candidate is not None:
            return side_candidate,side_candidate[3],None
        # Numerical seed shaping may use equivalent TCP speed; the final
        # timing and all admission tests always use the actual surface metric.
        seed_speed=speed
        if surface_distance is not None:
            length=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            tcp=length(reference[:,:3]); wall=length(surface_path_points(reference,surface_distance))
            if tcp>0 and wall>0:
                seed_speed=speed*tcp/wall
            bore_log(f"Surface cruise {speed*1000:.3f} mm/s; equivalent TCP seed {seed_speed*1000:.3f} mm/s")
        hole=bool(targets) and all(t.row_index in getattr(node,"fixed_x_hole_rows",set())
                                  and t.row_index not in constraints for t in targets)
        allowance=hole_corner_allowance(reference) if hole else None
        # Dense waypoint sampling can disguise a physically tiny stroke.
        # For a failed high-speed exterior section, try a joint-interior fit
        # with the existing bounded spray-off lead planner. No source hits,
        # configured cruise, or effective limits may be relaxed.
        if (not internal and not hole and _adaptive_enabled(node)
                and all(t.row_index in constraints for t in targets)
                and short_surface_stroke(reference,speed)):
            axes=Rotation.from_quat(reference[:,3:]).as_matrix()[:,:,2]
            distance=np.array([np.clip((pose_geometry(t,constraints[t.row_index])[0]-p[:3])@axis,
                                      constraints[t.row_index].minimum_m,constraints[t.row_index].maximum_m)
                               for t,p,axis in zip(targets,reference,axes)])
            surface_check=surface_sample_validator(node,targets,constraints,model,distance)
            for q in interior_surface_seeds(model,reference,seeds,speed,node.check_stop,budget=8.):
                try:
                    def geometry_check(plan):
                        validate_paint_geometry(plan,model,reference,list(validation_samples(plan)),
                                                sample_validator=surface_check)
                    plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,
                        geometry_check=geometry_check,short_stroke=True,spray_off_leads=True,
                        fixed_adaptive_speed=True)
                    if plan is None:
                        raise PlanRejected("Empty short surface timing")
                    geometry_check(plan)
                    candidate=_live_smoothed_candidate(node,start,targets,reference,q,reference,
                        distance,np.zeros(len(reference)),limits,speed,hole=False,strict_bore=False)
                    node.get_logger().info("[FIXED X DYNAMICS] Short exterior stroke certified")
                    return candidate,candidate[3],None
                except (PlanRejected,TimeoutError) as exc:
                    node.get_logger().info(f"[FIXED X DYNAMICS] Short exterior stroke rejected: {exc}")
        # Whole-stroke branch selection before expensive nonlinear smoothing.
        # This does not change the selected TCP or spray axis.
        alternate_seed=None
        if hasattr(model,"solve") and hasattr(node,"sampled_axial_stroke") and (speed==.15 or _adaptive_enabled(node)):
            from Fixed_X_Continuity import continuous_paths
            selected=[replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
                      for t,p in zip(targets,reference)]
            distance=np.array([np.linalg.norm(p[:3]-pose_geometry(t,constraints[t.row_index])[0])
                               if t.row_index in constraints else 0.
                               for t,p in zip(targets,reference)])
            for path in continuous_paths(model,reference,seeds,v,a,seed_speed if internal or _adaptive_enabled(node) else adaptive_minimum(speed),
                    node.args.orientation_limit_deg,node.MAX_CARTESIAN_JUMP_RAD,node.check_stop):
                try:
                    # Roll is limited relative to the ORIGINAL pose, not an
                    # already corrected reference (which would compound tilt/roll).
                    if any(abs(axial_roll_deg(Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix(),
                                             model.fk(item[0])[1]))>node.args.orientation_limit_deg+1e-6
                           for t,item in zip(targets,path)):
                        continue
                    if alternate_seed is None:
                        alternate_seed=np.asarray([item[0] for item in path])
                    # Exterior continuity candidates retain the exact
                    # TCP and spray axis but may legitimately choose axial
                    # roll. Certifying against the old full quaternion would
                    # reject a smooth, valid redundant IK branch. Save the
                    # actual FK orientation and verify all original surface,
                    # roll, dynamics and live scene constraints again.
                    if _exterior_surface_arc(model,node,[t.row_index for t in targets]):
                        try:
                            q=np.asarray([item[0] for item in path])
                            fk=[model.fk(x) for x in q]
                            poses=np.asarray([np.r_[p,Rotation.from_matrix(r).as_quat()]
                                              for p,r,*_ in fk])
                            axes=Rotation.from_quat(reference[:,3:]).as_matrix()[:,:,2]
                            if (np.max(np.linalg.norm(poses[:,:3]-reference[:,:3],axis=1))>1e-5
                                    or np.max(np.linalg.norm(np.asarray([r[:,2] for _,r,*_ in fk])-axes,axis=1))>1e-4):
                                raise PlanRejected("Exterior continuity deviates from selected TCP or spray axis")
                            candidate=_live_smoothed_candidate(node,start,targets,reference,q,poses,
                                distance,np.zeros(len(reference)),limits,speed,hole=False,strict_bore=False)
                            node.get_logger().info("[FIXED X DYNAMICS] Exterior exact TCP/axis continuity certified at requested cruise")
                            return candidate,candidate[3],None
                        except (PlanRejected,TimeoutError) as exc:
                            node.get_logger().info(f"[FIXED X DYNAMICS] Exterior axial continuity rejected: {exc}")
                    hole_check=hole_sample_validator(reference,np.zeros(len(reference))) if hole else None
                    check_surface=surface_sample_validator(node,targets,constraints,model,distance,hole_check)
                    candidate=node.sampled_axial_stroke(start,selected,path,source_knots=True)
                    if candidate is None:
                        continue
                    candidate=(*candidate[:3],"CONTINUITY_DYNAMICS_COMPLETE",selected)
                    certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),limits,speed,check_surface)
                    node.get_logger().info("[FIXED X DYNAMICS] Whole-stroke continuity candidate certified")
                    return candidate,candidate[3],None
                except (PlanRejected,TimeoutError) as exc:
                    node.get_logger().info(f"[FIXED X DYNAMICS] Continuity candidate rejected: {exc}")
            node.get_logger().info("[FIXED X DYNAMICS] Continuity search exhausted; using existing optimizer")
        # A coupled surface fit can change the selected nozzle tilt and roll,
        # while retaining each original surface hit and approved standoff.
        if (speed==.15 or _adaptive_enabled(node)) and all(t.row_index in constraints for t in targets):
            from Integrated_Surface import integrated_surface_candidates
            for initial in [seeds]+([alternate_seed] if alternate_seed is not None else []):
                for q,poses,distance in integrated_surface_candidates(model,targets,reference,initial,
                        constraints,v,a,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                        node.check_stop,budget=10.,
                        log=lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}")):
                    try:
                        selected=[replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
                                  for t,p in zip(targets,poses)]
                        if not validate_alternative_path(model,targets,constraints,
                                [(p,x,d,0.,0.) for p,x,d in zip(selected,q,distance)],node.check_stop,
                                tilt_deg=node.args.fixed_x_max_tilt_deg):
                            raise PlanRejected("Integrated surface path violates original edge corridor")
                        check_surface=surface_sample_validator(node,targets,constraints,model,distance)
                        # Reject bad numerical timing before making ROS calls.
                        def geometry_check(plan):
                            validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),
                                                    maximum_speed=speed*1.05 if internal else None, surface_distance_m=surface_distance, sample_validator=check_surface)
                        plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,surface_distance_m=surface_distance,minimum_speed=None if internal or _adaptive_enabled(node) else adaptive_minimum(speed),
                                          geometry_check=geometry_check,short_stroke=len(poses)<=3,spray_off_leads=True,
                                          fixed_adaptive_speed=_adaptive_enabled(node),actual_tcp_arc=_exterior_surface_arc(model,node,[t.row_index for t in targets]),side_window=side_window)
                        if plan is None:
                            raise PlanRejected("Empty integrated surface timing")
                        geometry_check(plan)
                        candidate=node.sampled_axial_stroke(start,selected,[(x,0.,0.,0.) for x in q],
                                                            source_knots=True)
                        if candidate is None:
                            raise PlanRejected("Integrated surface approach or live geometry rejected")
                        candidate=(*candidate[:3],"INTEGRATED_SURFACE_DYNAMICS_COMPLETE",selected)
                        certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),limits,speed,check_surface)
                        return candidate,candidate[3],None
                    except (PlanRejected,TimeoutError) as exc:
                        node.get_logger().info(f"[FIXED X DYNAMICS] Integrated surface rejected: {exc}")
        # Internal bores explicitly forbid changed TCP/tilt. They do not
        # qualify for the legacy HOLE rounding fallback. Try an exact axial
        # branch/timing search before the general soft-pose spline optimizer.
        strict_bore=bool(targets) and all(
            t.row_index in getattr(node,"fixed_x_internal_rows",set())
            and t.row_index not in constraints for t in targets)
        bore_detail=("Strict bore recovery enabled" if strict_bore else
                     "Strict bore recovery not eligible (requires all rows marked internal and no surface replacement constraints)")
        if strict_bore:
            from Painting_Dynamics import recover_strict_bore
            accepted={}
            corridor=hole_sample_validator(reference,np.zeros(len(reference)))
            def bore_preflight(q,poses,distance,radius):
                def geometry_check(plan):
                    validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),
                        maximum_speed=speed*1.05,surface_distance_m=surface_distance,sample_validator=corridor)
                plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,surface_distance_m=surface_distance,
                    minimum_speed=None,geometry_check=geometry_check,
                    short_stroke=len(poses)<=3,spray_off_leads=True,
                    fixed_adaptive_speed=_adaptive_enabled(node))
                if plan is None:raise PlanRejected("Empty strict bore timing")
                geometry_check(plan)
                selected=[replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
                          for t,p in zip(targets,poses)]
                candidate=node.sampled_axial_stroke(start,selected,
                    [(x,0.,0.,0.) for x in q],source_knots=True)
                if candidate is None:
                    raise PlanRejected("Strict bore live approach or geometry rejected")
                candidate=(*candidate[:3],"BORE_DYNAMICS_COMPLETE",selected)
                certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),
                        limits,speed,corridor)
                accepted["candidate"]=candidate
            try:
                recover_strict_bore(model,targets,reference,
                    [seeds]+([alternate_seed] if alternate_seed is not None else []),
                    v,a,seed_speed,node.args.orientation_limit_deg,bore_preflight,node.check_stop,
                    log=bore_log)
                candidate=accepted["candidate"]
                return candidate,candidate[3],None
            except (PlanRejected,TimeoutError) as exc:
                bore_detail=f"Strict bore recovery rejected: {exc}"
                bore_log(f"{exc}; using existing optimizer")
        chosen={}
        rows=[t.row_index for t in targets]
        robot3_side=not internal and not hole and _robot3_side(model,node,rows)
        exterior=_exterior_surface_arc(model,node,rows) and not any(
            i in getattr(node,"fixed_x_side_windows",{}) or constraints[i].source in
            ("CIRCULAR_VOID_PLANE","INTERNAL_BORE_SURFACE","SIDE_SPRAY_ON_CONNECTOR") for i in rows)
        def numerical_preflight(q,poses,distance,radius,*,strict_surface_speed=False,exterior_clock=None):
            corridor=(hole_sample_validator(reference,np.zeros(len(reference)) if strict_bore else radius)
                      if hole or strict_bore else
                      surface_sample_validator(node,targets,constraints,model,distance) if exterior else None)
            def geometry_check(candidate):
                validate_paint_geometry(candidate,model,poses,list(validation_samples(candidate)),
                    maximum_speed=speed*1.05 if internal else None, surface_distance_m=surface_distance, sample_validator=corridor)
            exterior_window=_exterior_adaptive_window(model,node,rows,speed)
            try:
                if exterior_window is not None and exterior_clock is not None:
                    plan=retime_exterior_window(q,model,v,a,paint_speed=speed,
                        window=exterior_window[0],maximum_speed=exterior_window[1],jerk=j,
                        geometry_check=geometry_check,stop=node.check_stop,preferred_clock=exterior_clock)
                else:
                    plan=retime_paint(q,model,v,a,paint_speed=speed,jerk=j,surface_distance_m=surface_distance,
                                  minimum_speed=None if internal or strict_surface_speed or _adaptive_enabled(node) else adaptive_minimum(speed),geometry_check=geometry_check,
                                  short_stroke=len(poses)<=3,spray_off_leads=True,
                                              fixed_adaptive_speed=_adaptive_enabled(node),actual_tcp_arc=hole or robot3_side or _exterior_surface_arc(model,node,[t.row_index for t in targets]),side_window=side_window,
                                  **({"tight_derivatives":True} if _curvature_surface_enabled(model,node,rows) else {}))
            except PlanRejected as original:
                if exterior_window is None or exterior_clock is not None:raise
                try:
                    plan=retime_exterior_window(q,model,v,a,paint_speed=speed,
                        window=exterior_window[0],maximum_speed=exterior_window[1],jerk=j,
                        geometry_check=geometry_check,stop=node.check_stop,preferred_clock=exterior_clock)
                except PlanRejected as adaptive_error:
                    raise PlanRejected(f"{original}; {adaptive_error}") from original
            if plan is None:
                raise PlanRejected("Empty optimized painting segment")
            geometry_check(plan)
            if hole or exterior:
                # A numerical pass is not a certificate. Keep the live checks
                # inside the optimizer callback so a rejected branch can be
                # replaced by the next stage, at the same requested speed.
                chosen["candidate"]=_live_smoothed_candidate(
                    node,start,targets,reference,q,poses,distance,radius,limits,speed,
                    hole=hole,strict_bore=strict_bore,
                    **({"exterior_clock":exterior_clock} if exterior_clock is not None else {}))
            chosen["radius"]=radius.copy()
        from Reachability_Search import left_positions
        def optimize(seed):
            return optimize_configurations(model,targets,reference,seed,
                constraints,v,a,seed_speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                node.check_stop,corner_allowance=None if strict_bore else allowance,candidate_validator=numerical_preflight,
                **({"strict_bore":True} if strict_bore else {}),
                branch_start=np.asarray(left_positions(start)),
                log=lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}"))
        try:
            try:
                q,poses,distance=optimize(seeds)
            except PlanRejected as first:
                if alternate_seed is None or len(targets)<4 or np.max(np.abs(alternate_seed-seeds))<1e-5:
                    raise
                node.get_logger().info("[FIXED X DYNAMICS] Retrying constrained optimizer with continuity-selected joint branch")
                try:
                    q,poses,distance=optimize(alternate_seed)
                except PlanRejected as second:
                    raise PlanRejected(f"{first}; continuity-seeded optimization: {second}") from second
        except PlanRejected as previous:
            if not exterior:
                raise
            # The legacy integrated SLSQP candidate is capped at 80 rows.
            # Try the scalable, FK-clock-aware recovery only after the existing
            # candidates fail. Do NOT allow a local or global speed reduction.
            from Surface_Dynamics_Recovery import surface_dynamics_candidates
            log=lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}")
            errors=[]
            log(f"Sparse surface recovery: {len(targets)} original rows at {speed*1000:.3f} mm/s")
            source_length=float(np.linalg.norm(np.diff(
                np.asarray([[t.x,t.y,t.z] for t in targets],float),axis=0),axis=1).sum())
            clock_out={}
            def sparse_hypotheses():
                branches=[seeds]
                if alternate_seed is not None and np.max(np.abs(alternate_seed-seeds))>=1e-5:
                    branches.append(alternate_seed)
                # Prefer the branch with more interior room. Preserve the
                # existing selected route as a second hypothesis, not a hard
                # dependency on whichever IK branch happened to be recorded.
                def clearance(q):
                    return float(np.min(np.minimum(q-model.lower,model.upper-q)))
                branches.sort(key=clearance,reverse=True)
                ew=_exterior_adaptive_window(model,node,rows,speed)
                if ew is not None:
                    for i,seed in enumerate(branches):
                        log(f"Adaptive exterior joint branch {i+1}/{len(branches)}; fixed {ew[0]:.3f}s window")
                        yield from surface_dynamics_candidates(model,targets,reference,seed,
                            constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                            node.check_stop,budget=35.,adaptive_window=ew[0],adaptive_cap=ew[1],clock_out=clock_out,log=log)
                clock_out.clear()
                for i,seed in enumerate(branches):
                    log(f"Sparse surface branch {i+1}/{len(branches)}")
                    yield from surface_dynamics_candidates(model,targets,reference,seed,
                        constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                        node.check_stop,budget=18.,log=log)
                if _curvature_surface_enabled(model,node,rows):
                    # Task-space-first collocation is an additional, explicitly
                    # tagged automatic-exterior recovery, not a speed override.
                    for i,seed in enumerate(branches):
                        log(f"Task-space surface branch {i+1}/{len(branches)}")
                        yield from surface_dynamics_candidates(model,targets,reference,seed,
                            constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                            node.check_stop,budget=50.,task_space=True,log=log)
                    for i,seed in enumerate(branches):
                        log(f"Curvature-aware surface branch {i+1}/{len(branches)}")
                        yield from surface_dynamics_candidates(model,targets,reference,seed,
                            constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                            node.check_stop,budget=45.,curvature=True,log=log)
                # An exact boundary knot may be necessary for a valid pose;
                # don't make the interior heuristic a new acceptance gate.
                for seed in branches:
                    if clearance(seed)<.02:
                        log("Sparse surface recovery: retry without interior search padding")
                        yield from surface_dynamics_candidates(model,targets,reference,seed,
                            constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
                            node.check_stop,budget=9.,interior=False,log=log)
                        break
            for q,poses,distance in sparse_hypotheses():
                try:
                    selected_length=float(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1).sum())
                    # Match AT4's existing fixed-window length/speed tolerance.
                    # A geometry adjustment may not silently demand a different
                    # conveyor slot or painting speed.
                    ew=_exterior_adaptive_window(model,node,rows,speed)
                    length_ok=source_length>1e-8 and abs(selected_length-source_length)<=.05*source_length+1e-10
                    if not length_ok and ew is None:
                        raise PlanRejected("Sparse surface candidate length does not fit the original fixed-speed slot")
                    numerical_preflight(q,poses,distance,np.zeros(len(targets)),strict_surface_speed=True,
                                        exterior_clock=clock_out.get("clock"))
                    timing=node._fixed_x_timing_profile or {}
                    if ew is not None and timing.get("profile")==EXTERIOR_ADAPTIVE_PROFILE:
                        if (not np.isclose(timing.get("duration_s",float("nan")),ew[0],atol=1e-8,rtol=0.)
                                or not np.isclose(timing.get("target_mm_s",float("nan")),speed*1000.,atol=1e-6,rtol=0.)
                                or not 0<=timing.get("min_cruise_mm_s",-1.)<=timing.get("max_cruise_mm_s",-1.)<=ew[1]*1000.+1e-5):
                            raise PlanRejected("Adaptive exterior candidate changed its ATX timing or speed cap")
                    elif not length_ok or any(not np.isclose(timing.get(k,float("nan")),speed*1000.,atol=1e-6,rtol=0.)
                           for k in ("min_cruise_mm_s","max_cruise_mm_s")):
                        raise PlanRejected("Sparse surface candidate did not retain exact cruise speed")
                    candidate=chosen["candidate"]
                    return candidate,candidate[3],None
                except (PlanRejected,TimeoutError) as exc:
                    node._fixed_x_timing_profile=None
                    errors.append(str(exc));log(f"Sparse surface candidate rejected: {exc}")
            # Identify observed sharp source corners rather than interpreting a
            # position-only ATX reachability pass as a dynamic certificate.
            xyz=reference[:,:3]
            e=np.diff(xyz,axis=0); length=np.linalg.norm(e,axis=1)
            turns=np.degrees(np.arccos(np.clip(np.sum(e[:-1]*e[1:],axis=1)/
                        np.maximum(length[:-1]*length[1:],1e-20),-1.,1.)))
            sharp=[f"row {targets[i+1].row_index}: {turns[i]:.1f} deg"
                   for i in np.argsort(turns)[::-1][:3] if turns[i]>=30.]
            detail="; ".join(dict.fromkeys(errors)) or "No candidate met all source constraints"
            policy=(f"nominal {speed*1000:.3f} mm/s, adaptive exterior slot retained"
                    if _exterior_adaptive_window(model,node,rows,speed) is not None
                    else f"fixed {speed*1000:.3f} mm/s cruise retained")
            raise PlanRejected(f"{previous}; sparse surface recovery not certified: {detail}; "
                + policy
                + ("; sharp selected TCP turns: "+", ".join(sharp) if sharp else "")) from previous
        candidate=chosen["candidate"] if hole or exterior else _live_smoothed_candidate(
            node,start,targets,reference,q,poses,distance,chosen["radius"],limits,speed,
            hole=hole,strict_bore=strict_bore)
        return candidate,candidate[3],None
    except (ValueError,TimeoutError,RuntimeError) as exc:
        # Keep effective (scaled) live limits in the export diagnostic too,
        # so a raw MoveIt parameter cannot be mistaken for the actual limit.
        _,v,a,j=limits
        effective=(
            f"requested cruise {speed*1000:.1f} mm/s; "
            f"effective acceleration rad/s² [{', '.join(f'{x:.6g}' for x in a)}]; "
            f"effective velocity rad/s [{', '.join(f'{x:.6g}' for x in v)}]; "
            f"effective jerk rad/s³ [{', '.join(f'{x:.6g}' for x in j)}]")
        diagnostic=""
        if getattr(node.args,"report_csv",None):
            try:
                from AT2_Diagnostics import save_failure
                path=save_failure(node,targets,section,limits,seeds,alternate_seed,
                    speed,method,original_error,bore_detail,str(exc),recovery_trace)
                diagnostic=f"; AT2 diagnostic archive: {path}"
                node.get_logger().info(f"[AT2 DIAGNOSTIC] {path} (private numerical data; no execution file)")
            except Exception as diagnostic_error:
                node.get_logger().info(f"[AT2 DIAGNOSTIC] Could not save archive: {diagnostic_error}")
        return result,method,f"{original_error}; {bore_detail}; optimization not certified: {exc}; {effective}{diagnostic}"

def _adaptive_enabled(node):
    return getattr(node.args, "fixed_x_min_paint_speed_mm_s", None) is not None


def certify_or_optimize(node,start,targets,result,method=None,*,optimize=True):
    """AT2 only: keep geometry, search cruise, then use original recovery at minimum."""
    if not _adaptive_enabled(node):
        return _certify_at_speed(node,start,targets,result,method,optimize=optimize)
    from Adaptive_Paint_Speed import search_speed
    maximum=node.args.fixed_x_paint_speed_mm_s
    minimum=node.args.fixed_x_min_paint_speed_mm_s
    node._fixed_x_selected_speed_mm_s=None
    node._fixed_x_timing_profile=None
    def attempt(speed, smooth=False):
        node.args.fixed_x_paint_speed_mm_s=speed
        node.get_logger().info(f"[AT2 SPEED] Trying {speed:.1f} mm/s; full preflight")
        checked, selected_method, error = _certify_at_speed(
            node,start,targets,result,method,optimize=smooth)
        return (checked,selected_method,node._fixed_x_timing_profile),error
    try:
        speed, value, failures=search_speed(minimum,maximum,attempt,node.check_stop)
        if speed is None and optimize:
            node.check_stop()
            value,error=attempt(minimum,True)
            if error is None:
                speed=minimum
            else:
                failures.append(f"Recovery at {minimum:.1f} mm/s: {error}")
        if speed is None:
            node._fixed_x_timing_profile=None
            return result,method,"No certified AT2 speed; "+"; ".join(failures)
        checked, selected_method, timing=value
        node._fixed_x_selected_speed_mm_s=speed
        node._fixed_x_timing_profile=timing
        node.get_logger().info(f"[AT2 SPEED] Certified {speed:.1f} mm/s (range {minimum:.1f}–{maximum:.1f})")
        return checked,selected_method,None
    finally:
        node.args.fixed_x_paint_speed_mm_s=maximum

