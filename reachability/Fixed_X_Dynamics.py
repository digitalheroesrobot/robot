"""Live analysis-only integration of the shared stationary controller retimer."""
import copy
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from Painting_Plan import capture_section
from Painting_Timing import (PlanRejected, TransferPathRejected, clean_positions, retime, validation_samples,
                             validate_paint_geometry, checked_transfer)
from Painting_Dynamics import optimize_configurations
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Waypoint_Alternatives import (pose_geometry, valid_replacement, SurfaceConstraint,
                                   axial_roll_deg, validate_alternative_path)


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
    def fk_points(path):
        out=[]
        for x in path:
            stop()
            out.append(model.fk(x)[0])
        return np.asarray(out)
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
    return model,velocity,acceleration,jerk


def certify(node,start,section,limits,speed,sample_validator=None):
    from Reachability_Search import set_left_positions, left_positions
    model,v,a,j=limits
    # The controller requires exact connectivity, including inter-group transfers.
    current=np.asarray(left_positions(start))
    for segment in section["segments"]:
        points=clean_positions(segment["positions"])
        if np.max(np.abs(current-points[0]))>1e-8:
            raise PlanRejected("Disconnected selected joint path")
        current=points[-1]
    # Check painting before potentially costly transfers.
    for segment in reversed(section["segments"]):
        paint=segment["kind"]=="paint"
        def check(plan):
            samples=list(validation_samples(plan))
            if paint:
                validate_paint_geometry(plan,model,section["poses"],samples,
                                        sample_validator=sample_validator)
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
                                   + (f", {plan.get('path_mode','NATURAL_CUBIC')}" if paint else ""))
        if paint:
            plan=retime(segment["positions"],model,v,a,paint_speed=speed,jerk=j)
            if plan is None:
                raise PlanRejected("Empty painting segment")
            check(plan)
        else:
            checked_transfer(segment["positions"],model,v,a,jerk=j,check=check,
                             log=lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}"))


def certify_or_optimize(node,start,targets,result,method=None):
    method=method or (result[3] if len(result)>3 else "CARTESIAN_COMPLETE")
    speed=node.args.fixed_x_paint_speed_mm_s/1000.
    try:
        if not hasattr(node,"_fixed_x_live_limits"):
            node._fixed_x_live_limits=get_limits(node)
        limits=node._fixed_x_live_limits
        section=capture_section(node,targets,result,1,method)
    except (ValueError,TypeError,RuntimeError,TimeoutError,AttributeError) as exc:
        return result,method,str(exc)
    try:
        certify(node,start,section,limits,speed)
        return result,method,None
    except (PlanRejected,TimeoutError) as exc:
        original_error=str(exc)
        node.get_logger().info(f"[FIXED X DYNAMICS] Fast path at {speed*1000:.1f} mm/s: {exc}; optimizing")
    try:
        model,v,a,j=limits
        constraints=node.alternative_constraints
        seeds=source_seeds(model,section["segments"][-1]["positions"],section["poses"],
                           node.check_stop,lambda msg:node.get_logger().info(f"[FIXED X DYNAMICS] {msg}"))
        q,poses,distance=optimize_configurations(model,targets,section["poses"],seeds,
            constraints,v,a,speed,node.args.fixed_x_max_tilt_deg,node.args.orientation_limit_deg,
            node.check_stop)
        selected=[replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
                  for t,p in zip(targets,poses)]
        path=[(x,0.,0.,0.) for x in q]
        # Retain original surface checks, including between waypoints.
        if all(t.row_index in constraints for t in targets):
            if not validate_alternative_path(model,targets,constraints,
                    [(p,x,d,0.,0.) for p,x,d in zip(selected,q,distance)],node.check_stop,
                    tilt_deg=node.args.fixed_x_max_tilt_deg):
                raise PlanRejected("Smoothed joint path violates original surface corridor")
        candidate=node.sampled_axial_stroke(start,selected,path,source_knots=True)
        if candidate is None:
            raise PlanRejected("Smoothed geometry or live approach/collision checks failed")
        candidate=(*candidate[:3],"SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE",selected)
        # Validate original surface at exact retimed spline samples; don't only
        # verify the changed TCP poses. Non-surface targets retain original TCP.
        def check_surface(i,alpha,joints,p,r):
            node.check_stop()
            ta,tb=targets[i:i+2]
            ca,cb=constraints.get(ta.row_index),constraints.get(tb.row_index)
            if ca is None or cb is None:
                if ca is not None or cb is not None:
                    raise PlanRejected("Mixed surface/pose-only edge cannot certify changed geometry")
                return
            ha,ra=pose_geometry(ta,ca); hb,rb=pose_geometry(tb,cb)
            hit=(1-alpha)*ha+alpha*hb
            orientation=Slerp([0.,1.],Rotation.from_matrix([ra,rb]))(alpha).as_matrix()
            d=(1-alpha)*distance[i]+alpha*distance[i+1]
            c=SurfaceConstraint((0.,0.,d),(1-alpha)*ca.minimum_m+alpha*cb.minimum_m,
                                (1-alpha)*ca.maximum_m+alpha*cb.maximum_m,"INTERPOLATED")
            if (valid_replacement(model,joints,d,hit,orientation,c,node.args.fixed_x_max_tilt_deg) is None
                    or abs(axial_roll_deg(orientation,r))>node.args.orientation_limit_deg+1e-6):
                raise PlanRejected(f"Retimed spray geometry violates source surface on edge {i+1}")
        certify(node,start,capture_section(node,targets,candidate,1,candidate[3]),limits,speed,check_surface)
        return candidate,candidate[3],None
    except (ValueError,TimeoutError,RuntimeError) as exc:
        return result,method,f"{original_error}; optimization not certified: {exc}"
