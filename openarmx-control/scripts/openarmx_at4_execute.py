#!/usr/bin/env python3
"""AT4 direct joint execution on verified ROS 2 fake hardware only.

The paint-only files never authorize hardware. Reconstruct the exact controller
interpolation, validate all phases against the moving CAD scene, then send one
timed FollowJointTrajectory goal. No Cartesian planner or IK is called.
"""
import argparse
import copy
import itertools
import math
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from scipy.interpolate import BPoly, CubicSpline, make_interp_spline
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"reachability"))
from Painting_Timing import PlanRejected, validate_bounds, validation_samples
from openarmx_at4_replay import load_pair, numbers, JOINTS, RVIZ_TOPIC

NANO = 1_000_000_000
POSITION_TOL = .0001
ANGLE_TOL = math.radians(.1)
SAMPLE_JOINT_TOL = 1e-7


# The control station's normal simulation launches Robot 2 and Robot 3 as
# independent namespaced ros2_control stacks. This exception is ONLY for the
# direct fake-hardware executor; AT3/AT4 analysis keeps its strict graph policy.
SIBLING_NAMESPACES=("/robot2","/robot3")
ACTION_TYPE="control_msgs/action/FollowJointTrajectory"
MANAGER_SERVICE_PREFIX="controller_manager_msgs/srv/"


class GraphNotReady(PlanRejected):
    """Transient discovery condition; never authorizes motion."""


def graph_detail(nodes):
    counts={name:nodes.count((name,"/")) for name in ("move_group","controller_manager")}
    relevant=sorted(f"{ns.rstrip('/')}/{name}" for name,ns in nodes
                    if name in ("move_group","controller_manager") or "trajectory_controller" in name
                    or "reachability" in name)
    return (f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID','0')}; "
            f"/move_group={counts['move_group']}; /controller_manager={counts['controller_manager']}; "
            f"discovered={relevant}")


def require_robot1_nodes(nodes):
    """Distinguish slow discovery from unsafe duplicate/mixed runtimes."""
    nodes=list(nodes)
    counts=[nodes.count(pair) for pair in (("move_group","/"),("controller_manager","/"))]
    if any(c>1 for c in counts):
        raise PlanRejected("AT4 duplicate Robot 1 simulation/MoveIt nodes; stop the extra launch. "+graph_detail(nodes))
    if any(name in ("robot1_reachability_joint_state_publisher",
                    "robot1_reachability_robot_state_publisher") for name,_ in nodes):
        raise PlanRejected("Mixed hardware-free and controller simulation runtimes; stop the separate reachability launch. "+graph_detail(nodes))
    if 0 in counts:
        raise GraphNotReady("Waiting for Robot 1 MoveIt/controller manager. "+graph_detail(nodes))


def wait_for_direct_graph(inspect, pump, *, clock=time.monotonic, timeout=20., stable_time=.75,
                          log=print, check_stop=lambda:None):
    """Wait for complete, stable DDS discovery before the first hardware query."""
    deadline=clock()+timeout
    candidate=None; since=None; last="Discovery has not started"; next_report=clock()
    while True:
        check_stop()
        try:
            siblings=inspect()
        except GraphNotReady as exc:
            candidate=None; since=None; last=str(exc)
        else:
            now=clock()
            if since is None or siblings!=candidate:
                candidate=siblings; since=now
            last=f"Waiting for stable controller graph; known namespaces={list(siblings)}"
            if now-since>=stable_time:
                return siblings
        now=clock()
        if now>=deadline:
            raise PlanRejected(f"AT4 Robot 1 simulation not ready after {timeout:.0f}s: {last}")
        if now>=next_report:
            log(f"[AT4 READINESS] {last}")
            next_report=now+2.
        pump()


def direct_graph(nodes, services, actions, joint_publishers):
    """Verify exact endpoint owners and return the known sibling namespaces.

    Endpoint records are (owner_node, namespace, endpoint, types). Duplicate
    global managers, unknown namespaces and cross-namespace servers fail closed.
    """
    nodes=list(nodes)
    require_robot1_nodes(nodes)
    managers=[ns for name,ns in nodes if name=="controller_manager"]
    if (len(managers)!=len(set(managers)) or
            not set(managers)<={"/",*SIBLING_NAMESPACES}):
        raise PlanRejected(f"AT4 ambiguous controller managers: {managers}; "+graph_detail(nodes))
    siblings=tuple(ns for ns in SIBLING_NAMESPACES if ns in managers)
    # Only the shipped Robot 2/3 namespaces can coexist with Robot 1.
    manager_paths={ns:ns.rstrip("/")+"/controller_manager" for ns in managers}
    controller_names={ns:(ns[1:]+"_" if ns!="/" else "")+"left_joint_trajectory_controller"
                      for ns in managers}
    controller_paths={ns:ns.rstrip("/")+"/"+name for ns,name in controller_names.items()}
    for name,ns,endpoint,types in services:
        if any(t.startswith(MANAGER_SERVICE_PREFIX) for t in types):
            if (name!="controller_manager" or ns not in manager_paths or
                    not endpoint.startswith(manager_paths[ns]+"/")):
                raise PlanRejected(f"AT4 unexpected controller service owner: {ns}/{name} {endpoint}")
    for ns,manager in manager_paths.items():
        for suffix,kind in (("list_hardware_components","ListHardwareComponents"),
                            ("list_controllers","ListControllers")):
            endpoint=manager+"/"+suffix
            owners=[(n,nspace) for n,nspace,path,types in services
                    if path==endpoint and MANAGER_SERVICE_PREFIX+kind in types]
            if not owners:
                raise GraphNotReady(f"Waiting for service {endpoint}; "+graph_detail(nodes))
            if owners!=[("controller_manager",ns)]:
                raise PlanRejected(f"AT4 ambiguous service: {endpoint}; owners={owners}")
    for name,ns,endpoint,types in actions:
        if ACTION_TYPE in types and (ns not in controller_paths or
                name!=controller_names[ns] or endpoint!=controller_paths[ns]+"/follow_joint_trajectory"):
            raise PlanRejected(f"AT4 unexpected trajectory action server: {ns}/{name} {endpoint}")
    for ns,controller in controller_paths.items():
        endpoint=controller+"/follow_joint_trajectory"
        owners=[(n,nspace) for n,nspace,path,types in actions if path==endpoint and ACTION_TYPE in types]
        if not owners:
            raise GraphNotReady(f"Waiting for trajectory server {endpoint}; "+graph_detail(nodes))
        if owners!=[(controller_names[ns],ns)] or nodes.count(owners[0])>1:
            raise PlanRejected(f"AT4 ambiguous trajectory server: {endpoint}; owners={owners}")
        if not nodes.count(owners[0]):
            raise GraphNotReady(f"Waiting for controller node {owners[0]}; "+graph_detail(nodes))
    # Namespaced robot joint-state streams must not be fed into Robot 1.
    if any(ns!="/" for _,ns in joint_publishers):
        raise PlanRejected("AT4 namespaced joint publisher on Robot 1 /joint_states")
    return siblings


def inspect_direct_graph(node):
    from rclpy.action.graph import get_action_server_names_and_types_by_node
    nodes=node.get_node_names_and_namespaces()
    require_robot1_nodes(nodes)
    services=[]; actions=[]
    for name,namespace in sorted(set(nodes)):
        services.extend((name,namespace,endpoint,types) for endpoint,types in
                        node.get_service_names_and_types_by_node(name,namespace))
        actions.extend((name,namespace,endpoint,types) for endpoint,types in
                       get_action_server_names_and_types_by_node(node,name,namespace))
    if sorted(node.get_node_names_and_namespaces())!=sorted(nodes):
        raise GraphNotReady("AT4 controller graph changed during discovery; "+graph_detail(nodes))
    return direct_graph(nodes,services,actions,
                        [(p.node_name,p.node_namespace) for p in node.get_publishers_info_by_topic("/joint_states")])


def verify_sibling_hardware(namespace, components, controllers):
    """Allow only active fake components with isolated sibling command joints."""
    expected={f"openarmx_{namespace[1:]}_left_joint{i}" for i in range(1,8)}
    expected_interfaces={j+"/position" for j in expected}
    if namespace not in SIBLING_NAMESPACES or not components:
        raise PlanRejected(f"AT4 missing sibling fake hardware: {namespace}")
    joints=set()
    for component in components:
        plugin=getattr(component,"plugin_name",getattr(component,"class_type",None))
        legacy=getattr(component,"class_type",None)
        if (plugin not in {"fake_components/GenericSystem","mock_components/GenericSystem"} or
                (legacy and legacy!=plugin) or getattr(getattr(component,"state",None),"label",None)!="active"):
            raise PlanRejected(f"AT4 unverified sibling hardware: {namespace} {plugin!r}")
        interfaces=[i.name.split("/")[0] for i in component.command_interfaces]
        if not set(interfaces)<=expected:
            raise PlanRejected(f"AT4 sibling hardware has foreign joints: {namespace}")
        joints.update(interfaces)
    if joints!=expected:
        raise PlanRejected(f"AT4 incomplete sibling hardware: {namespace}")
    name=namespace[1:]+"_left_joint_trajectory_controller"
    active=[c for c in controllers if c.state=="active" and c.name==name]
    if (len(active)!=1 or active[0].type!="joint_trajectory_controller/JointTrajectoryController" or
            set(active[0].claimed_interfaces)!=expected_interfaces or
            any(c.state=="active" and c.name!=name and c.claimed_interfaces for c in controllers)):
        raise PlanRejected(f"AT4 sibling controller claims not isolated: {namespace}")


# Same fixed Robot 1 placement used by Control Station's
# _world_pose_to_robot_base and the ATX/AT4 cell geometry. Cell World is not
# necessarily the planning model's frame named "world".
ROBOT1_CELL_BASE_POSE=(.9400,.6550,.8000,0.,0.,180.)


def matrix_from_pose(xyz,rpy):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_euler("xyz",rpy,degrees=True).as_matrix()
    t[:3,3]=xyz
    return t


def cell_product_transform(x,y,z,roll,pitch,yaw):
    world_robot=matrix_from_pose(ROBOT1_CELL_BASE_POSE[:3],ROBOT1_CELL_BASE_POSE[3:])
    return np.linalg.inv(world_robot)@matrix_from_pose((x,y,z),(roll,pitch,yaw))


def verify_product_in_frame(obj,vertices,faces,target,frame_to_base,check):
    """Compare the complete CAD in Robot 1 base using the original tolerance."""
    from AT3_Scene import FRAME,pose_matrix,rigid
    from AT4_Scene import _pose_message
    if obj is None:
        raise RuntimeError("AT4 expected product collision object is missing")
    frame=obj.header.frame_id
    try:
        transform=rigid(frame_to_base(frame))
        # Normalize just the message pose; do not copy or alter the mesh,
        # original scene snapshot, vertices, triangles or connectivity.
        normalized=obj
        if frame!=FRAME:
            normalized=copy.copy(obj)
            normalized.header=copy.copy(obj.header)
            normalized.header.frame_id=FRAME
            if hasattr(obj,"pose"):
                normalized.pose=_pose_message(transform@pose_matrix(obj.pose),copy.deepcopy(obj.pose))
            else:
                normalized.mesh_poses=[_pose_message(transform@pose_matrix(p),copy.deepcopy(p))
                                       for p in obj.mesh_poses]
        # Original check retains rigid pose, shape, every vertex and triangle,
        # topology and exact original coordinate tolerance in Robot 1 base.
        check(normalized,vertices,faces,target,identity_frames=(FRAME,))
    except (ValueError,RuntimeError) as exc:
        raise RuntimeError(
            f"AT4 product collision verification failed: frame={frame!r}; "
            f"meshes={len(obj.meshes)}, mesh_poses={len(obj.mesh_poses)}, "
            f"primitives={len(obj.primitives)}, planes={len(obj.planes)}; "
            f"expected Robot 1 XYZ={target[:3,3].tolist()}; {exc}") from exc


def make_plan(times, q, v, a, *, paint=False, speed=0.):
    times = np.asarray(times, float)
    q, v, a = [np.asarray(x, float) for x in (q,v,a)]
    if (times.ndim != 1 or len(times)<2 or np.any(np.diff(times)<=0)
            or any(x.shape != (len(times),7) or not np.isfinite(x).all() for x in (q,v,a))):
        raise PlanRejected("Invalid timed joint knots")
    spline = BPoly.from_derivatives(times, np.stack((q,v,a),axis=1))
    return dict(times=times,positions=q,velocities=v,accelerations=a,spline=spline,
                duration=times[-1]-times[0],paint=paint,cruise_speed=speed)


def bounds(plan, model, limits):
    validate_bounds(plan["spline"],model.lower,model.upper,*limits,subdivide_derivatives=True)


def clock_knots(samples):
    """Collapse only sub-resolution knots; verify all original samples later."""
    t = np.asarray([round(s.t*NANO) for s in samples], dtype=np.int64)
    q = np.asarray([s.joints for s in samples])
    keep = [0]
    for i in range(1,len(t)-1):
        if t[i]-t[keep[-1]] >= 100_000 and t[-1]-t[i]>=100_000:
            keep.append(i)
    keep.append(len(t)-1)
    if t[-1]<=t[0] or np.any(np.diff(t[keep])<=0):
        raise PlanRejected("AT4 samples cannot be represented on controller clock")
    return t/NANO,q,t[keep]/NANO,q[keep]


def verify_geometry(plan, samples, model):
    """Check every saved joint/TCP and dense interpolated compensated TCP."""
    t = np.asarray([round(s.t*NANO)/NANO for s in samples])
    q = np.asarray([s.joints for s in samples])
    if np.max(np.abs(plan["spline"](t)-q)) > SAMPLE_JOINT_TOL:
        raise PlanRejected("Controller spline does not retain saved AT4 joints")
    poses=np.asarray([s.pose for s in samples])
    # Slerp needs unique times. A sub-nanosecond duplicate is checked below
    # against its original joint and TCP before constructing the interpolant.
    unique=np.r_[True,np.diff(t)>0]
    for ti, qi, pose in zip(t,q,poses):
        p,r,*_=model.fk(qi)
        if (np.linalg.norm(p-pose[:3])>1e-6
                or (Rotation.from_matrix(r).inv()*Rotation.from_quat(pose[3:])).magnitude()>1e-5):
            raise PlanRejected("Saved AT4 joints do not match CSV TCP/live model")
        p,r,*_=model.fk(plan["spline"](ti))
        if (np.linalg.norm(p-pose[:3])>POSITION_TOL
                or (Rotation.from_matrix(r).inv()*Rotation.from_quat(pose[3:])).magnitude()>ANGLE_TOL):
            raise PlanRejected("Interpolated controller knot lost AT4 TCP")
    tt, pp = t[unique], poses[unique]
    orient = Slerp(tt,Rotation.from_quat(pp[:,3:]))
    for ti,qi in validation_samples(plan):
        p,r,*_=model.fk(qi)
        ref=np.array([np.interp(ti,tt,pp[:,j]) for j in range(3)])
        if (np.linalg.norm(p-ref)>POSITION_TOL
                or (Rotation.from_matrix(r).inv()*orient(ti)).magnitude()>ANGLE_TOL):
            raise PlanRejected("Dense controller spline differs from compensated AT4 TCP")


def paint_plan(samples, model, limits, *, require_lead=False, require_stop=False):
    original_t, original_q, t,q = clock_knots(samples)
    zero=np.zeros(7)
    errors=[]
    for method in ("quintic","cubic","clamped"):
        try:
            local=t-t[0]
            if method=="quintic":
                source=make_interp_spline(local,q,k=5)
            elif method=="cubic":
                source=CubicSpline(local,q)
            else:
                source=CubicSpline(local,q,bc_type=((1,zero),(1,zero)))
            v,a=source(local,1),source(local,2)
            # AT4 may have nonzero endpoint velocity (moving conveyor and
            # fixed-time spray); transfer polynomials match that actual state.
            plan=make_plan(t,q,v,a,paint=True,speed=samples[0].speed_mm_s/1000)
            bounds(plan,model,limits)
            verify_geometry(plan,samples,model)
            # Endpoint derivatives are reconstructed, not saved in the AT4 pair.
            # Try another valid reconstruction if the boundary cannot be joined.
            if require_lead:
                plan["lead"]=leading_plan(plan,model,limits)
            if require_stop:
                plan["stop"]=stopping_plan(plan,model,limits)
            return plan
        except (ValueError,RuntimeError) as exc:
            errors.append(f"{method}: {exc}")
    raise PlanRejected("Fixed AT4 timing cannot be certified: "+"; ".join(errors))


def transfer_plan(points, model, limits, *, start=None,end=None, start_va=None,end_va=None):
    """Joint-only C2 transfer with exact boundary velocity/acceleration."""
    points=np.asarray(points,float)
    zero=np.zeros(7)
    sv,sa=start_va if start_va is not None else (zero,zero)
    ev,ea=end_va if end_va is not None else (zero,zero)
    if len(points)<2:
        raise PlanRejected("No joint transfer")
    # Allocate each edge time by its length and boundary motion. Search fixed
    # durations deterministically; interior joint-only route knots are at rest.
    delta=np.abs(np.diff(points,axis=0))
    weights=np.maximum(.02,np.maximum(np.max(2*delta/limits[0],axis=1),
                                      np.sqrt(np.max(6*delta/limits[1],axis=1))))
    weights[0]=max(weights[0],np.max(np.abs(sv)/limits[1]))
    weights[-1]=max(weights[-1],np.max(np.abs(ev)/limits[1]))
    minimum=float(weights.sum())
    if start is not None and end is not None:
        durations=[end-start]
    else:
        durations=np.unique(np.r_[minimum*np.geomspace(.5,8.,28),.02,.05,.1,.2,.5,1.,2.,4.,8.])
        durations=durations[durations<=30.]
    v=np.zeros_like(points); a=np.zeros_like(points)
    v[0],a[0],v[-1],a[-1]=sv,sa,ev,ea
    last=None
    for d in durations:
        if d<=0: continue
        d=math.ceil(d*NANO)/NANO if start is None or end is None else d
        begin=end-d if start is None else start
        finish=begin+d if end is None else end
        t=np.rint((begin+np.r_[0,np.cumsum(weights)/weights.sum()*d])*NANO)/NANO
        t[0],t[-1]=round(begin*NANO)/NANO,round(finish*NANO)/NANO
        try:
            p=make_plan(t,points,v,a)
            refined=np.unique(np.rint(np.concatenate([np.linspace(l,r,5) for l,r in zip(t,t[1:])])*NANO)/NANO)
            p=make_plan(refined,p["spline"](refined),p["spline"](refined,1),p["spline"](refined,2))
            bounds(p,model,limits)
            return p
        except PlanRejected as exc: last=exc
    raise PlanRejected(f"Joint transfer timing not certified: {last}")


def boundary_ramp(q,v,a,model,limits,t,*,lead=False):
    """C2 rest transition with independently timed joint acceleration ramps.

    Work outwards from paint in a local clock. For the lead-in, time reversal
    changes velocity sign but not acceleration. Linear acceleration ramps and
    a constant acceleration segment stop each joint without extrapolating its
    paint acceleration for the whole approach. Hold early-stopping joints at
    rest; assemble the exact piecewise polynomial at common controller knots.
    """
    w=-v if lead else v
    zero=np.zeros(7)
    velocity,acceleration,jerk=limits
    if np.any(np.abs(w)>velocity+1e-9) or np.any(np.abs(a)>acceleration+1e-9):
        raise PlanRejected("Paint boundary derivatives exceed joint limits")
    errors=[]
    # Millisecond-aligned intervals keep ROS times exact and avoid near-zero
    # intervals when different joints stop at almost the same time.
    quantum=.002
    for ramp_ticks in (2,3,5,8,12,20,32,50,75,125,250):
        r=ramp_ticks*quantum
        for scale in (.95,.8,.6,1.):
            axes=[]
            for j in range(7):
                if abs(w[j])<=1e-12 and abs(a[j])<=1e-12:
                    axes.append(None)
                    continue
                p_ticks=max(0,math.ceil((abs(w[j]+.5*a[j]*r)/(scale*acceleration[j])-r)/quantum))
                p=p_ticks*quantum
                peak=-(w[j]+.5*a[j]*r)/(r+p)
                ticks=[0,ramp_ticks]
                acc=[a[j],peak]
                if p_ticks:
                    ticks.append(ramp_ticks+p_ticks)
                    acc.append(peak)
                ticks.append(2*ramp_ticks+p_ticks)
                acc.append(0.)
                u=np.array(ticks)*quantum
                pos=[q[j]]; vel=[w[j]]
                for i,h in enumerate(np.diff(u)):
                    pos.append(pos[-1]+vel[-1]*h+(2*acc[i]+acc[i+1])*h*h/6)
                    vel.append(vel[-1]+(acc[i]+acc[i+1])*h/2)
                vel[-1]=0.
                poly=BPoly.from_derivatives(u,np.stack((pos,vel,acc),axis=1))
                axes.append((ticks,poly,pos[-1]))
            ticks=sorted({0,*[k for axis in axes if axis is not None for k in axis[0]]})
            if len(ticks)<2 or ticks[-1]*quantum>5.:
                continue
            u=np.array(ticks)*quantum
            positions=np.empty((len(u),7)); velocities=np.zeros_like(positions); accelerations=np.zeros_like(positions)
            for j,axis in enumerate(axes):
                if axis is None:
                    positions[:,j]=q[j]
                    continue
                end=axis[0][-1]*quantum
                active=u<end
                positions[:,j]=axis[2]
                positions[active,j]=axis[1](u[active])
                velocities[active,j]=axis[1](u[active],1)
                accelerations[active,j]=axis[1](u[active],2)
            positions[0],velocities[0],accelerations[0]=q,w,a
            if lead:
                times=t-u[::-1]
                positions,velocities,accelerations=positions[::-1],-velocities[::-1],accelerations[::-1]
            else:
                times=t+u
            try:
                result=make_plan(np.rint(times*NANO)/NANO,positions,velocities,accelerations)
                bounds(result,model,limits)
                return result
            except PlanRejected as exc:
                errors.append(str(exc))
    raise PlanRejected("Independent joint acceleration ramps not certified: "+
                       (errors[0] if errors else "no admissible ramp duration"))


def rest_transition(paint, model, limits, *, lead=False):
    idx=0 if lead else -1
    q,v,a=(paint[key][idx] for key in ("positions","velocities","accelerations"))
    if np.max(np.abs(v))<=1e-9 and np.max(np.abs(a))<=1e-7:
        return None
    t=paint["times"][idx]
    zero=np.zeros(7)
    # Use the new bounded ramp first, then retain the original taper as a
    # fallback. Neither path may change the paint endpoint or clock.
    try:
        return boundary_ramp(q,v,a,model,limits,t,lead=lead)
    except PlanRejected as exc:
        ramp_error=str(exc)
    errors=[]
    for duration in np.geomspace(.02,5.,45):
        d=math.ceil(duration*NANO)/NANO
        target=q+(-.5 if lead else .5)*d*v+d*d*a/12
        try:
            if lead:
                result=make_plan([round((t-d)*NANO)/NANO,t],[target,q],[zero,v],[zero,a])
            else:
                result=make_plan([t,round((t+d)*NANO)/NANO],[q,target],[v,zero],[a,zero])
            bounds(result,model,limits)
            return result
        except PlanRejected as exc:
            errors.append(str(exc))
    name="lead-in" if lead else "braking trajectory"
    raise PlanRejected(f"Joint {name} not certified: {ramp_error}; original taper first rejection: {errors[0]}; "
                       f"boundary q={q.tolist()}, dq={v.tolist()}, ddq={a.tolist()}")


def stopping_plan(paint, model, limits):
    return rest_transition(paint,model,limits)


def leading_plan(paint, model, limits):
    return rest_transition(paint,model,limits,lead=True)


class CollisionRejected(PlanRejected):
    pass


def dense_check(plan, collision, world_x, conveyor, *, check_geometry=None):
    """Retain original joint sampling and maximum 1 mm product displacement."""
    previous=None
    count=0
    def check(t,q):
        nonlocal count
        count+=1
        if not collision(world_x(t),q):
            raise CollisionRejected(f"Collision or invalid joint state at t={t:.6f}s, X={world_x(t):.6f}m")
    for t,q in validation_samples(plan):
        if previous is not None:
            n=max(1, math.ceil((t-previous)*conveyor/.001))
            for u in np.linspace(previous,t,n+1)[1:-1]:
                check(float(u),plan["spline"](u))
        check(t,q)
        previous=t
    return count


def combine(phases, model, limits):
    """One continuous C2 action, exact nanosecond clock; no inter-stroke pause."""
    t=[]; q=[]; v=[]; a=[]
    origin=phases[0]["times"][0]
    for phase in phases:
        ts=np.rint((phase["times"]-origin)*NANO).astype(np.int64)
        start=0
        if t:
            if (ts[0]!=t[-1] or np.max(np.abs(phase["positions"][0]-q[-1]))>1e-9
                    or np.max(np.abs(phase["velocities"][0]-v[-1]))>1e-8
                    or np.max(np.abs(phase["accelerations"][0]-a[-1]))>1e-7):
                raise PlanRejected("AT4 sequence has discontinuous joint state or timing")
            start=1
        t.extend(ts[start:]); q.extend(phase["positions"][start:])
        v.extend(phase["velocities"][start:]); a.extend(phase["accelerations"][start:])
    result=make_plan(np.asarray(t)/NANO,q,v,a)
    bounds(result,model,limits)
    return result,origin


def prepare(samples, initial, model, limits, conveyor, collision, *, route=None, log=print, minimum_x=0.):
    """All paints plus joint-space approach/gaps, prevalidated before dispatch."""
    groups=[tuple(s) for _,s in itertools.groupby(samples,key=lambda s:s.group)]
    first=samples[0]
    moving_start=first.t
    def x(t): return first.world_x+(max(t,moving_start)-first.t)*conveyor
    paints=[]
    for idx,g in enumerate(groups):
        p=paint_plan(g,model,limits,require_lead=idx==0,require_stop=idx==len(groups)-1)
        paints.append(p)
        log(f"[AT4 EXEC] Group {g[0].group}: saved timing {p['duration']:.6f}s, {len(g)} samples")
    phases=[]
    # Pre-position at rest while the virtual conveyor is parked at the
    # lead-in origin. Only the short validated lead-in and paint schedule
    # consume forward conveyor travel. ATX painting times remain unchanged.
    lead=paints[0]["lead"]
    if lead is not None:
        moving_start=lead["times"][0]
        entry=lead["positions"][0]
    else:
        moving_start=paints[0]["times"][0]
        entry=paints[0]["positions"][0]
    if x(moving_start)<minimum_x-1e-9:
        raise PlanRejected("Conveyor lead-in exceeds available start range")
    if np.max(np.abs(initial-entry))>1e-9:
        def initial_candidate(points):
            tr=transfer_plan(points,model,limits,end=moving_start)
            count=dense_check(tr,collision,x,conveyor)
            log(f"[AT4 EXEC] Stationary-conveyor joint approach certified: {tr['duration']:.3f}s, {count} collision samples; parked X={x(moving_start):.6f}m")
            return tr
        try:
            tr=initial_candidate([initial,entry])
        except CollisionRejected:
            if route is None: raise
            points=route(initial,entry,x(moving_start))
            if points is None: raise PlanRejected("No joint-space approach")
            tr=initial_candidate(points)
        phases.append(tr)
    if lead is not None:
        count=dense_check(lead,collision,x,conveyor)
        log(f"[AT4 EXEC] Moving lead-in certified: {lead['duration']:.3f}s, {count} collision samples")
        phases.append(lead)
    previous=None
    for idx,p in enumerate(paints):
        start_q=p["positions"][0] if previous is None else previous["positions"][-1]
        end_q=p["positions"][0]
        start=None if previous is None else previous["times"][-1]
        end=p["times"][0]
        zero=np.zeros(7)
        start_va=(p["velocities"][0],p["accelerations"][0]) if previous is None else (previous["velocities"][-1],previous["accelerations"][-1])
        end_va=(p["velocities"][0],p["accelerations"][0])
        continuous=(np.max(np.abs(start_q-end_q))<=1e-9
                    and np.max(np.abs(start_va[0]-end_va[0]))<=1e-8
                    and np.max(np.abs(start_va[1]-end_va[1]))<=1e-7)
        if previous is not None and start==end:
            if not continuous:
                raise PlanRejected("No positive intergroup transfer time")
        elif previous is None and continuous:
            pass
        else:
            label="approach" if previous is None else "intergroup transfer"
            def candidate(points):
                tr=transfer_plan(points,model,limits,start=start,end=end,start_va=start_va,end_va=end_va)
                if x(tr["times"][0])<minimum_x-1e-9:
                    raise PlanRejected("Approach exceeds available conveyor start range")
                count=dense_check(tr,collision,x,conveyor)
                log(f"[AT4 EXEC] {label} certified: {tr['duration']:.3f}s, {count} collision samples")
                return tr
            try:
                tr=candidate([start_q,end_q])
            except CollisionRejected:
                if route is None: raise
                log(f"[AT4 EXEC] {label}: direct joint edge rejected; trying joint-only planner")
                points=route(start_q,end_q,x(end if start is None else (start+end)/2))
                if points is None: raise PlanRejected(f"No validated joint-only {label}")
                tr=candidate(points)
            phases.append(tr)
        count=dense_check(p,collision,x,conveyor)
        log(f"[AT4 EXEC] Paint group {groups[idx][0].group}: {count} moving-scene checks passed")
        phases.append(p)
        previous=p
    stop=previous["stop"]
    if stop is not None:
        count=dense_check(stop,collision,x,conveyor)
        log(f"[AT4 EXEC] stopping motion certified: {stop['duration']:.3f}s, {count} collision samples")
        phases.append(stop)
    combined,origin=combine(phases,model,limits)
    # Revalidate the exact combined ROS-clock polynomial, not just phase-local
    # time derivatives. The combined representation is authoritative.
    for phase in phases:
        t=phase["times"]-origin
        if (np.max(np.abs(combined["spline"](t)-phase["positions"]))>1e-8
                or np.max(np.abs(combined["spline"](t,1)-phase["velocities"]))>1e-6
                or np.max(np.abs(combined["spline"](t,2)-phase["accelerations"]))>1e-4):
            raise PlanRejected("Combined controller interpolation changed")
    return combined,origin,x


def run(args):
    import rclpy
    import trimesh
    from rclpy.time import Time
    from rclpy.duration import Duration
    from rclpy.action import ActionClient
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType as PT
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTolerance
    from sensor_msgs.msg import JointState
    from rclpy.qos import qos_profile_sensor_data
    from action_msgs.msg import GoalStatus
    from trajectory_msgs.msg import JointTrajectoryPoint
    from visualization_msgs.msg import Marker,MarkerArray
    from moveit_msgs.srv import GetStateValidity
    from controller_manager_msgs.srv import ListControllers,ListHardwareComponents
    from openarmx_validated_painting import Runtime,FRAME,TIP,GROUP,scene_fingerprints,assert_scene_unchanged
    from AT4_Scene import MovingScene,AnalysisBudget,move_message
    from AT3_Scene import check_product as strict_check_product,rigid
    from AT4_Simulation import simulation_limits,limit_snapshot,verify_live_limits
    from Painting_Limits import LIMIT_KEYS
    from Axial_IK import AxialIK
    samples=load_pair(args.csv,args.conveyor_mm_s)
    y,z,roll,pitch,yaw=numbers(args.product_pose,5)
    if not args.mesh.is_file() or args.mesh.suffix.lower()!=".stl":
        raise PlanRejected("Select original product STL")
    mesh=trimesh.load(str(args.mesh),force="mesh",process=True)
    if not isinstance(mesh,trimesh.Trimesh) or not mesh.is_watertight:
        raise PlanRejected("Select closed product STL")
    vertices=np.asarray(mesh.vertices,float)*.001
    faces=np.asarray(mesh.faces,int)
    args.velocity_scale=args.acceleration_scale=1.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    runtime=None; session=None; goal_handle=None; pending=None; action=None
    marker_pub=None
    display_lease=Path("/tmp/openarmx_at4_execution_visual.json")
    lease_owned=False
    stop=False
    def cancel(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,cancel)
    signal.signal(signal.SIGTERM,cancel)
    def check_stop():
        if stop: raise InterruptedError("AT4 simulation stopped")
    try:
        runtime=Runtime(args)
        node=runtime.node
        print(f"[AT4 READINESS] Discovering simulation controllers (up to 20s); ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID','0')}",flush=True)
        siblings=wait_for_direct_graph(lambda:inspect_direct_graph(node),
            lambda:rclpy.spin_once(node,timeout_sec=.1),
            log=lambda msg:print(msg,flush=True),check_stop=check_stop)
        print(f"[AT4 EXEC] Robot 1 controller=/controller_manager; independent simulation namespaces={list(siblings)}",flush=True)

        frame_snapshots={}
        def frame_to_base(frame):
            if frame==FRAME:
                return np.eye(4)
            if frame!="world":
                raise PlanRejected(f"Unverified product collision frame {frame!r}; expected {FRAME!r} or ROS world")
            # Only the planning-model world alias may be converted. Verify
            # the live TF and reject a changed relation during the transaction.
            deadline=time.monotonic()+5.
            while not runtime.tf.can_transform(FRAME,frame,Time()):
                check_stop()
                if time.monotonic()>deadline:
                    raise PlanRejected(f"Missing TF from collision frame {frame} to {FRAME}")
                rclpy.spin_once(node,timeout_sec=.05)
            value=runtime.tf.lookup_transform(FRAME,frame,Time()).transform
            t=np.eye(4)
            t[:3,:3]=Rotation.from_quat([value.rotation.x,value.rotation.y,value.rotation.z,value.rotation.w]).as_matrix()
            t[:3,3]=[value.translation.x,value.translation.y,value.translation.z]
            t=rigid(t)
            if frame in frame_snapshots:
                if not np.allclose(t,frame_snapshots[frame],atol=1e-9,rtol=0):
                    raise PlanRejected(f"Collision frame {frame} changed during AT4 preflight")
            else:
                frame_snapshots[frame]=t.copy()
                print(f"[AT4 FRAME] Live collision frame {frame} -> {FRAME}: XYZ={t[:3,3].tolist()}",flush=True)
            return t

        class DirectMovingScene(MovingScene):
            def check_product(self,obj,matrix):
                verify_product_in_frame(obj,self.vertices,self.faces,matrix,frame_to_base,strict_check_product)

            def pose_move_message(self,previous,old,target,message_type):
                return move_message(previous,old,target,message_type,
                                     previous_to_base=frame_to_base(previous.header.frame_id))

            def graph_mode(self):
                if inspect_direct_graph(self.node)!=siblings:
                    raise PlanRejected("AT4 sibling simulation graph changed")
                return "fake_hardware"

        # The inherited scene transaction still verifies the live Robot 1
        # fake hardware and all collision scene/state checks on every sample.
        # Recheck the isolated sibling hardware at each execution gate.
        for ns in siblings:
            for suffix,typ in (("list_hardware_components",ListHardwareComponents),
                               ("list_controllers",ListControllers)):
                service=ns+"/controller_manager/"+suffix
                runtime.clients[service]=node.create_client(typ,service)

        def verify_controller():
            if inspect_direct_graph(node)!=siblings:
                raise PlanRejected("AT4 sibling simulation graph changed")
            runtime.verify_simulation()
            for ns in siblings:
                prefix=ns+"/controller_manager/"
                components=runtime.call(prefix+"list_hardware_components",ListHardwareComponents.Request()).component
                controllers=runtime.call(prefix+"list_controllers",ListControllers.Request()).controller
                verify_sibling_hardware(ns,components,controllers)
            controllers=runtime.call("/controller_manager/list_controllers",ListControllers.Request()).controller
            active=[c for c in controllers if c.name=="left_joint_trajectory_controller" and c.state=="active"]
            expected={j+"/position" for j in JOINTS}
            if len(active)!=1 or set(active[0].claimed_interfaces)!=expected:
                raise PlanRejected("Robot 1 position controller claims not exclusive")
            if any(c.state=="active" and c.name!=active[0].name and
                   any(i.split("/")[0] in JOINTS for i in c.claimed_interfaces) for c in controllers):
                raise PlanRejected("Competing Robot 1 controller")
            req=GetParameters.Request(names=["use_sim_time","joints"])
            vals=runtime.call("/left_joint_trajectory_controller/get_parameters",req).values
            if (len(vals)!=2 or vals[0].type!=PT.PARAMETER_BOOL or vals[0].bool_value
                    or vals[1].type!=PT.PARAMETER_STRING_ARRAY or set(vals[1].string_array_value)!=set(JOINTS)
                    or len(vals[1].string_array_value)!=len(JOINTS)):
                raise PlanRejected("AT4 direct execution needs the seven-joint wall-clock controller")
            if node.get_parameter("use_sim_time").value:
                raise PlanRejected("AT4 action client clock differs from controller")
            if inspect_direct_graph(node)!=siblings:
                raise PlanRejected("AT4 controller graph changed during verification")
        verify_controller()
        def transform(x):
            return cell_product_transform(x,y,z,roll,pitch,yaw)
        start_transform=transform(args.current_x)
        print(f"[AT4 FRAME] Cell World X={args.current_x:.6f}m -> {FRAME} XYZ={start_transform[:3,3].tolist()}",flush=True)
        budget=AnalysisBudget(900.)
        session=DirectMovingScene(node,vertices,faces,transform(args.current_x),budget)
        if session.runtime_mode!="fake_hardware":
            raise PlanRejected("No actual fake controller runtime")
        if session.original_product is not None:
            print(f"[AT4 FRAME] Registered product verified: {len(faces)} CAD triangles in Robot 1 base",flush=True)
        else:
            print("[AT4 FRAME] No initial product object; temporary CAD will be verified before motion",flush=True)
        description=session.read_description("move_group")
        model=AxialIK(description,FRAME,TIP,JOINTS)
        param=node.create_client(GetParameters,"/move_group/get_parameters")
        req=GetParameters.Request(names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in JOINTS for k in LIMIT_KEYS])
        values=session.call(param,req).values
        snapshot=limit_snapshot(req.names,values,PT)
        limits,live_acc=simulation_limits(model,values,PT,session.runtime_mode)
        print(f"[AT4 EXEC] SIMULATION ONLY: acceleration {limits[1].tolist()}, live {live_acc.tolist()}; velocity {limits[0].tolist()}",flush=True)
        runtime.base_state=session.original.robot_state
        validity=node.create_client(GetStateValidity,"/check_state_validity")
        count=0; begin=time.monotonic(); last_report=begin; placed_x=None
        print("[AT4 EXEC] Preflight started; checking full moving CAD collision scene (no controller motion yet; 900s maximum)",flush=True)
        def collision(x,q):
            nonlocal count,last_report,placed_x
            check_stop(); budget.check()
            if placed_x is None or x != placed_x:
                session.place(transform(x))
                placed_x=x
            check=GetStateValidity.Request(group_name=GROUP,robot_state=runtime.state_with(q))
            valid=session.call(validity,check).valid
            session.verify()
            count+=1
            if time.monotonic()-last_report>=5.:
                last_report=time.monotonic()
                print(f"[AT4 EXEC] Collision checks={count}; elapsed={last_report-begin:.1f}s; X={x:.6f}m",flush=True)
            return valid
        def route(start,target,x):
            nonlocal placed_x
            session.place(transform(x))
            placed_x=x
            points=runtime.approach(start,target)
            session.verify()
            return points
        initial=session.arm.copy()
        plan,origin,x_of_t=prepare(samples,initial,model,limits,args.conveyor_mm_s/1000,collision,
                                    route=route,log=lambda msg:print(msg,flush=True))
        verify_live_limits(req.names,snapshot,session.call(param,req).values,PT)
        if session.read_description("move_group")!=description:
            raise PlanRejected("Robot model changed during AT4 motion preflight")
        session.restore()
        check_stop()
        verify_controller()
        scene=runtime.scene()
        signature=scene_fingerprints(scene)
        session.check_background(scene)
        if np.max(np.abs(runtime.joint_state(scene)-initial))>1e-6:
            raise PlanRejected("Robot moved since AT4 preflight")
        # No actions are sent until all geometry, timing, and moving-scene
        # checks above have completed and the original scene was restored.
        action=ActionClient(node,FollowJointTrajectory,"/left_joint_trajectory_controller/follow_joint_trajectory")
        if not action.wait_for_server(timeout_sec=5.):
            raise PlanRejected("Fake joint trajectory action unavailable")
        verify_controller()
        check_stop()
        assert_scene_unchanged(signature,scene_fingerprints(runtime.scene()),"before AT4 action")
        verify_live_limits(req.names,snapshot,runtime.call("/move_group/get_parameters",req).values,PT)
        feedback=[]
        def on_joint_state(msg):
            if len(msg.name)!=len(msg.position) or len(set(msg.name))!=len(msg.name):
                return
            if not all(j in msg.name for j in JOINTS):
                return
            idx=[msg.name.index(j) for j in JOINTS]
            q=np.asarray([msg.position[i] for i in idx],float)
            if np.isfinite(q).all():
                feedback.append((time.monotonic(),q))
                del feedback[:-50]
        subscription=node.create_subscription(JointState,"/joint_states",on_joint_state,qos_profile_sensor_data)
        deadline=time.monotonic()+3.
        while len(feedback)<2 or feedback[-1][0]-feedback[0][0]<.15:
            check_stop()
            if time.monotonic()>deadline: raise PlanRejected("Missing fresh simulated joint feedback")
            rclpy.spin_once(node,timeout_sec=.025)
        if any(np.max(np.abs(q-initial))>.001 for _,q in feedback):
            raise PlanRejected("Simulated robot is not stationary at the validated start")
        if np.max(np.abs(feedback[-1][1]-feedback[0][1])) > .0002:
            raise PlanRejected("Simulated robot moving before AT4 action")
        assert_scene_unchanged(signature,scene_fingerprints(runtime.scene()),"after AT4 start feedback")
        verify_controller()
        check_stop()
        verify_live_limits(req.names,snapshot,runtime.parameters(req.names),PT)
        if runtime.parameters(["robot_description"])[0].string_value!=description:
            raise PlanRejected("Robot model changed before AT4 action")
        if np.max(np.abs(runtime.joint_state(runtime.scene())-initial))>1e-6:
            raise PlanRejected("Robot moved before AT4 action")
        for frame in frame_snapshots: frame_to_base(frame)
        goal=FollowJointTrajectory.Goal()
        goal.trajectory.joint_names=list(JOINTS)
        goal.path_tolerance=[JointTolerance(name=j,position=.02) for j in JOINTS]
        goal.goal_tolerance=[JointTolerance(name=j,position=.001) for j in JOINTS]
        goal.goal_time_tolerance=Duration(seconds=2.).to_msg()
        for t,q,v,a in zip(plan["times"],plan["positions"],plan["velocities"],plan["accelerations"]):
            p=JointTrajectoryPoint(positions=q.tolist(),velocities=v.tolist(),accelerations=a.tolist())
            p.time_from_start.sec,p.time_from_start.nanosec=divmod(round(t*NANO),NANO)
            goal.trajectory.points.append(p)
        start_clock=node.get_clock().now()+Duration(seconds=4.)
        goal.trajectory.header.stamp=start_clock.to_msg()
        marker_pub=node.create_publisher(MarkerArray,RVIZ_TOPIC,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        mesh_uri=args.mesh.resolve().as_uri()
        def product_marker(x,delete=False):
            nonlocal lease_owned
            if not delete:
                # Suppress only the static STL display (not its collision
                # object); the existing visualizer restores it on expiry.
                temp=display_lease.with_name(display_lease.name+f".{os.getpid()}.tmp")
                temp.write_text(json.dumps(dict(pid=os.getpid(),mesh=str(args.mesh.resolve()),
                    monotonic=time.monotonic())),encoding="utf-8")
                os.replace(temp,display_lease)
                lease_owned=True
            m=Marker(); m.header.frame_id=FRAME; m.header.stamp=node.get_clock().now().to_msg()
            m.ns="at4_executing_product"; m.id=0; m.type=Marker.MESH_RESOURCE
            m.action=Marker.DELETE if delete else Marker.ADD
            t=transform(x)
            m.mesh_resource=mesh_uri
            m.pose.position.x,m.pose.position.y,m.pose.position.z=map(float,t[:3,3])
            m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,Rotation.from_matrix(t[:3,:3]).as_quat())
            m.scale.x=m.scale.y=m.scale.z=.001
            m.color.r,m.color.g,m.color.b,m.color.a=.25,.85,.75,.8
            m.lifetime.sec=1
            marker_pub.publish(MarkerArray(markers=[m]))
        pending=action.send_goal_async(goal)
        deadline=time.monotonic()+3.
        while not pending.done():
            check_stop()
            if time.monotonic()>deadline: raise PlanRejected("AT4 action acknowledgement timed out")
            rclpy.spin_once(node,timeout_sec=.02)
        goal_handle=pending.result(); pending=None
        if goal_handle is None or not goal_handle.accepted:
            raise PlanRejected("AT4 action rejected")
        if node.get_clock().now()>=start_clock:
            raise PlanRejected("AT4 action acknowledged after synchronized start")
        print(f"[AT4 EXEC] Direct controller goal accepted: {len(goal.trajectory.points)} knots; "
              f"{plan['duration']:.3f}s total; paint starts at X={samples[0].world_x:.6f}m",flush=True)
        result=goal_handle.get_result_async()
        deadline=time.monotonic()+plan["duration"]+17
        next_scene_check=time.monotonic()
        next_marker=0.
        while not result.done():
            check_stop()
            if time.monotonic()>deadline: raise PlanRejected("AT4 action timed out")
            rclpy.spin_once(node,timeout_sec=.02)
            elapsed=(node.get_clock().now()-start_clock).nanoseconds/NANO
            if time.monotonic()>=next_marker:
                product_marker(x_of_t(origin+min(max(elapsed,0.),plan["duration"])))
                next_marker=time.monotonic()+1/30
            if time.monotonic()>=next_scene_check:
                # No live product writes during the action: moving CAD was
                # checked before dispatch, overlay uses the identical clock.
                assert_scene_unchanged(signature,scene_fingerprints(runtime.scene()),"during AT4 fake execution")
                next_scene_check=time.monotonic()+.5
        response=result.result()
        if response.status!=GoalStatus.STATUS_SUCCEEDED or response.result.error_code!=FollowJointTrajectory.Result.SUCCESSFUL:
            raise PlanRejected(f"AT4 controller failed: {response.result.error_string}")
        goal_handle=None
        if np.max(np.abs(runtime.joint_state(runtime.scene())-plan["positions"][-1]))>.001:
            raise PlanRejected("AT4 controller endpoint differs from solved joints")
        product_marker(x_of_t(origin+plan["duration"]),delete=True)
        print("[AT4 EXEC COMPLETE] Fake controller finished; no spray or real hardware commands.",flush=True)
    finally:
        try:
            if runtime is not None:
                if pending is not None:
                    rclpy.spin_until_future_complete(runtime.node,pending,timeout_sec=5.)
                    if pending.done(): goal_handle=pending.result()
                if goal_handle is not None and goal_handle.accepted:
                    future=goal_handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(runtime.node,future,timeout_sec=5.)
                    if future.done():
                        result=goal_handle.get_result_async()
                        rclpy.spin_until_future_complete(runtime.node,result,timeout_sec=5.)
                    else:
                        print("[AT4 EXEC] Fake goal cancellation not acknowledged",flush=True)
                if session is not None:
                    session.restore()
        finally:
            if lease_owned:
                try:
                    lease=json.loads(display_lease.read_text())
                    if lease.get("pid")==os.getpid(): display_lease.unlink(missing_ok=True)
                except (OSError,ValueError,TypeError):
                    pass
            if action is not None: action.destroy()
            if runtime is not None: runtime.close()
            if rclpy.ok(): rclpy.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,required=True)
    parser.add_argument("--mesh",type=Path,required=True)
    parser.add_argument("--conveyor-mm-s",type=float,required=True)
    parser.add_argument("--product-pose",type=float,nargs=5,required=True)
    parser.add_argument("--current-x",type=float,required=True)
    parser.add_argument("--execute-fake-hardware",action="store_true",required=True)
    args=parser.parse_args()
    try:
        if not math.isfinite(args.current_x): raise ValueError("Invalid current product X")
        run(args)
    except (Exception,KeyboardInterrupt) as exc:
        parser.exit(1,f"[AT4 EXEC FAILED] {exc}\n")


if __name__=="__main__":
    main()
