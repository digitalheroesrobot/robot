#!/usr/bin/env python3
"""Independent Robot 1 painting workspace screen; never commands a robot.

A sampled numerical pass is not a collision or execution certificate. Only
a caller that validates the hypothetical time-varying scene may produce a
scene-validated interval. Rows and group order are kept unchanged.
"""
from dataclasses import dataclass, replace
import argparse
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from Axial_IK import AxialIK
from Conveyor_Search import relative_times
from World_X_Search import hand_reach_bound

JOINTS = [f"openarmx_left_joint{i}" for i in range(1, 8)]
BASE = "openarmx_body_link0"
TIP = "openarmx_left_hand_tcp"


@dataclass(frozen=True)
class Target:
    row_index: int
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    group_id: str


def geometry_envelope(model, targets, rel_s, direction, speed, reference_x):
    """Necessary reach-sphere intersection (absolute starting World X)."""
    center, radius, axial = hand_reach_bound(model)
    p = np.array([[t.x,t.y,t.z] for t in targets])
    axes = Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()[:,:,2]
    v = p - axial*axes - center + speed*np.asarray(rel_s)[:,None]*direction
    projection = v @ direction
    ortho = v - projection[:,None]*direction
    discr = radius**2 - np.sum(ortho**2, axis=1)
    if np.any(discr < -1e-10):
        return None
    root = np.sqrt(np.maximum(discr, 0.))
    low = reference_x + float(np.max(-projection-root))
    high = reference_x + float(np.min(-projection+root))
    return (low,high) if low <= high else None


def grid(lo, hi, step, reference):
    """All X samples on a uniform grid anchored at the current product X."""
    low = math.ceil((lo-reference)/step-1e-10)
    high = math.floor((hi-reference)/step+1e-10)
    if high-low > 10000:
        raise ValueError("Over 10,000 X samples; increase resolution or narrow the scan range.")
    return [reference+i*step for i in range(low,high+1)]


def intervals(samples, status, travel, *, key="status"):
    """Never bridge an untested, rejected or timed-out grid point."""
    result = []
    run = []
    for sample in [*samples, {}]:
        if sample.get(key) == status:
            run.append(sample)
        elif run:
            # Prefer good normalized joint-limit margin, then the middle.
            mid = (run[0]["x"]+run[-1]["x"])/2
            best = max(run, key=lambda s: (s["margin"],-abs(s["x"]-mid)))
            result.append(dict(start_x_min=run[0]["x"],start_x_max=run[-1]["x"],
                               finish_x_min=run[0]["x"]+travel,finish_x_max=run[-1]["x"]+travel,
                               recommended_start_x=best["x"], sample_count=len(run)))
            run = []
    return result


def coarse_order(points, reference, step):
    """Explore the whole envelope at ~50 mm before filling the original grid."""
    if not points:
        return []
    stride=max(1,int(round(.05/step)))
    nearest=min(range(len(points)),key=lambda i:abs(points[i]-reference))
    coarse=set(range(0,len(points),stride)) | {len(points)-1,nearest}
    order=[nearest]
    coarse.remove(nearest)
    while coarse:
        # Farthest-first covers distant, potentially useful positions early.
        # Ties prefer the interior of the envelope.
        mid=(len(points)-1)/2
        item=max(coarse,key=lambda i:(min(abs(i-j) for j in order),-abs(i-mid),-i))
        order.append(item)
        coarse.remove(item)
    return [points[i] for i in order]


class WorkspaceCandidateTimeout(TimeoutError):
    def __init__(self,longest,total):
        super().__init__(f"candidate budget; longest IK chain {longest}/{total} (not a validated path)")
        self.longest=longest


def fast_axial_solve(model, position, orientation, seed, check):
    """Workspace-only warm-start predictor; never relax the existing IK tolerances.

    A bounded damped Newton step avoids launching a full least-squares solve
    for every small neighboring TCP displacement. Fall back to the original
    solver when the predictor cannot meet the original pose tolerances.
    """
    if not hasattr(model,"fk"):
        return None
    q=np.clip(np.asarray(seed,dtype=float),model.lower,model.upper)
    axis=orientation[:,2]
    for _ in range(8):
        check()
        p,r,jp,ja=model.fk(q)
        delta_p=position-p
        delta_a=axis-r[:,2]
        ep=float(np.linalg.norm(delta_p))
        ea=float(np.linalg.norm(delta_a))
        if ep<=1e-5 and ea<=1e-4:
            roll=math.degrees(math.atan2((orientation.T@r)[1,0],(orientation.T@r)[0,0]))
            return q.copy(),roll,ep,ea
        J=np.vstack((jp,.25*ja))
        residual=np.r_[delta_p,.25*delta_a]
        # Damp the inverse near singular configurations and clip to joint
        # bounds. The final FK check, not the predictor, establishes accuracy.
        try:
            dq=J.T @ np.linalg.solve(J@J.T + 1e-8*np.eye(6),residual)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(dq)):
            return None
        largest=float(np.max(np.abs(dq)))
        if largest>.15: dq*=.15/largest
        proposal=np.clip(q+dq,model.lower,model.upper)
        if np.max(np.abs(proposal-q))<1e-10:
            return None
        q=proposal
    return None


def workspace_candidate(model, targets, rel, seed, velocity, acceleration, stop, deadline, *, dynamic_only=False):
    """Trace connected IK first; optionally seek a separate dynamically screened branch.

    The first pass deliberately does not discard a complete IK path because
    its timing fails. The optional second pass uses the unchanged hard
    motion limits to prune candidate branches more efficiently.
    """
    p=np.array([[t.x,t.y,t.z] for t in targets])
    r=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    seeds=list(model.seeds(seed,12))
    acceleration_rejected=False
    velocity_rejected=False
    longest=0

    def check():
        stop()
        if time.monotonic()>=deadline:
            raise WorkspaceCandidateTimeout(longest,len(targets))

    def solve(i, q, warm=False):
        check()
        item=fast_axial_solve(model,p[i],r[i],q,check) if warm else None
        if item is None:
            check()
            item=model.solve(p[i],r[i],q)
        if item is None or not np.all(np.isfinite(item[0])) or not math.isfinite(item[1]):
            return None
        if abs(item[1])>180.+1e-6 or np.any(item[0]<model.lower) or np.any(item[0]>model.upper):
            return None
        return item

    for reverse in (False,True):
        order=list(range(len(targets)))
        if reverse:
            order.reverse()
        distinct=[]
        for initial in seeds:
            first=solve(order[0],initial)
            if first is None or any(np.max(np.abs(first[0]-q))<.1 for q in distinct):
                continue
            distinct.append(first[0])
            path=[first]
            longest=max(longest,1)
            last_rate=None
            last_dt=None
            for a,b in zip(order,order[1:]):
                item=solve(b,path[-1][0],warm=True)
                if item is None:
                    break
                dt=abs(float(rel[b]-rel[a]))
                delta=item[0]-path[-1][0]
                rate=delta/dt
                if np.any(np.abs(delta)>math.radians(15)):
                    break
                if dynamic_only and np.any(np.abs(rate)>velocity+1e-9):
                    velocity_rejected=True
                    break
                if dynamic_only and last_rate is not None and np.any(np.abs(rate-last_rate)/((dt+last_dt)/2)>acceleration+1e-9):
                    acceleration_rejected=True
                    break
                path.append(item)
                longest=max(longest,len(path))
                last_rate,last_dt=rate,dt
            if len(path)!=len(targets):
                continue
            if reverse:
                path.reverse()
            if model.checked_samples(targets,path,stop=check) is not None:
                return path, "KINEMATIC_ONLY"
    return None, ("ACCELERATION_SCREEN_REJECTED" if acceleration_rejected
                  else "VELOCITY_SCREEN_REJECTED" if velocity_rejected else "NO_NUMERICAL_CANDIDATE")


def screen_motion(path, rel, velocity, acceleration):
    """Finite-difference interior motion screen; no controller retiming."""
    q=np.asarray([item[0] for item in path],dtype=float)
    dt=np.diff(rel)
    rate=np.diff(q,axis=0)/dt[:,None]
    accel=np.diff(rate,axis=0)/((rel[2:]-rel[:-2])/2)[:,None]
    vr=float(np.max(np.abs(rate)/velocity))
    ar=float(np.max(np.abs(accel)/acceleration)) if len(accel) else 0.
    if np.any(np.abs(rate)>velocity+1e-9):
        status="VELOCITY_SCREEN_REJECTED"
    elif np.any(np.abs(accel)>acceleration+1e-9):
        status="ACCELERATION_SCREEN_REJECTED"
    else:
        status="DYNAMIC_PASS"
    vj=int(np.unravel_index(np.argmax(np.abs(rate)/velocity),rate.shape)[1])
    aj=int(np.unravel_index(np.argmax(np.abs(accel)/acceleration),accel.shape)[1]) if len(accel) else None
    return dict(dynamic_status=status, velocity_limit_ratio=vr, acceleration_limit_ratio=ar,
                peak_velocity_joint=vj+1, peak_acceleration_joint=aj+1 if aj is not None else None)



def scan_group(model, targets, seed, velocity, acceleration, *, reference_x,
               direction, speed, paint_speed, spacing, step, x_limits=None,
               budget_s=120., candidate_budget_s=5., stop=lambda:None,
               progress=lambda _:None, validate_scene=None, candidate_solver=None):
    if len(targets) < 2:
        raise ValueError("Each painted group must contain at least two waypoints.")
    direction = np.asarray(direction,dtype=float)
    velocity = np.asarray(velocity,dtype=float)
    acceleration = np.asarray(acceleration,dtype=float)
    seed = np.asarray(seed,dtype=float)
    if (direction.shape != (3,) or not np.isclose(np.linalg.norm(direction),1.,atol=1e-8)
            or any(not math.isfinite(v) or v<=0 for v in (paint_speed,spacing,step,budget_s,candidate_budget_s)
            or not math.isfinite(speed) or speed < 0)
            or not math.isfinite(reference_x)
            or velocity.shape != seed.shape or acceleration.shape != seed.shape
            or not all(np.all(np.isfinite(v)) for v in (velocity,acceleration,seed))
            or np.any(velocity<=0) or np.any(acceleration<=0)):
        raise ValueError("Invalid workspace motion parameters.")
    rel = relative_times(targets,paint_speed,spacing)
    travel = speed*float(rel[-1])
    envelope = geometry_envelope(model, targets, rel, direction, speed, reference_x)
    report = dict(group_id=targets[0].group_id, waypoint_count=len(targets),
                  source_row_start=targets[0].row_index, source_row_end=targets[-1].row_index,
                  painting_time_s=float(rel[-1]), conveyor_travel_m=travel,
                  geometric_start_envelope_m=envelope, samples=[], numerical_intervals=[],
                  kinematic_intervals=[], dynamic_intervals=[], scene_validated_intervals=[])
    if envelope is None:
        report["status"]="NO_GEOMETRIC_ENVELOPE"
        return report
    lo,hi = envelope
    if x_limits is not None:
        xmin,xmax = map(float,x_limits)
        if not math.isfinite(xmin) or not math.isfinite(xmax) or xmin>=xmax:
            raise ValueError("Invalid manual World X bounds.")
        lo,hi = max(lo,xmin),min(hi,xmax-travel)
    if hi < lo:
        report["status"]="NO_START_IN_SEARCH_RANGE"
        return report
    if speed == 0:
        if not lo <= reference_x <= hi:
            report["status"]="NO_START_IN_SEARCH_RANGE"
            return report
        lo=hi=reference_x
    points=grid(lo,hi,step,reference_x)
    report["scan_start_bounds_m"]=[lo,hi]
    if not points:
        report["status"]="NO_GRID_SAMPLE"
        return report
    deadline=time.monotonic()+budget_s
    retries=[]
    # Coarse samples are still genuine points on the configured grid. A
    # measured pass is never inferred at an untested neighboring position.
    coarse=coarse_order(points,reference_x,step)
    pending=set(points)
    samples={}
    warm_seeds={}
    report["coarse_sample_count"]=len(coarse)
    report["candidate_budget_s"]=candidate_budget_s
    progress(f"Group {targets[0].group_id}: broad scan {len(coarse)} of {len(points)} grid samples, "
             f"then {step*1000:g} mm refinement; {candidate_budget_s:g}s/candidate, {budget_s:g}s/group")

    def shifted_at(x):
        shifted=[]
        for t,dt in zip(targets,rel):
            p=np.array([t.x,t.y,t.z])+(x-reference_x+speed*dt)*direction
            shifted.append(replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2])))
        return shifted

    def record_path(sample, path, shifted):
        q=np.asarray([item[0] for item in path])
        margin=float(np.min(np.minimum(q-model.lower,model.upper-q)/(model.upper-model.lower)))
        sample["kinematic_status"]="KINEMATIC_PASS"
        sample["margin"]=max(margin,sample.get("margin",margin))
        sample.update(screen_motion(path,rel,velocity,acceleration))
        sample["status"]=sample["dynamic_status"]
        if sample["dynamic_status"]=="DYNAMIC_PASS":
            sample["dynamic_margin"]=margin
            # Keep the interval recommendation tied to the actual dynamic
            # branch's joint-limit margin rather than an earlier IK path.
            if validate_scene is not None:
                if validate_scene(sample["x"],shifted,rel,path):
                    sample["status"]="SCENE_SAMPLED_PASS"
                else:
                    sample["status"]="SCENE_REJECTED"
            else:
                sample["status"]="KINEMATIC_ONLY" # legacy numerical-pass alias
        return q[0]

    def evaluate_x(x, extra_budget=None):
        stop()
        shifted=shifted_at(x)
        sample=dict(x=x,status="NO_NUMERICAL_CANDIDATE",
                    kinematic_status="NO_NUMERICAL_CANDIDATE",dynamic_status="NOT_TESTED")
        try:
            # Reuse a validated nearby branch, never a partial failed chain.
            nearest=min(warm_seeds,key=lambda a:abs(a-x)) if warm_seeds else None
            start_seed=seed if nearest is None else warm_seeds[nearest]
            candidate_deadline=min(deadline,time.monotonic()+(extra_budget or candidate_budget_s))
            if candidate_solver is None:
                path, _=workspace_candidate(
                    model,shifted,rel,start_seed,velocity,acceleration,stop,candidate_deadline)
            else:
                path=candidate_solver(model,shifted,rel,start_seed,velocity,180.,math.radians(15),
                                      stop,candidate_deadline,12)
            if path is not None:
                branch_seed=record_path(sample,path,shifted)
                warm_seeds[x]=branch_seed.copy()
                if sample["dynamic_status"]!="DYNAMIC_PASS" and candidate_solver is None:
                    retries.append((sample,branch_seed.copy()))
        except TimeoutError as exc:
            if sample["kinematic_status"]!="KINEMATIC_PASS":
                sample["status"]=sample["kinematic_status"]="TIMEOUT"
                sample["timeout_detail"]=str(exc)
                sample["longest_ik_chain"]=getattr(exc,"longest",0)
            else:
                sample["status"]="DYNAMIC_SEARCH_TIMEOUT"
        samples[x]=sample
        pending.discard(x)
        ratios = (f" velocity={sample['velocity_limit_ratio']:.2f}x limit"
                  f" (J{sample['peak_velocity_joint']})"
                  f" acceleration={sample['acceleration_limit_ratio']:.2f}x limit"
                  f" (J{sample['peak_acceleration_joint'] or '—'})"
                  if "velocity_limit_ratio" in sample else "")
        progress(f"Group {targets[0].group_id}: {len(samples)}/{len(points)} X={x:.4f} m "
                 f"IK={sample['kinematic_status']} timing={sample['dynamic_status']}{ratios}"
                 + (f" — {sample['timeout_detail']}" if "timeout_detail" in sample else ""))

    for x in coarse:
        if time.monotonic()>=deadline:
            break
        evaluate_x(x)

    # If broad exploration yielded no pass, revisit the most promising
    # timed-out chains once with a longer cap before dense refinement.
    # Existing test/injection callers retain their explicit solver policy.
    if not warm_seeds and candidate_solver is None:
        timed_out=sorted((s for s in samples.values() if s["kinematic_status"]=="TIMEOUT"),
                         key=lambda s:(-s.get("longest_ik_chain",0),abs(s["x"]-reference_x)))
        for sample in timed_out[:3]:
            if time.monotonic()+candidate_budget_s*.5>=deadline:
                break
            progress(f"Group {targets[0].group_id}: retry X={sample['x']:.4f} m with longer IK budget")
            evaluate_x(sample["x"],extra_budget=candidate_budget_s*2)
            if warm_seeds:
                break

    # Fill actual 5 mm (or user-configured) neighbors of confirmed passes
    # first. If no pass exists, use the most isolated remaining grid points.
    while pending and time.monotonic()<deadline:
        if warm_seeds:
            x=min(pending,key=lambda a:(min(abs(a-b) for b in warm_seeds),abs(a-reference_x),a))
        elif samples:
            x=max(pending,key=lambda a:(min(abs(a-b) for b in samples),-abs(a-reference_x),-a))
        else:
            x=min(pending,key=lambda a:abs(a-reference_x))
        evaluate_x(x)
    report["samples"]=list(samples.values())+[dict(x=y,status="UNTESTED_BUDGET",
            kinematic_status="UNTESTED_BUDGET",dynamic_status="NOT_TESTED") for y in pending]

    # Try other branches only after the primary kinematic scan. A failed
    # branch is not evidence that every IK branch must violate dynamics.
    for sample,branch_seed in retries:
        stop()
        if time.monotonic()>=deadline:
            sample["dynamic_search_status"]="ALTERNATIVES_NOT_TESTED_BUDGET"
            continue
        shifted=shifted_at(sample["x"])
        try:
            path,_=workspace_candidate(model,shifted,rel,branch_seed,velocity,acceleration,
                stop,min(deadline,time.monotonic()+candidate_budget_s),dynamic_only=True)
            if path is not None:
                record_path(sample,path,shifted)
                sample["dynamic_search_status"]="ALTERNATIVE_FOUND"
            else:
                sample["dynamic_search_status"]="NO_ALTERNATIVE_FOUND"
        except TimeoutError:
            sample["dynamic_search_status"]="ALTERNATIVES_TIMEOUT"
        progress(f"Group {targets[0].group_id}: alternate X={sample['x']:.4f} m "
                 f"IK={sample['kinematic_status']} timing={sample['dynamic_status']} "
                 f"{sample['dynamic_search_status']}")
    report["samples"].sort(key=lambda s:s["x"])
    report["kinematic_intervals"]=intervals(report["samples"],"KINEMATIC_PASS",travel,key="kinematic_status")
    dynamic_samples=[dict(s,margin=s.get("dynamic_margin",s.get("margin",0.))) for s in report["samples"]]
    report["dynamic_intervals"]=intervals(dynamic_samples,"DYNAMIC_PASS",travel,key="dynamic_status")
    report["numerical_intervals"]=intervals(dynamic_samples,"KINEMATIC_ONLY",travel)
    report["scene_validated_intervals"]=intervals(dynamic_samples,"SCENE_SAMPLED_PASS",travel)
    report["status"]="SAMPLED_SCAN_INCOMPLETE" if any(s["kinematic_status"] in ("TIMEOUT","UNTESTED_BUDGET") for s in report["samples"]) else "SAMPLED_SCAN_COMPLETE"
    report["dynamic_search_incomplete"]=any(s.get("dynamic_search_status") in
        ("ALTERNATIVES_TIMEOUT","ALTERNATIVES_NOT_TESTED_BUDGET") or s["dynamic_status"]=="NOT_TESTED"
        for s in report["samples"])
    return report


def read_ros_service(client, request, spin, *, name, stage,
                     timeouts=(10.,20.,30.), discovery_timeout=10.,
                     log=lambda message: print(message,flush=True)):
    """Bounded retry for read-only ROS requests. No stale or fallback values."""
    last_error="no response"
    for attempt,timeout in enumerate(timeouts,1):
        log(f"[WORKSPACE] {stage}: {name}, attempt {attempt}/{len(timeouts)}, timeout {timeout:g}s")
        if not client.wait_for_service(timeout_sec=discovery_timeout):
            last_error="service unavailable"
            log(f"[WORKSPACE] {stage}: {last_error}")
            continue
        future=None
        try:
            future=client.call_async(request)
            spin(future,timeout_sec=timeout)
            if not future.done():
                last_error=f"no response within {timeout:g}s"
            elif future.exception() is not None:
                last_error=f"service exception: {future.exception()}"
            else:
                response=future.result()
                if response is not None:
                    log(f"[WORKSPACE] {stage}: received")
                    return response
                last_error="empty service response"
        except (RuntimeError,TimeoutError) as exc:
            last_error=str(exc)
        finally:
            if future is not None and not future.done():
                # Do not accumulate pending requests when a slow server
                # later replies to a previous attempt.
                try:
                    client.remove_pending_request(future)
                except (AttributeError,KeyError):
                    pass
                future.cancel()
        log(f"[WORKSPACE] {stage}: {last_error}; retrying" if attempt<len(timeouts)
            else f"[WORKSPACE] {stage}: {last_error}")
    raise RuntimeError(f"{stage} failed: {name}: {last_error} after {len(timeouts)} attempts. "
                       "Check that MoveIt is running, idle and responding to ROS 2 service calls. "
                       "No workspace result was generated.")


def live_model():
    """Read the running Robot 1 model, current joints and MoveIt limits only."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    rclpy.init()
    node=None
    executor=None
    try:
        node=rclpy.create_node("painting_workspace_reader")
        executor=SingleThreadedExecutor()
        executor.add_node(node)
        params=node.create_client(GetParameters,"/move_group/get_parameters")
        scene_client=node.create_client(GetPlanningScene,"/get_planning_scene")

        def get_params(names, stage):
            request=GetParameters.Request()
            request.names=names
            response=read_ros_service(params,request,executor.spin_until_future_complete,
                name="/move_group/get_parameters",stage=stage)
            if len(response.values)!=len(names):
                raise RuntimeError(f"{stage}: incomplete parameter response")
            return response.values

        # Large URDF and small joint-limit fields are intentionally separate
        # requests, allowing a slow/unresponsive service stage to be identified.
        description=get_params(["robot_description"],"Robot description")[0]
        if description.type!=ParameterType.PARAMETER_STRING or not description.string_value:
            raise RuntimeError("Live robot_description unavailable from /move_group.")
        urdf=description.string_value
        model=AxialIK(urdf,BASE,TIP,JOINTS)
        urdf_limits={j.get("name"):j.find("limit") for j in ET.fromstring(urdf).findall("joint")}
        prefix="robot_description_planning.joint_limits."

        def limits(kind):
            names=[prefix+j+"."+k for j in JOINTS for k in (f"has_{kind}_limits",f"max_{kind}")]
            values=get_params(names,f"Joint {kind} limits")
            result=[]
            for i,joint in enumerate(JOINTS):
                flag,value=values[2*i:2*i+2]
                if flag.type!=ParameterType.PARAMETER_BOOL or not flag.bool_value:
                    raise RuntimeError(f"Missing enabled {kind} limits for {joint}")
                if value.type==ParameterType.PARAMETER_INTEGER:
                    number=float(value.integer_value)
                elif value.type==ParameterType.PARAMETER_DOUBLE:
                    number=float(value.double_value)
                else:
                    raise RuntimeError(f"Missing numeric {kind} limit for {joint}")
                if not math.isfinite(number) or number<=0:
                    raise RuntimeError(f"Invalid {kind} limit for {joint}")
                result.append(number)
            return result

        velocity=limits("velocity")
        accel=limits("acceleration")
        for i,joint in enumerate(JOINTS):
            urdf_velocity=float(urdf_limits[joint].get("velocity"))
            if not math.isfinite(urdf_velocity) or urdf_velocity<=0:
                raise RuntimeError(f"Invalid URDF velocity limit for {joint}")
            velocity[i]=min(velocity[i],urdf_velocity)
        scene_req=GetPlanningScene.Request()
        scene_req.components.components=PlanningSceneComponents.ROBOT_STATE
        scene=read_ros_service(scene_client,scene_req,executor.spin_until_future_complete,
                               name="/get_planning_scene",stage="Current Robot 1 state")
        state=scene.scene.robot_state.joint_state
        if len(state.name)!=len(state.position) or len(set(state.name))!=len(state.name):
            raise RuntimeError("Invalid current robot joint state.")
        positions=dict(zip(state.name,state.position))
        if any(j not in positions for j in JOINTS):
            raise RuntimeError("Current robot state does not contain all Robot 1 arm joints.")
        seed=[positions[j] for j in JOINTS]
        if not np.all(np.isfinite(seed)) or np.any(np.asarray(seed)<model.lower) or np.any(np.asarray(seed)>model.upper):
            raise RuntimeError("Current Robot 1 joints are outside the URDF limits.")
        print("[WORKSPACE] Live model, joint limits and current robot state verified.",flush=True)
        return model,seed,velocity,accel
    finally:
        if executor is not None:
            if node is not None:
                executor.remove_node(node)
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("output")
    args=parser.parse_args()
    config=json.loads(Path(args.request).read_text())
    if config.get("robot")!="robot1":
        raise ValueError("Painting workspace currently supports Robot 1 only.")
    model,seed,velocity,accel=live_model()
    # Retain the current Analyse Trajectory defaults: velocity 1.0 and
    # acceleration scaling 0.10. No controller settings are changed.
    accel=np.asarray(accel)*.10
    groups=[]
    for raw in config["groups"]:
        targets=[Target(**t) for t in raw]
        groups.append(scan_group(model,targets,seed,velocity,accel,
            reference_x=config["reference_x"],direction=config["direction"],
            speed=config["speed"],paint_speed=config["paint_speed"],
            spacing=config["spacing"],step=config["step"],x_limits=config.get("x_limits"),
            progress=lambda message: print(message,flush=True)))
    report=dict(status="THREE_LEVEL_WORKSPACE_SCREEN_ONLY",robot="robot1",
                collision_status="MOVING_PRODUCT_COLLISIONS_NOT_VALIDATED",
                settings={k:v for k,v in config.items() if k!="groups"},groups=groups)
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

