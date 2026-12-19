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


def intervals(samples, status, travel):
    """Never bridge an untested, rejected or timed-out grid point."""
    result = []
    run = []
    for sample in [*samples, {"status": None}]:
        if sample["status"] == status:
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


def workspace_candidate(model, targets, rel, seed, velocity, acceleration, stop, deadline):
    """Trace alternative IK branches, screening acceleration before dense sampling."""
    p=np.array([[t.x,t.y,t.z] for t in targets])
    r=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    seeds=list(model.seeds(seed,12))
    acceleration_rejected=False

    def check():
        stop()
        if time.monotonic()>=deadline:
            raise TimeoutError("workspace candidate budget")

    def solve(i, q):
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
            last_rate=None
            last_dt=None
            for a,b in zip(order,order[1:]):
                item=solve(b,path[-1][0])
                if item is None:
                    break
                dt=abs(float(rel[b]-rel[a]))
                delta=item[0]-path[-1][0]
                rate=delta/dt
                if np.any(np.abs(delta)>math.radians(15)) or np.any(np.abs(rate)>velocity+1e-9):
                    break
                if last_rate is not None and np.any(np.abs(rate-last_rate)/((dt+last_dt)/2)>acceleration+1e-9):
                    acceleration_rejected=True
                    break
                path.append(item)
                last_rate,last_dt=rate,dt
            if len(path)!=len(targets):
                continue
            if reverse:
                path.reverse()
            if model.checked_samples(targets,path,stop=check) is not None:
                return path, "KINEMATIC_ONLY"
    return None, "ACCELERATION_SCREEN_REJECTED" if acceleration_rejected else "NO_NUMERICAL_CANDIDATE"


def scan_group(model, targets, seed, velocity, acceleration, *, reference_x,
               direction, speed, paint_speed, spacing, step, x_limits=None,
               budget_s=120., candidate_budget_s=3., stop=lambda:None,
               progress=lambda _:None, validate_scene=None, candidate_solver=None):
    if len(targets) < 2:
        raise ValueError("Each painted group must contain at least two waypoints.")
    direction = np.asarray(direction,dtype=float)
    velocity = np.asarray(velocity,dtype=float)
    acceleration = np.asarray(acceleration,dtype=float)
    seed = np.asarray(seed,dtype=float)
    if (direction.shape != (3,) or not np.isclose(np.linalg.norm(direction),1.,atol=1e-8)
            or any(not math.isfinite(v) or v<=0 for v in (speed,paint_speed,spacing,step,budget_s,candidate_budget_s))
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
                  scene_validated_intervals=[])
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
    points=grid(lo,hi,step,reference_x)
    report["scan_start_bounds_m"]=[lo,hi]
    if not points:
        report["status"]="NO_GRID_SAMPLE"
        return report
    deadline=time.monotonic()+budget_s
    previous=None
    # Prioritize the current product X and then expand in both directions.
    # Report in sorted order so skipped samples cannot merge intervals.
    points.sort(key=lambda x:(abs(x-reference_x),x))
    for i,x in enumerate(points):
        stop()
        if time.monotonic()>=deadline:
            report["samples"].extend(dict(x=y,status="UNTESTED_BUDGET") for y in points[i:])
            break
        shifted=[]
        for t,dt in zip(targets,rel):
            p=np.array([t.x,t.y,t.z])+(x-reference_x+speed*dt)*direction
            shifted.append(replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2])))
        sample=dict(x=x,status="NO_NUMERICAL_CANDIDATE")
        try:
            start_seed=seed if previous is None else previous
            candidate_deadline=min(deadline,time.monotonic()+candidate_budget_s)
            if candidate_solver is None:
                path, sample["status"]=workspace_candidate(
                    model,shifted,rel,start_seed,velocity,acceleration,stop,candidate_deadline)
            else:
                path=candidate_solver(model,shifted,rel,start_seed,velocity,180.,math.radians(15),
                                      stop,candidate_deadline,12)
            if path is not None:
                q=np.asarray([item[0] for item in path])
                rate=np.diff(q,axis=0)/np.diff(rel)[:,None]
                # Interior finite-difference acceleration only; approach and
                # retreat and controller interpolation are not certified here.
                accel=np.diff(rate,axis=0)/((rel[2:]-rel[:-2])/2)[:,None]
                if np.any(np.abs(accel)>acceleration+1e-9):
                    sample["status"]="ACCELERATION_SCREEN_REJECTED"
                else:
                    sample["margin"]=float(np.min(np.minimum(q-model.lower,model.upper-q)/(model.upper-model.lower)))
                    sample["status"]="KINEMATIC_ONLY"
                    if validate_scene is not None:
                        if validate_scene(x,shifted,rel,path):
                            sample["status"]="SCENE_SAMPLED_PASS"
                        else:
                            sample["status"]="SCENE_REJECTED"
                    if sample["status"] in ("KINEMATIC_ONLY","SCENE_SAMPLED_PASS"):
                        previous=q[0]
        except TimeoutError:
            sample["status"]="TIMEOUT"
        report["samples"].append(sample)
        progress(f"Group {targets[0].group_id}: {i+1}/{len(points)} X={x:.4f} m {sample['status']}")
    report["samples"].sort(key=lambda s:s["x"])
    report["numerical_intervals"]=intervals(report["samples"],"KINEMATIC_ONLY",travel)
    report["scene_validated_intervals"]=intervals(report["samples"],"SCENE_SAMPLED_PASS",travel)
    report["status"]="SAMPLED_SCAN_INCOMPLETE" if any(s["status"] in ("TIMEOUT","UNTESTED_BUDGET") for s in report["samples"]) else "SAMPLED_SCAN_COMPLETE"
    return report


def live_model():
    """Read the running Robot 1 model, current joints and MoveIt limits only."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    rclpy.init()
    node=rclpy.create_node("painting_workspace_reader")
    try:
        def call(service, name, req):
            client=node.create_client(service,name)
            if not client.wait_for_service(timeout_sec=10.):
                raise RuntimeError(f"Service unavailable: {name}")
            future=client.call_async(req)
            rclpy.spin_until_future_complete(node,future,timeout_sec=10.)
            if not future.done() or future.result() is None:
                raise RuntimeError(f"Service timeout: {name}")
            return future.result()
        prefix="robot_description_planning.joint_limits."
        req=GetParameters.Request()
        req.names=["robot_description"]+[prefix+j+"."+k for j in JOINTS for k in
                    ("has_velocity_limits","max_velocity","has_acceleration_limits","max_acceleration")]
        vals=call(GetParameters,"/move_group/get_parameters",req).values
        if len(vals)!=1+4*len(JOINTS) or not vals[0].string_value:
            raise RuntimeError("Live robot model or planning limits unavailable.")
        urdf=vals[0].string_value
        model=AxialIK(urdf,BASE,TIP,JOINTS)
        urdf_limits={j.get("name"):j.find("limit") for j in ET.fromstring(urdf).findall("joint")}
        velocity=[];accel=[]
        for i,j in enumerate(JOINTS):
            hv,v,ha,a=vals[1+4*i:5+4*i]
            if not hv.bool_value or not ha.bool_value:
                raise RuntimeError(f"Missing enabled velocity/acceleration limits for {j}")
            velocity.append(min(float(v.integer_value if v.type==2 else v.double_value),
                                float(urdf_limits[j].get("velocity"))))
            accel.append(float(a.integer_value if a.type==2 else a.double_value))
        scene_req=GetPlanningScene.Request()
        scene_req.components.components=PlanningSceneComponents.ROBOT_STATE
        state=call(GetPlanningScene,"/get_planning_scene",scene_req).scene.robot_state.joint_state
        positions=dict(zip(state.name,state.position))
        seed=[positions[j] for j in JOINTS]
        if not np.all(np.isfinite(seed)) or np.any(np.asarray(seed)<model.lower) or np.any(np.asarray(seed)>model.upper):
            raise RuntimeError("Current Robot 1 joints are outside the URDF limits.")
        return model,seed,velocity,accel
    finally:
        node.destroy_node()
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
    report=dict(status="KINEMATIC_WORKSPACE_SCREEN_ONLY",robot="robot1",
                collision_status="MOVING_PRODUCT_COLLISIONS_NOT_VALIDATED",
                settings={k:v for k,v in config.items() if k!="groups"},groups=groups)
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
