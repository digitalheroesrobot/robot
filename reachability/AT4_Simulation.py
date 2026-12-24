#!/usr/bin/env python3
"""ROS subprocess for AT4. No motion, controller actions or collision exemptions."""
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np

from AT3_Scene import FRAME, JOINTS
from AT4_Scene import MovingScene, AnalysisBudget, scoped_at4_scene_class
from Axial_IK import AxialIK
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Painting_Plan import model_signature
from AT4_Planner import prepare, schedule_paint_only, export_csv, Cancelled, PlanRejected
from AT4_Progress import ValidationProgress


SIMULATION_ACCELERATION_LIMIT_RAD_S2=25.0


def simulation_limits(model, original_limits, parameter_type, runtime_mode):
    """Hypothetical AT4 acceleration envelope; never write MoveIt settings."""
    if runtime_mode not in ("hardware_free","fake_hardware"):
        raise PlanRejected("AT4 simulation acceleration override requires a verified offline runtime")
    # Verify the entire live configuration before overriding the local
    # numerical acceleration envelope. Position, velocity and jerk stay live.
    velocity,live_acceleration,jerk,_=resolve_joint_limits(
        model,original_limits,parameter_type,1.,1.)
    acceleration=np.full_like(live_acceleration,SIMULATION_ACCELERATION_LIMIT_RAD_S2,dtype=float)
    return (velocity,acceleration,jerk),live_acceleration


def limit_snapshot(names, values, PT):
    """Compare the typed ROS parameter value, never unused variant fields.

    ROS ParameterValue has one active value chosen by its type. Other fields
    can contain arbitrary defaults, including NaN, and are not parameter data.
    Preserve types and exact finite doubles, and canonicalize nonfinite values
    for deterministic comparison. resolve_joint_limits still rejects invalid
    enabled motion limits.
    """
    if len(names)!=len(values) or len(set(names))!=len(names):
        raise PlanRejected("Incomplete or duplicate live joint limit parameters")
    result={}
    for name,value in zip(names,values):
        kind=value.type
        if kind==PT.PARAMETER_NOT_SET:
            active=None
        elif kind==PT.PARAMETER_BOOL:
            active=bool(value.bool_value)
        elif kind==PT.PARAMETER_INTEGER:
            active=int(value.integer_value)
        elif kind==PT.PARAMETER_DOUBLE:
            active=float(value.double_value).hex()
        else:
            raise PlanRejected(f"Unsupported live joint limit parameter type: {name} (type {kind})")
        result[name]=(kind,active)
    return result


def verify_live_limits(names, initial_snapshot, final_values, PT):
    """Reject any actual named parameter change, with a useful diagnostic."""
    final=limit_snapshot(names,final_values,PT)
    changed=[name for name in names if initial_snapshot[name]!=final[name]]
    if changed:
        details="; ".join(f"{name}: {initial_snapshot[name]!r} -> {final[name]!r}"
                          for name in changed)
        raise PlanRejected("Live joint limit parameters changed during AT4: "+details)


def effective_limit_snapshot(model, limits, live_acceleration):
    """Independent exact copy of all numerical limits used for certification."""
    return tuple(tuple(float(v).hex() for v in array) for array in
                 (model.lower,model.upper,limits[0],live_acceleration,limits[1],limits[2]))


def verify_final_configuration(session, param, req, initial_parameters,
                               original_signature, initial_effective, PT, tcp_link, *, frame=FRAME,joints=JOINTS):
    final_values=session.call(param,req).values
    verify_live_limits(req.names,initial_parameters,final_values,PT)
    fresh=AxialIK(session.read_description("move_group"),frame,tcp_link,joints)
    final_signature=model_signature(fresh)
    if final_signature!=original_signature:
        raise PlanRejected("Live robot TCP-chain model changed during AT4: "
                           f"{original_signature[:12]} -> {final_signature[:12]}")
    limits,live_acceleration=simulation_limits(fresh,final_values,PT,session.runtime_mode)
    final_effective=effective_limit_snapshot(fresh,limits,live_acceleration)
    labels=("lower joint position","upper joint position","joint velocity",
            "live joint acceleration","simulation joint acceleration","joint jerk")
    changed=[label for label,before,after in zip(labels,initial_effective,final_effective)
             if before!=after]
    if changed:
        raise PlanRejected("Effective live robot limits changed during AT4: "+", ".join(changed))


def run(directory):
    output_lock=threading.Lock()
    def log(message):
        with output_lock:
            print(message,flush=True)
    with ValidationProgress(log) as progress:
        _run(directory,log,progress)


def _run(directory,log,progress):
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from Reachability_Search import set_left_positions, GROUP_NAME, TCP_LINK, LEFT_JOINTS, ANALYSIS_ROBOT, SERVICE_NAMESPACE
    directory=Path(directory)
    request=json.loads((directory/"request.json").read_text())
    budget=AnalysisBudget()
    log("[AT4 PERFORMANCE] 270s initial search/validation budget; extends for dense collision checks (1800s ceiling); mandatory cleanup retained")
    settings=request["settings"]
    groups=request["groups"]
    robot=request.get("robot_name","robot1")
    if robot!=ANALYSIS_ROBOT: raise PlanRejected("AT4 runtime does not match requested robot")
    frame=FRAME
    scene_type=MovingScene
    if robot in ("robot2","robot3"):
        if robot=="robot2":
            from Robot2_Analysis import BASE as frame
            from Robot2_ATX_Scene import Robot2Scene as ScopedScene
        else:
            from Robot3_Analysis import BASE as frame
            from Robot3_ATX_Scene import Robot3Scene as ScopedScene
        scene_type=scoped_at4_scene_class(ScopedScene)
    joints=LEFT_JOINTS
    if robot in ("robot2","robot3") and any(g["validated_job"]["plan"].get("frame")!=frame or
            g["validated_job"]["plan"].get("joint_names")!=list(joints) for g in groups):
        raise PlanRejected(f"{robot} stationary joint order or base frame differs")
    if any(g["validated_job"]["plan"].get("robot")!=robot for g in groups):
        raise PlanRejected("AT4 received a stationary plan for another robot")
    def stop():
        if (directory/"stop").exists(): raise Cancelled("AT4 cancelled")
        budget.check()
    rclpy.init()
    node=rclpy.create_node("at4_moving_product_simulation")
    session=None
    try:
        with np.load(directory/"mesh.npz",allow_pickle=False) as mesh:
            session=scene_type(node,mesh["vertices"],mesh["faces"],mesh["base"],budget)
        for g in groups:
            expected=session.base.copy()
            expected[:3,3]+=np.asarray(settings["axis"])*(g["selected_x_m"]-settings["current_x"])
            if not np.allclose(expected,g["validated_job"]["robot_product_transform"],atol=1e-8,rtol=0):
                raise PlanRejected("Confirmed group transform differs from current configured pose")
        description=session.read_description("move_group")
        model=AxialIK(description,frame,TCP_LINK,joints)
        signature=model_signature(model)
        if any(g["validated_job"]["plan"]["model_signature"]!=signature for g in groups):
            raise PlanRejected("Live robot model differs from stationary preflight; rerun AT2/AT3")
        param=node.create_client(GetParameters,SERVICE_NAMESPACE+"/move_group/get_parameters")
        req=GetParameters.Request()
        req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in joints for k in LIMIT_KEYS]
        original_limits=session.call(param,req).values
        initial_parameters=limit_snapshot(req.names,original_limits,ParameterType)
        limits,live_acceleration=simulation_limits(model,original_limits,ParameterType,session.runtime_mode)
        initial_effective=effective_limit_snapshot(model,limits,live_acceleration)
        log("[AT4 LIMITS] SIMULATION ONLY; velocity uses 100% of live MoveIt limits; "
            f"acceleration rad/s²={limits[1].tolist()} "
            f"(live configured acceleration={live_acceleration.tolist()}, unchanged); "
            f"velocity rad/s={limits[0].tolist()}")
        validity=node.create_client(GetStateValidity,SERVICE_NAMESPACE+"/check_state_validity")
        initial=session.arm.copy()
        # Exact numerical replay data, independent of ROS message serialization.
        # Null encodes a disabled (infinite) acceleration/jerk limit.
        def finite_limits(a):
            return [float(v) if np.isfinite(v) else None for v in a]
        (directory/"kinematic_model.json").write_text(json.dumps(dict(
            schema=1,robot_description=description,frame=frame,tcp_link=TCP_LINK,
            joint_names=list(joints),model_signature=signature,
            runtime_mode=session.runtime_mode,initial_joints=initial.tolist(),
            position_lower=model.lower.tolist(),position_upper=model.upper.tolist(),
            velocity=finite_limits(limits[0]),acceleration=finite_limits(limits[1]),
            jerk=finite_limits(limits[2]),live_acceleration=finite_limits(live_acceleration)),
            allow_nan=False),encoding="utf-8")
        collision_timing={"place":0.,"validity":0.,"verify":0.,"samples":0}
        def collision_at_x(x,q):
            stop()
            target=session.base.copy()
            target[:3,3]+=np.asarray(settings["axis"])*(x-settings["current_x"])
            progress.detail(f"placing/verifying product at X={x:.6f}m")
            begin=time.monotonic()
            session.place(target)
            collision_timing["place"]+=time.monotonic()-begin
            check=GetStateValidity.Request()
            check.group_name=GROUP_NAME
            check.robot_state=set_left_positions(session.original.robot_state,q.tolist())
            progress.detail(f"waiting for /check_state_validity at X={x:.6f}m")
            begin=time.monotonic()
            valid=session.call(validity,check).valid
            collision_timing["validity"]+=time.monotonic()-begin
            progress.detail(f"re-verifying planning scene at X={x:.6f}m")
            begin=time.monotonic()
            session.verify()
            collision_timing["verify"]+=time.monotonic()-begin
            collision_timing["samples"]+=1
            return valid
        log(f"[AT4] runtime={session.runtime_mode}; conveyor={settings['conveyor']*1000:.3f} mm/s; approved painting max={settings['paint_speed']*1000:.3f} mm/s")
        with progress.stage("Preparing ATX/AT2 source geometry"):
            prepared=prepare(groups,model,limits,settings,stop,log)
        started=time.monotonic()
        phases,selected=schedule_paint_only(prepared,model,limits,settings,collision_at_x,stop,log,progress=progress,collision_budget=budget.reserve_collision_samples,search_budget=budget.reserve_moving_side_search)
        collision_seconds=sum(collision_timing[k] for k in ("place","validity","verify"))
        log(f"[AT4 PERFORMANCE] completed {collision_timing['samples']} collision samples; "
            f"scene placement + precheck={collision_timing['place']:.2f}s; "
            f"MoveIt state validity={collision_timing['validity']:.2f}s; "
            f"postcheck={collision_timing['verify']:.2f}s; "
            f"numerical planning + other={max(0.,time.monotonic()-started-collision_seconds):.2f}s")
        settings=selected
        stop()
        with progress.stage("Final live model and limits verification"):
            verify_final_configuration(session,param,req,initial_parameters,signature,
                                       initial_effective,ParameterType,TCP_LINK,frame=frame,joints=joints)
            log("[AT4] Final live robot TCP chain and typed joint limits match initial configuration")
        log(f"[AT4 PERFORMANCE] pose-only updates={session.moves}; complete mesh uploads={session.adds}")
        budget.check()
        # Restore the original scene BEFORE publishing a result.
        with progress.stage("Restoring original planning scene"):
            session.restore()
        budget.cleanup=False
        budget.check()
        report=[]
        for start,plan,item in phases:
            report.append(dict(phase="PAINT" if item else "TRANSFER",group=item["group"] if item else None,
                stroke=item["stroke"] if item else None,start_s=float(start),end_s=float(start+plan["duration"]),
                start_x_m=settings["current_x"]+settings["conveyor"]*start,
                end_x_m=settings["current_x"]+settings["conveyor"]*(start+plan["duration"]),
                target_mm_s=1000*item["speed"] if item else 0.,rows=item["rows"] if item else 0,
                simulation_acceleration_limit_rad_s2=SIMULATION_ACCELERATION_LIMIT_RAD_S2,
                validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True))
        with progress.stage("Exporting validated AT4 result"):
            export_csv(directory/"result.csv",phases,model,settings)
            (directory/"result.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
        log("[AT4] Complete sampled painting-only validation; original scene restored. Independent groups; approach, transfers and stopping NOT validated. Compensated painting samples ready for CSV and joint JSON export; 25 rad/s² simulation acceleration envelope, not hardware authorization.")
    finally:
        try:
            if session is not None:
                with progress.stage("Final planning scene cleanup"):
                    session.restore()
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__=="__main__":
    try:
        run(sys.argv[1])
    except Exception as exc:
        print(f"[AT4 FAILED] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)

