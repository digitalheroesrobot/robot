#!/usr/bin/env python3
"""ROS subprocess for AT4. No motion, controller actions or collision exemptions."""
import json
from pathlib import Path
import sys
import threading
import numpy as np

from AT3_Scene import FRAME, JOINTS
from AT4_Scene import MovingScene, AnalysisBudget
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
    from Reachability_Search import set_left_positions, GROUP_NAME, TCP_LINK
    directory=Path(directory)
    request=json.loads((directory/"request.json").read_text())
    budget=AnalysisBudget()
    log("[AT4 PERFORMANCE] 270s search/validation budget; remaining 30s reserved for mandatory cleanup")
    settings=request["settings"]
    groups=request["groups"]
    def stop():
        if (directory/"stop").exists(): raise Cancelled("AT4 cancelled")
        budget.check()
    rclpy.init()
    node=rclpy.create_node("at4_moving_product_simulation")
    session=None
    try:
        with np.load(directory/"mesh.npz",allow_pickle=False) as mesh:
            session=MovingScene(node,mesh["vertices"],mesh["faces"],mesh["base"],budget)
        for g in groups:
            expected=session.base.copy()
            expected[:3,3]+=np.asarray(settings["axis"])*(g["selected_x_m"]-settings["current_x"])
            if not np.allclose(expected,g["validated_job"]["robot_product_transform"],atol=1e-8,rtol=0):
                raise PlanRejected("Confirmed group transform differs from current configured pose")
        description=session.read_description("move_group")
        model=AxialIK(description,FRAME,TCP_LINK,JOINTS)
        signature=model_signature(model)
        if any(g["validated_job"]["plan"]["model_signature"]!=signature for g in groups):
            raise PlanRejected("Live Robot 1 model differs from stationary preflight; rerun AT2/AT3")
        param=node.create_client(GetParameters,"/move_group/get_parameters")
        req=GetParameters.Request()
        req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in JOINTS for k in LIMIT_KEYS]
        original_limits=session.call(param,req).values
        limits,live_acceleration=simulation_limits(model,original_limits,ParameterType,session.runtime_mode)
        log("[AT4 LIMITS] SIMULATION ONLY; velocity uses 100% of live MoveIt limits; "
            f"acceleration rad/s²={limits[1].tolist()} "
            f"(live configured acceleration={live_acceleration.tolist()}, unchanged); "
            f"velocity rad/s={limits[0].tolist()}")
        validity=node.create_client(GetStateValidity,"/check_state_validity")
        initial=session.arm.copy()
        # Exact numerical replay data, independent of ROS message serialization.
        # Null encodes a disabled (infinite) acceleration/jerk limit.
        def finite_limits(a):
            return [float(v) if np.isfinite(v) else None for v in a]
        (directory/"kinematic_model.json").write_text(json.dumps(dict(
            schema=1,robot_description=description,frame=FRAME,tcp_link=TCP_LINK,
            joint_names=list(JOINTS),model_signature=signature,
            runtime_mode=session.runtime_mode,initial_joints=initial.tolist(),
            position_lower=model.lower.tolist(),position_upper=model.upper.tolist(),
            velocity=finite_limits(limits[0]),acceleration=finite_limits(limits[1]),
            jerk=finite_limits(limits[2]),live_acceleration=finite_limits(live_acceleration)),
            allow_nan=False),encoding="utf-8")
        def collision_at_x(x,q):
            stop()
            target=session.base.copy()
            target[:3,3]+=np.asarray(settings["axis"])*(x-settings["current_x"])
            progress.detail(f"placing/verifying product at X={x:.6f}m")
            session.place(target)
            check=GetStateValidity.Request()
            check.group_name=GROUP_NAME
            check.robot_state=set_left_positions(session.original.robot_state,q.tolist())
            progress.detail(f"waiting for /check_state_validity at X={x:.6f}m")
            valid=session.call(validity,check).valid
            progress.detail(f"re-verifying planning scene at X={x:.6f}m")
            session.verify()
            return valid
        log(f"[AT4] runtime={session.runtime_mode}; conveyor={settings['conveyor']*1000:.3f} mm/s; approved painting max={settings['paint_speed']*1000:.3f} mm/s")
        with progress.stage("Preparing ATX/AT2 source geometry"):
            prepared=prepare(groups,model,limits,settings,stop,log)
        phases,selected=schedule_paint_only(prepared,model,limits,settings,collision_at_x,stop,log,progress=progress)
        settings=selected
        stop()
        with progress.stage("Final live model and limits verification"):
            if session.call(param,req).values!=original_limits or model_signature(
                    AxialIK(session.read_description("move_group"),FRAME,TCP_LINK,JOINTS))!=signature:
                raise PlanRejected("Live robot model/limits changed during AT4")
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
        log("[AT4] Complete sampled painting-only validation; original scene restored. Independent groups; approach, transfers and stopping NOT validated. Analysis CSV only; 25 rad/s² simulation acceleration envelope, not hardware authorization.")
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
