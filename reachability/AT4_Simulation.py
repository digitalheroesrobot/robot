#!/usr/bin/env python3
"""ROS subprocess for AT4. No motion, controller actions or collision exemptions."""
import json
from pathlib import Path
import sys
import numpy as np

from AT3_Scene import Session, FRAME, JOINTS
from Axial_IK import AxialIK
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Painting_Plan import model_signature
from AT4_Planner import prepare, schedule_atx, export_csv, Cancelled, PlanRejected


def run(directory):
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from Reachability_Search import set_left_positions, GROUP_NAME, TCP_LINK
    directory=Path(directory)
    request=json.loads((directory/"request.json").read_text())
    settings=request["settings"]
    groups=request["groups"]
    def stop():
        if (directory/"stop").exists(): raise Cancelled("AT4 cancelled")
    def log(message): print(message,flush=True)
    rclpy.init()
    node=rclpy.create_node("at4_moving_product_simulation")
    session=None
    try:
        with np.load(directory/"mesh.npz",allow_pickle=False) as mesh:
            session=Session(node,mesh["vertices"],mesh["faces"],mesh["base"])
        for g in groups:
            expected=session.base.copy()
            expected[:3,3]+=np.asarray(settings["axis"])*(g["selected_x_m"]-settings["current_x"])
            if not np.allclose(expected,g["validated_job"]["robot_product_transform"],atol=1e-8,rtol=0):
                raise PlanRejected("Confirmed group transform differs from current configured pose")
        model=AxialIK(session.read_description("move_group"),FRAME,TCP_LINK,JOINTS)
        signature=model_signature(model)
        if any(g["validated_job"]["plan"]["model_signature"]!=signature for g in groups):
            raise PlanRejected("Live Robot 1 model differs from stationary preflight; rerun AT2/AT3")
        param=node.create_client(GetParameters,"/move_group/get_parameters")
        req=GetParameters.Request()
        req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in JOINTS for k in LIMIT_KEYS]
        original_limits=session.call(param,req).values
        # AT4 is offline-only. Use the full live MoveIt bounds, not the
        # commissioning/AT2 scaling factors; never increase the actual limits.
        if session.runtime_mode not in ("hardware_free","fake_hardware"):
            raise PlanRejected("AT4 maximum-limit analysis requires a verified offline runtime")
        limits=resolve_joint_limits(model,original_limits,ParameterType,1.,1.)[:3]
        log("[AT4 LIMITS] simulation scales velocity=1.0, acceleration=1.0; "
            f"velocity rad/s={limits[0].tolist()}; acceleration rad/s²={limits[1].tolist()}")
        validity=node.create_client(GetStateValidity,"/check_state_validity")
        initial=session.arm.copy()
        def collision_at_x(x,q):
            stop()
            target=session.base.copy()
            target[:3,3]+=np.asarray(settings["axis"])*(x-settings["current_x"])
            session.place(target)
            check=GetStateValidity.Request()
            check.group_name=GROUP_NAME
            check.robot_state=set_left_positions(session.original.robot_state,q.tolist())
            valid=session.call(validity,check).valid
            session.verify()
            return valid
        log(f"[AT4] runtime={session.runtime_mode}; conveyor={settings['conveyor']*1000:.3f} mm/s; approved painting max={settings['paint_speed']*1000:.3f} mm/s")
        prepared=prepare(groups,model,limits,settings,stop,log)
        phases,selected=schedule_atx(prepared,model,limits,initial,settings,collision_at_x,stop,log)
        settings=selected
        stop()
        if session.call(param,req).values!=original_limits or model_signature(
                AxialIK(session.read_description("move_group"),FRAME,TCP_LINK,JOINTS))!=signature:
            raise PlanRejected("Live robot model/limits changed during AT4")
        # Restore the original scene BEFORE publishing a result.
        session.restore()
        report=[]
        for start,plan,item in phases:
            report.append(dict(phase="PAINT" if item else "TRANSFER",group=item["group"] if item else None,
                stroke=item["stroke"] if item else None,start_s=float(start),end_s=float(start+plan["duration"]),
                start_x_m=settings["current_x"]+settings["conveyor"]*start,
                end_x_m=settings["current_x"]+settings["conveyor"]*(start+plan["duration"]),
                target_mm_s=1000*item["speed"] if item else 0.,rows=item["rows"] if item else 0))
        export_csv(directory/"result.csv",phases,model,settings)
        (directory/"result.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
        log("[AT4] Complete sampled moving-scene preflight; original scene restored. Analysis CSV only.")
    finally:
        try:
            if session is not None: session.restore()
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__=="__main__":
    try:
        run(sys.argv[1])
    except Exception as exc:
        print(f"[AT4 FAILED] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
