#!/usr/bin/env python3
"""Verified offline moving scene certification for ATX adaptive planning."""
import copy
import json
import os
from pathlib import Path
import sys
import numpy as np

from AT3_Scene import Session,FRAME,JOINTS,parameter_fingerprint
from Axial_IK import AxialIK
from Painting_Limits import LIMIT_KEYS,resolve_joint_limits
from Painting_Plan import model_signature
from AT4_Planner import export_csv,PlanRejected
from ATX_Adaptive_Planner import schedule


def run(directory):
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    directory=Path(directory)
    request=json.loads((directory/"request.json").read_text())
    settings=request["settings"]
    def stop():
        if (directory/"stop").exists():raise RuntimeError("ATX adaptive planning cancelled")
    def log(message):print(message,flush=True)
    rclpy.init()
    node=rclpy.create_node("robot1_atx_adaptive_simulation")
    session=None
    try:
        with np.load(directory/"mesh.npz",allow_pickle=False) as mesh:
            session=Session(node,mesh["vertices"],mesh["faces"],np.asarray(request["base"]))
        description=session.read_description("move_group")
        model=AxialIK(description,FRAME,"openarmx_left_hand_tcp",JOINTS)
        signature=model_signature(model)
        param=node.create_client(GetParameters,"/move_group/get_parameters")
        req=GetParameters.Request()
        req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in JOINTS for k in LIMIT_KEYS]
        values=session.call(param,req).values
        fingerprint=parameter_fingerprint(req.names,values)
        limits=resolve_joint_limits(model,values,ParameterType,settings["velocity_scale"],settings["acceleration_scale"])[:3]
        client=node.create_client(GetStateValidity,"/check_state_validity")
        def collision(x,q):
            stop()
            if not settings["x_min"]-1e-9<=x<=settings["x_max"]+1e-9:return False
            target=session.base.copy()
            target[:3,3]+=np.asarray(settings["axis"])*(x-settings["current_x"])
            session.place(target)
            check=GetStateValidity.Request()
            check.robot_state=copy.deepcopy(session.original.robot_state)
            check.robot_state.is_diff=False
            js=check.robot_state.joint_state
            pos=list(js.position)
            for name,value in zip(JOINTS,q):pos[list(js.name).index(name)]=float(value)
            js.position=pos
            check.group_name=""
            valid=session.call(client,check).valid
            session.verify()
            return bool(valid)
        budget=float(os.environ.get("OPENARMX_ATX_ADAPTIVE_BUDGET_S","300"))
        if not np.isfinite(budget) or budget<=0:raise ValueError("Invalid ATX adaptive budget")
        log(f"[ATX SPEED] runtime={session.runtime_mode}; conveyor={settings['conveyor']*1000:.2f} mm/s; "
            f"approved cruise={settings['min_speed']*1000:.1f}–{settings['max_speed']*1000:.1f} mm/s")
        phases,chosen=schedule(request,model,limits,session.arm.copy(),collision,stop=stop,log=log,budget_s=budget)
        if (parameter_fingerprint(req.names,session.call(param,req).values)!=fingerprint
                or model_signature(AxialIK(session.read_description("move_group"),FRAME,"openarmx_left_hand_tcp",JOINTS))!=signature):
            raise PlanRejected("Live Robot 1 model or limits changed during planning")
        session.restore();stop()
        report=[]
        for start,p,item in phases:
            duration=p["duration"]
            report.append(dict(phase="PAINT" if item else "TRANSFER",group=item["group"] if item else None,
                stroke=item["stroke"] if item else None,start_s=float(start),end_s=float(start+duration),
                start_x_m=chosen["current_x"]+chosen["conveyor"]*start,
                end_x_m=chosen["current_x"]+chosen["conveyor"]*(start+duration),
                target_mm_s=1000*item["speed"] if item else 0.,
                average_mm_s=item["length_mm"]/duration if item else 0.,
                length_mm=item["length_mm"] if item else 0.,
                window=item["window"] if item else None,rows=item["rows"] if item else 0))
        export_csv(directory/"result.csv",phases,model,chosen)
        (directory/"result.json").write_text(json.dumps(dict(status="ATX_ADAPTIVE_SIMULATION_PASSED",
             executable=False,phases=report,initial_x_m=chosen["current_x"]),allow_nan=False),encoding="utf-8")
        log("[ATX SPEED] Complete sampled simulation preflight; scene restored. Analysis CSV only.")
    finally:
        try:
            if session is not None:session.restore()
        finally:
            node.destroy_node();rclpy.shutdown()


if __name__=="__main__":
    run(sys.argv[1])
