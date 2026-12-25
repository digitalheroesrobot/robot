#!/usr/bin/env python3
"""AT5 disposable planning-only ROS worker; never sends a motion action."""
import json
import sys
import time
from pathlib import Path
import numpy as np

from AT3_Scene import FRAME, rigid
from AT4_Scene import MovingScene, scoped_at4_scene_class
from AT5_Budget import AT5Budget
from AT5_Scene import at5_scene_class
from AT4_Simulation import limit_snapshot, verify_live_limits, SIMULATION_ACCELERATION_LIMIT_RAD_S2
from Axial_IK import AxialIK
from Painting_Limits import LIMIT_KEYS, resolve_joint_limits
from Painting_Plan import model_signature
from Painting_Timing import PlanRejected
from AT5_Planner import (build_schedule, export_schedule, simulation_transfer_limits,
                         TRANSFER_SIMULATION_ACCELERATION_LIMIT_RAD_S2)


def run(directory):
    import rclpy
    from moveit_msgs.srv import GetStateValidity, GetMotionPlan
    from moveit_msgs.msg import Constraints, JointConstraint
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from Reachability_Search import (set_left_positions,GROUP_NAME,TCP_LINK,LEFT_JOINTS,
                                     ANALYSIS_ROBOT,SERVICE_NAMESPACE)
    directory=Path(directory)
    request=json.loads((directory/"request.json").read_text())
    robot=request["robot_name"]
    if robot not in ("robot1","robot2","robot3") or robot!=ANALYSIS_ROBOT:
        raise PlanRejected("AT5 runtime robot mismatch")
    settings=request["settings"]
    axis=np.asarray(settings["axis"],float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis),1.,atol=1e-9):
        raise PlanRejected("Invalid conveyor axis")
    if not np.isfinite(float(settings["current_x"])):raise PlanRejected("Invalid current product World X")
    frame=FRAME;scene_type=MovingScene
    if robot=="robot2":
        from Robot2_Analysis import BASE as frame
        from Robot2_ATX_Scene import Robot2Scene
        scene_type=scoped_at4_scene_class(Robot2Scene)
    elif robot=="robot3":
        from Robot3_Analysis import BASE as frame
        from Robot3_ATX_Scene import Robot3Scene
        scene_type=scoped_at4_scene_class(Robot3Scene)
    def log(message):print(message,flush=True)
    budget=AT5Budget(sum(len(g["time_s"]) for g in request["groups"]),log=log)
    log(f"[AT5 BUDGET] Initial {budget.remaining():.1f}s; adaptive per-grid/sample reservations; "
        f"overall ceiling {budget.HARD_LIMIT_S/3600:g}h; normal ROS service timeouts unchanged.")
    def stop():
        if (directory/"stop").exists():raise RuntimeError("AT5 cancelled; no export")
        budget.check()
    rclpy.init()
    node=rclpy.create_node("at5_moving_transfer_simulation")
    session=None
    try:
        with np.load(directory/"mesh.npz",allow_pickle=False) as mesh:
            # Scoped scenes may recover an older live CAD pose for cleanup.
            # Future motion is always relative to the USER-selected base,
            # not the live object's old pose.
            selected_base=rigid(mesh["base"]).copy()
            session=at5_scene_class(scene_type)(node,mesh["vertices"],mesh["faces"],selected_base,budget)
        if session.runtime_mode not in ("hardware_free","fake_hardware"):
            raise PlanRejected("AT5 requires verified offline MoveIt")
        model=AxialIK(session.read_description("move_group"),frame,TCP_LINK,LEFT_JOINTS)
        param=node.create_client(GetParameters,SERVICE_NAMESPACE+"/move_group/get_parameters")
        req=GetParameters.Request()
        req.names=[f"robot_description_planning.joint_limits.{j}.{key}" for j in LEFT_JOINTS for key in LIMIT_KEYS]
        original=session.call(param,req).values
        snapshot=limit_snapshot(req.names,original,ParameterType)
        # AT5 transfer acceleration is a hypothetical simulation envelope.
        # Live parameters, position/velocity/jerk limits and AT4 painting
        # envelope remain unchanged. Independently report actual live bounds.
        limits=resolve_joint_limits(model,original,ParameterType,1.,1.)[:3]
        paint_limits=(limits[0],np.full_like(limits[1],SIMULATION_ACCELERATION_LIMIT_RAD_S2),limits[2])
        settings["painting_acceleration_envelope_rad_s2"]=SIMULATION_ACCELERATION_LIMIT_RAD_S2
        transfer_limits=simulation_transfer_limits(limits)
        signature=model_signature(model)
        validity=node.create_client(GetStateValidity,SERVICE_NAMESPACE+"/check_state_validity")
        motion=node.create_client(GetMotionPlan,SERVICE_NAMESPACE+"/plan_kinematic_path")
        def place(x):
            stop()
            target=selected_base.copy()
            target[:3,3]+=axis*(x-float(settings["current_x"]))
            session.place(target)
        def state(q):
            return set_left_positions(session.original.robot_state,list(map(float,q)))
        timings=dict(place=0.,validity=0.,verify=0.,samples=0,proposals=0.,proposal_count=0)
        def collision(x,q):
            begin=time.monotonic()
            sample_started=begin
            place(x)
            timings["place"]+=time.monotonic()-begin
            query=GetStateValidity.Request()
            query.group_name=GROUP_NAME;query.robot_state=state(q)
            begin=time.monotonic()
            valid=session.call(validity,query).valid
            timings["validity"]+=time.monotonic()-begin
            begin=time.monotonic()
            session.verify()
            timings["verify"]+=time.monotonic()-begin
            timings["samples"]+=1
            budget.record_collision_sample(time.monotonic()-sample_started)
            return bool(valid)
        def propose(q0,q1,x):
            begin=time.monotonic()
            place(x)
            query=GetMotionPlan.Request();mpr=query.motion_plan_request
            mpr.group_name=GROUP_NAME
            mpr.start_state=state(q0)
            mpr.start_state.joint_state.velocity=[]
            mpr.start_state.joint_state.effort=[]
            mpr.num_planning_attempts=2;mpr.allowed_planning_time=3.
            mpr.max_velocity_scaling_factor=1.;mpr.max_acceleration_scaling_factor=1.
            constraints=Constraints()
            for name,j in zip(LEFT_JOINTS,q1):
                c=JointConstraint();c.joint_name=name;c.position=float(j)
                c.tolerance_above=c.tolerance_below=1e-5;c.weight=1.
                constraints.joint_constraints.append(c)
            mpr.goal_constraints=[constraints]
            answer=session.call(motion,query).motion_plan_response
            session.verify()
            timings["proposals"]+=time.monotonic()-begin
            timings["proposal_count"]+=1
            if answer.error_code.val!=1:
                log(f"[AT5] MoveIt proposal failed at World X={x:.6f}: error {answer.error_code.val}")
                return None
            jt=answer.trajectory.joint_trajectory
            if len(jt.joint_names)!=7 or set(jt.joint_names)!=set(LEFT_JOINTS) or not jt.points:return None
            indices=[list(jt.joint_names).index(j) for j in LEFT_JOINTS]
            if any(len(p.positions)!=7 for p in jt.points):return None
            path=np.asarray([[p.positions[i] for i in indices] for p in jt.points],float)
            if not np.isfinite(path).all():return None
            # Preserve the geometry of the proposal, including close points
            # around corners. AT5 resamples by weighted joint path length,
            # rather than by arbitrary point index, before bounded fitting.
            return np.vstack((q0,path,q1))
        log(f"[AT5] {robot}: offline planning only, fixed conveyor clock, transfer acceleration simulation cap {TRANSFER_SIMULATION_ACCELERATION_LIMIT_RAD_S2:g} rad/s²; live dynamics checked separately, AT4 simulation painting envelope, no execution")
        started=time.monotonic()
        phases=build_schedule(request["groups"],settings,model,limits,collision,
                              stop=stop,reserve=budget.reserve_collision_samples,log=log,propose=propose,paint_limits=paint_limits,transfer_limits=transfer_limits)
        log(f"[AT5 PERFORMANCE] collision samples={timings['samples']}; "
            f"placement={timings['place']:.2f}s; validity={timings['validity']:.2f}s; "
            f"postcheck={timings['verify']:.2f}s; "
            f"MoveIt proposals={timings['proposal_count']} ({timings['proposals']:.2f}s); "
            f"numerical/other={max(0.,time.monotonic()-started-sum(timings[k] for k in ('place','validity','verify','proposals'))):.2f}s; "
            f"byte-identical mesh reads={getattr(session,'at5_mesh_hits',0)}")
        result=export_schedule(phases,model,settings,robot)
        for entry in result:
            entry["model_signature"]=signature
            entry["robot_base_frame"]=frame
        stop()
        final=session.call(param,req).values
        verify_live_limits(req.names,snapshot,final,ParameterType)
        fresh=AxialIK(session.read_description("move_group"),frame,TCP_LINK,LEFT_JOINTS)
        final_limits=resolve_joint_limits(fresh,final,ParameterType,1.,1.)[:3]
        if (model_signature(fresh)!=signature or not np.array_equal(fresh.lower,model.lower)
                or not np.array_equal(fresh.upper,model.upper)
                or any(not np.array_equal(a,b) for a,b in zip(limits,final_limits))):
            raise PlanRejected("Robot model or effective limits changed during AT5")
        stop()
        session.restore()
        budget.cleanup=False
        stop()
        (directory/"result.json").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
        log("[AT5 PASSED] Complete sampled single-robot painting and inter-group transfer simulation. Scene restored. No approach/final stop, concurrent robots or controller authorization.")
    finally:
        try:
            if session is not None:session.restore()
        finally:
            node.destroy_node();rclpy.shutdown()


if __name__=="__main__":
    try:run(sys.argv[1])
    except Exception as exc:
        print(f"[AT5 FAILED] {exc}",file=sys.stderr,flush=True);sys.exit(1)
