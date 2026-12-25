"""Conveyor-aware side-only AT2 pose preflight. Never an execution plan.

Every original source row is solved at its scheduled product station and
checked against the live simulation scene. AT4 must independently certify
the continuous motion, dynamics, surface corridor and dense collisions.
"""
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from Side_Surface_Recovery import exact_side_candidates
from Painting_Timing import PlanRejected
from Painting_Plan import model_signature

STATUS="MOVING_SIDE_POSE_PREFLIGHT"

def source_clock(poses,window,speed):
    p=np.asarray(poses,float)
    if p.ndim!=2 or p.shape[1]!=7 or not 2<=len(p)<=2048 or not np.isfinite(p).all():
        raise PlanRejected("Invalid moving side source poses")
    ds=np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1)
    if (not np.isfinite([window,speed]).all() or min(window,speed)<=0
            or np.any(ds<=1e-8) or not np.isclose(ds.sum()/window,speed,rtol=1e-6,atol=1e-8)):
        raise PlanRejected("Moving side source length does not match immutable ATX timing")
    return np.r_[0.,np.cumsum(ds)]/ds.sum()*window

def eligible(rows):
    return (4<=len(rows)<=2048 and rows[0].get("_atx_side_source_group") is not None
        and all(r.get("_atx_side_source_group")==rows[0]["_atx_side_source_group"]
                and r.get("_atx_side_baseline_first") is True
                and r.get("_atx_calculated_speed") is True
                and r.get("spray_on",True) and int(r.get("_repeat_count",1))==1
                and not r.get("_hole_route") and r.get("surface_point_source") in
                ("PICKED_SURFACE","SIDE_SPRAY_ON_CONNECTOR")
                for r in rows)
        and len({(r.get("group_id"),r.get("stroke_id")) for r in rows})==1)

def solve_moving(model,poses,clock,axis,conveyor,initial,velocity,acceleration,
                 roll,stop,valid,*,budget=65.):
    poses=np.asarray(poses,float);clock=np.asarray(clock,float)
    moving=poses.copy();moving[:,:3]+=clock[:,None]*conveyor*np.asarray(axis)
    targets=[SimpleNamespace(row_index=i+1,**dict(zip("x y z qx qy qz qw".split(),p)))
             for i,p in enumerate(moving)]
    # Predictor speed is a numerical search heuristic only. Source clock
    # remains in product coordinates; no timing is changed by the IK search.
    world_length=np.linalg.norm(np.diff(moving[:,:3],axis=0),axis=1).sum()
    search_speed=max(world_length/clock[-1],1e-6)
    hypotheses=list(exact_side_candidates(model,targets,None,initial,velocity,acceleration,
            search_speed,roll,.26,stop,budget=budget,source_times=clock))
    for path in hypotheses:
        q=np.asarray([s[0] for s in path])
        try:
            if all(valid(i,float(t),j) for i,(t,j) in enumerate(zip(clock,q))):
                return q
        except PlanRejected:
            continue
    raise PlanRejected("No complete collision-checked moving side pose branch; original rows retained")

def preflight(session,request,stop=lambda:None):
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from moveit_msgs.srv import GetStateValidity
    from Reachability_Search import LEFT_JOINTS,TCP_LINK,GROUP_NAME,set_left_positions,ANALYSIS_ROBOT
    from Axial_IK import AxialIK
    from Painting_Limits import LIMIT_KEYS,resolve_joint_limits
    from AT4_Planner import atx_timing,side_corridor,check_side_corridor,surface_check
    rows=request["rows"];settings=request["settings"];x=float(request["x"])
    if not eligible(rows) or request["robot"]!=ANALYSIS_ROBOT:
        raise PlanRejected("Moving side AT2 requires one explicit exterior continuous baseline group")
    transform=np.asarray(request["transform"],float)
    axis=np.asarray(settings["axis"],float)
    timing=atx_timing(rows,x,settings)
    if not np.isclose(timing["window"],timing["nominal"],atol=1e-8,rtol=0):
        raise PlanRejected("Moving side AT2 requires the complete selected window")
    expected=session.base.copy();expected[:3,3]+=axis*(x-settings["current_x"])
    if not np.allclose(transform,expected,atol=1e-8,rtol=0):
        raise PlanRejected("Moving side transform mismatch")
    rot=transform[:3,:3]
    local=np.asarray([r["nozzle_point_product"] for r in rows],float)*settings["scale"]
    rotations=rot@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()
    poses=np.c_[local@rot.T+transform[:3,3],Rotation.from_matrix(rotations).as_quat()]
    clock=source_clock(poses,timing["window"],timing["speed"])
    corridor=side_corridor(rows,transform,x,axis)
    model=AxialIK(session.read_description("move_group"),session.frame,TCP_LINK,LEFT_JOINTS)
    signature=model_signature(model)
    params=session.node.create_client(GetParameters,session.namespace+"/move_group/get_parameters")
    validity=session.node.create_client(GetStateValidity,session.namespace+"/check_state_validity")
    try:
        req=GetParameters.Request();req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in LEFT_JOINTS for k in LIMIT_KEYS]
        v,a,_,_=resolve_joint_limits(model,session.call(params,req).values,ParameterType,1.,1.)
        section=dict(poses=poses,internal_bore=False)
        check=surface_check(section,rows,transform,settings["scale"],settings["nominal_mm"],
                            request["tilt"],model,stop)
        session.place(transform)
        def valid(i,t,q):
            stop()
            p,r,*_=model.fk(q)
            relative=p-axis*settings["conveyor"]*t
            # Check the original surface witnesses before asking MoveIt.
            check(min(i,len(rows)-2),float(i==len(rows)-1),q,relative,r)
            check_side_corridor(p,axis,corridor)
            placed=transform.copy();placed[:3,3]+=axis*settings["conveyor"]*t
            session.place(placed)
            query=GetStateValidity.Request();query.group_name=GROUP_NAME
            query.robot_state=set_left_positions(session.original.robot_state,q.tolist())
            good=session.call(validity,query).valid
            session.verify()
            return bool(good)
        q=solve_moving(model,poses,clock,axis,settings["conveyor"],session.arm,v,a,
                       request["roll"],stop,valid)
        # Keep original TCP and spray axis. Use actual free axial rolls as
        # AT4's warm-start orientation, not a fabricated stationary solution.
        poses[:,3:]=Rotation.from_matrix([model.fk(j)[1] for j in q]).as_quat()
        session.place(transform);session.verify()
        return dict(status=STATUS,robot=ANALYSIS_ROBOT,frame=session.frame,joint_names=list(LEFT_JOINTS),
             model_signature=signature,world_x_m=x,at2_speed_range_mm_s=[timing["speed"]*1000]*2,
             atx_target_speed_mm_s=timing["speed"]*1000,
             sections=[dict(section=1,source_rows=list(range(1,len(rows)+1)),poses=poses.tolist(),
                internal_bore=False,painting_speed_mm_s=timing["speed"]*1000,
                moving_source_times_s=clock.tolist(),moving_seed_rad=q.tolist(),
                timing=dict(duration_s=timing["window"],profile=STATUS))])
    finally:
        session.node.destroy_client(params);session.node.destroy_client(validity)
        # Parent scene is returned to the selected station even after rejection.
        session.place(transform)
