"""Fixed-X numerical screening of ideal surface strokes, not collision certification."""
import json
import sys
import time
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from Robot1_Read_Only import BASE, TIP, JOINTS, fast_axial_solve, read_ros_service
from Axial_IK import AxialIK
from Compute_Backend import get_backend, axial_gpu_seed_batch
from World_X_Search import hand_reach_bound
from Fixed_X_Analysis import geometry_diagnostics
from Waypoint_Alternatives import SurfaceConstraint, MAX_FIXED_X_TILT_DEG


GEOMETRY_REJECTED = "GEOMETRY_REJECTED"


def standard_geometry_diagnostics(point, transform, reach, tilt_deg):
    """Conservative proof including shorter legal standoff and configured tilt."""
    position=transform[:3,:3]@(np.asarray(point["nozzle"])/1000.)+transform[:3,3]
    surface=transform[:3,:3]@(np.asarray(point["surface"])/1000.)+transform[:3,3]
    rotation=transform[:3,:3]@Rotation.from_quat(point["quat"]).as_matrix()
    offset=rotation.T@(surface-position)
    distance=float(np.linalg.norm(offset))
    # Do not reject on malformed/missing target geometry or a nonstandard gap.
    if (not np.all(np.isfinite(np.r_[offset,distance])) or offset[2]<=0.
            or np.linalg.norm(offset[:2])>1e-4 or distance<.05-1e-8):
        return None
    distance=max(.05,distance)
    cap=distance-.05  # conservative: permits even more advance than the usual policy
    q=Rotation.from_matrix(rotation).as_quat()
    target=SimpleNamespace(x=position[0],y=position[1],z=position[2],
        qx=q[0],qy=q[1],qz=q[2],qw=q[3],group_id=0,row_index=0)
    constraint=SurfaceConstraint(tuple(offset),.05,distance,"PICKED_SURFACE")
    return geometry_diagnostics(target,reach,{0:cap},{0:constraint},tilt_deg)


def screen(model, strokes, world_product, world_robots, *, budget_s=90., stop=lambda:None, progress=lambda _:None, geometry_filter=False, tilt_deg=MAX_FIXED_X_TILT_DEG, backend=None, group_x=None):
    if not np.isfinite(tilt_deg) or not 0.<=tilt_deg<=MAX_FIXED_X_TILT_DEG:
        raise ValueError("Invalid standard geometry tilt limit")
    reach=hand_reach_bound(model) if geometry_filter else None
    output={}
    total=sum(len(s["points"]) for s in strokes)
    for robot_index,(name,world_robot) in enumerate(world_robots.items(),1):
        deadline=time.monotonic()+budget_s/max(1,len(world_robots))
        checked=passed=unresolved=untested=rejected=0
        gpu_refined=0
        gpu_before=backend.gpu_calls if backend is not None else 0
        last_report=-float("inf")
        def report(final=False):
            nonlocal last_report
            now=time.monotonic()
            if not final and now-last_report<.5: return
            last_report=now
            remaining=max(0.,deadline-now)
            message=(f"{name.upper()} ({robot_index}/{len(world_robots)}) · {checked}/{total} tested · "
                     f"{passed} candidates · {unresolved} unresolved · {untested} untested · {rejected} geometric rejects")
            if final:
                message+=" · screen complete"
            progress("STANDARD_PROGRESS_JSON="+json.dumps(dict(stage="ik",message=message,
                done=checked+untested+rejected,total=total,remaining_s=0. if final else remaining)))
        report()
        inverse=np.linalg.inv(world_robot)
        groups=[]
        for stroke_index,stroke in enumerate(strokes,1):
            product=world_product
            if group_x is not None:
                product=world_product.copy()
                product[0,3]=group_x[str(stroke["surface_group_id"])]["world_x_m"]
            transform=inverse@product
            rot=transform[:3,:3]
            seed=model.center.copy(); statuses=[]
            proposals={}
            proposed_until=0
            for point_index,point in enumerate(stroke["points"],1):
                stop()
                if reach is not None:
                    diagnostic=standard_geometry_diagnostics(point,transform,reach,tilt_deg)
                    if diagnostic is not None and diagnostic["outside"]:
                        statuses.append(GEOMETRY_REJECTED); rejected+=1
                        progress(f"[GEOMETRY REJECT] {name.upper()} · Surface {stroke['patch_id']} · "
                                 f"stroke {stroke_index} point {point_index}: outside permitted reach "
                                 f"by at least {diagnostic['excess_lower_bound_mm']:.3f} mm")
                        seed=model.center.copy()
                        report()
                        continue
                if time.monotonic()>deadline:
                    statuses.append("UNTESTED"); untested+=1; report(); continue
                pos=rot@(np.asarray(point["nozzle"])/1000)+transform[:3,3]
                orientation=rot@Rotation.from_quat(point["quat"]).as_matrix()
                result=fast_axial_solve(model,pos,orientation,seed,stop)
                # Keep the cheap CPU warm-start first. On difficult strokes only,
                # precompute independent seed proposals in bounded CUDA batches.
                # A proposal is never a pass: the original CPU predictor must
                # check the exact target, joint bounds and pose tolerances.
                if result is None and backend is not None and backend.cp is not None:
                    if point_index>proposed_until:
                        proposals.clear()
                        end=min(len(stroke["points"]),point_index+63)
                        if end-point_index+1>=8 and deadline-time.monotonic()>5.:
                            batch=stroke["points"][point_index-1:end]
                            stop()
                            positions=np.array([rot@(np.asarray(p["nozzle"])/1000)+transform[:3,3] for p in batch])
                            orientations=np.array([rot@Rotation.from_quat(p["quat"]).as_matrix() for p in batch])
                            seeds=np.broadcast_to(seed,(len(batch),len(seed)))
                            values=axial_gpu_seed_batch(model,positions,orientations,seeds,backend,stop)
                            proposed_until=end
                            proposals=dict(zip(range(point_index,end+1),values))
                    proposal=proposals.pop(point_index,None)
                    if proposal is not None and time.monotonic()<deadline:
                        result=fast_axial_solve(model,pos,orientation,proposal,stop)
                        if result is not None:
                            gpu_refined+=1
                if result is None:
                    for initial in (seed,model.center):
                        if time.monotonic()>deadline: break
                        result=model.solve(pos,orientation,initial)
                        if result is not None: break
                if result is None:
                    statuses.append("UNRESOLVED"); unresolved+=1
                else:
                    seed=result[0]
                    statuses.append("IK_CANDIDATE"); passed+=1
                checked+=1; report()
            groups.append(statuses)
        output[name]=groups
        if backend is not None:
            progress(f"[STANDARD COMPUTE] {name.upper()}: active={backend.name}; "
                     f"GPU batches={backend.gpu_calls-gpu_before}; CPU-refined GPU candidates={gpu_refined}")
        report(final=True)
    return output



def require_unique_model(graph):
    count=graph["move_group_count"]
    if count!=1:
        raise RuntimeError(f"Standard workspace requires exactly one global /move_group; found {count}. "
                           "Use the painting application's MoveIt RETRY and resolve duplicate runtimes.")
    if "/move_group/get_parameters" not in graph["services"]:
        raise RuntimeError("Standard workspace /move_group/get_parameters unavailable. "
                           "Use the painting application's MoveIt RETRY.")


def main():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from Robot1_Readiness import discover, graph_snapshot
    import os
    request=json.load(open(sys.argv[1]))
    robots={k:np.asarray(v) for k,v in request["world_robots"].items()}
    if set(robots) in ({"robot2"},{"robot3"}):
        robot_name=next(iter(robots))
        if os.environ.get("OPENARMX_ANALYSIS_ROBOT")!=robot_name or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
            raise RuntimeError("Workspace request does not match isolated robot")
        if robot_name=="robot2":
            from Robot2_Analysis import BASE as base,TIP as tip,JOINTS as joints,NAMESPACE as ns,graph,verify_model
        else:
            from Robot3_Analysis import BASE as base,TIP as tip,JOINTS as joints,NAMESPACE as ns,graph,verify_model
        snapshot=lambda n:graph(n)
    else:
        if os.environ.get("OPENARMX_ANALYSIS_ROBOT") not in (None,"","robot1") or set(robots)!={"robot1"}:
            raise RuntimeError("Workspace requires exactly one matching robot model")
        base,tip,joints,ns=BASE,TIP,JOINTS,""
        snapshot=graph_snapshot
        robot_name="robot1"
    print(f"[STANDARD] Reading live {robot_name} description",flush=True)
    rclpy.init(); node=rclpy.create_node("standard_waypoint_screen")
    executor=SingleThreadedExecutor(); executor.add_node(node)
    try:
        print(f"[STANDARD] Verifying unique {ns}/move_group in ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}",flush=True)
        if robot_name=="robot1":
            require_unique_model(discover(node,executor))
        else:
            deadline=time.monotonic()+10.
            while time.monotonic()<deadline:
                count=snapshot(node)["move_group_count"]
                if count==1: break
                if count>1: raise RuntimeError(f"Duplicate {robot_name} MoveIt nodes")
                executor.spin_once(timeout_sec=.1)
            else: raise RuntimeError(f"{robot_name} MoveIt unavailable")
        client=node.create_client(GetParameters,ns+"/move_group/get_parameters")
        req=GetParameters.Request(); req.names=["robot_description"]
        response=read_ros_service(client,req,executor.spin_until_future_complete,
            name=ns+"/move_group/get_parameters",stage="Standard workspace robot model")
        if robot_name=="robot1": require_unique_model(graph_snapshot(node))
        elif snapshot(node)["move_group_count"]!=1: raise RuntimeError(f"{robot_name} MoveIt changed")
        value=response.values[0]
        if value.type!=ParameterType.PARAMETER_STRING or not value.string_value:
            raise RuntimeError("No live robot model")
        if robot_name in ("robot2","robot3"): verify_model(value.string_value)
        model=AxialIK(value.string_value,base,tip,joints)
        product=np.asarray(request["world_product"])
        robots={k:np.asarray(v) for k,v in request["world_robots"].items()}
        progress=lambda line:print(line,flush=True)
        tilt=float(request.get("geometry_tilt_deg",MAX_FIXED_X_TILT_DEG))
        backend=get_backend()
        group_x=None
        if "world_x_search" in request:
            if set(robots)!={robot_name}:
                raise ValueError("Standard World X search requires one supported robot")
            from Standard_World_X import optimize_group_x, load_coverage_index
            group_x=optimize_group_x(model,request["strokes"],product,robots[robot_name],
                request["world_x_search"],tilt_deg=tilt,backend=backend,progress=progress,
                coverage_index=load_coverage_index(request["world_x_coverage_index"]))
        result=screen(model,request["strokes"],product,robots,progress=progress,
            geometry_filter=True,tilt_deg=tilt,backend=backend,group_x=group_x)
        if group_x is not None:
            result=dict(screen=result,world_x_groups=group_x)
        with open(sys.argv[2],"w") as stream: json.dump(result,stream)
    finally:
        executor.shutdown(); node.destroy_node(); rclpy.shutdown()


if __name__=="__main__":
    main()

