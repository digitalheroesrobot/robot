"""Static Robot 1 path search in an isolated, hardware-free MoveIt runtime.

Only planning services are used. A failed/untried path is not proof of
unreachability. No conveyor timing, execution or dynamic certification.
"""
import copy
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PRODUCT_ID = "standard_waypoint_candidate_product"
STATIC_BUDGET_S = 150.


def iter_ranked_positions(info):
    """Rank the entire grid lazily, spreading trials across equal-coverage Xs."""
    rows=np.asarray([r[:4] for r in info["coverage_curve"]],float)
    if not len(rows):
        return
    xs=rows[:,0]; scores=rows[:,1]
    remaining=np.ones(len(xs),bool)
    distance=np.full(len(xs),np.inf)
    first=int(np.flatnonzero(xs==info["world_x_m"])[0])
    index=first
    while remaining.any():
        x=float(xs[index]); yield x
        remaining[index]=False
        distance=np.minimum(distance,np.abs(xs-x))
        if not remaining.any():
            break
        tier=np.flatnonzero(remaining & (scores==scores[remaining].max()))
        index=int(max(tier,key=lambda i:(distance[i],-abs(xs[i]-info["reference_x_m"]),-xs[i])))


def ranked_positions(info):
    return list(iter_ranked_positions(info))


def choose_trial(trials, reference):
    """Only rechecked surface coverage is eligible, not point count."""
    valid = [t for t in trials if t.get("coverage_percent") is not None]
    return max(valid, key=lambda t: (t["complete"], t["coverage_percent"],
                                    -abs(t["x"]-reference),-t["x"])) if valid else None


def source_snapshot(node, executor, directory):
    """Read only from the original ROS environment."""
    from moveit_msgs.srv import GetPlanningScene
    from rclpy.serialization import serialize_message
    from rcl_interfaces.srv import GetParameters, ListParameters
    from Painting_Workspace import read_ros_service
    def call(typ,name,req):
        return read_ros_service(node.create_client(typ,name),req,executor.spin_until_future_complete,
                                name=name,stage="Static X source snapshot")
    req=GetPlanningScene.Request()
    req.components.components=1023  # all Humble PlanningSceneComponents bits
    scene=call(GetPlanningScene,"/get_planning_scene",req).scene
    if not scene.robot_state.joint_state.name or scene.is_diff:
        raise RuntimeError("Incomplete source planning scene")
    listing=ListParameters.Request()
    listing.prefixes=["robot_description","robot_description_semantic",
                      "robot_description_planning","robot_description_kinematics"]
    listing.depth=0
    names=sorted(call(ListParameters,"/move_group/list_parameters",listing).result.names)
    if not {"robot_description","robot_description_semantic"}.issubset(names):
        raise RuntimeError("Missing source robot model parameters")
    p=GetParameters.Request(); p.names=names
    values=call(GetParameters,"/move_group/get_parameters",p)
    Path(directory,"static_scene.cdr").write_bytes(serialize_message(scene))
    Path(directory,"static_params.cdr").write_bytes(serialize_message(values))
    Path(directory,"static_params.json").write_text(json.dumps(names))


def run_private(node, executor, request_path, groups, progress):
    """Separate DDS domain and local discovery; never publish to the source scene."""
    import fcntl
    directory=Path(request_path).parent
    source_snapshot(node,executor,directory)
    grid=directory/"static_grid.json"; grid.write_text(json.dumps(groups))
    output=directory/"static_result.json"
    error=directory/"static_error.json"
    live=int(os.environ.get("ROS_DOMAIN_ID","0"))
    for domain in range(100,200):
        if domain==live: continue
        with open(f"/tmp/openarmx-static-x-domain-{domain}.lock","a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            env=os.environ.copy()
            env.update(ROS_DOMAIN_ID=str(domain),ROS_LOCALHOST_ONLY="1")
            # Do not allow an inherited discovery server to connect domains.
            env.pop("ROS_DISCOVERY_SERVER",None)
            progress(f"[STATIC X] Starting isolated Robot 1 planning domain {domain}")
            proc=subprocess.Popen([sys.executable,"-u",__file__,str(request_path),str(grid),str(output)],env=env)
            try:
                try:
                    code=proc.wait(timeout=STATIC_BUDGET_S+65.)
                except subprocess.TimeoutExpired:
                    # A completed trial was atomically written only after
                    # its full static checks; preserve those results.
                    progress("[STATIC X] Private planner time limit reached")
                    if output.is_file():
                        return json.loads(output.read_text())
                    raise RuntimeError("Private planner timed out before a trial completed")
                if code or not output.is_file():
                    reason=json.loads(error.read_text()).get("reason") if error.is_file() else f"exit code {code}"
                    raise RuntimeError(f"Private MoveIt static analysis failed: {reason}")
                return json.loads(output.read_text())
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try: proc.wait(timeout=8.)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    raise RuntimeError("No private ROS domain available")


def make_targets(stroke, transform, first):
    from Reachability_Search import Target
    from Standoff_Search import distance_bounds
    from Waypoint_Alternatives import constraints_from_rows
    targets=[]; rows=[]
    for i,p in enumerate(stroke["points"],first):
        pos=transform[:3,:3]@np.asarray(p["nozzle"],float)/1000.+transform[:3,3]
        rot=transform[:3,:3]@Rotation.from_quat(p["quat"]).as_matrix()
        q=Rotation.from_matrix(rot).as_quat()
        targets.append(Target(i,"0",*map(float,pos),*map(float,q),str(stroke["surface_group_id"])))
        v=Rotation.from_quat(p["quat"]).inv().apply((np.asarray(p["surface"])-p["nozzle"])/1000.)
        d=float(np.linalg.norm(v))
        source=("CIRCULAR_VOID_PLANE" if p["face"]<0 else
                "INTERNAL_BORE_SURFACE" if stroke.get("pattern","").startswith("internal_") else "PICKED_SURFACE")
        # No measured advancement cap in standard drafts: retain original distance.
        rows.append(dict(surface_tool_x_m=v[0],surface_tool_y_m=v[1],surface_tool_z_m=v[2],
                         recorded_standoff_m=d,working_distance_mm=max(50.,d*1000.),
                         max_standoff_advance_m=0.,surface_point_source=source))
    bounds=distance_bounds(rows)
    constraints=constraints_from_rows(rows,bounds)
    return targets,{i+first-1:v for i,v in bounds.items()},{
        i+first-1:v for i,v in constraints.items()}


def retained_ranges(stroke, rejected):
    """Never bridge a proven geometric gap or split an internal bore pass."""
    if len(rejected)!=len(stroke["points"]):
        raise ValueError("Geometric mask length mismatch")
    if stroke.get("pattern","").startswith("internal_") and any(rejected):
        return []
    ranges=[]; start=0
    for i,blocked in enumerate([*rejected,True]):
        if blocked:
            if i-start>=2: ranges.append((start,i))
            start=i+1
    return ranges


def validate_candidate(node, strokes, transform, initial, deadline, reach, tilt_deg):
    from Fixed_X_Analysis import try_local
    from Painting_Plan import capture_section
    from Cartesian_Analysis import AnalysisStopped
    from Standard_Workspace import standard_geometry_diagnostics
    state=copy.deepcopy(initial); state.is_diff=False; accepted=[]; first=1; complete=True
    rejected_count=0
    for index,stroke in strokes:
        if time.monotonic()>=deadline:
            complete=False; break
        # The original conservative scalar geometry proof is applied at the
        # actual candidate X, not only at the geometry-ranked winner.
        rejected=[]
        for point in stroke["points"]:
            d=standard_geometry_diagnostics(point,transform,reach,tilt_deg)
            rejected.append(bool(d and d["outside"]))
        rejected_count+=sum(rejected)
        for lo,hi in retained_ranges(stroke,rejected):
            if time.monotonic()>=deadline:
                complete=False; break
            part=dict(stroke,points=stroke["points"][lo:hi])
            targets,bounds,constraints=make_targets(part,transform,first)
            first+=len(targets)
            node.standoff_bounds=bounds; node.alternative_constraints=constraints
            node.fixed_x_internal_rows={t.row_index for t in targets} if stroke.get("pattern","").startswith("internal_") else set()
            node.fixed_x_hole_rows=set()
            print(f"[STATIC X] Stroke {index+1}, samples {lo+1}-{hi}: IK/Cartesian/approach validation",flush=True)
            try:
                result,method=try_local(node,state,targets)
            except (AnalysisStopped,TimeoutError):
                complete=False; break
            if result is None:
                print(f"[STATIC X] Stroke {index+1}: no complete static path",flush=True)
                continue
            section=capture_section(node,targets,result,index,method)
            if len(section["poses"])!=len(targets):
                raise RuntimeError("Static planner returned incomplete pose sequence")
            local=np.linalg.inv(transform)
            poses=[]
            for pose in section["poses"]:
                p=local[:3,:3]@np.asarray(pose[:3])+local[:3,3]
                q=Rotation.from_matrix(local[:3,:3]@Rotation.from_quat(pose[3:]).as_matrix()).as_quat()
                poses.append([*(p*1000.).tolist(),*q.tolist()])
            accepted.append(dict(stroke_index=index,point_start=lo,point_end=hi,poses=poses,method=method))
            state=result[0]
            print(f"[STATIC X] Stroke {index+1}: PASS ({method})",flush=True)
        if not complete: break
    return {"strokes":accepted,"finished":complete,"geometry_rejected":rejected_count,
            "reason":"completed" if complete else "trial time budget reached"}


def write_trials(path,result):
    path=Path(path); temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(result)); temp.replace(path)


def private_main(request_path, grid_path, output_path):
    import rclpy
    from rclpy.serialization import deserialize_message
    from moveit_msgs.msg import PlanningScene, CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
    from shape_msgs.msg import Mesh, MeshTriangle
    from geometry_msgs.msg import Point, Pose
    from rcl_interfaces.srv import GetParameters
    from Cartesian_Analysis import CartesianAnalysis, analysis_args, AnalysisStopped
    from Painting_Workspace import BASE
    directory=Path(request_path).parent
    request=json.loads(Path(request_path).read_text())
    groups=json.loads(Path(grid_path).read_text())
    source=deserialize_message(Path(directory,"static_scene.cdr").read_bytes(),PlanningScene)
    expected=deserialize_message(Path(directory,"static_params.cdr").read_bytes(),GetParameters.Response)
    names=json.loads(Path(directory,"static_params.json").read_text())
    with np.load(request["static_mesh_path"],allow_pickle=False) as data:
        vertices=np.asarray(data["vertices"],float)/1000.; faces=np.asarray(data["faces"],int)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError("Invalid selected CAD collision mesh")
    mesh=Mesh(vertices=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in vertices],
              triangles=[MeshTriangle(vertex_indices=list(map(int,f))) for f in faces])
    rclpy.init(); launch=None; node=None
    try:
        probe=rclpy.create_node("standard_static_domain_probe")
        try:
            until=time.monotonic()+2.
            while time.monotonic()<until: rclpy.spin_once(probe,timeout_sec=.1)
            if any(n!="standard_static_domain_probe" for n,_ in probe.get_node_names_and_namespaces()):
                raise RuntimeError("Private ROS domain is not empty")
        finally: probe.destroy_node()
        launch=subprocess.Popen(["ros2","launch","openarmx_bimanual_moveit_config","robot1_reachability.launch.py"])
        old=sys.argv
        try:
            sys.argv=[old[0],"--frame",BASE,"--fixed-x-filter","--fixed-x-max-tilt-deg",
                      str(request["geometry_tilt_deg"])]
            args=analysis_args()
        finally: sys.argv=old
        args.static_geometry_only=True
        node=CartesianAnalysis(args)
        p=GetParameters.Request(); p.names=names
        actual_values=node.call(node.move_group_param_client,p).values
        mismatches=[name for name,a,b in zip(names,actual_values,expected.values) if a!=b]
        if len(actual_values)!=len(expected.values) or mismatches:
            raise RuntimeError("Private MoveIt model/limits do not match source: "+", ".join(mismatches[:12]))
        print("[STATIC X] Robot model, SRDF, kinematics and joint limit parameters verified",flush=True)
        from World_X_Search import hand_reach_bound
        node.axial_model=node.load_axial_model()
        reach=hand_reach_bound(node.axial_model)
        apply=node.create_client(ApplyPlanningScene,"/apply_planning_scene")
        if not apply.wait_for_service(timeout_sec=15.): raise RuntimeError("Private scene service missing")
        if any(o.id==PRODUCT_ID for o in source.world.collision_objects):
            raise RuntimeError("Reserved collision object ID already exists")
        if any(source.allowed_collision_matrix.default_entry_values):
            raise RuntimeError("Default allowed-collision entries prevent verifying new product collision")
        product=np.asarray(request["world_product"],float)
        inverse=np.linalg.inv(np.asarray(request["world_robots"]["robot1"],float))
        initial=source.robot_state
        result={gid:[] for gid in groups}
        deadline=time.monotonic()+STATIC_BUDGET_S
        # Check source start state at every hypothetical position, not the
        # fake joint publisher's unrelated default state.
        # Share budget in rounds so one difficult group cannot consume every trial.
        positions={gid:iter(iter_ranked_positions(info)) for gid,info in groups.items()}
        while positions and time.monotonic()<deadline:
            for gid,it in list(positions.items()):
                if time.monotonic()>=deadline: break
                x=next(it,None)
                if x is None:
                    del positions[gid]; continue
                current=product.copy(); current[0,3]=x; transform=inverse@current
                q=Rotation.from_matrix(transform[:3,:3]).as_quat()
                pose=Pose(); pose.position.x,pose.position.y,pose.position.z=map(float,transform[:3,3])
                pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=map(float,q)
                obj=CollisionObject(); obj.id=PRODUCT_ID; obj.header.frame_id=BASE
                obj.meshes=[mesh]; obj.mesh_poses=[pose]; obj.operation=CollisionObject.ADD
                if hasattr(obj,"pose"): obj.pose.orientation.w=1.
                scene=copy.deepcopy(source); scene.is_diff=False; scene.world.collision_objects.append(obj)
                req=ApplyPlanningScene.Request(); req.scene=scene
                if not node.call(apply,req).success: raise RuntimeError("Private product registration failed")
                get=GetPlanningScene.Request(); get.components.components=1023
                actual=node.call(node.get_scene,get).scene
                found=[o for o in actual.world.collision_objects if o.id==PRODUCT_ID]
                # MoveIt may normalize object pose into planning frame. Require
                # exact mesh and matching composed position/orientation.
                if len(found)!=1 or found[0].meshes!=[mesh] or len(found[0].mesh_poses)!=1:
                    raise RuntimeError("Private product geometry verification failed")
                obj2=found[0]
                def matrix(p):
                    m=np.eye(4); m[:3,3]=[p.position.x,p.position.y,p.position.z]
                    m[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
                    return m
                m=matrix(obj2.mesh_poses[0])
                if hasattr(obj2,"pose"): m=matrix(obj2.pose)@m
                if obj2.header.frame_id not in (BASE,"world") or not np.allclose(m,transform,atol=1e-8,rtol=0):
                    raise RuntimeError("Private product pose verification failed")
                # Preserve all other obstacles, attached bodies and ACM.
                if {o.id for o in actual.world.collision_objects}!={o.id for o in scene.world.collision_objects}:
                    raise RuntimeError("Private scene obstacle set changed")
                if actual.allowed_collision_matrix!=scene.allowed_collision_matrix:
                    raise RuntimeError("Private allowed collision matrix changed")
                old_objects={o.id:o for o in scene.world.collision_objects if o.id!=PRODUCT_ID}
                actual_objects={o.id:o for o in actual.world.collision_objects if o.id!=PRODUCT_ID}
                if (old_objects!=actual_objects
                        or actual.world.octomap!=scene.world.octomap
                        or actual.robot_state.attached_collision_objects!=scene.robot_state.attached_collision_objects
                        or actual.link_padding!=scene.link_padding or actual.link_scale!=scene.link_scale):
                    raise RuntimeError("Private scene obstacle or collision geometry changed")
                group=[(i,s) for i,s in enumerate(request["strokes"]) if str(s["surface_group_id"])==gid]
                trial_deadline=min(deadline,time.monotonic()+max(8.,STATIC_BUDGET_S/max(1,len(groups))/2))
                def stop():
                    if time.monotonic()>=trial_deadline: raise AnalysisStopped()
                node.check_stop=stop
                print(f"[STATIC X] Group {gid} X={x:.4f} m",flush=True)
                # Limit individual service waits to this trial's deadline.
                original_call=node.call
                def bounded_call(client,request,timeout=30.):
                    remaining=trial_deadline-time.monotonic()
                    if remaining<=0: raise AnalysisStopped()
                    return original_call(client,request,timeout=min(float(timeout),remaining))
                node.call=bounded_call
                try:
                    valid,_=node.state_valid(initial)
                    trial=validate_candidate(node,group,transform,initial,trial_deadline,reach,
                        float(request["geometry_tilt_deg"])) if valid else {"strokes":[],"finished":True,"reason":"initial state invalid"}
                except (AnalysisStopped,TimeoutError):
                    trial={"strokes":[],"finished":False,"reason":"trial time budget reached"}
                finally:
                    node.call=original_call
                    node.check_stop=lambda:None
                result[gid].append(dict(x=x,**trial))
                print(f"[STATIC X] Group {gid}, X={x:.4f}: retained {len(trial['strokes'])} strokes; {trial['reason']}",flush=True)
                write_trials(output_path,result)
        write_trials(output_path,result)
        print("[STATIC X] Search finished; untested grid positions remain explicitly untested",flush=True)
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        if launch is not None and launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try: launch.wait(timeout=8.)
            except subprocess.TimeoutExpired: launch.terminate(); launch.wait(timeout=5.)


if __name__=="__main__":
    try:
        private_main(*sys.argv[1:])
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        Path(sys.argv[1]).parent.joinpath("static_error.json").write_text(json.dumps({"reason":reason}))
        print(f"[STATIC X] BLOCKED: {reason}",flush=True)
        raise
