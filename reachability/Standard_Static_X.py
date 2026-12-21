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
MAX_TRIALS_PER_GROUP = 8
STATIC_BUDGET_S = 150.


def ranked_positions(info):
    """Prefer the best geometric bound; spread subsequent trials across X."""
    rows = sorted(info["coverage_curve"], key=lambda r: (
        -r[1], abs(r[0]-info["reference_x_m"]), r[0]))
    if not rows:
        return []
    first = next(r for r in rows if r[0]==info["world_x_m"])
    rows.remove(first)
    # First try the geometric winner, then at least sample distinct portions
    # of the high-coverage region rather than eight adjacent grid points.
    result = [first]
    while rows:
        high = [r for r in rows if r[1] == rows[0][1]]
        choice = max(high, key=lambda r: (min(abs(r[0]-q[0]) for q in result),
                                           -abs(r[0]-info["reference_x_m"]), -r[0]))
        result.append(choice)
        rows.remove(choice)
        if len(result) >= MAX_TRIALS_PER_GROUP:
            break
    return [float(r[0]) for r in result]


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
                code=proc.wait(timeout=STATIC_BUDGET_S+65.)
                if code or not output.is_file():
                    raise RuntimeError("Private MoveIt static analysis failed; no static coverage claimed")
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


def validate_candidate(node, strokes, transform, initial, deadline):
    from Fixed_X_Analysis import try_local
    from Painting_Plan import capture_section
    from Cartesian_Analysis import AnalysisStopped
    state=copy.deepcopy(initial); state.is_diff=False; accepted=[]; first=1; complete=True
    for index,stroke in strokes:
        if time.monotonic()>=deadline:
            complete=False; break
        targets,bounds,constraints=make_targets(stroke,transform,first)
        first+=len(targets)
        node.standoff_bounds=bounds; node.alternative_constraints=constraints
        node.fixed_x_internal_rows={t.row_index for t in targets} if stroke.get("pattern","").startswith("internal_") else set()
        node.fixed_x_hole_rows=set()
        try:
            result,method=try_local(node,state,targets)
        except (AnalysisStopped,TimeoutError):
            complete=False; break
        if result is None: continue
        section=capture_section(node,targets,result,index,method)
        if len(section["poses"])!=len(targets):
            raise RuntimeError("Static planner returned incomplete pose sequence")
        local= np.linalg.inv(transform)
        poses=[]
        for pose in section["poses"]:
            p=local[:3,:3]@np.asarray(pose[:3])+local[:3,3]
            q=Rotation.from_matrix(local[:3,:3]@Rotation.from_quat(pose[3:]).as_matrix()).as_quat()
            poses.append([*(p*1000.).tolist(),*q.tolist()])
        accepted.append(dict(stroke_index=index,poses=poses,method=method))
        state=result[0]
    return {"strokes":accepted,"finished":complete}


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
        if node.call(node.move_group_param_client,p).values!=expected.values:
            raise RuntimeError("Private MoveIt model/limits do not match source")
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
        positions={gid:ranked_positions(info) for gid,info in groups.items()}
        for turn in range(MAX_TRIALS_PER_GROUP):
            for gid,xs in positions.items():
                if turn>=len(xs) or time.monotonic()>=deadline: continue
                x=xs[turn]; current=product.copy(); current[0,3]=x; transform=inverse@current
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
                valid,_=node.state_valid(initial)
                trial=validate_candidate(node,group,transform,initial,trial_deadline) if valid else {"strokes":[],"finished":True}
                result[gid].append(dict(x=x,**trial))
                Path(output_path).write_text(json.dumps(result))
        Path(output_path).write_text(json.dumps(result))
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        if launch is not None and launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try: launch.wait(timeout=8.)
            except subprocess.TimeoutExpired: launch.terminate(); launch.wait(timeout=5.)


if __name__=="__main__":
    private_main(*sys.argv[1:])
