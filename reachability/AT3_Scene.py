#!/usr/bin/env python3
"""Temporary Robot 1 collision-scene transaction for offline AT3 planning.

Only the verified hardware-free Robot 1 planner or active verified fake hardware
is allowed. No action clients, robot motion,
controller writes, ACM changes or non-product object edits are used.
"""
import copy
import hashlib
import json
import math
import struct
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-control/scripts"))
from openarmx_validated_painting import (FRAME, MESH_ID, JOINTS, compare_meshes,
    scene_fingerprints, verify_fake_hardware_components, _scene_fields)



OFFLINE_PUBLISHERS=("robot1_reachability_joint_state_publisher",
                    "robot1_reachability_robot_state_publisher")


def _parameter_fingerprint_fields(value):
    """Canonical typed ROS parameter fields, including IEEE nonfinite doubles.

    MoveIt may expose infinite limits or NaN defaults. These values are hashed
    as their exact binary64 bits, not coerced to zero/null or omitted. A ROS
    ParameterValue contains no arbitrary dictionaries inside its primitive
    fields, so the tagged representation cannot collide with a literal string.
    This is solely a model fingerprint; scene geometry and planning validation
    remain strict and no parameter value is changed.
    """
    def encode(item):
        if isinstance(item, float) and not math.isfinite(item):
            return {"__ros_float64_bits__": struct.pack(">d", item).hex()}
        if isinstance(item, dict):
            return {key: encode(child) for key, child in item.items()}
        if isinstance(item, list):
            return [encode(child) for child in item]
        return item
    return encode(_scene_fields(value))


def parameter_fingerprint(names, values):
    if len(names) != len(values):
        raise RuntimeError("Incomplete MoveIt parameter fingerprint")
    pairs = []
    for name, value in zip(names, values):
        try:
            fields = _parameter_fingerprint_fields(value)
            json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Cannot fingerprint MoveIt parameter {name}: {exc}") from exc
        pairs.append((name, fields))
    payload = json.dumps(pairs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class GraphDiscoveryChanged(RuntimeError):
    """A non-runtime ROS node joined or left during an incomplete scan."""


def _runtime_nodes(nodes):
    """Critical identities (including duplicate counts and namespaces)."""
    return sorted((name,namespace) for name,namespace in nodes
                  if name in ("move_group","controller_manager",*OFFLINE_PUBLISHERS))


def runtime_kind(nodes, services, actions, joint_publishers):
    """Classify the live graph using SERVICE/ACTION SERVER endpoints only.

    The aggregate action graph includes clients, so its presence does not
    establish that a controller exists. Missing hardware alone is not proof
    of the dedicated offline runtime.
    """
    if nodes.count(("move_group","/"))>1:
        raise RuntimeError("Duplicate global MoveIt nodes; AT3 blocked")
    managers=[(n,ns) for n,ns in nodes if n=="controller_manager"]
    if len(managers)>1 or (managers and managers!=[("controller_manager","/")]):
        raise RuntimeError("Ambiguous controller manager graph; AT3 blocked")
    if nodes.count(("move_group","/"))!=1:
        return None
    offline_counts=[nodes.count((n,"/")) for n in OFFLINE_PUBLISHERS]
    if any(c>1 for c in offline_counts):
        raise RuntimeError("Duplicate Robot 1 reachability publishers; AT3 blocked")
    if managers:
        if any(offline_counts):
            raise RuntimeError("Mixed controller and hardware-free reachability runtimes; AT3 blocked")
        return "fake_hardware"
    control_services=[(name,t) for name,types in services for t in types
                      if t.startswith("controller_manager_msgs/srv/") or "FollowJointTrajectory" in t]
    control_actions=[(name,t) for name,types in actions for t in types
                     if t=="control_msgs/action/FollowJointTrajectory"]
    if control_services or control_actions:
        detail=", ".join(f"{name} ({kind})" for name,kind in
                         sorted(set(control_services+control_actions)))
        raise RuntimeError("Controller SERVER endpoints found without a verified controller manager; "
                           f"AT3 blocked: {detail}")
    if offline_counts!=[1,1] or joint_publishers!=[(OFFLINE_PUBLISHERS[0],"/")]:
        return None
    return "hardware_free"


def check_offline_models(descriptions, *, frame=FRAME, joints=JOINTS):
    """The shipped offline launch passes one identical hardware-free URDF to all three nodes."""
    if len(descriptions)!=3 or any(not isinstance(d,str) or not d for d in descriptions):
        raise RuntimeError("Missing hardware-free Robot 1 robot_description")
    try:
        roots=[ET.fromstring(d) for d in descriptions]
    except ET.ParseError as exc:
        raise RuntimeError("Invalid offline Robot 1 robot_description") from exc
    model=roots[0]
    if (model.tag!="robot" or any(ET.tostring(r)!=ET.tostring(model) for r in roots[1:])
            or any(e.tag.rsplit("}",1)[-1] in ("ros2_control","hardware") for e in model.iter())
            or not set(joints)<={j.get("name") for j in model.findall("joint")}
            or frame not in {l.get("name") for l in model.findall("link")}):
        raise RuntimeError("Robot 1 models disagree, lack required joints/frame, or contain hardware control")
    # MoveIt may normalize collision object headers to its planning frame.
    # Accept an alias only if the live URDF proves an identity fixed-joint
    # connection to the explicit Robot 1 base. Do not assume world==base.
    identity={frame}
    edges=[]
    for joint in model.findall("joint"):
        parent,child=joint.find("parent"),joint.find("child")
        if joint.get("type")!="fixed" or parent is None or child is None: continue
        origin=joint.find("origin")
        try:
            xyz=np.array([float(v) for v in (origin.get("xyz","0 0 0") if origin is not None else "0 0 0").split()])
            rpy=np.array([float(v) for v in (origin.get("rpy","0 0 0") if origin is not None else "0 0 0").split()])
        except ValueError:
            continue
        if xyz.shape==(3,) and rpy.shape==(3,) and np.all(xyz==0.) and np.all(rpy==0.):
            edges.append((parent.get("link"),child.get("link")))
    while True:
        found=identity|{b for a,b in edges if a in identity}|{a for a,b in edges if b in identity}
        if found==identity: break
        identity=found
    return frozenset(identity)



def rigid(matrix):
    t=np.asarray(matrix,float)
    if (t.shape!=(4,4) or not np.isfinite(t).all()
            or not np.allclose(t[3],[0,0,0,1],atol=1e-9,rtol=0)
            or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-8,rtol=0)
            or not np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-8,rtol=0)):
        raise ValueError("Invalid rigid product transform")
    return t


def validate_mesh(vertices,faces):
    v=np.asarray(vertices,float); f=np.asarray(faces)
    if (v.ndim!=2 or v.shape[1]!=3 or len(v)<3 or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or not len(f)
            or not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=len(v))):
        raise ValueError("Invalid CAD collision mesh")
    triangles=v[f]
    if np.any(np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                      triangles[:,2]-triangles[:,0]),axis=1)<=0):
        raise ValueError("Degenerate CAD collision triangle")
    return v,f


def pose_matrix(p):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
    t[:3,3]=[p.position.x,p.position.y,p.position.z]
    return rigid(t)


def product_object(scene):
    objects=[o for o in scene.world.collision_objects if o.id==MESH_ID]
    if len(objects)>1:
        raise RuntimeError("Duplicate product collision objects")
    return objects[0] if objects else None


def check_product(obj,vertices,faces,matrix,identity_frames=(FRAME,)):
    if (obj is None or obj.header.frame_id not in identity_frames or len(obj.meshes)!=1
            or len(obj.mesh_poses)!=1 or obj.primitives or obj.planes
            or getattr(obj,"subframe_names",[])):
        raise RuntimeError("Product collision geometry/frame cannot be verified")
    pose=pose_matrix(obj.mesh_poses[0])
    if hasattr(obj,"pose"):
        pose=pose_matrix(obj.pose)@pose
    mesh=obj.meshes[0]
    v=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
    f=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
    expected=vertices@matrix[:3,:3].T+matrix[:3,3]
    actual=v@pose[:3,:3].T+pose[:3,3]
    ok,reason=compare_meshes(actual,f,expected,faces)
    if not ok:
        raise RuntimeError("Product collision geometry does not match selected CAD/pose: "+reason)


def check_analysis_initial_product(session, label):
    """Verify the same CAD at a known original pose, never a different mesh.

    Only use in offline analysis whose target poses are calculated independently
    of Session.base. Base records the verified original scene pose for restoration.
    """
    obj=session.original_product
    try:
        session.check_product(obj,session.base)
        return
    except RuntimeError as original:
        # Existing mesh may simply retain a previous World X. Recover only
        # from exact CAD identity, including every triangle and vertex.
        try:
            if len(obj.meshes)!=1 or len(obj.mesh_poses)!=1:
                raise ValueError("Unexpected product geometry")
            live=pose_matrix(obj.mesh_poses[0])
            if hasattr(obj,"pose"):
                live=rigid(pose_matrix(obj.pose)@live)
            mesh=obj.meshes[0]
            vertices=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
            faces=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
            if vertices.shape!=session.vertices.shape or faces.shape!=session.faces.shape:
                raise ValueError("Different CAD dimensions")
            candidates=[live]
            # Some publishers bake a translation into mesh coordinates. A
            # centroid-derived translation is only a hypothesis and must pass
            # the exact existing full mesh and frame verification below.
            actual=vertices@live[:3,:3].T+live[:3,3]
            shifted=live.copy()
            shifted[:3,3]=actual.mean(axis=0)-session.vertices.mean(axis=0)@live[:3,:3].T
            candidates.append(shifted)
            # If a publisher baked a rotation as well, use ordered topology
            # to propose a proper rigid transform (no scale/reflection).
            # Never use nearest-neighbour fitting to authorize a scene write.
            if (np.array_equal(faces,session.faces) and np.isfinite(actual).all()):
                source=session.vertices-session.vertices.mean(axis=0)
                centered=actual-actual.mean(axis=0)
                u,_,vt=np.linalg.svd(source.T@centered)
                correction=np.eye(3)
                correction[2,2]=1. if np.linalg.det(vt.T@u.T)>0 else -1.
                rotation=vt.T@correction@u.T
                fitted=np.eye(4)
                fitted[:3,:3]=rotation
                fitted[:3,3]=actual.mean(axis=0)-session.vertices.mean(axis=0)@rotation.T
                candidates.append(fitted)
            for candidate in candidates:
                try:
                    session.check_product(obj,rigid(candidate))
                except (RuntimeError,ValueError):
                    continue
                delta=np.linalg.norm(candidate[:3,3]-session.base[:3,3])*1000.
                session.base=candidate.copy()
                print(f"[{label} SCENE] Same CAD verified at its original live pose "
                      f"(translation delta {delta:.3f} mm). Temporary scan placements "
                      "use the selected World pose; original scene will be restored.",flush=True)
                return
        except (AttributeError,TypeError,ValueError,np.linalg.LinAlgError):
            pass
        raise RuntimeError(str(original)+f"; {label} cannot verify the existing object as the same CAD "
                           "at a different pose. Check the Robot 1 collision scene and selected product.") from original


class Session:
    frame=FRAME
    namespace=""
    def __init__(self,node,vertices,faces,base):
        from moveit_msgs.srv import GetPlanningScene,ApplyPlanningScene
        from controller_manager_msgs.srv import ListHardwareComponents
        self.node=node
        self.vertices,self.faces=validate_mesh(vertices,faces)
        self.base=rigid(base)
        self.get_client=node.create_client(GetPlanningScene,self.namespace+"/get_planning_scene")
        self.apply_client=node.create_client(ApplyPlanningScene,self.namespace+"/apply_planning_scene")
        self.hardware_client=node.create_client(ListHardwareComponents,self.namespace+"/controller_manager/list_hardware_components")
        self.dirty=False
        self.target=None
        self.runtime_mode=None
        self.identity_frames=frozenset((self.frame,))
        self.model_clients={}
        self.verify_fake()
        self.original=self.read()
        self.original_product=copy.deepcopy(product_object(self.original))
        self.background=self.fingerprint(self.original)
        self.arm=self.arm_state(self.original)
        if self.original_product is not None:
            self.check_initial_product()

    def check_initial_product(self):
        """Require the selected initial CAD pose unless a scoped analysis overrides it."""
        self.check_product(self.original_product,self.base)

    def call(self,client,request):
        import rclpy
        if not client.wait_for_service(timeout_sec=6.):
            raise RuntimeError(f"Service unavailable: {client.srv_name}")
        future=client.call_async(request)
        rclpy.spin_until_future_complete(self.node,future,timeout_sec=15.)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service timeout: {client.srv_name}")
        return future.result()

    def graph_mode(self):
        from rclpy.action.graph import get_action_server_names_and_types_by_node
        nodes=self.node.get_node_names_and_namespaces()
        # Inspect each node's SERVER endpoints, not the aggregate action graph:
        # MoveIt's offline planning process may construct trajectory clients
        # even though there is no hardware/controller to receive a goal.
        # Do not allow a failed/incomplete query to authorize scene writes.
        services=[]; actions=[]
        def check_changed(after):
            if sorted(after)==sorted(nodes):
                return
            # A changed planning/controller identity is not transient noise.
            # Keep the existing fail-closed behavior even if it disappears
            # again on the next graph read.
            if _runtime_nodes(after)!=_runtime_nodes(nodes):
                raise RuntimeError("ROS planning/controller node graph changed during AT3 server discovery; retry analysis")
            # Check already observed server endpoints as well. Never retry
            # past a known unsafe controller topology.
            runtime_kind(nodes,services,actions,[])
            raise GraphDiscoveryChanged("ROS node graph changed during AT3 server discovery; retry analysis")
        try:
            for name,namespace in sorted(set(nodes)):
                owner=namespace.rstrip("/")+"/"+name
                for endpoint,types in self.node.get_service_names_and_types_by_node(name,namespace):
                    services.append((f"{endpoint} [server {owner}]",types))
                for endpoint,types in get_action_server_names_and_types_by_node(self.node,name,namespace):
                    actions.append((f"{endpoint} [server {owner}]",types))
        except Exception:
            # A node disappearing during its endpoint query may cause rclpy
            # to throw. Only a demonstrated graph change can be retried.
            check_changed(self.node.get_node_names_and_namespaces())
            raise
        publishers=[(p.node_name,p.node_namespace) for p in
                    self.node.get_publishers_info_by_topic("/joint_states")]
        check_changed(self.node.get_node_names_and_namespaces())
        return runtime_kind(nodes,services,actions,publishers)

    def discover_graph_mode(self, *, allow_missing=True, budget_check=lambda:None):
        """Repeat incomplete benign scans, never reuse their partial answers."""
        import rclpy
        deadline=time.monotonic()+8.
        retries=0
        while True:
            budget_check()
            try:
                mode=self.graph_mode()
            except GraphDiscoveryChanged as exc:
                retries+=1
                if retries>=80 or time.monotonic()>=deadline:
                    raise RuntimeError(f"ROS node graph did not stabilize after {retries} discovery attempts; retry analysis") from exc
                if retries==1:
                    self.node.get_logger().info("ROS node discovery changed; retrying a complete server scan")
            else:
                budget_check()
                if mode is not None or not allow_missing or time.monotonic()>=deadline:
                    return mode
            rclpy.spin_once(self.node,timeout_sec=.1)

    def read_description(self,name):
        from rcl_interfaces.srv import GetParameters
        from rcl_interfaces.msg import ParameterType
        if name not in self.model_clients:
            self.model_clients[name]=self.node.create_client(GetParameters,f"{self.namespace}/{name}/get_parameters")
        req=GetParameters.Request(); req.names=["robot_description"]
        values=self.call(self.model_clients[name],req).values
        if len(values)!=1 or values[0].type!=ParameterType.PARAMETER_STRING:
            raise RuntimeError(f"AT3 cannot verify live robot_description on /{name}")
        return values[0].string_value

    def verify_fake(self):
        """Verify either supported offline runtime, before any scene write."""
        from controller_manager_msgs.srv import ListHardwareComponents
        import rclpy
        mode=self.discover_graph_mode()
        if mode is None:
            nodes=self.node.get_node_names_and_namespaces()
            raise RuntimeError("AT3 cannot identify the Robot 1 planning runtime. "
                "Expected one /move_group and the two dedicated reachability publishers, "
                "or one verified fake-hardware controller manager. "
                f"Discovered nodes: {nodes}. Use the painting app's Robot 1 reachability launch.")
        if self.runtime_mode is not None and mode!=self.runtime_mode:
            raise RuntimeError("AT3 planning runtime changed during analysis")
        if mode=="fake_hardware":
            verify_fake_hardware_components(self.call(self.hardware_client,ListHardwareComponents.Request()).component)
        else:
            models=[self.read_description(name) for name in ("move_group",*OFFLINE_PUBLISHERS)]
            frames=check_offline_models(models)
            if self.runtime_mode is not None and models!=self.offline_models:
                raise RuntimeError("Hardware-free Robot 1 model changed during AT3")
            self.offline_models=models
            self.identity_frames=frames
        if self.discover_graph_mode(allow_missing=False)!=mode:
            raise RuntimeError("Robot 1 planning graph changed during AT3 verification")
        self.runtime_mode=mode

    def check_product(self,obj,matrix):
        check_product(obj,self.vertices,self.faces,matrix,getattr(self,"identity_frames",(FRAME,)))

    def parallel_context(self):
        """Read-only fingerprint of the current planning model and scene.
        
        Workers may not substitute a default scene for the original. They
        must independently match parameters, background, and all joint state.
        """
        from rcl_interfaces.srv import ListParameters, GetParameters
        self.verify()
        if self.runtime_mode!="hardware_free":
            raise RuntimeError("Parallel AT3 requires dedicated hardware-free planning")
        client=self.node.create_client(ListParameters,self.namespace+"/move_group/list_parameters")
        try:
            req=ListParameters.Request(); req.depth=0
            names=sorted(self.call(client,req).result.names)
        finally:
            self.node.destroy_client(client)
        if not names or len(names)!=len(set(names)) or "robot_description" not in names:
            raise RuntimeError("Cannot fingerprint MoveIt parameters")
        client=self.node.create_client(GetParameters,self.namespace+"/move_group/get_parameters")
        try:
            values=[]
            for start in range(0,len(names),128):
                req=GetParameters.Request(); req.names=names[start:start+128]
                response=self.call(client,req).values
                if len(response)!=len(req.names):
                    raise RuntimeError("Incomplete MoveIt parameter fingerprint")
                values.extend(response)
        finally:
            self.node.destroy_client(client)
        digest=parameter_fingerprint(names,values)
        self.verify()
        return dict(model_sha256=digest,
                    background=self.background, joints=self.arm.tolist(),
                    mode=self.runtime_mode)

    def read(self):
        from moveit_msgs.msg import PlanningSceneComponents as C
        from moveit_msgs.srv import GetPlanningScene
        req=GetPlanningScene.Request()
        req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|
            C.WORLD_OBJECT_GEOMETRY|C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|
            C.LINK_PADDING_AND_SCALING)
        return self.call(self.get_client,req).scene

    @staticmethod
    def arm_state(scene):
        s=scene.robot_state.joint_state
        if len(s.name)!=len(s.position) or len(set(s.name))!=len(s.name):
            raise RuntimeError("Invalid planning scene robot state")
        q=np.asarray([s.position[list(s.name).index(j)] for j in JOINTS],float)
        if not np.isfinite(q).all():
            raise RuntimeError("Invalid robot state")
        return q

    @staticmethod
    def fingerprint(scene):
        acm=scene.allowed_collision_matrix
        if (any(acm.default_entry_values)
                or (MESH_ID in acm.entry_names and any(acm.entry_values[list(acm.entry_names).index(MESH_ID)].enabled))):
            raise RuntimeError("Product collision exemptions are present")
        if any(o.object.id==MESH_ID for o in scene.robot_state.attached_collision_objects):
            raise RuntimeError("Product must not be attached to the robot")
        result=scene_fingerprints(scene)
        result.pop("world object "+MESH_ID,None)
        return result

    def check_background(self,scene):
        if self.fingerprint(scene)!=self.background or not np.allclose(self.arm_state(scene),self.arm,atol=1e-6,rtol=0):
            raise RuntimeError("Robot state or unrelated collision scene changed during AT3")

    def apply(self,obj):
        from moveit_msgs.srv import ApplyPlanningScene
        req=ApplyPlanningScene.Request()
        req.scene.is_diff=True
        req.scene.robot_state.is_diff=True
        req.scene.world.collision_objects=[obj]
        if not self.call(self.apply_client,req).success:
            raise RuntimeError("MoveIt rejected the product scene change")

    def build(self,matrix):
        from geometry_msgs.msg import Point,Pose
        from shape_msgs.msg import Mesh,MeshTriangle
        from moveit_msgs.msg import CollisionObject
        obj=CollisionObject()
        obj.header.frame_id=self.frame; obj.id=MESH_ID; obj.operation=CollisionObject.ADD
        if hasattr(obj,"pose"): obj.pose.orientation.w=1.
        mesh=Mesh()
        mesh.vertices=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in self.vertices]
        mesh.triangles=[MeshTriangle(vertex_indices=[int(i) for i in f]) for f in self.faces]
        p=Pose(); q=Rotation.from_matrix(matrix[:3,:3]).as_quat()
        p.position.x,p.position.y,p.position.z=map(float,matrix[:3,3])
        p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w=map(float,q)
        obj.meshes=[mesh]; obj.mesh_poses=[p]
        return obj

    def place(self,matrix):
        self.verify_fake()
        t=rigid(matrix)
        live=self.read(); self.check_background(live)
        previous=product_object(live)
        if self.target is not None:
            self.check_product(previous,self.target)
        elif self.original_product is not None:
            self.check_product(previous,self.base)
        elif previous is not None:
            raise RuntimeError("Unexpected external product appeared")
        if previous is not None and np.allclose(t,self.target if self.target is not None else self.base,
                                                atol=1e-10,rtol=0):
            self.target=t
            self.verify()
            return
        self.dirty=True
        self.target=t
        self.apply(self.build(t))
        self.verify()

    def verify(self):
        self.verify_fake()
        live=self.read(); self.check_background(live)
        self.check_product(product_object(live),self.target)

    def restore(self):
        if not self.dirty: return
        from moveit_msgs.msg import CollisionObject
        self.verify_fake()
        live=self.read()
        # Never overwrite an unrelated external product; if it was replaced,
        # fail loudly and leave the operator to inspect the scene.
        obj=product_object(live)
        if obj is not None:
            try:
                self.check_product(obj,self.target)
            except RuntimeError:
                if self.original_product is None: raise
                self.check_product(obj,self.base)
        if self.original_product is None:
            restore=CollisionObject(); restore.id=MESH_ID; restore.header.frame_id=self.frame
            restore.operation=CollisionObject.REMOVE
        else:
            restore=copy.deepcopy(self.original_product); restore.operation=CollisionObject.ADD
        self.apply(restore)
        live=self.read(); restored=product_object(live)
        if self.original_product is None:
            if restored is not None: raise RuntimeError("Temporary product removal not verified")
        else:
            self.check_product(restored,self.base)
        self.dirty=False
        self.check_background(live)


class StationaryAnalysisScene(Session):
    """AT2/AT3 targets are supplied explicitly by the parent process."""
    def check_initial_product(self):
        check_analysis_initial_product(self, "AT2/AT3")


def respond(ok,error=None,mode=None,**extra):
    print("AT3_SCENE_JSON="+json.dumps(dict(ok=ok,error=error,mode=mode,**extra)),flush=True)


def main():
    import rclpy
    import os
    scene_type=StationaryAnalysisScene
    if os.environ.get("OPENARMX_ANALYSIS_ROBOT") in ("robot2","robot3") and os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Scoped collision scene requires localhost isolation")
    if os.environ.get("OPENARMX_ANALYSIS_ROBOT")=="robot2":
        from Robot2_ATX_Scene import Robot2Scene
        scene_type=Robot2Scene
    elif os.environ.get("OPENARMX_ANALYSIS_ROBOT")=="robot3":
        from Robot3_ATX_Scene import Robot3Scene
        scene_type=Robot3Scene
    rclpy.init()
    node=rclpy.create_node("at3_collision_scene")
    session=None
    try:
        with np.load(sys.argv[1],allow_pickle=False) as data:
            session=scene_type(node,data["vertices"],data["faces"],data["base"])
        respond(True,mode=session.runtime_mode)
        for line in sys.stdin:
            request=json.loads(line)
            action=request.get("action")
            try:
                if action=="place": session.place(request["matrix"])
                elif action=="verify": session.verify()
                elif action=="parallel_context":
                    respond(True,context=session.parallel_context())
                    continue
                elif action=="ranking_context":
                    session.verify()
                    respond(True,robot_description=session.read_description("move_group"),joints=session.arm.tolist())
                    continue
                elif action=="moving_side_preflight":
                    from AT2_Moving_Side import preflight
                    deadline=time.monotonic()+1700.
                    marker=Path(request["stop_marker"])
                    def stop():
                        if marker.exists() or time.monotonic()>=deadline:
                            raise TimeoutError("Moving side AT2 cancelled or budget exhausted")
                    plan=preflight(session,request,stop)
                    respond(True,plan=plan)
                    continue
                elif action=="restore":
                    session.restore(); respond(True); break
                else: raise ValueError("Invalid scene operation")
                respond(True)
            except Exception as exc:
                respond(False,str(exc))
        return 0
    except Exception as exc:
        respond(False,str(exc)); return 1
    finally:
        try:
            if session is not None: session.restore()
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__=="__main__":
    sys.exit(main())

