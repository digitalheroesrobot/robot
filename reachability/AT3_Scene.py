#!/usr/bin/env python3
"""Temporary Robot 1 collision-scene transaction for offline AT3 planning.

Only active verified fake hardware is allowed. No action clients, robot motion,
controller writes, ACM changes or non-product object edits are used.
"""
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-control/scripts"))
from openarmx_validated_painting import (FRAME, MESH_ID, JOINTS, compare_meshes,
    scene_fingerprints, verify_fake_hardware_components)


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


def check_product(obj,vertices,faces,matrix):
    if (obj is None or obj.header.frame_id!=FRAME or len(obj.meshes)!=1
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


class Session:
    def __init__(self,node,vertices,faces,base):
        from moveit_msgs.srv import GetPlanningScene,ApplyPlanningScene
        from controller_manager_msgs.srv import ListHardwareComponents
        self.node=node
        self.vertices,self.faces=validate_mesh(vertices,faces)
        self.base=rigid(base)
        self.get_client=node.create_client(GetPlanningScene,"/get_planning_scene")
        self.apply_client=node.create_client(ApplyPlanningScene,"/apply_planning_scene")
        self.hardware_client=node.create_client(ListHardwareComponents,"/controller_manager/list_hardware_components")
        self.dirty=False
        self.target=None
        self.verify_fake()
        self.original=self.read()
        self.original_product=copy.deepcopy(product_object(self.original))
        self.background=self.fingerprint(self.original)
        self.arm=self.arm_state(self.original)
        if self.original_product is not None:
            check_product(self.original_product,self.vertices,self.faces,self.base)

    def call(self,client,request):
        import rclpy
        if not client.wait_for_service(timeout_sec=6.):
            raise RuntimeError(f"Service unavailable: {client.srv_name}")
        future=client.call_async(request)
        rclpy.spin_until_future_complete(self.node,future,timeout_sec=15.)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service timeout: {client.srv_name}")
        return future.result()

    def verify_fake(self):
        from controller_manager_msgs.srv import ListHardwareComponents
        import rclpy
        deadline=time.monotonic()+5.
        while True:
            names=self.node.get_node_names_and_namespaces()
            counts=[names.count((n,"/")) for n in ("move_group","controller_manager")]
            if any(c>1 for c in counts):
                raise RuntimeError("Duplicate MoveIt/controller manager nodes; AT3 blocked")
            if counts==[1,1]: break
            if time.monotonic()>=deadline:
                raise RuntimeError("AT3 requires a unique Robot 1 fake-hardware planning runtime")
            rclpy.spin_once(self.node,timeout_sec=.1)
        verify_fake_hardware_components(self.call(self.hardware_client,ListHardwareComponents.Request()).component)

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
        obj.header.frame_id=FRAME; obj.id=MESH_ID; obj.operation=CollisionObject.ADD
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
            check_product(previous,self.vertices,self.faces,self.target)
        elif self.original_product is not None:
            check_product(previous,self.vertices,self.faces,self.base)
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
        check_product(product_object(live),self.vertices,self.faces,self.target)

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
                check_product(obj,self.vertices,self.faces,self.target)
            except RuntimeError:
                if self.original_product is None: raise
                check_product(obj,self.vertices,self.faces,self.base)
        if self.original_product is None:
            restore=CollisionObject(); restore.id=MESH_ID; restore.header.frame_id=FRAME
            restore.operation=CollisionObject.REMOVE
        else:
            restore=copy.deepcopy(self.original_product); restore.operation=CollisionObject.ADD
        self.apply(restore)
        live=self.read(); restored=product_object(live)
        if self.original_product is None:
            if restored is not None: raise RuntimeError("Temporary product removal not verified")
        else:
            check_product(restored,self.vertices,self.faces,self.base)
        self.dirty=False
        self.check_background(live)


def respond(ok,error=None):
    print("AT3_SCENE_JSON="+json.dumps(dict(ok=ok,error=error)),flush=True)


def main():
    import rclpy
    rclpy.init()
    node=rclpy.create_node("at3_collision_scene")
    session=None
    try:
        with np.load(sys.argv[1],allow_pickle=False) as data:
            session=Session(node,data["vertices"],data["faces"],data["base"])
        respond(True)
        for line in sys.stdin:
            request=json.loads(line)
            action=request.get("action")
            try:
                if action=="place": session.place(request["matrix"])
                elif action=="verify": session.verify()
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
