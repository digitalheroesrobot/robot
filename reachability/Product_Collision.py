"""Register the loaded CAD product in an explicitly authorized RViz simulation.

No robot commands, controller changes, ACM edits or removal of other objects.
Factory World is a configured layout, not the MoveIt model's local world.
Register the product in the selected robot's local planning frame.
"""
import argparse
import math
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

OBJECT_ID = "pump_collision"


def rigid(value):
    m=np.asarray(value,dtype=float)
    if (m.shape!=(4,4) or not np.all(np.isfinite(m))
            or not np.allclose(m[3],[0,0,0,1],atol=1e-8,rtol=0)
            or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-6,rtol=0)
            or not np.isclose(np.linalg.det(m[:3,:3]),1.,atol=1e-6,rtol=0)):
        raise ValueError("Invalid rigid product/frame transform")
    return m


def geometry(vertices, faces, scale):
    v=np.asarray(vertices,dtype=float)
    f=np.asarray(faces)
    if (not math.isfinite(scale) or scale<=0 or v.ndim!=2 or v.shape[1]!=3
            or len(v)<3 or not np.all(np.isfinite(v)) or f.ndim!=2 or f.shape[1]!=3
            or not len(f) or not np.issubdtype(f.dtype,np.integer)
            or np.min(f)<0 or np.max(f)>=len(v)):
        raise ValueError("Invalid product collision mesh or CAD units")
    v=v*scale
    if not np.all(np.isfinite(v)) or not np.any(np.ptp(v,axis=0)>0):
        raise ValueError("Invalid scaled collision mesh")
    return v,f.astype(np.int64,copy=False)


def pose_matrix(position, orientation, allow_zero=False):
    xyz=np.asarray([position.x,position.y,position.z],dtype=float)
    q=np.asarray([orientation.x,orientation.y,orientation.z,orientation.w],dtype=float)
    if allow_zero and np.all(xyz==0.) and np.all(q==0.):
        return np.eye(4)
    if not np.all(np.isfinite(np.r_[xyz,q])) or not np.isclose(np.linalg.norm(q),1.,atol=1e-5):
        raise ValueError("Invalid planning scene pose")
    m=np.eye(4)
    m[:3,:3]=Rotation.from_quat(q).as_matrix()
    m[:3,3]=xyz
    return m


def frame_transform(scene,target,source,lookup):
    target,source=target.lstrip("/"),source.lstrip("/")
    if target==source:
        return np.eye(4)
    graph={}
    for item in getattr(scene,"fixed_frame_transforms",[]):
        parent=item.header.frame_id.lstrip("/")
        child=item.child_frame_id.lstrip("/")
        m=pose_matrix(item.transform.translation,item.transform.rotation)
        graph.setdefault(child,[]).append((parent,m))
        graph.setdefault(parent,[]).append((child,np.linalg.inv(m)))
    pending=[(source,np.eye(4))]
    seen={source}
    while pending:
        name,m=pending.pop(0)
        if name==target:
            return m
        for neighbor,edge in graph.get(name,[]):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append((neighbor,edge@m))
    item=lookup(target,source)
    if item is None:
        raise ValueError(f"Product collision frame transform unavailable: {source} -> {target}")
    return pose_matrix(item.transform.translation,item.transform.rotation)


def pose_matches(a,b):
    return (np.linalg.norm(a[:3,3]-b[:3,3])<=.001 and
            (Rotation.from_matrix(a[:3,:3]).inv()*Rotation.from_matrix(b[:3,:3])).magnitude()
            <=math.radians(.1))


def same_mesh_geometry(a_v,a_f,b_v,b_f):
    """Compare triangles even if MoveIt welds/reorders mesh vertices."""
    if len(a_f)!=len(b_f) or not len(a_f):
        return False
    if (a_v.shape==b_v.shape and np.allclose(a_v,b_v,rtol=0.,atol=1e-8)
            and np.array_equal(a_f,b_f)):
        return True
    def canonical(v,f):
        if (v.ndim!=2 or v.shape[1]!=3 or not np.all(np.isfinite(v))
                or f.ndim!=2 or f.shape[1]!=3 or np.min(f)<0 or np.max(f)>=len(v)):
            raise ValueError("Invalid collision mesh received from MoveIt")
        tri=v[f]
        # Quantize only at 10 nm for matching readback; no geometry changes.
        q=np.rint(tri/1e-8).astype(np.int64)
        order=np.lexsort((q[:,:,2],q[:,:,1],q[:,:,0]),axis=1)
        flat=np.take_along_axis(q,order[:,:,None],axis=1).reshape(-1,9)
        return flat[np.lexsort(flat[:,::-1].T)]
    return np.array_equal(canonical(a_v,a_f),canonical(b_v,b_f))


def registered_product_matches(scene, vertices, faces, expected, frame, lookup):
    matches=[o for o in scene.world.collision_objects if o.id==OBJECT_ID]
    if len(matches)!=1:
        return False
    obj=matches[0]
    if (len(obj.meshes)!=1 or len(obj.mesh_poses)!=1
            or getattr(obj,"primitives",[]) or getattr(obj,"planes",[])):
        return False
    mesh=obj.meshes[0]
    if len(mesh.triangles)!=len(faces):
        return False
    stored_v=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],dtype=float)
    stored_f=np.asarray([list(t.vertex_indices) for t in mesh.triangles],dtype=np.int64)
    if not same_mesh_geometry(stored_v,stored_f,vertices,faces):
        return False
    p=obj.mesh_poses[0]
    local=pose_matrix(p.position,p.orientation)
    if hasattr(obj,"pose"):
        local=pose_matrix(obj.pose.position,obj.pose.orientation,allow_zero=True)@local
    actual=frame_transform(scene,frame,obj.header.frame_id,lookup)@local
    return pose_matches(actual,expected)


def synchronize(read,apply,make,lookup,vertices,faces,world,robot,frame):
    """Register and verify the exact product-to-selected-robot pose.

    Robot Settings defines the factory World layout. Reachability uses a
    single local MoveIt model (whose URDF world-to-base joint may be identity).
    Never interpret factory World coordinates in that local ROS world.
    The bridge has already transformed the CAD pose into the selected base;
    this same transform is used by Cartesian_Analysis and exported TCP poses.
    """
    world,robot=rigid(world),rigid(robot)
    if not str(frame).strip().lstrip("/"):
        raise ValueError("Missing selected robot planning frame")
    before=read()
    if registered_product_matches(before,vertices,faces,robot,frame,lookup):
        return "already registered"
    # Use the waypoint planner's frame, not a different World convention.
    obj=make(vertices,faces,robot,frame)
    apply(obj)
    after=read()
    if not registered_product_matches(after,vertices,faces,robot,frame,lookup):
        raise RuntimeError("Product collision registration not verified in selected robot base; "
                           "check competing mesh publishers")
    return "registered and verified"


def make_ros_object(vertices,faces,transform,frame):
    from geometry_msgs.msg import Point,Pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import Mesh,MeshTriangle
    obj=CollisionObject()
    obj.header.frame_id=frame
    obj.id=OBJECT_ID
    obj.operation=CollisionObject.ADD
    mesh=Mesh()
    mesh.vertices=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in vertices]
    mesh.triangles=[MeshTriangle(vertex_indices=[int(i) for i in face]) for face in faces]
    obj.meshes=[mesh]
    if hasattr(obj,"pose"):
        obj.pose.orientation.w=1.
    p=Pose()
    p.position.x,p.position.y,p.position.z=map(float,transform[:3,3])
    p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w=map(float,Rotation.from_matrix(transform[:3,:3]).as_quat())
    obj.mesh_poses=[p]
    return obj


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("payload")
    parser.add_argument("--idle-simulation",action="store_true",required=True,
                        help="Operator authorized this idle RViz simulation scene update")
    args=parser.parse_args(argv)
    with np.load(args.payload,allow_pickle=False) as data:
        vertices,faces=geometry(data["vertices"],data["faces"],float(data["scale"]))
        world,robot=rigid(data["world"]),rigid(data["robot"])
        frame=str(data["frame"].item())
    if not frame:
        raise ValueError("Missing planning frame")
    import rclpy
    import tf2_ros
    from rclpy.time import Time
    from moveit_msgs.msg import PlanningScene,PlanningSceneComponents
    from moveit_msgs.srv import ApplyPlanningScene,GetPlanningScene
    rclpy.init()
    node=rclpy.create_node("openarmx_product_collision_registration")
    listener=None
    try:
        get=node.create_client(GetPlanningScene,"/get_planning_scene")
        update=node.create_client(ApplyPlanningScene,"/apply_planning_scene")
        for client in (get,update):
            if not client.wait_for_service(timeout_sec=2.):
                raise RuntimeError(f"MoveIt service unavailable: {client.srv_name}")
        buffer=tf2_ros.Buffer()
        listener=tf2_ros.TransformListener(buffer,node,spin_thread=False)
        def call(client,req):
            future=client.call_async(req)
            rclpy.spin_until_future_complete(node,future,timeout_sec=10.)
            if not future.done():
                raise TimeoutError(f"MoveIt service timeout: {client.srv_name}")
            return future.result()
        def read():
            request=GetPlanningScene.Request()
            request.components.components=(PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
                                           PlanningSceneComponents.TRANSFORMS)
            return call(get,request).scene
        def apply(obj):
            req=ApplyPlanningScene.Request()
            req.scene=PlanningScene()
            req.scene.is_diff=True
            req.scene.robot_state.is_diff=True
            req.scene.world.collision_objects=[obj]
            if not call(update,req).success:
                raise RuntimeError("MoveIt rejected product collision registration")
        def lookup(target,source):
            deadline=time.monotonic()+1.5
            while time.monotonic()<deadline:
                try:
                    return buffer.lookup_transform(target,source,Time())
                except tf2_ros.TransformException:
                    rclpy.spin_once(node,timeout_sec=.05)
            return None
        status=synchronize(read,apply,make_ros_object,lookup,vertices,faces,world,robot,frame)
        print(f"[PRODUCT COLLISION] {status}; configured factory World XYZ={world[:3,3].tolist()} m; "
              f"registered robot-base XYZ={robot[:3,3].tolist()} m; "
              f"mesh={len(vertices)} vertices/{len(faces)} triangles; frame={frame}",flush=True)
    finally:
        if listener is not None:
            listener.unregister()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[PRODUCT COLLISION FAILED] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
