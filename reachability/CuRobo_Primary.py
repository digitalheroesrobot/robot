"""cuRobo-first complete-stroke planning for validated stationary analysis.

Proposals are never execution commands. The original MoveIt scene and original
painting/dynamics checks remain authoritative. This module has no ROS import
at module load time, so its numerical admission contracts can be tested offline.
"""
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from AT3_CuRobo import BASE, TIP, JOINTS
from AT3_Proposal import try_proposal

APP=Path(__file__).resolve().parents[1]/"openarmx-painting-robot"
if str(APP) not in sys.path:sys.path.insert(0,str(APP))

OPTIONAL_ERRORS=(OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError,ArithmeticError,ImportError,AttributeError)


def transfer_knots(model,start,goal,proposal):
    """Require exact endpoints, finite values and all original URDF bounds."""
    if proposal is None:return None
    q=np.asarray(proposal,float)
    a=np.asarray(start,float);b=np.asarray(goal,float)
    if (q.ndim!=2 or q.shape[1]!=7 or not 2<=len(q)<=30000
            or a.shape!=(7,) or b.shape!=(7,) or not np.isfinite(q).all()
            or not np.isfinite([a,b]).all()
            or np.any(q<model.lower) or np.any(q>model.upper)
            or np.any(a<model.lower) or np.any(a>model.upper)
            or np.any(b<model.lower) or np.any(b>model.upper)):
        return None
    if np.max(np.abs(q[0]-a))>1e-5 or np.max(np.abs(q[-1]-b))>1e-5:return None
    # Include exact endpoints in the original dense collision validation.
    return np.vstack([a,q,b])


def matrix_pose(pose):
    q=np.array([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])
    xyz=np.array([pose.position.x,pose.position.y,pose.position.z])
    if not np.isfinite(np.r_[xyz,q]).all() or abs(np.linalg.norm(q)-1.)>1e-5:
        raise ValueError("Invalid product collision pose")
    out=np.eye(4);out[:3,:3]=Rotation.from_quat(q).as_matrix();out[:3,3]=xyz
    return out


def product_mesh(node):
    """Read optional GPU screening geometry from the current MoveIt scene.

    Only an unambiguous base-frame mesh is mirrored; otherwise use kinematic
    proposals. MoveIt still checks all other scene objects and attached bodies.
    """
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents
    req=GetPlanningScene.Request()
    req.components.components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    scene=node.call(node.get_scene,req,timeout=node.args.service_timeout).scene
    objs=[obj for obj in scene.world.collision_objects if obj.id=="pump_collision"]
    if len(objs)!=1:raise ValueError("Verified base-frame product mesh unavailable")
    obj=objs[0]
    if (obj.header.frame_id!=BASE or len(obj.meshes)!=1 or len(obj.mesh_poses)!=1
            or obj.primitives or obj.planes):
        raise ValueError("Product geometry cannot be mirrored in GPU planner")
    mesh=obj.meshes[0]
    v=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
    f=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
    if (v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v)):
        raise ValueError("Invalid scene mesh")
    mat=matrix_pose(obj.mesh_poses[0])
    if hasattr(obj,"pose"):mat=matrix_pose(obj.pose)@mat
    pose=np.r_[mat[:3,3],Rotation.from_matrix(mat[:3,:3]).as_quat()[[3,0,1,2]]]
    return v,f,pose.tolist()


class Primary:
    def __init__(self,node,current,description):
        self.node=node;self.session=None;self.active=False
        self.pose=None;self.model=node.axial_model
        self.log=node.get_logger().info
        from core.at3_curobo import Session,interpreter
        from Reachability_Search import left_positions
        if (node.args.frame!=BASE or os.environ.get("OPENARMX_CUROBO_PRIMARY","1")=="0"
                or getattr(node.args,"fixed_x_paint_speed_mm_s",None) is None):
            self.log("[CUROBO PRIMARY] CPU / original planning selected")
            return
        python=interpreter(Path(__file__).parent)
        if python is None:
            self.log("[CUROBO PRIMARY] CPU fallback: GPU environment disabled or missing")
            return
        stop=lambda: bool(node.args.stop_file and os.path.exists(node.args.stop_file))
        shared=os.environ.get("OPENARMX_CUROBO_SESSION_DIR")
        try:
            if shared:
                self.session=Session.attach(shared,description,self.log,stop)
                import json
                self.pose=json.loads(os.environ.get("OPENARMX_CUROBO_PRODUCT_POSE","null"))
                self.log("[CUROBO PRIMARY] Reusing initialized AT3 GPU worker")
            else:
                vertices,faces=[],[]
                collision=False
                if os.environ.get("OPENARMX_CUROBO_ROBOT_CONFIG"):
                    try:
                        vertices,faces,self.pose=product_mesh(node);collision=True
                    except OPTIONAL_ERRORS as exc:
                        self.log(f"[CUROBO PRIMARY] GPU collision screening unavailable: {exc}; original scene retained")
                self.session=Session(python,Path(__file__).parent,
                    dict(robot_description=description,joints=left_positions(current)),vertices,faces,
                    self.log,stop,allow_collision=collision)
            self.log("[CUROBO PRIMARY] GPU-first complete-stroke and transfer planner enabled")
        except OPTIONAL_ERRORS as exc:
            self.log(f"[CUROBO PRIMARY] GPU initialization failed: {exc}; original planning retained")
            self.close()

    def close(self):
        if self.session is not None:
            self.session.close();self.session=None

    def try_stroke(self,current,targets):
        if self.session is None:return None
        from Reachability_Search import left_positions
        p=np.asarray([[t.x,t.y,t.z] for t in targets],float)
        rot=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
        seed=left_positions(current)
        limit=float(self.node.args.orientation_limit_deg)
        # Start with the exact recorded tool orientation, then a bounded
        # coherent roll recovery within the existing permitted roll range.
        angles=[0.]
        if limit>0:angles.extend([min(45.,limit),-min(45.,limit)])
        begin=time.perf_counter()
        for roll in angles:
            self.node.check_stop()
            r=rot@Rotation.from_euler("z",roll,degrees=True).as_matrix()
            try:
                data=self.session.request("propose",positions=p.tolist(),orientations=r.tolist(),
                    start=list(seed),product_pose=self.pose)
                self.log(f"[CUROBO PRIMARY] {data['method']} rows {targets[0].row_index}-{targets[-1].row_index}; "
                         f"roll={roll:.1f}; GPU={data['seconds']:.3f}s; "
                         f"GPU collision screening={bool(data.get('collision_proposal'))}; not validated")
                if data["joints"] is None:continue
                q=np.asarray(data["joints"],float)
                if q.shape!=(len(targets),7) or not np.isfinite(q).all():continue
                hints={str(t.row_index):a.tolist() for t,a in zip(targets,q)}
                self.active=True
                try:
                    certified=try_proposal(self.node,current,targets,hints,rolls=[roll]*len(targets))
                finally:
                    self.active=False
                if certified:
                    self.log(f"[CUROBO PRIMARY] Original full preflight passed in {time.perf_counter()-begin:.3f}s")
                    return certified
            except OPTIONAL_ERRORS as exc:
                self.log(f"[CUROBO PRIMARY] GPU proposal unavailable: {exc}; original planner retained")
                if self.session is not None and not getattr(self.session,"owner",True):
                    try:(self.session.dir/"primary-failed").touch()
                    except OSError:pass
                self.close()
                break
        self.node.check_stop()
        self.log("[CUROBO PRIMARY] No certified GPU stroke; original recovery hierarchy retained")
        return None

    def transfer(self,start,goal):
        """Called only from a GPU-proposed stroke's existing approach planner."""
        if not self.active or self.session is None:return None
        from Reachability_Search import left_positions
        a,b=left_positions(start),left_positions(goal)
        try:
            data=self.session.request("transfer",start=list(a),goal=list(b),product_pose=self.pose)
            self.node.check_stop()
            q=transfer_knots(self.model,a,b,data["joints"])
            if q is None:return None
            self.log(f"[CUROBO PRIMARY] Joint transfer proposal in {data['seconds']:.3f}s; not validated")
            return self.node.preview_trajectory(q,[0.]*len(q))
        except OPTIONAL_ERRORS as exc:
            self.log(f"[CUROBO PRIMARY] GPU transfer unavailable: {exc}; MoveIt retained")
            return None
