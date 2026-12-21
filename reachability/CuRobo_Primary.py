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
from CuRobo_Search import allowed_rolls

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
        step=float(getattr(self.node.args,"orientation_step_deg",15.))
        angles=allowed_rolls(limit,step,getattr(self.node.args,"max_candidates",24))
        begin=time.perf_counter()
        request=dict(positions=p.tolist(),orientations=rot.tolist(),start=list(seed),product_pose=self.pose)
        def certify(joints,rolls,method,seconds,collision=False):
            self.node.check_stop()
            q=np.asarray(joints,float)
            if q.shape!=(len(targets),7) or not np.isfinite(q).all():return None
            self.log(f"[CUROBO PRIMARY] {method} rows {targets[0].row_index}-{targets[-1].row_index}; "
                     f"roll range={min(rolls):.1f}..{max(rolls):.1f}; search={seconds:.3f}s; "
                     f"GPU collision screening={collision}; not validated")
            hints={str(t.row_index):a.tolist() for t,a in zip(targets,q)}
            self.active=True
            try:
                result=try_proposal(self.node,current,targets,hints,rolls=rolls)
            finally:
                self.active=False
            if result:self.log(f"[CUROBO PRIMARY] Original full preflight passed in {time.perf_counter()-begin:.3f}s")
            return result
        try:
            # First preserve exact input orientation; expand only when required.
            for grid in ([0.],angles) if len(angles)>1 else ([0.],):
                self.node.check_stop()
                info=self.session.request("search",rolls=grid,**request)
                self.node.check_stop()
                self.log(f"[CUROBO PRIMARY] GPU batched {len(grid)} rolls x {len(targets)} waypoints "
                         f"in {info['seconds']:.3f}s; complete graph proposals={len(info['candidates'])}")
                for d in info["diagnostics"]:
                    self.log(f"[CUROBO PRIMARY] roll={d['roll']}: IK rows={d['ik_rows']}/{d['rows']}; "
                             f"solutions={d['ik_solutions']}; continuous prefix={d['longest_prefix']}/{d['rows']}; "
                             f"missing local rows={d['missing_rows'][:12]}")
                for c in info["candidates"]:
                    result=certify(c["joints"],c["rolls"],c["method"],info["seconds"])
                    if result:return result
                # Cartesian optimization is costlier: run only after broad IK search.
                if grid!=angles:continue
                # Try bounded surface alternatives before expensive exact-
                # pose Cartesian optimization, which cannot fill missing IK rows.
                surface=self.try_surface(current,targets,angles=angles,diagnostics=info["diagnostics"])
                if surface:return surface
                if self.session is None:return None
                shifted=self.try_standoff(current,targets,angles)
                if shifted:return shifted
                for c in info["cartesian_seeds"]:
                    self.node.check_stop()
                    roll=c["roll"];r=rot@Rotation.from_euler("z",roll,degrees=True).as_matrix()
                    data=self.session.request("propose",**{**request,"orientations":r.tolist(),
                        "first":c["first"],"cartesian_only":True})
                    if data["joints"] is None:
                        self.log(f"[CUROBO PRIMARY] Cartesian roll={roll}: {data.get('diagnostics',{})}")
                        continue
                    result=certify(data["joints"],[roll]*len(targets),data["method"],data["seconds"],
                                   bool(data.get("collision_proposal")))
                    if result:return result
        except OPTIONAL_ERRORS as exc:
            self.log(f"[CUROBO PRIMARY] GPU proposal unavailable: {exc}; original planner retained")
            if self.session is not None and not getattr(self.session,"owner",True):
                try:(self.session.dir/"primary-failed").touch()
                except OSError:pass
            self.close()
        self.node.check_stop()
        self.log("[CUROBO PRIMARY] No certified GPU stroke; original recovery hierarchy retained")
        return None

    def try_surface(self,current,targets,anchors=None,angles=None,diagnostics=None):
        if self.session is None:return None
        from CuRobo_Surface_Admission import surface_context,try_surface_proposal
        from Reachability_Search import left_positions
        context=surface_context(self.node,targets,anchors)
        if context is None:return None
        if angles is None:
            angles=allowed_rolls(self.node.args.orientation_limit_deg,
                self.node.args.orientation_step_deg,self.node.args.max_candidates)
        request=dict(**context,positions=[[t.x,t.y,t.z] for t in targets],
            start=list(left_positions(current)),rolls=angles)
        from Compute_Backend import configured_mode
        from Surface_Dispatch import decide_surface,dispatch_surface,local_surface_candidate
        decision=decide_surface(context,diagnostics,mode=configured_mode(),gpu_available=True)
        self.log(f"[COMPUTE DISPATCH] surface order={' -> '.join(decision.order)}; "
                 f"{decision.reason}; CPU proposal budget={decision.cpu_budget_s:.3f}s")
        def cpu():
            try:
                candidate=local_surface_candidate(self.node,targets,context,left_positions(current),decision.cpu_budget_s)
                if candidate is None:return None
                # CPU candidate uses exactly the same independent admission as GPU.
                # Avoid sending a CPU local approach back to the GPU.
                result=try_surface_proposal(self.node,current,targets,candidate,context)
                if result:self.log("[CUROBO SURFACE] CPU local proposal passed original full preflight")
                return result
            except OPTIONAL_ERRORS as exc:
                self.node.check_stop()
                self.log(f"[COMPUTE DISPATCH] CPU local probe unavailable: {exc}")
                return None
        def gpu_search():
            for stage in (0,1):
                self.node.check_stop()
                data=self.session.request("surface",stage=stage,**request)
                self.node.check_stop()
                d=data["diagnostics"]
                self.log(f"[CUROBO SURFACE] stage={stage}; {data['pose_hypotheses']} pose hypotheses; "
                         f"{data['searched_rows']} rows searched; {data['seconds']:.3f}s; "
                         f"IK rows={d['ik_rows']}/{d['rows']}; prefix={d['longest_prefix']}/{d['rows']}; "
                         f"missing={d['missing_rows'][:16]}; complete={len(data['candidates'])}; anchors={len(context['anchors'])}")
                for index,proposal in enumerate(data["candidates"]):
                    self.active=True
                    try:
                        result=try_surface_proposal(self.node,current,targets,proposal,context,
                            allow_dynamic_recovery=(stage==1 and index==0 and not context["anchors"]))
                    finally:
                        self.active=False
                    if result:
                        self.log("[CUROBO SURFACE] Original surface, collision and dynamic preflight passed")
                        return result
            return None
        def gpu():
            try:return gpu_search()
            except OPTIONAL_ERRORS as exc:
                self.node.check_stop()
                self.log(f"[COMPUTE DISPATCH] GPU surface search unavailable: {exc}")
                if self.session is not None and not getattr(self.session,"owner",True):
                    try:(self.session.dir/"primary-failed").touch()
                    except OSError:pass
                self.close()
                return None
        result,backend,_=dispatch_surface(decision,cpu,gpu,self.log)
        return result

    def try_standoff(self,current,targets,angles):
        # Preserve the original common axial advance fallback for rows that
        # do not have a complete approved surface-alternative context.
        from Standoff_Search import offset_candidates,shifted_targets
        from Reachability_Search import left_positions
        bounds=getattr(self.node,"standoff_bounds",None)
        if not isinstance(bounds,dict):return None
        blocked=set(getattr(self.node,"fixed_x_internal_rows",set()))
        if any(t.row_index in blocked for t in targets):return None
        limit=min((bounds.get(t.row_index,0.) for t in targets),default=0.)
        if limit<=1e-8:return None
        from CuRobo_Surface_Admission import surface_context
        if surface_context(self.node,targets) is not None:return None
        began=time.monotonic()
        for advance in offset_candidates(limit):
            if time.monotonic()-began>25.:break
            self.node.check_stop()
            poses=shifted_targets(targets,advance)
            r=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in poses]).as_matrix()
            data=self.session.request("search",positions=[[t.x,t.y,t.z] for t in poses],
                orientations=r.tolist(),start=list(left_positions(current)),product_pose=self.pose,rolls=angles)
            self.log(f"[CUROBO STANDOFF] approved common advance {advance*1000:.3f} mm; "
                     f"complete proposals={len(data['candidates'])}")
            for c in data["candidates"]:
                hints={str(t.row_index):q for t,q in zip(targets,c["joints"])}
                self.active=True
                try:
                    result=try_proposal(self.node,current,targets,hints,rolls=c["rolls"],advance=advance)
                finally:
                    self.active=False
                if result:return result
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
