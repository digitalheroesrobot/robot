"""Optional cuRobo v0.9.0 numerical proposal process. No ROS or execution APIs.

All results are untrusted hypotheses. The existing AT3/AT2 validator is the
only authority for geometry, collision, transfer, painting speed and dynamics.
"""
import copy
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

BASE="openarmx_body_link0"
TIP="openarmx_left_hand_tcp"
JOINTS=[f"openarmx_left_joint{i}" for i in range(1,8)]
BATCH=128


def chain_urdf(description,base=BASE,tip=TIP,joints=JOINTS):
    """Extract the exact live kinematic chain, without loading mesh assets."""
    root=ET.fromstring(description)
    by_child={j.find("child").get("link"):j for j in root.findall("joint")}
    links={l.get("name") for l in root.findall("link")}
    chain=[];link=tip
    while link!=base:
        if len(chain)>100 or link not in by_child:
            raise ValueError("Live TCP chain could not be resolved")
        joint=by_child[link];chain.append(joint)
        link=joint.find("parent").get("link")
    chain.reverse()
    if [j.get("name") for j in chain if j.get("type")!="fixed"]!=list(joints):
        raise ValueError("Unexpected Robot 1 joint chain")
    if any(j.get("type") not in ("fixed","revolute") or j.find("mimic") is not None for j in chain):
        raise ValueError("Unsupported Robot 1 joint type")
    out=ET.Element("robot",name="openarmx_at3_kinematic_proposal")
    for name in [base]+[j.find("child").get("link") for j in chain]:
        if name not in links: raise ValueError("Missing URDF link "+name)
        ET.SubElement(out,"link",name=name)
    for joint in chain:
        out.append(copy.deepcopy(joint))
    return ET.tostring(out,encoding="unicode")


def wxyz(rotations):
    q=Rotation.from_matrix(np.asarray(rotations,float)).as_quat()
    return q[..., [3,0,1,2]]


def best_connected(solutions,success,start,jump=np.deg2rad(15.)):
    """Find a continuous branch in a batched IK ladder; no validation claims."""
    q=np.asarray(solutions,float);ok=np.asarray(success,bool)
    if q.ndim!=3 or q.shape[:2]!=ok.shape or q.shape[2]!=7 or not len(q):
        raise ValueError("Invalid IK ladder shape")
    ok=ok & np.isfinite(q).all(axis=-1)
    if not ok.any(axis=1).all():return None
    cost=np.where(ok[0],np.sum((q[0]-start)**2,axis=1),np.inf)
    prev=[]
    for i in range(1,len(q)):
        delta=q[i,None,:,:]-q[i-1,:,None,:]
        edges=np.sum(delta*delta,axis=-1)
        edges=np.where((np.max(np.abs(delta),axis=-1)<=jump)&ok[i][None,:],edges,np.inf)
        trial=cost[:,None]+edges
        parent=np.argmin(trial,axis=0)
        cost=trial[parent,np.arange(len(parent))]
        if not np.isfinite(cost).any():return None
        prev.append(parent)
    j=int(np.argmin(cost));indices=[j]
    for parent in reversed(prev):
        j=int(parent[j]);indices.append(j)
    return q[np.arange(len(q)),list(reversed(indices))]


class Engine:
    def __init__(self,config,directory):
        import curobo
        import torch
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo._src.types.robot import RobotCfg
        from curobo.types import GoalToolPose, Pose, JointState
        if not str(curobo.__version__).startswith("0.9.0"):
            raise RuntimeError("AT3 requires pinned cuRobo v0.9.0, got "+str(curobo.__version__))
        if not torch.cuda.is_available():raise RuntimeError("CUDA device unavailable")
        self.torch=torch;self.GoalToolPose=GoalToolPose;self.Pose=Pose;self.JointState=JointState
        self.device="cuda:0"
        self.version=str(curobo.__version__)
        self.name=torch.cuda.get_device_name(0)
        self.start=np.asarray(config["joints"],float)
        self.base=config.get("base",BASE);self.tip=config.get("tip",TIP)
        self.names=config.get("joint_names",JOINTS)
        path=directory/"robot_chain.urdf"
        path.write_text(chain_urdf(config["robot_description"],self.base,self.tip,self.names),encoding="utf-8")
        self.robot=RobotCfg.from_basic(str(path),self.base,[self.tip])
        self.ik=InverseKinematics(InverseKinematicsCfg.create(robot=self.robot,
            max_batch_size=BATCH,num_seeds=16,position_tolerance=.0001,
            orientation_tolerance=.0017,self_collision_check=False,load_collision_spheres=False))
        self.order=self.joint_order(self.ik)
        self.planner=None
        self.collision_config=config.get("collision_config")
        self.product_mesh=config.get("product_mesh")
        self.planner_robot=self.robot
        self.collision_ready=False

    def joint_order(self,solver):
        names=list(solver.joint_names)
        if len(names)!=7 or set(names)!=set(self.names) or list(solver.tool_frames)!=[self.tip]:
            raise RuntimeError("cuRobo Robot 1 joint names or TCP frame mismatch")
        return [names.index(j) for j in self.names]

    def tensor(self,x):
        return self.torch.as_tensor(np.asarray(x),device=self.device,dtype=self.torch.float32).contiguous()

    def solve(self,p,r,seeds=1):
        p=np.asarray(p,float);r=np.asarray(r,float)
        if not len(p) or p.shape!=(len(p),3) or r.shape!=(len(p),3,3):
            raise ValueError("Invalid cuRobo target batch")
        qs=[];flags=[]
        for i in range(0,len(p),BATCH):
            pos=p[i:i+BATCH];ori=r[i:i+BATCH]
            goals=self.GoalToolPose.from_poses({self.tip:self.Pose(position=self.tensor(pos),
                quaternion=self.tensor(wxyz(ori)))},num_goalset=1)
            result=self.ik.solve_pose(goals,return_seeds=seeds)
            values=result.solution.detach().cpu().numpy().reshape(len(pos),-1,7)[:,:,self.order]
            good=result.success.detach().cpu().numpy().reshape(len(pos),-1).astype(bool)
            if values.shape[:2]!=good.shape:raise RuntimeError("Unexpected cuRobo IK output shape")
            qs.append(values);flags.append(good)
        return np.concatenate(qs),np.concatenate(flags)

    def rank(self,job):
        p=np.asarray(job["positions"],float);r=np.asarray(job["orientations"],float)
        xs=np.asarray(job["candidates"],float);axis=np.asarray(job["axis"],float)
        start=time.perf_counter()
        # Try three permissible roll hypotheses only for ranking. Each exact
        # proposal below preserves the requested full quaternion.
        roll=Rotation.from_euler("z",[0,90,-90],degrees=True).as_matrix()
        rotations=r[:,None,:,:]@roll[None,:,:,:]
        counts=[]
        for begin in range(0,len(xs),16):
            x=xs[begin:begin+16]
            targets=p[None,:,:]+(x-job["current"])[:,None,None]*axis
            n=len(p)
            points=np.broadcast_to(targets[:,:,None,:],(len(x),n,3,3)).reshape(-1,3)
            ori=np.broadcast_to(rotations[None,:,:,:,:],(len(x),n,3,3,3)).reshape(-1,3,3)
            _,success=self.solve(points,ori)
            counts.extend(success.any(axis=1).reshape(len(x),n,3).any(axis=2).sum(axis=1).tolist())
        return dict(counts=counts,seconds=time.perf_counter()-start,probes=len(p),device=self.name)

    def make_planner(self,pose):
        from curobo.motion_planner import MotionPlanner,MotionPlannerCfg
        scene=None
        if self.collision_config:
            from curobo.scene import Mesh,Scene
            if not self.product_mesh:raise RuntimeError("Product mesh unavailable for GPU collision proposal")
            scene=Scene(mesh=[Mesh(name="pump_collision",file_path=self.product_mesh,pose=pose)])
        if self.planner is None:
            robot=self.collision_config or self.robot
            self.planner=MotionPlanner(MotionPlannerCfg.create(robot=robot,scene_model=scene,
                self_collision_check=bool(scene),enable_timeopt=False,num_knots=64,
                num_ik_seeds=16,num_trajopt_seeds=4,position_tolerance=.0001,orientation_tolerance=.0017))
            self.joint_order(self.planner)
            self.collision_ready=bool(scene)
        elif scene is not None:
            self.planner.update_world(scene)
        return self.planner

    def propose(self,job):
        p=np.asarray(job["positions"],float);r=np.asarray(job["orientations"],float)
        start=time.perf_counter()
        q,good=self.solve(p[:1],r[:1],seeds=4)
        if good.any() and 2<=len(p)<=257:
            first=q[0,np.flatnonzero(good[0])[0]]
            try:
                planner=self.make_planner(job.get("product_pose"))
                order=self.joint_order(planner)
                state=self.JointState.from_position(self.tensor(first[np.argsort(order)][None,:]),
                                                    joint_names=list(planner.joint_names))
                goals=self.GoalToolPose(tool_frames=[self.tip],
                    position=self.tensor(p[None,1:,None,None,:]),
                    quaternion=self.tensor(wxyz(r[1:])[None,:,None,None,:]))
                result=planner.plan_pose_waypoints(goals,state,path_tolerance=(.0001,.0017),
                    final_tolerance=(.0001,.0017),max_attempts=2,outer_iterations=2)
                if result is not None and bool(result.success.any()):
                    success=result.success.detach().cpu().numpy().reshape(-1)
                    values=result.js_solution.position.detach().cpu().numpy()
                    values=values.reshape(-1,values.shape[-2],7)
                    idx=result.waypoint_indices.detach().cpu().numpy().astype(int)
                    if len(values)!=len(success) or len(idx)!=len(p)-1 or min(idx)<0 or max(idx)>=values.shape[1]:
                        raise RuntimeError("Unexpected GPU Cartesian result layout")
                    selected=values[np.flatnonzero(success)[0],idx][:,order]
                    return dict(joints=np.vstack((first,selected)).tolist(),method="CUROBO_CARTESIAN",
                                seconds=time.perf_counter()-start,collision_proposal=self.collision_ready)
            except Exception as exc:
                print(f"[CUROBO] Cartesian proposal unavailable: {exc}",flush=True)
        # Batch IK ladder is an additional proposal, not a substitute for
        # exact path checks. Never bridge a missing or discontinuous waypoint.
        q,good=self.solve(p,r,seeds=8)
        selected=best_connected(q,good,self.start)
        return dict(joints=None if selected is None else selected.tolist(),method="CUROBO_IK_LADDER",
                    seconds=time.perf_counter()-start,collision_proposal=False)


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False),encoding="utf-8");tmp.replace(path)


def main(directory):
    try:
        config=json.loads((directory/"config.json").read_text(encoding="utf-8"))
        engine=Engine(config,directory)
        write(directory/"ready.json",dict(ok=True,device=engine.name,version=engine.version))
    except Exception as exc:
        write(directory/"ready.json",dict(ok=False,error=str(exc)));return 2
    while not (directory/"shutdown").exists():
        request=directory/"request.json"
        if not request.is_file():
            time.sleep(.02);continue
        job=json.loads(request.read_text(encoding="utf-8"));request.unlink()
        try:
            result=engine.rank(job) if job["action"]=="rank" else engine.propose(job) if job["action"]=="propose" else None
            if result is None:raise ValueError("Unknown cuRobo action")
            write(directory/"result.json",dict(ok=True,result=result))
        except Exception as exc:
            write(directory/"result.json",dict(ok=False,error=str(exc)))
    return 0


if __name__=="__main__":sys.exit(main(Path(sys.argv[1])))
