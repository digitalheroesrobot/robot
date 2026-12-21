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
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from CuRobo_Search import graph_paths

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
        self.scene_key=None

    def joint_order(self,solver):
        names=list(solver.joint_names)
        if len(names)!=7 or set(names)!=set(self.names) or list(solver.tool_frames)!=[self.tip]:
            raise RuntimeError("cuRobo Robot 1 joint names or TCP frame mismatch")
        return [names.index(j) for j in self.names]

    def tensor(self,x):
        return self.torch.as_tensor(np.asarray(x),device=self.device,dtype=self.torch.float32).contiguous()

    def solve(self,p,r,seeds=1,seed=None):
        p=np.asarray(p,float);r=np.asarray(r,float)
        if not len(p) or p.shape!=(len(p),3) or r.shape!=(len(p),3,3):
            raise ValueError("Invalid cuRobo target batch")
        qs=[];flags=[]
        for i in range(0,len(p),BATCH):
            pos=p[i:i+BATCH];ori=r[i:i+BATCH]
            goals=self.GoalToolPose.from_poses({self.tip:self.Pose(position=self.tensor(pos),
                quaternion=self.tensor(wxyz(ori)))},num_goalset=1)
            kwargs={}
            if seed is not None:
                a=np.asarray(seed,float)
                if a.shape==(7,):a=np.broadcast_to(a,(len(p),7))
                if a.shape!=(len(p),7) or not np.isfinite(a).all():
                    raise ValueError("Invalid seeded IK state")
                current=self.tensor(a[i:i+BATCH][:,np.argsort(self.order)].copy())
                kwargs=dict(current_state=self.JointState.from_position(current,
                    joint_names=list(self.ik.joint_names)),seed_config=current[:,None,:])
            result=self.ik.solve_pose(goals,return_seeds=seeds,**kwargs)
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
        roll=Rotation.from_euler("z",np.array([0,90,-90])[:,None],degrees=True).as_matrix()
        rotations=r[:,None,:,:]@roll[None,:,:,:]
        counts=[];distances=[]
        for begin in range(0,len(xs),16):
            x=xs[begin:begin+16]
            targets=p[None,:,:]+(x-job["current"])[:,None,None]*axis
            n=len(p)
            points=np.broadcast_to(targets[:,:,None,:],(len(x),n,3,3)).reshape(-1,3)
            ori=np.broadcast_to(rotations[None,:,:,:,:],(len(x),n,3,3,3)).reshape(-1,3,3)
            q,success=self.solve(points,ori,seed=self.start)
            valid=success & np.isfinite(q).all(axis=-1)
            ok=valid.reshape(len(x),n,3,-1)
            count=ok.any(axis=(2,3)).sum(axis=1)
            counts.extend(count.tolist())
            # Quality tie-break: prefer a branch near the actual measured state.
            # Never discard a candidate based on these sparse probes.
            delta=np.linalg.norm(q-self.start,axis=-1)
            best=np.where(valid,delta,np.inf).reshape(len(x),n,3,-1).min(axis=(2,3))
            distances.extend(np.where(np.isfinite(best),best,100.).mean(axis=1).tolist())
        return dict(counts=counts,distances=distances,seconds=time.perf_counter()-start,probes=len(p),device=self.name)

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
                num_ik_seeds=16,num_trajopt_seeds=4,position_tolerance=.0001,orientation_tolerance=.0017,
                graph_planner_algorithm="rrt"))
            self.joint_order(self.planner)
            self.collision_ready=bool(scene)
        elif scene is not None and list(pose)!=self.scene_key:
            self.planner.update_world(scene)
        self.scene_key=list(pose) if scene is not None else None
        return self.planner

    def propose(self,job):
        p=np.asarray(job["positions"],float);r=np.asarray(job["orientations"],float)
        start=time.perf_counter()
        seed=np.asarray(job.get("start",self.start),float)
        diagnostics={}
        first=job.get("first")
        if first is not None:
            first=np.asarray(first,float)
            if first.shape!=(7,) or not np.isfinite(first).all():raise ValueError("Invalid Cartesian first knot")
        else:
            q,good=self.solve(p[:1],r[:1],seeds=8,seed=seed)
            valid=good[0]&np.isfinite(q[0]).all(axis=1)
            if valid.any():first=q[0,np.argmin(np.where(valid,np.linalg.norm(q[0]-seed,axis=1),np.inf))]
        if first is not None and len(p)>=2:
            try:
                planner=self.make_planner(job.get("product_pose"))
                order=self.joint_order(planner)
                # The pinned planner accepts at most 256 target poses per
                # call. Carry the exact prior endpoint into the next chunk;
                # the original full-stroke validator checks every seam.
                parts=[first[None,:]]
                previous=first
                for i in range(1,len(p),256):
                    state=self.JointState.from_position(self.tensor(previous[np.argsort(order)][None,:]),
                                                        joint_names=list(planner.joint_names))
                    goals=self.GoalToolPose(tool_frames=[self.tip],
                        position=self.tensor(p[None,i:i+256,None,None,:]),
                        quaternion=self.tensor(wxyz(r[i:i+256])[None,:,None,None,:]))
                    result=planner.plan_pose_waypoints(goals,state,path_tolerance=(.0001,.0017),
                        final_tolerance=(.0001,.0017),max_attempts=2,outer_iterations=2)
                    if result is None or not bool(result.success.any()):
                        raise RuntimeError("No complete Cartesian chunk")
                    success=result.success.detach().cpu().numpy().reshape(-1)
                    values=result.js_solution.position.detach().cpu().numpy()
                    values=values.reshape(-1,values.shape[-2],7)
                    idx=result.waypoint_indices.detach().cpu().numpy().astype(int)
                    if (len(values)!=len(success) or len(idx)!=len(p[i:i+256])
                            or min(idx)<0 or max(idx)>=values.shape[1] or np.any(np.diff(idx)<=0)):
                        raise RuntimeError("Unexpected GPU Cartesian result layout")
                    selected=values[np.flatnonzero(success)[0],idx][:,order]
                    parts.append(selected);previous=selected[-1]
                return dict(joints=np.vstack(parts).tolist(),method="CUROBO_CARTESIAN",
                            seconds=time.perf_counter()-start,collision_proposal=self.collision_ready)
            except Exception as exc:
                diagnostics["cartesian_error"]=f"{type(exc).__name__}: {exc}"[:500]
                print(f"[CUROBO] Cartesian proposal unavailable: {exc}",flush=True)
        else:diagnostics["cartesian_error"]="No first-waypoint IK solution"
        if job.get("cartesian_only"):
            return dict(joints=None,method="CUROBO_CARTESIAN",seconds=time.perf_counter()-start,
                        collision_proposal=False,diagnostics=diagnostics)
        # Batch IK ladder is an additional proposal, not a substitute for
        # exact path checks. Never bridge a missing or discontinuous waypoint.
        q,good=self.solve(p,r,seeds=16,seed=seed)
        selected=best_connected(q,good,seed)
        return dict(joints=None if selected is None else selected.tolist(),method="CUROBO_IK_LADDER",
                    seconds=time.perf_counter()-start,collision_proposal=False,diagnostics=diagnostics)

    def search(self,job):
        """Batch all permitted pose/roll combinations on CUDA before graph search."""
        start=time.perf_counter()
        p=np.asarray(job["positions"],float);r=np.asarray(job["orientations"],float)
        angles=np.asarray(job["rolls"],float);seed=np.asarray(job["start"],float)
        if (p.ndim!=2 or p.shape[1]!=3 or r.shape!=(len(p),3,3) or not len(p)
                or angles.ndim!=1 or not 1<=len(angles)<=721 or not np.isfinite(angles).all()
                or seed.shape!=(7,) or not np.isfinite(seed).all()):
            raise ValueError("Invalid GPU search request")
        candidates=[];reports=[];cartesian=[]
        # Bounded angle blocks prevent a large stroke/grid from blowing VRAM.
        # solve() itself always submits fixed-size CUDA batches.
        qs=[];flags=[]
        for begin in range(0,len(angles),8):
            a=angles[begin:begin+8]
            rotations=r[:,None,:,:]@Rotation.from_euler("z",a[:,None],degrees=True).as_matrix()[None,:,:,:]
            points=np.broadcast_to(p[:,None,:],(len(p),len(a),3))
            q,ok=self.solve(points.reshape(-1,3),rotations.reshape(-1,3,3),seeds=16,seed=seed)
            qs.append(q.reshape(len(p),len(a),-1,7));flags.append(ok.reshape(len(p),len(a),-1))
        q=np.concatenate(qs,axis=1);ok=np.concatenate(flags,axis=1)
        if len(angles)==1:
            paths,initial=graph_paths(q[:,0],ok[:,0],np.full(ok[:,0].shape,angles[0]),seed,max_paths=1)
            if not paths and initial["ik_rows"]>0:
                from CuRobo_Search import neighbor_seeds
                repaired=[];repaired_ok=[]
                desired=r@Rotation.from_euler("z",angles[0],degrees=True).as_matrix()
                for reverse in (False,True):
                    seeds=neighbor_seeds(q[:,0],ok[:,0],seed,reverse=reverse)
                    v,f=self.solve(p,desired,seeds=16,seed=seeds)
                    repaired.append(v[:,None]);repaired_ok.append(f[:,None])
                q=np.concatenate([q]+repaired,axis=2);ok=np.concatenate([ok]+repaired_ok,axis=2)
        def add(paths,method):
            for values,roll,cost in paths:
                if any(np.max(np.abs(values-np.asarray(c["joints"])))<1e-4 for c in candidates):continue
                candidates.append(dict(joints=values.tolist(),rolls=roll.tolist(),cost=cost,method=method))
        for i,a in enumerate(angles):
            arr=np.full(ok[:,i].shape,a)
            paths,info=graph_paths(q[:,i],ok[:,i],arr,seed,max_paths=2)
            reports.append(dict(roll=float(a),**info))
            add(paths,"CUROBO_CONSTANT_ROLL")
            valid=ok[0,i]&np.isfinite(q[0,i]).all(axis=-1)
            if valid.any():
                v=q[0,i,valid]
                first=paths[0][0][0] if paths else v[np.argmin(np.linalg.norm(v-seed,axis=-1))]
                cartesian.append(dict(roll=float(a),first=first.tolist(),ik_rows=info["ik_rows"],
                                      longest_prefix=info["longest_prefix"]))
        # Adaptive graph permits a different sampled roll at every waypoint.
        # Use all seeded IK results per roll; graph considers only finite successful candidates.
        if len(angles)>1:
            arr=np.broadcast_to(angles[None,:,None],ok.shape).reshape(len(p),-1)
            paths,info=graph_paths(q.reshape(len(p),-1,7),ok.reshape(len(p),-1),arr,seed,max_paths=3)
            add(paths,"CUROBO_ADAPTIVE_ROLL");reports.append(dict(roll="adaptive",**info))
        # Distinct complete alternatives survive to original validation; cap only
        # GPU proposals, never the original recovery hierarchy.
        self._last_roll_ladder=(p.copy(),r.copy(),q.reshape(len(p),-1,7),
            ok.reshape(len(p),-1),np.broadcast_to(angles[None,:,None],ok.shape)[0].reshape(-1))
        candidates.sort(key=lambda c:c["cost"])
        chosen=candidates[:6]
        adaptive=next((c for c in candidates if c["method"]=="CUROBO_ADAPTIVE_ROLL"),None)
        if adaptive is not None and not any(c is adaptive for c in chosen):chosen=chosen[:5]+[adaptive]
        cartesian.sort(key=lambda c:(-c["ik_rows"],-c["longest_prefix"],abs(c["roll"])))
        return dict(candidates=chosen,cartesian_seeds=cartesian[:2],diagnostics=reports,
                    seconds=time.perf_counter()-start,collision_proposal=False)

    def surface(self,job):
        from CuRobo_Surface import search_surface
        return search_surface(self,job)

    def transfer(self,job):
        """GPU joint-space motion proposal; original CPU controller retimes it."""
        start=np.asarray(job["start"],float);goal=np.asarray(job["goal"],float)
        if start.shape!=(7,) or goal.shape!=(7,) or not np.isfinite([start,goal]).all():
            raise ValueError("Invalid transfer endpoints")
        t=time.perf_counter()
        planner=self.make_planner(job.get("product_pose"))
        order=self.joint_order(planner);inverse=np.argsort(order)
        def state(q):
            return self.JointState.from_position(self.tensor(q[inverse][None,:]),
                                                joint_names=list(planner.joint_names))
        result=planner.plan_cspace(state(goal),state(start),max_attempts=2,enable_graph_attempt=1)
        path=None
        if result is not None:
            success=result.success.detach().cpu().numpy().reshape(-1)
            values=result.js_solution.position.detach().cpu().numpy()
            values=values.reshape(-1,values.shape[-2],7)
            if len(values)==len(success) and success.any():
                path=values[np.flatnonzero(success)[0]][:,order].tolist()
        return dict(joints=path,method="CUROBO_CSPACE",seconds=time.perf_counter()-t,
                    collision_proposal=self.collision_ready)

    def ik_candidates(self,job):
        seed=np.asarray(job["start"],float)
        q,good=self.solve(job["positions"],job["orientations"],seeds=8)
        valid=good[0]&np.isfinite(q[0]).all(axis=1)
        values=q[0,valid]
        values=values[np.argsort(np.linalg.norm(values-seed,axis=1))]
        return dict(joints=values.tolist())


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
        token=job.get("token")
        if not isinstance(token,str) or len(token)!=32 or any(c not in "0123456789abcdef" for c in token):
            continue
        response=directory/(token+".result")
        try:
            methods={"rank":engine.rank,"propose":engine.propose,"search":engine.search,"surface":engine.surface,"transfer":engine.transfer,"ik":engine.ik_candidates}
            result=methods[job["action"]](job)
            write(response,dict(ok=True,result=result))
        except Exception as exc:
            write(response,dict(ok=False,error=str(exc)))
    return 0


if __name__=="__main__":sys.exit(main(Path(sys.argv[1])))
