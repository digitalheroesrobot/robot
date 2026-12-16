#!/usr/bin/env python3
"""Headless MoveIt 2 validator for OpenArmX strict reachability candidates."""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROBOTS = {
 "robot1": ("", "left_arm", "openarmx_left_hand_tcp", "openarmx_left_"),
 "robot2": ("/robot2", "robot2_left_arm", "openarmx_robot2_left_hand_tcp", "openarmx_robot2_left_"),
 "robot3": ("/robot3", "robot3_left_arm", "openarmx_robot3_left_hand_tcp", "openarmx_robot3_left_"),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=ROBOTS, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--joint-margin-rad", type=float, default=0.05)
    p.add_argument("--min-jacobian-sigma", type=float, default=0.02)
    p.add_argument("--tcp-speed", type=float, default=0.03)
    p.add_argument("--acceleration-limit", type=float, default=1.0)
    p.add_argument("--position-tolerance", type=float, default=0.005)
    p.add_argument("--orientation-tolerance-deg", type=float, default=2.0)
    a=p.parse_args()
    payload=json.loads(a.candidate.read_text())
    ns,group,tcp,prefix=ROBOTS[a.robot]
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetPositionIK, GetPositionFK, GetStateValidity
    from moveit_msgs.msg import RobotState
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import PoseStamped
    from builtin_interfaces.msg import Duration
    from scipy.spatial.transform import Rotation, Slerp
    from generate_position_maps import ROBOT_CONFIG, expand_xacro, parse_chain
    cfg=ROBOT_CONFIG[a.robot]
    xml,_=expand_xacro(a.workspace_root.resolve(),cfg)
    _,limits=parse_chain(xml,cfg["base"],cfg["tcp"],cfg["joints"])
    lower,upper=limits[:,0],limits[:,1]
     # Match the MoveIt default velocity scaling factor of 0.1.
    velocity=0.1*np.array([16.754666,16.754666,5.445426,5.445426,20.943946,20.943946,20.943946])
    rclpy.init()
    node=Node(a.robot+"_headless_map_validator")
    ik=node.create_client(GetPositionIK,ns+"/compute_ik")
    fk=node.create_client(GetPositionFK,ns+"/compute_fk")
    sv=node.create_client(GetStateValidity,ns+"/check_state_validity")
    for c,n in ((ik,"compute_ik"),(fk,"compute_fk"),(sv,"check_state_validity")):
        print(f"{a.robot}: waiting for {ns}/{n} ...",flush=True)
        if not c.wait_for_service(timeout_sec=120):
            raise RuntimeError(f"{a.robot}: MoveIt service {ns}/{n} unavailable")
    names=cfg["joints"]
    def call(client,req):
        f=client.call_async(req); rclpy.spin_until_future_complete(node,f,timeout_sec=5)
        return f.result() if f.done() and f.exception() is None else None
    def state(q):
        s=RobotState(); s.joint_state=JointState()
        s.joint_state.name=names; s.joint_state.position=[float(x) for x in q]; s.is_diff=True
        return s
    def fk_pose(q):
        req=GetPositionFK.Request(); req.header.frame_id=payload["base_frame"]
        req.fk_link_names=[tcp]; req.robot_state=state(q); res=call(fk,req)
        if res is None or res.error_code.val!=res.error_code.SUCCESS or not res.pose_stamped: return None
        return res.pose_stamped[0].pose
    def ik_pose(pos,quat,seed):
        req=GetPositionIK.Request(); x=req.ik_request
        x.group_name=group; x.robot_state=state(seed); x.avoid_collisions=True; x.ik_link_name=tcp
        x.pose_stamped=PoseStamped(); x.pose_stamped.header.frame_id=payload["base_frame"]
        x.pose_stamped.pose.position.x=float(pos[0]); x.pose_stamped.pose.position.y=float(pos[1]); x.pose_stamped.pose.position.z=float(pos[2])
        x.pose_stamped.pose.orientation.x=float(quat[0]); x.pose_stamped.pose.orientation.y=float(quat[1]); x.pose_stamped.pose.orientation.z=float(quat[2]); x.pose_stamped.pose.orientation.w=float(quat[3])
        x.timeout=Duration(sec=0,nanosec=300000000)
        res=call(ik,req)
        if res is None or res.error_code.val!=res.error_code.SUCCESS: return None
        m=dict(zip(res.solution.joint_state.name,res.solution.joint_state.position))
        return np.array([m[n] for n in names]) if all(n in m for n in names) else None
    def collision_free(q):
        req=GetStateValidity.Request(); req.robot_state=state(q); req.group_name=group
        res=call(sv,req); return res is not None and res.valid
    def check(pos,quat,seed):
        q=ik_pose(pos,quat,seed)
        if q is None: return None,"ik"
        if np.any(q<lower+a.joint_margin_rad) or np.any(q>upper-a.joint_margin_rad): return None,"joint_margin"
        pose=fk_pose(q)
        if pose is None: return None,"fk"
        pp=np.array([pose.position.x,pose.position.y,pose.position.z])
        if np.linalg.norm(pp-pos)>a.position_tolerance: return None,"fk_position_error"
        qf=np.array([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])
        if (Rotation.from_quat(qf).inv()*Rotation.from_quat(quat)).magnitude()>math.radians(a.orientation_tolerance_deg): return None,"fk_orientation_error"
        J=np.zeros((6,7)); eps=1e-4; baseR=Rotation.from_quat(qf)
        for j in range(7):
            q2=q.copy(); q2[j]+=eps; p2=fk_pose(q2)
            if p2 is None: return None,"jacobian_fk"
            J[:3,j]=(np.array([p2.position.x,p2.position.y,p2.position.z])-pp)/eps
            q2r=np.array([p2.orientation.x,p2.orientation.y,p2.orientation.z,p2.orientation.w])
            J[3:,j]=0.1*(baseR.inv()*Rotation.from_quat(q2r)).as_rotvec()/eps
        sigma=float(np.linalg.svd(J,compute_uv=False)[-1])
        if sigma<a.min_jacobian_sigma: return None,"singularity"
        if not collision_free(q): return None,"collision"
        return (q,sigma),"ok"
    stats={"candidate_positions":len(payload["candidates"]),"orientation_attempts":0,"accepted_positions":0,"rejections":{},"path_failures":0,"dynamics_failures":0}
    accepted=[]; pending_anchor=None; seed=np.zeros(7); prev_pos=prev_quat=prev_q=prev_vel=None
    total=len(payload["candidates"]); started=time.monotonic()
    bar_width=24
    last_progress_time=0.0
    last_progress_candidate=-1
    def progress(done, stage="", orientation_fraction=0.0, force=False):
        nonlocal last_progress_time, last_progress_candidate
        now=time.monotonic()
        # Refresh at most once per second, or when a candidate boundary advances
        # by ten positions. This keeps the terminal readable during slow IK calls.
        if not force and now-last_progress_time<1.0 and done-last_progress_candidate<10:
            return
        last_progress_time=now
        last_progress_candidate=done
        fraction=min(1.0,max(0.0,(done+orientation_fraction)/max(total,1)))
        filled=int(bar_width*fraction)
        elapsed=now-started
        rate=(done+orientation_fraction)/elapsed if elapsed>0 else 0.0
        remaining=(total-done-orientation_fraction)/rate if rate>0 else 0.0
        bar="#"*filled+"."*(bar_width-filled)
        eta=f"{remaining/60:.1f} min" if rate>0 else "calculating"
        msg=(f"[{bar}] {fraction*100:5.1f}%  "
             f"{done+1 if done<total else total}/{total} positions  "
             f"orientation {stage.split('orientation ')[-1].split(' ')[0] if 'orientation ' in stage else '-'}  "
             f"attempts {stats['orientation_attempts']}  accepted {len(accepted)}  "
             f"elapsed {elapsed/60:.1f} min  ETA {eta}")
        sys.stdout.write("\\r\\x1b[2K"+msg)
        sys.stdout.flush()
    print(f"{a.robot}: validating {total} candidate positions; six checks enabled...",flush=True)
    try:
        for candidate_index,item in enumerate(payload["candidates"]):
            pos=np.asarray(item["position_m"],float); selected=None
            orientations=item["orientations"]
            for orientation_index,o in enumerate(orientations):
                stats["orientation_attempts"]+=1; quat=np.asarray(o["orientation_xyzw"],float)
                norm=float(np.linalg.norm(quat))
                if not np.isfinite(norm) or norm<1e-9:
                    stats["rejections"]["invalid_quaternion"]=stats["rejections"].get("invalid_quaternion",0)+1
                    continue
                quat/=norm
                progress(candidate_index, f"candidate {candidate_index+1}/{total}, orientation {orientation_index+1}/{len(orientations)}", (orientation_index+1)/max(len(orientations),1))
                outcome,reason=check(pos,quat,seed if prev_q is None else prev_q)
                if outcome is None:
                    stats["rejections"][reason]=stats["rejections"].get(reason,0)+1; continue
                q,sigma=outcome; selected=(q,quat,sigma); break
            if selected is None:
                pending_anchor=None; prev_pos=prev_quat=prev_q=prev_vel=None
                progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: no valid orientation")
                continue
            q,quat,sigma=selected
            current={"position_m":pos.tolist(),"orientation_xyzw":quat.tolist(),"joint_positions_rad":q.tolist(),"minimum_jacobian_sigma":sigma}
            if prev_pos is None:
                pending_anchor=current
                prev_pos,prev_quat,prev_q=pos,quat,q
                progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: anchor pending")
                continue
            dist=float(np.linalg.norm(pos-prev_pos))
            if dist<=1e-6:
                pending_anchor=None; prev_pos=prev_quat=prev_q=prev_vel=None
                progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: duplicate position")
                continue
            mid=(pos+prev_pos)/2
            midquat=Slerp([0,1],Rotation.from_quat([prev_quat,quat]))([0.5])[0].as_quat()
            midresult,reason=check(mid,midquat,prev_q)
            if midresult is None:
                stats["path_failures"]+=1; pending_anchor=None; prev_pos=prev_quat=prev_q=prev_vel=None
                progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: midpoint path rejected")
                continue
            dt=dist/a.tcp_speed; vel=(q-prev_q)/dt
            if np.any(np.abs(vel)>velocity) or (prev_vel is not None and np.any(np.abs((vel-prev_vel)/dt)>a.acceleration_limit)):
                stats["dynamics_failures"]+=1; pending_anchor=None; prev_pos=prev_quat=prev_q=prev_vel=None
                progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: velocity/acceleration rejected")
                continue
            if pending_anchor is not None:
                accepted.append(pending_anchor); pending_anchor=None
            accepted.append(current)
            prev_vel=vel
            prev_pos,prev_quat,prev_q=pos,quat,q
            progress(candidate_index+1, f"candidate {candidate_index+1}/{total}: accepted")
        stats["accepted_positions"]=len(accepted)
        progress(total, "validation complete")
        print()
        out={"schema_version":1,"robot":a.robot,"base_frame":payload["base_frame"],"tcp_link":tcp,
             "all_six_checks_enabled":True,"criteria":["IK","FK residual","joint limits and margin","numerical Jacobian singularity","MoveIt state validity collision","neighbor midpoint IK plus velocity/acceleration"],
             "thresholds":{"joint_margin_rad":a.joint_margin_rad,"minimum_jacobian_sigma":a.min_jacobian_sigma,"tcp_speed_m_s":a.tcp_speed,"acceleration_limit_rad_s2":a.acceleration_limit,"position_tolerance_m":a.position_tolerance,"orientation_tolerance_deg":a.orientation_tolerance_deg},
             "accepted":accepted,"statistics":stats}
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,separators=(",",":")))
        print(json.dumps({"robot":a.robot,"statistics":stats,"output":str(a.output)},indent=2))
    finally:
        node.destroy_node(); rclpy.shutdown()

if __name__=="__main__": main()
