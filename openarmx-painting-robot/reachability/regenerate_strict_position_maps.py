#!/usr/bin/env python3
"""Regenerate all three strict 5 mm reachability maps using headless MoveIt 2."""
from __future__ import annotations
import argparse, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROBOTS=("robot1","robot2","robot3")

def main():
    root=Path(__file__).resolve().parents[1]
    workspace=root.parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-dir",type=Path,default=Path.home()/".local/share/OpenArmXControlStation/reachability_maps_5mm")
    parser.add_argument("--profile-json",type=Path,default=root/"config/sprayer_profiles.json")
    parser.add_argument("--candidate-dir",type=Path,default=None)
    parser.add_argument("--voxel-size",type=float,default=0.005)
    parser.add_argument("--tcp-speed",type=float,default=0.03)
    parser.add_argument("--joint-margin-rad",type=float,default=0.05)
    parser.add_argument("--minimum-jacobian-sigma",type=float,default=0.02)
    parser.add_argument("--acceleration-limit",type=float,default=1.0)
    parser.add_argument("--skip-moveit-launch",action="store_true",help="Use already-running headless MoveIt stacks.")
    args=parser.parse_args()
    if not (0.002<=args.voxel_size<=0.10 and args.tcp_speed>0 and args.acceleration_limit>0):
        parser.error("Invalid voxel size, TCP speed, or acceleration limit.")
    map_dir=args.map_dir.expanduser().resolve()
    candidate_dir=(args.candidate_dir or map_dir/"strict_candidates").expanduser().resolve()
    map_dir.mkdir(parents=True,exist_ok=True); candidate_dir.mkdir(parents=True,exist_ok=True)
    active={r:map_dir/f"{r}_position_map.npz" for r in ROBOTS}
    missing=[str(p) for p in active.values() if not p.is_file()]
    if missing: raise RuntimeError("Existing NPZ maps are required as the conservative FK-sampled workspace prefilter: "+", ".join(missing))
    if not args.profile_json.is_file(): raise FileNotFoundError(args.profile_json)

    subprocess.run([sys.executable,str(root/"reachability/prepare_strict_candidates.py"),
        "--map-dir",str(map_dir),"--profile-json",str(args.profile_json.resolve()),
        "--output-dir",str(candidate_dir),"--spacing","0.10","--orientation-count","24"],check=True)

    launch=None
    if not args.skip_moveit_launch:
        script=workspace/"openarmx_ros2/openarmx_bimanual_moveit_config/run_bimanual_moveit_sim.sh"
        if not script.is_file(): raise FileNotFoundError(f"MoveIt simulation launcher not found: {script}")
        env=os.environ.copy(); env["OPENARMX_EMBEDDED_RVIZ"]="1"
        launch=subprocess.Popen(["bash",str(script)],cwd=workspace,env=env,
            stdin=subprocess.DEVNULL,stdout=None,stderr=subprocess.STDOUT,start_new_session=True)
        time.sleep(8)

    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staged={}; backups={}; reports={}
    try:
        for robot in ROBOTS:
            candidate=candidate_dir/f"{robot}_surface_candidates.json"
            validated=candidate_dir/f"{robot}_moveit_validated.json"
            command=[sys.executable,str(root/"reachability/validate_moveit_candidates.py"),
                "--robot",robot,"--candidate",str(candidate),"--output",str(validated),
                "--workspace-root",str(workspace),"--tcp-speed",str(args.tcp_speed),
                "--joint-margin-rad",str(args.joint_margin_rad),
                "--min-jacobian-sigma",str(args.minimum_jacobian_sigma),
                "--acceleration-limit",str(args.acceleration_limit)]
            subprocess.run(command,cwd=workspace,check=True)
            result=json.loads(validated.read_text(encoding="utf-8"))
            accepted=result.get("accepted",[])
            if not accepted: raise RuntimeError(f"{robot}: no positions passed all MoveIt checks; active NPZ maps were not changed.")
            points=np.asarray([item["position_m"] for item in accepted],dtype=np.float64)
            origin=np.floor(points.min(axis=0)/args.voxel_size)*args.voxel_size
            indices=np.floor((points-origin)/args.voxel_size).astype(np.int32)
            voxels,counts=np.unique(indices,axis=0,return_counts=True)
            stats=result["statistics"]
            metadata={
                "schema_version":1,"robot":robot,"base_frame":result["base_frame"],
                "tcp_link":result["tcp_link"],"voxel_size_m":args.voxel_size,
                "sample_method":"legacy_fk_npz_prefilter_plus_headless_moveit_pose_validation",
                "candidate_position_count":stats["candidate_positions"],
                "orientation_attempts":stats["orientation_attempts"],
                "accepted_position_count":len(accepted),
                "orientation_samples_per_position":24,
                "position_only":True,"orientation_checked":True,
                "ik_checked":True,"fk_checked":True,"joint_limits_checked":True,
                "singularity_checked":True,"collision_checked":True,"collision_scope":"robot_self_collision_only_no_product_or_environment_objects",
                "path_continuity_checked":True,"velocity_checked":True,
                "acceleration_checked":True,"moveit_validation_performed":True,
                "validation_thresholds":result["thresholds"],
                "validation_statistics":stats,
                "interpretation":"A voxel is retained only when a sampled TCP pose at that position passed IK, FK residual, joint margin, Jacobian singularity, MoveIt state-validity collision, and neighbor midpoint/dynamics checks. The NPZ remains position-only; orientation-specific passing solutions are recorded in the companion validated JSON."
            }
            arrays={"voxel_indices":voxels.astype(np.int32),"sample_counts":counts.astype(np.uint32),
                "origin":origin.astype(np.float64),"voxel_size":np.asarray(args.voxel_size,dtype=np.float64),
                "bounds_min":points.min(axis=0),"bounds_max":points.max(axis=0),
                "metadata_json":np.asarray(json.dumps(metadata,sort_keys=True))}
            temp=map_dir/f".{robot}.{stamp}.staged.npz"
            np.savez_compressed(temp,**arrays)
            with np.load(temp,allow_pickle=False) as check:
                m=json.loads(str(check["metadata_json"].item()))
                if m.get("moveit_validation_performed") is not True or len(check["voxel_indices"])==0:
                    raise RuntimeError(f"{robot}: staged strict NPZ verification failed")
            staged[robot]=temp
            reports[robot]={"candidate_positions":stats["candidate_positions"],
                "orientation_attempts":stats["orientation_attempts"],"accepted_positions":len(accepted),
                "occupied_voxels":len(voxels),"validated_json":str(validated),"statistics":stats}

        backup_dir=map_dir/"backups"; backup_dir.mkdir(parents=True,exist_ok=True)
        for robot,target in active.items():
            backup=backup_dir/f"{target.name}.{stamp}.bak"; shutil.copy2(target,backup); backups[robot]=backup
        replaced=[]
        try:
            for robot in ROBOTS:
                os.replace(staged[robot],active[robot]); replaced.append(robot)
        except Exception:
            for robot in reversed(replaced): shutil.copy2(backups[robot],active[robot])
            raise
        report={"schema_version":1,"generated_at_utc":stamp,"map_dir":str(map_dir),
            "map_type":"headless_moveit_strict_position_map","moveit_validation_performed":True,
            "rviz_started":False,"voxel_size_m":args.voxel_size,
            "backups":{r:str(backups[r]) for r in ROBOTS},"robots":reports}
        path=map_dir/f"strict_regeneration_report_{stamp}.json"
        path.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))
    finally:
        if launch is not None and launch.poll() is None:
            try: os.killpg(launch.pid,signal.SIGINT)
            except ProcessLookupError: pass
            try: launch.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try: os.killpg(launch.pid,signal.SIGTERM)
                except ProcessLookupError: pass

if __name__=="__main__": main()
