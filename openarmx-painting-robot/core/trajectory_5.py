"""AT5 input pairing, offline subprocess and transactional simulation export."""
import csv
import io
import json
import math
from decimal import Decimal
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np

from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
from core.at4_merge import _number, save_merged_at4

AT5_COLUMNS=AT4_WAYPOINT_COLUMNS+("spray_on",)
SCOPE="PAINT_AND_TRANSFER_SIMULATION"


def load_at5_groups(paths, conveyor_mm_s, robot_name):
    """Read compensated pairs; preserve every paint sample on common World X clock."""
    if robot_name not in ("robot1","robot2","robot3"):raise ValueError("Unsupported robot")
    speed=_number(conveyor_mm_s,"conveyor speed")/1000
    if speed<=0:raise ValueError("Conveyor speed must be positive")
    paths=[Path(p) for p in paths]
    if not paths or len({p.resolve() for p in paths})!=len(paths):
        raise ValueError("Select different AT4 CSV files")
    expected=[f"openarmx_{robot_name}_left_joint{i}" if robot_name!="robot1" else f"openarmx_left_joint{i}" for i in range(1,8)]
    imported=[]
    for path in paths:
        if path.suffix.lower()!=".csv":raise ValueError("Select compensated CSV files")
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=AT4_WAYPOINT_COLUMNS:
                raise ValueError(f"{path.name}: expected painting-only AT4 columns; not an AT5 file")
            rows=list(reader)
        with Path(str(path)+".joints.json").open(encoding="utf-8") as f:groups=json.load(f)
        if not isinstance(groups,list) or not groups:raise ValueError("Missing AT4 joint groups")
        by_group={};previous=None;last_time=None;file_origin=None
        for row in rows:
            if None in row or any(v is None for v in row.values()):raise ValueError("Malformed CSV row")
            gid=row["group_id"];t=_number(row["t"],"CSV time");x=_number(row["world_x_m"],"World X")
            if not gid or t<0 or (last_time is not None and t<=last_time) or (gid!=previous and gid in by_group):
                raise ValueError("Invalid or nonchronological AT4 group rows")
            if file_origin is None:file_origin=x-t*speed
            if abs(x-t*speed-file_origin)>Decimal("0.000000003"):
                raise ValueError(f"{path.name}: inconsistent conveyor clock")
            pose=[float(_number(row[k],k)) for k in AT4_WAYPOINT_COLUMNS[2:9]]
            if abs(np.linalg.norm(pose[3:])-1)>1e-7:raise ValueError("Invalid AT4 quaternion")
            by_group.setdefault(gid,[]).append((t,x,pose));previous=gid;last_time=t
        if list(by_group)!=[str(g.get("group_id")) for g in groups if isinstance(g,dict)] or len(by_group)!=len(groups):
            raise ValueError("CSV and joint JSON group order differs")
        for (gid,entries),g in zip(by_group.items(),groups):
            if (g.get("validation_scope")!="PAINT_ONLY_SIMULATION" or g.get("executable") is not False
                    or g.get("execution_preflight_required") is not True
                    or g.get("robot_name","robot1")!=robot_name
                    or g.get("joint_names",expected if robot_name=="robot1" else None)!=expected):
                raise ValueError(f"{path.name}: wrong robot/joint order or not an AT4 painting-only export")
            vel=_number(g.get("velocity"),"paint speed")
            if not 0<vel<=Decimal(".35"):raise ValueError("Invalid painting speed")
            joints=g.get("joints");ts=g.get("time_s");xs=g.get("world_x_m")
            if len(entries)<2 or any(not isinstance(v,list) or len(v)!=len(entries) for v in (joints,ts,xs)):
                raise ValueError("CSV and JSON sample counts differ")
            first_t,first_x,_=entries[0]
            clean=[]
            for (t,x,pose),jt,jx,q in zip(entries,ts,xs,joints):
                if (abs(_number(jt,"joint time")-t)>Decimal("0.000000001")
                        or abs(_number(jx,"joint World X")-x)>Decimal("0.000000002")
                        or abs(x-first_x-(t-first_t)*speed)>Decimal("0.000000003")
                        or not isinstance(q,list) or len(q)!=7):
                    raise ValueError("CSV and JSON timing, conveyor speed or joint shape differs")
                clean.append([float(_number(v,"joint")) for v in q])
            imported.append(dict(group_id=gid,velocity=str(vel),joints=clean,entries=entries))
    imported.sort(key=lambda g:g["entries"][0][1])
    if len(imported)<2:raise ValueError("AT5 requires at least two painting groups (one or multiple CSV pairs)")
    origin=imported[0]["entries"][0][1];result=[];previous_end=None
    for g in imported:
        entries=g.pop("entries");t0,x0,_=entries[0]
        ts=[float((x0-origin)/speed+(t-t0)) for t,x,p in entries]
        if any(b<=a for a,b in zip(ts,ts[1:])) or (previous_end is not None and ts[0]<=previous_end):
            raise ValueError("Painting windows overlap or touch; no positive transfer time")
        result.append(dict(g,group_id=str(len(result)+1),time_s=ts,
                      world_x_m=[float(x) for t,x,p in entries],poses=[p for t,x,p in entries]))
        previous_end=ts[-1]
    return result


def build_at5_payload(phases, robot_name, source_groups):
    """Check subprocess scope and immutable painting samples before publication."""
    if not isinstance(phases,list) or len(phases)!=2*len(source_groups)-1:
        raise ValueError("AT5 result missing painting or transfer phases")
    rows=[];previous=None;previous_world=None;count=0
    origin=source_groups[0]["world_x_m"][0]
    speed=float(phases[0]["conveyor_mm_s"])/1000.
    if not math.isfinite(speed) or speed<=0:raise ValueError("Invalid AT5 conveyor speed")
    names=[f"openarmx_{robot_name}_left_joint{i}" if robot_name!="robot1" else f"openarmx_left_joint{i}" for i in range(1,8)]
    for i,g in enumerate(phases):
        paint=i%2==0
        if (g.get("phase")!=("PAINT" if paint else "TRANSFER") or g.get("validation_scope")!=SCOPE
                or g.get("robot_name")!=robot_name or g.get("execution_preflight_required") is not True
                or g.get("executable") is not False or g.get("interpolation")!="QUINTIC_HERMITE_Q_V_A"
                or g.get("spray_state_semantics")!="FOLLOWING_INTERVAL"
                or g.get("approach_and_final_stop_validated") is not False
                or g.get("multi_robot_collisions_validated") is not False
                or g.get("sampled_collision_validation_only") is not True
                or g.get("joint_names")!=names or abs(float(g["conveyor_mm_s"])/1000-speed)>3e-9
                or type(g.get("live_dynamics_passed")) is not bool):
            raise ValueError("Invalid AT5 result scope or phase")
        if paint:
            original=source_groups[i//2]
            for key in ("group_id","time_s","world_x_m","joints","poses","velocity"):
                if g[key]!=original[key]:raise ValueError("AT5 painting samples changed")
        else:
            analysis_acc=np.asarray(g.get("transfer_acceleration_limit_rad_s2"),float)
            live_acc=np.asarray(g.get("live_acceleration_limit_rad_s2"),float)
            sim=g.get("transfer_acceleration_simulation_only")
            if (analysis_acc.shape!=(7,) or live_acc.shape!=(7,)
                    or not np.isfinite(analysis_acc).all() or not np.isfinite(live_acc).all()
                    or np.any(analysis_acc<=0) or np.any(live_acc<=0) or type(sim) is not bool
                    or (sim and not np.all(analysis_acc==20.))
                    or (not sim and (not np.array_equal(analysis_acc,live_acc) or not g["live_dynamics_passed"]))):
                raise ValueError("Invalid AT5 transfer acceleration scope")
            endpoint_acc=np.asarray([phases[i-1]["joint_acceleration_rad_s2"][-1],
                                     phases[i+1]["joint_acceleration_rad_s2"][0]],float)
            if (endpoint_acc.shape!=(2,7) or not np.isfinite(endpoint_acc).all()
                    or np.any(np.abs(endpoint_acc)>analysis_acc+1e-9)
                    or (g["live_dynamics_passed"] and np.any(np.abs(endpoint_acc)>live_acc+1e-9))):
                raise ValueError("AT5 transfer boundary contradicts declared acceleration scope")
            a=source_groups[i//2];b=source_groups[i//2+1]
            if (g["before_group_id"]!=a["group_id"] or g["after_group_id"]!=b["group_id"]
                    or abs(g["start_s"]-a["time_s"][-1])>1e-9 or abs(g["end_s"]-b["time_s"][0])>1e-9
                    or not g["time_s"] or min(g["time_s"])<=a["time_s"][-1] or max(g["time_s"])>=b["time_s"][0]):
                raise ValueError("AT5 transfer does not fill the assigned gap")
        n=len(g["time_s"])
        if n<1 or any(len(g[k])!=n for k in ("world_x_m","poses","joints","spray_on","joint_velocity_rad_s","joint_acceleration_rad_s2")):
            raise ValueError("AT5 result sample counts differ")
        for j,(t,x,pose,q,v,acc,on) in enumerate(zip(g["time_s"],g["world_x_m"],g["poses"],g["joints"],
                                  g["joint_velocity_rad_s"],g["joint_acceleration_rad_s2"],g["spray_on"])):
            if (not np.isfinite([t,x,*pose,*q,*v,*acc]).all() or len(pose)!=7 or any(len(y)!=7 for y in (q,v,acc))
                    or abs(np.linalg.norm(pose[3:])-1)>1e-7
                    or (previous is not None and (t<=previous or x<=previous_world))
                    or abs(x-origin-speed*t)>3e-9
                    or on!=int(paint and j<n-1)):
                raise ValueError("Invalid AT5 output sample or spray flag")
            if not paint and np.any(np.abs(acc)>analysis_acc+1e-9):
                raise ValueError("AT5 transfer sample exceeds its declared acceleration limit")
            if not paint and g["live_dynamics_passed"] and np.any(np.abs(acc)>live_acc+1e-9):
                raise ValueError("AT5 live transfer dynamics flag contradicts sample")
            rows.append([t,x,*pose,g["group_id"],on]);previous=t;previous_world=x
        if not paint:
            path=np.vstack((a["poses"][-1][:3],np.asarray(g["poses"],float)[:,:3],b["poses"][0][:3]))
            average=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()/(b["time_s"][0]-a["time_s"][-1]))
            velocity=float(_number(g.get("velocity"),"transfer TCP speed"))
            if velocity<0 or not math.isclose(velocity,average,rel_tol=1e-9,abs_tol=1e-12):
                raise ValueError("AT5 transfer velocity does not match sampled TCP distance and assigned gap")
            count+=1
    stream=io.StringIO(newline="")
    writer=csv.writer(stream);writer.writerow(AT5_COLUMNS);writer.writerows(rows)
    return dict(csv=stream.getvalue().encode("utf-8"),joints=json.dumps(phases,allow_nan=False,indent=2).encode("utf-8"),
                groups=len(source_groups),transfers=count,samples=len(rows),duration_s=previous,robot_name=robot_name,
                painting_live_limit_failures=[g["group_id"] for g in phases if g["phase"]=="PAINT" and not g["live_dynamics_passed"]],
                transfer_live_limit_failures=[g["group_id"] for g in phases if g["phase"]=="TRANSFER" and not g["live_dynamics_passed"]],
                gaps=[(g["before_group_id"],g["after_group_id"],g["end_s"]-g["start_s"]) for g in phases if g["phase"]=="TRANSFER"])


def run_at5(paths, vertices, faces, base, settings, reachability_dir, *,
            robot_name, stop_event=None, progress_callback=None):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    from core.robot3_stationary import stationary_environment
    log=progress_callback or (lambda _:None)
    def cancelled():return stop_event is not None and stop_event.is_set()
    if cancelled():raise RuntimeError("AT5 cancelled")
    groups=load_at5_groups(paths,settings["conveyor"]*1000,robot_name)
    directory=Path(reachability_dir).resolve()
    runtime=Robot1ReachabilityRuntime(directory.parent)
    with tempfile.TemporaryDirectory(prefix="openarmx_at5_") as tmp:
        root=Path(tmp)
        np.savez(root/"mesh.npz",vertices=vertices,faces=faces,base=base)
        (root/"request.json").write_text(json.dumps(dict(groups=groups,settings=settings,robot_name=robot_name),allow_nan=False))
        scripts=[str(directory/"AT5_Simulation.py"),str(root)]
        if robot_name!="robot1":scripts.insert(0,str(directory/f"{robot_name.capitalize()}_Analysis.py"))
        python,env=stationary_environment(runtime,directory,log,stage="AT5",robot_name=robot_name)
        if cancelled():raise RuntimeError("AT5 cancelled")
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if cancelled():
                    (root/"stop").touch();return
        with subprocess.Popen(runtime.sourced_command([python,"-u",*scripts]),stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",env=env) as proc:
            thread=threading.Thread(target=watch,daemon=True);thread.start()
            last=""
            try:
                for line in proc.stdout:
                    last=line.strip();log(last)
                code=proc.wait()
            finally:
                done.set();thread.join()
        if cancelled():raise RuntimeError("AT5 cancelled; no export")
        if code or not (root/"result.json").is_file():raise RuntimeError(last or "AT5 simulation failed; no export")
        return build_at5_payload(json.loads((root/"result.json").read_text()),robot_name,groups)


def save_at5_exports(path,result):
    """Reuse exclusive paired-file publication; no legacy controller artifact."""
    return save_merged_at4(path,result)
