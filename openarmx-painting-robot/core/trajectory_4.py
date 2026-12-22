"""AT4 subprocess and CSV publication. No legacy executable sidecars."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
import numpy as np



def save_failure_bundle(root, destination=None):
    """Private local diagnostic archive; never upload or include executables."""
    root=Path(root)
    destination=Path(destination) if destination is not None else Path.home()/".cache"/"openarmx"/"at4_failures"
    destination.mkdir(mode=0o700,parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    fd,tmp=tempfile.mkstemp(prefix=f"at4_failure_{stamp}_",suffix=".zip.part",dir=destination)
    os.close(fd)
    path=Path(tmp).with_suffix("")
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("request.json","kinematic_model.json","trace.log"):
                file=root/name
                if file.is_file(): archive.write(file,name)
            archive.writestr("README.txt",
                "AT4 numerical diagnostics ONLY; not an executable motion plan.\n"
                "Contains selected source and AT2 pose/joint data, conveyor settings, and, if acquired,\n"
                "the live robot kinematic description and limits. May contain proprietary robot/workpiece data.\n"
                "No CAD mesh or planning scene is included. Share only with authorized recipients.\n"
                "No collision or controller certification is possible from this archive alone.\n")
        os.replace(tmp,path)
        return path
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def run_at4(groups, vertices, faces, base, settings, reachability_dir, *,
            stop_event=None, progress_callback=None):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    log=progress_callback or (lambda _:None)
    if not groups or any(not g.get("validated_job",{}).get("source_records") for g in groups):
        raise ValueError("Run complete confirmed-X AT2 or AT3 again to capture original surface constraints.")
    if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
    directory=Path(reachability_dir)
    with tempfile.TemporaryDirectory(prefix="openarmx_at4_") as tmp:
        root=Path(tmp)
        np.savez(root/"mesh.npz",vertices=vertices,faces=faces,base=base)
        def encode(value):
            if isinstance(value,np.ndarray): return value.tolist()
            if isinstance(value,np.generic): return value.item()
            raise TypeError(f"Unsupported AT4 source metadata: {type(value).__name__}")
        # Only serialize fields consumed by the new planner, not VTK/UI objects.
        fields=("nozzle_point_product","quaternion_product_xyzw","surface_point_product",
            "surface_point_source","_hole_route","_repeat_count","spray_on","face_index",
            "_atx_target_speed_mm_s","_atx_end_x_m","_atx_window_s","_atx_painting_time_s")
        jobs=[]
        for g in groups:
            j=g["validated_job"]
            source=[{k:r[k] for k in fields if k in r} for r in j["source_records"]]
            jobs.append(dict(group_id=g["group_id"],selected_x_m=g["selected_x_m"],
                 validated_job=dict(source_records=source,plan=j["plan"],
                     approved_tilt_deg=j["approved_tilt_deg"],robot_product_transform=j["robot_product_transform"])))
        (root/"request.json").write_text(json.dumps(dict(groups=jobs,settings=settings),default=encode,allow_nan=False),encoding="utf-8")
        command=Robot1ReachabilityRuntime(directory.parent).sourced_command(
            ["/usr/bin/python3","-u",str(directory/"AT4_Simulation.py"),str(root)])
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if stop_event is not None and stop_event.is_set():
                    (root/"stop").touch()
                    return
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",bufsize=1) as process:
            thread=threading.Thread(target=watch,daemon=True); thread.start()
            last=""
            try:
                with (root/"trace.log").open("w",encoding="utf-8") as trace:
                    for line in process.stdout:
                        trace.write(line)
                        last=line.strip()
                        log(last)
                code=process.wait()
            finally:
                done.set(); thread.join()
        if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
        if code!=0 or not (root/"result.json").exists():
            reason=last or "AT4 simulation failed; check the ROS simulation scene"
            try:
                bundle=save_failure_bundle(root)
                diagnostic=f"\nAT4 diagnostic archive: {bundle}\nLocal numerical replay data; no execution file. Share only if authorized."
                log(diagnostic)
            except OSError as exc:
                diagnostic=f"\nCould not save AT4 diagnostics: {exc}"
            # Put the archive location FIRST so it remains visible even in
            # error displays that truncate a long rejection message.
            raise RuntimeError(diagnostic.strip()+"\n"+reason)
        phases=json.loads((root/"result.json").read_text())
        if (not isinstance(phases,list) or not phases or any(
                p.get("phase")!="PAINT" or p.get("validation_scope")!="PAINT_ONLY_SIMULATION"
                or p.get("execution_preflight_required") is not True for p in phases)):
            raise RuntimeError("AT4 did not produce a painting-only validation result; no export. Update and restart the Control Station.")
        return dict(phases=phases,csv=(root/"result.csv").read_bytes())


def save_at4_csv(path, data):
    path=Path(path)
    if any(Path(str(path)+suffix).exists() for suffix in (".plan.json",".joints.json")):
        raise ValueError("Select a new filename without a controller companion")
    fd,tmp=tempfile.mkstemp(prefix=".at4-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f: f.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

