"""AT4 subprocess and CSV publication. No legacy executable sidecars."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np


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
                for line in process.stdout:
                    last=line.strip()
                    log(last)
                code=process.wait()
            finally:
                done.set(); thread.join()
        if code!=0 or not (root/"result.json").exists():
            raise RuntimeError(last or "AT4 simulation failed; check the ROS simulation scene")
        if stop_event is not None and stop_event.is_set(): raise RuntimeError("AT4 cancelled")
        return dict(phases=json.loads((root/"result.json").read_text()),csv=(root/"result.csv").read_bytes())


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

