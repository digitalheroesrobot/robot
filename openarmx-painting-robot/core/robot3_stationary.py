"""Run an entire stationary analysis in the selected isolated Robot 2/3 DDS domain."""
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np


def json_default(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(f"Unsupported stationary metadata: {type(value).__name__}")


def run_stationary(records,product_transform,source_unit,reachability_dir, *,
                   progress_callback=None,stop_event=None,search_context,**kwargs):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    robot=kwargs.get("robot_name")
    if robot not in ("robot2","robot3"): raise ValueError("Unsupported scoped stationary robot")
    log=progress_callback or (lambda _:None)
    directory=Path(reachability_dir)
    with tempfile.TemporaryDirectory(prefix=robot+"_stationary_") as tmp:
        root=Path(tmp)
        context=dict(search_context)
        np.savez(root/"mesh.npz",vertices=context.pop("vertices_m"),faces=context.pop("faces"))
        request=dict(records=records,product_transform=product_transform,source_unit=source_unit,
                     search_context=context,kwargs=kwargs)
        (root/"request.json").write_text(json.dumps(request,default=json_default,allow_nan=False))
        command=Robot1ReachabilityRuntime(directory.parent).sourced_command(
            ["/usr/bin/python3","-u",str(directory/f"{robot.capitalize()}_Analysis.py"),str(directory/f"{robot.capitalize()}_Stationary.py"),str(root)])
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if stop_event is not None and stop_event.is_set():
                    (root/"stop").touch()
                    return
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                              encoding="utf-8",errors="replace",bufsize=1) as process:
            thread=threading.Thread(target=watch,daemon=True);thread.start()
            last=""
            try:
                for line in process.stdout:
                    last=line.strip()
                    log(last)
                code=process.wait()
            finally:
                done.set();thread.join()
        if stop_event is not None and stop_event.is_set():
            return dict(trajectory_x_search=True,stopped=True,groups=[])
        if code or not (root/"result.json").is_file():
            raise RuntimeError(f"{robot} stationary preflight failed: {last}")
        result=json.loads((root/"result.json").read_text())
        for group in result.get("groups",[]):
            job=group.get("validated_job")
            if job is None: continue
            if job["plan"]["robot"]!=robot: raise ValueError("Unexpected stationary robot identity")
            for row in job["records"]:
                for field in ("nozzle_point_product","quaternion_product_xyzw","spray_direction_product"):
                    if field in row: row[field]=np.asarray(row[field],float)
        return result
