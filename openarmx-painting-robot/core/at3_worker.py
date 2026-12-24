"""Private AT3 worker entrypoint. Must run inside a verified Linux namespace."""
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.at3_parallel import atomic_json, same_context
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from core.trajectory_x_search import SceneSession, complete_result
from core.trajectory_reachability import analyze_interactive_trajectory


def verify_isolation(config):
    if set(config["host_namespaces"])!={"net","ipc","mnt","pid"}:
        raise RuntimeError("Incomplete worker namespace identity")
    for name,host in config["host_namespaces"].items():
        if os.readlink(f"/proc/self/ns/{name}")==host:
            raise RuntimeError(f"Worker is not isolated from host {name} namespace")
    if os.stat("/dev/shm").st_dev==config["host_shm_device"]:
        raise RuntimeError("Worker has host shared-memory filesystem")
    if {name for _,name in socket.if_nameindex()}!={"lo"}:
        raise RuntimeError("Worker has a non-loopback network interface")
    if os.getpid()!=1:
        raise RuntimeError("Worker is not private PID namespace init")
    if os.environ.get("ROS_DOMAIN_ID")!=config["domain_id"]:
        raise RuntimeError("Worker ROS domain is not the assigned private domain")
    if os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Worker ROS is not localhost-only")


class FileStop:
    def __init__(self,path):self.path=path
    def is_set(self):return self.path.exists()


def main(directory):
    config=json.loads((directory/"config.json").read_text(encoding="utf-8"))
    runtime=None
    try:
        verify_isolation(config)  # before starting ROS or touching a scene
        reachability_dir=Path(config["reachability_dir"])
        runtime=Robot1ReachabilityRuntime(reachability_dir.parent)
        runtime.log_path=directory/"moveit.log"
        if runtime.start()!="started" or not runtime.owns_running_runtime():
            raise RuntimeError("Worker did not start its own MoveIt runtime")
        deadline=time.monotonic()+60.
        while time.monotonic()<deadline:
            if not runtime.owns_running_runtime() or runtime.move_group_child_failed():
                raise RuntimeError(runtime.launch_diagnostic())
            if runtime.readiness()["trajectory_ready"]:break
            time.sleep(.5)
        else:raise RuntimeError("Private MoveIt services not ready")
        with np.load(config["mesh"],allow_pickle=False) as data:
            vertices,faces,base=data["vertices"],data["faces"],data["base"]
        with SceneSession(reachability_dir,vertices,faces,base) as scene:
            if scene.runtime_mode!="hardware_free":
                raise RuntimeError("Worker is not a hardware-free planning runtime")
            scene.place(base)
            if not same_context(scene.parallel_context(),config["context"]):
                raise RuntimeError("Worker model, joint state or collision background differ from primary runtime")
            atomic_json(directory/"ready.json",{"ok":True})
            while not (directory/"shutdown").exists():
                path=directory/"request.json"
                if not path.is_file():
                    time.sleep(.05);continue
                job=json.loads(path.read_text(encoding="utf-8"));path.unlink()
                token=job["token"]
                output=directory/(token+".result")
                try:
                    x=float(job["x"])
                    stop=FileStop(directory/(token+".stop"))
                    if stop.is_set():
                        atomic_json(output,dict(ok=True,stopped=True,x=x,token=token));continue
                    start=time.perf_counter()
                    axis=np.asarray(job["axis"],float)
                    target=base.copy();target[:3,3]+=axis*(x-float(job["current"]))
                    scene.place(target)
                    if not same_context(scene.parallel_context(),job["context"]):
                        raise RuntimeError("Worker context differs from group context")
                    placed=time.perf_counter()
                    kwargs=dict(job["kwargs"])
                    rows=job["records"]
                    # No robot command or execution route; exact same AT2
                    # function and complete-only eligibility contract.
                    result=analyze_interactive_trajectory(rows,np.asarray(job["product_transform"]),
                        job["source_unit"],reachability_dir,robot_product_transform=target,
                        product_world_x_m=x,world_x_robot_direction=axis,progress_callback=print,
                        stop_event=stop,at3_complete_only=True,ros_python_environment=scene.python_env,**kwargs)
                    analysed=time.perf_counter()
                    if not same_context(scene.parallel_context(),job["context"]):
                        raise RuntimeError("Worker context changed during validation")
                    end=time.perf_counter()
                    passed=complete_result(result,len(rows),x,rows)
                    atomic_json(output,dict(ok=True,x=x,token=token,passed=passed,
                        stopped=stop.is_set() or result.get("stopped",False),
                        pass_count=int(result.get("pass_count",0)),
                        reason=result.get("painting_plan_error") or (None if passed else "Incomplete original stroke preflight"),
                        early_rejected=bool(result.get("at3_rejected")),
                        elapsed_s=end-start,analysis_s=analysed-placed,scene_s=(placed-start)+(end-analysed)))
                except Exception as exc:
                    atomic_json(output,dict(ok=False,error=str(exc)))
                    break
    except Exception as exc:
        atomic_json(directory/"ready.json",dict(ok=False,error=str(exc)))
        return 1
    finally:
        if runtime is not None:runtime.stop()
    return 0


if __name__=="__main__":
    sys.exit(main(Path(sys.argv[1])))
