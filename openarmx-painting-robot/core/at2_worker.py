"""Full original AT2 in a private, verified hardware-free MoveIt runtime."""
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.at3_parallel import atomic_json, same_context
from core.at3_worker import verify_isolation, FileStop
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from core.trajectory_x_search import SceneSession, complete_result
from core.trajectory_reachability import analyze_interactive_trajectory


def analyse_job(scene,base,job,stop,reachability_dir,analyse=analyze_interactive_trajectory):
    """Entire original AT2; no AT3 early-rejection shortcut and no motion."""
    start=time.perf_counter()
    x=float(job["x"])
    axis=np.asarray(job["axis"],float)
    target=base.copy(); target[:3,3]+=axis*(x-float(job["current"]))
    print(f"[AT2 STAGE] Placing product at X={x:.6f} m; verifying scene and model",flush=True)
    scene.place(target)
    if not same_context(scene.parallel_context(),job["context"]):
        raise RuntimeError("Worker context differs from primary before AT2")
    placed=time.perf_counter()
    kwargs=dict(job["kwargs"])
    if kwargs.pop("at3_complete_only",False):
        raise ValueError("AT2 workers cannot use AT3 early rejection")
    rows=job["records"]
    from collections import deque
    compute=[]
    diagnostics=deque(maxlen=40)
    def progress(line):
        print(line,flush=True)
        if "[COMPUTE]" in line and len(compute)<100:compute.append(line)
        if any(tag in line for tag in ("[FIXED X TIMING]","[FIXED X DYNAMICS]","[FIXED X CANDIDATES]","[FIXED X RESCUE]","ANALYSIS PERFORMANCE")):
            diagnostics.append(line[:1000])
    print(f"[AT2 STAGE] Running full AT2 for {len(rows)} waypoints",flush=True)
    result=analyse(rows,np.asarray(job["product_transform"]),job["source_unit"],reachability_dir,
        robot_product_transform=target,product_world_x_m=x,world_x_robot_direction=axis,
        progress_callback=progress,stop_event=stop,at3_complete_only=False,**kwargs)
    analysed=time.perf_counter()
    print("[AT2 STAGE] Verifying final scene and model",flush=True)
    context=scene.parallel_context()
    if not same_context(context,job["context"]):
        raise RuntimeError("Worker context changed during AT2")
    end=time.perf_counter()
    passed=complete_result(result,len(rows),x,rows)
    # Keep exactly the authoritative result fields consumed by the parent.
    # Do not roundtrip unrelated diagnostic NaNs or candidate caches.
    fields=("input_count","pass_count","fail_count","unprocessed_count","results","stopped",
        "painting_plan_error","painting_plan","fixed_x_dynamics","fixed_x_hole_indices",
        "product_world_x_m","at3_rejected")
    clean={k:result[k] for k in fields if k in result}
    if not passed:
        # Complete-result checking of a failed group only uses row identity and
        # status. The full diagnostics remain in the worker log.
        clean["results"]=[dict(index=r["index"],status=r["status"]) for r in result["results"]]
    return dict(ok=True,x=x,token=job["token"],job_index=job["job_index"],context=context,
        passed=passed,stopped=stop.is_set() or result.get("stopped",False),result=clean,
        elapsed_s=end-start,analysis_s=analysed-placed,scene_s=placed-start+end-analysed,
        compute_logs=compute,diagnostic_logs=list(diagnostics))


def main(directory):
    config=json.loads((directory/"config.json").read_text(encoding="utf-8"))
    runtime=None
    try:
        verify_isolation(config)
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
            scene.place(base)
            if not same_context(scene.parallel_context(),config["context"]):
                raise RuntimeError("Worker model, joint state or collision background differ from primary runtime")
            atomic_json(directory/"ready.json",{"ok":True})
            while not (directory/"shutdown").exists():
                path=directory/"request.json"
                if not path.is_file():
                    time.sleep(.05);continue
                job=json.loads(path.read_text(encoding="utf-8"));path.unlink()
                token=job["token"]; output=directory/(token+".result")
                stop=FileStop(directory/(token+".stop"))
                try:
                    if stop.is_set():
                        atomic_json(output,dict(ok=True,stopped=True,x=job["x"],token=token));continue
                    atomic_json(output,analyse_job(scene,base,job,stop,reachability_dir))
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
