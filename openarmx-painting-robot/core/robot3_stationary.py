"""Run an entire stationary analysis in the selected isolated Robot 2/3 DDS domain."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np


def json_default(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(f"Unsupported stationary metadata: {type(value).__name__}")


def stationary_environment(runtime,directory,log,*,runner=subprocess.run):
    """Choose an ABI-compatible ROS interpreter, preferring working CUDA.

    This is local to scoped Robot 2/3 workers; never install packages, alter
    the editor environment, or change the user's Robot 1 runtime. Sourcing
    the workspace restores ROS PYTHONPATH after removing editor overlays.
    """
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(directory.parent / 'openarmx-painting-robot')!r}); "
        "import numpy, scipy; "
        "from scipy.optimize import least_squares; "
        "from scipy.spatial.transform import Rotation; "
        "from scipy.interpolate import BSpline; "
        "import rclpy, moveit_msgs; "
        "import core.trajectory_x_search, core.trajectory_reachability; "
        "import Fixed_X_Dynamics, Cartesian_Analysis, AT3_Ranking; "
        "print('OPENARMX_ABI_OK', numpy.__version__, numpy.__file__, scipy.__version__, scipy.__file__, flush=True); "
        "from Compute_Backend import ComputeBackend, configured_mode; "
        "backend=ComputeBackend(configured_mode(), log=lambda _:None); "
        "print('OPENARMX_COMPUTE', backend.requested, backend.name, backend.reason, flush=True)"
    )
    inherited=os.environ.copy()
    clean=dict(inherited,PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX"):
        clean.pop(key,None)
    # Optional workspace-local environment is deliberately explicit and
    # probed like every other candidate. No global pip/apt mutation.
    isolated=directory.parent / ".venv-openarmx-ros" / "bin" / "python"
    candidates=[]
    if isolated.is_file():candidates.append(("workspace ROS virtual environment",str(isolated),clean))
    # Enable user packages without reintroducing editor Python overlays.
    user=dict(clean)
    user.pop("PYTHONNOUSERSITE",None)
    candidates.append(("clean ROS system Python","/usr/bin/python3",clean))
    candidates.append(("ROS Python with user packages","/usr/bin/python3",user))
    if inherited not in (clean,user):
        candidates.append(("existing ROS Python","/usr/bin/python3",inherited))
    failures=[]
    fallback=None
    crashed_gpu_fallback=None
    for name,python,env in candidates:
        command=runtime.sourced_command([python,"-u","-c",code])
        try:
            result=runner(command,cwd=str(directory),env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                          timeout=25.,check=False)
        except subprocess.TimeoutExpired as exc:
            output=exc.stdout or ""
            if isinstance(output,bytes): output=output.decode("utf-8",errors="replace")
            result=subprocess.CompletedProcess(command,1,stdout=output+"\nCUDA/ABI probe timed out")
        except OSError as exc:
            failures.append(f"{name}: {exc}");continue
        output=result.stdout or ""
        lines=output.splitlines()
        abi=next((x for x in lines if x.startswith("OPENARMX_ABI_OK ")),None)
        compute=next((x for x in lines if x.startswith("OPENARMX_COMPUTE ")),None)
        fields=compute.split(" ",3) if compute else []
        if (result.returncode==0 and abi and len(fields)==4
                and fields[1] in ("auto","cpu","gpu") and fields[2] in ("CPU","GPU")):
            _,requested,active,reason=fields
            candidate=(name,python,env,abi,compute)
            if requested=="cpu" or active=="GPU":
                log(f"[AT2 PYTHON] {name}: {abi}; {compute}")
                return python,env
            if fallback is None:
                fallback=candidate
            log(f"[AT2 PYTHON] {name}: ABI passed; GPU unavailable: {reason}")
            continue
        # If CUDA crashes after the ABI probe, keep a CPU-only option. Never
        # select that environment with CUDA enabled unless a fresh probe passes.
        if abi and crashed_gpu_fallback is None:
            crashed_gpu_fallback=(name,python,dict(env,OPENARMX_COMPUTE_BACKEND="cpu"),abi,
                                  "OPENARMX_COMPUTE cpu CPU CUDA probe exited unexpectedly")
        failures.append(f"{name}: {output[-3500:]}")
        log(f"[AT2 PYTHON] {name}: probe failed: {output[-1200:].strip()}")
    if fallback is not None or crashed_gpu_fallback is not None:
        name,python,env,abi,compute=fallback or crashed_gpu_fallback
        log(f"[AT2 PYTHON] {name}: {abi}; {compute}; CPU fallback")
        return python,env
    raise RuntimeError("No compatible Robot 2/3 ROS Python environment; check the NumPy/SciPy "
                       "binary versions and module paths. No MoveIt launched.\n"+"\n".join(failures))


def run_stationary(records,product_transform,source_unit,reachability_dir, *,
                   progress_callback=None,stop_event=None,search_context,**kwargs):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    robot=kwargs.get("robot_name")
    if robot not in ("robot2","robot3"): raise ValueError("Unsupported scoped stationary robot")
    log=progress_callback or (lambda _:None)
    directory=Path(reachability_dir).resolve()
    with tempfile.TemporaryDirectory(prefix=robot+"_stationary_") as tmp:
        root=Path(tmp)
        context=dict(search_context)
        np.savez(root/"mesh.npz",vertices=context.pop("vertices_m"),faces=context.pop("faces"))
        request=dict(records=records,product_transform=product_transform,source_unit=source_unit,
                     search_context=context,kwargs=kwargs)
        (root/"request.json").write_text(json.dumps(request,default=json_default,allow_nan=False))
        runtime=Robot1ReachabilityRuntime(directory.parent)
        python,env=stationary_environment(runtime,directory,log)
        command=runtime.sourced_command(
            [python,"-u",str(directory/f"{robot.capitalize()}_Analysis.py"),str(directory/f"{robot.capitalize()}_Stationary.py"),str(root)])
        done=threading.Event()
        def watch():
            while not done.wait(.1):
                if stop_event is not None and stop_event.is_set():
                    (root/"stop").touch()
                    return
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                              encoding="utf-8",errors="replace",bufsize=1,env=env,cwd=str(directory)) as process:
            thread=threading.Thread(target=watch,daemon=True);thread.start()
            from collections import deque
            recent=deque(maxlen=70)
            try:
                for line in process.stdout:
                    recent.append(line.rstrip())
                    log(line.rstrip())
                code=process.wait()
            finally:
                done.set();thread.join()
        if stop_event is not None and stop_event.is_set():
            return dict(trajectory_x_search=True,stopped=True,groups=[])
        if code or not (root/"result.json").is_file():
            raise RuntimeError(f"{robot} stationary preflight failed:\n" + "\n".join(recent))
        result=json.loads((root/"result.json").read_text())
        for group in result.get("groups",[]):
            job=group.get("validated_job")
            if job is None: continue
            if job["plan"]["robot"]!=robot: raise ValueError("Unexpected stationary robot identity")
            for row in job["records"]:
                for field in ("nozzle_point_product","quaternion_product_xyzw","spray_direction_product"):
                    if field in row: row[field]=np.asarray(row[field],float)
        return result
