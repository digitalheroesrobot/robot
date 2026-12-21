"""Optional read-only model acquisition; no scene or robot commands."""
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scipy.spatial.transform import Rotation

from core.compute_backend import get_backend  # adds existing reachability directory
from Axial_IK import AxialIK
from World_X_Search import hand_reach_bound
from Compute_Backend import axial_gpu_seed_batch


def read_model(directory, cancel_event):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    directory=Path(directory)
    with tempfile.TemporaryDirectory(prefix="native_robot1_") as tmp:
        output=Path(tmp)/"robot.urdf"
        command=Robot1ReachabilityRuntime(directory.parent).sourced_command(
            ["/usr/bin/python3","-u",directory/"Native_Model.py",output])
        with open(Path(tmp)/"log","w+",encoding="utf-8") as log:
            with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT) as proc:
                try:
                    deadline=time.monotonic()+15.
                    while proc.poll() is None:
                        if cancel_event.is_set(): raise RuntimeError("Native model request cancelled")
                        if time.monotonic()>deadline: raise TimeoutError("Robot 1 model request timed out")
                        time.sleep(.05)
                    if proc.returncode or not output.is_file():
                        log.seek(0)
                        raise RuntimeError("Robot 1 model unavailable: "+log.read()[-250:])
                    return AxialIK(output.read_text(encoding="utf-8"),"openarmx_body_link0",
                        "openarmx_left_hand_tcp",[f"openarmx_left_joint{i}" for i in range(1,8)])
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try: proc.wait(timeout=2.)
                        except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def screen_proposal(proposal, model, world_robot, backend, cancel, deadline):
    """Numerical moving-knot axial IK; exact CPU FK acceptance and bounds.

    Neither axial orientation/roll proposals nor knot connectivity certify
    Cartesian interpolation, collision, joint dynamics or transfers.
    """
    inverse=np.linalg.inv(world_robot)
    positions=np.asarray(proposal["world_tcp_m"])@inverse[:3,:3].T+inverse[:3,3]
    orientations=inverse[:3,:3]@Rotation.from_quat(proposal["world_quat_xyzw"]).as_matrix()
    # Warm-start every knot; GPU batch seeds are only optional recovery.
    q=model.center.copy()
    checked=0; proposals={}
    for i,(p,r) in enumerate(zip(positions,orientations)):
        cancel()
        if time.monotonic()>deadline: return "UNTESTED_BUDGET",checked
        result=model.solve(p,r,q)
        if result is None and getattr(backend,"cp",None) is not None:
            if i not in proposals:
                end=min(len(positions),i+64)
                if end-i>=8:
                    batch=axial_gpu_seed_batch(model,positions[i:end],orientations[i:end],
                        np.broadcast_to(q,(end-i,len(q))),backend,cancel)
                    proposals.update(zip(range(i,end),batch))
            seed=proposals.pop(i,None)
            if seed is not None: result=model.solve(p,r,seed)
        if result is None:
            for seed in model.seeds(q,6):
                cancel()
                if time.monotonic()>deadline: return "UNTESTED_BUDGET",checked
                result=model.solve(p,r,seed)
                if result is not None: break
        if result is None: return "IK_UNRESOLVED",checked
        candidate=np.asarray(result[0],float)
        if not (np.isfinite(candidate).all() and np.all(candidate>=model.lower) and np.all(candidate<=model.upper)):
            return "IK_UNRESOLVED",checked
        actual,rotation,*_=model.fk(candidate)
        if np.linalg.norm(actual-p)>1e-5 or np.linalg.norm(rotation[:,2]-r[:,2])>1e-4:
            return "IK_UNRESOLVED",checked
        if i and np.max(np.abs(candidate-q))>np.deg2rad(15):
            return "IK_DISCONTINUITY",checked
        q=candidate
        checked+=1
    return "IK_KNOTS_PASSED",checked
