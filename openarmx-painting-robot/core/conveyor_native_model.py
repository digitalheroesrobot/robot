"""Optional read-only model acquisition; no scene or robot commands."""
from pathlib import Path
import subprocess
import json
import tempfile
import time
import numpy as np
from scipy.spatial.transform import Rotation

from core.compute_backend import get_backend  # adds existing reachability directory
from Axial_IK import AxialIK
from World_X_Search import hand_reach_bound
from Compute_Backend import axial_gpu_seed_batch


def read_model(directory, cancel_event, *, dynamic=False):
    from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
    directory=Path(directory)
    with tempfile.TemporaryDirectory(prefix="native_robot1_") as tmp:
        output=Path(tmp)/"robot.urdf"
        limits=Path(tmp)/"limits.json"
        args=["/usr/bin/python3","-u",directory/"Native_Model.py",output]
        if dynamic: args.append(limits)
        command=Robot1ReachabilityRuntime(directory.parent).sourced_command(args)
        with open(Path(tmp)/"log","w+",encoding="utf-8") as log:
            with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT) as proc:
                try:
                    deadline=time.monotonic()+(120. if dynamic else 65.)
                    while proc.poll() is None:
                        if cancel_event.is_set(): raise RuntimeError("Native model request cancelled")
                        if time.monotonic()>deadline:
                            log.seek(0)
                            raise TimeoutError("Robot 1 model request timed out: "+log.read()[-1500:])
                        time.sleep(.05)
                    if proc.returncode or not output.is_file():
                        log.seek(0)
                        raise RuntimeError("Robot 1 model unavailable: "+log.read()[-1500:])
                    model=AxialIK(output.read_text(encoding="utf-8"),"openarmx_body_link0",
                        "openarmx_left_hand_tcp",[f"openarmx_left_joint{i}" for i in range(1,8)])
                    if dynamic:
                        data=json.loads(limits.read_text(encoding="utf-8"))
                        model.motion_velocity=np.asarray(data["velocity"],float)
                        model.motion_acceleration=np.asarray(data["acceleration"],float)
                    return model
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try: proc.wait(timeout=2.)
                        except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def screen_proposal(proposal, model, world_robot, backend, cancel, deadline, *, details=None, seed_hint=None):
    """Screen moving axial IK knots. Retry branches and reverse tracing.

    GPU results are seed proposals only. Exact CPU FK, joint bounds and the
    original 15-degree knot continuity limit apply to all accepted solutions.
    """
    inverse=np.linalg.inv(world_robot)
    positions=np.asarray(proposal["world_tcp_m"])@inverse[:3,:3].T+inverse[:3,3]
    orientations=inverse[:3,:3]@Rotation.from_quat(proposal["world_quat_xyzw"]).as_matrix()
    best_count=0; reason="IK_UNRESOLVED"
    n=len(positions)
    repeated=(np.max(np.abs(np.diff(positions,axis=0)),axis=1)<1e-10)&(
              np.max(np.abs(np.diff(orientations,axis=0)),axis=(1,2))<1e-10)
    if details is not None: details.clear()
    knot_hints={}; gpu_hints={}; map_hints={}; gpu_alternatives={}
    if isinstance(seed_hint,dict):
        knot_hints=seed_hint.get("knots",{})
        gpu_hints=seed_hint.get("gpu_knots",{})
        gpu_alternatives=seed_hint.get("gpu_alternatives",{})
        map_hints=seed_hint.get("workspace_knots",{})
    elif seed_hint is not None:
        values=np.asarray(seed_hint,float)
        if values.shape==(n,len(model.center)):
            knot_hints=dict(enumerate(values))

    def valid(result,p,r,previous):
        if result is None: return None,"IK_UNRESOLVED"
        candidate=np.asarray(result[0],float)
        if not (candidate.shape==model.center.shape and np.isfinite(candidate).all()
                and np.all(candidate>=model.lower) and np.all(candidate<=model.upper)):
            return None,"IK_UNRESOLVED"
        actual,rotation,*_=model.fk(candidate)
        if (not np.isfinite(actual).all() or not np.isfinite(rotation).all()
                or np.linalg.norm(actual-p)>1e-5 or np.linalg.norm(rotation[:,2]-r[:,2])>1e-4):
            return None,"IK_UNRESOLVED"
        if previous is not None and np.max(np.abs(candidate-previous))>np.deg2rad(15):
            return None,"IK_DISCONTINUITY"
        return candidate,"IK_KNOTS_PASSED"

    def trace(order,initial,saved=()):
        q=initial.copy(); path=[]; failure="IK_UNRESOLVED"; lookahead={}
        # Checkpoint is a hint, not authority. Revalidate every saved joint
        # against this exact placement and the original continuity constraint.
        for i,joints in zip(order,saved):
            cancel()
            if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
            candidate,_=valid((joints,),positions[i],orientations[i],q if path else None)
            if candidate is None: break
            path.append(candidate.copy()); q=candidate
        for i in order[len(path):]:
            cancel()
            if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
            p,r=positions[i],orientations[i]
            previous=q if path else None
            # Fixed-world TCP strokes repeat the same Cartesian target.
            # Reuse the preceding joint vector only after the same FK,
            # axis, limits and continuity validation, not an IK shortcut.
            candidate=None
            if previous is not None:
                if repeated[i if order.step<0 else i-1]:
                    candidate,failure=valid((previous,),p,r,previous)
            if candidate is None:
                # GPU proposals may already satisfy the exact existing CPU
                # FK/axis/limit/continuity gate. Avoid a redundant SciPy solve
                # only when that very same gate passes; otherwise polish.
                raw=list(gpu_alternatives.get(i,()))
                if i in gpu_hints: raw.append(gpu_hints[i])
                if raw:
                    for seed in sorted(raw,key=lambda v:np.linalg.norm(v-q)):
                        candidate,failure=valid((seed,),p,r,previous)
                        if candidate is not None:
                            if details is not None: details["gpu_direct_knots"]=details.get("gpu_direct_knots",0)+1
                            break
            if candidate is None:
                candidate,failure=valid(model.solve(p,r,q),p,r,previous)
            if candidate is None:
                hinted=knot_hints.get(i)
                if hinted is not None and not np.array_equal(hinted,q):
                    candidate,status=valid(model.solve(p,r,hinted),p,r,previous)
                    if status=="IK_DISCONTINUITY": failure=status
                gpu_hint=gpu_hints.get(i)
                if candidate is None and gpu_hint is not None and not np.array_equal(gpu_hint,q) and not (
                    hinted is not None and np.array_equal(gpu_hint,hinted)):
                    candidate,status=valid(model.solve(p,r,gpu_hint),p,r,previous)
                    if status=="IK_DISCONTINUITY": failure=status
                if candidate is None:
                    alternatives=map_hints.get(i,())
                    for seed in sorted(alternatives,key=lambda v:np.linalg.norm(v-q)):
                        cancel()
                        if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
                        if np.array_equal(seed,q): continue
                        candidate,status=valid(model.solve(p,r,seed),p,r,previous)
                        if status=="IK_DISCONTINUITY": failure=status
                        if candidate is not None: break
                if candidate is None:
                    for seed in sorted(gpu_alternatives.get(i,()),key=lambda v:np.linalg.norm(v-q)):
                        cancel()
                        if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
                        candidate,status=valid(model.solve(p,r,seed),p,r,previous)
                        if status=="IK_DISCONTINUITY": failure=status
                        if candidate is not None: break
                prior=lookahead.pop(i,None) if candidate is None else None
                if prior is not None:
                    candidate,status=valid(model.solve(p,r,prior),p,r,previous)
                    if status=="IK_DISCONTINUITY": failure=status
                seeds=list(model.seeds(q,6)) if hasattr(model,"seeds") else []
                # Parallel branches at this knot plus independent proposals
                # for the next knots. The CPU traces only connected solutions.
                if candidate is None and seeds and getattr(backend,"cp",None) is not None:
                    future=[j for j in order[len(path)+1:len(path)+65] if j not in lookahead]
                    batch_positions=np.vstack([np.broadcast_to(p,(len(seeds),3)),positions[future]])
                    batch_orientations=np.concatenate([np.broadcast_to(r,(len(seeds),3,3)),orientations[future]])
                    batch_seeds=np.vstack([seeds,np.broadcast_to(q,(len(future),len(q)))])
                    batch=axial_gpu_seed_batch(model,batch_positions,batch_orientations,batch_seeds,backend,cancel)
                    if len(batch)==len(batch_seeds):
                        lookahead.update(zip(future,batch[len(seeds):]))
                        seeds=list(batch[:len(seeds)])+seeds
                for seed in seeds if candidate is None else []:
                    cancel()
                    if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
                    if np.array_equal(seed,q): continue
                    candidate,status=valid(model.solve(p,r,seed),p,r,previous)
                    if candidate is not None: break
                    if status=="IK_DISCONTINUITY": failure=status
            if candidate is None: return path,failure,i
            if time.monotonic()>deadline: return path,"UNTESTED_BUDGET",i
            path.append(candidate.copy()); q=candidate
        return path,"IK_KNOTS_PASSED",None

    def graph_trace(initial, end_time):
        """Bounded short-stroke layered graph of independently solved joints.

        Only exact checked nodes and edges enter the beam. The original
        trace remains available on failure or exhaustion of this slice.
        """
        beam=[(0.,[])]
        for i,(p,r) in enumerate(zip(positions,orientations)):
            next_layer=[]
            for cost,path in beam:
                previous=path[-1] if path else None
                seeds=[initial if previous is None else previous]
                seeds.extend(map_hints.get(i,())[:3])
                if i in gpu_hints: seeds.append(gpu_hints[i])
                for seed in seeds:
                    cancel()
                    if time.monotonic()>end_time: return []
                    q,_=valid(model.solve(p,r,seed),p,r,previous)
                    if time.monotonic()>end_time: return []
                    if q is None: continue
                    edge_cost=0. if previous is None else float(np.linalg.norm(q-previous)**2)
                    total=cost+edge_cost
                    same=next((j for j,(_,old) in enumerate(next_layer)
                               if np.max(np.abs(q-old[-1]))<.025),None)
                    if same is not None:
                        if next_layer[same][0]<=total: continue
                        next_layer.pop(same)
                    next_layer.append((total,path+[q.copy()]))
            if not next_layer: return []
            beam=sorted(next_layer,key=lambda a:a[0])[:3]
        return beam[0][1]

    # Fast warm-start trace first; reverse and alternative initial branches
    # recover from local minima without treating any failure as infeasibility.
    attempts=[]
    if seed_hint is not None:
        # Workspace mapping supplies exact-neighbour or GPU seed proposals.
        # Every seed still goes through the original CPU FK and limits.
        if isinstance(seed_hint,dict):
            initial=seed_hint.get("first"); final=seed_hint.get("last")
        else:
            values=np.asarray(seed_hint,float)
            initial=values[0] if values.ndim==2 and len(values) else None
            final=values[-1] if values.ndim==2 and len(values) else None
        for reverse,seed in ((False,initial),(True,final)):
            if seed is not None:
                seed=np.asarray(seed,float)
                if seed.shape==model.center.shape and np.isfinite(seed).all():
                    attempts.append((reverse,seed))
    for reverse,i in ((False,0),(True,n-1)):
        seed=gpu_hints.get(i)
        if seed is not None and not any(rev==reverse and np.array_equal(q,seed) for rev,q in attempts):
            attempts.append((reverse,np.asarray(seed,float)))
    # Alternate endpoint branches from the inverse map; every branch still
    # uses exact existing numerical IK, independent FK and continuity checks.
    for j in range(3):
        for reverse,i in ((False,0),(True,n-1)):
            alternatives=map_hints.get(i,())
            if j<len(alternatives):
                seed=np.asarray(alternatives[j],float)
                if seed.shape==model.center.shape and np.isfinite(seed).all() and not any(
                    rev==reverse and np.array_equal(q,seed) for rev,q in attempts):
                    attempts.append((reverse,seed))
    attempts.extend([(False,model.center),(True,model.center)])
    if hasattr(model,"seeds"):
        seeds=list(model.seeds(model.center,6))
        attempts.extend((False,seed) for seed in seeds if not np.array_equal(seed,model.center))
    resume=seed_hint.get("resume") if isinstance(seed_hint,dict) else None
    attempt_index=0; saved=(); frontiers={}
    if resume is not None:
        # Only same-position retries supply this state; neighbour placements
        # receive ordinary seeds. A stale checkpoint cannot bypass valid().
        attempts=resume["attempts"]
        attempt_index=resume["attempt_index"]
        saved=resume["path"]
        frontiers=dict(resume.get("frontiers",{}))
        best_count=resume["best_count"]
        reason=resume["reason"]
        if details is not None:
            details.update(resume["best_detail"])
    for index in range(attempt_index,len(attempts)):
        reverse,seed=attempts[index]
        order=range(n-1,-1,-1) if reverse else range(n)
        path,status,failed=trace(order,seed,saved if index==attempt_index else ())
        if len(path)>best_count or (len(path)==best_count and reason=="UNTESTED_BUDGET") or best_count==0:
            best_count=len(path); reason=status
            if details is not None:
                details.update(failed_knot=failed,trace_direction="reverse" if reverse else "forward",
                    partial_knots={i:q.copy() for i,q in zip(order,path)})
        if path and len(path)>len(frontiers.get(reverse,())):
            frontiers[reverse]=np.asarray(path)
        # Join independent exact forward and reverse traces only across a
        # validated continuous edge, including revalidation of every knot.
        if status!="IK_KNOTS_PASSED" and False in frontiers and True in frontiers:
            forward,backward=frontiers[False],frontiers[True][::-1]
            if len(forward)+len(backward)>=n and time.monotonic()<deadline:
                for cut in range(max(1,n-len(backward)),min(n-1,len(forward))+1):
                    if time.monotonic()>deadline: break
                    tail=backward[cut-(n-len(backward)):]
                    joined=np.vstack((forward[:cut],tail))
                    if np.max(np.abs(joined[cut]-joined[cut-1]))>np.deg2rad(15): continue
                    checked=[]
                    for j,q in enumerate(joined):
                        cancel()
                        if time.monotonic()>deadline: break
                        accepted,_=valid((q,),positions[j],orientations[j],checked[-1] if checked else None)
                        if accepted is None: break
                        checked.append(accepted)
                    if len(checked)==n:
                        path=checked[::-1] if reverse else checked
                        status,failed="IK_KNOTS_PASSED",None
                        if details is not None: details["bidirectional_joined"]=True
                        break
        if (index==0 and not reverse and status not in ("IK_KNOTS_PASSED","UNTESTED_BUDGET")
                and resume is None and map_hints and n<=16):
            # A local dead end may need an alternative branch early in the
            # stroke. Bound graph recovery separately, leave legacy retries.
            remaining=deadline-time.monotonic()
            if remaining>.2:
                graph=graph_trace(seed,time.monotonic()+min(.8,remaining*.25))
                if len(graph)==n:
                    path,status,failed=graph,"IK_KNOTS_PASSED",None
                    if details is not None: details["workspace_graph_recovered"]=True
        if status=="IK_KNOTS_PASSED":
            joints=np.asarray(path[::-1] if reverse else path)
            if details is not None:
                actual=[model.fk(q)[:2] for q in joints]
                xyz=np.asarray([p for p,r in actual])@world_robot[:3,:3].T+world_robot[:3,3]
                rot=world_robot[:3,:3]@np.asarray([r for p,r in actual])
                details.update(joint_positions_rad=joints,actual_world_tcp_m=xyz,
                    actual_world_quat_xyzw=Rotation.from_matrix(rot).as_quat(),
                    failed_knot=None,trace_direction="reverse" if reverse else "forward",
                    joint_names=list(getattr(model,"names",[])))
                details.pop("partial_knots",None)
            return status,n
        if status=="UNTESTED_BUDGET":
            if details is not None:
                # Rotate a zero-progress branch behind the other endpoint
                # attempts, retaining it as a later fallback rather than
                # repeatedly spending the entire slice at the same knot.
                resume_attempts=attempts
                resume_index=index
                if not path and index+1<len(attempts):
                    resume_attempts=attempts[:index]+attempts[index+1:]+[attempts[index]]
                details["resume"]=dict(attempts=resume_attempts,attempt_index=resume_index,path=np.asarray(path),
                    best_count=best_count,reason=reason,best_detail=dict(details),frontiers=frontiers)
            return status,best_count
    return ("IK_UNRESOLVED" if reason=="UNTESTED_BUDGET" else reason),best_count
