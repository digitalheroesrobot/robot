"""Robot 1 independent pose feasibility; no paths, timing or execution authority."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from Axial_IK import AxialIK
from Compute_Backend import get_backend, axial_gpu_seed_batch
from World_X_Search import hand_reach_bound

JOINTS = [f"openarmx_left_joint{i}" for i in range(1, 8)]
_MODEL = None


def _init(model):
    global _MODEL
    _MODEL = model


def _checked(model, q, position, rotation):
    q = np.asarray(q, float)
    if (q.shape != model.center.shape or not np.isfinite(q).all()
            or np.any(q < model.lower) or np.any(q > model.upper)):
        return None
    p, r, *_ = model.fk(q)
    if (not np.isfinite(p).all() or not np.isfinite(r).all()
            or np.linalg.norm(p-position) > 1e-5
            or np.linalg.norm(r[:, 2]-rotation[:, 2]) > 1e-4):
        return None
    return dict(joints_rad=q.tolist(), tcp_robot_m=p.tolist(),
                quaternion_robot_xyzw=Rotation.from_matrix(r).as_quat().tolist())


def _solve(model, task):
    position, rotation, seeds = task
    candidates = []
    for seed in seeds:
        first = _checked(model, seed, position, rotation)
        if first is None:
            result = model.solve(position, rotation, seed)
            first = None if result is None else _checked(model, result[0], position, rotation)
        if first is not None and not any(np.linalg.norm(np.asarray(first["joints_rad"])-c["joints_rad"]) < 1e-4 for c in candidates):
            candidates.append(first)
    return candidates


def _job(task):
    return _solve(_MODEL, task)


def x_grid(lo, hi, step):
    if not np.isfinite([lo, hi, step]).all() or hi < lo or step <= 0:
        raise ValueError("Invalid configured World X range")
    n = int(np.floor((hi-lo)/step+1e-9))
    if n > 10000:
        raise ValueError("ATX World X grid exceeds 10001 samples; increase X resolution")
    x = lo+step*np.arange(n+1)
    if hi-x[-1] > 1e-9:
        x = np.r_[x, hi]
    x[-1] = hi
    return x


def intervals(grid, passed):
    """Sampled contiguous runs only; unknown/failed samples break the run."""
    out = []
    for i in sorted(passed):
        if out and i == out[-1][-1]+1:
            out[-1].append(i)
        else:
            out.append([i])
    return [[float(grid[run[0]]), float(grid[run[-1]])] for run in out]


def scan(model, poses, product, robot, lo, hi, step, scene, *,
         workers=4, backend=None, stop=lambda: None, progress=print,
         budget_s=240., envelope=True):
    """Rank full grid by conservative reach support; exact IK + scene for samples.
    
    Search best envelope stations first, then every other potentially reachable
    station in both directions. A time budget never declares untested poses bad.
    """
    start = time.monotonic()
    grid = x_grid(lo, hi, step)
    if not poses:
        raise ValueError("No verified sparse geometry poses")
    product, robot = np.asarray(product,float), np.asarray(robot,float)
    inv = np.linalg.inv(robot)
    local = np.asarray([p["nozzle_mm"] for p in poses],float)/1000.
    rotations = inv[:3,:3] @ product[:3,:3] @ Rotation.from_quat([p["quat_xyzw"] for p in poses]).as_matrix()
    origin = local @ (inv[:3,:3]@product[:3,:3]).T + inv[:3,:3]@product[:3,3]+inv[:3,3]
    axis = inv[:3,0]
    if envelope:
        center, radius, axial = hand_reach_bound(model)
        radius+=1e-5+abs(axial)*1e-4
        relative = origin-axial*rotations[:,:,2]-center
        along = relative@axis
        perp = np.sum((relative-along[:,None]*axis)**2,axis=1)
        cap = np.sqrt(np.maximum(0.,radius**2-perp))
        lower = product[0,3]-along-cap
        upper = product[0,3]-along+cap
        eligible = (perp<=radius**2+1e-9)
    else:
        lower=np.full(len(poses),lo); upper=np.full(len(poses),hi); eligible=np.ones(len(poses),bool)
    def mask(x):
        return eligible & (x>=lower-1e-8) & (x<=upper+1e-8)
    scores = [int(mask(x).sum()) for x in grid]
    eligible_stations=[i for i,score in enumerate(scores) if score]
    # Scan widely spaced stations first, then refine around measured successes.
    # The conservative range still covers the full configured X grid.
    coarse=set(eligible_stations[j] for j in np.linspace(
        0,len(eligible_stations)-1,min(13,len(eligible_stations)),dtype=int)) if eligible_stations else set()
    coarse_order=sorted(coarse,key=lambda i:(-scores[i],abs(i-len(grid)/2)))
    remaining=set(eligible_stations)
    ranked={}
    def station_order():
        for i in coarse_order: yield i,True
        while remaining:
            if ranked:
                known=np.array(sorted(ranked))
                pending=np.array(sorted(remaining))
                right=np.clip(np.searchsorted(known,pending),0,len(known)-1)
                left=np.maximum(right-1,0)
                near=np.where(abs(known[left]-pending)<=abs(known[right]-pending),known[left],known[right])
                i=int(max(zip(pending,near),key=lambda pair:(ranked[int(pair[1])],scores[pair[0]],-abs(pair[1]-pair[0]),-pair[0]))[0])
            else:
                i=max(remaining,key=lambda i:(scores[i],-abs(i-len(grid)/2)))
            remaining.remove(i)
            yield i,False

    backend = backend or get_backend()
    workers = max(1,min(int(workers),8,os.cpu_count() or 1))
    progress(f"[ATX] {len(poses)} sparse poses; {len(grid)} configured X samples; {workers} CPU IK workers; {backend.name} optional seeds")
    records = {i:dict(index=i,x_m=float(grid[i]),reach_bound_count=0,checked_ids=[],solutions=[],unresolved_ids=[])
               for i,score in enumerate(scores) if not score}
    passed = [[] for _ in poses]
    hints = {}
    pool = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init,initargs=(model,)) if workers>1 else None
    try:
        for idx,probe in station_order():
            stop()
            if time.monotonic()-start >= budget_s:
                break
            x = float(grid[idx])
            ids = np.flatnonzero(mask(x))
            entry = records.setdefault(idx,dict(index=idx,x_m=x,reach_bound_count=len(ids),
                checked_ids=[],solutions=[],unresolved_ids=[]))
            if probe and len(ids)>16:
                ids=ids[np.linspace(0,len(ids)-1,16,dtype=int)]
            already=set(entry["checked_ids"])
            ids=np.array([i for i in ids if int(i) not in already],dtype=int)
            if not len(ids): continue
            transform = product.copy(); transform[0,3]=x
            scene.place(inv@transform)
            # Work in bounded chunks: CPU workers never access ROS; all scene
            # checks happen in the parent under the same verified placement.
            for offset in range(0,len(ids),max(8,workers*2)):
                stop()
                if time.monotonic()-start >= budget_s: break
                chunk=ids[offset:offset+max(8,workers*2)]
                positions=origin[chunk]+(x-product[0,3])*axis
                rs=rotations[chunk]
                seeds=[hints.get(int(i),scene.arm) for i in chunk]
                gpu=axial_gpu_seed_batch(model,positions,rs,seeds,backend,stop)
                tasks=[]
                for j,(p,r,seed) in enumerate(zip(positions,rs,seeds)):
                    proposals=([gpu[j]] if len(gpu)==len(chunk) else [])+list(model.seeds(seed,4))
                    tasks.append((p,r,proposals))
                # First try the existing exact joint hint/GPU seed; expensive
                # alternate branches are only needed for failed or colliding poses.
                fast=[(p,r,seeds[:1]) for p,r,seeds in tasks]
                values=pool.map(_job,fast) if pool else (_solve(model,t) for t in fast)
                retry=[]
                def admit(i,candidates,p,r):
                    for candidate in candidates:
                        verified=_checked(model,candidate["joints_rad"],p,r)
                        if verified is not None and scene.valid(verified["joints_rad"]):
                            entry["solutions"].append(dict(pose_index=i,**verified))
                            passed[i].append(idx); hints[i]=np.asarray(verified["joints_rad"])
                            return True
                    return False
                for j,(i,candidates,p,r) in enumerate(zip(chunk,values,positions,rs)):
                    stop()
                    if admit(int(i),candidates,p,r):
                        entry["checked_ids"].append(int(i))
                    else: retry.append(j)
                fallback=[(tasks[j][0],tasks[j][1],tasks[j][2][1:]) for j in retry]
                values=pool.map(_job,fallback) if pool else (_solve(model,t) for t in fallback)
                for j,candidates in zip(retry,values):
                    stop()
                    i=int(chunk[j]); entry["checked_ids"].append(i)
                    if not admit(i,candidates,positions[j],rs[j]):
                        entry["unresolved_ids"].append(i)
            scene.verify()
            ranked[idx]=len(entry["solutions"])*entry["reach_bound_count"]/max(1,len(entry["checked_ids"]))
            progress(f"[ATX] {'Coarse probe' if probe else 'Detailed scan'} X={x:.6f} m: "
                     f"{len(entry['solutions'])}/{len(entry['checked_ids'])} checked poses passed; "
                     f"{len(records)}/{len(grid)} stations screened; {time.monotonic()-start:.1f}s")
    finally:
        if pool: pool.shutdown(wait=True,cancel_futures=True)
    stations=sorted(records.values(),key=lambda s:s["index"])
    best=max(stations,key=lambda s:len(s["solutions"]),default=None)
    complete=(len(stations)==len(grid) and all(len(s["checked_ids"])==s["reach_bound_count"] for s in stations))
    # Only fully examined stations contribute to the best-zone interval;
    # a gap in sampling is not evidence of a continuous feasible interval.
    complete_stations=[s for s in stations if len(s["checked_ids"])==s["reach_bound_count"]]
    max_pass=max((len(s["solutions"]) for s in complete_stations),default=0)
    zone=intervals(grid,[s["index"] for s in complete_stations if max_pass and len(s["solutions"])>=.8*max_pass])
    return dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,best_zone_sampled_m=zone,
        poses=poses,world_x_m=grid.tolist(),reach_bound_counts=scores,stations=stations,
        reach_bound_x_m=[[float(a-1e-8),float(b+1e-8)] if ok else None
                         for a,b,ok in zip(lower,upper,eligible)],
        complete=complete,best_x_m=best["x_m"] if best and best["solutions"] else None,
        best_pass_count=len(best["solutions"]) if best else 0,
        sampled_intervals=[intervals(grid,p) for p in passed],
        backend=backend.name,gpu_batches=backend.gpu_calls,workers=workers,
        elapsed_s=time.monotonic()-start,joint_names=JOINTS,
        note="Independent axial pose and collision checks only. Unresolved is not proof of infeasibility. No motion or coating coverage certified.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("request",type=Path); parser.add_argument("mesh",type=Path)
    parser.add_argument("output",type=Path); parser.add_argument("stop",type=Path)
    args=parser.parse_args()
    request=json.loads(args.request.read_text())
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from AT3_Scene import Session
    rclpy.init()
    node=rclpy.create_node("robot1_atx_pose_feasibility")
    session=None
    def stop():
        if args.stop.exists(): raise RuntimeError("ATX cancelled")
    try:
        product=np.asarray(request["product"]); robot=np.asarray(request["robot"])
        with np.load(args.mesh,allow_pickle=False) as mesh:
            session=Session(node,mesh["vertices"]/1000.,mesh["faces"],np.linalg.inv(robot)@product)
        model=AxialIK(session.read_description("move_group"),"openarmx_body_link0","openarmx_left_hand_tcp",JOINTS)
        client=node.create_client(GetStateValidity,"/check_state_validity")
        def valid(q):
            req=GetStateValidity.Request()
            req.robot_state=copy.deepcopy(session.original.robot_state)
            req.robot_state.is_diff=False
            js=req.robot_state.joint_state
            positions=list(js.position)
            for name,value in zip(JOINTS,q): positions[list(js.name).index(name)]=float(value)
            js.position=positions
            req.group_name=""
            return bool(session.call(client,req).valid)
        session.valid=valid
        result=scan(model,request["poses"],product,robot,request["lo"],request["hi"],request["step"],
                    session,workers=request["workers"],stop=stop,progress=lambda s:print(s,flush=True),
                    budget_s=request.get("budget_s",240.))
    finally:
        try:
            if session is not None: session.restore()
        finally:
            node.destroy_node(); rclpy.shutdown()
    stop()
    args.output.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
