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


def _fast_batch(model, tasks, scene, pool, workers, stop, *, hole_ik_only=False):
    """Same ordered seeds/admission as V1, but stop solving a pose upon PASS.

    Each pose is independent; a round may solve/check multiple poses against
    the SAME verified station. Never cache a collision reply or skip CPU FK.
    """
    count=len(tasks)
    accepted=[None]*count
    pending=list(range(count))
    # V1 deduplicates within the fallback seed list (not against the first).
    seen=[[] for _ in tasks]
    max_seeds=max((len(t[2]) for t in tasks),default=0)
    for seed_index in range(max_seeds):
        stop()
        active=[i for i in pending if seed_index<len(tasks[i][2])]
        if not active:break
        work=[(tasks[i][0],tasks[i][1],tasks[i][2][seed_index:seed_index+1]) for i in active]
        values=(pool.map(_job,work,chunksize=max(1,len(work)//(workers*4)))
                if pool else (_solve(model,t) for t in work))
        verified=[]; indices=[]
        for i,candidates in zip(active,values):
            stop()
            for candidate in candidates:
                q=np.asarray(candidate["joints_rad"])
                if seed_index>0:
                    if any(np.linalg.norm(q-a)<1e-4 for a in seen[i]):continue
                    seen[i].append(q)
                value=_checked(model,q,tasks[i][0],tasks[i][1])
                if value is not None:
                    indices.append(i);verified.append(value)
        if verified:
            joints=[v["joints_rad"] for v in verified]
            if hole_ik_only:
                # Exact CPU FK and joint bounds already checked above.
                # These candidates are provisional, not collision PASS.
                valid=[True]*len(joints)
            else:
                valid_many=getattr(scene,"valid_many",None)
                valid=valid_many(joints) if valid_many is not None else [scene.valid(q) for q in joints]
            if len(valid)!=len(verified):raise RuntimeError("Incomplete ATX collision batch")
            for i,value,ok in zip(indices,verified,valid):
                stop()
                if ok:accepted[i]=value
        pending=[i for i in pending if accepted[i] is None]
        if not pending:break
    return accepted


def _check_atx_initial_product(session):
    """Verify the same CAD at a known original pose, never a different mesh.

    ATX stations are computed from the immutable request product/robot
    transforms, independently of Session.base. For ATX only, base may record
    the verified live original pose so place/restore can transact safely.
    """
    from AT3_Scene import pose_matrix, rigid
    obj=session.original_product
    try:
        session.check_product(obj,session.base)
        return
    except RuntimeError as original:
        # Existing mesh may simply retain a previous World X. Recover only
        # from exact CAD identity, including every triangle and vertex.
        try:
            if len(obj.meshes)!=1 or len(obj.mesh_poses)!=1:
                raise ValueError("Unexpected product geometry")
            live=pose_matrix(obj.mesh_poses[0])
            if hasattr(obj,"pose"):
                live=rigid(pose_matrix(obj.pose)@live)
            mesh=obj.meshes[0]
            vertices=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
            faces=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
            if vertices.shape!=session.vertices.shape or faces.shape!=session.faces.shape:
                raise ValueError("Different CAD dimensions")
            candidates=[live]
            # Some publishers bake a translation into mesh coordinates. A
            # centroid-derived translation is only a hypothesis and must pass
            # the exact existing full mesh and frame verification below.
            actual=vertices@live[:3,:3].T+live[:3,3]
            shifted=live.copy()
            shifted[:3,3]=actual.mean(axis=0)-session.vertices.mean(axis=0)@live[:3,:3].T
            candidates.append(shifted)
            # If a publisher baked a rotation as well, use ordered topology
            # to propose a proper rigid transform (no scale/reflection).
            # Never use nearest-neighbour fitting to authorize a scene write.
            if (np.array_equal(faces,session.faces) and np.isfinite(actual).all()):
                source=session.vertices-session.vertices.mean(axis=0)
                centered=actual-actual.mean(axis=0)
                u,_,vt=np.linalg.svd(source.T@centered)
                correction=np.eye(3)
                correction[2,2]=1. if np.linalg.det(vt.T@u.T)>0 else -1.
                rotation=vt.T@correction@u.T
                fitted=np.eye(4)
                fitted[:3,:3]=rotation
                fitted[:3,3]=actual.mean(axis=0)-session.vertices.mean(axis=0)@rotation.T
                candidates.append(fitted)
            for candidate in candidates:
                try:
                    session.check_product(obj,rigid(candidate))
                except (RuntimeError,ValueError):
                    continue
                delta=np.linalg.norm(candidate[:3,3]-session.base[:3,3])*1000.
                session.base=candidate.copy()
                print(f"[ATX SCENE] Same CAD verified at its original live pose "
                      f"(translation delta {delta:.3f} mm). Temporary scan placements "
                      "use the selected World pose; original scene will be restored.",flush=True)
                return
        except (AttributeError,TypeError,ValueError,np.linalg.LinAlgError):
            pass
        raise RuntimeError(str(original)+"; ATX cannot verify the existing object as the same CAD "
                           "at a different pose. Check the Robot 1 collision scene and selected product.") from original


def _legacy_scene_class():
    from AT3_Scene import Session
    class LegacyATXScene(Session):
        check_initial_product=_check_atx_initial_product
    return LegacyATXScene


def _fast_scene_class():
    """Reuse the tested pose-only MOVE path, but keep ATX's original
    service timeouts, runtime checks, full fingerprint and cleanup semantics.
    AT2/AT3/AT4 use their own unmodified classes.
    """
    from AT3_Scene import Session
    from AT4_Scene import MovingScene, AnalysisBudget
    class FastATXScene(MovingScene):
        call=Session.call
        verify_fake=Session.verify_fake
        fingerprint=staticmethod(Session.fingerprint)
        check_initial_product=_check_atx_initial_product
        def __init__(self,node,vertices,faces,base):
            super().__init__(node,vertices,faces,base,AnalysisBudget(float("inf")))
    return FastATXScene


class CollisionServiceInterrupted(RuntimeError):
    """No verified reply. Stop this scan without interpreting it as collision."""


def collision_requests(node,session,client,make_request,joints,stop,*,progress=print):
    """Bound ROS backlog and drain each window before retrying or moving X.

    GPU/CPU IK batching stays unchanged. A late reply is accepted only while
    the same station is held and verified; no duplicate outstanding requests.
    """
    import rclpy
    out=[]
    offset=0
    width=getattr(session,"_atx_collision_window",4)
    def wait_ready():
        for attempt in range(2):
            stop()
            if client.wait_for_service(timeout_sec=6.):return
            progress(f"[ATX COLLISION] {client.srv_name} unavailable (attempt {attempt+1}/2)")
        raise CollisionServiceInterrupted(f"Service unavailable: {client.srv_name}")
    while offset<len(joints):
        stop()
        wait_ready()
        batch=joints[offset:offset+width]
        futures=[client.call_async(make_request(q)) for q in batch]
        # One bounded deadline per window, not per request. Leave placement
        # unchanged while draining outstanding read-only requests.
        deadline=time.monotonic()+15.
        for future in futures:
            if not future.done():
                rclpy.spin_until_future_complete(node,future,timeout_sec=max(0.,deadline-time.monotonic()))
        if any(not f.done() for f in futures):
            progress(f"[ATX COLLISION] slow reply at fixed X; draining {sum(not f.done() for f in futures)} outstanding requests; switching to single-request checks")
            width=1
            if session is not None:session._atx_collision_window=1
            deadline=time.monotonic()+15.
            for future in futures:
                if not future.done():
                    rclpy.spin_until_future_complete(node,future,timeout_sec=max(0.,deadline-time.monotonic()))
            if any(not f.done() for f in futures):
                raise CollisionServiceInterrupted(f"Service timeout: {client.srv_name}; outstanding replies did not drain")
            if session is not None:session.verify()
        # All previous calls have finished. A missing/errored reply can be
        # retried once at the same station, with one request in flight.
        for q,future in zip(batch,futures):
            try:response=future.result()
            except Exception:response=None
            if response is None:
                stop()
                width=1
                if session is not None:
                    session._atx_collision_window=1
                    session.verify()
                progress(f"[ATX COLLISION] missing reply; retrying one request at unchanged X")
                wait_ready()
                retry=client.call_async(make_request(q))
                rclpy.spin_until_future_complete(node,retry,timeout_sec=15.)
                if not retry.done():
                    raise CollisionServiceInterrupted(f"Service timeout: {client.srv_name}; single-request retry did not drain")
                try:response=retry.result()
                except Exception:response=None
                if response is None:
                    raise CollisionServiceInterrupted(f"Service returned no result: {client.srv_name}")
            out.append(bool(response.valid))
        offset+=len(batch)
        stop()
    return out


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


def validate_hole_ik_only(poses):
    """The opt-in is exclusive to explicitly marked manual insertion planes."""
    if not poses or len({p.get("group_id") for p in poses})!=1:
        raise ValueError("Provisional Hole ATX requires one explicit insertion-plane group")
    for p in poses:
        n=np.asarray(p.get("nozzle_mm"),float)
        h=np.asarray(p.get("surface_mm"),float)
        q=np.asarray(p.get("quat_xyzw"),float)
        if (p.get("hole_route") is not True or p.get("face")!=-1 or p.get("surface_id")!=-1
                or n.shape!=(3,) or h.shape!=(3,) or q.shape!=(4,)
                or not np.isfinite(np.r_[n,h,q]).all()
                or not np.allclose(n,h,atol=1e-6,rtol=0)
                or abs(np.linalg.norm(q)-1)>1e-5):
            raise ValueError("Provisional Hole ATX cannot include ordinary CAD poses")


def scan(model, poses, product, robot, lo, hi, step, scene, *,
         workers=4, backend=None, stop=lambda: None, progress=print,
         budget_s=240., envelope=True, engine="v2", hole_ik_only=False):
    """Rank full grid by conservative reach support; exact IK + scene for samples.
    
    Search best envelope stations first, then every other potentially reachable
    station in both directions. A time budget never declares untested poses bad.
    """
    if engine not in ("v1","v2"):raise ValueError("Unknown ATX engine")
    if hole_ik_only:validate_hole_ik_only(poses)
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
    progress(f"[ATX {engine.upper()}] {len(poses)} sparse poses; {len(grid)} configured X samples; {workers} CPU IK workers; {backend.name} optional seeds")
    if hole_ik_only:progress("[ATX HOLE] Provisional IK only; no collision service or X scene placement. Full collision validation required at AT2.")
    records = {i:dict(index=i,x_m=float(grid[i]),reach_bound_count=0,checked_ids=[],solutions=[],unresolved_ids=[])
               for i,score in enumerate(scores) if not score}
    passed = [[] for _ in poses]
    hints = {}
    pool = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init,initargs=(model,)) if workers>1 else None
    interrupted=None
    prior_entry=None
    try:
        for idx,probe in station_order():
            stop()
            if time.monotonic()-start >= budget_s:
                break
            x = float(grid[idx])
            ids = np.flatnonzero(mask(x))
            prior_entry=copy.deepcopy(records.get(idx))
            entry = records.setdefault(idx,dict(index=idx,x_m=x,reach_bound_count=len(ids),
                checked_ids=[],solutions=[],unresolved_ids=[]))
            if probe and len(ids)>16:
                ids=ids[np.linspace(0,len(ids)-1,16,dtype=int)]
            already=set(entry["checked_ids"])
            ids=np.array([i for i in ids if int(i) not in already],dtype=int)
            if not len(ids): continue
            transform = product.copy(); transform[0,3]=x
            if not hole_ik_only:scene.place(inv@transform)
            # Work in bounded chunks: CPU workers never access ROS; all scene
            # checks happen in the parent under the same verified placement.
            chunk_size=(128 if backend.cp is not None else max(16,workers*4)) if engine=="v2" else max(8,workers*2)
            for offset in range(0,len(ids),chunk_size):
                stop()
                if time.monotonic()-start >= budget_s: break
                chunk=ids[offset:offset+chunk_size]
                positions=origin[chunk]+(x-product[0,3])*axis
                rs=rotations[chunk]
                seeds=[hints.get(int(i),scene.arm) for i in chunk]
                gpu=axial_gpu_seed_batch(model,positions,rs,seeds,backend,stop)
                tasks=[]
                for j,(p,r,seed) in enumerate(zip(positions,rs,seeds)):
                    proposals=([gpu[j]] if len(gpu)==len(chunk) else [])+list(model.seeds(seed,4))
                    tasks.append((p,r,proposals))
                if engine=="v2":
                    # A large GPU launch need not make CPU cancellation and
                    # the existing scan budget wait for 128 difficult IK poses.
                    cpu_chunks=max(16,workers*4)
                    for begin in range(0,len(chunk),cpu_chunks):
                        stop()
                        if time.monotonic()-start >= budget_s:break
                        part=chunk[begin:begin+cpu_chunks]
                        values=_fast_batch(model,tasks[begin:begin+cpu_chunks],scene,pool,workers,stop,hole_ik_only=hole_ik_only)
                        for i,value in zip(part,values):
                            i=int(i)
                            entry["checked_ids"].append(i)
                            if value is None:
                                entry["unresolved_ids"].append(i)
                            else:
                                entry["solutions"].append(dict(pose_index=i,**value))
                                passed[i].append(idx)
                                hints[i]=np.asarray(value["joints_rad"])
                    continue
                # First try the existing exact joint hint/GPU seed; expensive
                # alternate branches are only needed for failed or colliding poses.
                fast=[(p,r,seeds[:1]) for p,r,seeds in tasks]
                values=pool.map(_job,fast) if pool else (_solve(model,t) for t in fast)
                retry=[]
                def admit(i,candidates,p,r):
                    for candidate in candidates:
                        verified=_checked(model,candidate["joints_rad"],p,r)
                        if verified is not None and (hole_ik_only or scene.valid(verified["joints_rad"])):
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
            if not hole_ik_only:scene.verify()
            ranked[idx]=len(entry["solutions"])*entry["reach_bound_count"]/max(1,len(entry["checked_ids"]))
            progress(f"[ATX] {'Coarse probe' if probe else 'Detailed scan'} X={x:.6f} m: "
                     f"{len(entry['solutions'])}/{len(entry['checked_ids'])} checked poses "+
                     ("IK-provisional; " if hole_ik_only else "passed; ")+
                     f"{len(records)}/{len(grid)} stations screened; {time.monotonic()-start:.1f}s")
    except CollisionServiceInterrupted as exc:
        # No placement change after an unconfirmed collision batch. Preserve
        # previously verified stations only, including an earlier probe of this
        # station, never partially admitted results from this visit.
        if prior_entry is None:records.pop(idx,None)
        else:records[idx]=prior_entry
        interrupted=str(exc)
        progress(f"[ATX COLLISION] {interrupted}; scan stopped with verified partial results only. Unchecked poses remain unknown.")
    finally:
        if pool: pool.shutdown(wait=True,cancel_futures=True)
    # Rebuild intervals from retained, verified entries (including rollback).
    passed=[[] for _ in poses]
    for i,entry in records.items():
        for solution in entry["solutions"]:passed[solution["pose_index"]].append(i)
    stations=sorted(records.values(),key=lambda s:s["index"])
    best=max(stations,key=lambda s:len(s["solutions"]),default=None)
    complete=(len(stations)==len(grid) and all(len(s["checked_ids"])==s["reach_bound_count"] for s in stations))
    # Only fully examined stations contribute to the best-zone interval;
    # a gap in sampling is not evidence of a continuous feasible interval.
    complete_stations=[s for s in stations if len(s["checked_ids"])==s["reach_bound_count"]]
    max_pass=max((len(s["solutions"]) for s in complete_stations),default=0)
    zone=intervals(grid,[s["index"] for s in complete_stations if max_pass and len(s["solutions"])>=.8*max_pass])
    return dict(status="ATX_HOLE_IK_PROVISIONAL" if hole_ik_only else "ATX_POSE_FEASIBILITY_ONLY",
        **({"collision_validation":"DEFERRED_TO_AT2"} if hole_ik_only else {}),executable=False,best_zone_sampled_m=zone,
        poses=poses,world_x_m=grid.tolist(),reach_bound_counts=scores,stations=stations,
        reach_bound_x_m=[[float(a-1e-8),float(b+1e-8)] if ok else None
                         for a,b,ok in zip(lower,upper,eligible)],
        complete=complete and interrupted is None,**({"interruption_reason":interrupted} if interrupted else {}),best_x_m=best["x_m"] if best and best["solutions"] else None,
        best_pass_count=len(best["solutions"]) if best else 0,
        sampled_intervals=[intervals(grid,p) for p in passed],
        backend=backend.name,gpu_batches=backend.gpu_calls,workers=workers,
        elapsed_s=time.monotonic()-start,joint_names=JOINTS,
        note=("Provisional independent axial IK and joint bounds only; collision validation deferred to AT2. " 
              if hole_ik_only else "Independent axial pose and collision checks only. ")+
             "Unresolved is not proof of infeasibility. No motion or coating coverage certified.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("request",type=Path); parser.add_argument("mesh",type=Path)
    parser.add_argument("output",type=Path); parser.add_argument("stop",type=Path)
    args=parser.parse_args()
    request=json.loads(args.request.read_text())
    hole_ik_only=request.get("hole_ik_only",False)
    if type(hole_ik_only) is not bool:raise ValueError("Invalid Hole ATX mode")
    if hole_ik_only:validate_hole_ik_only(request["poses"])
    engine=os.environ.get("OPENARMX_ATX_ENGINE","v2").lower()
    if engine not in ("v1","v2"):raise ValueError("OPENARMX_ATX_ENGINE must be v1 or v2")
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    rclpy.init()
    node=rclpy.create_node("robot1_atx_pose_feasibility")
    session=None
    def stop():
        if args.stop.exists(): raise RuntimeError("ATX cancelled")
    try:
        product=np.asarray(request["product"]); robot=np.asarray(request["robot"])
        scene_type=_fast_scene_class() if engine=="v2" else _legacy_scene_class()
        with np.load(args.mesh,allow_pickle=False) as mesh:
            session=scene_type(node,mesh["vertices"]/1000.,mesh["faces"],np.linalg.inv(robot)@product)
        model=AxialIK(session.read_description("move_group"),"openarmx_body_link0","openarmx_left_hand_tcp",JOINTS)
        if not hole_ik_only:
            client=node.create_client(GetStateValidity,"/check_state_validity")
            def make_request(q):
                req=GetStateValidity.Request()
                req.robot_state=copy.deepcopy(session.original.robot_state)
                req.robot_state.is_diff=False
                js=req.robot_state.joint_state
                positions=list(js.position)
                for name,value in zip(JOINTS,q): positions[list(js.name).index(name)]=float(value)
                js.position=positions
                req.group_name=""
                return req
            def valid(q):
                return bool(session.call(client,make_request(q)).valid)
            session.valid=valid
            if engine=="v2":
                session.valid_many=lambda qs:collision_requests(node,session,client,make_request,qs,stop,progress=lambda s:print(s,flush=True))
        result=scan(model,request["poses"],product,robot,request["lo"],request["hi"],request["step"],
                    session,workers=request["workers"],stop=stop,progress=lambda s:print(s,flush=True),
                    budget_s=request.get("budget_s",240.),engine=engine,hole_ik_only=hole_ik_only)
        if hole_ik_only:session.verify_fake()
    finally:
        try:
            if session is not None: session.restore()
        finally:
            node.destroy_node(); rclpy.shutdown()
    stop()
    args.output.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()

