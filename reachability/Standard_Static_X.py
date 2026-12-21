"""Robot 1 numerical Cartesian feasibility. No scene, execution or timing.

Read-only model/position limits are supplied by Standard_Workspace. A candidate
is a continuous sampled IK witness, not a collision-free executable trajectory.
"""
import json
import time
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

STATIC_BUDGET_S = 150.


def iter_ranked_positions(info):
    """Rank the entire grid lazily, spreading trials across equal-coverage Xs."""
    rows=np.asarray([r[:4] for r in info["coverage_curve"]],float)
    if not len(rows):
        return
    xs=rows[:,0]; scores=rows[:,1]
    remaining=np.ones(len(xs),bool)
    distance=np.full(len(xs),np.inf)
    first=int(np.flatnonzero(xs==info["world_x_m"])[0])
    index=first
    while remaining.any():
        x=float(xs[index]); yield x
        remaining[index]=False
        distance=np.minimum(distance,np.abs(xs-x))
        if not remaining.any():
            break
        tier=np.flatnonzero(remaining & (scores==scores[remaining].max()))
        index=int(max(tier,key=lambda i:(distance[i],-abs(xs[i]-info["reference_x_m"]),-xs[i])))


def ranked_positions(info):
    return list(iter_ranked_positions(info))


def choose_trial(trials, reference):
    """Only rechecked surface coverage is eligible, not point count."""
    valid = [t for t in trials if t.get("coverage_percent") is not None]
    return max(valid, key=lambda t: (t["complete"], t["coverage_percent"],
                                    -abs(t["x"]-reference),-t["x"])) if valid else None


@dataclass(frozen=True)
class Target:
    row_index:int
    t:str
    x:float
    y:float
    z:float
    qx:float
    qy:float
    qz:float
    qw:float
    group_id:str


def make_targets(stroke, transform, first):
    from Standoff_Search import distance_bounds
    from Waypoint_Alternatives import constraints_from_rows
    targets=[]; rows=[]
    for i,p in enumerate(stroke["points"],first):
        pos=transform[:3,:3]@np.asarray(p["nozzle"],float)/1000.+transform[:3,3]
        rot=transform[:3,:3]@Rotation.from_quat(p["quat"]).as_matrix()
        q=Rotation.from_matrix(rot).as_quat()
        targets.append(Target(i,"0",*map(float,pos),*map(float,q),str(stroke["surface_group_id"])))
        v=Rotation.from_quat(p["quat"]).inv().apply((np.asarray(p["surface"])-p["nozzle"])/1000.)
        d=float(np.linalg.norm(v))
        source=("CIRCULAR_VOID_PLANE" if p["face"]<0 else
                "INTERNAL_BORE_SURFACE" if stroke.get("pattern","").startswith("internal_") else "PICKED_SURFACE")
        # No measured advancement cap in standard drafts: retain original distance.
        rows.append(dict(surface_tool_x_m=v[0],surface_tool_y_m=v[1],surface_tool_z_m=v[2],
                         recorded_standoff_m=d,working_distance_mm=max(50.,d*1000.),
                         max_standoff_advance_m=0.,surface_point_source=source))
    bounds=distance_bounds(rows)
    constraints=constraints_from_rows(rows,bounds)
    return targets,{i+first-1:v for i,v in bounds.items()},{
        i+first-1:v for i,v in constraints.items()}


def retained_ranges(stroke, rejected):
    """Never bridge a proven geometric gap or split an internal bore pass."""
    if len(rejected)!=len(stroke["points"]):
        raise ValueError("Geometric mask length mismatch")
    if stroke.get("pattern","").startswith("internal_") and any(rejected):
        return []
    ranges=[]; start=0
    for i,blocked in enumerate([*rejected,True]):
        if blocked:
            if i-start>=2: ranges.append((start,i))
            start=i+1
    return ranges


JUMP_LIMIT=math.radians(15.)
POSITION_TOL=0.0001
ORIENTATION_TOL=math.radians(.1)


def bounded(model,q):
    q=np.asarray(q,float)
    return (q.shape==(7,) and np.isfinite(q).all()
            and np.all(q>=model.lower) and np.all(q<=model.upper))


def pose_target(target,position,rotation):
    q=Rotation.from_matrix(rotation).as_quat()
    return Target(target.row_index,target.t,*map(float,position),*map(float,q),target.group_id)


def selected_pose(target,roll):
    r=Rotation.from_quat([target.qx,target.qy,target.qz,target.qw])
    return pose_target(target,[target.x,target.y,target.z],
                       (r*Rotation.from_rotvec([0.,0.,math.radians(roll)])).as_matrix())


def exact_ik(model,target,seed,stop):
    """Bounded six-dimensional midpoint pose solve for curved joint edges."""
    p=np.array([target.x,target.y,target.z])
    r=Rotation.from_quat([target.qx,target.qy,target.qz,target.qw])
    def residual(q):
        stop()
        xyz,rot,_,_=model.fk(q)
        return np.r_[xyz-p,.25*(r.inv()*Rotation.from_matrix(rot)).as_rotvec()]
    seed=np.clip(seed,model.lower,model.upper)
    answer=least_squares(residual,seed,bounds=(model.lower,model.upper),
                         max_nfev=40,ftol=1e-8,xtol=1e-8,gtol=1e-9)
    q=answer.x
    if not bounded(model,q): return None
    xyz,rot,_,_=model.fk(q)
    if np.linalg.norm(xyz-p)>1e-5 or (r.inv()*Rotation.from_matrix(rot)).magnitude()>1e-4:
        return None
    return q


def check_edge(model,a,b,qa,qb,stop,depth=0):
    """Same dense FK tolerances, with bounded midpoint IK when necessary."""
    stop()
    if not bounded(model,qa) or not bounded(model,qb) or np.max(np.abs(qb-qa))>JUMP_LIMIT:
        return False
    if model.checked_samples([a,b],[(qa,0.,0.,0.),(qb,0.,0.,0.)],stop=stop,
                             sample_validator=lambda i,t,q,p,r: bounded(model,q)) is not None:
        return True
    if depth>=4: return False
    p=(np.array([a.x,a.y,a.z])+np.array([b.x,b.y,b.z]))/2.
    r=Slerp([0.,1.],Rotation.from_quat([[a.qx,a.qy,a.qz,a.qw],[b.qx,b.qy,b.qz,b.qw]]))([.5]).as_matrix()[0]
    middle=pose_target(a,p,r)
    q=exact_ik(model,middle,(qa+qb)/2.,stop)
    return q is not None and check_edge(model,a,middle,qa,q,stop,depth+1) and check_edge(model,middle,b,q,qb,stop,depth+1)


def solve_stroke(model,targets,seed,backend,stop):
    """Warm-start continuous bounded IK; CUDA only proposes seeds.

    Test opposite direction if needed. The checked witness must cover every
    original knot and Cartesian edge. No state-validity or planning service.
    """
    from Painting_Workspace import fast_axial_solve
    from Compute_Backend import axial_gpu_seeds
    positions=np.asarray([[t.x,t.y,t.z] for t in targets])
    orientations=Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    def solve(i,q):
        stop()
        value=fast_axial_solve(model,positions[i],orientations[i],q,stop)
        if value is None:
            stop(); value=model.solve(positions[i],orientations[i],q)
        if value is None or not bounded(model,value[0]) or not math.isfinite(value[1]) or abs(value[1])>180.+1e-6:
            return None
        # Do not trust even a GPU-refined solver's success flag.
        p,r,_,_=model.fk(value[0])
        if (not np.isfinite(p).all() or not np.isfinite(r).all()
                or np.linalg.norm(p-positions[i])>1e-5
                or np.linalg.norm(r[:,2]-orientations[i,:,2])>1e-4):
            return None
        return value
    for reverse in (False,True):
        order=list(range(len(targets)))
        if reverse: order.reverse()
        seeds=list(model.seeds(seed,12))
        distinct=[]
        def trace(initial):
            item=solve(order[0],initial)
            if item is None or any(np.max(np.abs(item[0]-q))<.1 for q in distinct):
                return None
            distinct.append(item[0])
            values=[item]; poses=[selected_pose(targets[order[0]],item[1])]
            for i in order[1:]:
                item=solve(i,values[-1][0])
                if item is None: return None
                pose=selected_pose(targets[i],item[1])
                if not check_edge(model,poses[-1],pose,values[-1][0],item[0],stop):
                    return None
                values.append(item); poses.append(pose)
            if reverse: values.reverse(); poses.reverse()
            return poses,[v[0] for v in values],"KINEMATIC_CARTESIAN"
        # Cheap warm-start first, then independent GPU seed proposals, then
        # the original CPU seeds. A failed proposal never removes CPU search.
        result=trace(seeds[0])
        if result is not None: return result
        if backend is not None and backend.cp is not None:
            for initial in axial_gpu_seeds(model,positions[order[0]],orientations[order[0]],seeds,backend,stop):
                result=trace(initial)
                if result is not None: return result
        for initial in seeds[1:]:
            result=trace(initial)
            if result is not None: return result
    return None


def solve_alternative(model,targets,constraints,seed,backend,stop,deadline,tilt_deg):
    from Waypoint_Alternatives import alternative_candidate
    if any(t.row_index not in constraints for t in targets): return None
    # Synthetic index intervals impose only the existing absolute joint jump,
    # not velocity or acceleration limits in physical time.
    for use_gpu in ((True,False) if backend is not None and backend.cp is not None else (False,)):
        stop()
        result=alternative_candidate(model,targets,list(range(len(targets))),seed,
            [JUMP_LIMIT]*7,constraints,180.,JUMP_LIMIT,stop,deadline,
            gpu_first=use_gpu,tilt_deg=tilt_deg)
        if result is None: continue
        selected,_=result
        poses=[x[0] for x in selected]; joints=[x[1] for x in selected]
        if (len(joints)==len(targets) and all(bounded(model,q) for q in joints)
                and all(np.max(np.abs(b-a))<=JUMP_LIMIT for a,b in zip(joints,joints[1:]))):
            # alternative_candidate already performs dense TCP and original
            # spray-hit/tilt checks using the same bounded model.
            return poses,joints,"KINEMATIC_SURFACE_ALTERNATIVE"
    return None


def validate_candidate(model,strokes,transform,deadline,reach,tilt_deg,backend,progress):
    from Standard_Workspace import standard_geometry_diagnostics
    accepted=[]; first=1; complete=True; rejected_count=0
    # Each independent stroke is checked on its own; no transfer/start state.
    seed=model.center.copy()
    def stop():
        if time.monotonic()>=deadline: raise TimeoutError("kinematic trial budget")
    for index,stroke in strokes:
        if time.monotonic()>=deadline: complete=False; break
        rejected=[]
        for point in stroke["points"]:
            d=standard_geometry_diagnostics(point,transform,reach,tilt_deg)
            rejected.append(bool(d and d["outside"]))
        rejected_count+=sum(rejected)
        for lo,hi in retained_ranges(stroke,rejected):
            if time.monotonic()>=deadline: complete=False; break
            part=dict(stroke,points=stroke["points"][lo:hi])
            targets,_,constraints=make_targets(part,transform,first)
            first+=len(targets)
            progress(f"[KINEMATIC X] Stroke {index+1} samples {lo+1}-{hi}: bounded IK and Cartesian feasibility")
            try:
                result=solve_stroke(model,targets,seed,backend,stop)
                if result is None:
                    result=solve_alternative(model,targets,constraints,seed,backend,stop,deadline,tilt_deg)
            except TimeoutError:
                complete=False; break
            if result is None:
                progress(f"[KINEMATIC X] Stroke {index+1}: no complete kinematic path")
                continue
            selected,joints,method=result
            local=np.linalg.inv(transform); poses=[]
            for t in selected:
                p=local[:3,:3]@np.array([t.x,t.y,t.z])+local[:3,3]
                q=Rotation.from_matrix(local[:3,:3]@Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix()).as_quat()
                poses.append([*(p*1000.).tolist(),*q.tolist()])
            accepted.append(dict(stroke_index=index,point_start=lo,point_end=hi,poses=poses,method=method))
            # Warm-start numerical search only; this is not a planned transfer.
            seed=joints[-1]
            progress(f"[KINEMATIC X] Stroke {index+1}: PASS ({method}); full position bounds checked")
        if not complete: break
    return {"strokes":accepted,"finished":complete,"geometry_rejected":rejected_count,
            "reason":"completed" if complete else "trial time budget reached"}


def search_kinematic(model,strokes,world_product,world_robot,groups,tilt_deg,backend,progress,*,budget_s=STATIC_BUDGET_S):
    from World_X_Search import hand_reach_bound
    reach=hand_reach_bound(model)
    inverse=np.linalg.inv(world_robot); product=np.asarray(world_product,float)
    result={gid:[] for gid in groups}
    # Skip positions with no possible continuous stroke; geometric grid has
    # already evaluated and reported these. Avoid quadratic zero-only scans.
    rows={gid:{r[0]:r for r in info["coverage_curve"] if r[3]>0} for gid,info in groups.items()}
    positions={}
    for gid,info in groups.items():
        if not rows[gid]: continue
        eligible=dict(info,coverage_curve=list(rows[gid].values()))
        if info["world_x_m"] not in rows[gid]:
            eligible["world_x_m"]=max(rows[gid].values(),key=lambda r:(r[1],r[3],-abs(r[0]-info["reference_x_m"])))[0]
        positions[gid]=iter(iter_ranked_positions(eligible))
    grouped={gid:[(i,s) for i,s in enumerate(strokes) if str(s["surface_group_id"])==gid] for gid in groups}
    deadline=time.monotonic()+budget_s
    before=backend.gpu_calls if backend is not None else 0
    while positions and time.monotonic()<deadline:
        for gid,it in list(positions.items()):
            if time.monotonic()>=deadline: break
            x=next(it,None)
            if x is None:
                del positions[gid]; continue
            # No mathematical candidates if a conservative geometric proof
            # already excludes every continuous edge at this X.
            row=rows[gid][x]
            current=product.copy(); current[0,3]=x
            trial_deadline=min(deadline,time.monotonic()+max(8.,budget_s/max(1,len(groups))/2))
            progress(f"[KINEMATIC X] Group {gid} X={x:.4f} m: starting IK/Cartesian (no collision or transfer planning)")
            trial=validate_candidate(model,grouped[gid],inverse@current,trial_deadline,
                                     reach,tilt_deg,backend,progress)
            result[gid].append(dict(x=x,**trial))
            progress(f"[KINEMATIC X] Group {gid} X={x:.4f}: {len(trial['strokes'])} retained strokes; {trial['reason']}")
            expected=[(i,0,len(s["points"])) for i,s in grouped[gid]]
            actual=[(s["stroke_index"],s["point_start"],s["point_end"]) for s in trial["strokes"]]
            if (row[4] and trial["finished"] and actual==expected
                    and all(s["method"]=="KINEMATIC_CARTESIAN" for s in trial["strokes"])):
                del positions[gid]
                progress(f"[KINEMATIC X] Group {gid}: complete original spray geometry has a bounded Cartesian witness; final CAD coverage recheck pending")
    progress(f"[KINEMATIC X] Finished; GPU batches={backend.gpu_calls-before if backend is not None else 0}; untested X remains untested")
    return result
