"""Read historical ATX catalogues as planning hints, never execution authority."""
import hashlib
import json
from pathlib import Path
import numpy as np

JOINT_NAMES=[f"openarmx_left_joint{i}" for i in range(1,8)]
RANGE_KEYS=("workspace_x_min_m","workspace_x_max_m","workspace_x_resolution_mm")


def context_signature(vertices,faces,labels,allowed,profile,spacing,tilt):
    digest=hashlib.sha256()
    for data,dtype in ((vertices,"<f8"),(faces,"<i8"),(labels,"<i8"),(allowed,"u1")):
        array=np.ascontiguousarray(data,dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    settings=json.dumps(dict(profile=profile,spacing=float(spacing),tilt=float(tilt)),
                        sort_keys=True,allow_nan=False,separators=(",",":"))
    digest.update(settings.encode("utf-8"))
    return dict(version=1,geometry_and_settings_sha256=digest.hexdigest())


def _require(condition,message):
    if not condition:raise ValueError(message)


def _vector(value,size):
    a=np.asarray(value,float)
    _require(a.shape==(size,) and np.isfinite(a).all(),"Invalid ATX numeric vector")
    return a


def _ids(values,limit):
    _require(isinstance(values,list) and all(type(i) is int and 0<=i<limit for i in values),
             "Invalid ATX index")
    _require(len(set(values))==len(values),"Duplicate ATX index")
    return set(values)


def _grid(motion):
    lo,hi,mm=(float(motion[k]) for k in RANGE_KEYS)
    step=mm/1000.
    _require(np.isfinite([lo,hi,step]).all() and hi>=lo and step>0,"Invalid World X settings")
    n=int(np.floor((hi-lo)/step+1e-9))
    _require(n<=10000,"ATX World X range too large")
    grid=lo+step*np.arange(n+1)
    if hi-grid[-1]>1e-9:grid=np.r_[grid,hi]
    grid[-1]=hi
    return grid


def _same_pose(a,b):
    return (all(a[k]==b[k] for k in ("pose_id","surface_id","group_id","face"))
            and all(np.allclose(a[k],b[k],atol=1e-6,rtol=0) for k in ("nozzle_mm","surface_mm"))
            and abs(float(np.dot(a["quat_xyzw"],b["quat_xyzw"])))>=1-1e-8)


def load_catalogue(path,vertices,faces,labels,allowed,profile,spacing,product,robot,motion,
                   cancel_event,*,tilt_deg,progress_callback,side_speed_bounds=None,robot_name="robot1",legacy_allowed=None):
    """Validate structure and context; legacy files rebuild only sparse CAD controls."""
    def stop():
        if cancel_event.is_set():raise RuntimeError("ATX load cancelled")
    def invalid(message):raise ValueError(message)
    if Path(path).suffix.lower()!=".json":
        invalid("Use the ATX pose JSON export. CSV contains passed rows only and cannot reconstruct the scan.")
    with open(path,encoding="utf-8") as f:
        result=json.load(f,parse_constant=lambda s:invalid("Non-finite ATX JSON value: "+s))
    _require(isinstance(result,dict) and result.get("status") in ("ATX_POSE_FEASIBILITY_ONLY","ATX_HOLE_IK_PROVISIONAL")
        and result.get("executable") is False,"Not an independent ATX pose catalogue")
    _require(robot_name in ("robot1","robot2","robot3"),"Unsupported ATX robot")
    expected=JOINT_NAMES if robot_name=="robot1" else [f"openarmx_{robot_name}_left_joint{i}" for i in range(1,8)]
    _require(result.get("robot_name","robot1")==robot_name and result.get("joint_names")==expected,
             f"Not a {robot_name} left-arm ATX catalogue")
    grid=_grid(motion)
    saved=np.asarray(result["world_x_m"],float)
    _require(saved.shape==grid.shape and np.allclose(saved,grid,atol=1e-9,rtol=0),
        "Configured World X range or resolution differs from saved ATX")
    for key,current in (("product_world_transform",product),("robot_world_transform",robot)):
        old=np.asarray(result[key],float); current=np.asarray(current,float).copy()
        _require(old.shape==(4,4) and np.isfinite(old).all(),"Invalid saved transform")
        if key=="product_world_transform":
            current[0,3]=old[0,3] # ATX scanned absolute World X, independent of current conveyor X.
        _require(np.allclose(old,current,atol=1e-9,rtol=0),key+" differs from saved ATX")
    # Never trust a private geometry guide from external JSON.
    result.pop("_standard_geometry",None)
    result.pop("_side_schedule",None)
    result.pop("_manual_side_source",None) # transient opt-in conversion, never trusted from JSON
    poses=result["poses"]; n=len(poses)
    _require(n>0,"ATX contains no sparse poses")
    selected=result["selected_surface_ids"]
    hole=result.get("manual_controls") is True and selected==[-1] and all(p.get("hole_route") is True for p in poses)
    provisional=result["status"]=="ATX_HOLE_IK_PROVISIONAL"
    _require((not provisional or hole) and
             (result.get("collision_validation")=="DEFERRED_TO_AT2" if provisional else
              result.get("collision_validation") is None),
             "Invalid provisional Hole ATX provenance")
    _require(isinstance(selected,list) and selected and all(type(p) is int and (p>=0 or hole and p==-1) for p in selected)
        and len(set(selected))==len(selected),"Invalid selected surface IDs")
    _require(hole or set(selected)<=set(np.asarray(labels)[np.asarray(allowed,bool)].tolist()),
             "Saved surfaces are not all currently eligible")
    assignments={}
    for i,p in enumerate(poses):
        stop()
        _require(p["pose_id"]==i+1 and p["surface_id"] in selected and type(p["group_id"]) is int
            and p["group_id"]>0 and type(p["face"]) is int and ((hole and p["face"]==p["surface_id"]==-1)
            or (not p.get("hole_route") and 0<=p["face"]<len(faces)
            and allowed[p["face"]] and labels[p["face"]]==p["surface_id"])) ,"ATX pose/face/group mismatch")
        _require(assignments.setdefault(p["surface_id"],p["group_id"])==p["group_id"],"Conflicting group assignments")
        for k in ("nozzle_mm","surface_mm"):_vector(p[k],3)
        _require(abs(np.linalg.norm(_vector(p["quat_xyzw"],4))-1)<1e-5,"Invalid pose quaternion")
    # The original selection may include valid CAD surfaces that produced
    # zero geometry-checked sparse controls. Keep their declared assignments
    # rather than inventing poses or rejecting the other saved solutions.
    missing=sorted(set(selected)-set(assignments))
    declared=result.get("selected_group_ids")
    if "selected_group_ids" in result:
        _require(isinstance(declared,list) and all(type(g) is int and g>0 for g in declared)
                 and len(set(declared))==len(declared),"ATX selected group mismatch")
    if "surface_groups" in result:
        saved_groups=result["surface_groups"]
        _require(isinstance(saved_groups,dict) and set(saved_groups)=={str(k) for k in selected}
                 and all(type(g) is int and g>0 for g in saved_groups.values()),
                 "ATX surface groups mismatch")
        _require(all(saved_groups[str(k)]==g for k,g in assignments.items()),"ATX surface groups mismatch")
        assignments={int(k):g for k,g in saved_groups.items()}
    elif missing:
        # Only an explicitly declared single group can establish the missing
        # legacy assignments. Never guess group membership from pose order.
        _require(declared is not None and len(declared)==1
                 and set(assignments.values())==set(declared),
                 "Legacy ATX has surfaces without sparse controls and no complete group assignments; "
                 "regenerate ATX once with the original surface groups")
        assignments.update({k:declared[0] for k in missing})
    groups=sorted(set(assignments.values()))
    if declared is not None:
        _require(sorted(declared)==groups,"ATX selected group mismatch")
    else:
        progress_callback(f"[ATX LOAD] Legacy JSON: recovered group IDs {groups} from saved assignments.")
    result["selected_group_ids"]=groups
    result["surface_groups"]={str(k):v for k,v in assignments.items()}
    result["surfaces_without_sparse_controls"]=missing
    if missing:
        progress_callback(f"[ATX LOAD] {len(missing)} selected surfaces generated no sparse controls: {missing}. "
                          "Retaining all saved poses; these surfaces remain uncovered.")
    from core.standard_spray_patterns import METHOD_LABELS
    legacy_methods="surface_methods" not in result
    methods=result.get("surface_methods",{str(p):"auto" for p in selected})
    _require(set(methods)=={str(p) for p in selected} and all(m in METHOD_LABELS for m in methods.values()),
             "Missing or unknown ATX surface methods")
    result["surface_methods"]=methods
    counts=result["reach_bound_counts"]
    _require(len(counts)==len(grid) and all(type(i) is int and 0<=i<=n for i in counts),"Invalid ATX reach counts")
    bounds=result.get("reach_bound_x_m")
    if bounds is not None:
        _require(len(bounds)==n,"Invalid ATX reach intervals")
        for interval in bounds:
            if interval is not None:
                a,b=_vector(interval,2);_require(a<=b,"Invalid ATX reach interval")
    seen=set();best=None
    for station in result["stations"]:
        stop()
        i=station["index"]
        _require(type(i) is int and 0<=i<len(grid) and i not in seen,"Invalid/duplicate ATX station")
        seen.add(i)
        _require(abs(float(station["x_m"])-grid[i])<=1e-9 and station["reach_bound_count"]==counts[i],
                 "ATX station does not match X grid")
        station["x_m"]=float(grid[i])
        checked=_ids(station["checked_ids"],n)
        passed=_ids([r["pose_index"] for r in station["solutions"]],n)
        unresolved=_ids(station["unresolved_ids"],n)
        _require(passed|unresolved==checked and not passed&unresolved and len(checked)<=counts[i],
                 "Inconsistent ATX checked/pass counts")
        for r in station["solutions"]:
            _vector(r["joints_rad"],7);_vector(r["tcp_robot_m"],3)
            _require(abs(np.linalg.norm(_vector(r["quaternion_robot_xyzw"],4))-1)<1e-5,"Invalid solved quaternion")
        if best is None or len(passed)>len(best["solutions"]):best=station
    _require(type(result["complete"]) is bool and np.isfinite(float(result["elapsed_s"])) and result["elapsed_s"]>=0,
             "Invalid ATX scan summary")
    # Recompute the summary rather than trust stored best-position claims.
    result["best_pass_count"]=len(best["solutions"]) if best else 0
    result["best_x_m"]=best["x_m"] if result["best_pass_count"] else None
    result["world_x_m"]=grid.tolist()
    from core.atx_group_availability import selected_windows
    windows=selected_windows(result)
    result["selected_x_windows"]={str(g):list(band) for g,band in windows.items()}
    full=[s for s in result["stations"] if len(s["checked_ids"])==s["reach_bound_count"]]
    result["complete"]=len(full)==len(grid)
    peak=max((len(s["solutions"]) for s in full),default=0)
    bands=[]
    for i in sorted(s["index"] for s in full if peak and len(s["solutions"])>=.8*peak):
        if bands and i==bands[-1][-1]+1:bands[-1].append(i)
        else:bands.append([i])
    result["best_zone_sampled_m"]=[[float(grid[b[0]]),float(grid[b[-1]])] for b in bands]
    signature=context_signature(vertices,faces,labels,allowed,profile,spacing,tilt_deg)
    if "reuse_context" in result:
        legacy_signature=(context_signature(vertices,faces,labels,legacy_allowed,profile,spacing,tilt_deg)
                          if legacy_allowed is not None else None)
        _require(result["reuse_context"]==signature or (legacy_signature is not None and result["reuse_context"]==legacy_signature),
                 "CAD mesh, paintable surfaces or spray settings changed since ATX")
        _require(not legacy_methods,"Saved ATX selection methods missing")
    else:
        progress_callback("[ATX LOAD] Legacy JSON: checking sparse CAD controls only (no IK scan).")
        from core.trajectory_x_pose import generate_sparse_controls
        regenerated,rejected=generate_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,
            surface_groups=assignments,methods={int(k):v for k,v in methods.items()},tilt_deg=tilt_deg,
            stop=stop,progress_callback=progress_callback,legacy=True)
        _require(len(regenerated)==n and all(_same_pose(a,b) for a,b in zip(poses,regenerated)),
            "Legacy ATX sparse geometry does not match. Rerun ATX once with the original surface methods/settings.")
        _require(rejected==result["geometry_rejections"],"Legacy ATX geometry rejection counts changed")
        # Legacy data cannot prove the historical complete mesh/scene identity.
        # Keep it legacy on re-export and recheck sparse geometry next time.
    if result.get("manual_controls") is True:
        from core.trajectory_x_pose import validate_manual_controls
        validate_manual_controls(poses,vertices,faces,labels,allowed,profile,spacing,tilt_deg,stop)
    if "side_surface" in methods.values():
        from core.atx_side_surface import schedule_config
        from core.trajectory_x_pose import generate_sparse_controls
        # Private CAD guides are rebuilt, never trusted from imported JSON.
        geometry=[]
        regenerated,_=generate_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,
            surface_groups=assignments,methods={int(k):v for k,v in methods.items()},tilt_deg=tilt_deg,
            stop=stop,progress_callback=progress_callback,geometry_callback=geometry.append,
            side_vertical=np.asarray(product)[:3,:3].T@[0.,0.,1.])
        _require(len(regenerated)==n and all(_same_pose(a,b) for a,b in zip(poses,regenerated)),
                 "Side surface CAD guides changed; rerun ATX.")
        result["poses"]=regenerated
        result["_standard_geometry"]=geometry[0]
        result["_side_schedule"]=schedule_config(motion,side_speed_bounds)
    result["loaded_from_file"]=True
    progress_callback(f"[ATX LOAD] Loaded {n} controls, {len(seen)} sampled stations; no IK analysis. Historical results only.")
    return result
