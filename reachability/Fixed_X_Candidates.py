"""Bounded dynamics-aware selection; cached geometry is never an execution plan."""
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

MAX_ALTERNATIVES = 3
RETRY_BUDGET_S = 45.
CACHE_LIMIT = 32
CACHE_BYTES = 4_000_000


def read_cache(path):
    if not path:
        return {}
    try:
        path=Path(path)
        if path.stat().st_size>CACHE_BYTES:
            return {}
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema")!=1 or not isinstance(data.get("entries"),dict):
            return {}
        return dict(list(data["entries"].items())[-CACHE_LIMIT:])
    except (OSError,ValueError,AttributeError,TypeError):
        return {}


def write_cache(path,entries):
    if not path:
        return
    entries=dict(list(entries.items())[-CACHE_LIMIT:])
    while entries:
        data=json.dumps({"schema":1,"entries":entries},allow_nan=False)
        if len(data.encode("utf-8"))<=CACHE_BYTES:
            break
        entries.pop(next(iter(entries)))
    Path(path).write_text(json.dumps({"schema":1,"entries":entries},allow_nan=False),encoding="utf-8")


def cache_key(node,targets):
    """Exact source pose/constraints, model, settings and live numeric limits."""
    from Painting_Plan import model_signature
    constraints=getattr(node,"alternative_constraints",{})
    if not targets or any(t.row_index not in constraints for t in targets):
        return None  # no approval to reconstruct surface poses without metadata
    limits=getattr(node,"_fixed_x_live_limits",None)
    if limits is None:
        return None
    model,v,a,j=limits
    # Disabled jerk limits are represented as null in the hash.
    jerk=None if j is None else [float(x) if np.isfinite(x) else None for x in j]
    try:
        identity={"schema":1,"model":model_signature(model),
            "frame":node.args.frame,"world_x":node.world_x_context.current_x,
            "speed":node.args.fixed_x_paint_speed_mm_s,
            "minimum_speed":getattr(node.args,"fixed_x_min_paint_speed_mm_s",None),
            "tilt":node.args.fixed_x_max_tilt_deg,"roll":node.args.orientation_limit_deg,
            "velocity_scale":node.args.fixed_x_velocity_scale,
            "acceleration_scale":node.args.fixed_x_acceleration_scale,
            "velocity":list(v),"acceleration":list(a),"jerk":jerk,
            "rows":[[t.group_id,t.row_index,t.t,t.x,t.y,t.z,t.qx,t.qy,t.qz,t.qw,
                     asdict(constraints[t.row_index])] for t in targets]}
        # Separate the new recovery from existing circle/edge/hole caches.
        # Preserve the legacy cache identity for all untagged routes.
        if all(t.row_index in getattr(node,"fixed_x_curvature_rows",set()) for t in targets):
            identity["surface_policy"]="CURVATURE_SURFACE_V1"
            windows=getattr(node,"fixed_x_exterior_windows",{})
            if all(t.row_index in windows for t in targets):
                identity["surface_policy"]="EXTERIOR_ADAPTIVE_WINDOW_V1"
                identity["exterior_window"]=[windows[t.row_index] for t in targets]
        return hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    except (AttributeError,ValueError,TypeError,KeyError):
        return None


def cached_candidate(node,start,targets,entry):
    """Reconstruct source knots and plan a NEW approach from live start state."""
    from Fixed_X_Dynamics import source_seeds
    from Painting_Timing import PlanRejected
    from Waypoint_Alternatives import pose_geometry,valid_replacement,axial_roll_deg,validate_alternative_path
    try:
        model=node._fixed_x_live_limits[0]
        poses=np.asarray(entry["poses"],float)
        points=np.asarray(entry["positions"],float)
        if (poses.shape!=(len(targets),7) or points.ndim!=2 or points.shape[1]!=7
                or len(points)>30000 or not np.isfinite(poses).all() or not np.isfinite(points).all()):
            return None
        q=source_seeds(model,points,poses,node.check_stop)
        selected=[]
        for t,p,joints in zip(targets,poses,q):
            node.check_stop()
            c=node.alternative_constraints[t.row_index]
            hit,original=pose_geometry(t,c)
            position,rotation,_,_=model.fk(joints)
            distance=float(np.clip((hit-position)@rotation[:,2],c.minimum_m,c.maximum_m))
            check=valid_replacement(model,joints,distance,hit,original,c,node.args.fixed_x_max_tilt_deg)
            if check is None or abs(axial_roll_deg(original,rotation))>node.args.orientation_limit_deg+1e-6:
                return None
            z=replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6])
            selected.append((z,joints,distance,check[2],check[3]))
        if not validate_alternative_path(model,targets,node.alternative_constraints,selected,
                stop=node.check_stop,tilt_deg=node.args.fixed_x_max_tilt_deg):
            return None
        # Dense FK/collision validation, fresh approach and then strict shared
        # dynamic preflight are required; cached transfer segments are unused.
        result=node.sampled_axial_stroke(start,[z[0] for z in selected],
                [(z[1],0.,z[3],0.) for z in selected],source_knots=True)
        if result is not None:
            return (*result[:3],"REUSED_CERTIFIED_COMPLETE",[z[0] for z in selected])
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,PlanRejected,TimeoutError) as exc:
        node.get_logger().info(f"[FIXED X CACHE] Candidate rejected: {exc}")
    return None


def remember(node,targets,section,cache):
    key=cache_key(node,targets)
    if not key:
        return
    try:
        points=section["segments"][-1]["positions"]
        if len(points)>30000:
            return
        entry={"poses":section["poses"],"positions":points}
        if len(json.dumps(entry,allow_nan=False).encode())>CACHE_BYTES//2:
            return
        cache.pop(key,None)
        cache[key]=entry
        while len(cache)>CACHE_LIMIT:
            cache.pop(next(iter(cache)))
    except (ValueError,TypeError,KeyError,IndexError):
        pass


def choose_certified(node,current,targets,candidates,cache):
    """First successful result wins; if all fail retain the first geometry.

    The first geometry candidate receives the original full optimizer.
    Additional candidates get strict preflight, with at most one additional
    full optimization. Time limit is checked between bounded solver calls.
    """
    from Painting_Plan import capture_section
    first=None
    seen=set()
    retries=0
    optimized_retry=False
    deadline=None
    strict=getattr(node,"fixed_x_preflight",None)
    scope=f"rows {targets[0].row_index}–{targets[-1].row_index}" if targets else "empty section"
    def fingerprint(result,method):
        try:
            data=capture_section(node,targets,result,1,method)
            return hashlib.sha256(json.dumps([data["poses"],data["segments"]],allow_nan=False).encode()).digest()
        except (ValueError,TypeError,AttributeError,ImportError,IndexError,KeyError):
            return None
    def accept(result,method,strict_only=False):
        try:
            return (strict(current,targets,result,method) if strict_only and strict is not None
                    else node.fixed_x_dynamics(current,targets,result,method))
        except TimeoutError as exc:
            return result,method,f"Preflight timeout: {exc}"
    # Reuse only a matching, previously certified candidate. Recompute a
    # collision-checked approach from the actual current state, then run the
    # same strict preflight. A cache miss/rejection uses the normal fast path.
    if cache and strict is not None:
        from Fixed_X_Dynamics import get_limits
        try:
            if not hasattr(node,"_fixed_x_live_limits"):
                node._fixed_x_live_limits=get_limits(node)
            key=cache_key(node,targets)
            if key and key in cache:
                node.get_logger().info(f"[FIXED X CACHE] {scope}: matching prior section; fresh approach and live certification required")
                cached=cached_candidate(node,current,targets,cache[key])
                if cached:
                    checked,method,error=accept(cached,cached[3],True)
                    if checked and error is None:
                        node.get_logger().info(f"[FIXED X CACHE] {scope}: reused candidate passed live preflight")
                        return checked,method,None
                    node.get_logger().info(f"[FIXED X CACHE] Preflight rejected: {error}")
                else:
                    node.get_logger().info("[FIXED X CACHE] Geometry or live approach rejected")
        except (ValueError,TypeError,RuntimeError,TimeoutError,AttributeError) as exc:
            node.get_logger().info(f"[FIXED X CACHE] Reuse unavailable: {exc}")
    candidates=iter(candidates)
    while True:
        node.check_stop()
        if first is not None and (retries>=MAX_ALTERNATIVES or time.monotonic()>=deadline):
            break
        try:
            result,method=next(candidates)
        except StopIteration:
            break
        except TimeoutError as exc:
            if first is None:
                raise
            node.get_logger().info(f"[FIXED X CANDIDATES] Additional search timed out: {exc}")
            break
        if not result:
            continue
        mark=fingerprint(result,method)
        if mark is not None and mark in seen:
            continue
        if mark is not None:
            seen.add(mark)
        if first is None:
            checked,checked_method,error=accept(result,method)
            if error is None and checked:
                return checked,checked_method,None
            first=(checked or result,checked_method,error or "No certified joint trajectory")
            deadline=time.monotonic()+RETRY_BUDGET_S
            node.get_logger().info(f"[FIXED X CANDIDATES] {scope}: first geometry failed dynamics: {first[2]}; trying alternatives")
            continue
        retries+=1
        node.get_logger().info(f"[FIXED X CANDIDATES] {scope}: alternative {retries}/{MAX_ALTERNATIVES}: {method}")
        checked,checked_method,error=accept(result,method,True)
        if error is None and checked:
            node.get_logger().info(f"[FIXED X CANDIDATES] {scope}: {checked_method} passed live preflight")
            return checked,checked_method,None
        node.get_logger().info(f"[FIXED X CANDIDATES] Alternative rejected: {error}")
        if strict is not None and not optimized_retry and time.monotonic()<deadline:
            optimized_retry=True
            checked,checked_method,error=accept(result,method)
            if error is None and checked:
                node.get_logger().info(f"[FIXED X CANDIDATES] {scope}: optimized {checked_method} passed live preflight")
                return checked,checked_method,None
            node.get_logger().info(f"[FIXED X CANDIDATES] Alternative optimization rejected: {error}")
        if retries>=MAX_ALTERNATIVES or time.monotonic()>=deadline:
            break
    if first is not None:
        node._fixed_x_timing_profile=None
        node.get_logger().info("[FIXED X CANDIDATES] No additional certified result; retaining first geometric result.")
        return first
    return None,None,None


def bore_speed_candidates(configured):
    """Configured cruise first; bounded 25 mm/s steps to the approved floor."""
    speed=float(configured)
    if not np.isfinite(speed) or speed<=0.:
        raise ValueError("Invalid configured bore painting speed")
    yield speed
    # A fixed finite ladder is bounded even for an unusually high user setting.
    for fallback in (150.,125.,100.,75.,50.):
        if fallback<speed:
            yield fallback


def choose_bore_speed(node,current,targets,candidate_factory,*,choose=choose_certified):
    """Try the same bounded collision/dynamics-aware search at each speed.

    Only a fully certified result selects a speed. Retain geometry on complete
    failure, without issuing a joint companion. No cache reuse across speeds.
    """
    configured=node.args.fixed_x_paint_speed_mm_s
    first=None
    errors=[]
    scope=f"rows {targets[0].row_index}–{targets[-1].row_index}"
    try:
        for speed in bore_speed_candidates(configured):
            node.check_stop()
            node.args.fixed_x_paint_speed_mm_s=speed
            node._fixed_x_timing_profile=None
            node.get_logger().info(f"[BORE SPEED] {scope}: trying {speed:.1f} mm/s")
            try:
                result,method,error=choose(node,current,targets,candidate_factory(),{})
            except TimeoutError as exc:
                result,method,error=None,None,f"Search timed out: {exc}"
            if result and error is None:
                node.get_logger().info(f"[BORE SPEED] {scope}: certified {speed:.1f} mm/s")
                return result,method,None,speed
            if result and first is None:
                first=(result,method)
            errors.append(f"{speed:.1f} mm/s: {error or 'no connected geometry'}")
            node.get_logger().info(f"[BORE SPEED] {scope}: {errors[-1]}")
        node._fixed_x_timing_profile=None
        error="No certified bore speed; "+"; ".join(errors)
        return (*(first or (None,None)),error,None)
    finally:
        node.args.fixed_x_paint_speed_mm_s=configured
