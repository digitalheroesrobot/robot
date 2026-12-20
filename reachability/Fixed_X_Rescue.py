"""Bounded task-space redundancy search for stationary surface strokes.

No conveyor motion, no wider spray cone or standoff interval. Numerical
hypotheses must pass the existing live scene and approach validation.
"""
from dataclasses import replace
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import (MAX_TILT_DEG, MAX_FIXED_X_TILT_DEG, pose_geometry, valid_replacement,
    solve_replacement, axial_roll_deg, validate_alternative_path, _audit)


def fixed_x_candidates(model, targets, relative_s, seed, velocity, constraints,
                       roll_limit, jump_limit, stop, deadline, log,
                       beam_width=4, seed_count=12, tilt_deg=MAX_TILT_DEG, reverse_first=False):
    """Yield complete connected hypotheses in priority order, not just one.

    Carry multiple independent joint branches, prune bad sampled edges early,
    and attempt the reverse order if the forward search cannot connect.
    A bounded search failure is not a geometric proof.
    """
    if not targets or any(t.row_index not in constraints for t in targets):
        return
    if not math.isfinite(tilt_deg) or not 0. < tilt_deg <= MAX_FIXED_X_TILT_DEG:
        raise ValueError("Invalid fixed-X tilt limit")
    velocity = np.asarray(velocity, dtype=float)
    seed = np.asarray(seed, dtype=float)
    if np.any(~np.isfinite(velocity)) or np.any(velocity <= 0):
        raise ValueError("Invalid joint velocity limits")
    def check():
        stop()
        if time.monotonic() >= deadline:
            raise TimeoutError("fixed-X surface search budget")

    def make_solution(t, constraint, surface, original, q, distance, previous, delta):
        if previous is not None and np.any(np.abs(q-previous) > delta+1e-9):
            return None
        checked = valid_replacement(model, q, distance, surface, original, constraint, tilt_deg)
        if checked is None:
            return None
        p, r, error, tilt = checked
        if abs(axial_roll_deg(original, r)) > roll_limit+1e-6:
            return None
        quat = Rotation.from_matrix(r).as_quat()
        return (replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2]),
                        qx=float(quat[0]),qy=float(quat[1]),qz=float(quat[2]),qw=float(quat[3])),
                q,distance,error,tilt)

    def hypotheses(index, initial, previous=None, delta=None, prefer_constrained=False):
        check()
        t=targets[index]; c=constraints[t.row_index]
        surface, original = pose_geometry(t,c)
        nominal=float(np.linalg.norm(c.tool_offset_m))
        def exact(r,d):
            check()
            result=model.solve(surface-d*r[:,2],r,initial)
            if result is not None:
                return make_solution(t,c,surface,original,result[0],d,previous,delta)
            return None
        def constrained():
            check()
            optimized=solve_replacement(model,t,c,initial,previous=previous,
                delta_limit=delta,tilt_deg=tilt_deg,stop=check,deadline=deadline)
            if optimized is not None:
                return make_solution(t,c,surface,original,optimized[1],optimized[2],previous,delta)
            return None

        # A previously tilted adjacent pose is a strong continuation seed.
        # Avoid paying for a likely failed exact-axis solve at every row.
        # The constrained objective still minimizes tilt; exact-axis IK and
        # polar samples remain available if the warm-start edge is rejected.
        methods=(constrained, lambda:exact(original,nominal)) if prefer_constrained else (
            lambda:exact(original,nominal), constrained)
        for method in methods:
            item=method()
            if item is not None:
                yield item
        # Deterministic polar samples around the recorded spray axis, keeping
        # the same surface target and the exact approved distance interval.
        distances = list(dict.fromkeys((nominal,c.minimum_m,c.maximum_m)))
        for angle in (tilt_deg/2,tilt_deg):
            for azimuth in range(0,360,90):
                phi=math.radians(azimuth)
                r=original @ Rotation.from_rotvec(
                    math.radians(angle)*np.array([math.cos(phi),math.sin(phi),0.])).as_matrix()
                for d in distances:
                    item=exact(r,d)
                    if item is not None:
                        yield item

    def score(item, previous):
        return (item[4]/tilt_deg)**2 + float(np.sum(((item[1]-previous)/np.maximum(model.span,1e-9))**2))
    # Split numerical time between directions. A difficult first endpoint
    # must not consume the reverse attempt's whole budget.
    end_deadline=deadline
    yielded=set()
    def fingerprint(path):
        return tuple(tuple(np.round(item[1],5)) for item in path)
    directions=(True,False) if reverse_first else (False,True)
    for attempt,reverse in enumerate(directions):
        deadline=end_deadline if attempt else min(end_deadline,time.monotonic()+max(0.,end_deadline-time.monotonic())*.60)
        indices=list(range(len(targets)))
        if reverse:
            indices.reverse()
        beam=[]
        try:
            # A warm-start continuation cheaply handles long smooth runs.
            # The wider graph is preserved as a fallback if the continuation
            # dead-ends or the caller rejects its live collision/approach test.
            for s in model.seeds(seed,min(seed_count,2)):
                first=next(hypotheses(indices[0],s),None)
                if first is None:
                    continue
                path=[first]
                for a,b in zip(indices,indices[1:]):
                    previous=path[-1][1]
                    dt=abs(float(relative_s[b]-relative_s[a]))
                    delta=np.minimum(velocity*dt,jump_limit)
                    item=next((v for v in hypotheses(b,previous,previous,delta,prefer_constrained=path[-1][4]>.001)
                               if validate_alternative_path(model,[targets[a],targets[b]],constraints,
                                 [path[-1],v],stop=check,tilt_deg=tilt_deg)),None)
                    if item is None:
                        break
                    path.append(item)
                if len(path)==len(targets):
                    ordered=list(reversed(path)) if reverse else path
                    if validate_alternative_path(model,targets,constraints,ordered,
                                                 stop=check,tilt_deg=tilt_deg):
                        key=fingerprint(ordered)
                        if key not in yielded:
                            yielded.add(key)
                            yield ordered,[_audit(t,constraints[t.row_index],v)
                                           for t,v in zip(targets,ordered)]
                        break
            for s in model.seeds(seed,seed_count):
                for item in hypotheses(indices[0],s):
                    if not any(np.max(np.abs(item[1]-p[-1][1]))<.025 for _,p in beam):
                        beam.append((score(item,seed),[item]))
                        break
                if len(beam)>=beam_width:
                    break
            for a,b in zip(indices,indices[1:]):
                if not beam:
                    break
                dt=abs(float(relative_s[b]-relative_s[a]))
                delta=np.minimum(velocity*dt,jump_limit)
                expanded=[]
                for cost,path in beam:
                    previous=path[-1][1]
                    accepted=0
                    # Keep the previous joint branch and try alternative
                    # surface orientations only if needed to make a valid edge.
                    for item in hypotheses(b,previous,previous,delta,prefer_constrained=path[-1][4]>.001):
                        if not validate_alternative_path(model,[targets[a],targets[b]],constraints,
                                                         [path[-1],item],stop=check,tilt_deg=tilt_deg):
                            continue
                        if any(np.max(np.abs(item[1]-p[-1][1]))<.025 for _,p in expanded):
                            continue
                        expanded.append((cost+score(item,previous),path+[item]))
                        accepted+=1
                        if accepted>=2 or len(expanded)>=beam_width*2 or item[4]<.001:
                            break
                beam=sorted(expanded,key=lambda v:v[0])[:beam_width]
                if not beam:
                    log(f"[FIXED X RESCUE] {'reverse' if reverse else 'forward'} disconnected at row {targets[b].row_index}")
            for _,path in beam:
                if len(path)!=len(targets):
                    continue
                if reverse:
                    path=list(reversed(path))
                key=fingerprint(path)
                if key not in yielded and validate_alternative_path(model,targets,constraints,path,stop=check,tilt_deg=tilt_deg):
                    yielded.add(key)
                    yield path,[_audit(t,constraints[t.row_index],v) for t,v in zip(targets,path)]
        except TimeoutError:
            log(f"[FIXED X RESCUE] {'reverse' if reverse else 'forward'} numerical budget exhausted")
    log("[FIXED X RESCUE] No further complete numerical hypotheses")


def partition_surface_runs(model, targets, relative_s, seed, velocity, constraints,
                           roll_limit, jump_limit, stop, log, tilt_deg=MAX_TILT_DEG):
    """Find long contiguous numerical hypotheses before blind subdivision.

    An unsolved row is retained, not geometrically rejected. The backend must
    independently validate every returned run in its live planning scene.
    """
    if not targets or any(t.row_index not in constraints for t in targets):
        return [(targets,None)]
    velocity=np.asarray(velocity,dtype=float)
    seed=np.asarray(seed,dtype=float)
    if not math.isfinite(tilt_deg) or not 0. < tilt_deg <= MAX_FIXED_X_TILT_DEG:
        raise ValueError("Invalid fixed-X tilt limit")
    if np.any(~np.isfinite(velocity)) or np.any(velocity<=0):
        raise ValueError("Invalid joint velocity limits")
    sections=[]
    run=[]
    path=[]
    last=seed

    def flush():
        nonlocal run,path
        if run:
            proposal=path if len(path)==len(run) and len(run)>=2 else None
            if proposal and not validate_alternative_path(model,run,constraints,proposal,
                                                          stop=stop,tilt_deg=tilt_deg):
                proposal=None
            sections.append((run,proposal))
        run,path=[],[]

    def solve(t,s,previous=None,delta=None,deadline=math.inf):
        result=solve_replacement(model,t,constraints[t.row_index],s,previous=previous,
                                 delta_limit=delta,tilt_deg=tilt_deg,stop=stop,deadline=deadline)
        if result is not None and abs(_audit(t,constraints[t.row_index],result)["roll_deg"])<=roll_limit+1e-6:
            return result
        return None

    for i,t in enumerate(targets):
        stop()
        item=None
        if path:
            previous=path[-1][1]
            delta=np.minimum(velocity*abs(float(relative_s[i]-relative_s[i-1])),jump_limit)
            try:
                item=solve(t,previous,previous,delta,time.monotonic()+1.)
            except TimeoutError:
                item=None
            if item is not None and not validate_alternative_path(model,[run[-1],t],constraints,
                    [path[-1],item],stop=stop,tilt_deg=tilt_deg):
                item=None
        if item is None:
            if path:
                flush()
            # Re-start at the original row, not the next row. A failed edge
            # is not evidence that either endpoint is unreachable.
            deadline=time.monotonic()+1.5
            try:
                for s in model.seeds(last,5):
                    item=solve(t,s,deadline=deadline)
                    if item is not None:
                        break
            except TimeoutError:
                item=None
        if item is None:
            if path:
                flush()
            run.append(t)
        else:
            if run and not path:
                flush()
            run.append(t)
            path.append(item)
            last=item[1]
    flush()
    log("[FIXED X RESCUE] Continuation partition: " + ", ".join(
        f"{s[0].row_index}-{s[-1].row_index} {'NUMERICAL' if p else 'RETRY'}" for s,p in sections))
    return sections
