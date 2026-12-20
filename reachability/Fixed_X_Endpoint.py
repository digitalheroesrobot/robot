"""Bounded leading-endpoint recovery using a frozen neighboring surface path.

Numerical proposals only. Callers must certify the complete forward stroke,
including its spray-off approach, before replacing the existing partition.
"""
from dataclasses import replace
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from Waypoint_Alternatives import (
    axial_roll_deg, pose_geometry, solve_replacement, valid_replacement,
    validate_alternative_path,
)


def _cone_projection(rotation, original, tilt_deg):
    """Closest allowed axis to a continuation pose; never expand the cone."""
    axis=rotation[:,2]
    normal=original[:,2]
    angle=math.acos(float(np.clip(axis@normal,-1.,1.)))
    limit=math.radians(tilt_deg)
    if angle<=limit:
        return rotation
    # Move the axis toward the original normal on the shortest great circle.
    cross=np.cross(axis,normal)
    norm=float(np.linalg.norm(cross))
    if norm<1e-10:
        return original
    # Tiny interior margin avoids floating-point rejection at the cone edge.
    return Rotation.from_rotvec(cross/norm*(angle-limit+min(limit,1e-5))).as_matrix()@rotation


def endpoint_candidates(model, targets, anchors, velocity, constraints,
                        roll_limit, jump_limit, stop, log, *, tilt_deg,
                        minimum_speed=.1, budget=12.):
    """Extend a known suffix backwards across 1–3 missing leading rows.

    Try the frozen suffix first, then allow re-solving at most its first
    two/five knots. Keep the final joint configuration and all other suffix
    knots exact. No missing source targets or previous source groups may be
    bridged. Return only paths in their original forward order.
    """
    n = len(targets)
    ids = [t.row_index for t in targets]
    if (n < 3 or len(set(ids)) != n or any(b != a+1 for a,b in zip(ids,ids[1:]))
            or len({t.group_id for t in targets}) != 1
            or any(i not in constraints for i in ids)):
        return
    gap = next((i for i, row in enumerate(ids) if row in anchors), n)
    if not 1 <= gap <= 3 or n-gap < 2 or any(i not in anchors for i in ids[gap:]):
        return
    velocity = np.asarray(velocity, float)
    if (not np.all(np.isfinite(velocity)) or np.any(velocity <= 0)
            or not math.isfinite(minimum_speed) or minimum_speed <= 0
            or not math.isfinite(jump_limit) or jump_limit <= 0):
        return
    deadline = time.monotonic()+budget
    seen = set()

    def check(local_deadline):
        stop()
        if time.monotonic() >= min(local_deadline,deadline):
            raise TimeoutError("endpoint recovery budget")

    def valid(i, q, distance):
        t=targets[i]; c=constraints[t.row_index]
        hit, original=pose_geometry(t,c)
        checked=valid_replacement(model,q,distance,hit,original,c,tilt_deg)
        if checked is None:
            return None
        p,r,error,tilt=checked
        if abs(axial_roll_deg(original,r)) > roll_limit+1e-6:
            return None
        quat=Rotation.from_matrix(r).as_quat()
        return (replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2]),
                        qx=float(quat[0]),qy=float(quat[1]),qz=float(quat[2]),qw=float(quat[3])),
                np.asarray(q,float),float(distance),error,tilt)

    def options(i, suffix, local_deadline):
        t=targets[i]; c=constraints[t.row_index]
        hit, original=pose_geometry(t,c)
        next_q=suffix[0][1]
        next_p,next_r,_,_=model.fk(next_q)
        # Extrapolate the already selected branch, not the uncorrected CSV
        # orientation (which could be tens of degrees away).
        qseed=next_q
        rseed=next_r
        if len(suffix)>1:
            second_q=suffix[1][1]
            qseed=np.clip(2*next_q-second_q,model.lower,model.upper)
            _,second_r,_,_=model.fk(second_q)
            rseed=next_r @ second_r.T @ next_r
        distances=list(dict.fromkeys(float(np.clip(d,c.minimum_m,c.maximum_m))
                     for d in (suffix[0][2],np.linalg.norm(c.tool_offset_m),c.minimum_m,c.maximum_m)))
        attempted=set()
        candidates=[]
        rejected={"exact_ik":0,"constrained_ik":0,"pose_or_joint_limit":0,"joint_jump":0,"forward_edge":0,"timeout":0}
        def accept(q,d):
            item=valid(i,q,d)
            if item is None:
                rejected["pose_or_joint_limit"]+=1
                return
            # The relevant TCP spacing is the *corrected* path spacing.
            # Original CSV spacing can be entirely different after tilting.
            p=model.fk(item[1])[0]
            duration=float(np.linalg.norm(p-next_p))/minimum_speed
            if np.any(np.abs(item[1]-next_q)>jump_limit+1e-9):
                rejected["joint_jump"]+=1
                return
            # A rest-to-cruise endpoint may legitimately take longer than
            # chord/minimum cruise. Rank speed demand, do not reject a ramp
            # using a nominal chord time. Full retiming enforces live limits.
            ratio=np.abs(item[1]-next_q)/np.maximum(velocity*duration,1e-9)
            key=tuple(np.round(item[1],6))
            if key in attempted:
                return
            attempted.add(key)
            # Check the edge in forward order even though IK runs backward.
            if not validate_alternative_path(model,targets[i:i+2],constraints,[item,suffix[0]],
                    stop=lambda:check(local_deadline),tilt_deg=tilt_deg):
                rejected["forward_edge"]+=1
                return
            cost=float(np.linalg.norm((item[1]-qseed)/np.maximum(model.span,1e-9))
                       +.1*np.linalg.norm(np.maximum(0.,ratio-1.)))
            candidates.append((cost,item))

        if t.row_index in anchors:
            a=anchors[t.row_index]
            accept(a[1],a[2])
        # Start with the interpolated/extrapolated nozzle orientation.
        # Retain the exact recorded hit and approved standoff for each pose.
        # Project an extrapolated pose just outside the allowed cone instead
        # of falling all the way back to a distant nominal orientation.
        rotations=[]
        for r in (rseed,next_r):
            projected=_cone_projection(r,original,tilt_deg)
            rotations.append(projected)
            axis=projected[:,2]; normal=original[:,2]
            cross=np.cross(axis,normal)
            angle=math.acos(float(np.clip(axis@normal,-1.,1.)))
            if np.linalg.norm(cross)>1e-10:
                rotations.append(Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle*.2).as_matrix()@projected)
        rotations.append(original)
        tried_axes=[]
        for r in rotations:
            if any(np.linalg.norm(r[:,2]-axis)<1e-6 for axis in tried_axes):
                continue
            tried_axes.append(r[:,2])
            for d in distances:
                check(local_deadline)
                result=model.solve(hit-d*r[:,2],r,qseed)
                if result is not None:
                    accept(result[0],d)
                else:
                    rejected["exact_ik"]+=1
                if len(candidates)>=3:
                    break
            if len(candidates)>=3:
                break
        # Constrained IK with a local joint jump bound. The true speed,
        # acceleration, jerk and collision checks are mandatory later.
        # Cheap exact continuation should not exhaust a local window on
        # speculative additional solves. The expanded windows provide other
        # chances to change the nearby branch.
        if candidates:
            return sorted(candidates,key=lambda z:z[0])[:3]
        trial_seeds=[qseed,next_q,*model.seeds(next_q,4)]
        for seed in trial_seeds:
            if len(candidates)>=2:
                break
            check(local_deadline)
            try:
                item=solve_replacement(model,t,c,seed,previous=next_q,
                    delta_limit=np.full_like(next_q,jump_limit),tilt_deg=tilt_deg,
                    stop=lambda:check(local_deadline),
                    deadline=min(local_deadline,time.monotonic()+.45))
            except TimeoutError:
                rejected["timeout"]+=1
                check(local_deadline)
                continue
            if item is not None:
                accept(item[1],item[2])
            else:
                rejected["constrained_ik"]+=1
        if not candidates:
            log(f"[FIXED X ENDPOINT] Row {t.row_index} numerical rejection counts: {rejected}")
        return sorted(candidates,key=lambda z:z[0])[:3]

    # Per-window budgets keep the small frozen-suffix attempt from consuming
    # the larger local alternatives. The final endpoint is never moved.
    windows=list(dict.fromkeys(min(n-1,gap+k) for k in (0,2,5)))
    for k, frozen_start in enumerate(windows):
        stop()
        if time.monotonic()>=deadline:
            break
        local_deadline=min(deadline,time.monotonic()+(deadline-time.monotonic())/(len(windows)-k))
        frozen=[anchors[row] for row in ids[frozen_start:]]
        log(f"[FIXED X ENDPOINT] Reverse rows {ids[frozen_start-1]}–{ids[0]}, "
            f"preserving rows {ids[frozen_start]}–{ids[-1]}")
        beam=[(0.,frozen)]
        try:
            for i in range(frozen_start-1,-1,-1):
                check(local_deadline)
                expanded=[]
                for cost,path in beam:
                    for edge_cost,item in options(i,path,local_deadline):
                        expanded.append((cost+edge_cost,[item]+path))
                # Keep alternatives distinct even when their costs tie.
                beam=sorted(expanded,key=lambda z:z[0])[:3]
                if not beam:
                    log(f"[FIXED X ENDPOINT] Reverse continuation disconnected at source row {ids[i]}")
                    break
            emitted=0
            for _,path in beam:
                if len(path)!=n:
                    continue
                key=tuple(np.round(np.asarray([v[1] for v in path]).ravel(),6))
                if key in seen:
                    continue
                if not validate_alternative_path(model,targets,constraints,path,
                        stop=lambda:check(local_deadline),tilt_deg=tilt_deg):
                    continue
                seen.add(key)
                yield path
                emitted+=1
                if emitted>=2:
                    break
        except TimeoutError:
            log("[FIXED X ENDPOINT] Local numerical budget exhausted; trying next window")


def optimized_endpoint_candidates(model,targets,anchors,velocity,acceleration,constraints,
                                  roll_limit,jump_limit,stop,log,*,tilt_deg,budget=10.):
    """Coupled local fit when greedy reverse continuation cannot connect.

    Only the leading gap and up to five neighboring knots are free. Two fixed
    boundary knots supply the outgoing joint-motion trend. The unmodified
    suffix is then attached and the entire stroke must pass forward checks.
    """
    from Integrated_Surface import integrated_surface_candidates
    ids=[t.row_index for t in targets]
    n=len(ids)
    gap=next((i for i,row in enumerate(ids) if row in anchors),n)
    if (not 1<=gap<=3 or n-gap<2
            or any(b!=a+1 for a,b in zip(ids,ids[1:]))
            or len({t.group_id for t in targets})!=1
            or any(i not in constraints for i in ids)
            or any(i not in anchors for i in ids[gap:])):
        return
    windows=list(dict.fromkeys(min(n-2,gap+k) for k in (2,5)))
    deadline=time.monotonic()+budget
    for k,free in enumerate(windows):
        stop()
        if time.monotonic()>=deadline:
            break
        end=free+2
        seed=np.array([anchors[row][1] if row in anchors else anchors[ids[gap]][1]
                       for row in ids[:end]],float)
        first=seed[gap].copy()
        trend=seed[gap+1]-first
        for i in range(gap):
            seed[i]=np.clip(first-(gap-i)*trend,model.lower,model.upper)
        poses=[]
        for t in targets[:end]:
            # A missing row uses its own original pose (and standoff), not
            # the neighboring hit, as the optimizer's distance reference.
            p=anchors[t.row_index][0] if t.row_index in anchors else t
            poses.append([p.x,p.y,p.z,p.qx,p.qy,p.qz,p.qw])
        log(f"[FIXED X ENDPOINT] Coupled fit rows {ids[0]}–{ids[free-1]}, "
            f"fixed boundary {ids[free]}–{ids[free+1]}")
        for q,corrected,distance in integrated_surface_candidates(
                model,targets[:end],poses,seed,constraints,velocity,acceleration,
                tilt_deg,roll_limit,stop,budget=(deadline-time.monotonic())/(len(windows)-k),
                log=log,frozen_suffix=2):
            selected=[]
            for i in range(free):
                t=targets[i]; p=corrected[i]
                hit,r=pose_geometry(t,constraints[t.row_index])
                checked=valid_replacement(model,q[i],distance[i],hit,r,constraints[t.row_index],tilt_deg)
                if checked is None:
                    break
                selected.append((replace(t,x=p[0],y=p[1],z=p[2],qx=p[3],qy=p[4],qz=p[5],qw=p[6]),
                                 q[i],distance[i],checked[2],checked[3]))
            if len(selected)!=free:
                continue
            selected.extend(anchors[row] for row in ids[free:])
            if any(np.max(np.abs(b[1]-a[1]))>jump_limit+1e-9 for a,b in zip(selected,selected[1:])):
                continue
            if validate_alternative_path(model,targets,constraints,selected,stop=stop,tilt_deg=tilt_deg):
                yield selected
