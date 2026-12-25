"""Offline conveyor-aware painting waypoint scheduling.

No robot commands or shared planning-scene changes. A numerical candidate is
never an executable or collision-certified trajectory. All distances in metres.
"""
from dataclasses import dataclass, replace, field
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from World_X_Search import hand_reach_bound, WorldXContext

@dataclass
class GroupCandidate:
    group_id: str
    row_indices: list
    start_s: float
    times_s: list
    world_x_m: list
    targets: list
    joints: list
    rolls: list
    alternatives: list = field(default_factory=list)


def relative_times(targets, paint_speed_m_s, spacing_m):
    """Exact product-relative segment distance / configured paint speed.

    The legacy importer retains its own spacing-based playback clock. For a
    moving valve, use actual distances, not nominal waypoint spacing, or the
    conveyor phase and local painting speed would be wrong at short segments.
    A zero-length (e.g. orientation-only) sample needs a positive time slot;
    use the configured nominal spacing interval and retain all source rows.
    """
    if not (math.isfinite(paint_speed_m_s) and paint_speed_m_s > 0
            and math.isfinite(spacing_m) and spacing_m > 0):
        raise ValueError("Invalid painting speed or waypoint spacing")
    if not targets:
        raise ValueError("Empty spray group")
    p = np.array([[t.x, t.y, t.z] for t in targets], dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite spray target")
    distances = np.linalg.norm(np.diff(p, axis=0), axis=1)
    steps = np.where(distances > 1e-10, distances, spacing_m)
    return np.r_[0., np.cumsum(steps / paint_speed_m_s)]


def shifted_group(targets, times_s, direction, speed_m_s):
    """Apply only the physical rigid translation, preserving original pose axes."""
    direction = np.asarray(direction, dtype=float)
    times = np.asarray(times_s, dtype=float)
    if (times.shape != (len(targets),) or not np.all(np.isfinite(times))
            or np.any(times < 0.) or np.any(np.diff(times) < 0.)
            or direction.shape != (3,) or not np.all(np.isfinite(direction))
            or not np.isclose(np.linalg.norm(direction), 1., atol=1e-8, rtol=0)):
        raise ValueError("Invalid conveyor timestamps or direction")
    return [
        replace(t, x=float(t.x + dx), y=float(t.y + dy), z=float(t.z + dz))
        for t, (dx, dy, dz) in zip(targets, times[:, None] * speed_m_s * direction)
    ]


def exact_geometry_interval(model, targets, relative_s, direction, speed_m_s):
    """Intersect necessary reach spheres for the entire time-shifted group.

    The interval is in metres of starting conveyor displacement, not time;
    it is an upper-bound screen, never sufficient to establish reachability.
    """
    center, radius, axial = hand_reach_bound(model)
    direction = np.asarray(direction, dtype=float)
    p = np.array([[t.x, t.y, t.z] for t in targets])
    axes = Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()[:,:,2]
    v = p - axial * axes - center + speed_m_s * np.asarray(relative_s)[:,None] * direction
    projection = v @ direction
    orthogonal = v - projection[:,None] * direction
    discriminant = radius*radius - np.sum(orthogonal**2, axis=1)
    if np.any(discriminant < -1e-10):
        return None
    root = np.sqrt(np.maximum(discriminant, 0.))
    lo = float(np.max(-projection-root))
    hi = float(np.min(-projection+root))
    return (lo, hi) if lo <= hi + 1e-10 else None


def launch_offsets(lo, hi, earliest_s, travel_m, *, speed_m_s, step_m):
    """Positive conveyor motion only, including window endpoints and configured grid."""
    if speed_m_s == 0:
        if lo <= 0 <= min(hi, travel_m):
            yield 0.
        return
    lo = max(0., lo, earliest_s * speed_m_s)
    hi = min(hi, travel_m)
    if hi < lo - 1e-10:
        return
    yield lo
    for tick in range(math.floor(lo / step_m) + 1, math.floor(hi / step_m) + 1):
        dx = tick * step_m
        if dx > lo + 1e-10 and dx < hi - 1e-10:
            yield dx
    if hi > lo + 1e-10:
        yield hi


def _kinematic_candidate(model, targets, rel_s, seed, velocity, roll_limit,
                         jump_limit, stop, deadline, seed_count):
    p = np.array([[t.x,t.y,t.z] for t in targets])
    rotations = Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    seeds = list(model.seeds(seed, seed_count))
    def solve(i, q):
        stop()
        if time.monotonic() >= deadline:
            raise TimeoutError("candidate budget")
        result = model.solve(p[i], rotations[i], q)
        if (result is None or not np.all(np.isfinite(result[0]))
                or not math.isfinite(result[1]) or abs(result[1]) > roll_limit + 1e-6
                or np.any(result[0] < model.lower) or np.any(result[0] > model.upper)):
            return None
        return result

    # Preserve waypoint order in the output; reverse IK propagation is only
    # another numerical seed strategy, never reverse conveyor motion.
    for reverse in (False, True):
        indices = list(range(len(targets)))
        if reverse:
            indices.reverse()
        distinct = []
        for q in seeds:
            first = solve(indices[0], q)
            if first is None or any(np.max(np.abs(first[0]-x)) < .1 for x in distinct):
                continue
            distinct.append(first[0])
            path = [first]
            for a, b in zip(indices, indices[1:]):
                item = solve(b, path[-1][0])
                if item is None:
                    break
                change = np.abs(item[0]-path[-1][0])
                dt = abs(rel_s[b]-rel_s[a])
                if np.any(change > jump_limit) or np.any(change > velocity*dt+1e-9):
                    break
                path.append(item)
            if len(path) != len(targets):
                continue
            if reverse:
                path.reverse()
            # Validate sampled joint interpolation against the Cartesian
            # targets. This is geometric, not moving-product collision proof.
            def checked_stop():
                stop()
                if time.monotonic() >= deadline:
                    raise TimeoutError("candidate budget")
            if model.checked_samples(targets, path, stop=checked_stop) is not None:
                return path
    return None


def search_group(model, targets, context, seed, earliest_s, paint_speed_m_s,
                 spacing_m, velocity, *, roll_limit=180., jump_limit=math.radians(15),
                 budget_s=45., candidate_budget_s=3., seed_count=12, stop=lambda:None,
                 max_travel_m, alternative_constraints=None,
                 speed_m_s, step_m):
    """Search a contiguous group at time-varying poses, not a single static X."""
    rel = relative_times(targets, paint_speed_m_s, spacing_m)
    velocity = np.asarray(velocity, dtype=float)
    seed = np.asarray(seed, dtype=float)
    if (velocity.shape != seed.shape or not np.all(np.isfinite(velocity))
            or np.any(velocity <= 0) or not np.all(np.isfinite(seed))
            or not math.isfinite(earliest_s) or earliest_s < 0
            or not math.isfinite(max_travel_m) or max_travel_m < 0
            or not math.isfinite(speed_m_s) or speed_m_s < 0
            or not math.isfinite(step_m) or step_m <= 0):
        raise ValueError("Invalid timing/search limits")
    if alternative_constraints and any(t.row_index not in alternative_constraints for t in targets):
        alternative_constraints = None
    interval = exact_geometry_interval(model, targets, rel, context.direction, speed_m_s)
    if interval is None:
        if alternative_constraints:
            return search_alternative_group(model,targets,context,seed,earliest_s,paint_speed_m_s,
                spacing_m,velocity,alternative_constraints,roll_limit=roll_limit,jump_limit=jump_limit,
                budget_s=budget_s,candidate_budget_s=candidate_budget_s,seed_count=seed_count,
                stop=stop,max_travel_m=max_travel_m,speed_m_s=speed_m_s,step_m=step_m)
        return None, "NO_COMPLETE_GEOMETRIC_WINDOW"
    # Product must remain within the search horizon until the final waypoint.
    end_limit = max_travel_m - speed_m_s * rel[-1]
    offsets = list(launch_offsets(*interval, earliest_s, end_limit,speed_m_s=speed_m_s,step_m=step_m))
    # Every candidate is still on the configured grid (or an exact window endpoint).
    # Probe the window broadly before spending the whole budget near its edge.
    # Earlier candidates remain preferred in each pass.
    if len(offsets) > 12:
        coarse = list(dict.fromkeys(offsets[:2] + offsets[::10]))
        if offsets[-1] not in coarse:
            coarse.append(offsets[-1])
        offsets = coarse + [x for x in offsets if x not in coarse]
    deadline = time.monotonic() + budget_s
    attempted = False
    timed_out = False
    def local_alternative():
        if alternative_constraints:
            candidate, _ = search_alternative_group(model,targets,context,seed,earliest_s,
                paint_speed_m_s,spacing_m,velocity,alternative_constraints,roll_limit=roll_limit,
                jump_limit=jump_limit,budget_s=min(10.,max(0.,deadline-time.monotonic())),
                candidate_budget_s=candidate_budget_s,seed_count=seed_count,stop=stop,
                max_travel_m=max_travel_m,preferred_only=True,speed_m_s=speed_m_s,step_m=step_m)
            return candidate
        return None
    # If the exact geometric window opens later than the preferred launch,
    # try the local corrected window before waiting for the exact one.
    local_tried = False
    if offsets and offsets[0] > earliest_s*speed_m_s + step_m + 1e-9:
        local_tried = True
        candidate = local_alternative()
        if candidate is not None:
            return candidate, "LOCAL_ALTERNATIVE_KINEMATIC_PREVIEW_ONLY"
    for offset_index, dx in enumerate(offsets):
        stop()
        if offset_index == 1 and not local_tried:
            local_tried = True
            candidate = local_alternative()
            if candidate is not None:
                return candidate, "LOCAL_ALTERNATIVE_KINEMATIC_PREVIEW_ONLY"
        if time.monotonic() >= deadline:
            return None, "CONVEYOR_SEARCH_BUDGET_EXCEEDED"
        attempted = True
        start_s = dx / speed_m_s if speed_m_s else earliest_s
        times = start_s + rel
        shifted = shifted_group(targets, times, context.direction,speed_m_s)
        try:
            path = _kinematic_candidate(model, shifted, rel, seed, velocity,
                                        roll_limit, jump_limit, stop,
                                        min(deadline, time.monotonic()+candidate_budget_s),
                                        seed_count)
        except TimeoutError:
            timed_out = True
            continue
        if path is None:
            continue
        # At least the joint-rate lower bound is needed for the spray-off
        # transfer. A real collision-aware approach/retreat must still be planned.
        transfer_min_s = float(np.max(np.abs(path[0][0]-seed)/velocity))
        if speed_m_s == 0:
            start_s = earliest_s + transfer_min_s
            times = start_s + rel
        if start_s + 1e-9 < earliest_s + transfer_min_s:
            continue
        # Axial roll remains the existing permissible freedom. Export the
        # actual selected quaternion instead of incorrectly writing nominal roll.
        selected = []
        for target, sol in zip(shifted, path):
            r = Rotation.from_quat([target.qx,target.qy,target.qz,target.qw])
            q = (r * Rotation.from_rotvec([0.,0.,math.radians(sol[1])])).as_quat()
            selected.append(replace(target, qx=float(q[0]), qy=float(q[1]),
                                    qz=float(q[2]), qw=float(q[3])))
        return GroupCandidate(str(targets[0].group_id), [t.row_index for t in targets],
                              start_s, times.tolist(),
                              (context.current_x+speed_m_s*times).tolist(),
                              selected, [s[0].tolist() for s in path],
                              [float(s[1]) for s in path]), "KINEMATIC_PREVIEW_ONLY"
    return None, ("CANDIDATE_SEARCH_BUDGET_EXCEEDED" if timed_out else
                  "NO_TIMED_IK_CANDIDATE_FOUND" if attempted else
                  "NO_FORWARD_WINDOW_BEFORE_SEARCH_HORIZON")


def schedule_groups(model, strokes, context, start_joints, paint_speed_m_s,
                    spacing_m, velocity, *, stop=lambda:None, log=lambda s:None,
                    budget_s=180., **options):
    """Preserve original group order. Stop at first unsolved group.

    All groups need moving-frame timing, even groups that passed static analysis.
    No partially scheduled job is eligible for an executable CSV.
    """
    began = time.monotonic()
    candidates, failures = [], []
    earliest_s, seed = 0., np.array(start_joints, dtype=float)
    for i, targets in enumerate(strokes):
        stop()
        remaining = budget_s - (time.monotonic()-began)
        if remaining <= 0:
            candidate, status = None, "CONVEYOR_JOB_SEARCH_BUDGET_EXCEEDED"
        else:
            candidate, status = search_group(
                model, targets, context, seed, earliest_s, paint_speed_m_s,
                spacing_m, velocity, budget_s=min(45., remaining), stop=stop, **options)
        if candidate is None:
            group_ids = lambda stroke: [str(stroke[0].group_id), stroke[0].row_index, stroke[-1].row_index]
            failures.append([*group_ids(targets), status])
            failures.extend([*group_ids(s), "NOT_PLANNED_AFTER_FAILED_GROUP"] for s in strokes[i+1:])
            log(f"Conveyor group {targets[0].group_id}: {status}")
            break
        candidates.append(candidate)
        earliest_s = candidate.times_s[-1] + spacing_m / paint_speed_m_s
        seed = np.asarray(candidate.joints[-1])
        log(f"Conveyor group {candidate.group_id}: t={candidate.start_s:.3f}..{candidate.times_s[-1]:.3f}s, "
            f"World X={candidate.world_x_m[0]*1000:.1f}..{candidate.world_x_m[-1]*1000:.1f}mm; "
            "kinematic preview only; moving collision/transfer not validated")
    return candidates, failures


def settings_from_rows(rows):
    fields = ("conveyor_paint_speed_m_s", "conveyor_spacing_m", "conveyor_speed_m_s",
              "conveyor_x_min_m", "conveyor_x_max_m", "conveyor_step_m")
    if not any(row.get(key, "") not in ("", None) for row in rows for key in fields):
        return None
    first = None
    for row in rows:
        try:
            values = tuple(float(row[key]) for key in fields)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Incomplete configured conveyor metadata; reanalyse with current settings") from exc
        if (not all(math.isfinite(x) for x in values) or min(values[:2]) <= 0
                or values[2] < 0 or values[3] >= values[4] or values[5] <= 0):
            raise ValueError("Invalid conveyor painting timing metadata")
        if first is None:
            first = values
        elif first != values:
            raise ValueError("Inconsistent conveyor timing metadata")
    return first


def plan_next_valve(model, strokes, reference, start_joints, paint_speed_m_s,
                    spacing_m, velocity, *, stop=lambda:None, log=lambda s:None,
                    alternative_constraints=None, x_limits, speed_m_s, step_m, **options):
    """Try current X first, then an explicitly hypothetical upstream entry.

    Reference X is the pose at which targets were authored. A future valve
    may enter earlier; it must never move backward during either schedule.
    The configured minimum X defines the hypothetical future entry.
    A stationary product is only evaluated at its actual reference X.
    """
    xmin, xmax = map(float,x_limits)
    if not all(map(math.isfinite,(xmin,xmax,speed_m_s,step_m))) or xmin >= xmax or speed_m_s < 0 or step_m <= 0:
        raise ValueError("Invalid configured conveyor motion or X bounds")
    if not xmin <= reference.current_x <= xmax:
        return [], [[str(t[0].group_id),t[0].row_index,t[-1].row_index,"REFERENCE_X_OUTSIDE_CONFIGURED_RANGE"] for t in strokes], reference.current_x,"CURRENT_X"
    options = dict(options,max_travel_m=xmax-reference.current_x,speed_m_s=speed_m_s,step_m=step_m)
    groups, failures = schedule_groups(model, strokes, reference, start_joints,
                                        paint_speed_m_s, spacing_m, velocity,
                                        stop=stop, log=log, alternative_constraints=alternative_constraints, **options)
    if not failures:
        return groups, failures, reference.current_x, "CURRENT_X"
    if alternative_constraints:
        groups, failures = extend_with_alternatives(model,strokes,reference,start_joints,
            paint_speed_m_s,spacing_m,velocity,groups,alternative_constraints,
            stop=stop,log=log,**options)
        if not failures:
            return groups, failures, reference.current_x, "CURRENT_X"
    if speed_m_s == 0:
        return groups, failures, reference.current_x, "CURRENT_X"
    entry_x = xmin
    options = dict(options,max_travel_m=xmax-entry_x)
    if entry_x >= reference.current_x - 1e-9:
        return groups, failures, reference.current_x, "CURRENT_X"
    delta = (entry_x-reference.current_x)*np.asarray(reference.direction)
    earlier = [[replace(t, x=float(t.x+delta[0]), y=float(t.y+delta[1]),
                         z=float(t.z+delta[2])) for t in stroke] for stroke in strokes]
    log(f"Current-X schedule incomplete; evaluating a NEW future valve entering "
        f"at World X={entry_x*1000:.1f}mm. No backward motion is scheduled.")
    new_groups, new_failures = schedule_groups(
        model, earlier, WorldXContext(entry_x,reference.direction), start_joints,
        paint_speed_m_s, spacing_m, velocity, stop=stop, log=log, alternative_constraints=alternative_constraints, **options)
    if not new_failures:
        return new_groups, new_failures, entry_x, "FUTURE_VALVE_EARLIER_ENTRY"
    # Never merge candidates from different time origins. Current entry
    # remains preferred when both incomplete schedules cover equal groups.
    if alternative_constraints:
        new_groups,new_failures=extend_with_alternatives(model,earlier,
            WorldXContext(entry_x,reference.direction),start_joints,paint_speed_m_s,
            spacing_m,velocity,new_groups,alternative_constraints,stop=stop,log=log,**options)
        if not new_failures:
            return new_groups,new_failures,entry_x,"FUTURE_VALVE_EARLIER_ENTRY"
    if len(groups)>=len(new_groups):
        return groups,failures,reference.current_x,"CURRENT_X"
    return new_groups, new_failures, entry_x, "FUTURE_VALVE_EARLIER_ENTRY"


def search_alternative_group(model, targets, context, seed, earliest_s, paint_speed_m_s,
                             spacing_m, velocity, constraints, *, roll_limit=180.,
                             jump_limit=math.radians(15), budget_s=60., candidate_budget_s=5.,
                             seed_count=12, stop=lambda:None,
                             max_travel_m, preferred_only=False,
                             speed_m_s, step_m):
    """Try bounded surface-preserving replacement only after exact search fails."""
    from Waypoint_Alternatives import replacement_geometry_interval, alternative_candidate
    if any(t.row_index not in constraints for t in targets):
        return None,"ALTERNATIVE_SURFACE_DATA_UNAVAILABLE"
    rel=relative_times(targets,paint_speed_m_s,spacing_m)
    interval=replacement_geometry_interval(model,targets,rel,context.direction,constraints,speed_m_s)
    if interval is None:
        return None,"NO_ALTERNATIVE_GEOMETRIC_WINDOW"
    offsets=list(launch_offsets(*interval,earliest_s,max_travel_m-speed_m_s*rel[-1],speed_m_s=speed_m_s,step_m=step_m))
    if preferred_only:
        offsets=offsets[:2]
    if len(offsets)>12:
        coarse=list(dict.fromkeys(offsets[:2]+offsets[::10]+offsets[-1:]))
        offsets=coarse+[x for x in offsets if x not in coarse]
    deadline=time.monotonic()+budget_s
    timed_out=False
    velocity=np.asarray(velocity,dtype=float)
    seed=np.asarray(seed,dtype=float)
    for dx in offsets:
        stop()
        if time.monotonic()>=deadline:
            return None,"ALTERNATIVE_SEARCH_BUDGET_EXCEEDED"
        start_s=dx/speed_m_s if speed_m_s else earliest_s
        times=start_s+rel
        shifted=shifted_group(targets,times,context.direction,speed_m_s)
        try:
            result=alternative_candidate(model,shifted,rel,seed,velocity,constraints,
                    roll_limit,jump_limit,stop,min(deadline,time.monotonic()+candidate_budget_s),
                    seed_count)
        except TimeoutError:
            timed_out=True
            continue
        if result is None:
            continue
        selected,audit=result
        transfer_min=float(np.max(np.abs(selected[0][1]-seed)/velocity))
        if speed_m_s == 0:
            start_s = earliest_s + transfer_min
            times = start_s + rel
        if start_s+1e-9 < earliest_s+transfer_min:
            continue
        return GroupCandidate(str(targets[0].group_id),[t.row_index for t in targets],
                start_s,times.tolist(),(context.current_x+speed_m_s*times).tolist(),
                [v[0] for v in selected],[v[1].tolist() for v in selected],
                [a["roll_deg"] for a in audit],audit),"ALTERNATIVE_KINEMATIC_PREVIEW_ONLY"
    return None,("ALTERNATIVE_CANDIDATE_BUDGET_EXCEEDED" if timed_out else
                 "NO_TIMED_ALTERNATIVE_FOUND" if offsets else
                 "NO_FORWARD_ALTERNATIVE_WINDOW")


def extend_with_alternatives(model, strokes, context, start_joints, paint_speed_m_s,
                             spacing_m, velocity, prefix, constraints, *,
                             stop=lambda:None, log=lambda s:None, budget_s=180.,
                             **options):
    """Keep every successful prefix group. Never omit a failed source row."""
    began=time.monotonic()
    groups=list(prefix)
    earliest=(groups[-1].times_s[-1]+spacing_m/paint_speed_m_s) if groups else 0.
    seed=np.array(groups[-1].joints[-1] if groups else start_joints,dtype=float)
    start_index=len(groups)
    for i in range(start_index,len(strokes)):
        stop()
        targets=strokes[i]
        remaining=budget_s-(time.monotonic()-began)
        candidate=None
        status="ALTERNATIVE_JOB_BUDGET_EXCEEDED"
        if remaining>0 and i!=start_index:
            candidate,status=search_group(model,targets,context,seed,earliest,
                paint_speed_m_s,spacing_m,velocity,stop=stop,budget_s=min(45.,remaining),alternative_constraints=constraints,**options)
        if candidate is None and remaining>0:
            remaining=budget_s-(time.monotonic()-began)
            if remaining>0:
                log(f"Group {targets[0].group_id}: searching replacement poses; "
                    "same surface aim, up to 10 degrees tilt, existing standoff cap")
                candidate,status=search_alternative_group(model,targets,context,seed,
                    earliest,paint_speed_m_s,spacing_m,velocity,constraints,
                    stop=stop,budget_s=min(60.,remaining),**options)
        if candidate is None:
            failure=lambda s,reason:[str(s[0].group_id),s[0].row_index,s[-1].row_index,reason]
            return groups,[failure(targets,status)]+[
                failure(s,"NOT_PLANNED_AFTER_FAILED_GROUP") for s in strokes[i+1:]]
        groups.append(candidate)
        earliest=candidate.times_s[-1]+spacing_m/paint_speed_m_s
        seed=np.asarray(candidate.joints[-1])
        if candidate.alternatives:
            n=sum(bool(a["replaced"]) for a in candidate.alternatives)
            log(f"Group {candidate.group_id}: {n} replacement poses; "
                f"World X={candidate.world_x_m[0]*1000:.1f}..{candidate.world_x_m[-1]*1000:.1f}mm; "
                "kinematic preview only, moving collision not validated")
    return groups,[]
