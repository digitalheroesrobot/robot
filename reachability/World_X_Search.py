"""World-X conveyor position recommendations for Analyse Trajectory only.

A recommendation is a connected numerical hypothesis at a hypothetical product
pose, NOT a collision-validated trajectory. No robot/scene motion is issued.
All internal distances are metres.
"""
import math
import time
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from Standoff_Search import offset_candidates

STEP_M = .005
METADATA_FIELDS = ("product_world_x_m", "world_x_robot_dx", "world_x_robot_dy", "world_x_robot_dz")

@dataclass(frozen=True)
class WorldXContext:
    current_x: float
    direction: tuple

@dataclass(frozen=True)
class WorldXCandidate:
    offset: float
    world_x: float
    advance: float


def context_from_rows(rows):
    if not rows or not any(row.get(key, "") not in ("", None)
                           for row in rows for key in METADATA_FIELDS):
        return None
    first = None
    for row in rows:
        values = tuple(float(row[key]) for key in METADATA_FIELDS)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid conveyor World X metadata")
        if not math.isclose(math.sqrt(sum(x*x for x in values[1:])), 1., abs_tol=1e-8):
            raise ValueError("Conveyor World X direction must be a unit vector")
        if first is None:
            first = values
        elif values != first:
            raise ValueError("Inconsistent conveyor World X metadata")
    return WorldXContext(first[0], first[1:])


def hand_reach_bound(model):
    """Conservative upper reach bound from live URDF; never hardcode dimensions."""
    center, rotation = np.zeros(3), np.eye(3)
    for i, (xyz, rot, index, _) in enumerate(model.chain):
        center += rotation @ xyz
        rotation = rotation @ rot
        if index is not None:
            break
    else:
        raise ValueError("No movable joint in URDF chain")
    tail = model.chain[i+1:]
    axial = 0.
    if tail:
        xyz, rot, index, _ = tail[-1]
        length = float(np.dot(xyz, rot[:,2]))
        if index is None and np.allclose(xyz, length*rot[:,2], atol=1e-10, rtol=0):
            axial = length
            tail = tail[:-1]
    radius = sum(float(np.linalg.norm(xyz)) for xyz, *_ in tail)
    return center, radius, axial


def grid_offsets(lo, hi, step=STEP_M):
    """Closest first, symmetric +/- grid, no zero (tested by original planner)."""
    low = math.ceil((lo-1e-10)/step)
    high = math.floor((hi+1e-10)/step)
    if low > high:
        return
    for i in range(max(1, low, -high), max(abs(low), abs(high))+1):
        if low <= i <= high:
            yield i*step
        if low <= -i <= high:
            yield -i*step


def candidate_interval(relative_hand, spray_axes, caps, direction, radius):
    proj = relative_hand @ direction
    adv = (spray_axes @ direction) * caps
    lo = np.max(-radius - proj - np.maximum(0., adv))
    hi = np.min(radius - proj - np.minimum(0., adv))
    return float(lo), float(hi)


def search_world_x(model, targets, bounds, context, current, *,
                   roll_limit=180., jump_limit=math.radians(15), stop=lambda:None,
                   budget_s=120., seed_count=16, candidate_budget_s=3.):
    """Find a complete numerical hypothesis near current X on a 5mm grid.

    The interval is a *geometric envelope*, not authorized conveyor travel.
    The search prioritizes zero standoff advancement, then smaller X changes
    within each permitted advancement. Finite budgets and numerical failures
    do not prove unreachability.
    """
    if not targets:
        return None, "NO_TARGETS"
    began = time.monotonic()
    class BudgetExceeded(Exception): pass
    class CandidateBudgetExceeded(Exception): pass
    candidate_deadline = math.inf
    def check():
        stop()
        now = time.monotonic()
        if now-began >= budget_s:
            raise BudgetExceeded
        if now >= candidate_deadline:
            raise CandidateBudgetExceeded
    direction = np.asarray(context.direction, dtype=float)
    p = np.array([[t.x,t.y,t.z] for t in targets])
    r = Rotation.from_quat([[t.qx,t.qy,t.qz,t.qw] for t in targets]).as_matrix()
    axes = r[:,:,2]
    caps = np.array([bounds.get(t.row_index, 0.) for t in targets])
    center, radius, axial = hand_reach_bound(model)
    relative = p - axial*axes - center
    lo, hi = candidate_interval(relative, axes, caps, direction, radius)
    if lo > hi:
        return None, "NO_GEOMETRIC_X_INTERVAL"
    common = float(min(caps))
    advances = [0., *offset_candidates(common)]
    seeds = list(model.seeds(current, seed_count))

    def sparse_probe(positions, critical):
        # Never accept sparse probes as a solution. They only reduce work
        # on X values for which no IK has been found at a sampled waypoint.
        previous = None
        indices = dict.fromkeys((critical, *[round(i*(len(p)-1)/8) for i in range(9)]))
        for i in indices:
            check()
            candidate = None
            for seed in ([previous] if previous is not None else []) + seeds[:8]:
                check()
                sol = model.solve(positions[i], r[i], seed)
                if sol is not None and abs(sol[1]) <= roll_limit+1e-6:
                    candidate = sol[0]
                    break
            if candidate is None:
                return False
            previous = candidate
        return True

    def connected(positions, critical):
        # Seed the geometrically most extended waypoint, then trace both halves.
        # Endpoints are secondary seeds because the longest extension is not
        # necessarily the most difficult orientation.
        for anchor in dict.fromkeys((critical, 0, len(p)-1)):
            distinct = []
            for seed in seeds:
                check()
                first = model.solve(positions[anchor], r[anchor], seed)
                if first is None or abs(first[1]) > roll_limit+1e-6:
                    continue
                if any(np.max(np.abs(first[0]-q))<.1 for q in distinct):
                    continue
                distinct.append(first[0])
                complete = True
                for indices in (range(anchor+1,len(p)), range(anchor-1,-1,-1)):
                    previous = first[0]
                    for i in indices:
                        check()
                        sol = model.solve(positions[i], r[i], previous)
                        if (sol is None or abs(sol[1]) > roll_limit+1e-6
                                or np.max(np.abs(sol[0]-previous)) > jump_limit):
                            complete = False
                            break
                        previous = sol[0]
                    if not complete:
                        break
                if complete:
                    return True
            # No numerical IK at an anchor implies this seed set found no
            # complete candidate. Do not spend time tracing from other anchors.
            if not distinct:
                return False
        return False
    try:
        # Prefer unmodified standoff across the X grid. Only search
        # positive advances in a second pass if time remains.
        for advance in advances:
            for dx in grid_offsets(lo, hi):
                candidate_deadline = math.inf
                check()
                distances = np.linalg.norm(relative + dx*direction + advance*axes, axis=1)
                critical = int(np.argmax(distances))
                if distances[critical] > radius+1e-8:
                    continue
                positions = p + dx*direction + advance*axes
                candidate_deadline = time.monotonic() + candidate_budget_s
                try:
                    if sparse_probe(positions, critical) and connected(positions, critical):
                        return WorldXCandidate(dx, context.current_x+dx, advance), "KINEMATIC_CANDIDATE_ONLY"
                except CandidateBudgetExceeded:
                    # A timed out numerical search is not an unreachable pose.
                    continue
    except BudgetExceeded:
        return None, "X_SEARCH_TIME_BUDGET_EXCEEDED"
    return None, "NO_X_CANDIDATE_FOUND"
