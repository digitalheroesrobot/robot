"""Bounded Descartes-style ladder search, independent of ROS.

Each layer represents one Cartesian target. A caller generates candidate
connections and returns the resulting joint state. A bounded beam retains
competing configurations instead of committing to the first reachable pose.
When edges use inexpensive IK screening, callers must validate the complete
Cartesian path before accepting any hypothesis. This is not the external Tesseract/Descartes
library; it uses the same layered-search concept with MoveIt as the backend.
"""
from dataclasses import dataclass
import math


@dataclass
class Node:
    state: object
    roll: float
    cost: float
    parent: object = None
    payload: object = None


def roll_candidates(previous_roll, limit=180.0, step=15.0):
    """Try nominal/previous roll, then nearby rolls; eliminate 180/-180 duplicates."""
    if not math.isfinite(limit) or not math.isfinite(step) or limit < 0 or step <= 0:
        raise ValueError("Invalid roll search limits")
    limit = min(limit, 180.0)
    values = [0.0, max(-limit, min(limit, previous_roll))]
    for i in range(1, int(limit // step) + 1):
        values.extend((i * step, -i * step))
    values.extend((limit, -limit))
    seen = set()
    result = []
    for value in values:
        key = round(value % 360.0, 8)
        if key not in seen:
            seen.add(key)
            result.append(value)
    # Keep nominal and previous roll first, but otherwise favor small changes.
    return result


def angle_distance(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def joint_cost(first, second):
    if len(first) != len(second) or not first:
        raise ValueError("Joint state dimensions differ")
    return sum((a - b) ** 2 for a, b in zip(first, second))


def split_strokes(targets, stroke_ids):
    """Preserve CSV order, never reconnect separated runs with the same group ID."""
    if len(targets) != len(stroke_ids):
        raise ValueError("Stroke IDs must match target count")
    groups = []
    previous = None
    for target, stroke_id in zip(targets, stroke_ids):
        key = (target.group_id, stroke_id)
        if not groups or key != previous:
            groups.append([])
        groups[-1].append(target)
        previous = key
    return groups


def unwind(node):
    path = []
    while node is not None and node.parent is not None:
        path.append(node)
        node = node.parent
    return list(reversed(path))


def search_ladder(targets, initial_state, connect, joint_positions, *,
                  beam_width=4, roll_limit=180.0, roll_step=15.0,
                  max_candidates=80, stop=lambda: None,
                  exhaustive_first=False, continuity_first=False,
                  layer_callback=lambda index, calls, accepted: None):
    """Return complete candidate paths in ascending cost, or [].

    connect(parent, target, roll, first) -> (actual_end_state, payload) or None.
    Every edge must pass the supplied candidate check. If that check only
    establishes IK feasibility, the result remains a hypothesis, not a
    validated Cartesian path. No partial path is returned.
    """
    if beam_width < 1 or max_candidates < 1:
        raise ValueError("Search budgets must be positive")
    if not targets:
        return []
    beam = [Node(initial_state, 0.0, 0.0)]
    for index, target in enumerate(targets):
        accepted = {}
        # Keep alternatives across the layer, not just the first feasible edge.
        # Round-robin parent exploration avoids spending the entire budget on
        # one parent configuration before considering other possible paths.
        def ordered_rolls(node):
            candidates = roll_candidates(node.roll, roll_limit, roll_step)
            if continuity_first:
                candidates.sort(key=lambda roll: angle_distance(roll, node.roll))
            return iter(candidates)

        rolls = [ordered_rolls(n) for n in beam]
        calls = 0
        for _ in range(max_candidates):
            progressed = False
            for parent, candidates in zip(beam, rolls):
                if calls >= max_candidates:
                    break
                roll = next(candidates, None)
                if roll is None:
                    continue
                progressed = True
                calls += 1
                stop()
                solution = connect(parent, target, roll, index == 0)
                if solution is None:
                    continue
                state, payload = solution
                joints = tuple(joint_positions(state))
                if not joints or not all(math.isfinite(x) for x in joints):
                    continue
                cost = (parent.cost + joint_cost(joint_positions(parent.state), joints)
                        + 0.02 * (angle_distance(roll, parent.roll) / 180.0) ** 2
                        + 0.005 * (abs(roll) / 180.0) ** 2)
                # Deduplicate effectively identical joint configurations at
                # the same tool roll without discarding different branches.
                key = (tuple(round(x, 4) for x in joints), round(roll % 360, 5))
                existing = accepted.get(key)
                if existing is None or cost < existing.cost:
                    accepted[key] = Node(state, roll, cost, parent, payload)
            if not progressed:
                break
            # A successful small neighborhood is usually sufficient. Expand
            # further only if we cannot fill the beam.
            if (not (exhaustive_first and index == 0)
                    and len(accepted) >= beam_width
                    and calls >= min(max_candidates, 2 * len(beam))):
                break
        beam = sorted(accepted.values(), key=lambda n: n.cost)[:beam_width]
        layer_callback(index, calls, len(accepted))
        if not beam:
            return []
    return [unwind(n) for n in beam]
