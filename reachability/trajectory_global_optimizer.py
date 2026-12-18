"""Global candidate-graph optimization for continuous robot TCP trajectories.

This module is ROS-independent so the path-selection algorithm can be tested
without starting MoveIt. Each layer contains multiple IK solutions for one
Cartesian waypoint. A second-order dynamic program selects a continuous joint
sequence while enforcing hard per-waypoint joint-step, velocity, and optional
acceleration limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Sequence


class NoContinuousPathError(RuntimeError):
    """Raised when no candidate sequence satisfies the hard constraints."""


@dataclass(frozen=True)
class IKCandidate:
    waypoint_index: int
    joint_positions: tuple[float, ...]
    payload: Any = None
    correction_m: float = 0.0
    orientation_change_rad: float = 0.0
    label: str = ""

    def __post_init__(self):
        if not self.joint_positions:
            raise ValueError("IK candidate must contain joint positions")
        if not all(isfinite(float(value)) for value in self.joint_positions):
            raise ValueError("IK candidate contains a non-finite joint position")
        if not isfinite(float(self.correction_m)) or self.correction_m < 0.0:
            raise ValueError("correction_m must be finite and non-negative")


@dataclass(frozen=True)
class PathResult:
    candidates: tuple[IKCandidate, ...]
    total_cost: float
    joint_motion_cost: float
    acceleration_cost: float
    correction_cost: float


def _dt(times: Sequence[float], index: int, minimum_dt: float) -> float:
    value = float(times[index + 1]) - float(times[index])
    return value if value > minimum_dt else minimum_dt


def _edge_delta(a: IKCandidate, b: IKCandidate) -> tuple[float, ...]:
    if len(a.joint_positions) != len(b.joint_positions):
        raise ValueError("All IK candidates must have the same joint count")
    return tuple(
        float(y) - float(x)
        for x, y in zip(a.joint_positions, b.joint_positions)
    )


def _edge_cost(delta: Sequence[float], dt: float, velocity_limits, weights) -> float:
    motion = sum((value / max(dt, 1e-9)) ** 2 for value in delta)
    if velocity_limits is not None:
        for value, limit in zip(delta, velocity_limits):
            if abs(value) / max(dt, 1e-9) > float(limit) + 1e-9:
                return float("inf")
    return weights["joint"] * motion


def optimize_candidate_layers(
    layers: Sequence[Sequence[IKCandidate]],
    waypoint_times: Sequence[float] | None = None,
    *,
    max_joint_step_rad: float,
    velocity_limits: Sequence[float] | None = None,
    acceleration_limits: Sequence[float] | None = None,
    minimum_dt: float = 0.01,
    max_results: int = 1,
    weights: dict[str, float] | None = None,
) -> list[PathResult]:
    """Return the lowest-cost continuous paths through layered IK candidates.

    The DP state is a pair of consecutive candidates. This is required to
    evaluate acceleration constraints and costs. Hard constraints are never
    softened by objective weights.
    """
    if not layers or any(not layer for layer in layers):
        raise NoContinuousPathError("At least one waypoint has no IK candidates")
    if max_joint_step_rad <= 0.0 or minimum_dt <= 0.0:
        raise ValueError("Joint-step and minimum-dt limits must be positive")
    joint_count = len(layers[0][0].joint_positions)
    if any(len(candidate.joint_positions) != joint_count
           for layer in layers for candidate in layer):
        raise ValueError("Candidate joint dimensions do not match")
    if waypoint_times is None:
        waypoint_times = [i * minimum_dt for i in range(len(layers))]
    if len(waypoint_times) != len(layers):
        raise ValueError("waypoint_times must match the number of layers")
    if velocity_limits is not None and len(velocity_limits) != joint_count:
        raise ValueError("velocity_limits must match the joint count")
    if acceleration_limits is not None and len(acceleration_limits) != joint_count:
        raise ValueError("acceleration_limits must match the joint count")

    w = {"joint": 1.0, "acceleration": 0.2, "correction": 20.0,
         "orientation": 0.05}
    if weights:
        w.update(weights)
    k = max(1, int(max_results))

    # Each entry stores the best K complete prefixes for a (previous,current)
    # candidate pair. Keeping K alternatives allows the caller to retry when
    # a later MoveIt motion-plan edge is rejected.
    if len(layers) == 1:
        results = [
            PathResult((candidate,),
                       w["correction"] * candidate.correction_m ** 2
                       + w["orientation"] * candidate.orientation_change_rad ** 2,
                       0.0, 0.0, candidate.correction_m ** 2)
            for candidate in layers[0]
        ]
        return sorted(results, key=lambda item: item.total_cost)[:k]

    states = {}
    first_dt = _dt(waypoint_times, 0, minimum_dt)
    for a_index, a in enumerate(layers[0]):
        for b_index, b in enumerate(layers[1]):
            delta = _edge_delta(a, b)
            if max(abs(value) for value in delta) > max_joint_step_rad + 1e-9:
                continue
            edge_cost = _edge_cost(delta, first_dt, velocity_limits, w)
            if not isfinite(edge_cost):
                continue
            correction = a.correction_m ** 2 + b.correction_m ** 2
            orientation = (a.orientation_change_rad ** 2
                           + b.orientation_change_rad ** 2)
            cost = (edge_cost
                    + w["correction"] * correction
                    + w["orientation"] * orientation)
            states[(a_index, b_index)] = [
                (cost, (a_index, b_index), edge_cost, 0.0, correction)
            ]

    if not states:
        raise NoContinuousPathError("No valid joint transition between waypoints 1 and 2")

    for layer_index in range(2, len(layers)):
        previous_layer = layers[layer_index - 1]
        current_layer = layers[layer_index]
        dt_prev = _dt(waypoint_times, layer_index - 2, minimum_dt)
        dt_next = _dt(waypoint_times, layer_index - 1, minimum_dt)
        next_states = {}

        for (prev_index, current_index), prefixes in states.items():
            prev_candidate = layers[layer_index - 2][prev_index]
            current_candidate = previous_layer[current_index]
            previous_delta = _edge_delta(prev_candidate, current_candidate)
            previous_velocity = tuple(value / dt_prev for value in previous_delta)

            for next_index, next_candidate in enumerate(current_layer):
                delta = _edge_delta(current_candidate, next_candidate)
                if max(abs(value) for value in delta) > max_joint_step_rad + 1e-9:
                    continue
                edge_cost = _edge_cost(delta, dt_next, velocity_limits, w)
                if not isfinite(edge_cost):
                    continue
                velocity = tuple(value / dt_next for value in delta)
                acceleration = tuple(
                    (v_next - v_prev) / max(0.5 * (dt_prev + dt_next), minimum_dt)
                    for v_prev, v_next in zip(previous_velocity, velocity)
                )
                if acceleration_limits is not None and any(
                    abs(value) > float(limit) + 1e-9
                    for value, limit in zip(acceleration, acceleration_limits)
                ):
                    continue
                accel_cost = sum(value * value for value in acceleration)
                correction = next_candidate.correction_m ** 2
                orientation = next_candidate.orientation_change_rad ** 2
                local_cost = (
                    edge_cost
                    + w["acceleration"] * accel_cost
                    + w["correction"] * correction
                    + w["orientation"] * orientation
                )
                key = (current_index, next_index)
                bucket = next_states.setdefault(key, [])
                for prefix in prefixes:
                    bucket.append((
                        prefix[0] + local_cost,
                        prefix[1] + (next_index,),
                        prefix[2] + edge_cost,
                        prefix[3] + accel_cost,
                        prefix[4] + correction,
                    ))
                bucket.sort(key=lambda item: item[0])
                del bucket[k:]

        states = next_states
        if not states:
            raise NoContinuousPathError(
                f"No continuous transition reaches waypoint {layer_index + 1}"
            )

    ranked = []
    for prefixes in states.values():
        ranked.extend(prefixes)
    ranked.sort(key=lambda item: item[0])

    results = []
    seen = set()
    for total, indices, motion, accel, correction in ranked:
        if indices in seen:
            continue
        seen.add(indices)
        selected = tuple(
            layers[layer_index][candidate_index]
            for layer_index, candidate_index in enumerate(indices)
        )
        results.append(PathResult(selected, total, motion, accel, correction))
        if len(results) >= k:
            break
    return results


def select_parent_seeds(
    candidates: Iterable[IKCandidate],
    *,
    max_seeds: int = 3,
    minimum_joint_separation_rad: float = 0.15,
) -> list[IKCandidate]:
    """Select low-cost but joint-diverse candidates as seeds for the next layer."""
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            candidate.correction_m ** 2
            + 0.05 * candidate.orientation_change_rad ** 2,
            candidate.correction_m,
            candidate.orientation_change_rad,
            candidate.waypoint_index,
        ),
    )
    selected = []
    for candidate in ranked:
        if all(
            max(abs(a - b) for a, b in zip(
                candidate.joint_positions, existing.joint_positions
            )) >= minimum_joint_separation_rad
            for existing in selected
        ):
            selected.append(candidate)
        if len(selected) >= max(1, int(max_seeds)):
            break
    if not selected and ranked:
        selected.append(ranked[0])
    return selected
