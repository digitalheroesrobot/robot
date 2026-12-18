"""Conveyor-X coverage planning helpers for the Robot1 trajectory analyser.

This module contains deterministic, ROS-independent scan and coverage logic.
It deliberately does not modify the recorded product-frame trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ConveyorSegment:
    """A contiguous range of original route indices assigned to one product X."""

    x_world_m: float
    group_id: int
    start_index: int
    end_index: int

    @property
    def indices(self) -> range:
        return range(self.start_index, self.end_index + 1)


def generate_x_positions(
    current_x_m: float,
    min_x_m: float = 0.0,
    max_x_m: float = 5.1,
    coarse_step_m: float = 0.005,
) -> list[dict[str, float | int]]:
    """Scan outward from the known-reachable current X, alternating directions.

    Each side is explored independently. The caller stops a direction as soon
    as that sample has no reachable original route point.
    """
    values = (current_x_m, min_x_m, max_x_m, coarse_step_m)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Conveyor scan values must be finite.")
    if min_x_m >= max_x_m or coarse_step_m <= 0.0:
        raise ValueError("Invalid conveyor X range or coarse scan step.")
    if not min_x_m <= current_x_m <= max_x_m:
        raise ValueError("Current product X is outside the configured conveyor range.")

    center = round(float(current_x_m), 9)
    positions = [{"x_world_m": center, "direction": 0}]
    max_steps = int(math.ceil(max(
        center - min_x_m, max_x_m - center
    ) / coarse_step_m))
    for step in range(1, max_steps + 1):
        offset = step * coarse_step_m
        right = round(center + offset, 9)
        left = round(center - offset, 9)
        if right <= max_x_m + 1e-9:
            positions.append({"x_world_m": min(right, max_x_m), "direction": 1})
        if left >= min_x_m - 1e-9:
            positions.append({"x_world_m": max(left, min_x_m), "direction": -1})

    # The 5 mm grid is anchored at the selected X, so an endpoint can fall
    # between grid samples. Always include the exact physical scan limits.
    present = {round(float(item["x_world_m"]), 9) for item in positions}
    for endpoint, direction in ((float(max_x_m), 1), (float(min_x_m), -1)):
        endpoint = round(endpoint, 9)
        if endpoint not in present:
            positions.append({"x_world_m": endpoint, "direction": direction})
            present.add(endpoint)
    return positions


def refine_coverage_boundaries(
    coarse_positions_m: Sequence[float],
    coverage_by_x: Mapping[float, Iterable[int]],
    fine_step_m: float = 0.001,
) -> list[float]:
    """Add fine samples only in coarse intervals where point coverage changes."""
    if fine_step_m <= 0.0 or not math.isfinite(fine_step_m):
        raise ValueError("Fine scan step must be a finite positive value.")
    coarse = sorted({round(float(x), 9) for x in coarse_positions_m})
    if len(coarse) < 2:
        return coarse
    normalized = {
        round(float(x), 9): frozenset(int(index) for index in indices)
        for x, indices in coverage_by_x.items()
    }
    refined = set(coarse)
    for left, right in zip(coarse, coarse[1:]):
        if normalized.get(left, frozenset()) == normalized.get(right, frozenset()):
            continue
        steps = int(math.floor((right - left) / fine_step_m))
        for step in range(1, steps):
            refined.add(round(left + step * fine_step_m, 9))
    return sorted(refined)


def select_covering_positions(
    route_group_ids: Sequence[int],
    coverage_by_x: Mapping[float, Iterable[int]],
    preferred_x_m: float,
) -> tuple[list[float], list[ConveyorSegment]]:
    """Greedily choose X positions that cover every original route point.

    Ties prefer the X nearest the current product position. Assignment is then
    made to the selected X with the smallest distance to the preferred position.
    Segments are emitted in increasing conveyor X order.
    """
    point_count = len(route_group_ids)
    if point_count == 0:
        raise ValueError("The recorded trajectory is empty.")
    all_indices = set(range(point_count))
    coverage = {
        round(float(x), 9): set(int(i) for i in indices)
        for x, indices in coverage_by_x.items()
    }
    for x, indices in coverage.items():
        if not math.isfinite(x):
            raise ValueError("A conveyor scan position is not finite.")
        if not indices.issubset(all_indices):
            raise ValueError("Coverage contains an out-of-range trajectory index.")

    remaining = set(all_indices)
    selected: list[float] = []
    while remaining:
        candidates = [
            (len(indices & remaining), -abs(x - preferred_x_m), -x, x)
            for x, indices in coverage.items()
            if x not in selected and indices & remaining
        ]
        if not candidates:
            missing = ", ".join(str(i + 1) for i in sorted(remaining))
            raise ValueError(
                "The full trajectory cannot be covered by the scanned X positions. "
                f"Uncovered point indices: {missing}"
            )
        _, _, _, chosen_x = max(candidates)
        selected.append(chosen_x)
        remaining.difference_update(coverage[chosen_x])

    assignments: dict[float, list[int]] = {x: [] for x in selected}
    for index in range(point_count):
        eligible = [x for x in selected if index in coverage[x]]
        chosen_x = min(
            eligible,
            key=lambda x: (abs(x - preferred_x_m), x),
        )
        assignments[chosen_x].append(index)

    segments: list[ConveyorSegment] = []
    for x in sorted(selected):
        indices = sorted(assignments[x])
        if not indices:
            continue
        start = previous = indices[0]
        group = int(route_group_ids[start])
        for index in indices[1:]:
            current_group = int(route_group_ids[index])
            if index != previous + 1 or current_group != group:
                segments.append(ConveyorSegment(x, group, start, previous))
                start = index
                group = current_group
            previous = index
        segments.append(ConveyorSegment(x, group, start, previous))

    covered = {
        index
        for segment in segments
        for index in segment.indices
    }
    if covered != all_indices:
        raise RuntimeError("Internal coverage assignment did not cover the complete route.")
    return sorted(selected), segments


def shift_robot_targets_for_world_x(
    positions_xyz_m: np.ndarray,
    world_x_delta_m: float,
    world_from_robot_rotation: np.ndarray,
) -> np.ndarray:
    """Translate robot-base target positions by a World-X product displacement."""
    positions = np.asarray(positions_xyz_m, dtype=np.float64)
    rotation = np.asarray(world_from_robot_rotation, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Target positions must have shape (N, 3).")
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("World-from-robot rotation must be a finite 3x3 matrix.")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("World-from-robot rotation must be orthonormal.")
    if not math.isfinite(float(world_x_delta_m)):
        raise ValueError("World-X displacement must be finite.")
    delta_robot = rotation.T @ np.array(
        [float(world_x_delta_m), 0.0, 0.0], dtype=np.float64
    )
    return positions + delta_robot


def validate_stage1_only(stage_name: str) -> bool:
    """Return whether a candidate stage is permitted in conveyor coverage mode."""
    return str(stage_name).upper() == "STAGE1_TCP_Z_ROTATION"
