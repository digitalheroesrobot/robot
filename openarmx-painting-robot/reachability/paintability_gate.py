#!/usr/bin/env python3
"""Fail-closed acceptance criteria for OpenArmX paintability candidates.

This module deliberately does not infer missing validation results. A candidate
is paintable only when every required measurement is present and passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class PaintabilityLimits:
    """Conservative default acceptance limits; all distances are in meters."""

    xyz_step_m: float = 0.10
    orientation_samples: int = 24
    max_tcp_position_error_m: float = 0.001
    max_tcp_orientation_error_rad: float = math.radians(0.5)
    min_normalized_joint_margin: float = 0.10
    min_jacobian_sigma: float = 0.01
    max_jacobian_condition: float = 100.0
    max_spray_axis_error_rad: float = math.radians(15.0)
    max_standoff_error_m: float = 0.005
    require_collision_free: bool = True
    require_path_valid: bool = True


@dataclass(frozen=True)
class PaintabilityDecision:
    accepted: bool
    failures: tuple[str, ...]
    metrics: dict[str, Any]


def _finite_number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def evaluate_candidate(
    metrics: dict[str, Any],
    limits: PaintabilityLimits | None = None,
) -> PaintabilityDecision:
    """Evaluate one exact XYZ+orientation candidate. Missing evidence fails closed."""
    limits = limits or PaintabilityLimits()
    failures: list[str] = []

    def number(key: str) -> float | None:
        value = _finite_number(metrics.get(key))
        if value is None:
            failures.append(f"missing_or_invalid:{key}")
        return value

    position_error = number("tcp_position_error_m")
    orientation_error = number("tcp_orientation_error_rad")
    joint_margin = number("minimum_normalized_joint_margin")
    sigma_min = number("jacobian_sigma_min")
    condition = number("jacobian_condition")
    spray_error = number("spray_axis_error_rad")
    standoff_error = number("standoff_error_m")

    if position_error is not None and position_error > limits.max_tcp_position_error_m:
        failures.append("tcp_position_error")
    if orientation_error is not None and orientation_error > limits.max_tcp_orientation_error_rad:
        failures.append("tcp_orientation_error")
    if joint_margin is not None and joint_margin < limits.min_normalized_joint_margin:
        failures.append("joint_limit_margin")
    if sigma_min is not None and sigma_min < limits.min_jacobian_sigma:
        failures.append("singularity_sigma")
    if condition is not None and condition > limits.max_jacobian_condition:
        failures.append("singularity_condition")
    if spray_error is not None and spray_error > limits.max_spray_axis_error_rad:
        failures.append("spray_direction")
    if standoff_error is not None and standoff_error > limits.max_standoff_error_m:
        failures.append("spray_standoff")

    if limits.require_collision_free:
        if metrics.get("collision_checked") is not True:
            failures.append("collision_not_verified")
        elif metrics.get("collision_free") is not True:
            failures.append("collision")
    if limits.require_path_valid:
        if metrics.get("path_checked") is not True:
            failures.append("path_not_verified")
        elif metrics.get("path_valid") is not True:
            failures.append("path_continuity")

    # IK must be explicitly solved and the returned solution must be finite.
    if metrics.get("ik_success") is not True:
        failures.append("ik_failed_or_unverified")
    solution = metrics.get("joint_solution_rad")
    if not isinstance(solution, (list, tuple)) or len(solution) != 7:
        failures.append("invalid_joint_solution")
    else:
        values = [_finite_number(v) for v in solution]
        if any(v is None for v in values):
            failures.append("non_finite_joint_solution")

    return PaintabilityDecision(
        accepted=not failures,
        failures=tuple(dict.fromkeys(failures)),
        metrics=dict(metrics),
    )


def limits_as_dict(limits: PaintabilityLimits | None = None) -> dict[str, Any]:
    """Return the active thresholds for result-file metadata."""
    return asdict(limits or PaintabilityLimits())
