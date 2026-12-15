from __future__ import annotations

import numpy as np


_SINGULAR_VALUE_EPS = 1e-12


def jacobian_quality_metrics(ets, q: np.ndarray) -> tuple[float, float]:
    """Compute manipulability and translational isotropy for one joint state."""
    J = np.asarray(ets.jacob0(np.asarray(q, dtype=np.float64)), dtype=np.float64)

    det = float(np.linalg.det(J @ J.T))
    manipulability = float(np.sqrt(max(det, 0.0)))

    Jv = J[:3, :]
    singular_values = np.linalg.svd(Jv, compute_uv=False)
    if singular_values.size == 0:
        isotropy = 0.0
    else:
        sigma_max = float(singular_values[0])
        sigma_min = float(singular_values[-1])
        if sigma_max <= _SINGULAR_VALUE_EPS:
            isotropy = 0.0
        else:
            isotropy = float(np.clip(sigma_min / sigma_max, 0.0, 1.0))

    return manipulability, isotropy


def yoshikawa_manipulability(ets, q: np.ndarray) -> float:
    """Compute Yoshikawa manipulability for one joint configuration."""
    return jacobian_quality_metrics(ets, q)[0]


def translational_isotropy(ets, q: np.ndarray) -> float:
    """Compute sigma_min/sigma_max on the translational Jacobian rows."""
    return jacobian_quality_metrics(ets, q)[1]


def mean_yoshikawa_manipulability(ets, joint_solutions: np.ndarray) -> float:
    """Compute mean Yoshikawa manipulability over a set of joint solutions."""
    return aggregate_kinematic_metrics(ets, joint_solutions)[0]


def percentile_translational_isotropy(
    ets,
    joint_solutions: np.ndarray,
    percentile: float = 10.0,
) -> float:
    """Aggregate translational isotropy with a low-percentile tail score."""
    return aggregate_kinematic_metrics(
        ets,
        joint_solutions,
        isotropy_percentile=percentile,
    )[1]


def aggregate_kinematic_metrics(
    ets,
    joint_solutions: np.ndarray,
    isotropy_percentile: float = 10.0,
) -> tuple[float, float]:
    """Aggregate mean manipulability and percentile isotropy over solutions."""
    if not 0.0 <= isotropy_percentile <= 100.0:
        raise ValueError(
            f"isotropy_percentile must be in [0, 100], got {isotropy_percentile}"
        )

    if len(joint_solutions) == 0:
        return 0.0, 0.0

    manip_sum = 0.0
    isotropy_values = np.empty(len(joint_solutions), dtype=np.float64)
    for i, q in enumerate(joint_solutions):
        manipulability, isotropy = jacobian_quality_metrics(ets, q)
        manip_sum += manipulability
        isotropy_values[i] = isotropy

    manip_mean = manip_sum / len(joint_solutions)
    isotropy_score = float(np.percentile(isotropy_values, isotropy_percentile))
    return manip_mean, isotropy_score
