from __future__ import annotations

import numpy as np


_EIGEN_EPS = 1e-12


def asada_dynamic_metrics(ets, robot, q: np.ndarray) -> tuple[float, float] | None:
    """Compute Asada dynamic manipulability and dynamic isotropy for one joint state.

    Builds the dynamic manipulability ellipsoid D = J M⁻¹ Jᵀ where M(q) is
    the joint-space inertia matrix.

    Returns
    -------
    (asada_index, asada_isotropy) if inertia is available, or None if
    robot.inertia() fails (e.g. URDF lacks inertial tags).  Callers must
    skip None results rather than substituting a fallback, since mixing
    dynamic and kinematic values in the same accumulation is incorrect.

    asada_index : float
        det(D)^(1/6) — geometric mean of eigenvalues of D.  Analogous to
        Yoshikawa manipulability but weighted by joint inertia.
    asada_isotropy : float
        λ_min(D) / λ_max(D) in [0, 1].  Measures how uniform the dynamic
        acceleration capability is across task-space directions.
    """
    q64 = np.asarray(q, dtype=np.float64)
    J = np.asarray(ets.jacob0(q64), dtype=np.float64)          # (6, n)
    n_joints = J.shape[1]

    try:
        M = np.asarray(robot.inertia(q64), dtype=np.float64)   # (n, n)
    except Exception:
        return None

    # Reject all-zero matrices (no inertial data at all)
    if not np.any(M != 0):
        return None

    # Use pinv: handles positive semi-definite M (e.g. joints with zero modeled
    # inertia) by inverting only non-zero eigenvalues instead of crashing.
    M_inv = np.linalg.pinv(M)

    D = J @ M_inv @ J.T                                         # (6, 6)

    # eigvalsh assumes symmetric — clips numerical noise below zero
    eigenvalues = np.maximum(np.linalg.eigvalsh(D), 0.0)

    # Asada index: det(D)^(1/6) = geometric mean of the 6 eigenvalues
    prod = float(np.prod(eigenvalues))
    asada_index = prod ** (1.0 / len(eigenvalues)) if prod > 0.0 else 0.0

    # Dynamic isotropy: λ_min / λ_max
    lambda_max = float(eigenvalues[-1])
    lambda_min = float(eigenvalues[0])
    if lambda_max <= _EIGEN_EPS:
        asada_isotropy = 0.0
    else:
        asada_isotropy = float(np.clip(lambda_min / lambda_max, 0.0, 1.0))

    return asada_index, asada_isotropy


def gravity_dynamic_metrics(ets, robot, q: np.ndarray) -> tuple[float, float] | None:
    """Compute gravity-aware metrics for one joint state.

    Requires ``robot`` to expose ``gravity_torques(q)`` and ``effort_limit``
    (i.e. a ``PinocchioDynamicsRobot``).  Returns None for other robot types
    or when effort limits are not defined in the URDF.

    Parameters
    ----------
    ets:
        ETS kinematic chain.
    robot:
        Dynamics robot with ``gravity_torques(q)``, ``effort_limit``, and ``inertia(q)``.
    q:
        Joint configuration vector.

    Returns
    -------
    (gravity_margin, gravity_asada_index, gravity_asada_isotropy) or None.

    gravity_margin : float
        min_i( (τ_max_i - |g_i(q)|) / τ_max_i ) over joints with defined effort limits.
        Positive means torque headroom remains; negative means gravity exceeds limit.
    gravity_asada_index : float
        det(D_g)^(1/6) where D_g = J diag(τ_avail) M⁻¹ diag(τ_avail) Jᵀ.
        Gravity-compensated dynamic manipulability.
    """
    if not (hasattr(robot, "gravity_torques") and hasattr(robot, "effort_limit")):
        return None

    q64 = np.asarray(q, dtype=np.float64)
    tau_max = robot.effort_limit  # (n,)
    valid = tau_max > 0
    if not np.any(valid):
        return None

    g = robot.gravity_torques(q64)  # (n,)
    gravity_margin = float(np.min((tau_max[valid] - np.abs(g[valid])) / tau_max[valid]))

    # Gravity-compensated Asada: scale by available torque after gravity compensation
    J = np.asarray(ets.jacob0(q64), dtype=np.float64)  # (6, n)
    try:
        M = np.asarray(robot.inertia(q64), dtype=np.float64)  # (n, n)
    except Exception:
        return gravity_margin, 0.0

    if not np.any(M != 0):
        return gravity_margin, 0.0

    tau_avail = np.maximum(tau_max - np.abs(g), 0.0)  # (n,) clamp at zero
    W = np.diag(tau_avail)
    M_inv = np.linalg.pinv(M)
    D_g = J @ W @ M_inv @ W @ J.T  # (6, 6)

    eigenvalues = np.maximum(np.linalg.eigvalsh(D_g), 0.0)
    prod = float(np.prod(eigenvalues))
    gravity_asada_index = prod ** (1.0 / len(eigenvalues)) if prod > 0.0 else 0.0

    return gravity_margin, gravity_asada_index


def aggregate_gravity_metrics(
    ets,
    robot,
    joint_solutions: np.ndarray,
) -> tuple[float, float]:
    """Aggregate gravity-aware metrics over a set of joint solutions.

    Returns
    -------
    (mean_gravity_margin, mean_gravity_asada_index)
    Both 0.0 if joint_solutions is empty or robot lacks gravity support.
    """
    if len(joint_solutions) == 0:
        return 0.0, 0.0

    margin_values: list[float] = []
    grav_asada_sum = 0.0

    for q in joint_solutions:
        result = gravity_dynamic_metrics(ets, robot, q)
        if result is None:
            continue
        margin, grav_idx = result
        margin_values.append(margin)
        grav_asada_sum += grav_idx

    n = len(margin_values)
    if n == 0:
        return 0.0, 0.0

    return float(np.mean(margin_values)), grav_asada_sum / n


def aggregate_asada_metrics(
    ets,
    robot,
    joint_solutions: np.ndarray,
    isotropy_percentile: float = 10.0,
) -> tuple[float, float]:
    """Aggregate mean Asada index and low-percentile dynamic isotropy over solutions.

    Parameters
    ----------
    ets:
        ETS kinematic chain.
    robot:
        ERobot instance (needed for inertia(q)).
    joint_solutions:
        (K, n) array of successful joint configurations.
    isotropy_percentile:
        Percentile for the isotropy tail score (default 10 → p10).

    Returns
    -------
    (asada_mean, asada_isotropy_score) — both 0.0 if joint_solutions is empty.
    """
    if len(joint_solutions) == 0:
        return 0.0, 0.0

    asada_sum = 0.0
    isotropy_values: list[float] = []
    for q in joint_solutions:
        result = asada_dynamic_metrics(ets, robot, q)
        if result is None:
            continue
        idx, iso = result
        asada_sum += idx
        isotropy_values.append(iso)

    n = len(isotropy_values)
    if n == 0:
        return 0.0, 0.0
    asada_mean = asada_sum / n
    isotropy_score = float(np.percentile(np.asarray(isotropy_values, dtype=np.float64), isotropy_percentile))
    return asada_mean, isotropy_score
