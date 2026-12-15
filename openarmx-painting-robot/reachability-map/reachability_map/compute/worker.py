from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .manipulability import jacobian_quality_metrics
from .asada import asada_dynamic_metrics, gravity_dynamic_metrics

# ---------------------------------------------------------------------------
# Module-level globals — set once per worker process by worker_init()
# ---------------------------------------------------------------------------
_ets = None
_robot = None
_dynamics_robot = None   # robot used for inertia(); may differ from _robot
_orientations: np.ndarray | None = None
_solver = None
_isotropy_percentile = 10.0
_asada_available = True
_gravity_available = False  # True when dynamics robot supports gravity_torques()

def worker_init(
    urdf_path: str,
    gripper_link: str,
    orientations: np.ndarray,
    solver_config: dict,
) -> None:
    """Initialise per-process globals for the multiprocessing pool.

    Called once in each worker process before any tasks are dispatched.
    Re-loading the robot here (rather than forking a pre-loaded one) avoids
    fork-safety issues with the underlying C++ robot libraries.

    Parameters
    ----------
    urdf_path:
        Absolute path to the robot URDF.
    gripper_link:
        End-effector link name.
    orientations:
        (N, 4) float32 array of quaternions [qx, qy, qz, qw].
    solver_config:
        Dict with keys: solver_name, ilimit, slimit, tol.
    """
    global _ets, _robot, _dynamics_robot, _orientations, _solver, _isotropy_percentile, _asada_available, _gravity_available

    from ..robot.robot_loader import load_robot, get_ets
    from ..robot.ik_solver import IKSolverWrapper

    robot = load_robot(urdf_path, gripper_link)
    _ets = get_ets(robot, gripper_link)
    _robot = robot
    _orientations = orientations
    _solver = IKSolverWrapper(
        solver_name=solver_config["solver_name"],
        ilimit=solver_config["ilimit"],
        slimit=solver_config["slimit"],
        tol=solver_config["tol"],
    )
    _isotropy_percentile = float(solver_config.get("isotropy_percentile", 10.0))
    _asada_available = bool(solver_config.get("asada_available", True))

    dynamics_urdf_path = solver_config.get("dynamics_urdf_path", "")
    dynamics_robot_name = solver_config.get("dynamics_robot_name", "")
    gravity = solver_config.get("gravity", [0.0, 0.0, -9.81])
    if _asada_available and dynamics_urdf_path:
        from ..robot.pinocchio_dynamics import PinocchioDynamicsRobot
        _dynamics_robot = PinocchioDynamicsRobot(dynamics_urdf_path, gravity=np.asarray(gravity))
    elif _asada_available and dynamics_robot_name:
        import roboticstoolbox.models.DH as rtb_dh
        from ..reachability import _patch_dh_dynamics
        _dynamics_robot = getattr(rtb_dh, dynamics_robot_name)()
        _patch_dh_dynamics(_dynamics_robot, dynamics_robot_name)
    elif _asada_available:
        _dynamics_robot = robot
    else:
        _dynamics_robot = None
    _gravity_available = (
        _dynamics_robot is not None
        and hasattr(_dynamics_robot, "gravity_torques")
        and hasattr(_dynamics_robot, "effort_limit")
    )


def compute_voxel_reachability(task: tuple) -> dict:
    """Compute the reachability index for a single voxel.

    This function must be a module-level callable so that it is picklable
    across multiprocessing boundaries.

    Parameters
    ----------
    task:
        Tuple of (flat_idx: int, xyz: tuple[float, float, float]).

    Returns
    -------
    dict with keys:
        'flat_idx'            — int, the flat voxel index
        'reach_index'         — float in [0.0, 1.0]
        'n_success'           — int, number of orientations for which IK succeeded
        'manip_index'         — float, mean Yoshikawa manipulability over successful IK solutions
                               (0.0 if no orientation succeeded)
        'isotropy_index'      — float, low-percentile translational isotropy over successful
                               IK solutions (0.0 if no orientation succeeded)
        'asada_index'         — float, mean Asada dynamic manipulability det(D)^(1/6) over
                               successful IK solutions (0.0 if no orientation succeeded)
        'asada_isotropy_index' — float, low-percentile dynamic isotropy λ_min/λ_max over
                               successful IK solutions (0.0 if no orientation succeeded)
        'gravity_margin_index'     — float, mean gravity torque margin (positive = headroom,
                               negative = gravity exceeds limit); 0.0 if unavailable
        'gravity_asada_index'      — float, mean det(Dg)^(1/6) gravity-compensated dynamic
                               manipulability; 0.0 if unavailable
    """
    flat_idx, xyz = task
    orientations = _orientations
    n = len(orientations)
    n_success = 0
    manip_sum = 0.0
    isotropy_values: list[float] = []
    asada_n_success = 0
    asada_sum = 0.0
    asada_isotropy_values: list[float] = []
    gravity_n_success = 0
    gravity_margin_sum = 0.0
    gravity_asada_sum = 0.0

    T = np.eye(4, dtype=np.float64)
    T[0, 3], T[1, 3], T[2, 3] = float(xyz[0]), float(xyz[1]), float(xyz[2])

    for i in range(n):
        quat_xyzw = orientations[i]  # [qx, qy, qz, qw]
        T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
        success, q = _solver.solve(_ets, T)
        if success:
            n_success += 1
            manipulability, isotropy = jacobian_quality_metrics(_ets, q)
            manip_sum += manipulability
            isotropy_values.append(isotropy)
            if _asada_available:
                asada_result = asada_dynamic_metrics(_ets, _dynamics_robot, q)
                if asada_result is not None:
                    asada_n_success += 1
                    asada_sum += asada_result[0]
                    asada_isotropy_values.append(asada_result[1])
                if _gravity_available:
                    grav_result = gravity_dynamic_metrics(_ets, _dynamics_robot, q)
                    if grav_result is not None:
                        gravity_n_success += 1
                        gravity_margin_sum += grav_result[0]
                        gravity_asada_sum += grav_result[1]

    reach_index = n_success / n if n > 0 else 0.0
    manip_index = manip_sum / n_success if n_success > 0 else 0.0
    isotropy_index = (
        float(np.percentile(np.asarray(isotropy_values, dtype=np.float64), _isotropy_percentile))
        if n_success > 0
        else 0.0
    )
    asada_index = asada_sum / asada_n_success if asada_n_success > 0 else 0.0
    asada_isotropy_index = (
        float(np.percentile(np.asarray(asada_isotropy_values, dtype=np.float64), _isotropy_percentile))
        if asada_n_success > 0
        else 0.0
    )
    gravity_margin_index = gravity_margin_sum / gravity_n_success if gravity_n_success > 0 else 0.0
    gravity_asada_index = gravity_asada_sum / gravity_n_success if gravity_n_success > 0 else 0.0

    return {
        "flat_idx": flat_idx,
        "reach_index": reach_index,
        "n_success": n_success,
        "manip_index": manip_index,
        "isotropy_index": isotropy_index,
        "asada_index": asada_index,
        "asada_isotropy_index": asada_isotropy_index,
        "gravity_margin_index": gravity_margin_index,
        "gravity_asada_index": gravity_asada_index,
    }
