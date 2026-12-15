from __future__ import annotations

import multiprocessing as mp
import os
from math import pi

import numpy as np
from tqdm import tqdm

from .config import ReachabilityConfig
from .compute.manipulability import aggregate_kinematic_metrics
from .compute.asada import aggregate_asada_metrics, aggregate_gravity_metrics
from .hdf5_io import init_hdf5_writer, stream_voxel_result
from .compute.orientation_sampler import estimate_n_orientations, sample_orientations
from .robot.robot_loader import get_ets, load_robot
from .compute.voxel_grid import auto_bounds, build_voxel_grid
from .compute.worker import compute_voxel_reachability, worker_init


# Maps robot.name (lowercase) to the rtb.models.DH class name.
_RTB_DYNAMICS_MAP: dict[str, str] = {
    "panda": "Panda",
    "ur3":   "UR3",
    "ur5":   "UR5",
    "ur10":  "UR10",
}

# Per-link inertia tensor patches for DH models whose last link has a CoM on
# the joint rotation axis (giving zero rotational inertia from the mass term)
# and no inertia tensor set.  Values are cylinder approximations derived from
# published UR link geometry; sufficient for relative workspace comparison.
#
# Format: robot_name → list of (link_index, I_3x3)
_DH_INERTIA_PATCHES: dict[str, list[tuple[int, np.ndarray]]] = {
    # UR3 wrist-3: m=0.350 kg, r≈29 mm, l≈30 mm
    "ur3": [(-1, np.diag([1.0e-4, 1.0e-4, 1.5e-4]))],
    # UR5 wrist-3: m=0.190 kg, r≈37 mm, l≈37 mm
    "ur5": [(-1, np.diag([8.5e-5, 8.5e-5, 1.3e-4]))],
    # UR10 wrist-3: m=0.365 kg, r≈40 mm, l≈46 mm
    "ur10": [(-1, np.diag([2.0e-4, 2.0e-4, 2.9e-4]))],
}


def _patch_dh_dynamics(dyn_robot, robot_name: str) -> None:
    """Apply inertia tensor patches to a DH robot model in-place."""
    patches = _DH_INERTIA_PATCHES.get(robot_name.lower(), [])
    for link_idx, I_tensor in patches:
        dyn_robot.links[link_idx].I = I_tensor


def _load_dynamics_robot(robot_name: str, qlim: np.ndarray, urdf_path: str = "", gravity=None):
    """Load a dynamics robot to use for inertia() calls.

    Strategy (in order):
    1. If the URDF has <inertial> tags, try pinocchio (accurate, URDF-derived).
    2. If the URDF lacks them but a DH model exists, fall back to DH + patch.
    3. If neither succeeds, return None.

    Returns the robot object, or None if no dynamics source is available.
    """
    # --- 1. Try pinocchio first (uses the actual URDF inertial data) ---
    if urdf_path:
        from .robot.pinocchio_dynamics import PinocchioDynamicsRobot, urdf_has_inertial
        if urdf_has_inertial(urdf_path):
            try:
                grav_vec = np.asarray(gravity) if gravity is not None else None
                dyn = PinocchioDynamicsRobot(urdf_path, gravity=grav_vec)
                q_test = np.zeros(dyn.n)
                M = dyn.inertia(q_test)
                if np.all(np.isfinite(M)) and np.any(M != 0):
                    return dyn
            except Exception:
                pass  # fall through to DH

    # --- 2. Fall back to DH + inertia tensor patch ---
    import roboticstoolbox.models.DH as rtb_dh

    model_name = _RTB_DYNAMICS_MAP.get(robot_name.lower())
    if model_name is None:
        return None
    try:
        dyn_robot = getattr(rtb_dh, model_name)()
        _patch_dh_dynamics(dyn_robot, robot_name)
        q_test = np.zeros(dyn_robot.n)
        M = np.asarray(dyn_robot.inertia(q_test), dtype=np.float64)
        if not np.all(np.isfinite(M)) or not (M != 0).any():
            return None
        return dyn_robot
    except Exception:
        return None


def _test_asada_available(robot, qlim: np.ndarray) -> bool:
    """Return True if robot.inertia() works for this robot.

    Tests with the midpoint of joint limits.  URDF-loaded robots may lack
    the dynamic parameters (masses, inertias) that the Newton-Euler solver
    requires, in which case inertia() raises TypeError or similar.
    """
    q_mid = (qlim[0] + qlim[1]) / 2.0
    try:
        M = np.asarray(robot.inertia(q_mid), dtype=np.float64)
        return np.all(np.isfinite(M)) and M.shape[0] == M.shape[1]
    except Exception:
        return False


def run(config: ReachabilityConfig) -> None:
    if not 0.0 <= config.isotropy_percentile <= 100.0:
        raise ValueError(
            f"isotropy_percentile must be in [0, 100], got {config.isotropy_percentile}"
        )

    # ... (Phase 1 Setup stays mostly same, but we check use_gpu)
    gravity = list(config.gravity)
    robot = load_robot(config.urdf_path, config.gripper_link)
    qlim = robot.qlim
    n_joints = int(qlim.shape[1])
    robot_name: str = robot.name
    asada_available = _test_asada_available(robot, qlim)
    dynamics_robot = robot
    # Always attempt pinocchio/DH for accurate dynamics and gravity support.
    # Even when rtb inertia() works, pinocchio is preferred because it also
    # provides gravity_torques() and effort_limit for the gravity metrics.
    best_dynamics = _load_dynamics_robot(robot_name, qlim, os.path.abspath(config.urdf_path), gravity=gravity)
    if best_dynamics is not None:
        dynamics_robot = best_dynamics
        asada_available = True

    if config.n_orientations is not None:
        n_orientations = config.n_orientations
        actual_quat_delta = (3.0 * pi**2 / n_orientations) ** (1.0 / 3.0)
    else:
        n_orientations = estimate_n_orientations(config.quat_delta)
        actual_quat_delta = config.quat_delta

    orientations = sample_orientations(n_orientations)  # (N, 4) float32

    bounds = config.bounds if config.bounds is not None else auto_bounds(robot, qlim)
    gpu_solver = None

    if config.tight_bounds and config.bounds is None:
        if not config.quiet:
            print("Finding tight bounds...")
        from .compute.bounds_finder import find_tight_bounds
        if config.use_gpu:
            from .robot.curobo_solver import CuroboIKSolver
            gpu_solver = CuroboIKSolver(config.urdf_path, config.gripper_link)
        bounds = find_tight_bounds(
            initial_bounds=bounds,
            delta=config.xyz_delta,
            urdf_path=config.urdf_path,
            gripper_link=config.gripper_link,
            orientations=orientations,
            solver_config={
                "solver_name": config.ik_solver,
                "ilimit": config.ik_ilimit,
                "slimit": config.ik_slimit,
                "tol": config.ik_tol,
            },
            use_gpu=config.use_gpu,
            gpu_solver=gpu_solver,
            gpu_batch_size=config.gpu_batch_size,
            quiet=config.quiet,
        )

    centers_flat, grid_shape = build_voxel_grid(bounds, config.xyz_delta)
    nx, ny, nz = grid_shape
    n_voxels = len(centers_flat)

    if not config.quiet:
        print(f"Robot      : {robot_name} ({n_joints} joints)")
        print(f"Workspace  : x=[{bounds.x_min:.2f}, {bounds.x_max:.2f}]  "
              f"y=[{bounds.y_min:.2f}, {bounds.y_max:.2f}]  "
              f"z=[{bounds.z_min:.2f}, {bounds.z_max:.2f}]")
        print(f"Grid       : {nx}×{ny}×{nz} = {n_voxels:,} voxels  (δ={config.xyz_delta} m)")
        print(f"Orientations: {n_orientations}  (quat_delta ≈ {actual_quat_delta:.3f})")
        if config.use_gpu:
            print(f"IK solver  : cuRobo (GPU)  batch_size={config.gpu_batch_size}")
        else:
            n_workers = config.n_workers if config.n_workers is not None else (os.cpu_count() or 1)
            print(f"Workers    : {n_workers}")
            print(f"IK solver  : {config.ik_solver}  slimit={config.ik_slimit}  "
                  f"ilimit={config.ik_ilimit}  tol={config.ik_tol}")
        print(
            f"Isotropy   : translational Jv, p{config.isotropy_percentile:g} over successful orientations"
        )
        if asada_available:
            from .robot.pinocchio_dynamics import PinocchioDynamicsRobot
            if dynamics_robot is robot:
                dyn_source = "URDF"
            elif isinstance(dynamics_robot, PinocchioDynamicsRobot):
                dyn_source = f"pinocchio({os.path.basename(config.urdf_path)})"
            else:
                dyn_source = f"rtb.DH.{type(dynamics_robot).__name__}(patched)"
            gravity_available = isinstance(dynamics_robot, PinocchioDynamicsRobot)
            print(f"Asada      : D=J M⁻¹ Jᵀ  dynamics={dyn_source}  p{config.isotropy_percentile:g} isotropy")
            if gravity_available:
                gx, gy, gz = gravity
                print(f"Gravity    : [{gx:.2f}, {gy:.2f}, {gz:.2f}] m/s²  "
                      f"→ gravity_margin + gravity_asada metrics enabled")
            else:
                print(f"Gravity    : unavailable (URDF lacks <inertial> tags; "
                      f"provide a URDF with inertial data for gravity metrics)")
        else:
            print("Asada      : unavailable (no inertial parameters found) — skipped")

    grid_meta = {
        "origin": [bounds.x_min, bounds.y_min, bounds.z_min],
        "shape": list(grid_shape),
        "delta": config.xyz_delta,
        "robot_name": robot_name,
        "n_joints": n_joints,
        "actual_quat_delta": actual_quat_delta,
    }

    if config.use_gpu:
        ets = get_ets(robot, config.gripper_link)
        run_gpu(config, centers_flat, grid_shape, orientations, grid_meta,
                ets=ets,
                dynamics_robot=dynamics_robot,
                asada_available=asada_available,
                gravity=gravity,
                gpu_solver=gpu_solver if config.tight_bounds and config.bounds is None else None)
    else:
        from .robot.pinocchio_dynamics import PinocchioDynamicsRobot
        if asada_available and isinstance(dynamics_robot, PinocchioDynamicsRobot):
            dynamics_robot_name = ""
            dynamics_urdf_path = os.path.abspath(config.urdf_path)
        elif asada_available and dynamics_robot is not robot:
            dynamics_robot_name = type(dynamics_robot).__name__
            dynamics_urdf_path = ""
        else:
            dynamics_robot_name = ""
            dynamics_urdf_path = ""
        run_cpu(config, centers_flat, grid_shape, orientations, grid_meta,
                asada_available=asada_available,
                dynamics_robot_name=dynamics_robot_name,
                dynamics_urdf_path=dynamics_urdf_path,
                gravity=gravity)


def run_cpu(config, centers_flat, grid_shape, orientations, grid_meta,
            asada_available: bool = True,
            dynamics_robot_name: str = "",
            dynamics_urdf_path: str = "",
            gravity=None) -> None:
    n_voxels = len(centers_flat)
    n_workers = config.n_workers if config.n_workers is not None else (os.cpu_count() or 1)
    chunksize = max(1, n_voxels // (n_workers * 16))

    solver_config = {
        "solver_name": config.ik_solver,
        "ilimit": config.ik_ilimit,
        "slimit": config.ik_slimit,
        "tol": config.ik_tol,
        "isotropy_percentile": config.isotropy_percentile,
        "asada_available": asada_available,
        "dynamics_robot_name": dynamics_robot_name,
        "dynamics_urdf_path": dynamics_urdf_path,
        "gravity": gravity if gravity is not None else [0.0, 0.0, -9.81],
    }

    voxel_tasks = [
        (i, (float(centers_flat[i, 0]), float(centers_flat[i, 1]), float(centers_flat[i, 2])))
        for i in range(n_voxels)
    ]

    n_reachable = 0
    with init_hdf5_writer(
        path=config.output_path,
        reachability_shape=grid_shape,
        orientations=orientations,
        config=config,
        grid_meta=grid_meta,
    ) as f:
        with mp.Pool(
            processes=n_workers,
            initializer=worker_init,
            initargs=(
                os.path.abspath(config.urdf_path),
                config.gripper_link,
                orientations,
                solver_config,
            ),
        ) as pool:
            for result in tqdm(
                pool.imap_unordered(compute_voxel_reachability, voxel_tasks, chunksize=chunksize),
                total=n_voxels,
                desc="Voxels (CPU)",
                unit="vox",
                disable=config.quiet,
            ):
                stream_voxel_result(
                    f,
                    result["flat_idx"],
                    grid_shape,
                    result["reach_index"],
                    result.get("manip_index", 0.0),
                    result.get("isotropy_index", 0.0),
                    result.get("asada_index", 0.0),
                    result.get("asada_isotropy_index", 0.0),
                    result.get("gravity_margin_index", 0.0),
                    result.get("gravity_asada_index", 0.0),
                )
                if result["reach_index"] > 0:
                    n_reachable += 1

    _print_summary(config, n_reachable, n_voxels)


def run_gpu(config, centers_flat, grid_shape, orientations, grid_meta,
            ets,
            dynamics_robot,
            asada_available: bool = True,
            gravity=None,
            gpu_solver=None) -> None:
    if gpu_solver is not None:
        solver = gpu_solver
    else:
        from .robot.curobo_solver import CuroboIKSolver
        solver = CuroboIKSolver(config.urdf_path, config.gripper_link)
    n_voxels = len(centers_flat)
    n_orientations = len(orientations)
    
    # Batch by voxels
    voxels_per_batch = max(1, config.gpu_batch_size // n_orientations)
    n_batches = (n_voxels + voxels_per_batch - 1) // voxels_per_batch
    
    n_reachable = 0
    with init_hdf5_writer(
        path=config.output_path,
        reachability_shape=grid_shape,
        orientations=orientations,
        config=config,
        grid_meta=grid_meta,
    ) as f:
        for b in tqdm(range(n_batches), desc="Batches (GPU)", disable=config.quiet):
            start_idx = b * voxels_per_batch
            end_idx = min(start_idx + voxels_per_batch, n_voxels)
            batch_size = end_idx - start_idx

            batch_voxels = centers_flat[start_idx:end_idx]  # (batch_size, 3)

            # Repeat voxels for each orientation
            # [v1, v1, ..., v1, v2, v2, ..., v2, ...]
            xyz_batch = np.repeat(batch_voxels, n_orientations, axis=0)  # (batch_size * n_ori, 3)
            # Repeat orientations for each voxel
            # [o1, o2, ..., oN, o1, o2, ..., oN, ...]
            ori_batch = np.tile(orientations, (batch_size, 1))  # (batch_size * n_ori, 4)

            success_mask, joint_solutions = solver.solve_batch(
                xyz_batch,
                ori_batch,
                return_solutions=True,
            )
            success_mask = success_mask.reshape(batch_size, n_orientations)
            joint_solutions = joint_solutions.reshape(batch_size, n_orientations, -1)

            for i in range(batch_size):
                flat_idx = start_idx + i
                voxel_mask = success_mask[i]
                n_success = int(np.sum(voxel_mask))
                reach_index = n_success / n_orientations
                solutions = joint_solutions[i, voxel_mask]
                manip_index, isotropy_index = aggregate_kinematic_metrics(
                    ets,
                    solutions,
                    isotropy_percentile=config.isotropy_percentile,
                )
                if asada_available:
                    asada_index, asada_isotropy_index = aggregate_asada_metrics(
                        ets,
                        dynamics_robot,
                        solutions,
                        isotropy_percentile=config.isotropy_percentile,
                    )
                    gravity_margin_index, gravity_asada_index = aggregate_gravity_metrics(
                        ets,
                        dynamics_robot,
                        solutions,
                    )
                else:
                    asada_index, asada_isotropy_index = 0.0, 0.0
                    gravity_margin_index, gravity_asada_index = 0.0, 0.0

                stream_voxel_result(
                    f,
                    flat_idx,
                    grid_shape,
                    reach_index,
                    manip_index,
                    isotropy_index,
                    asada_index,
                    asada_isotropy_index,
                    gravity_margin_index,
                    gravity_asada_index,
                )
                if reach_index > 0:
                    n_reachable += 1

    _print_summary(config, n_reachable, n_voxels)


def _print_summary(config, n_reachable, n_voxels) -> None:
    if not config.quiet:
        print(f"\nDone. Output: {config.output_path}")
        print(f"Reachable voxels: {n_reachable:,} / {n_voxels:,} "
              f"({100.0 * n_reachable / n_voxels:.1f}%)")
