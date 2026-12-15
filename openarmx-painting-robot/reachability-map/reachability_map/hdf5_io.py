from __future__ import annotations

import datetime

import h5py
import numpy as np

from .config import ReachabilityConfig

VERSION = "1.0"


def _solver_attrs(config: ReachabilityConfig) -> tuple[str, str]:
    if config.use_gpu:
        return "cuRobo", "GPU"
    return config.ik_solver, "CPU"


def _write_root_attrs(
    f: "h5py.File",
    config: ReachabilityConfig,
    grid_meta: dict,
    orientations: np.ndarray,
) -> None:
    solver_name, solver_backend = _solver_attrs(config)
    f.attrs["version"] = VERSION
    f.attrs["urdf_path"] = config.urdf_path
    f.attrs["gripper_link"] = config.gripper_link
    f.attrs["robot_name"] = grid_meta.get("robot_name", "")
    f.attrs["n_joints"] = grid_meta.get("n_joints", 0)
    f.attrs["xyz_delta"] = config.xyz_delta
    f.attrs["actual_quat_delta"] = grid_meta.get("actual_quat_delta", config.quat_delta)
    f.attrs["n_orientations"] = len(orientations)
    f.attrs["ik_solver"] = solver_name
    f.attrs["ik_backend"] = solver_backend
    f.attrs["solver_label"] = f"{solver_name} ({solver_backend})"
    f.attrs["ik_slimit"] = config.ik_slimit
    f.attrs["ik_ilimit"] = config.ik_ilimit
    f.attrs["ik_tol"] = config.ik_tol
    f.attrs["n_workers"] = config.n_workers if config.n_workers is not None else 0
    f.attrs["isotropy_metric"] = "sigma_min(Jv)/sigma_max(Jv)"
    f.attrs["isotropy_basis"] = "translation"
    f.attrs["isotropy_percentile"] = config.isotropy_percentile
    f.attrs["isotropy_success_only"] = 1
    f.attrs["asada_index_metric"] = "det(J M^-1 J^T)^(1/6)"
    f.attrs["asada_isotropy_metric"] = "lambda_min(D)/lambda_max(D)"
    f.attrs["asada_ellipsoid"] = "D = J M^-1 J^T"
    f.attrs["asada_isotropy_percentile"] = config.isotropy_percentile
    f.attrs["asada_success_only"] = 1
    f.attrs["gravity_vector"] = list(config.gravity)
    if config.base_rotation is not None:
        f.attrs["base_rotation_deg"] = np.array(config.base_rotation, dtype=np.float32)
        f.attrs["base_rotation_convention"] = "intrinsic XYZ (roll, pitch, yaw) in degrees"
    if config.base_translation is not None:
        f.attrs["base_translation_m"] = np.array(config.base_translation, dtype=np.float32)
    f.attrs["gravity_margin_metric"] = "min_i((tau_max_i - |g_i(q)|) / tau_max_i)"
    f.attrs["gravity_asada_ellipsoid"] = "Dg = J diag(tau_avail) M^-1 diag(tau_avail) J^T"
    f.attrs["gravity_asada_index_metric"] = "det(Dg)^(1/6)"
    f.attrs["timestamp"] = datetime.datetime.utcnow().isoformat()


def write_hdf5(
    path: str,
    reachability_3d: np.ndarray,
    orientations: np.ndarray,
    config: ReachabilityConfig,
    grid_meta: dict,
) -> None:
    """Write a reachability map to an HDF5 file.

    Parameters
    ----------
    path:
        Output file path.
    reachability_3d:
        Float32 array of shape (nx, ny, nz) with per-voxel reachability index.
    orientations:
        Float32 array of shape (N, 4) with sampled quaternions [qx, qy, qz, qw].
    config:
        ReachabilityConfig used for the computation.
    grid_meta:
        Dict with keys: 'origin' (array[3]), 'shape' (tuple), 'delta' (float),
        'robot_name' (str), 'n_joints' (int), 'actual_quat_delta' (float).
    """
    with h5py.File(path, "w") as f:
        _write_root_attrs(f, config, grid_meta, orientations)

        # grid/ group
        grp = f.create_group("grid")
        grp.attrs["origin"] = np.asarray(grid_meta["origin"], dtype=np.float32)
        grp.attrs["shape"] = np.asarray(grid_meta["shape"], dtype=np.int64)
        grp.attrs["delta"] = config.xyz_delta

        nx, ny, nz = reachability_3d.shape
        chunks = (min(32, nx), min(32, ny), min(32, nz))
        grp.create_dataset(
            "reachability_index",
            data=reachability_3d.astype(np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "manipulability_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "isotropy_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "asada_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "asada_isotropy_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "gravity_margin_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        grp.create_dataset(
            "gravity_asada_index",
            data=np.zeros_like(reachability_3d, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            chunks=chunks,
        )
        # orientations/ group
        ori_grp = f.create_group("orientations")
        ds = ori_grp.create_dataset("samples", data=orientations.astype(np.float32))
        ds.attrs["method"] = "super_fibonacci"
        ds.attrs["quaternion_convention"] = "xyzw"



def init_hdf5_writer(
    path: str,
    reachability_shape: tuple,
    orientations: np.ndarray,
    config: ReachabilityConfig,
    grid_meta: dict,
) -> "h5py.File":
    """Create an HDF5 file for streaming voxel writes.

    Writes static data (orientations, metadata) immediately and pre-allocates
    the reachability_index, manipulability_index, and isotropy_index datasets
    so individual voxel results can be written incrementally without buffering
    all results in memory.

    Returns the open h5py.File handle; use as a context manager (``with f:``).
    """
    f = h5py.File(path, "w")

    _write_root_attrs(f, config, grid_meta, orientations)

    nx, ny, nz = reachability_shape
    grp = f.create_group("grid")
    grp.attrs["origin"] = np.asarray(grid_meta["origin"], dtype=np.float32)
    grp.attrs["shape"] = np.asarray(grid_meta["shape"], dtype=np.int64)
    grp.attrs["delta"] = config.xyz_delta

    grp.create_dataset(
        "reachability_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "manipulability_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "isotropy_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "asada_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "asada_isotropy_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "gravity_margin_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    grp.create_dataset(
        "gravity_asada_index",
        shape=reachability_shape,
        dtype=np.float32,
        fillvalue=0.0,
    )
    ori_grp = f.create_group("orientations")
    ds = ori_grp.create_dataset("samples", data=orientations.astype(np.float32))
    ds.attrs["method"] = "super_fibonacci"
    ds.attrs["quaternion_convention"] = "xyzw"

    return f


def stream_voxel_result(
    f: "h5py.File",
    flat_idx: int,
    grid_shape: tuple,
    reach_index: float,
    manip_index: float = 0.0,
    isotropy_index: float = 0.0,
    asada_index: float = 0.0,
    asada_isotropy_index: float = 0.0,
    gravity_margin_index: float = 0.0,
    gravity_asada_index: float = 0.0,
) -> None:
    """Write one voxel result into the pre-allocated HDF5 datasets."""
    ix, iy, iz = np.unravel_index(flat_idx, grid_shape)
    f["grid/reachability_index"][ix, iy, iz] = reach_index
    f["grid/manipulability_index"][ix, iy, iz] = manip_index
    f["grid/isotropy_index"][ix, iy, iz] = isotropy_index
    f["grid/asada_index"][ix, iy, iz] = asada_index
    f["grid/asada_isotropy_index"][ix, iy, iz] = asada_isotropy_index
    f["grid/gravity_margin_index"][ix, iy, iz] = gravity_margin_index
    f["grid/gravity_asada_index"][ix, iy, iz] = gravity_asada_index


def read_hdf5(path: str) -> dict:
    """Read a reachability HDF5 file and return its contents as a dict.

    Returns
    -------
    dict with keys:
        'reachability_index'    — (nx, ny, nz) float32
        'manipulability_index'  — (nx, ny, nz) float32
        'isotropy_index'        — (nx, ny, nz) float32
        'asada_index'           — (nx, ny, nz) float32
        'asada_isotropy_index'  — (nx, ny, nz) float32
        'voxel_centers'         — (nx, ny, nz, 3) float32
        'orientations'          — (N, 4) float32
        'attrs'                 — root metadata dict
        'grid_attrs'            — grid group metadata dict
    """
    result: dict = {}
    with h5py.File(path, "r") as f:
        result["attrs"] = dict(f.attrs)
        result["grid_attrs"] = dict(f["grid"].attrs)
        grid = f["grid"]
        result["reachability_index"] = grid["reachability_index"][:]
        result["manipulability_index"] = (
            grid["manipulability_index"][:]
            if "manipulability_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["isotropy_index"] = (
            grid["isotropy_index"][:]
            if "isotropy_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["asada_index"] = (
            grid["asada_index"][:]
            if "asada_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["asada_isotropy_index"] = (
            grid["asada_isotropy_index"][:]
            if "asada_isotropy_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["gravity_margin_index"] = (
            grid["gravity_margin_index"][:]
            if "gravity_margin_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["gravity_asada_index"] = (
            grid["gravity_asada_index"][:]
            if "gravity_asada_index" in grid
            else np.zeros_like(result["reachability_index"], dtype=np.float32)
        )
        result["orientations"] = f["orientations/samples"][:]

    origin = result["grid_attrs"]["origin"]   # [x_min, y_min, z_min]
    shape = result["grid_attrs"]["shape"]     # [nx, ny, nz]
    delta = float(result["grid_attrs"]["delta"])
    axes = [origin[i] + delta / 2 + np.arange(shape[i]) * delta for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    result["voxel_centers"] = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

    return result
