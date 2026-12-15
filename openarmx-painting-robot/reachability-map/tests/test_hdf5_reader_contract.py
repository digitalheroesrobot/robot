"""
Contract tests for Phase 2A: verify that the HDF5 schema produced by the Python
backend matches exactly what js/src/web/lib/hdf5Reader.ts expects.

Specifically tests:
  - poses/joint_angles  dtype=float32  shape=(M, n_joints)
  - poses/voxel_offsets dtype=int32    shape=(n_voxels+1,)
  - poses/success_mask  dtype=uint8    shape=(n_voxels, ceil(n_ori/8))
  - root attrs: n_joints (int), max_poses_per_voxel (int)
  - CSR lookup correctness: voxel_offsets[i:i+1] slices joint_angles for voxel i
  - Files without poses group have no poses datasets
"""
from __future__ import annotations

import math

import h5py
import numpy as np
import pytest

from reachability_map.config import ReachabilityConfig
from reachability_map.hdf5_io import (
    init_hdf5_writer,
    stream_voxel_result,
    write_joint_angles,
    read_hdf5,
)

GRID_SHAPE = (3, 3, 3)   # 27 voxels
N_ORI = 16
N_JOINTS = 7
K = 5


def _config(tmp_path, k=K) -> ReachabilityConfig:
    return ReachabilityConfig(
        urdf_path="robot.urdf",
        gripper_link="ee",
        output_path=str(tmp_path / "test.h5"),
        max_poses_per_voxel=k,
    )


def _grid_meta(n_joints=N_JOINTS) -> dict:
    return {
        "origin": [-0.5, -0.5, 0.0],
        "shape": list(GRID_SHAPE),
        "delta": 0.1,
        "robot_name": "test_robot",
        "n_joints": n_joints,
        "actual_quat_delta": 0.5,
    }


def _orientations() -> np.ndarray:
    rng = np.random.default_rng(0)
    q = rng.standard_normal((N_ORI, 4)).astype(np.float32)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ── dtype / shape contracts ──────────────────────────────────────────────────

def test_joint_angles_stored_as_uint16(tmp_path):
    """joint_angles must be stored as uint16 (float16 bits reinterpreted).
    h5wasm cannot read the float16 HDF5 type tag, but can read uint16 → Uint16Array."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, {}, int(np.prod(GRID_SHAPE)))

    with h5py.File(path, "r") as f:
        assert f["poses/joint_angles"].dtype == np.uint16
        assert f["poses/joint_angles"].attrs.get("dtype_hint") == "float16"


def test_voxel_offsets_dtype_is_int32(tmp_path):
    """hdf5Reader.ts casts voxel_offsets to Int32Array — must be stored as int32."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, {}, int(np.prod(GRID_SHAPE)))

    with h5py.File(path, "r") as f:
        assert f["poses/voxel_offsets"].dtype == np.int32


def test_success_mask_dtype_is_uint8(tmp_path):
    """hdf5Reader.ts casts success_mask to Uint8Array — must be stored as uint8."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert f["poses/success_mask"].dtype == np.uint8


def test_joint_angles_shape(tmp_path):
    """joint_angles must be 2D: (M, n_joints) where M = total stored poses across all voxels."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    rng = np.random.default_rng(1)
    poses = {
        0: rng.standard_normal((3, N_JOINTS)).astype(np.float16),
        7: rng.standard_normal((2, N_JOINTS)).astype(np.float16),
    }
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, poses, n_voxels)

    with h5py.File(path, "r") as f:
        assert f["poses/joint_angles"].ndim == 2
        assert f["poses/joint_angles"].shape == (5, N_JOINTS)  # 3+2


def test_voxel_offsets_length(tmp_path):
    """voxel_offsets must have length n_voxels+1 (CSR row-pointer convention)."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, {}, n_voxels)

    with h5py.File(path, "r") as f:
        assert len(f["poses/voxel_offsets"]) == n_voxels + 1


def test_success_mask_shape(tmp_path):
    """success_mask must be (n_voxels, ceil(n_ori/8))."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    n_ori_bytes = math.ceil(N_ORI / 8)

    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert f["poses/success_mask"].shape == (n_voxels, n_ori_bytes)


# ── root attrs ───────────────────────────────────────────────────────────────

def test_root_attr_n_joints(tmp_path):
    """hdf5Reader.ts reads n_joints from root attrs — must be present and correct."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert int(f.attrs["n_joints"]) == N_JOINTS


def test_root_attr_max_poses_per_voxel(tmp_path):
    """hdf5Reader.ts reads max_poses_per_voxel from root attrs — must equal config value."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path, k=10), _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert int(f.attrs["max_poses_per_voxel"]) == 10


# ── CSR lookup correctness ───────────────────────────────────────────────────

def test_csr_lookup_returns_correct_poses(tmp_path):
    """getVoxelPoses(i) = joint_angles[voxel_offsets[i]:voxel_offsets[i+1]]."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    rng = np.random.default_rng(42)

    q3 = rng.standard_normal((4, N_JOINTS)).astype(np.float16)
    q10 = rng.standard_normal((2, N_JOINTS)).astype(np.float16)

    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, {3: q3, 10: q10}, n_voxels)

    with h5py.File(path, "r") as f:
        ja = f["poses/joint_angles"][:].view(np.float16)   # stored as uint16
        vo = f["poses/voxel_offsets"][:]

        # Voxel 3: rows 0–3
        np.testing.assert_array_almost_equal(ja[vo[3]:vo[4]], q3)
        # Voxel 10: rows 4–5
        np.testing.assert_array_almost_equal(ja[vo[10]:vo[11]], q10)
        # Empty voxels have zero-length slices
        assert vo[0] == vo[1]   # voxel 0 empty
        assert vo[5] == vo[6]   # voxel 5 empty


def test_csr_offsets_are_monotone_nondecreasing(tmp_path):
    """CSR invariant: voxel_offsets must be non-decreasing."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    rng = np.random.default_rng(7)
    poses = {i: rng.standard_normal((i % 3 + 1, N_JOINTS)).astype(np.float16)
             for i in range(0, n_voxels, 3)}

    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, poses, n_voxels)

    with h5py.File(path, "r") as f:
        vo = f["poses/voxel_offsets"][:]
        assert np.all(np.diff(vo) >= 0), "voxel_offsets must be non-decreasing"


def test_csr_last_offset_equals_total_rows(tmp_path):
    """voxel_offsets[-1] must equal the total number of stored joint configs."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    rng = np.random.default_rng(5)
    poses = {
        1: rng.standard_normal((3, N_JOINTS)).astype(np.float16),
        4: rng.standard_normal((5, N_JOINTS)).astype(np.float16),
    }

    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, poses, n_voxels)

    with h5py.File(path, "r") as f:
        total_rows = f["poses/joint_angles"].shape[0]
        last_offset = int(f["poses/voxel_offsets"][-1])
        assert last_offset == total_rows


# ── absence of poses group ────────────────────────────────────────────────────

def test_no_poses_group_when_k_zero(tmp_path):
    """hdf5Reader.ts checks for the poses group by checking f.get('poses') — must be absent."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path, k=0), _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert "poses" not in f


def test_no_poses_group_when_n_joints_zero(tmp_path):
    """Robots with unknown joint count must not produce a poses group."""
    path = str(tmp_path / "test.h5")
    with init_hdf5_writer(
        path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta(n_joints=0)
    ) as f:
        pass

    with h5py.File(path, "r") as f:
        assert "poses" not in f


# ── read_hdf5 round-trip ─────────────────────────────────────────────────────

def test_read_hdf5_joint_angles_is_float16(tmp_path):
    """read_hdf5 must return joint_angles as float16 (reinterpreted from uint16 storage)."""
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))
    rng = np.random.default_rng(9)

    with init_hdf5_writer(path, GRID_SHAPE, _orientations(), _config(tmp_path), _grid_meta()) as f:
        write_joint_angles(f, {0: rng.standard_normal((2, N_JOINTS)).astype(np.float16)}, n_voxels)

    result = read_hdf5(path)
    assert result["joint_angles"].dtype == np.float16
