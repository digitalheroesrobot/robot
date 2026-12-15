"""Tests for the poses/ group written by init_hdf5_writer / stream_voxel_result / write_joint_angles."""
from __future__ import annotations

import math

import h5py
import numpy as np
import pytest

from reachability_map.config import ReachabilityConfig
from reachability_map.hdf5_io import init_hdf5_writer, stream_voxel_result, write_joint_angles, read_hdf5

# ── Shared fixtures ─────────────────────────────────────────────────────────

GRID_SHAPE = (2, 3, 2)          # 12 voxels total
N_ORI = 8
N_JOINTS = 7
K = 5                            # max_poses_per_voxel used in most tests


def _config(tmp_path, k=K) -> ReachabilityConfig:
    return ReachabilityConfig(
        urdf_path="robot.urdf",
        gripper_link="ee",
        output_path=str(tmp_path / "test.h5"),
        max_poses_per_voxel=k,
    )


def _grid_meta(n_joints=N_JOINTS) -> dict:
    return {
        "origin": [0.0, 0.0, 0.0],
        "shape": list(GRID_SHAPE),
        "delta": 0.1,
        "robot_name": "test",
        "n_joints": n_joints,
        "actual_quat_delta": 0.5,
    }


def _orientations() -> np.ndarray:
    rng = np.random.default_rng(0)
    q = rng.standard_normal((N_ORI, 4)).astype(np.float16)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ── Tests ────────────────────────────────────────────────────────────────────

def test_poses_group_created_with_correct_shapes(tmp_path):
    """init_hdf5_writer must create poses/ with the expected dataset shapes."""
    config = _config(tmp_path)
    orientations = _orientations()
    n_voxels = int(np.prod(GRID_SHAPE))
    n_ori_bytes = math.ceil(N_ORI / 8)

    with init_hdf5_writer(str(tmp_path / "test.h5"), GRID_SHAPE, orientations, config, _grid_meta()) as f:
        assert "poses" in f
        assert f["poses/success_mask"].shape == (n_voxels, n_ori_bytes)
        assert f["poses/joint_angles"].shape == (0, N_JOINTS)   # empty until write_joint_angles
        assert f["poses/joint_angles"].dtype == np.uint16       # float16 bits stored as uint16
        assert f["poses/voxel_offsets"].shape == (n_voxels + 1,)


def test_poses_group_not_created_when_k_is_zero(tmp_path):
    """Setting max_poses_per_voxel=0 disables the poses group entirely."""
    config = _config(tmp_path, k=0)
    orientations = _orientations()

    with init_hdf5_writer(str(tmp_path / "test.h5"), GRID_SHAPE, orientations, config, _grid_meta()) as f:
        assert "poses" not in f


def test_poses_group_not_created_when_n_joints_unknown(tmp_path):
    """If grid_meta has n_joints=0, poses group is skipped."""
    config = _config(tmp_path)
    orientations = _orientations()

    with init_hdf5_writer(str(tmp_path / "test.h5"), GRID_SHAPE, orientations, config, _grid_meta(n_joints=0)) as f:
        assert "poses" not in f


def test_stream_writes_success_mask(tmp_path):
    """stream_voxel_result writes the packed success mask for a voxel."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")

    mask_bits = np.array([1, 0, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    mask_row = np.packbits(mask_bits)

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        stream_voxel_result(f, 0, GRID_SHAPE, 3 / N_ORI, mask_row=mask_row)

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["poses/success_mask"][0], mask_row)
        # joint_angles still empty — write_joint_angles not called yet
        assert f["poses/joint_angles"].shape[0] == 0


def test_write_joint_angles_builds_csr(tmp_path):
    """write_joint_angles resizes joint_angles and fills voxel_offsets correctly."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))

    rng = np.random.default_rng(1)
    q0 = rng.standard_normal((3, N_JOINTS)).astype(np.float16)   # voxel 0: 3 poses
    q5 = rng.standard_normal((2, N_JOINTS)).astype(np.float16)   # voxel 5: 2 poses
    # All other voxels: 0 poses

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        write_joint_angles(f, {0: q0, 5: q5}, n_voxels)

    with h5py.File(path, "r") as f:
        ja = f["poses/joint_angles"][:].view(np.float16)   # stored as uint16, interpret as float16
        vo = f["poses/voxel_offsets"][:]

        assert ja.shape == (5, N_JOINTS)      # 3 + 2 total stored poses
        assert list(vo[:3]) == [0, 3, 3]      # voxel 0: rows 0-2; voxel 1: empty
        assert vo[5] == 3 and vo[6] == 5      # voxel 5: rows 3-4
        assert vo[-1] == 5                    # total poses

        np.testing.assert_array_almost_equal(ja[0:3], q0, decimal=2)
        np.testing.assert_array_almost_equal(ja[3:5], q5, decimal=2)


def test_write_joint_angles_all_empty(tmp_path):
    """write_joint_angles with no poses leaves joint_angles empty and offsets all-zero."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        write_joint_angles(f, {}, n_voxels)

    with h5py.File(path, "r") as f:
        assert f["poses/joint_angles"].shape == (0, N_JOINTS)
        assert np.all(f["poses/voxel_offsets"][:] == 0)


def test_voxel_offsets_are_monotone(tmp_path):
    """voxel_offsets must be non-decreasing (CSR invariant)."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))

    rng = np.random.default_rng(2)
    poses = {i: rng.standard_normal((i % 4, N_JOINTS)).astype(np.float16)
             for i in range(n_voxels) if i % 4 != 0}

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        write_joint_angles(f, poses, n_voxels)

    with h5py.File(path, "r") as f:
        vo = f["poses/voxel_offsets"][:]
        assert np.all(np.diff(vo) >= 0), "voxel_offsets must be non-decreasing"


def test_read_hdf5_exposes_poses(tmp_path):
    """read_hdf5 must return joint_angles, voxel_offsets, and success_mask."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))

    rng = np.random.default_rng(3)
    q2 = rng.standard_normal((4, N_JOINTS)).astype(np.float16)

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        stream_voxel_result(f, 2, GRID_SHAPE, 0.5,
                            mask_row=np.packbits([1, 1, 1, 1, 0, 0, 0, 0]))
        write_joint_angles(f, {2: q2}, n_voxels)

    result = read_hdf5(path)
    assert "joint_angles" in result
    assert "voxel_offsets" in result
    assert "success_mask" in result
    assert result["joint_angles"].shape == (4, N_JOINTS)
    assert result["voxel_offsets"].shape == (n_voxels + 1,)
    assert result["voxel_offsets"][2] == 0
    assert result["voxel_offsets"][3] == 4


def test_read_hdf5_no_poses_keys_when_group_absent(tmp_path):
    """Files without a poses group must not have pose keys in the result dict."""
    config = _config(tmp_path, k=0)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        pass

    result = read_hdf5(path)
    assert "joint_angles" not in result
    assert "voxel_offsets" not in result
    assert "success_mask" not in result


def test_root_attrs_include_pose_metadata(tmp_path):
    """max_poses_per_voxel and pose_sampling must be written as root attributes."""
    config = _config(tmp_path)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")

    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        pass

    with h5py.File(path, "r") as f:
        assert int(f.attrs["max_poses_per_voxel"]) == K
        assert f.attrs["pose_sampling"] == "farthest_point_joint_space"


def test_write_joint_angles_noop_when_poses_group_absent(tmp_path):
    """write_joint_angles must silently do nothing if poses group was not created."""
    config = _config(tmp_path, k=0)
    orientations = _orientations()
    path = str(tmp_path / "test.h5")
    n_voxels = int(np.prod(GRID_SHAPE))

    rng = np.random.default_rng(4)
    with init_hdf5_writer(path, GRID_SHAPE, orientations, config, _grid_meta()) as f:
        write_joint_angles(f, {0: rng.standard_normal((3, N_JOINTS)).astype(np.float16)}, n_voxels)
        assert "poses" not in f   # still absent
