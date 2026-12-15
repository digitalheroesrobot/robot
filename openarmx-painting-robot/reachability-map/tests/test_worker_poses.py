"""Tests for farthest_point_sample and the pose output of compute_voxel_reachability."""
from __future__ import annotations

import math

import numpy as np
import pytest

from reachability_map.compute.worker import farthest_point_sample
import reachability_map.compute.worker as worker_mod


# ── farthest_point_sample ────────────────────────────────────────────────────

def test_fps_returns_all_when_m_le_k():
    qs = np.array([[0, 0], [1, 0], [2, 0]], dtype=np.float32)
    result = farthest_point_sample(qs, k=5)
    assert result is qs  # no copy when m <= k


def test_fps_returns_k_rows():
    rng = np.random.default_rng(0)
    qs = rng.standard_normal((20, 7)).astype(np.float32)
    result = farthest_point_sample(qs, k=5)
    assert result.shape == (5, 7)


def test_fps_empty_input():
    qs = np.empty((0, 7), dtype=np.float32)
    result = farthest_point_sample(qs, k=5)
    assert result.shape[0] == 0


def test_fps_k_zero():
    qs = np.ones((10, 7), dtype=np.float32)
    result = farthest_point_sample(qs, k=0)
    assert result.shape[0] == 0


def test_fps_single_row():
    qs = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    result = farthest_point_sample(qs, k=3)
    assert result is qs


def test_fps_selects_diverse_points():
    """Farthest-point should pick the two extremes of a line, not two close points."""
    # 10 points on [0..9] — farthest-point with k=2 should pick 0 and 9
    qs = np.arange(10, dtype=np.float32).reshape(10, 1)
    result = farthest_point_sample(qs, k=2)
    values = sorted(result[:, 0].tolist())
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(9.0)


def test_fps_output_is_subset_of_input():
    rng = np.random.default_rng(1)
    qs = rng.standard_normal((30, 7)).astype(np.float32)
    result = farthest_point_sample(qs, k=8)
    # Every returned row must appear in the input
    for row in result:
        assert any(np.allclose(row, qs[j]) for j in range(len(qs)))


# ── compute_voxel_reachability pose output ───────────────────────────────────

class _AlwaysSucceedSolver:
    """Stub IK solver: always succeeds, returns a fixed joint config."""
    def __init__(self, n_joints=7):
        self._n_joints = n_joints

    def solve(self, ets, T):
        q = np.linspace(0.1, 0.7, self._n_joints, dtype=np.float64)
        return True, q


class _AlwaysFailSolver:
    def solve(self, ets, T):
        return False, None


def _setup_worker_globals(monkeypatch, solver, n_ori=8, n_joints=7, k=5):
    """Patch module-level globals so compute_voxel_reachability can run without a real robot."""
    rng = np.random.default_rng(42)
    orientations = rng.standard_normal((n_ori, 4)).astype(np.float32)
    orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)

    monkeypatch.setattr(worker_mod, "_orientations", orientations)
    monkeypatch.setattr(worker_mod, "_solver", solver)
    monkeypatch.setattr(worker_mod, "_ets", object())   # opaque; only passed through
    monkeypatch.setattr(worker_mod, "_max_poses_per_voxel", k)
    monkeypatch.setattr(worker_mod, "_asada_available", False)
    monkeypatch.setattr(worker_mod, "_gravity_available", False)
    monkeypatch.setattr(worker_mod, "jacobian_quality_metrics", lambda ets, q: (1.0, 0.5))
    return n_ori, n_joints


def test_result_contains_mask_row_and_joint_angles(monkeypatch):
    n_ori, n_joints = _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver(n_joints=7))
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    assert "mask_row" in result
    assert "joint_angles" in result


def test_mask_row_is_packed_uint8(monkeypatch):
    n_ori, _ = _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver())
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    mask = result["mask_row"]
    assert mask.dtype == np.uint8
    assert mask.shape == (math.ceil(n_ori / 8),)


def test_all_orientations_succeed_mask_is_all_ones(monkeypatch):
    n_ori, _ = _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver(), n_ori=8)
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    unpacked = np.unpackbits(result["mask_row"])[:n_ori]
    assert np.all(unpacked == 1)


def test_no_success_gives_none_joint_angles(monkeypatch):
    _setup_worker_globals(monkeypatch, _AlwaysFailSolver())
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    assert result["joint_angles"] is None
    assert result["reach_index"] == pytest.approx(0.0)


def test_no_success_mask_is_all_zeros(monkeypatch):
    n_ori, _ = _setup_worker_globals(monkeypatch, _AlwaysFailSolver(), n_ori=8)
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    unpacked = np.unpackbits(result["mask_row"])[:n_ori]
    assert np.all(unpacked == 0)


def test_joint_angles_capped_at_max_poses(monkeypatch):
    k = 3
    n_ori = 10
    _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver(), n_ori=n_ori, k=k)
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    assert result["joint_angles"] is not None
    assert len(result["joint_angles"]) <= k


def test_joint_angles_dtype_is_float16(monkeypatch):
    _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver())
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    assert result["joint_angles"].dtype == np.float16


def test_pose_storage_disabled_when_k_zero(monkeypatch):
    _setup_worker_globals(monkeypatch, _AlwaysSucceedSolver(), k=0)
    result = worker_mod.compute_voxel_reachability((0, (0.4, 0.0, 0.4)))

    assert result["joint_angles"] is None
