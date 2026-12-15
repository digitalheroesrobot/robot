"""
Tests for Phase 2D pose playback logic (manual prev/next stepping).

Mirrors the state in App.tsx:
  - activePoses + poseIndex in state
  - activeJointAngles derived as activePoses[poseIndex]
  - handleVoxelClick resets to index 0
  - handlePosePrev / handlePoseNext step with wrap-around
  - data change resets everything
"""
from __future__ import annotations

import numpy as np


class PoseCycler:
    """State machine equivalent to the pose playback state in App.tsx."""

    def __init__(self):
        self.active_poses: list[np.ndarray] = []
        self._idx: int = 0

    @property
    def pose_index(self) -> int:
        return self._idx

    @property
    def active_joint_angles(self) -> np.ndarray | None:
        if not self.active_poses:
            return None
        return np.array(self.active_poses[self._idx])

    def on_voxel_click(self, poses: list[np.ndarray]) -> None:
        self.active_poses = poses
        self._idx = 0

    def prev(self) -> None:
        if not self.active_poses:
            return
        self._idx = (self._idx - 1 + len(self.active_poses)) % len(self.active_poses)

    def next(self) -> None:
        if not self.active_poses:
            return
        self._idx = (self._idx + 1) % len(self.active_poses)

    def on_data_change(self) -> None:
        self.active_poses = []
        self._idx = 0


def _poses(n: int, n_joints: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(n)
    return [rng.standard_normal(n_joints).astype(np.float32) for _ in range(n)]


def test_initial_state():
    c = PoseCycler()
    assert c.active_joint_angles is None
    assert c.active_poses == []


def test_click_shows_first_pose():
    c = PoseCycler()
    poses = _poses(5)
    c.on_voxel_click(poses)
    assert c.pose_index == 0
    np.testing.assert_array_equal(c.active_joint_angles, poses[0])


def test_next_advances():
    c = PoseCycler()
    poses = _poses(5)
    c.on_voxel_click(poses)
    c.next()
    np.testing.assert_array_equal(c.active_joint_angles, poses[1])
    c.next()
    np.testing.assert_array_equal(c.active_joint_angles, poses[2])


def test_prev_goes_back():
    c = PoseCycler()
    poses = _poses(5)
    c.on_voxel_click(poses)
    c.next(); c.next()       # idx=2
    c.prev()
    np.testing.assert_array_equal(c.active_joint_angles, poses[1])


def test_next_wraps_around():
    c = PoseCycler()
    poses = _poses(3)
    c.on_voxel_click(poses)
    c.next(); c.next(); c.next()   # 0→1→2→0
    assert c.pose_index == 0


def test_prev_wraps_around():
    c = PoseCycler()
    poses = _poses(3)
    c.on_voxel_click(poses)
    c.prev()                       # 0→2
    assert c.pose_index == 2


def test_single_pose_next_stays():
    c = PoseCycler()
    poses = _poses(1)
    c.on_voxel_click(poses)
    c.next()
    assert c.pose_index == 0


def test_single_pose_prev_stays():
    c = PoseCycler()
    poses = _poses(1)
    c.on_voxel_click(poses)
    c.prev()
    assert c.pose_index == 0


def test_empty_poses_no_crash():
    c = PoseCycler()
    c.on_voxel_click([])
    c.next()
    c.prev()
    assert c.active_joint_angles is None


def test_new_click_resets_index():
    c = PoseCycler()
    c.on_voxel_click(_poses(5))
    c.next(); c.next()       # idx=2
    c.on_voxel_click(_poses(5))
    assert c.pose_index == 0


def test_data_change_resets():
    c = PoseCycler()
    c.on_voxel_click(_poses(5))
    c.next()
    c.on_data_change()
    assert c.active_poses == []
    assert c.active_joint_angles is None
