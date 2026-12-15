from __future__ import annotations

import numpy as np

from reachability_map.config import ReachabilityConfig
from reachability_map.compute.manipulability import aggregate_kinematic_metrics
from reachability_map.hdf5_io import read_hdf5
from reachability_map.reachability import run_gpu


class _FakeSolver:
    def __init__(self, success_mask: np.ndarray, joint_solutions: np.ndarray) -> None:
        self._success_mask = success_mask
        self._joint_solutions = joint_solutions

    def solve_batch(self, xyz, orientations, return_solutions: bool = False):
        assert len(xyz) == len(self._success_mask)
        if return_solutions:
            return self._success_mask.copy(), self._joint_solutions.copy()
        return self._success_mask.copy()


class _FakeETS:
    def jacob0(self, q: np.ndarray) -> np.ndarray:
        return np.diag(np.asarray(q, dtype=np.float64))


def test_aggregate_kinematic_metrics_uses_low_percentile_isotropy():
    manip_index, isotropy_index = aggregate_kinematic_metrics(
        _FakeETS(),
        np.array(
            [
                [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        ),
        isotropy_percentile=10.0,
    )

    assert manip_index == 2.5
    assert isotropy_index == np.percentile(np.array([0.5, 1.0 / 3.0]), 10.0)


def test_run_gpu_populates_manipulability_index(tmp_path):
    centers_flat = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    grid_shape = (2, 1, 1)
    orientations = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    config = ReachabilityConfig(
        urdf_path="assets/panda.urdf",
        gripper_link="panda_link8",
        output_path=str(tmp_path / "gpu_manip.h5"),
        use_gpu=True,
        quiet=True,
        gpu_batch_size=4,
        isotropy_percentile=10.0,
    )
    grid_meta = {
        "origin": [0.0, 0.0, 0.0],
        "shape": list(grid_shape),
        "delta": 0.1,
        "robot_name": "fake",
        "n_joints": 6,
        "actual_quat_delta": 0.7,
    }
    success_mask = np.array([True, False, True, True], dtype=bool)
    joint_solutions = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    run_gpu(
        config,
        centers_flat,
        grid_shape,
        orientations,
        grid_meta,
        ets=_FakeETS(),
        gpu_solver=_FakeSolver(success_mask, joint_solutions),
    )

    data = read_hdf5(config.output_path)
    reachability = data["reachability_index"]
    manipulability = data["manipulability_index"]
    isotropy = data["isotropy_index"]

    assert reachability[0, 0, 0] == 0.5
    assert reachability[1, 0, 0] == 1.0
    assert manipulability[0, 0, 0] == 1.0
    assert manipulability[1, 0, 0] == 2.5
    assert isotropy[0, 0, 0] == 1.0
    assert np.isclose(
        isotropy[1, 0, 0],
        np.percentile(np.array([0.5, 1.0 / 3.0]), 10.0),
    )
