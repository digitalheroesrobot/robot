import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.conveyor_trajectory import (
    generate_x_positions,
    refine_coverage_boundaries,
    select_covering_positions,
    shift_robot_targets_for_world_x,
)


class ConveyorTrajectoryTests(unittest.TestCase):
    def test_scan_starts_at_selected_x_and_alternates_directions(self):
        values = generate_x_positions(0.59, 0.57, 0.61, 0.005)
        self.assertEqual(
            values,
            [
                {"x_world_m": 0.59, "direction": 0},
                {"x_world_m": 0.595, "direction": 1},
                {"x_world_m": 0.585, "direction": -1},
                {"x_world_m": 0.6, "direction": 1},
                {"x_world_m": 0.58, "direction": -1},
                {"x_world_m": 0.605, "direction": 1},
                {"x_world_m": 0.575, "direction": -1},
                {"x_world_m": 0.61, "direction": 1},
                {"x_world_m": 0.57, "direction": -1},
            ],
        )
        self.assertEqual(values[0]["x_world_m"], 0.59)

    def test_scan_always_includes_exact_physical_endpoints(self):
        values = generate_x_positions(0.583, 0.57, 0.61, 0.005)
        positions = {item["x_world_m"] for item in values}
        self.assertIn(0.57, positions)
        self.assertIn(0.61, positions)
        self.assertEqual(values[0], {"x_world_m": 0.583, "direction": 0})

    def test_refines_intervals_when_coverage_changes(self):
        coarse = [0.0, 0.005, 0.010]
        coverage = {0.0: {0}, 0.005: {0, 1}, 0.010: {1}}
        refined = refine_coverage_boundaries(coarse, coverage, 0.001)
        self.assertIn(0.001, refined)
        self.assertIn(0.009, refined)
        self.assertEqual(len(refined), 11)

    def test_selected_segments_cover_every_original_point(self):
        groups = [1, 1, 1, 2, 2, 2]
        coverage = {
            0.58: {0, 1, 3},
            0.60: {1, 2, 4, 5},
        }
        selected, segments = select_covering_positions(groups, coverage, 0.59)
        self.assertEqual(selected, [0.58, 0.60])
        covered = {index for segment in segments for index in segment.indices}
        self.assertEqual(covered, set(range(6)))
        self.assertTrue(all(segment.start_index <= segment.end_index for segment in segments))

    def test_world_x_delta_is_transformed_into_robot_base(self):
        positions = np.array([[1.0, 2.0, 3.0]])
        yaw = np.deg2rad(90.0)
        rotation = np.array([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        shifted = shift_robot_targets_for_world_x(positions, 0.1, rotation)
        np.testing.assert_allclose(shifted, [[1.0, 1.9, 3.0]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
