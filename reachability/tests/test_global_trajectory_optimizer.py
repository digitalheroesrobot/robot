import math
import unittest

from reachability.trajectory_global_optimizer import (
    IKCandidate,
    NoContinuousPathError,
    optimize_candidate_layers,
)


def candidate(index, positions, correction=0.0):
    return IKCandidate(
        index,
        tuple(positions),
        correction_m=correction,
    )


class GlobalTrajectoryOptimizerTests(unittest.TestCase):
    def test_global_path_avoids_greedy_dead_end(self):
        layers = [
            [candidate(0, [0.0]), candidate(0, [1.0])],
            [candidate(1, [0.9]), candidate(1, [1.1])],
            [candidate(2, [2.0]), candidate(2, [1.2])],
        ]
        result = optimize_candidate_layers(
            layers,
            max_joint_step_rad=0.35,
            minimum_dt=0.1,
        )[0]
        self.assertEqual(
            [item.joint_positions[0] for item in result.candidates],
            [1.0, 1.1, 1.2],
        )

    def test_hard_joint_step_limit_rejects_disconnected_path(self):
        with self.assertRaises(NoContinuousPathError):
            optimize_candidate_layers(
                [[candidate(0, [0.0])], [candidate(1, [0.6])]],
                max_joint_step_rad=math.radians(30.0),
            )

    def test_velocity_limit_is_hard_constraint(self):
        with self.assertRaises(NoContinuousPathError):
            optimize_candidate_layers(
                [[candidate(0, [0.0])], [candidate(1, [0.2])]],
                waypoint_times=[0.0, 0.1],
                max_joint_step_rad=1.0,
                velocity_limits=[1.0],
            )

    def test_acceleration_limit_uses_three_waypoint_state(self):
        layers = [
            [candidate(0, [0.0])],
            [candidate(1, [0.1])],
            [candidate(2, [0.5])],
        ]
        with self.assertRaises(NoContinuousPathError):
            optimize_candidate_layers(
                layers,
                waypoint_times=[0.0, 0.1, 0.2],
                max_joint_step_rad=1.0,
                acceleration_limits=[5.0],
                minimum_dt=0.01,
            )

    def test_tcp_correction_cost_prefers_smaller_correction(self):
        layers = [[
            candidate(0, [0.0], 0.008),
            candidate(0, [0.01], 0.001),
        ]]
        result = optimize_candidate_layers(
            layers,
            max_joint_step_rad=1.0,
        )[0]
        self.assertAlmostEqual(result.candidates[0].correction_m, 0.001)

    def test_returns_multiple_ranked_paths_for_plan_retry(self):
        layers = [
            [candidate(0, [0.0]), candidate(0, [0.05])],
            [candidate(1, [0.1]), candidate(1, [0.15])],
        ]
        results = optimize_candidate_layers(
            layers,
            max_joint_step_rad=0.3,
            max_results=3,
        )
        self.assertGreaterEqual(len(results), 2)
        self.assertLessEqual(results[0].total_cost, results[1].total_cost)

    def test_second_order_dp_supports_uneven_candidate_layer_sizes(self):
        layers = [
            [candidate(0, [0.0]), candidate(0, [1.0])],
            [candidate(1, [0.1])],
            [candidate(2, [0.2]), candidate(2, [1.1])],
        ]
        result = optimize_candidate_layers(
            layers,
            max_joint_step_rad=0.2,
            minimum_dt=0.1,
        )[0]
        self.assertEqual(
            [item.joint_positions[0] for item in result.candidates],
            [0.0, 0.1, 0.2],
        )


if __name__ == "__main__":
    unittest.main()
