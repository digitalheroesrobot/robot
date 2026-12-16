import unittest

from paintability_gate import PaintabilityLimits, evaluate_candidate


def valid_metrics():
    return {
        "ik_success": True,
        "joint_solution_rad": [0.0] * 7,
        "tcp_position_error_m": 0.0005,
        "tcp_orientation_error_rad": 0.002,
        "minimum_normalized_joint_margin": 0.15,
        "jacobian_sigma_min": 0.02,
        "jacobian_condition": 50.0,
        "spray_axis_error_rad": 0.10,
        "standoff_error_m": 0.002,
        "collision_checked": True,
        "collision_free": True,
        "path_checked": True,
        "path_valid": True,
    }


class PaintabilityGateTests(unittest.TestCase):
    def test_all_required_checks_must_pass(self):
        decision = evaluate_candidate(valid_metrics())
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.failures, ())

    def test_missing_collision_or_path_evidence_fails_closed(self):
        metrics = valid_metrics()
        metrics.pop("collision_checked")
        metrics.pop("path_checked")
        decision = evaluate_candidate(metrics)
        self.assertFalse(decision.accepted)
        self.assertIn("collision_not_verified", decision.failures)
        self.assertIn("path_not_verified", decision.failures)

    def test_any_failed_metric_rejects_candidate(self):
        metrics = valid_metrics()
        metrics["tcp_position_error_m"] = 0.002
        metrics["minimum_normalized_joint_margin"] = 0.05
        metrics["collision_free"] = False
        decision = evaluate_candidate(metrics)
        self.assertFalse(decision.accepted)
        self.assertIn("tcp_position_error", decision.failures)
        self.assertIn("joint_limit_margin", decision.failures)
        self.assertIn("collision", decision.failures)

    def test_custom_limits_are_respected(self):
        limits = PaintabilityLimits(max_tcp_position_error_m=0.0001)
        decision = evaluate_candidate(valid_metrics(), limits)
        self.assertFalse(decision.accepted)
        self.assertIn("tcp_position_error", decision.failures)


if __name__ == "__main__":
    unittest.main()
