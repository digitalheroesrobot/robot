import math

import pytest

from reachability.trajectory_global_optimizer import (
    IKCandidate,
    NoContinuousPathError,
    optimize_candidate_layers,
)


def c(index, q, correction=0.0):
    return IKCandidate(index, tuple(q), correction_m=correction)


def test_global_path_avoids_greedy_dead_end():
    layers = [
        [c(0, [0.0]), c(0, [1.0])],
        [c(1, [0.9]), c(1, [1.1])],
        [c(2, [2.0]), c(2, [1.2])],
    ]
    result = optimize_candidate_layers(
        layers, max_joint_step_rad=0.35, minimum_dt=0.1
    )[0]
    assert [item.joint_positions[0] for item in result.candidates] == [1.0, 1.1, 1.2]


def test_hard_joint_step_limit_rejects_disconnected_path():
    with pytest.raises(NoContinuousPathError):
        optimize_candidate_layers(
            [[c(0, [0.0])], [c(1, [0.6])]],
            max_joint_step_rad=math.radians(30.0),
        )


def test_velocity_limit_is_hard_constraint():
    with pytest.raises(NoContinuousPathError):
        optimize_candidate_layers(
            [[c(0, [0.0])], [c(1, [0.2])]],
            waypoint_times=[0.0, 0.1],
            max_joint_step_rad=1.0,
            velocity_limits=[1.0],
        )


def test_acceleration_limit_uses_three_waypoint_state():
    layers = [
        [c(0, [0.0])],
        [c(1, [0.1])],
        [c(2, [0.5])],
    ]
    with pytest.raises(NoContinuousPathError):
        optimize_candidate_layers(
            layers,
            waypoint_times=[0.0, 0.1, 0.2],
            max_joint_step_rad=1.0,
            acceleration_limits=[5.0],
            minimum_dt=0.01,
        )


def test_tcp_correction_cost_prefers_smaller_correction():
    layers = [[c(0, [0.0], 0.008), c(0, [0.01], 0.001)]]
    result = optimize_candidate_layers(
        layers, max_joint_step_rad=1.0
    )[0]
    assert result.candidates[0].correction_m == pytest.approx(0.001)


def test_returns_multiple_ranked_paths_for_plan_retry():
    layers = [
        [c(0, [0.0]), c(0, [0.05])],
        [c(1, [0.1]), c(1, [0.15])],
    ]
    results = optimize_candidate_layers(
        layers, max_joint_step_rad=0.3, max_results=3
    )
    assert len(results) >= 2
    assert results[0].total_cost <= results[1].total_cost


def test_second_order_dp_supports_different_candidate_counts_per_layer():
    layers = [
        [c(0, [0.0]), c(0, [1.0])],
        [c(1, [0.1])],
        [c(2, [0.2]), c(2, [1.1])],
    ]
    result = optimize_candidate_layers(
        layers, max_joint_step_rad=0.2, minimum_dt=0.1
    )[0]
    assert [item.joint_positions[0] for item in result.candidates] == [
        0.0, 0.1, 0.2
    ]
