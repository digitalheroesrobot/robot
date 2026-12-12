import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "three_robot_joint_state_aggregator.py"
)
SPEC = importlib.util.spec_from_file_location("three_robot_joint_state_aggregator", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
merge_joint_states = MODULE.merge_joint_states


def _joint_state(names, positions, stamp):
    return SimpleNamespace(
        name=names,
        position=positions,
        velocity=[],
        effort=[],
        header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp, nanosec=0)),
    )


def test_merge_preserves_each_robot_joint_names_and_positions():
    messages = {
        "robot1": _joint_state(["openarmx_robot1_left_joint1"], [0.1], 10),
        "robot2": _joint_state(["openarmx_robot2_left_joint1"], [0.2], 11),
        "robot3": _joint_state(["openarmx_robot3_left_joint1"], [0.3], 9),
    }
    merged = merge_joint_states(messages)
    assert merged.name == [
        "openarmx_robot1_left_joint1",
        "openarmx_robot2_left_joint1",
        "openarmx_robot3_left_joint1",
    ]
    assert list(merged.position) == [0.1, 0.2, 0.3]
    assert merged.header.stamp.sec == 11


def test_merge_rejects_missing_robot():
    with pytest.raises(ValueError, match="robot1, robot2, and robot3"):
        merge_joint_states({
            "robot1": _joint_state(["a"], [0.0], 1),
            "robot2": _joint_state(["b"], [0.0], 1),
        })


def test_merge_rejects_duplicate_joint_names():
    message = _joint_state(["same_joint"], [0.0], 1)
    with pytest.raises(ValueError, match="Duplicate joint names"):
        merge_joint_states({
            "robot1": message,
            "robot2": message,
            "robot3": _joint_state(["third_joint"], [0.0], 1),
        })


def test_merge_rejects_mismatched_joint_arrays():
    with pytest.raises(ValueError, match="names and positions"):
        merge_joint_states({
            "robot1": _joint_state(["a"], [], 1),
            "robot2": _joint_state(["b"], [0.0], 1),
            "robot3": _joint_state(["c"], [0.0], 1),
        })
