import math
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory


def _cell_config():
    package_share = Path(get_package_share_directory("openarmx_description"))
    config_path = package_share / "config" / "three_robot_cell.yaml"
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def test_world_frame_and_conveyor_axis_are_fixed():
    config = _cell_config()
    assert config["world_frame"] == "world"
    assert config["conveyor"]["travel_axis"] == "world_x"
    assert config["conveyor"]["maximum_speed"] == 0.03


def test_conveyor_speed_is_within_stage_five_limit():
    config = _cell_config()
    speed = float(config["conveyor"]["speed"])
    assert 0.0 <= speed <= 0.03


def test_wall_is_offset_from_product_travel_line_and_has_configurable_thickness():
    config = _cell_config()
    wall = config["wall"]
    assert wall["origin"] == {"x": 0.0, "y": 0.775, "z": 0.0}
    assert math.isclose(wall["origin"]["y"] - wall["thickness"] / 2.0, 0.75)
    assert math.isclose(config["robots"]["robot1"]["y"] + 0.095, 0.75)
    assert config["product"]["initial_pose"]["x"] == 0.0
    assert config["product"]["initial_pose"]["y"] == 0.0
    assert config["conveyor"]["center"]["y"] == 0.0
    assert wall["size"]["x"] == 5.1
    assert wall["size"]["z"] == 2.2
    assert math.isfinite(float(wall["thickness"]))
    assert float(wall["thickness"]) > 0.0
    assert set(wall["color"]) == {"r", "g", "b", "a"}
    assert all(0.0 <= float(value) <= 1.0 for value in wall["color"].values())


def test_all_robot_placements_are_configurable_six_dof_poses():
    config = _cell_config()
    assert set(config["robots"]) == {"robot1", "robot2", "robot3"}
    for pose in config["robots"].values():
        assert set(pose) == {"x", "y", "z", "roll", "pitch", "yaw"}
        assert all(math.isfinite(float(value)) for value in pose.values())


def test_product_and_conveyor_geometry_are_single_world_definitions():
    config = _cell_config()
    assert set(config["product"]["initial_pose"]) == {
        "x", "y", "z", "roll", "pitch", "yaw"
    }
    assert set(config["product"]["size"]) == {"x", "y", "z"}
    assert set(config["conveyor"]["center"]) == {"x", "y", "z"}
