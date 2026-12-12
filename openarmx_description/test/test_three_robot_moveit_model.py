from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROBOT_NAMES = ("robot1", "robot2", "robot3")


def test_combined_description_builder_reuses_all_existing_robot_instances():
    launch_source = (
        PACKAGE_ROOT / "launch" / "three_robot_moveit.launch.py"
    ).read_text(encoding="utf-8")
    assert "_build_combined_robot_description" in launch_source
    assert 'ET.SubElement(combined, "link", {"name": "world"})' in launch_source
    assert '"ros2_control": "false"' in launch_source
    assert '"body_connected_to": ""' in launch_source
    assert "world_to_" in launch_source
    assert 'material.set("name", robot_name + "_" + material.attrib["name"])' in launch_source
    assert '{"link": "openarmx_" + robot_name + "_body_link0"}' in launch_source


def test_srdf_defines_three_independent_left_arm_groups():
    root = ET.parse(
        PACKAGE_ROOT / "srdf" / "three_robot_moveit.srdf"
    ).getroot()
    groups = {
        group.attrib["name"]: group.find("chain").attrib
        for group in root.findall("group")
    }
    assert set(groups) == {
        "robot1_left_arm",
        "robot2_left_arm",
        "robot3_left_arm",
    }
    for robot in ROBOT_NAMES:
        assert groups[robot + "_left_arm"] == {
            "base_link": "openarmx_" + robot + "_body_link0",
            "tip_link": "openarmx_" + robot + "_left_hand_tcp",
        }


def test_robot_to_robot_collision_pairs_remain_enabled_and_wall_is_not_in_srdf():
    root = ET.parse(
        PACKAGE_ROOT / "srdf" / "three_robot_moveit.srdf"
    ).getroot()
    disabled_pairs = {
        frozenset((entry.attrib["link1"], entry.attrib["link2"]))
        for entry in root.findall("disable_collisions")
    }
    assert not any(
        "wall" in link.lower()
        for pair in disabled_pairs
        for link in pair
    )
    for index, first in enumerate(ROBOT_NAMES):
        for second in ROBOT_NAMES[index + 1:]:
            first_link = "openarmx_" + first + "_left_link3"
            second_link = "openarmx_" + second + "_left_link3"
            assert frozenset((first_link, second_link)) not in disabled_pairs


def test_moveit_uses_one_multi_manager_and_humble_ompl_for_three_groups():
    with open(
        PACKAGE_ROOT / "config" / "three_robot_moveit.yaml",
        "r", encoding="utf-8"
    ) as stream:
        config = yaml.safe_load(stream)
    assert config["moveit_controller_manager"] == (
        "moveit_ros_control_interface/Ros2ControlMultiManager"
    )
    assert set(config["robot_description_kinematics"]) == {
        "robot1_left_arm",
        "robot2_left_arm",
        "robot3_left_arm",
    }
    assert config["planning_pipelines"] == ["ompl"]
    assert config["ompl"]["planner_configs"]["RRTConnectkConfigDefault"]["type"] == (
        "geometric::RRTConnect"
    )
    for robot in ROBOT_NAMES:
        assert config["ompl"][robot + "_left_arm"]["planner_configs"] == [
            "RRTConnectkConfigDefault"
        ]


def test_integrated_launch_keeps_wall_visualization_but_skips_wall_collision():
    launch_source = (
        PACKAGE_ROOT / "launch" / "three_robot_moveit.launch.py"
    ).read_text(encoding="utf-8")
    sim_launch_source = (
        PACKAGE_ROOT / "launch" / "three_robot_sim.launch.py"
    ).read_text(encoding="utf-8")
    world_source = (
        PACKAGE_ROOT / "scripts" / "three_robot_conveyor_world_model.py"
    ).read_text(encoding="utf-8")
    assert '"publish_wall_collision": "false"' in launch_source
    assert 'default_value="true"' in sim_launch_source
    assert "self.static_markers = [self.make_wall_marker()]" in world_source
    assert "if self.publish_wall_collision_enabled:" in world_source
