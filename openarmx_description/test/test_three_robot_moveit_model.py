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
    for robot in ROBOT_NAMES:
        assert 'robot_name + "_"' in launch_source
        assert 'openarmx_" + robot_name + "_body_link0' in launch_source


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
            "tip_link": "openarmx_" + robot + "_left_link7",
        }


def test_other_robot_collision_pairs_are_not_disabled_and_wall_is_not_in_srdf():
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
    for first in ROBOT_NAMES:
        for second in ROBOT_NAMES:
            if first >= second:
                continue
            first_link = "openarmx_" + first + "_left_link3"
            second_link = "openarmx_" + second + "_left_link3"
            assert frozenset((first_link, second_link)) not in disabled_pairs


def test_moveit_config_maps_each_group_to_its_own_controller():
    with open(
        PACKAGE_ROOT / "config" / "three_robot_moveit.yaml",
        "r", encoding="utf-8"
    ) as stream:
        config = yaml.safe_load(stream)

    kinematics = config["robot_description_kinematics"]
    assert set(kinematics) == {
        "robot1_left_arm",
        "robot2_left_arm",
        "robot3_left_arm",
    }
    manager = config["moveit_simple_controller_manager"]
    for robot in ROBOT_NAMES:
        controller = robot + "_left_joint_trajectory_controller"
        assert controller in manager["controller_names"]
        assert manager[controller]["joints"] == [
            "openarmx_" + robot + "_left_joint" + str(index)
            for index in range(1, 8)
        ]
