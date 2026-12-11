import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import xacro
from ament_index_python.packages import get_package_share_directory


def _robot_description(
    instance_prefix="", body_connected_to="world",
    ros2_control=False, use_fake_hardware=False,
):
    package_share = Path(get_package_share_directory("openarmx_description"))
    xacro_path = package_share / "urdf" / "robot" / "v10.urdf.xacro"
    document = xacro.process_file(
        str(xacro_path),
        mappings={
            "bimanual": "true",
            "instance_prefix": instance_prefix,
            "body_connected_to": body_connected_to,
            "ros2_control": str(ros2_control).lower(),
            "use_fake_hardware": str(use_fake_hardware).lower(),
        },
    )
    return ET.fromstring(document.toxml())


def _names(root, element):
    return {item.attrib["name"] for item in root.findall(element)}


def test_default_v10_names_remain_compatible():
    root = _robot_description()
    links = _names(root, "link")
    joints = _names(root, "joint")

    assert "openarmx_body_link0" in links
    assert "openarmx_left_link7" in links
    assert "openarmx_left_hand" in links
    assert "openarmx_left_hand_tcp" in links
    assert "openarmx_left_joint1" in joints
    assert "openarmx_left_hand_tcp_joint" in joints
    assert "world" in links


@pytest.mark.parametrize("instance", ["robot1_", "robot2_", "robot3_"])
def test_instance_prefix_is_applied_to_body_arm_and_tcp(instance):
    root = _robot_description(instance)
    links = _names(root, "link")
    joints = _names(root, "joint")

    assert f"openarmx_{instance}body_link0" in links
    assert f"openarmx_{instance}left_link7" in links
    assert f"openarmx_{instance}left_hand" in links
    assert f"openarmx_{instance}left_hand_tcp" in links
    assert f"openarmx_{instance}left_joint1" in joints
    assert f"openarmx_{instance}left_hand_tcp_joint" in joints


def test_three_robot_descriptions_have_independent_roots_and_no_duplicates():
    prefixes = ("robot1_", "robot2_", "robot3_")
    descriptions = [
        _robot_description(prefix, body_connected_to="")
        for prefix in prefixes
    ]
    link_sets = [_names(root, "link") for root in descriptions]
    joint_sets = [_names(root, "joint") for root in descriptions]

    for index, prefix in enumerate(prefixes):
        assert f"openarmx_{prefix}body_link0" in link_sets[index]
        assert "world" not in link_sets[index]

    for first in range(3):
        for second in range(first + 1, 3):
            assert link_sets[first].isdisjoint(link_sets[second])
            assert joint_sets[first].isdisjoint(joint_sets[second])



def test_three_robot_fake_control_joint_names_are_isolated():
    prefixes = ("robot1_", "robot2_", "robot3_")
    control_joint_sets = []

    for prefix in prefixes:
        root = _robot_description(
            prefix,
            body_connected_to="",
            ros2_control=True,
            use_fake_hardware=True,
        )
        control = root.find("ros2_control")
        assert control is not None
        plugin = control.find("./hardware/plugin")
        assert plugin is not None
        assert plugin.text == "fake_components/GenericSystem"

        joints = {
            item.attrib["name"]
            for item in control.findall("joint")
        }
        expected = {
            f"openarmx_{prefix}left_joint{index}"
            for index in range(1, 8)
        }
        assert expected.issubset(joints)
        control_joint_sets.append(joints)

    for first in range(3):
        for second in range(first + 1, 3):
            assert control_joint_sets[first].isdisjoint(
                control_joint_sets[second]
            )
