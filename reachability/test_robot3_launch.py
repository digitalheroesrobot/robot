"""Headless regression for Robot 3's Humble startup parameters."""
import ast
from pathlib import Path
import unittest


def load_config_helper():
    path = (Path(__file__).resolve().parents[1] /
            "openarmx_ros2/openarmx_bimanual_moveit_config/launch/robot3_reachability.launch.py")
    if not path.is_file():
        path = Path(__file__).with_name("robot3_reachability.launch.py")
    tree = ast.parse(path.read_text())
    helper = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "analysis_only_parameters")
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["analysis_only_parameters"]


class Robot3LaunchTests(unittest.TestCase):
    def test_explicit_plugin_without_controller_handles_or_execution(self):
        configure = load_config_helper()
        params = configure({
            "moveit_controller_manager": "old/plugin",
            "moveit_simple_controller_manager": {"controller_names": ["robot3_trajectory"]},
            "moveit_manage_controllers": True,
            "allow_trajectory_execution": True,
            "disable_capabilities": "existing/capability",
            "robot_description": "robot3",
            "sensors": ["camera"],
        })
        self.assertEqual(params["moveit_controller_manager"],
                         "moveit_simple_controller_manager/MoveItSimpleControllerManager")
        self.assertNotIn("moveit_simple_controller_manager", params)
        self.assertNotIn("sensors", params)
        self.assertFalse(params["moveit_manage_controllers"])
        self.assertFalse(params["allow_trajectory_execution"])
        self.assertEqual(set(params["disable_capabilities"].split()),
                         {"existing/capability", "move_group/MoveGroupMoveAction",
                          "move_group/MoveGroupExecuteTrajectoryAction"})
        self.assertEqual(params["robot_description"], "robot3")

    def test_flat_controller_parameters_are_removed(self):
        params = load_config_helper()({
            "moveit_simple_controller_manager.controller_names": ["arm"],
            "moveit_simple_controller_manager.arm.action_ns": "follow_joint_trajectory",
            "robot_description_kinematics": {"robot3_left_arm": {}},
        })
        self.assertFalse(any(k.startswith("moveit_simple_controller_manager.") for k in params))
        self.assertEqual(params["robot_description_kinematics"], {"robot3_left_arm": {}})


if __name__ == "__main__":
    unittest.main()
