"""Static ROS-independent regression for the dedicated Robot 1 launch."""
import ast
import copy
import math
import os
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
import unittest


LAUNCH = (Path(__file__).resolve().parents[1] / "openarmx_ros2" /
          "openarmx_bimanual_moveit_config" / "launch" /
          "robot1_reachability.launch.py")


class Robot1LaunchNamingTests(unittest.TestCase):
    def test_move_group_uses_native_node_name(self):
        tree = ast.parse(LAUNCH.read_text(encoding="utf-8"))
        move_group_nodes = []
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            if call.func.id != "Node":
                continue
            args = {arg.arg: arg.value for arg in call.keywords}
            if isinstance(args.get("executable"), ast.Constant) and args["executable"].value == "move_group":
                move_group_nodes.append(args)
        self.assertEqual(len(move_group_nodes), 1)
        args = move_group_nodes[0]
        self.assertEqual(args["package"].value, "moveit_ros_move_group")
        self.assertNotIn("name", args)
        self.assertNotIn("node_name", args)
        for keyword in ("arguments", "ros_arguments", "remappings"):
            if keyword in args:
                self.assertNotIn("__node", ast.unparse(args[keyword]))
                self.assertNotIn("__name", ast.unparse(args[keyword]))


class Robot1AnalysisAccelerationTests(unittest.TestCase):
    @staticmethod
    def parameters():
        return {
            "robot_description_planning": {
                "default_velocity_scaling_factor": 0.1,
                "default_acceleration_scaling_factor": 0.1,
                "joint_limits": {
                    **{f"openarmx_left_joint{i}": {
                        "has_velocity_limits": True,
                        "max_velocity": 4.0,
                        "has_position_limits": True,
                        "min_position": -1.0,
                        "max_position": 1.0,
                        "has_acceleration_limits": False,
                        "max_acceleration": 0.0,
                    } for i in range(1, 8)},
                    "unrelated_joint": {
                        "has_acceleration_limits": False, "max_acceleration": 0.0,
                    },
                },
            },
            "robot_description_semantic": "unchanged",
        }

    def launch_namespace(self, parameters):
        tree = ast.parse(LAUNCH.read_text(encoding="utf-8"))
        # Run actual functions without installing ROS on the test machine.
        body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        builder = Mock()
        builder.robot_description_semantic.return_value = builder
        builder.robot_description_kinematics.return_value = builder
        builder.joint_limits.return_value = builder
        builder.to_moveit_configs.return_value.to_dict.return_value = parameters
        xacro = Mock()
        xacro.process_file.return_value.toxml.return_value = "<robot/>"
        namespace = dict(copy=copy, math=math, os=SimpleNamespace(path=os.path, environ={}), xacro=xacro,
            get_package_share_directory=lambda package: "/fake/" + package,
            MoveItConfigsBuilder=lambda *a, **kw: builder,
            Node=lambda **kw: SimpleNamespace(**kw),
            LaunchDescription=lambda nodes: nodes)
        exec(compile(ast.Module(body=body, type_ignores=[]),str(LAUNCH),"exec"),namespace)
        return namespace

    def test_dedicated_launch_enables_all_seven_limits_without_mutating_shared_config(self):
        source = self.parameters()
        before = copy.deepcopy(source)
        ns = self.launch_namespace(source)
        launched = ns["generate_launch_description"]()
        move_group, = [node for node in launched if node.executable == "move_group"]
        actual = move_group.parameters[0]["robot_description_planning"]
        expected = copy.deepcopy(before["robot_description_planning"])
        for i in range(1,8):
            expected["joint_limits"][f"openarmx_left_joint{i}"].update(
                has_acceleration_limits=True, max_acceleration=10.0)
        self.assertEqual(actual, expected)
        self.assertEqual(source, before)
        self.assertEqual(len(launched),3)
        self.assertEqual(ns["xacro"].process_file.call_args.kwargs["mappings"]["ros2_control"],"false")

    def test_stricter_configuration_is_never_widened(self):
        source = self.parameters()
        joints = source["robot_description_planning"]["joint_limits"]
        joints["openarmx_left_joint1"].update(has_acceleration_limits=True,max_acceleration=0.75)
        joints["openarmx_left_joint2"].update(has_acceleration_limits=True,max_acceleration=5.0)
        joints["openarmx_left_joint3"].update(has_acceleration_limits=False,max_acceleration=1.25)
        actual = self.launch_namespace(source)["with_analysis_acceleration_limits"](source)
        limits = actual["robot_description_planning"]["joint_limits"]
        self.assertEqual([limits[f"openarmx_left_joint{i}"]["max_acceleration"]
                          for i in (1,2,3)], [0.75,5.0,1.25])

    def test_opt_in_20_is_analysis_only_and_stricter_limits_remain(self):
        source = self.parameters()
        source["robot_description_planning"]["joint_limits"]["openarmx_left_joint2"].update(
            has_acceleration_limits=True,max_acceleration=6.0)
        original = copy.deepcopy(source)
        ns = self.launch_namespace(source)
        ns["os"].environ["OPENARMX_ANALYSIS_ACCELERATION_LIMIT"]="20"
        result=ns["with_analysis_acceleration_limits"](source)
        limits=result["robot_description_planning"]["joint_limits"]
        self.assertEqual(limits["openarmx_left_joint1"]["max_acceleration"],20.0)
        self.assertEqual(limits["openarmx_left_joint2"]["max_acceleration"],6.0)
        self.assertEqual(source,original)

    def test_invalid_analysis_override_fails_closed(self):
        for raw in ("0","-1","20.01","nan","inf","invalid"):
            with self.subTest(raw=raw):
                ns=self.launch_namespace(self.parameters())
                ns["os"].environ["OPENARMX_ANALYSIS_ACCELERATION_LIMIT"]=raw
                with self.assertRaisesRegex(ValueError,"OPENARMX_ANALYSIS_ACCELERATION_LIMIT"):
                    ns["with_analysis_acceleration_limits"](self.parameters())

    def test_invalid_explicit_limits_are_not_silently_replaced(self):
        for enabled, acceleration in ((True,0.0),(False,-1.0),(True,float("nan")),
                                      (False,None),(True,True)):
            with self.subTest(enabled=enabled,acceleration=acceleration):
                source = self.parameters()
                source["robot_description_planning"]["joint_limits"]["openarmx_left_joint1"].update(
                    has_acceleration_limits=enabled,max_acceleration=acceleration)
                with self.assertRaisesRegex(ValueError,"openarmx_left_joint1"):
                    self.launch_namespace(source)["with_analysis_acceleration_limits"](source)


if __name__ == "__main__":
    unittest.main()
