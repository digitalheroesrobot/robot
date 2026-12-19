"""Static ROS-independent regression for the dedicated Robot 1 launch."""
import ast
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


if __name__ == "__main__":
    unittest.main()
