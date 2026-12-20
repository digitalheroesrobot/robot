"""Offline tests of a fake-hardware-only Joint 4 limit experiment."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from Painting_Plan import model_signature
from Painting_Timing import PlanRejected
from test_validated_painting import control


LAUNCH = Path(__file__).resolve().parents[1] / (
    "openarmx_ros2/openarmx_bimanual_moveit_config/launch/demo_sim.launch.py"
)
JOINT = "openarmx_left_joint4"


class Joint4SimulationExperimentTests(unittest.TestCase):
    def setUp(self):
        node = next(n for n in ast.parse(LAUNCH.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "joint4_simulation_experiment")
        scope = {"ET": ET, "copy": copy}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(LAUNCH), "exec"), scope)
        self.change = scope["joint4_simulation_experiment"]
        self.xml = """<robot name="fixture">
          <joint name="openarmx_left_joint3" type="revolute">
            <limit lower="-1.57" upper="1.57" velocity="5.4" effort="30"/>
          </joint>
          <joint name="openarmx_left_joint4" type="revolute">
            <limit lower="0" upper="1.8" velocity="5.4" effort="30"/>
          </joint>
          <ros2_control name="fake" type="system">
            <hardware><plugin>fake_components/GenericSystem</plugin></hardware>
            <joint name="openarmx_left_joint4">
              <command_interface name="position"><param name="min">0</param>
                <param name="max">1.8</param></command_interface>
            </joint>
          </ros2_control>
        </robot>"""
        self.params = {"robot_description_planning": {"joint_limits": {
            JOINT: {"has_position_limits": True, "max_velocity": 5.445426,
                    "has_acceleration_limits": True, "max_acceleration": 10.0},
            "openarmx_left_joint3": {"max_velocity": 5.445426}}},
            "robot_description_semantic": "unchanged collision rules"}

    def test_only_joint4_lower_bound_changes(self):
        original = copy.deepcopy(self.params)
        xml, params = self.change(self.xml, self.params, "true")
        tree = ET.fromstring(xml)
        limits = tree.find(f"./joint[@name='{JOINT}']/limit").attrib
        self.assertEqual(limits, {"lower": "-0.02", "upper": "1.8", "velocity": "5.4", "effort": "30"})
        self.assertEqual(tree.find("./joint[@name='openarmx_left_joint3']/limit").attrib,
                         ET.fromstring(self.xml).find("./joint[@name='openarmx_left_joint3']/limit").attrib)
        self.assertEqual(tree.findtext(f"./ros2_control/joint[@name='{JOINT}']/command_interface/param[@name='min']"), "-0.02")
        expected = copy.deepcopy(original)
        expected["robot_description_planning"]["joint_limits"][JOINT]["min_position"] = -0.02
        self.assertEqual(params, expected)
        self.assertEqual(self.params, original)

    def test_refuses_real_unknown_or_missing_hardware(self):
        for xml, fake in (
            (self.xml, "false"),
            (self.xml.replace("fake_components/GenericSystem", "openarmx_hardware/OpenArmX_v10HW"), "true"),
            (self.xml.replace("fake_components/GenericSystem", "unknown/plugin"), "true"),
            ("<robot/>", "true"),
        ):
            with self.subTest(fake=fake, xml=xml):
                with self.assertRaises(RuntimeError):
                    self.change(xml, self.params, fake)

    def test_refuses_unexpected_joint_bounds_or_existing_limit_override(self):
        with self.assertRaises(RuntimeError):
            self.change(self.xml.replace('lower="0"', 'lower="-0.01"'), self.params, "true")
        self.params["robot_description_planning"]["joint_limits"][JOINT]["min_position"] = 0.1
        with self.assertRaises(RuntimeError):
            self.change(self.xml, self.params, "true")

    def test_real_ready_gate_unchanged_and_experimental_model_distinct(self):
        base = SimpleNamespace(names=list(control.JOINTS), lower=np.full(7, -1.),
                               upper=np.full(7, 1.8), chain=[])
        base.lower[3] = 0.
        experimental = copy.deepcopy(base)
        xml, _ = self.change(self.xml, self.params, "true")
        experimental.lower[3] = float(ET.fromstring(xml).find(f"./joint[@name='{JOINT}']/limit").get("lower"))
        for reading in (-0.00019180589879397303, -0.0005754177109338343):
            state = np.zeros(7)
            state[3] = reading
            with self.assertRaises(PlanRejected):
                control.assert_ready_position_margin(base, state)
            self.assertGreaterEqual(control.assert_ready_position_margin(experimental, state), 0.01)
        self.assertNotEqual(model_signature(base), model_signature(experimental))

    def test_launch_opt_in_defaults_off(self):
        decl = next(n for n in ast.walk(ast.parse(LAUNCH.read_text()))
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "DeclareLaunchArgument" and n.args
                    and isinstance(n.args[0], ast.Constant)
                    and n.args[0].value == "joint4_simulation_experiment")
        self.assertEqual(next(k.value.value for k in decl.keywords if k.arg == "default_value"), "false")


if __name__ == "__main__":
    unittest.main()
