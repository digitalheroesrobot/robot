"""Exercise Control Station button handlers without Qt, ROS or robot motion."""
import ast
import json
import math
from pathlib import Path
import shlex
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "controlstation/control_station/pages/painting_work.py"


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.csv = root / "route with spaces.csv"
        self.csv.write_text("t,x,y,z,qx,qy,qz,qw,group_id\n")
        self.plan = Path(str(self.csv)+".plan.json")
        self.plan.write_text(json.dumps({"world_x_m": .59}))
        self.values = {}
        settings = Mock()
        settings.value.side_effect = lambda key, default: self.values.get(key, default)
        self.messages = Mock()
        self.messages.Yes, self.messages.No = 1, 2
        self.messages.question.return_value = self.messages.Yes
        methods = [node for node in ast.walk(ast.parse(SOURCE.read_text()))
                   if isinstance(node, ast.FunctionDef)
                   and node.name in ("run_original_csv", "toggle_painting")]
        ns = dict(Path=Path, math=math, json=json, time=time, shlex=shlex,
                  QSettings=lambda *a: settings, QMessageBox=self.messages,
                  translate=lambda x:x, terminal_process_group_exists=lambda _:False)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), ns)
        self.run = ns["run_original_csv"]
        self.toggle = ns["toggle_painting"]
        w = self.w = Mock()
        w._product_wait_armed = w._product_arrival_pending = False
        w._live_trajectory_process = None
        w._conveyor_sequence = w._conveyor_job_config = None
        w._environment_mode = "simulation"
        w._source_csv_path = w.csv_path = self.csv
        w._csv_test_product_pose_ready_for = 1
        w._validate_csv.return_value = (2,1,.01)
        w._process_groups, w._stopping = {}, set()
        w._process_active.side_effect = lambda name: name=="environment_process"
        w._zero_calibration_completed = True
        w.PAINT_SCRIPT = "openarmx_csv_tcp_path.py"
        w.PAINT_DIR = w.MONITOR_DIR = root
        for f in [w.PAINT_SCRIPT, "openarmx_validated_painting.py", "arm_monitor_ui.py"]:
            (root/f).touch()
        w._joint_telemetry_lock = threading.Lock()
        w._joint_telemetry_data = {}

    def test_direct_button_hands_off_selected_csv_without_legacy_ack(self):
        self.run(self.w)
        self.w.toggle_painting.assert_called_once_with(validated_csv=self.csv)
        self.w._wait_for_collision_registration.assert_not_called()
        self.assertFalse(self.w._start_csv_visualization.call_args.kwargs["register_collision"])

    def test_plain_csv_prompts_and_preserves_legacy_registration(self):
        self.plan.unlink()
        self.run(self.w)
        self.messages.question.assert_called_once()
        self.w._wait_for_collision_registration.assert_called_once()
        self.w.toggle_painting.assert_not_called()
        self.assertTrue(self.w._start_csv_visualization.call_args.kwargs["register_collision"])

    def test_plain_csv_decline_issues_no_launch(self):
        self.plan.unlink()
        self.messages.question.return_value = self.messages.No
        self.run(self.w)
        self.w._wait_for_collision_registration.assert_not_called()
        self.w.toggle_painting.assert_not_called()

    def test_conveyor_sequence_preserves_legacy_even_with_companion(self):
        self.w._conveyor_sequence = {"stations": []}
        self.run(self.w)
        self.messages.question.assert_not_called()
        self.w._wait_for_collision_registration.assert_called_once()
        self.w.toggle_painting.assert_not_called()

    def test_real_with_companion_is_blocked(self):
        self.w._environment_mode = "real"
        self.run(self.w)
        self.messages.warning.assert_called_once()
        self.w.toggle_painting.assert_not_called()

    def test_new_controller_command(self):
        self.w._product_arrival_pending = True
        self.values["painting_motion/velocity_scale"] = .731
        self.values["painting_motion/acceleration_scale"] = .427
        self.toggle(self.w, validated_csv=self.csv)
        args = self.w._launch_managed_process.call_args.args
        self.assertEqual(args[0],"painting_process")
        self.assertIn("exec python3 openarmx_validated_painting.py",args[1])
        self.assertIn("--csv "+shlex.quote(str(self.csv)),args[1])
        self.assertIn("--velocity-scale 0.731 --acceleration-scale 0.427",args[1])
        self.assertIn("--stationary-world-x 0.59 --execute-simulation",args[1])

    def test_missing_companion_after_dispatch_does_not_fall_back(self):
        self.plan.unlink()
        self.w._product_arrival_pending = True
        self.toggle(self.w, validated_csv=self.csv)
        self.w._launch_managed_process.assert_not_called()
        self.messages.warning.assert_called_once()

    def test_mismatched_x_blocks_launch(self):
        self.values["pump_paint_sim/world_product_pose/x"] = .60
        self.w._product_arrival_pending = True
        self.toggle(self.w, validated_csv=self.csv)
        self.w._launch_managed_process.assert_not_called()
        self.assertIn("differs from",self.messages.warning.call_args.args[-1])

    def test_other_workflows_do_not_auto_select_new_controller(self):
        self.w._product_arrival_pending = True
        self.toggle(self.w)
        command = self.w._launch_managed_process.call_args.args[1]
        self.assertIn("exec python3 openarmx_csv_tcp_path.py",command)
        self.assertNotIn("--execute-simulation",command)

    def test_explicit_dispatch_refuses_conveyor_sequence(self):
        self.w._product_arrival_pending = True
        self.w._conveyor_sequence = {"stations":[]}
        self.toggle(self.w, validated_csv=self.csv)
        self.w._launch_managed_process.assert_not_called()

if __name__ == "__main__":
    unittest.main()
