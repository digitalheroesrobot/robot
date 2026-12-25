"""Exercise Control Station button handlers without Qt, ROS or robot motion."""
import ast
import json
import math
from pathlib import Path
import shlex
import subprocess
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
                   and node.name in ("run_original_csv", "toggle_painting", "open_product_stl", "_wait_for_collision_registration", "check_ready_position")]
        self.file_dialog=Mock()
        ns = dict(Path=Path, math=math, json=json, time=time, shlex=shlex, QFileDialog=self.file_dialog,
                  QSettings=lambda *a: settings, QMessageBox=self.messages,
                  translate=lambda x:x, terminal_process_group_exists=lambda _:False, QTimer=Mock())
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), ns)
        self.run = ns["run_original_csv"]
        self.toggle = ns["toggle_painting"]
        self.load_stl = ns["open_product_stl"]
        self.wait_for_collision = ns["_wait_for_collision_registration"]
        self.ready = ns["check_ready_position"]
        self.ns = ns
        w = self.w = Mock()
        w._product_wait_armed = w._product_arrival_pending = False
        w._live_trajectory_process = None
        w._conveyor_sequence = w._conveyor_job_config = None
        w._environment_mode = "simulation"
        w.product_stl_path = root / "valve mesh.stl"
        w.product_stl_path.touch()
        w._source_csv_path = w.csv_path = self.csv
        w._csv_test_product_pose_ready_for = 1
        w._validate_csv.return_value = (2,1,.01)
        w._process_groups, w._stopping = {}, set()
        w._process_active.side_effect = lambda name: name=="environment_process"
        w._zero_calibration_completed = True
        w._closing = False
        w.PAINT_SCRIPT = "openarmx_csv_tcp_path.py"
        w.PAINT_DIR = w.MONITOR_DIR = root
        for f in [w.PAINT_SCRIPT, "openarmx_validated_painting.py", "arm_monitor_ui.py"]:
            (root/f).touch()
        w._joint_telemetry_lock = threading.Lock()
        w._joint_telemetry_data = {}

    def test_ready_button_dispatches_only_readonly_controller_with_saved_settings(self):
        self.w._environment_mode="real"
        self.values.update({"painting_motion/velocity_scale":.5,
                            "painting_motion/acceleration_scale":.4})
        self.ready(self.w)
        args=self.w._launch_managed_process.call_args.args
        self.assertEqual(args[0],"home_process")
        self.assertIn("--preflight-real --ready-position-only",args[1])
        self.assertIn("--velocity-scale 0.5 --acceleration-scale 0.4",args[1])
        self.assertNotIn("--execute-simulation",args[1])
        self.assertNotIn("backhome.py",args[1])
        self.assertEqual(self.w._home_operation,"ready_check")

    def test_ready_button_blocks_simulation_active_motion_and_missing_plan(self):
        self.ready(self.w)
        self.w._launch_managed_process.assert_not_called()
        self.w._environment_mode="real"
        self.w._process_active.side_effect=lambda name:name in ("environment_process","painting_process")
        self.ready(self.w)
        self.w._launch_managed_process.assert_not_called()
        self.w._process_active.side_effect=lambda name:name=="environment_process"
        self.plan.unlink()
        self.ready(self.w)
        self.w._launch_managed_process.assert_not_called()

    def test_direct_button_waits_for_selected_stl_ack(self):
        self.run(self.w)
        self.w.toggle_painting.assert_not_called()
        self.w._start_stl_visualization.assert_called_once()
        wait=self.w._wait_for_collision_registration.call_args
        self.assertTrue(wait.kwargs["stl_only"])
        self.assertEqual(wait.kwargs["expected_mesh_path"],self.w.product_stl_path)
        wait.args[1]()
        self.w.toggle_painting.assert_called_once_with(validated_csv=self.csv)
        self.assertFalse(self.w._start_csv_visualization.call_args.kwargs["register_collision"])
        self.assertEqual(self.w._start_csv_visualization.call_args.kwargs["mesh_path"],self.w.product_stl_path)

    def test_load_stl_without_csv_registers_immediately(self):
        self.w.csv_path=None
        self.file_dialog.getOpenFileName.return_value=(str(self.w.product_stl_path),"")
        self.load_stl(self.w)
        self.w._start_stl_visualization.assert_called_once()
        self.w._start_csv_visualization.assert_not_called()
        wait=self.w._wait_for_collision_registration.call_args
        self.assertTrue(wait.kwargs["stl_only"])
        self.assertTrue(wait.kwargs["load_only"])
        self.assertEqual(wait.kwargs["expected_mesh_path"],self.w.product_stl_path)

    def test_stl_ack_must_match_fresh_snapshot(self):
        root=Path(self.tmp.name)
        ack_path=root/"openarmx_robot1_stl_collision_scene_ack.json"
        snapshot_path=root/"openarmx_stl_visualization_snapshot.json"
        def local_path(value):
            return root/Path(value).name if str(value).startswith("/tmp/openarmx_") else Path(value)
        self.ns["Path"]=local_path
        self.w._closing=False
        started=time.time()-.1
        sequence=time.time_ns()
        snapshot_path.write_text(json.dumps({"sequence":sequence}))
        ack={"sequence":sequence-1,"frame_id":"openarmx_body_link0",
             "collision_object_id":"pump_collision","scene_services":["/apply_planning_scene"],
             "collision_mesh_path":str(self.w.product_stl_path),
             "position":[0,0,0],"rpy":[0,0,0],"acknowledged_wall_time":time.time()}
        callback=Mock()
        ack_path.write_text(json.dumps(ack))
        self.wait_for_collision(self.w,1,callback,started,expected_mesh_path=self.w.product_stl_path,stl_only=True)
        callback.assert_not_called()
        ack["sequence"]=sequence
        ack_path.write_text(json.dumps(ack))
        self.wait_for_collision(self.w,1,callback,started,expected_mesh_path=self.w.product_stl_path,stl_only=True)
        callback.assert_called_once()

    def test_stl_only_shell_launcher_does_not_disable_collision(self):
        # Run the actual launcher's argument handling in a fake ROS workspace.
        # Only replace the ROS sourcing line, then capture the visualizer argv.
        root=Path(self.tmp.name)/"launch_workspace"
        sim=root/"pump_paint_sim"
        (sim/"scripts").mkdir(parents=True)
        (root/"install").mkdir()
        (root/"install/setup.bash").touch()
        launcher=(ROOT/"pump_paint_sim/run.sh").read_text()
        launcher=launcher.replace("source /opt/ros/humble/setup.bash",":")
        (sim/"run.sh").write_text(launcher)
        (sim/"scripts/paint_collision_visualizer.py").write_text(
            "import json,sys; print(json.dumps(sys.argv[1:]))")
        import os
        env=dict(os.environ,OPENARMX_PRODUCT_STL=str(self.w.product_stl_path))
        out=subprocess.check_output(["bash",str(sim/"run.sh")],env=env,text=True)
        args=json.loads(out)
        self.assertEqual(args[args.index("--mesh")+1],str(self.w.product_stl_path))
        self.assertEqual(args[args.index("--collision-mesh")+1],str(self.w.product_stl_path))
        self.assertNotIn("--disable-collision-object",args)
        self.assertIn("/tmp/openarmx_robot1_stl_collision_scene_ack.json",args)
        self.assertNotIn("--csv",args)

    def test_validated_no_stl_blocks(self):
        self.w.product_stl_path=None
        self.run(self.w)
        self.w._wait_for_collision_registration.assert_not_called()
        self.w.toggle_painting.assert_not_called()
        self.messages.warning.assert_called_once()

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
        self.assertIn("--product-stl "+shlex.quote(str(self.w.product_stl_path)),args[1])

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
