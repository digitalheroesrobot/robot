"""Exercise actual UI export handlers without Qt, VTK or ROS."""
import ast
import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "openarmx-painting-robot"
sys.path.insert(0, str(APP))
from core.conveyor_group_report import route_signature


def load_methods(file, names, namespace):
    tree = ast.parse(file.read_text(encoding="utf-8"))
    methods = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(methods) == len(names)
    namespace = dict(namespace, __file__=str(file))
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(file), "exec"), namespace)
    return {name: namespace[name] for name in names}


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.messages = Mock()
        self.dialog = Mock()
        self.writer = Mock()
        methods = load_methods(APP / "app/main_window.py",
            {"_export_analysis_route_csv", "_export_current_route_csv"},
            dict(np=np, Path=Path, QFileDialog=self.dialog, QMessageBox=self.messages,
                 fixed_x_tilt_limit=lambda _: 45., write_conveyor_preview_csv=self.writer))
        self.window = type("Window", (), methods)()
        w = self.window
        w._operation_running = False
        w._fixed_x_export_requested = False
        w._conveyor_export_requested = False
        w.current_mesh = object()
        w.selected_robot = "robot1"
        w.robot_settings = {}
        w.world_robot_settings = {"robots": {"robot1": {}}}
        w.viewer = Mock()
        w.viewer._interactive_spray_records = [{"group_id": 1, "nozzle_point_product": [1, 2, 3]}]
        w.viewer._export_interactive_trajectory_csv.return_value = True
        w._conveyor_motion_settings_snapshot = lambda: ("mm", 50., 150., 5.)
        w._get_selected_robot_product_transform = lambda: np.eye(4)
        w._product_world_transform_m = lambda: np.eye(4)
        w._append_reachability_log = Mock()

    def assert_raw(self, text):
        self.assertTrue(self.window._export_analysis_route_csv())
        reason = self.window.viewer._export_interactive_trajectory_csv.call_args.kwargs["unvalidated_reason"]
        self.assertIn(text, reason)
        self.writer.assert_not_called()
        self.messages.warning.assert_not_called()

    def test_no_analysis(self):
        self.assert_raw("No current analysis")

    def test_active_analysis_exports_current_snapshot(self):
        self.window._operation_running = True
        self.assert_raw("in progress")

    def test_failed_fixed_analysis(self):
        self.window._fixed_x_export_requested = True
        self.window._fixed_x_export_state = {"complete": False}
        self.assert_raw("unsolved")

    def fixed_snapshot(self):
        w = self.window
        w._fixed_x_export_requested = True
        w._fixed_x_export_state = dict(complete=True, mesh=w.current_mesh, robot=w.selected_robot,
            settings=w._conveyor_motion_settings_snapshot(), tilt_setting=45.,
            signature=route_signature(w.viewer._interactive_spray_records), transform=np.eye(4))

    def test_fresh_fixed_route_without_joint_candidate_exports_with_reason(self):
        self.fixed_snapshot()
        self.window._fixed_x_export_state["painting_plan_error"] = "Acceleration limit exceeded"
        self.assert_raw("Joint candidate not exported: Acceleration limit exceeded")

    def test_fresh_fixed_route_with_joint_candidate_exports_both(self):
        self.fixed_snapshot()
        plan = {"status": "JOINT_GEOMETRY_ONLY"}
        self.window._fixed_x_export_state["painting_plan"] = plan
        self.assertTrue(self.window._export_analysis_route_csv())
        self.window.viewer._export_interactive_trajectory_csv.assert_called_once_with(painting_plan=plan)

    def test_edited_fixed_route_still_exports_but_is_unvalidated(self):
        self.fixed_snapshot()
        self.window.viewer._interactive_spray_records[0]["nozzle_point_product"][0] = 10
        self.assert_raw("No current complete fixed-X")

    def test_missing_or_incomplete_conveyor_analysis(self):
        self.window._conveyor_export_requested = True
        self.window._conveyor_export_state = {"preview": {"status": "FAILED"}}
        self.assert_raw("without conveyor compensation")

    def conveyor_snapshot(self):
        w = self.window
        w._conveyor_export_requested = True
        w._conveyor_export_state = dict(mesh=w.current_mesh, robot=w.selected_robot,
            settings=w._conveyor_motion_settings_snapshot(),
            signature=route_signature(w.viewer._interactive_spray_records),
            preview=dict(status="TIMED_KINEMATIC_PREVIEW", input_count=1,
                frame_context={"world_robot": np.eye(4), "world_product_reference": np.eye(4)}))
        pose_module = types.ModuleType("ui.world_robot_settings")
        pose_module._pose_matrix = lambda _: np.eye(4)
        return patch.dict(sys.modules, {"ui.world_robot_settings": pose_module})

    def test_stale_conveyor_schedule_never_reused(self):
        with self.conveyor_snapshot():
            self.window.current_mesh = object()
            self.assert_raw("without conveyor compensation")

    def test_fresh_conveyor_schedule_preserves_dual_export(self):
        with tempfile.TemporaryDirectory() as folder, self.conveyor_snapshot():
            path = str(Path(folder) / "moving.csv")
            self.dialog.getSaveFileName.return_value = (path, "")
            self.window._export_analysis_route_csv()
            self.writer.assert_called_once_with(path, self.window._conveyor_export_state["preview"],
                                               "robot1", fixed_path=Path(folder) / "moving_fixed.csv")
            self.window.viewer._export_interactive_trajectory_csv.assert_not_called()

    def test_incomplete_conveyor_with_failures_falls_back(self):
        with self.conveyor_snapshot():
            self.window._conveyor_export_state["preview"]["failures"] = ["group 2"]
            self.assert_raw("No complete moving schedule")

    def test_single_waypoint_can_export_without_being_replayable(self):
        viewer = types.SimpleNamespace(
            _interactive_spray_records=[{"stroke_id": 0}],
            clear_transfer_previews=Mock(), recorded_path_status_label=Mock(),
            recorded_path_replay_button=Mock(), recorded_path_export_button=Mock(),
            route_readiness_changed=Mock())
        method = load_methods(APP / "ui/viewer_3d.py",
                              {"_optimize_interactive_recorded_path"}, {})["_optimize_interactive_recorded_path"]
        self.assertFalse(method(viewer))
        viewer.recorded_path_replay_button.setEnabled.assert_called_once_with(False)
        viewer.recorded_path_export_button.setEnabled.assert_called_once_with(True)
        viewer.route_readiness_changed.emit.assert_called_once_with(False)

    def test_noncontiguous_route_can_export_without_being_replayable(self):
        viewer = types.SimpleNamespace(
            _interactive_spray_records=[{"stroke_id": i} for i in [0, 1, 0]],
            clear_transfer_previews=Mock(), recorded_path_status_label=Mock(),
            recorded_path_replay_button=Mock(), recorded_path_export_button=Mock(),
            route_readiness_changed=Mock())
        method = load_methods(APP / "ui/viewer_3d.py",
                              {"_optimize_interactive_recorded_path"}, {})["_optimize_interactive_recorded_path"]
        self.assertFalse(method(viewer))
        viewer.recorded_path_replay_button.setEnabled.assert_called_once_with(False)
        viewer.recorded_path_export_button.setEnabled.assert_called_once_with(True)

    def test_real_static_csv_preserves_format_and_snapshot_frame(self):
        src = APP / "ui/viewer_3d.py"
        from core.trajectory_csv_transform import transform_csv_rows
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "waypoints.csv"
            viewer = types.SimpleNamespace(
                _interactive_spray_records=[dict(group_id=1, nozzle_point_product=[100., 200., 300.],
                    spray_direction_product=[0., 0., 1.], quaternion_product_xyzw=[0., 0., 0., 1.])],
                _get_source_mm_factor=lambda: 1., _selected_robot_name="robot1",
                recorded_path_status_label=Mock())
            transform = np.eye(4)
            transform[0, 3] = .5
            viewer.get_robot_product_transform = lambda: transform
            def save(*args):
                self.assertEqual(args[2], "spray_trajectory_unvalidated.csv")
                transform[0, 3] = 10.  # simulated pose update while file dialog open
                return str(path), ""
            self.dialog.getSaveFileName.side_effect = save
            methods = load_methods(src, {"_export_interactive_trajectory_csv"},
                dict(np=np, csv=csv, Rotation=Rotation, Path=Path, tempfile=tempfile,
                     QFileDialog=self.dialog, QMessageBox=self.messages,
                     transform_csv_rows=transform_csv_rows))
            self.assertTrue(methods["_export_interactive_trajectory_csv"](
                viewer, unvalidated_reason="MoveIt unavailable."))
            with path.open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ["t","x","y","z","qx","qy","qz","qw","group_id"])
                row, = list(reader)
            self.assertAlmostEqual(float(row["x"]), .6)
            self.assertAlmostEqual(float(row["y"]), .2)
            self.assertEqual(row["t"], "0.00")
            self.assertIn("UNVALIDATED", self.messages.information.call_args.args[-1])

    def test_csv_excludes_preview_and_legacy_spray_off_records(self):
        from core.trajectory_csv_transform import transform_csv_rows
        def record(x,gid,on=True):
            return dict(group_id=gid, nozzle_point_product=[x,0.,0.],
                spray_direction_product=[0.,0.,1.],quaternion_product_xyzw=[0.,0.,0.,1.],
                spray_on=on)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"route.csv"
            viewer=types.SimpleNamespace(
                _interactive_spray_records=[record(100.,1),record(110.,1),
                    record(999.,99,False),record(200.,2),record(210.,2)],
                _transfer_previews={(1,2): object()}, _get_source_mm_factor=lambda:1.,
                _selected_robot_name="robot1",recorded_path_status_label=Mock(),
                get_robot_product_transform=lambda:np.eye(4))
            self.dialog.getSaveFileName.return_value=(str(path),"")
            method=load_methods(APP/"ui/viewer_3d.py",{"_export_interactive_trajectory_csv"},
                dict(np=np,csv=csv,Rotation=Rotation,Path=Path,tempfile=tempfile,
                    QFileDialog=self.dialog,QMessageBox=self.messages,
                    transform_csv_rows=transform_csv_rows))["_export_interactive_trajectory_csv"]
            self.assertTrue(method(viewer))
            with path.open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([r["group_id"] for r in rows],["1","1","2","2"])
            self.assertEqual([float(r["x"]) for r in rows],[.1,.11,.2,.21])
            self.assertEqual([r["t"] for r in rows],["0.00","0.01","0.02","0.03"])
            self.assertEqual(len(viewer._interactive_spray_records),5)
            self.assertEqual(len(viewer._transfer_previews),1)


if __name__ == "__main__":
    unittest.main()
