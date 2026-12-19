"""Regression tests for additive Stage 3 import, without requiring Qt/ROS."""
import ast
import csv
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
from test_unconditional_csv_export import APP, load_methods
from core.trajectory_csv_import import FIELDS, LEGACY, append_route_records
from core.trajectory_csv_transform import inverse_transform_pose


def record(group, stroke, x, t):
    return dict(group_id=group, stroke_id=stroke, spray_on=stroke >= 0,
                nozzle_point_product=np.array([x, 0., 0.]),
                timestamp=t, t_product_s=t, _hole_route=False)


class AppendRecordsTests(unittest.TestCase):
    def test_sparse_groups_and_split_strokes(self):
        old = [record(2, 4, 0., 0.), record(2, 5, 1., 1.),
               record(7, -7, 1., 2.), record(7, 8, 2., 3.)]
        new = [record(1, 0, 4., 0.), record(2, -2, 4., 1.),
               record(2, 1, 5., 2.)]
        new[-1]["_hole_route"] = True
        combined = append_route_records(old, new, gap_s=.1)
        self.assertEqual([r["group_id"] for r in combined], [2, 2, 7, 7, 8, 9, 9])
        self.assertEqual([r["stroke_id"] for r in combined], [4, 5, -7, 8, 9, -9, 10])
        self.assertTrue(all(a is b for a, b in zip(old, combined)))
        self.assertEqual(new[0]["group_id"], 1)
        self.assertTrue(combined[-1]["_hole_route"])
        self.assertGreater(combined[4]["t_product_s"], old[-1]["t_product_s"])


class RouteEditorTests(unittest.TestCase):
    def setUp(self):
        self.messages = Mock()
        methods = load_methods(APP / "app/main_window.py",
            {"_import_interactive_spray_route_csv"},
            dict(STAGE_SPRAY_TRAJECTORY=3, STAGE_SPRAY_SIMULATION=4,
                 QMessageBox=self.messages))
        w = self.window = type("Window", (), methods)()
        w._operation_running = False
        w.active_stage = 3
        w.current_mesh = object()
        w._stage_available = Mock(return_value=True)
        w.stage_completed = {3: True, 4: True}
        w.interactive_spray_path = {"old": True}
        w._fixed_x_export_state = w._conveyor_export_state = object()
        w.viewer = Mock()
        w.viewer._interactive_spray_records = [record(1, 0, 0., 0.)]
        w.viewer._interactive_spray_active = True
        w.viewer._interactive_spray_recording = False
        w.viewer._interactive_pending_spray_strokes = []
        w.viewer._interactive_spray_stroke_input_poses = []
        w.viewer._import_interactive_trajectory_csv.return_value = True
        w._start_interactive_spray_path = Mock()
        w._refresh_recorded_spray_path_panel = Mock()
        w._refresh_workflow_ui = Mock()
        w.status_bar = Mock()

    def test_import_button_visible_with_existing_route(self):
        tree = ast.parse((APP / "app/main_window.py").read_text())
        refresh = next(n for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef) and n.name == "_refresh_workflow_ui")
        button_calls = [n for n in ast.walk(refresh)
                        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                        and ast.unparse(n.value.func).startswith("self.import_route_csv_button.")]
        self.assertEqual(len(button_calls), 2)
        code = compile(ast.Module(body=button_calls, type_ignores=[]), "<workflow>", "exec")
        w = self.window
        w.import_route_csv_button = Mock()
        exec(code, dict(self=w, route_page=True, route_exists=True,
                        route_has_unfinished_samples=True))
        w.import_route_csv_button.setVisible.assert_called_once_with(True)
        w.import_route_csv_button.setEnabled.assert_called_once_with(True)

    def test_active_existing_editor_appends_and_refreshes(self):
        w = self.window
        w._import_interactive_spray_route_csv()
        w.viewer._import_interactive_trajectory_csv.assert_called_once_with(append=True)
        w._start_interactive_spray_path.assert_not_called()
        w.viewer.finish_interactive_spray_path.assert_not_called()
        w._refresh_recorded_spray_path_panel.assert_called_once()
        self.assertEqual(w.stage_completed, {3: False, 4: False})
        self.assertIsNone(w._fixed_x_export_state)
        self.assertIsNone(w._conveyor_export_state)

    def test_finalized_route_enters_additive_editor(self):
        w = self.window
        w.viewer._interactive_spray_active = False
        w._import_interactive_spray_route_csv()
        w._start_interactive_spray_path.assert_called_once_with(resume_existing=True)

    def test_cancel_preserves_existing_session_and_analysis(self):
        w = self.window
        w.viewer._import_interactive_trajectory_csv.return_value = False
        w._import_interactive_spray_route_csv()
        self.assertEqual(w.stage_completed, {3: True, 4: True})
        self.assertIsNotNone(w._fixed_x_export_state)
        w._start_interactive_spray_path.assert_not_called()
        w.viewer.finish_interactive_spray_path.assert_not_called()

    def test_pending_drawing_keeps_order(self):
        w = self.window
        w.viewer._interactive_pending_spray_strokes = [[{}]]
        w._import_interactive_spray_route_csv()
        w.viewer._import_interactive_trajectory_csv.assert_not_called()
        self.messages.warning.assert_called_once()


class ViewerImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dialog = Mock()
        self.messages = Mock()
        self.messages.Yes = 1
        self.messages.No = 2
        self.messages.question.return_value = 2
        distance = Mock()
        distance.getDouble.return_value = (50., True)
        methods = load_methods(APP / "ui/viewer_3d.py",
            {"_import_interactive_trajectory_csv", "_build_interactive_route_metrics"},
            dict(csv=csv, Path=Path, np=np, Rotation=Rotation, time=time,
                 QFileDialog=self.dialog, QMessageBox=self.messages,
                 QInputDialog=distance,
                 inverse_transform_pose=inverse_transform_pose))
        v = self.viewer = type("Viewer", (), methods)()
        v._get_source_mm_factor = lambda: 1000.
        v._interactive_spray_standoff = .05
        v._interactive_spray_transform = np.eye(4)
        v._interactive_product_rotation_matrix = lambda m: m
        v.get_robot_product_transform = lambda: np.eye(4)
        v._interactive_spray_surface = Mock()
        v._interactive_spray_surface.find_closest_cell.return_value = 0
        v._robot_motion_settings = dict(painting_speed_mm_s=150., waypoint_spacing_mm=5.)
        v._interactive_spray_records = []
        v._interactive_recorded_replay_timer = Mock()
        v._clear_fast_coverage = Mock()
        v.clear_transfer_previews = Mock()
        v._refresh_interactive_recorded_path_actor = Mock()
        v.recorded_path_replay_button = Mock()
        v.recorded_path_status_label = Mock()
        v.recorded_path_time_label = Mock()
        v.plotter = Mock()

    def file(self, name, x, legacy=False):
        path = Path(self.tmp.name) / name
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(LEGACY if legacy else FIELDS)
            for n in range(2):
                writer.writerow([n, x+n*.01, 0, 0, 0, 0, 0, 1]
                                + ([1] if legacy else []) + [7])
            if legacy:
                writer.writerow([2] + [""]*7 + [0, 7])
        return str(path)

    def test_repeated_multi_file_append_preserves_pose_order_and_spray_off(self):
        v = self.viewer
        filenames = [self.file("initial.csv", .1)]
        self.dialog.getOpenFileNames.return_value = (filenames, "")
        self.assertTrue(v._import_interactive_trajectory_csv(append=True))
        original = list(v._interactive_spray_records)
        self.dialog.getOpenFileNames.return_value = (
            [self.file("surface.csv", .2), self.file("hole.csv", .3, legacy=True)], "")
        self.messages.question.side_effect = [2, 1]
        self.assertTrue(v._import_interactive_trajectory_csv(append=True))
        records = v._interactive_spray_records
        self.assertEqual([r["group_id"] for r in records], [1, 1, 2, 2, 3, 3, 3])
        self.assertTrue(all(a is b for a, b in zip(original, records)))
        np.testing.assert_allclose([r["nozzle_point_product"][0] for r in records],
                                   [.1, .11, .2, .21, .3, .31, .31])
        self.assertTrue(records[-2]["_hole_route"])
        self.assertFalse(records[-1]["spray_on"])
        self.assertEqual(v._interactive_spray_stroke_id, 2)
        timeline = v._interactive_recorded_replay_timing["timeline"]
        self.assertEqual(sum(e["spray_on"] for e in timeline), 3)
        self.assertTrue(all(e["start_record"]["group_id"] == e["end_record"]["group_id"]
                            for e in timeline if e["spray_on"]))
        self.assertEqual(v._interactive_spray_route_optimization["stroke_count"], 3)

    def test_invalid_second_file_never_replaces_existing_route(self):
        v = self.viewer
        existing = v._interactive_spray_records = [record(1, 0, .1, 0.)]
        invalid = Path(self.tmp.name) / "bad.csv"
        invalid.write_text("wrong,header\n1,2\n")
        self.dialog.getOpenFileNames.return_value = (
            [self.file("good.csv", .2), str(invalid)], "")
        self.assertFalse(v._import_interactive_trajectory_csv(append=True))
        self.assertIs(v._interactive_spray_records, existing)
        v._clear_fast_coverage.assert_not_called()

    def test_simulation_button_still_replaces(self):
        v = self.viewer
        v._interactive_spray_records = [record(8, 7, .1, 0.)]
        self.dialog.getOpenFileNames.return_value = ([self.file("new.csv", .2)], "")
        self.assertTrue(v._import_interactive_trajectory_csv(False))
        self.assertEqual([r["group_id"] for r in v._interactive_spray_records], [1, 1])


if __name__ == "__main__":
    unittest.main()
