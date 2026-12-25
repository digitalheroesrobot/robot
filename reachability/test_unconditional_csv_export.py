"""Exercise actual UI export handlers without Qt, VTK or ROS."""
import ast
import csv
import copy
import json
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
                 fixed_x_tilt_limit=lambda _: 45., write_conveyor_preview_csv=self.writer,
                 STAGE_SPRAY_SIMULATION=4))
        self.window = type("Window", (), methods)()
        w = self.window
        w._operation_running = False
        w.active_stage = 4
        w._analyse_fixed_x_trajectory = Mock()
        self.messages.Yes = 1
        self.messages.No = 2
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
        self.assert_raw("remaining waypoints need a fresh joint-path preflight")

    def deleted_route(self):
        w=self.window
        w.viewer._interactive_spray_records=[
            dict(group_id=1,stroke_id=0,nozzle_point_product=[float(x),0.,0.],
                 _reachability_status="UNRESOLVED" if x==1 else "ORIGINAL_REACHABLE")
            for x in range(3)]
        self.fixed_snapshot()
        w._fixed_x_export_state["complete"]=False
        del w.viewer._interactive_spray_records[1]
        return w

    def test_deleted_failed_waypoint_offers_fresh_analysis(self):
        w=self.deleted_route()
        self.messages.question.return_value=self.messages.Yes
        w._export_analysis_route_csv()
        w._analyse_fixed_x_trajectory.assert_called_once_with(export_after=True)
        w.viewer._export_interactive_trajectory_csv.assert_not_called()

    def test_deleted_route_can_still_export_csv_only(self):
        w=self.deleted_route()
        self.messages.question.return_value=self.messages.No
        self.assert_raw("fresh joint-path preflight")
        w._analyse_fixed_x_trajectory.assert_not_called()

    def test_revalidation_available_after_previous_snapshot_cleared(self):
        w=self.deleted_route()
        w._fixed_x_export_state=None
        self.messages.question.return_value=self.messages.Yes
        w._export_analysis_route_csv()
        w._analyse_fixed_x_trajectory.assert_called_once_with(export_after=True)
        w.viewer._export_interactive_trajectory_csv.assert_not_called()

    def test_same_incomplete_route_reports_unsolved_count_and_preflight_error(self):
        w=self.deleted_route()
        w._fixed_x_export_state.update(signature=route_signature(w.viewer._interactive_spray_records),
            unresolved_count=1,painting_plan_error="Acceleration limit exceeded")
        w._export_analysis_route_csv(offer_revalidation=False)
        reason=w.viewer._export_interactive_trajectory_csv.call_args.kwargs["unvalidated_reason"]
        self.assertIn("1 unsolved waypoints",reason)
        self.assertIn("Acceleration limit exceeded",reason)
        self.messages.question.assert_not_called()

    def test_failed_auto_reanalysis_never_prompts_in_a_loop(self):
        w=self.deleted_route()
        w._export_analysis_route_csv(offer_revalidation=False)
        self.messages.question.assert_not_called()
        w._analyse_fixed_x_trajectory.assert_not_called()
        self.assertIn("fresh joint-path preflight",
            w.viewer._export_interactive_trajectory_csv.call_args.kwargs["unvalidated_reason"])

    def apply_result(self, *, plan=True, restore=False, stopped=False, pending=True):
        w=self.deleted_route()
        w._export_after_fixed_x_analysis=pending
        w._reachability_fixed_x_tilt_setting=45.
        w._reachability_robot_transform_snapshot=np.eye(4)
        w._finish_operation_ui=Mock()
        w._refresh_recorded_spray_path_panel=Mock()
        w._refresh_workflow_ui=Mock()
        w.stage_completed={}
        w.status_bar=Mock()
        w.viewer._interactive_route_control_groups={}
        w.viewer._optimize_interactive_recorded_path.return_value=True
        dialog_module=types.ModuleType("ui.fixed_x_results_dialog")
        dialog=Mock()
        dialog.exec.return_value=2 if restore else 1
        dialog_module.FixedXResultsDialog=Mock(return_value=dialog)
        dialog_module.FixedXResultsDialog.RESTORE=2
        timer=Mock()
        candidate={"status":"JOINT_GEOMETRY_ONLY"} if plan else None
        result=dict(stopped=stopped,results=[
            dict(index=i,status="PASS",corrected=False,group_id=1) for i in range(2)],
            product_world_x_m=.59,pass_count=2,corrected_count=0,
            painting_plan=candidate,painting_plan_error=None if plan else "Acceleration limit exceeded")
        method=load_methods(APP/"app/main_window.py",{"_apply_fixed_x_result"},
            dict(copy=copy,QMessageBox=self.messages,STAGE_SPRAY_TRAJECTORY=3,
                 STAGE_SPRAY_SIMULATION=4,QTimer=timer))["_apply_fixed_x_result"]
        with patch.dict(sys.modules,{"ui.fixed_x_results_dialog":dialog_module}):
            method(w,result,w.viewer._interactive_spray_records)
        return w,timer,candidate,dialog_module

    def test_reanalysis_refreshes_snapshot_and_auto_exports_candidate(self):
        w,timer,candidate,dialog=self.apply_result()
        self.assertFalse(w._export_after_fixed_x_analysis)
        self.assertTrue(w._fixed_x_export_state["complete"])
        self.assertIn("CSV + joint-plan JSON ready", dialog.FixedXResultsDialog.call_args.args[0][-1])
        timer.singleShot.assert_called_once()
        timer.singleShot.call_args.args[1]()
        w.viewer._export_interactive_trajectory_csv.assert_called_once_with(painting_plan=candidate)

    def test_geometry_only_reanalysis_reports_real_preflight_error(self):
        w,timer,_,dialog=self.apply_result(plan=False)
        self.assertIn("CSV only",dialog.FixedXResultsDialog.call_args.args[0][-1])
        timer.singleShot.call_args.args[1]()
        self.assert_raw("Acceleration limit exceeded")
        self.messages.question.assert_not_called()

    def test_restore_cancels_pending_export(self):
        w,timer,_,_=self.apply_result(restore=True)
        self.assertIsNone(w._fixed_x_export_state)
        self.assertFalse(w._export_after_fixed_x_analysis)
        timer.singleShot.assert_not_called()

    def test_stop_cancels_pending_export(self):
        w,timer,_,_=self.apply_result(stopped=True)
        self.assertFalse(w._export_after_fixed_x_analysis)
        timer.singleShot.assert_not_called()

    def test_manual_reanalysis_also_refreshes_snapshot(self):
        w,timer,candidate,_=self.apply_result(pending=False)
        timer.singleShot.assert_not_called()
        w._export_analysis_route_csv()
        w.viewer._export_interactive_trajectory_csv.assert_called_once_with(painting_plan=candidate)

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

    def test_revalidated_remaining_route_writes_csv_and_matching_json(self):
        from core.trajectory_csv_transform import transform_csv_rows
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"remaining.csv"
            records=[dict(group_id=7,stroke_id=6,nozzle_point_product=[x,0.,0.],
                spray_direction_product=[0.,0.,1.],quaternion_product_xyzw=[0.,0.,0.,1.])
                for x in (100.,120.)]
            viewer=types.SimpleNamespace(_interactive_spray_records=records,
                _get_source_mm_factor=lambda:1.,_selected_robot_name="robot1",
                _robot_motion_settings={"painting_speed_mm_s":150.},
                recorded_path_status_label=Mock(),get_robot_product_transform=lambda:np.eye(4))
            plan=dict(status="JOINT_GEOMETRY_ONLY",sections=[
                dict(section=7,poses=[[.1,0.,0.,0.,0.,0.,1.],[.12,0.,0.,0.,0.,0.,1.]],
                     segments=[dict(kind="paint",positions=[[0.]*7,[.1]*7])])])
            self.dialog.getSaveFileName.return_value=(str(path),"")
            method=load_methods(APP/"ui/viewer_3d.py",{"_export_interactive_trajectory_csv"},
                dict(np=np,csv=csv,Rotation=Rotation,Path=Path,tempfile=tempfile,
                    QFileDialog=self.dialog,QMessageBox=self.messages,transform_csv_rows=transform_csv_rows)
                )["_export_interactive_trajectory_csv"]
            self.assertTrue(method(viewer,painting_plan=plan))
            companion=Path(str(path)+".plan.json")
            payload=json.loads(companion.read_text())
            self.assertEqual(payload["csv_sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(payload["sections"][0]["group_id"],"1")
            self.assertEqual(payload["painting_speed_mm_s"],150.)
            # A stale plan must not be persisted over a newly changed CSV.
            records[1]["nozzle_point_product"][0]=130.
            self.assertTrue(method(viewer,painting_plan=plan))
            self.assertFalse(companion.exists())
            self.assertIn("UNVALIDATED STATIC WAYPOINTS",self.messages.information.call_args.args[-1])
            self.assertIn("Exported poses differ",self.messages.information.call_args.args[-1])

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
