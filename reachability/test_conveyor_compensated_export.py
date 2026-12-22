"""Exercise real UI export callbacks headlessly, without Qt, VTK or ROS."""
import ast
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.trajectory_4 import save_at4_csv


def methods(names, **namespace):
    path=ROOT/"openarmx-painting-robot/app/main_window.py"
    tree=ast.parse(path.read_text(encoding="utf-8"))
    selected=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(selected)==len(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),"exec"),namespace)
    return {name:namespace[name] for name in names}


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory=Path(self.tmp.name)
        self.messages=Mock(Yes=1,No=2)
        self.dialog=Mock()
        self.dialog.getExistingDirectory.return_value=str(self.directory)
        self.motion={"workspace_conveyor_speed_mm_s":30.}
        self.ui=types.ModuleType("ui.world_robot_settings")
        self.ui.workspace_motion_settings=lambda _:dict(self.motion)
        self.confirmed=types.ModuleType("core.confirmed_world_x")
        self.confirmed.export_group_jobs=Mock(return_value=self.directory)
        funcs=methods({"_export_confirmed_x_jobs","_on_at4_complete","_on_at4_failed"},
                      QMessageBox=self.messages,QFileDialog=self.dialog,Path=Path)
        self.window=type("Window",(),funcs)()
        w=self.window
        w.current_mesh=object()
        w._confirmed_x_snapshot=lambda:("snapshot",)
        w._confirmed_x_export_state=dict(mesh=w.current_mesh,snapshot=w._confirmed_x_snapshot(),report={})
        w.robot_settings={"painting_speed_mm_s":150.}
        w.coordinate_unit="mm"
        w._analyse_trajectory_4=Mock()
        w._append_reachability_log=Mock()
        w._finish_operation_ui=Mock()
        w._reachability_stop_event=threading.Event()
        w.world_robot_settings={}
        w._at4_context=(w.current_mesh,w._confirmed_x_snapshot(),dict(self.motion),self.directory)
        self.data=b"at4_time_s,product_world_x_m,spray_on\n0,0.59,0\n"
        self.result=dict(phases=[],csv=self.data)
        self.moving=self.directory/"robot1_conveyor_compensated.csv"
        self.stationary=self.directory/"stationary.csv"
        self.stationary.write_bytes(b"stationary")
        self.plan=self.directory/"stationary.csv.plan.json"
        self.plan.write_bytes(b"joint plan")

    def test_stationary_export_offers_moving_analysis_in_same_directory(self):
        with patch.dict(sys.modules,{"core.confirmed_world_x":self.confirmed}):
            self.assertTrue(self.window._export_confirmed_x_jobs())
        self.confirmed.export_group_jobs.assert_called_once()
        self.window._analyse_trajectory_4.assert_called_once_with(export_directory=self.directory)
        self.assertFalse(self.moving.exists())

    def test_export_cancelled_does_not_launch_analysis(self):
        self.dialog.getExistingDirectory.return_value=""
        with patch.dict(sys.modules,{"core.confirmed_world_x":self.confirmed}):
            self.assertFalse(self.window._export_confirmed_x_jobs())
        self.window._analyse_trajectory_4.assert_not_called()

    def complete(self):
        with patch.dict(sys.modules,{"ui.world_robot_settings":self.ui}):
            self.window._on_at4_complete(self.result)

    def assert_stationary_unchanged(self):
        self.assertEqual(self.stationary.read_bytes(),b"stationary")
        self.assertEqual(self.plan.read_bytes(),b"joint plan")

    def test_pass_adds_one_csv_without_controller_companion(self):
        self.complete()
        self.assertEqual(self.moving.read_bytes(),self.data)
        self.assertFalse(Path(str(self.moving)+".plan.json").exists())
        self.dialog.getSaveFileName.assert_not_called()
        self.window._finish_operation_ui.assert_called_once_with(True)
        self.assert_stationary_unchanged()

    def test_cancelled_moving_analysis_leaves_stationary_files(self):
        self.window._reachability_stop_event.set()
        self.complete()
        self.assertFalse(self.moving.exists())
        self.assert_stationary_unchanged()
        self.window._finish_operation_ui.assert_called_once_with(False)

    def test_changed_conveyor_settings_block_export(self):
        self.motion["workspace_conveyor_speed_mm_s"]=40.
        self.complete()
        self.assertFalse(self.moving.exists())
        self.assert_stationary_unchanged()

    def test_failed_moving_analysis_leaves_stationary_files(self):
        self.window._on_at4_failed("No complete moving schedule")
        self.assertFalse(self.moving.exists())
        self.assert_stationary_unchanged()

    def test_original_manual_at4_save_dialog_still_used(self):
        w=self.window
        w._at4_context=(*w._at4_context[:3],None)
        self.messages.question.return_value=self.messages.Yes
        other=self.directory/"manual.csv"
        self.dialog.getSaveFileName.return_value=(str(other),"CSV")
        self.complete()
        self.assertEqual(other.read_bytes(),self.data)
        self.assertFalse(self.moving.exists())


if __name__=="__main__": unittest.main()
