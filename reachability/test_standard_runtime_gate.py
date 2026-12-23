"""Headless simulations of the UI readiness handoff and model discovery."""
import ast
import sys
import threading
import numpy as np
from pathlib import Path
from types import SimpleNamespace, MethodType
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/"openarmx-painting-robot"/"app"


def load_method(path, class_name, method, namespace):
    tree=ast.parse(path.read_text())
    group=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
    fn=next(n for n in group.body if isinstance(n,ast.FunctionDef) and n.name==method)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),namespace)
    return namespace[method]


class StandardRuntimeGateTests(unittest.TestCase):
    def test_selection_opens_immediately_even_without_runtime(self):
        for accepted in (True,False):
            with self.subTest(accepted=accepted):
                dialog=Mock()
                dialog.exec.return_value=1 if accepted else 0
                dialog.selected.return_value=[41]
                dialog.selected_methods.return_value={41:"planar_circle"}
                dialog.selected_painting_groups.return_value={41:2}
                selection=Mock(return_value=dialog)
                progress=Mock()
                worker=Mock()
                modules={
                    "ui.standard_waypoints_dialog":SimpleNamespace(StandardWaypointDialog=selection,
                        StandardProgressDialog=Mock(return_value=progress)),
                    "core.standard_waypoints":SimpleNamespace(generate_and_screen=Mock(),preview_world_camera=Mock()),
                    "ui.world_robot_settings":SimpleNamespace(_pose_matrix=Mock(),workspace_motion_settings=Mock()),
                }
                ns=dict(STAGE_SPRAY_TRAJECTORY=3, np=np, FACE_PAINTABLE_CANDIDATE=1,
                    MM_PER_UNIT={"mm":1}, QDialog=SimpleNamespace(Accepted=1), threading=threading,
                    _calculate_spray_footprint=lambda *_:{"included_angle_deg":40},
                    fixed_x_tilt_limit=lambda _:45, OperationWorker=Mock(return_value=worker))
                generate=load_method(APP/"main_window.py","MainWindow","_generate_standard_waypoints",ns)
                window=Mock(_operation_running=False,active_stage=3,selected_robot="robot1",
                    current_mesh=SimpleNamespace(vertices=[[0,0,0],[1,0,0],[0,1,0]],faces=[[0,1,2]]),
                    current_stage1_result={"patch_labels":[41]},current_stage2_result={"face_status_labels":[1]},
                    coordinate_unit="mm", world_robot_settings={"product_world_configured":True,"robots":{"robot1":{}}},
                    robot_settings={"painting_speed_mm_s":150,"waypoint_spacing_mm":5},
                    project_root=ROOT/"openarmx-painting-robot",_workspace_runtime_ready=False,
                    _runtime_retry_busy=True,_standard_pending_worker=None)
                window.viewer=Mock(_interactive_pending_spray_strokes=[],
                    _interactive_spray_stroke_input_poses=[],_interactive_spray_recording=False)
                window._get_current_spray_parameters.return_value={"sprayer_profile":{"standoff_mm":50}}
                with patch.dict(sys.modules,modules):
                    generate(window)
                selection.assert_called_once()
                dialog.exec.assert_called_once()
                window._standard_waypoints_failed.assert_not_called()
                worker.start.assert_not_called()
                if accepted:
                    progress.show.assert_called_once()
                    window.runtime_recovery_requested.emit.assert_called_once_with("standard_waypoints")
                    self.assertIs(window._standard_pending_worker,worker)
                    self.assertEqual(ns["OperationWorker"].call_args.kwargs["surface_groups"],{41:2})
                else:
                    window.runtime_recovery_requested.emit.assert_not_called()
                    self.assertIsNone(window._standard_pending_worker)

    def test_busy_selected_standard_request_starts_workspace_verification(self):
        request=load_method(APP/"main.py","RuntimeReadinessMonitor","request_analysis",{})
        monitor=SimpleNamespace(stopping=False,window=SimpleNamespace(_operation_running=True,
            _standard_pending_worker=Mock(),status_bar=Mock()),retry_worker=None,_begin_recovery=Mock())
        monitor._selection_pending=MethodType(load_method(APP/"main.py","RuntimeReadinessMonitor","_selection_pending",{}),monitor)
        request(monitor,"standard_waypoints")
        self.assertEqual(monitor.pending_analysis,"standard_waypoints")
        monitor._begin_recovery.assert_called_once_with("workspace")

    def test_recovery_can_start_during_standard_progress(self):
        factory=Mock()
        begin=load_method(APP/"main.py","RuntimeReadinessMonitor","_begin_recovery",
            {"RuntimeRetryWorker":factory,"QProcess":SimpleNamespace(ProcessState=SimpleNamespace(NotRunning=0))})
        window=Mock(_operation_running=True,_standard_pending_worker=Mock())
        monitor=SimpleNamespace(stopping=False,window=window,pending_analysis="standard_waypoints",
            retry_worker=None,runtime=Mock(),process=Mock(),watchdog=Mock(),_retry_finished=Mock())
        monitor.process.state.return_value=0
        monitor._selection_pending=MethodType(load_method(APP/"main.py","RuntimeReadinessMonitor","_selection_pending",{}),monitor)
        begin(monitor,"workspace")
        factory.return_value.start.assert_called_once()

    def test_retry_finished_delivers_result_during_standard_progress(self):
        complete=load_method(APP/"main.py","RuntimeReadinessMonitor","_retry_finished",{})
        for ready in (True,False):
            result={"workspace_ready":ready,"trajectory_ready":True,
                    "workspace_reason":"result","trajectory_reason":"ready"}
            worker=Mock(result=result)
            window=Mock(_operation_running=True)
            monitor=SimpleNamespace(stopping=False,window=window,retry_worker=worker,
                pending_analysis="standard_waypoints",_publish=Mock())
            complete(monitor)
            window._standard_runtime_finished.assert_called_once_with(result)
            self.assertIsNone(monitor.pending_analysis)
            worker.deleteLater.assert_called_once()

    def test_only_verified_uncancelled_job_starts(self):
        finish=load_method(APP/"main_window.py","MainWindow","_standard_runtime_finished",{})
        for ready,cancelled in ((True,False),(False,False),(True,True)):
            with self.subTest(ready=ready,cancelled=cancelled):
                worker=Mock()
                event=threading.Event()
                if cancelled: event.set()
                window=Mock(_standard_pending_worker=worker,_standard_cancel_event=event)
                finish(window,{"workspace_ready":ready,"workspace_reason":"result"})
                self.assertIsNone(window._standard_pending_worker)
                if ready and not cancelled:
                    worker.start.assert_called_once()
                    self.assertIs(window._worker,worker)
                    window._standard_waypoints_failed.assert_not_called()
                else:
                    worker.start.assert_not_called()
                    worker.deleteLater.assert_called_once()
                    window._standard_waypoints_failed.assert_called_once()
                finish(window,{"workspace_ready":True,"workspace_reason":"late response"})
                self.assertEqual(worker.start.call_count,int(ready and not cancelled))

    def test_cancel_pending_job_ignores_late_ready(self):
        cancel=load_method(APP/"main_window.py","MainWindow","_cancel_standard_waypoints",{})
        finish=load_method(APP/"main_window.py","MainWindow","_standard_runtime_finished",{})
        worker=Mock()
        window=Mock(_standard_pending_worker=worker,_standard_cancel_event=threading.Event())
        cancel(window)
        self.assertTrue(window._standard_cancel_event.is_set())
        self.assertIsNone(window._standard_pending_worker)
        finish(window,{"workspace_ready":True,"workspace_reason":"late response"})
        worker.start.assert_not_called()
        worker.deleteLater.assert_called_once()

    def test_numerical_model_graph_is_unique_and_has_parameter_service(self):
        path=ROOT/"reachability"/"Standard_Workspace.py"
        tree=ast.parse(path.read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="require_unique_model")
        ns={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),ns)
        require=ns["require_unique_model"]
        for count in (0,2):
            with self.assertRaisesRegex(RuntimeError,"exactly one"):
                require({"move_group_count":count,"services":["/move_group/get_parameters"]})
        with self.assertRaisesRegex(RuntimeError,"unavailable"):
            require({"move_group_count":1,"services":[]})
        require({"move_group_count":1,"services":["/move_group/get_parameters"]})


if __name__=="__main__":
    unittest.main()
