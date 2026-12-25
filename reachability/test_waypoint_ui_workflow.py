"""Headless tests of the UI's report and recorded-group selection handlers."""
import ast
import copy
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace, MethodType
from unittest.mock import Mock
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"openarmx-painting-robot"

def handler(filename,name,**namespace):
    tree=ast.parse((ROOT/filename).read_text())
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[method],type_ignores=[]),filename,"exec"),namespace)
    return namespace[name]

class WaypointUIWorkflowTests(unittest.TestCase):
    def test_atx_main_buttons_dispatch_without_active_recorder(self):
        pending=handler("app/main_window.py","_pending_atx_routes",STAGE_SPRAY_TRAJECTORY=3)
        save=handler("app/main_window.py","_save_interactive_spray_group")
        finish=handler("app/main_window.py","_finish_interactive_spray_path")
        mesh=object()
        window=SimpleNamespace(current_mesh=mesh,selected_robot="robot1",active_stage=3,
            _operation_running=False,_atx_handoff=dict(mesh=mesh,routes=[dict(group=1)]),
            viewer=SimpleNamespace(_interactive_spray_active=False),
            _commit_atx_handoff=Mock())
        window._pending_atx_routes=MethodType(pending,window)
        window._atx_applied_for_finish=MethodType(handler("app/main_window.py","_atx_applied_for_finish",STAGE_SPRAY_TRAJECTORY=3),window)
        window._atx_finish_available=MethodType(handler("app/main_window.py","_atx_finish_available"),window)
        save(window)
        window._commit_atx_handoff.assert_called_once_with()
        window._commit_atx_handoff.reset_mock()
        finish(window)
        window._commit_atx_handoff.assert_called_once_with(finish=True)
        window._commit_atx_handoff.reset_mock()
        window.current_mesh=object()
        save(window)
        finish(window)
        window._commit_atx_handoff.assert_not_called()

    def test_manual_side_opt_in_and_decline(self):
        box=SimpleNamespace(Yes=1,No=2,question=Mock(return_value=2))
        confirm=handler("app/main_window.py","_confirm_manual_side_optimization",QMessageBox=box)
        window=SimpleNamespace()
        self.assertFalse(confirm(window))
        self.assertEqual(box.question.call_args.args[-1],box.No)
        box.question.return_value=box.Yes
        self.assertTrue(confirm(window))
        availability=handler("app/main_window.py","_side_optimization_available",STAGE_SPRAY_TRAJECTORY=3)
        mesh=object()
        for robot in ("robot1","robot2","robot3"):
            window=SimpleNamespace(current_mesh=mesh,selected_robot=robot,active_stage=3,
                robot_settings={},world_robot_settings={},_atx_handoff=dict(mesh=mesh,robot=robot,
                    side_groups={1},manual_side_groups={1},catalogue={"manual_controls":True},
                    robot_settings={},world_settings={},availability={1:{"best_pass_count":3}}))
            self.assertTrue(availability(window))
            window._atx_handoff["applied_groups"]={1}
            self.assertFalse(availability(window))

    def test_atx_selection_uses_pose_runtime_not_motion_limits(self):
        pending=handler("app/main.py","_selection_pending")
        request=handler("app/main.py","request_analysis")
        finish=handler("app/main_window.py","_atx_runtime_finished")
        worker=Mock()
        window=SimpleNamespace(_operation_running=True,_standard_pending_worker=None,
            _atx_pending_worker=worker,status_bar=Mock(),
            _atx_stop=threading.Event(),_atx_progress=Mock(),
            _atx_failed=Mock(),_worker=None)
        monitor=SimpleNamespace(window=window,stopping=False,retry_worker=None,
            pending_analysis=None,_begin_recovery=Mock())
        monitor._selection_pending=MethodType(pending,monitor)
        request(monitor,"pose_x")
        monitor._begin_recovery.assert_called_once_with("trajectory")
        finish(window,dict(trajectory_ready=True,trajectory_reason="ready",workspace_ready=False),target="trajectory")
        worker.start.assert_called_once()

    def test_atx_worker_only_starts_when_trajectory_ready(self):
        finish=handler("app/main_window.py","_atx_runtime_finished")
        for ready,cancelled in ((True,False),(False,False),(True,True)):
            with self.subTest(ready=ready,cancelled=cancelled):
                worker=Mock(); event=threading.Event()
                if cancelled: event.set()
                window=SimpleNamespace(_atx_pending_worker=worker,
                    _atx_stop=event,_atx_progress=Mock(),
                    _atx_failed=Mock(),_worker=None)
                finish(window,dict(trajectory_ready=ready,trajectory_reason="test reason"))
                self.assertIsNone(window._atx_pending_worker)
                if ready and not cancelled:
                    worker.start.assert_called_once()
                    self.assertIs(window._worker,worker)
                else:
                    worker.start.assert_not_called()
                    worker.deleteLater.assert_called_once()
                    window._atx_failed.assert_called_once()
                finish(window,dict(trajectory_ready=True,trajectory_reason="late result"))
                self.assertEqual(worker.start.call_count,int(ready and not cancelled))

    def test_atx_cancel_destroys_pending_worker(self):
        cancel=handler("app/main_window.py","_cancel_atx")
        finish=handler("app/main_window.py","_atx_runtime_finished")
        worker=Mock()
        window=SimpleNamespace(_atx_pending_worker=worker,
            _atx_stop=threading.Event(),_atx_failed=Mock())
        cancel(window)
        self.assertTrue(window._atx_stop.is_set())
        worker.deleteLater.assert_called_once()
        finish(window,dict(trajectory_ready=True,trajectory_reason="late result"))
        worker.start.assert_not_called()

    def test_atx_recovery_result_dispatched_to_selected_worker(self):
        finish=handler("app/main.py","_retry_finished")
        worker=Mock(); worker.result=dict(trajectory_ready=True)
        window=SimpleNamespace(set_runtime_retry_busy=Mock(),
                               _atx_runtime_finished=Mock())
        monitor=SimpleNamespace(retry_worker=worker,stopping=False,
            pending_analysis="pose_x",window=window,_publish=Mock())
        finish(monitor)
        window._atx_runtime_finished.assert_called_once_with(worker.result,target="trajectory")
        self.assertIsNone(monitor.pending_analysis)

    def test_report_snapshot_survives_dialog_and_route_changes(self):
        remember=handler("app/main_window.py","_remember_standard_waypoint_report",copy=copy)
        refresh=handler("app/main_window.py","_refresh_standard_waypoint_report_button",
                        STAGE_SPRAY_TRAJECTORY=1,STAGE_SPRAY_SIMULATION=2)
        mesh=object()
        window=SimpleNamespace(current_mesh=mesh,active_stage=1,_operation_running=False,
            _standard_progress_log="Finished",standard_waypoint_report_button=Mock())
        window._refresh_standard_waypoint_report_button=MethodType(refresh,window)
        result=dict(world_x_groups={1:{"coverage_curve":[[.59,100,100,100,True]]}},
                    surface_groups={11:1,12:2},group_coverage={1:{},2:{}},strokes=[object()])
        report=["Group 1: 100%"]
        remember(window,mesh,result,report)
        snapshot=window._last_standard_waypoint_report
        report.clear()
        result["world_x_groups"][1]["coverage_curve"].clear()
        window._standard_progress_log="Different generation"
        self.assertEqual(snapshot["report"],("Group 1: 100%",))
        self.assertEqual(snapshot["progress_log"],"Finished")
        self.assertEqual(snapshot["group_ids"],("1","2"))
        self.assertEqual(snapshot["world_x_groups"]["1"]["coverage_curve"],[[.59,100,100,100,True]])
        self.assertNotIn("strokes",snapshot)
        window.standard_waypoint_report_button.setEnabled.assert_called_with(True)
        window.current_mesh=object()
        refresh(window)
        window.standard_waypoint_report_button.setEnabled.assert_called_with(False)

    def test_group_highlight_is_non_destructive_and_excludes_transfer(self):
        draw=handler("ui/viewer_3d.py","_draw_recorded_group_highlight",np=np,
                     pv=SimpleNamespace(PolyData=lambda points: points.copy()))
        select=handler("ui/viewer_3d.py","set_recorded_group_highlight")
        records=[dict(group_id=1,stroke_id=0,nozzle_point_world=[1,2,3]),
                 dict(group_id=2,stroke_id=1,nozzle_point_world=[4,5,6],surface_group_id=1),
                 dict(group_id=1,stroke_id=2,nozzle_point_world=[7,8,9]),
                 dict(group_id=1,stroke_id=2,nozzle_point_world=[9,9,9],spray_on=False)]
        original=copy.deepcopy(records)
        viewer=SimpleNamespace(_interactive_spray_records=records,plotter=Mock(),
                               _recorded_group_highlight_id=None,_recorded_group_highlight_actor=None)
        viewer._draw_recorded_group_highlight=MethodType(draw,viewer)
        select(viewer,1)
        call=viewer.plotter.add_mesh.call_args
        np.testing.assert_array_equal(call.args[0],[[1,2,3],[7,8,9]])
        self.assertFalse(call.kwargs["pickable"])
        actor=viewer._recorded_group_highlight_actor
        select(viewer,2)
        viewer.plotter.remove_actor.assert_called_with(actor,render=False)
        np.testing.assert_array_equal(viewer.plotter.add_mesh.call_args.args[0],[[4,5,6]])
        select(viewer,None)
        self.assertIsNone(viewer._recorded_group_highlight_actor)
        self.assertEqual(records,original)
        viewer._interactive_spray_records=[]
        select(viewer,1)
        self.assertIsNone(viewer._recorded_group_highlight_id)

    def test_recorded_list_selection_uses_recorded_group_id(self):
        select=handler("app/main_window.py","_on_recorded_spray_group_selected",
                       Qt=SimpleNamespace(UserRole=32))
        items=[SimpleNamespace(data=lambda role:1),SimpleNamespace(data=lambda role:2)]
        rows=[Mock(),Mock()]
        widget=SimpleNamespace(count=lambda:2,item=lambda i:items[i],
                               itemWidget=lambda item:rows[items.index(item)])
        window=SimpleNamespace(recorded_spray_group_list=widget,viewer=Mock())
        select(window,items[1])
        window.viewer.set_recorded_group_highlight.assert_called_with(2)
        rows[0].setProperty.assert_called_with("groupSelected",False)
        rows[1].setProperty.assert_called_with("groupSelected",True)
        select(window,None)
        window.viewer.set_recorded_group_highlight.assert_called_with(None)

if __name__=="__main__":
    unittest.main()
