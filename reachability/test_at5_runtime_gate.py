"""AT5 GUI/runtime handoff regression tests, without ROS or Qt."""
import ast
import copy
from pathlib import Path
import sys
import threading
from types import SimpleNamespace, MethodType
import unittest
from unittest.mock import Mock, patch
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOW=HERE/'main_window.py' if (HERE/'main_window.py').exists() else HERE.parent/'openarmx-painting-robot/app/main_window.py'
MAIN=HERE/'runtime_app_main.py' if (HERE/'runtime_app_main.py').exists() else HERE.parent/'openarmx-painting-robot/app/main.py'


def method(path,cls,name,ns=None):
    ns={} if ns is None else ns
    tree=ast.parse(path.read_text())
    group=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    fn=next(n for n in group.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]


class AT5RuntimeGateTests(unittest.TestCase):
    def test_csv_selection_and_exact_job_preserved(self):
        for robot in ('robot1','robot2','robot3'):
            for accepted in (False,True):
                with self.subTest(robot=robot,accepted=accepted):
                    files=['first.csv','second.csv']; worker=Mock();run=Mock()
                    file_dialog=Mock();file_dialog.getOpenFileNames.return_value=(files,'CSV')
                    message=Mock(Yes=1,No=2);message.question.return_value=1 if accepted else 2
                    factory=Mock(return_value=worker)
                    ns=dict(QFileDialog=file_dialog,QMessageBox=message,copy=copy,np=np,threading=threading,
                            QDialog=Mock(),QVBoxLayout=Mock(),QLabel=Mock(),QPlainTextEdit=Mock(),
                            QPushButton=Mock(),OperationWorker=factory)
                    select=method(WINDOW,'MainWindow','_analyse_trajectory_5',ns)
                    window=Mock(_operation_running=False,selected_robot=robot,_runtime_retry_busy=True,
                                _trajectory_runtime_ready=False,_at5_pending_worker=None,
                                current_mesh=SimpleNamespace(vertices=[[0,0,0]],faces=[[0,0,0]]),
                                coordinate_unit='mm',world_robot_settings={'robots':{robot:{}}},project_root=HERE)
                    window._get_selected_robot_product_transform.return_value=np.eye(4)
                    modules={'core.trajectory_5':SimpleNamespace(run_at5=run),
                             'core.trajectory_reachability':SimpleNamespace(_unit_scale_to_meters=lambda _:0.001),
                             'ui.world_robot_settings':SimpleNamespace(_pose_matrix=lambda _:np.eye(4),
                                workspace_motion_settings=lambda _:dict(workspace_conveyor_speed_mm_s=30.,
                                    workspace_x_min_m=0.,workspace_x_max_m=2.))}
                    with patch.dict(sys.modules,modules):select(window)
                    file_dialog.getOpenFileNames.assert_called_once()
                    message.warning.assert_not_called()
                    if not accepted:
                        factory.assert_not_called();window.runtime_recovery_requested.emit.assert_not_called()
                    else:
                        self.assertIs(factory.call_args.args[1],files)
                        self.assertEqual(factory.call_args.kwargs['robot_name'],robot)
                        if robot=='robot1':
                            self.assertIs(window._at5_pending_worker,worker)
                            window.runtime_recovery_requested.emit.assert_called_once_with('at5')
                            worker.start.assert_not_called()
                        else:
                            self.assertIs(window._worker,worker)
                            window.runtime_recovery_requested.emit.assert_not_called()
                            worker.start.assert_called_once()

    def test_monitor_accepts_pending_busy_operation_and_reuses_retry(self):
        request=method(MAIN,'RuntimeReadinessMonitor','request_analysis')
        for existing in (None,Mock()):
            monitor=SimpleNamespace(stopping=False,window=SimpleNamespace(_operation_running=True,
                _at5_pending_worker=Mock(),status_bar=Mock()),retry_worker=existing,_begin_recovery=Mock())
            monitor._selection_pending=MethodType(method(MAIN,'RuntimeReadinessMonitor','_selection_pending'),monitor)
            request(monitor,'at5')
            self.assertEqual(monitor.pending_analysis,'at5')
            if existing is None:monitor._begin_recovery.assert_called_once_with('trajectory')
            else:monitor._begin_recovery.assert_not_called()

    def test_monitor_completion_returns_to_at5_only(self):
        complete=method(MAIN,'RuntimeReadinessMonitor','_retry_finished')
        for ready in (True,False):
            result={'trajectory_ready':ready,'trajectory_reason':'result','workspace_ready':False}
            worker=Mock(result=result);window=Mock(_operation_running=True)
            monitor=SimpleNamespace(stopping=False,window=window,retry_worker=worker,
                                    pending_analysis='at5',_publish=Mock())
            complete(monitor)
            window._at5_runtime_finished.assert_called_once_with(result)
            window._analyse_interactive_trajectory.assert_not_called()
            self.assertIsNone(monitor.pending_analysis)
            worker.deleteLater.assert_called_once()

    def test_only_ready_uncancelled_pending_job_starts_once(self):
        finish=method(WINDOW,'MainWindow','_at5_runtime_finished')
        for ready,cancelled in ((True,False),(False,False),(True,True)):
            with self.subTest(ready=ready,cancelled=cancelled):
                worker=Mock();event=threading.Event()
                if cancelled:event.set()
                window=Mock(_at5_pending_worker=worker,_reachability_stop_event=event)
                finish(window,{'trajectory_ready':ready,'trajectory_reason':'diagnostic'})
                self.assertIsNone(window._at5_pending_worker)
                self.assertEqual(worker.start.call_count,int(ready and not cancelled))
                if ready and not cancelled:
                    self.assertIs(window._worker,worker);window._on_at5_failed.assert_not_called()
                else:
                    worker.deleteLater.assert_called_once();window._on_at5_failed.assert_called_once()
                finish(window,{'trajectory_ready':True})
                self.assertEqual(worker.start.call_count,int(ready and not cancelled))

    def test_stop_pending_job_ignores_late_ready(self):
        stop=method(WINDOW,'MainWindow','_request_stop_interactive_trajectory_analysis')
        finish=method(WINDOW,'MainWindow','_at5_runtime_finished')
        worker=Mock();event=threading.Event()
        window=Mock(_at5_pending_worker=worker,_reachability_stop_event=event)
        stop(window)
        self.assertTrue(event.is_set());self.assertIsNone(window._at5_pending_worker)
        worker.deleteLater.assert_called_once();window._on_at5_failed.assert_called_once()
        finish(window,{'trajectory_ready':True})
        worker.start.assert_not_called()

if __name__=='__main__':unittest.main()
