"""Headless simulations of the UI readiness handoff and model discovery."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/"openarmx-painting-robot"/"app"


def load_method(path, class_name, method, namespace):
    tree=ast.parse(path.read_text())
    group=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
    fn=next(n for n in group.body if isinstance(n,ast.FunctionDef) and n.name==method)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),namespace)
    return namespace[method]


class StandardRuntimeGateTests(unittest.TestCase):
    def test_fresh_check_even_with_cached_ready(self):
        generate=load_method(APP/"main_window.py","MainWindow","_generate_standard_waypoints",
                             {"STAGE_SPRAY_TRAJECTORY":3})
        window=SimpleNamespace(_operation_running=False,active_stage=3,current_mesh=object(),
            _source_unit_ready=lambda:True,selected_robot="robot1",viewer=SimpleNamespace(),
            _runtime_retry_busy=False,_workspace_runtime_ready=True,runtime_recovery_requested=Mock())
        generate(window)
        window.runtime_recovery_requested.emit.assert_called_once_with("standard_waypoints")

    def test_pending_standard_requests_workspace_verification(self):
        request=load_method(APP/"main.py","RuntimeReadinessMonitor","request_analysis",{})
        monitor=SimpleNamespace(stopping=False,window=SimpleNamespace(_operation_running=False,
            status_bar=Mock()),retry_worker=None,_begin_recovery=Mock())
        request(monitor,"standard_waypoints")
        self.assertEqual(monitor.pending_analysis,"standard_waypoints")
        monitor._begin_recovery.assert_called_once_with("workspace")

    def test_only_verified_result_opens_selection(self):
        for ready in (True,False):
            with self.subTest(ready=ready):
                message=Mock()
                complete=load_method(APP/"main.py","RuntimeReadinessMonitor","_retry_finished",
                                     {"QMessageBox":message})
                result={"workspace_ready":ready,"trajectory_ready":True,
                        "workspace_reason":"missing service","trajectory_reason":"ready"}
                worker=Mock(result=result)
                window=Mock(_operation_running=False)
                monitor=SimpleNamespace(stopping=False,window=window,retry_worker=worker,
                    pending_analysis="standard_waypoints",_publish=Mock())
                complete(monitor)
                if ready:
                    window._generate_standard_waypoints.assert_called_once_with(runtime_verified=True)
                    message.warning.assert_not_called()
                else:
                    window._generate_standard_waypoints.assert_not_called()
                    message.warning.assert_called_once()
                self.assertIsNone(monitor.pending_analysis)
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
