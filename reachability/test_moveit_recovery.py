"""ROS-independent tests of bounded startup recovery and one-click analysis."""
import ast
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "openarmx-painting-robot"
sys.path.insert(0, str(APP))
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime


def methods(file, names, namespace):
    nodes = [n for n in ast.walk(ast.parse(file.read_text()))
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), namespace)
    return {name: namespace[name] for name in names}


def ready(trajectory=True, workspace=True):
    return dict(trajectory_ready=trajectory, workspace_ready=workspace,
                trajectory_reason="Ready" if trajectory else "No global /move_group found.",
                workspace_reason="Ready" if workspace else "Workspace unavailable")


class StartupSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.runtime = Robot1ReachabilityRuntime(Path(self.folder.name))
        self.runtime.log_path = Path(self.folder.name) / "launch.log"
        self.bad = self.runtime.blocked("No global /move_group found.")

    def test_slow_startup_waits_for_readiness_instead_of_restarting(self):
        r = self.runtime
        with patch.object(r,"readiness",side_effect=[self.bad,self.bad,self.bad,ready()]), \
             patch.object(r,"start",return_value="started") as start, \
             patch.object(r,"owns_running_runtime",return_value=True), \
             patch.object(r,"stop") as stop:
            self.assertTrue(r.ensure_ready(poll_interval_s=0)["trajectory_ready"])
            start.assert_called_once()
            stop.assert_not_called()

    def test_child_crash_relaunches_once_then_recovers(self):
        r = self.runtime
        with patch.object(r,"readiness",side_effect=[self.bad,self.bad,ready()]), \
             patch.object(r,"start",return_value="started") as start, \
             patch.object(r,"owns_running_runtime",return_value=False), \
             patch.object(r,"launch_diagnostic",return_value="MoveIt exited 1"), \
             patch.object(r,"stop") as stop:
            self.assertTrue(r.ensure_ready(poll_interval_s=0)["trajectory_ready"])
            self.assertEqual(start.call_count,2)
            stop.assert_not_called()

    def test_running_but_unverified_launch_is_never_restarted(self):
        r=self.runtime
        with patch.object(r,"readiness",return_value=self.bad), \
             patch.object(r,"start",return_value="started") as start, \
             patch.object(r,"owns_running_runtime",return_value=True), \
             patch.object(r,"launch_diagnostic",return_value="MoveIt failed to initialize"), \
             patch.object(r,"stop") as stop:
            result=r.ensure_ready(startup_timeout_s=0,poll_interval_s=0)
            self.assertFalse(result["trajectory_ready"])
            start.assert_called_once()
            stop.assert_not_called()
            self.assertIn("retained",result["trajectory_reason"])
            self.assertIn("failed to initialize",result["trajectory_reason"])

    def test_confirmed_child_crash_restarts_only_owned_launch(self):
        r=self.runtime
        with patch.object(r,"readiness",side_effect=[self.bad,self.bad,ready()]), \
             patch.object(r,"start",return_value="started") as start, \
             patch.object(r,"owns_running_runtime",return_value=True), \
             patch.object(r,"move_group_child_failed",return_value=True), \
             patch.object(r,"launch_diagnostic",return_value="MoveIt child exited"), \
             patch.object(r,"stop") as stop:
            self.assertTrue(r.ensure_ready(poll_interval_s=0)["trajectory_ready"])
            self.assertEqual(start.call_count,2)
            stop.assert_called_once()

    def test_duplicate_report_never_restarts_live_owned_launch(self):
        r=self.runtime
        with patch.object(r,"readiness",return_value=r.blocked("2 global /move_group nodes found; resolve duplicate nodes.")), \
             patch.object(r,"owns_running_runtime",return_value=True), \
             patch.object(r,"start") as start,patch.object(r,"stop") as stop:
            result=r.ensure_ready()
            self.assertFalse(result["trajectory_ready"])
            self.assertIn("not restarted",result["trajectory_reason"])
            start.assert_not_called()
            stop.assert_not_called()

    def test_external_partial_runtime_never_stopped_or_duplicated(self):
        r=self.runtime
        with patch.object(r,"readiness",return_value=self.bad), \
             patch.object(r,"start",return_value="already_available") as start, \
             patch.object(r,"owns_running_runtime",return_value=False), \
             patch.object(r,"stop") as stop:
            self.assertFalse(r.ensure_ready(startup_timeout_s=0)["trajectory_ready"])
            start.assert_called_once()
            stop.assert_not_called()

    def test_external_duplicates_never_stopped_or_launched(self):
        r=self.runtime
        with patch.object(r,"readiness",return_value=r.blocked("2 global /move_group nodes found; resolve duplicate nodes.")), \
             patch.object(r,"owns_running_runtime",return_value=False), \
             patch.object(r,"start") as start,patch.object(r,"stop") as stop:
            result=r.ensure_ready()
            self.assertFalse(result["trajectory_ready"])
            self.assertIn("External ROS nodes were left untouched",result["trajectory_reason"])
            start.assert_not_called()
            stop.assert_not_called()

    def test_workspace_limitation_does_not_restart_healthy_trajectory_runtime(self):
        r=self.runtime
        with patch.object(r,"readiness",return_value=ready(workspace=False)), \
             patch.object(r,"start") as start,patch.object(r,"stop") as stop:
            result=r.ensure_ready(target="workspace")
            self.assertTrue(result["trajectory_ready"])
            self.assertFalse(result["workspace_ready"])
            start.assert_not_called()
            stop.assert_not_called()

    def test_cancelled_worker_never_starts_launch(self):
        r=self.runtime
        event=threading.Event()
        event.set()
        with patch.object(r,"start") as start:
            self.assertFalse(r.ensure_ready(cancel_event=event)["trajectory_ready"])
            start.assert_not_called()

    def test_dead_move_group_child_is_detected_even_with_live_launch_parent(self):
        r=self.runtime
        old=b"[ERROR] [move_group-1]: process has died\n"
        r.log_path.write_bytes(old+b"Starting new launch\n")
        r._launch_log_offset=len(old)
        r._process=types.SimpleNamespace(poll=lambda:None)
        self.assertFalse(r.move_group_child_failed())
        with r.log_path.open("ab") as stream:
            stream.write(b"[ERROR] [move_group-3]: process has died [pid 12345]\n")
        self.assertTrue(r.move_group_child_failed())

    def test_log_only_reports_current_launch(self):
        r=self.runtime
        previous=b"[ERROR] Old error\n"
        r.log_path.write_bytes(previous+b"[ERROR] Current launch failed\n")
        r._launch_log_offset=len(previous)
        r._process=types.SimpleNamespace(poll=lambda:1)
        detail=r.launch_diagnostic()
        self.assertIn("Current launch failed",detail)
        self.assertIn("exit code 1",detail)
        self.assertNotIn("Old error",detail)

    def test_configured_domain_is_reasserted_after_sourcing(self):
        with patch.dict(os.environ,{"ROS_DOMAIN_ID":"25"}):
            command=self.runtime.probe_command()
            self.assertIn("export ROS_DOMAIN_ID=25",command)
            self.assertGreater(command.index("export ROS_DOMAIN_ID"),command.rindex("source "))
            self.assertIn("exec /usr/bin/python3", command)

    def test_actual_client_subprocess_sources_ros_and_keeps_domain(self):
        r=self.runtime
        r.ros_setup=Path(self.folder.name)/"ros setup.bash"
        r.install_setup=Path(self.folder.name)/"workspace setup.bash"
        r.ros_setup.write_text("export TEST_ROS_READY=yes\nexport ROS_DOMAIN_ID=99\n")
        r.install_setup.write_text("export TEST_WORKSPACE_READY=yes\n")
        with patch.dict(os.environ,{"ROS_DOMAIN_ID":"25"}):
            command=r.sourced_command([sys.executable,"-c",
                "import os; print(os.environ['ROS_DOMAIN_ID'], os.environ['TEST_ROS_READY'], os.environ['TEST_WORKSPACE_READY'])"])
            result=subprocess.run(command,check=True,text=True,capture_output=True)
        self.assertEqual(result.stdout.strip(),"25 yes yes")

    def test_diagnostic_is_not_duplicated(self):
        r=self.runtime
        r._last_startup_failure="MoveIt exited 1"
        result=r.with_launch_diagnostic(self.bad)
        self.assertEqual(r.with_launch_diagnostic(result),result)


class DiscoveryGraceTests(unittest.TestCase):
    def test_normal_graph_does_not_wait_for_grace_period(self):
        from Robot1_Readiness import discover, COMMON_SERVICES
        graph = dict(move_group_count=1,services=list(COMMON_SERVICES))
        executor=Mock()
        with patch("Robot1_Readiness.graph_snapshot",return_value=graph), \
             patch("Robot1_Readiness.time.monotonic",side_effect=[0,2]):
            self.assertEqual(discover(object(),executor),graph)
        executor.spin_once.assert_not_called()

    def test_delayed_graph_is_rechecked_using_same_probe_node(self):
        from Robot1_Readiness import discover, COMMON_SERVICES
        node=object()
        missing=dict(move_group_count=0,services=[])
        graph=dict(move_group_count=1,services=list(COMMON_SERVICES))
        executor=Mock()
        with patch("Robot1_Readiness.graph_snapshot",side_effect=[missing,graph]) as snapshot, \
             patch("Robot1_Readiness.time.monotonic",side_effect=[0,2,2,2,2]):
            self.assertEqual(discover(node,executor),graph)
        self.assertTrue(all(c.args==(node,) for c in snapshot.call_args_list))
        executor.spin_once.assert_called_once()

class AnalysisButtonTests(unittest.TestCase):
    def test_buttons_stay_clickable_even_when_runtime_is_not_ready(self):
        fn=methods(APP/"app/main_window.py",{"_refresh_analysis_buttons"},{"STAGE_SPRAY_SIMULATION":4})
        w=types.SimpleNamespace(viewer=types.SimpleNamespace(_interactive_spray_records=[{},{}]),
            active_stage=4,_operation_running=False,selected_robot="robot1",
            _trajectory_runtime_ready=False,_workspace_runtime_ready=False,_runtime_retry_busy=False,
            analyse_trajectory_button=Mock(),analyse_trajectory_2_button=Mock(),
            analyse_workspace_button=Mock(),runtime_retry_button=Mock())
        fn["_refresh_analysis_buttons"](w)
        w.analyse_trajectory_button.setEnabled.assert_called_once_with(True)
        w.analyse_trajectory_2_button.setEnabled.assert_called_once_with(True)
        w.analyse_workspace_button.setEnabled.assert_called_once_with(True)

    def test_clicked_analysis_queues_without_invoking_planner(self):
        import copy
        fn=methods(APP/"app/main_window.py",{"_analyse_interactive_trajectory"},
                   {"STAGE_SPRAY_SIMULATION":4,"copy":copy,"QMessageBox":Mock()})
        w=types.SimpleNamespace(viewer=types.SimpleNamespace(_interactive_spray_records=[{},{}]),
            active_stage=4,_operation_running=False,current_mesh=object(),
            _source_unit_ready=lambda:True,_runtime_retry_busy=False,_trajectory_runtime_ready=False,
            runtime_recovery_requested=Mock())
        fn["_analyse_interactive_trajectory"](w,fixed_x=True)
        w.runtime_recovery_requested.emit.assert_called_once_with("fixed_x")

    def test_export_revalidation_preserves_intent_during_runtime_recovery(self):
        import copy
        fn=methods(APP/"app/main_window.py",{"_analyse_interactive_trajectory"},
                   {"STAGE_SPRAY_SIMULATION":4,"copy":copy,"QMessageBox":Mock()})
        w=types.SimpleNamespace(viewer=types.SimpleNamespace(_interactive_spray_records=[{},{}]),
            active_stage=4,_operation_running=False,current_mesh=object(),
            _source_unit_ready=lambda:True,_runtime_retry_busy=False,_trajectory_runtime_ready=False,
            runtime_recovery_requested=Mock())
        fn["_analyse_interactive_trajectory"](w,fixed_x=True,export_after=True)
        w.runtime_recovery_requested.emit.assert_called_once_with("fixed_x_export")
        fn=methods(APP/"app/main.py",{"_retry_finished"},{"QMessageBox":Mock()})
        w=Mock();w._operation_running=False
        m=types.SimpleNamespace(retry_worker=types.SimpleNamespace(result=ready(),deleteLater=Mock()),
            stopping=False,pending_analysis="fixed_x_export",window=w,_publish=Mock())
        fn["_retry_finished"](m)
        w._analyse_fixed_x_trajectory.assert_called_once_with(export_after=True)

    def test_recovery_resumes_queued_analysis_only_when_ready(self):
        fn=methods(APP/"app/main.py",{"_retry_finished"},{"QMessageBox":Mock()})
        for result, expected in ((ready(),True),(ready(False,False),False)):
            w=Mock();w._operation_running=False
            m=types.SimpleNamespace(retry_worker=types.SimpleNamespace(result=result,deleteLater=Mock()),
                stopping=False,pending_analysis="fixed_x",window=w,_publish=Mock())
            fn["_retry_finished"](m)
            self.assertIsNone(m.pending_analysis)
            self.assertEqual(w._analyse_fixed_x_trajectory.called,expected)


if __name__=="__main__":
    unittest.main()
