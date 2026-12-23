"""ROS/Qt-independent regression tests for startup readiness and runtime ownership."""
import json
import fcntl
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from Robot1_Readiness import evaluate, graph_snapshot, JOINTS, PARAM_PREFIX, TRAJECTORY_SERVICES
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.graph={"move_group_count":1,"services":sorted(TRAJECTORY_SERVICES)}
        self.params={"robot_description":"<robot/>"}
        for joint in JOINTS:
            for kind,value in (("velocity",3.),("acceleration",2.)):
                self.params[PARAM_PREFIX+joint+f".has_{kind}_limits"]=True
                self.params[PARAM_PREFIX+joint+f".max_{kind}"]=value
        self.state={j:0. for j in JOINTS}

    def test_verified_common_data_and_discovered_planning_services(self):
        result=evaluate(self.graph,self.params,self.state)
        self.assertTrue(result["trajectory_ready"])
        self.assertTrue(result["workspace_ready"])

    def test_discovery_alone_is_not_ready(self):
        result=evaluate(self.graph)
        self.assertFalse(result["trajectory_ready"])
        self.assertFalse(result["workspace_ready"])

    def test_missing_acceleration_does_not_disable_legacy_analysis(self):
        self.params[PARAM_PREFIX+JOINTS[0]+".has_acceleration_limits"]=False
        result=evaluate(self.graph,self.params,self.state)
        self.assertTrue(result["trajectory_ready"])
        self.assertFalse(result["workspace_ready"])
        self.assertIn("acceleration",result["workspace_reason"])

    def test_missing_planner_blocks_trajectory_but_not_read_only_workspace(self):
        self.graph["services"].remove("/compute_cartesian_path")
        result=evaluate(self.graph,self.params,self.state)
        self.assertFalse(result["trajectory_ready"])
        self.assertTrue(result["workspace_ready"])

    def test_duplicate_global_move_group_blocks_both(self):
        self.graph["move_group_count"]=2
        result=evaluate(self.graph,self.params,self.state)
        self.assertFalse(result["trajectory_ready"])
        self.assertFalse(result["workspace_ready"])
        self.assertIn("duplicate",result["trajectory_reason"])

    def test_bad_state_or_joint_limit_blocks_both(self):
        self.state[JOINTS[0]]=float("nan")
        self.assertFalse(evaluate(self.graph,self.params,self.state)["trajectory_ready"])
        self.state[JOINTS[0]]=0.
        self.params[PARAM_PREFIX+JOINTS[0]+".max_velocity"]=0.
        self.assertFalse(evaluate(self.graph,self.params,self.state)["workspace_ready"])

    def test_namespaced_duplicate_nodes_do_not_count_as_robot1_duplicates(self):
        node=SimpleNamespace(
            get_node_names_and_namespaces=lambda:[("move_group","/"),("move_group","/robot2"),("move_group","/robot2")],
            get_service_names_and_types=lambda:[("/compute_ik",["type"])])
        self.assertEqual(graph_snapshot(node)["move_group_count"],1)


class RuntimeOwnershipTests(unittest.TestCase):
    def make_runtime(self, directory):
        runtime=Robot1ReachabilityRuntime(Path(directory))
        runtime.ros_setup=Path(directory)/"ros_setup.bash"
        runtime.ros_setup.touch()
        runtime.install_setup=Path(directory)/"install_setup.bash"
        runtime.install_setup.touch()
        runtime.log_path=Path(directory)/"log"
        runtime.launch_lock_path=Path(directory)/"launch.lock"
        return runtime

    @staticmethod
    def discovery(count, services):
        return SimpleNamespace(returncode=0,stdout=("ROBOT1_READINESS_JSON="+json.dumps(
            {"move_group_count":count,"services":services})).encode(),stderr=b"")

    def test_existing_partial_runtime_is_not_duplicated(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=self.discovery(1,[])),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertEqual(runtime.start(),"already_available")
                launch.assert_not_called()
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=self.discovery(0,["/compute_ik"])),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertEqual(runtime.start(),"already_available")
                launch.assert_not_called()

    def test_discovery_failure_does_not_launch_duplicate(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=SimpleNamespace(returncode=1,stdout=b"",stderr=b"error")),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                with self.assertRaisesRegex(RuntimeError,"discovery failed"):
                    runtime.start()
                launch.assert_not_called()

    def test_duplicate_global_runtime_not_reused_or_launched(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=self.discovery(2,[])),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                with self.assertRaisesRegex(RuntimeError,"Multiple global"):
                    runtime.start()
                launch.assert_not_called()

    def test_empty_graph_launches_existing_dedicated_runtime(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=self.discovery(0,[])),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertEqual(runtime.start(),"started")
                self.assertIn("robot1_reachability.launch.py",launch.call_args.args[0][-1])
                launch.return_value.poll.return_value=0
                runtime.stop()

    def test_two_apps_cannot_launch_before_discovery(self):
        # Real child processes inherit the locked fd. Once the first process
        # exits, its GUI may remain alive without retaining the launch slot.
        with TemporaryDirectory() as d:
            first=self.make_runtime(d)
            second=self.make_runtime(d)
            original_popen=subprocess.Popen
            def harmless_child(*args, **kwargs):
                return original_popen([sys.executable,"-c","import time; time.sleep(30)"], **kwargs)
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=self.discovery(0,[])), \
                 patch("core.robot1_reachability_runtime.subprocess.Popen",side_effect=harmless_child) as launch:
                try:
                    self.assertEqual(first.start(),"started")
                    self.assertEqual(second.start(),"launch_slot_busy")
                    launch.assert_called_once()
                    first._process.terminate()
                    first._process.wait(timeout=5)
                    self.assertEqual(second.start(),"started")
                    self.assertEqual(launch.call_count,2)
                finally:
                    first.stop()
                    second.stop()

    def test_graph_change_after_launch_lock_reuses_external(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch.object(runtime,"_probe",side_effect=[
                    {"move_group_count":0,"services":[]},
                    {"move_group_count":1,"services":[]}]), \
                 patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertEqual(runtime.start(),"already_available")
                launch.assert_not_called()
                with runtime.launch_lock_path.open("r+") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def ready():
        return dict(trajectory_ready=True,workspace_ready=True,
                    trajectory_reason="Ready",workspace_reason="Ready")

    def test_ensure_ready_waits_for_slow_external_runtime(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            missing=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"readiness",side_effect=[missing,missing,self.ready()]), \
                 patch.object(runtime,"start",return_value="already_available") as start, \
                 patch.object(runtime,"stop") as stop:
                self.assertTrue(runtime.ensure_ready(target="workspace",poll_interval_s=0)["workspace_ready"])
                start.assert_called_once()
                stop.assert_not_called()

    def test_ensure_ready_automatically_acquires_released_slot(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            missing=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"readiness",side_effect=[missing,missing,missing,self.ready()]), \
                 patch.object(runtime,"start",side_effect=["launch_slot_busy","launch_slot_busy","started"]) as start:
                self.assertTrue(runtime.ensure_ready(poll_interval_s=0)["trajectory_ready"])
                self.assertEqual(start.call_count,3)
                self.assertFalse(runtime.waiting_for_launch_slot)

    def test_ensure_ready_reuses_external_discovered_while_waiting(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            missing=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"readiness",side_effect=[missing,missing,self.ready()]), \
                 patch.object(runtime,"start",side_effect=["launch_slot_busy","already_available"]) as start, \
                 patch.object(runtime,"stop") as stop:
                self.assertTrue(runtime.ensure_ready(poll_interval_s=0)["trajectory_ready"])
                self.assertEqual(start.call_count,2)
                stop.assert_not_called()

    def test_ensure_ready_contended_timeout_permits_monitor_retry(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            missing=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"readiness",return_value=missing), \
                 patch.object(runtime,"start",return_value="launch_slot_busy"), \
                 patch.object(runtime,"stop") as stop:
                result=runtime.ensure_ready(startup_timeout_s=0)
                self.assertFalse(result["trajectory_ready"])
                self.assertTrue(runtime.waiting_for_launch_slot)
                self.assertIn("automatic discovery/retry", result["trajectory_reason"])
                stop.assert_not_called()

    def test_ensure_ready_cancels_contended_wait(self):
        import threading
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            cancelled=threading.Event()
            missing=runtime.blocked("No global /move_group found.")
            def busy():
                cancelled.set()
                return "launch_slot_busy"
            with patch.object(runtime,"readiness",return_value=missing), \
                 patch.object(runtime,"start",side_effect=busy) as start:
                result=runtime.ensure_ready(cancel_event=cancelled,poll_interval_s=0)
                self.assertIn("cancelled",result["trajectory_reason"])
                start.assert_called_once()

    def test_ensure_ready_does_not_start_on_duplicate(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            duplicate=runtime.blocked("2 global /move_group nodes found; resolve duplicate nodes.")
            with patch.object(runtime,"readiness",return_value=duplicate), \
                 patch.object(runtime,"start") as start,patch.object(runtime,"stop") as stop:
                result=runtime.ensure_ready(target="workspace")
                self.assertFalse(result["workspace_ready"])
                start.assert_not_called()
                stop.assert_not_called()

    def test_ensure_ready_recovers_failed_start(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            missing=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"readiness",side_effect=[missing,missing,self.ready()]), \
                 patch.object(runtime,"start",side_effect=[RuntimeError("launch failure"),"started"]) as start:
                result=runtime.ensure_ready(target="workspace",poll_interval_s=0)
                self.assertTrue(result["workspace_ready"])
                self.assertEqual(start.call_count,2)

    def test_retry_healthy_does_not_restart(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            with patch.object(runtime,"readiness",return_value=self.ready()), \
                 patch.object(runtime,"start") as start, patch.object(runtime,"stop") as stop:
                self.assertTrue(runtime.retry(allow_restart=True)["trajectory_ready"])
                start.assert_not_called()
                stop.assert_not_called()

    def test_retry_owned_duplicate_stops_only_owned_and_reuses_external(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            owned=SimpleNamespace(pid=12345,poll=lambda:None,wait=lambda **_:0)
            runtime._process=owned
            bad=runtime.blocked("2 global /move_group nodes found; resolve duplicate nodes.")
            with patch.object(runtime,"_probe",side_effect=[bad,{"move_group_count":1,"services":[]},self.ready()]), \
                 patch("core.robot1_reachability_runtime.os.killpg") as kill, \
                 patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertTrue(runtime.retry(allow_restart=True,attempts=1)["trajectory_ready"])
                kill.assert_called_once_with(12345,__import__("signal").SIGTERM)
                launch.assert_not_called()
                self.assertIsNone(runtime._process)

    def test_retry_external_duplicates_never_kill_or_launch(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            bad=runtime.blocked("2 global /move_group nodes found; resolve duplicate nodes.")
            with patch.object(runtime,"_probe",side_effect=[bad,{"move_group_count":2,"services":[]},bad.copy()]), \
                 patch("core.robot1_reachability_runtime.os.killpg") as kill, \
                 patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                result=runtime.retry(allow_restart=True,attempts=1)
                self.assertFalse(result["trajectory_ready"])
                self.assertIn("External ROS nodes were left untouched",result["trajectory_reason"])
                kill.assert_not_called()
                launch.assert_not_called()

    def test_retry_empty_graph_starts_and_verifies(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            bad=runtime.blocked("No global /move_group found.")
            with patch.object(runtime,"_probe",side_effect=[bad,{"move_group_count":0,"services":[]},{"move_group_count":0,"services":[]},self.ready()]), \
                 patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
                self.assertTrue(runtime.retry(attempts=1)["workspace_ready"])
                launch.assert_called_once()
                launch.return_value.poll.return_value=0
                runtime.stop()

    def test_retry_owned_unhealthy_requires_restart_consent(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            runtime._process=SimpleNamespace(poll=lambda:None)
            bad=runtime.blocked("Service timeout")
            with patch.object(runtime,"readiness",return_value=bad), \
                 patch.object(runtime,"stop") as stop,patch.object(runtime,"start") as start:
                self.assertFalse(runtime.retry(allow_restart=False)["trajectory_ready"])
                stop.assert_not_called()
                start.assert_not_called()

    def test_retry_cancelled_does_not_touch_runtime(self):
        import threading
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            cancellation=threading.Event();cancellation.set()
            with patch.object(runtime,"readiness") as probe,patch.object(runtime,"start") as start:
                self.assertFalse(runtime.retry(cancel_event=cancellation)["trajectory_ready"])
                probe.assert_not_called()
                start.assert_not_called()

    def test_readiness_uses_fresh_sourced_probe(self):
        with TemporaryDirectory() as d:
            runtime=self.make_runtime(d)
            ready=self.ready()
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=SimpleNamespace(
                    returncode=0,stdout=("ROBOT1_READINESS_JSON="+json.dumps(ready)).encode(),stderr=b"")) as probe:
                self.assertTrue(runtime.readiness()["workspace_ready"])
                command=probe.call_args.args[0][-1]
                self.assertNotIn("--discover",command)
                self.assertIn("source ",command)


if __name__=="__main__":
    unittest.main()
