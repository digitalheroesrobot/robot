"""ROS/Qt-independent regression tests for startup readiness and runtime ownership."""
import json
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
        return runtime

    @staticmethod
    def discovery(count, services):
        return SimpleNamespace(returncode=0,stdout="ROBOT1_READINESS_JSON="+json.dumps(
            {"move_group_count":count,"services":services}),stderr="")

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
            with patch("core.robot1_reachability_runtime.subprocess.run",return_value=SimpleNamespace(returncode=1,stdout="",stderr="error")),                  patch("core.robot1_reachability_runtime.subprocess.Popen") as launch:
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

if __name__=="__main__":
    unittest.main()
