"""Regression: ROS subprocess diagnostic output is not system-locale text."""
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from core.trajectory_x_search import SceneSession
from core.trajectory_reachability import analyze_interactive_trajectory
from core.at3_parallel import isolated_env


def command(payload):
    return [sys.executable,"-u","-c",payload]


class EncodingTests(unittest.TestCase):
    def test_readiness_unicode_diagnostics_under_ascii_locale(self):
        with tempfile.TemporaryDirectory() as tmp:
            rt=Robot1ReachabilityRuntime(Path(tmp))
            child="import os; os.write(1,b'Robot \\xc2\\xb0 \\xff\\nROBOT1_READINESS_JSON={\"move_group_count\":1}\\n')"
            with patch.object(rt,"probe_command",return_value=shlex.join(command(child))):
                self.assertEqual(rt._probe(discover=True),{"move_group_count":1})

    def test_corrupted_readiness_protocol_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            rt=Robot1ReachabilityRuntime(Path(tmp))
            child="import os; os.write(1,b'ROBOT1_READINESS_JSON={\"value\":\"\\xff\"}\\n')"
            with patch.object(rt,"probe_command",return_value=shlex.join(command(child))):
                with self.assertRaisesRegex(RuntimeError,"Invalid UTF-8"):
                    rt._probe()

    def test_scene_protocol_drains_multiple_lines_without_locale_decode(self):
        child=(
            "import os,sys,json\n"
            "os.write(1,b'Initial \\xc2\\xb0 \\xff\\nAT3_SCENE_JSON={\"ok\":true,\"mode\":\"hardware_free\"}\\n')\n"
            "for line in sys.stdin:\n"
            " action=json.loads(line)['action']\n"
            " os.write(1,b'Robot \\xc2\\xb0\\nAT3_SCENE_JSON={\"ok\":true}\\n')\n"
            " if action=='restore': break\n")
        with patch.object(Robot1ReachabilityRuntime,"sourced_command",return_value=command(child)):
            with SceneSession(ROOT/"reachability",np.zeros((3,3)),np.zeros((1,3),int),np.eye(4)) as scene:
                self.assertEqual(scene.runtime_mode,"hardware_free")
                scene.verify()

    def test_analysis_reports_unicode_child_failure_without_ascii_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for file in ("Config.py","Main.py","Cartesian_Analysis.py"):
                (directory/file).touch()
            records=[dict(nozzle_point_product=[i,0,0],quaternion_product_xyzw=[0,0,0,1]) for i in (0,1)]
            child="import os,sys; os.write(1,b'Planner \\xc2\\xb0 failed \\xff\\n'); sys.exit(1)"
            logs=[]
            with patch.object(Robot1ReachabilityRuntime,"sourced_command",return_value=command(child)):
                with self.assertRaisesRegex(RuntimeError,"exit code 1") as caught:
                    analyze_interactive_trajectory(records,np.eye(4),"mm",directory,
                        robot_product_transform=np.eye(4),progress_callback=logs.append)
            self.assertIn("Planner \u00b0 failed",str(caught.exception))
            self.assertTrue(any("Planner \u00b0 failed" in line for line in logs))

    def test_worker_python_utf8_environment_is_explicit(self):
        with patch.dict(os.environ,{"PYTHONUTF8":"0","PYTHONIOENCODING":"ascii"}):
            env=isolated_env(Path("/tmp/test"),1)
        self.assertEqual(env["PYTHONUTF8"],"1")
        self.assertEqual(env["PYTHONIOENCODING"],"utf-8")


if __name__=="__main__":unittest.main()
