"""AT4 failure preservation without ROS or automatic network upload."""
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import Mock,patch
import zipfile
import numpy as np

from core.trajectory_4 import save_failure_bundle,run_at4


class DiagnosticsTests(unittest.TestCase):
    def test_bundle_exact_inputs_and_private_permissions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"request"; root.mkdir()
            files={"request.json":b'{"groups":[]}',"kinematic_model.json":b'{"schema":1}',
                   "trace.log":b"failure\n"}
            for name,data in files.items(): (root/name).write_bytes(data)
            for name in ("mesh.npz","result.csv","result.json","stop"):
                (root/name).write_bytes(b"excluded")
            archive=save_failure_bundle(root,Path(d)/"local")
            self.assertEqual(archive.suffix,".zip")
            self.assertEqual(stat.S_IMODE(archive.stat().st_mode),0o600)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()),set(files)|{"README.txt"})
                for name,data in files.items(): self.assertEqual(z.read(name),data)
                self.assertIn(b"not an executable",z.read("README.txt"))

    def test_failed_process_preserves_request_and_full_trace(self):
        job=dict(source_records=[dict(nozzle_point_product=[1,2,3])],
                 plan=dict(sections=[]),approved_tilt_deg=10.,robot_product_transform=np.eye(4))
        groups=[dict(group_id=1,selected_x_m=.41,validated_job=job)]
        process=Mock(); process.__enter__=Mock(return_value=process)
        process.__exit__=Mock(return_value=False)
        process.stdout=io.StringIO("first line\n[AT4 FAILED] last line\n")
        process.wait.return_value=1
        with tempfile.TemporaryDirectory() as d, \
                patch("core.trajectory_4.Path.home",return_value=Path(d)), \
                patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",return_value=["fake"]), \
                patch("core.trajectory_4.subprocess.Popen",return_value=process):
            with self.assertRaisesRegex(RuntimeError,"AT4 diagnostic archive:") as caught:
                run_at4(groups,np.zeros((3,3)),np.zeros((1,3),int),np.eye(4),
                        dict(conveyor=.03),Path(d)/"reachability")
            archive,=list((Path(d)/".cache/openarmx/at4_failures").glob("*.zip"))
            self.assertIn(str(archive),str(caught.exception))
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(z.read("trace.log"),b"first line\n[AT4 FAILED] last line\n")
                self.assertEqual(json.loads(z.read("request.json"))["groups"][0]["selected_x_m"],.41)
                self.assertNotIn("mesh.npz",z.namelist())

if __name__=="__main__": unittest.main()
