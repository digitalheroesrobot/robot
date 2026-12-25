"""Simulation regression tests for matched compensated CSV and joint JSON."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from AT4_Planner import prepare, schedule_paint_only, export_csv, sample_times
from core.trajectory_4 import save_at4_exports, compensated_export_rows, build_at4_export_payload, AT4_WAYPOINT_COLUMNS
import test_at4_planner as fixtures


class CompensatedExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=fixtures.AT4Tests()
        f.setUp()
        items=prepare([f.atx_group(3,.72),f.atx_group(7,.82,175.)],
                      f.model,f.limits,f.settings,lambda:None)
        checked=[]
        cls.phases,chosen=schedule_paint_only(items,f.model,f.limits,f.settings,
            lambda x,q:checked.append((x,q.copy())) or True,ik=fixtures.exact_ik)
        cls.checked=checked
        report=[dict(phase="PAINT",group=item["group"],stroke=item["stroke"],
                     start_s=start,end_s=start+plan["duration"],
                     start_x_m=chosen["current_x"]+.03*start,
                     end_x_m=chosen["current_x"]+.03*(start+plan["duration"]),
                     target_mm_s=1000*item["speed"],validation_scope="PAINT_ONLY_SIMULATION",
                     execution_preflight_required=True)
                for start,plan,item in cls.phases]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"result.csv"
            export_csv(path,cls.phases,f.model,chosen)
            cls.result=dict(phases=report,csv=path.read_bytes())

    def test_export_exact_samples_and_group_clock(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"moving.csv"
            payload=build_at4_export_payload(self.result)
            ready=dict(self.result,_export_payload=payload)
            with patch("core.trajectory_4.build_at4_export_payload",side_effect=AssertionError("export should not repeat preparation")):
                csv_path,joint_path,analysis_path=save_at4_exports(path,ready)
            self.assertEqual(csv_path,path)
            groups=json.loads(joint_path.read_text())
            self.assertEqual([g["group_id"] for g in groups],["3","7"])
            self.assertEqual([g["velocity"] for g in groups],["0.2","0.175"])
            self.assertEqual(analysis_path.read_bytes(),self.result["csv"])
            self.assertFalse(Path(str(path)+".plan.json").exists())
            with path.open() as f:
                reader=csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames),AT4_WAYPOINT_COLUMNS)
                rows=list(reader)
            self.assertEqual(len(rows),len(self.checked))
            np.testing.assert_allclose([float(r["world_x_m"]) for r in rows],
                                       [x for x,_ in self.checked],atol=1e-9,rtol=0)
            actual=[]
            for g,(start,plan,item) in zip(groups,self.phases):
                selected=[r for r in rows if r["group_id"]==g["group_id"]]
                self.assertFalse(g["executable"])
                self.assertTrue(g["execution_preflight_required"])
                self.assertEqual(g["validation_scope"],"PAINT_ONLY_SIMULATION")
                self.assertEqual(g["time_s"],[float(r["t"]) for r in selected])
                self.assertEqual(g["world_x_m"],[float(r["world_x_m"]) for r in selected])
                np.testing.assert_allclose(g["joints"],plan["spline"](sample_times(plan,.03)),atol=1e-12)
                np.testing.assert_allclose([[float(r[k]) for k in ("x","y","z")] for r in selected],
                                           np.asarray(g["joints"])[:,:3],atol=1e-12)
                actual.extend(g["joints"])
            np.testing.assert_allclose(actual,[q for _,q in self.checked],atol=1e-12)
            self.assertLess(groups[0]["time_s"][-1],groups[1]["time_s"][0])
            with self.assertRaisesRegex(ValueError,"existing"):
                save_at4_exports(path,self.result)

    def test_robot2_export_keeps_joint_identity_and_timing(self):
        from Robot2_Analysis import JOINTS
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"moving.csv"
            _,joint_path,_=save_at4_exports(path,dict(self.result,robot_name="robot2"))
            groups=json.loads(joint_path.read_text())
            self.assertEqual(len(groups),2)
            self.assertTrue(all(g["robot_name"]=="robot2" and g["joint_names"]==JOINTS
                                and not g["executable"] for g in groups))
            for group,(start,plan,item) in zip(groups,self.phases):
                np.testing.assert_allclose(group["joints"],plan["spline"](sample_times(plan,.03)))

    def test_missing_endpoint_and_unvalidated_data_rejected(self):
        data=self.result["csv"].decode().splitlines()
        for bad in ("\n".join(data[:-1]).encode(),
                    self.result["csv"].replace(b"PAINT_ONLY_SIMULATION,1",b"PAINT_ONLY_SIMULATION,0",1)):
            with self.subTest():
                with self.assertRaises(ValueError):
                    compensated_export_rows(dict(self.result,csv=bad))

    def test_existing_stationary_sidecar_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"moving.csv"
            companion=Path(str(path)+".plan.json")
            companion.write_text("stationary")
            with self.assertRaisesRegex(ValueError,"existing"):
                save_at4_exports(path,self.result)
            self.assertEqual(companion.read_text(),"stationary")
            self.assertFalse(path.exists())

    def test_failed_publication_rolls_back(self):
        import os
        real_link=os.link
        def fail_second(src,dest):
            if str(dest).endswith("_analysis.csv"):
                raise OSError("test write failure")
            return real_link(src,dest)
        with tempfile.TemporaryDirectory() as d,patch("core.trajectory_4.os.link",side_effect=fail_second):
            with self.assertRaises(OSError):
                save_at4_exports(Path(d)/"moving.csv",self.result)
            self.assertEqual(list(Path(d).iterdir()),[])


if __name__=="__main__":
    unittest.main()
