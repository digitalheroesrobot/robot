"""Offline regression tests for the spray-on-only joint sidecar."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_plan_export import invalidate_companions, write_plan


class JointExportTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv=Path(tmp.name)/"final.csv"
        self.plan=Path(str(self.csv)+".plan.json")
        self.joints=Path(str(self.csv)+".joints.json")
        self.rows=[]
        self.paint1=[[0.01,0.02,0.03,0.4,-0.5,0.6,0.7],
                     [0.02,0.03,0.04,0.5,-0.6,0.7,0.8],
                     [0.03,0.04,0.05,0.6,-0.7,0.8,0.9]]
        self.paint2=[[0.9,0.8,0.7,0.6,0.5,0.4,0.3],
                     [0.8,0.7,0.6,0.5,0.4,0.3,0.2]]
        self.transfer=[[-1.]*7,self.paint1[0]]
        self.candidate=dict(schema=1,status="JOINT_GEOMETRY_ONLY",robot="robot1",
            joint_names=[f"openarmx_left_joint{i}" for i in range(1,8)],
            internal_bore_speed_policy="configured_first_v1",sections=[])
        for i,(speed,paint) in enumerate([(150.,self.paint1),(75.,self.paint2)],1):
            poses=[[0.,0.,0.,0.,0.,0.,1.],[.1,0.,0.,0.,0.,0.,1.]]
            for pose in poses:
                self.rows.append(dict(zip(("x","y","z","qx","qy","qz","qw"),pose),
                  t=len(self.rows)*.01,group_id=str(i),painting_speed_mm_s=speed,
                  surface_point_source="EXTERIOR" if i==1 else "INTERNAL_BORE_SURFACE"))
            self.candidate["sections"].append(dict(section=7+i,internal_bore=i==2,
                    painting_speed_mm_s=speed,poses=poses,segments=[
                      dict(kind="transfer",positions=self.transfer),
                      dict(kind="paint",positions=paint)]))
        with self.csv.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.records=[dict(surface_point_source=r["surface_point_source"]) for r in self.rows]
        self.csv_bytes=self.csv.read_bytes()

    def export(self):
        return write_plan(self.csv,self.rows,self.candidate,self.records,np.eye(4),150.)

    def test_multi_group_export_retains_original_plan_and_csv(self):
        candidate_before=json.loads(json.dumps(self.candidate))
        self.assertEqual(self.export(),self.plan)
        payload=json.loads(self.plan.read_text())
        self.assertEqual(self.csv.read_bytes(),self.csv_bytes)
        self.assertEqual(self.candidate,candidate_before)
        self.assertEqual(payload["csv_sha256"],hashlib.sha256(self.csv_bytes).hexdigest())
        self.assertEqual(payload["sections"][0]["segments"][0]["positions"],self.transfer)
        self.assertEqual(payload["sections"][1]["entry_policy"],"plan_at_runtime")
        self.assertEqual(json.loads(self.joints.read_text()),[
          dict(group_id="1",velocity="0.15",joints=self.paint1),
          dict(group_id="2",velocity="0.075",joints=self.paint2)])

    def test_reexport_invalidation_removes_both_companions(self):
        self.export()
        invalidate_companions(self.csv)
        self.assertFalse(self.plan.exists())
        self.assertFalse(self.joints.exists())
        self.assertEqual(self.csv.read_bytes(),self.csv_bytes)
        invalidate_companions(self.csv)

    def test_invalid_joint_order_and_coordinates_are_rejected(self):
        original_names=list(self.candidate["joint_names"])
        self.candidate["joint_names"].reverse()
        with self.assertRaisesRegex(ValueError,"Joint 1 through Joint 7"):
            self.export()
        self.candidate["joint_names"]=original_names
        self.paint1[0][0]=float("nan")
        with self.assertRaisesRegex(ValueError,"invalid seven-joint"):
            self.export()
        self.assertFalse(self.joints.exists())
        self.assertFalse(self.plan.exists())

    def test_legacy_companion_uses_global_speed(self):
        self.candidate["sections"]=self.candidate["sections"][:1]
        self.candidate["sections"][0].pop("painting_speed_mm_s")
        self.candidate["sections"][0].pop("internal_bore")
        self.rows=self.rows[:2]
        self.records=self.records[:2]
        for row in self.rows:
            row.pop("painting_speed_mm_s")
        with self.csv.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.export()
        self.assertEqual(json.loads(self.joints.read_text()),[
          dict(group_id="1",velocity="0.15",joints=self.paint1)])

    def test_no_partial_sidecars_on_publication_failure(self):
        replace=Path.replace
        def fail_plan(path,target):
            if target==self.plan:
                raise OSError("simulated filesystem error")
            return replace(path,target)
        with patch.object(Path,"replace",fail_plan):
            with self.assertRaisesRegex(OSError,"simulated filesystem error"):
                self.export()
        self.assertEqual(list(self.csv.parent.iterdir()),[self.csv])


if __name__=="__main__":
    unittest.main()
