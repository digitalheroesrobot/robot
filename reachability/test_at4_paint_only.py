"""Painting-only regression tests with a deterministic robot and collision mock."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from AT4_Planner import (PlanRejected, Cancelled, prepare, schedule_paint_only,
                         sample_times, export_csv)
import test_at4_planner as fixtures


class PaintOnlyTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.AT4Tests()
        self.f.setUp()

    def run_paint(self,items,callback=lambda *_:True,**kwargs):
        f=self.f
        return schedule_paint_only(items,f.model,f.limits,f.settings,callback,
                                   ik=fixtures.exact_ik,**kwargs)

    def test_exact_paint_windows_and_all_samples_no_transfers(self):
        f=self.f
        items=f.inputs()
        checked=[]
        with patch("AT4_Planner.transfer",side_effect=AssertionError("no transfer")):
            phases,chosen=self.run_paint(items,lambda x,q:checked.append((x,q.copy())) or True)
        self.assertEqual(len(phases),2)
        self.assertEqual(chosen["current_x"],items[0]["start_x"])
        expected=[]
        for start,plan,item in phases:
            self.assertEqual(chosen["current_x"]+.03*start,item["start_x"])
            self.assertEqual(plan["duration"],item["ref"]["duration"])
            samples=sample_times(plan,.03)
            expected.extend((item["start_x"]+.03*t,*plan["spline"](t)) for t in samples)
        np.testing.assert_allclose([(x,*q) for x,q in checked],expected,atol=1e-12)
        self.assertFalse(any(.745<x<.82 for x,_ in checked))
        self.assertTrue(all(i is not None for _,_,i in phases))

    def test_paint_start_at_configured_minimum(self):
        f=self.f
        items=prepare([f.atx_group(1,.59)],f.model,f.limits,f.settings,lambda:None)
        xs=[]
        phases,_=self.run_paint(items,lambda x,q:xs.append(x) or True)
        self.assertAlmostEqual(min(xs),.59)
        self.assertAlmostEqual(max(xs),.59+.03*phases[0][1]["duration"])

    def test_collision_rejects_and_no_partial_export(self):
        xs=[]
        def blocked(x,q):
            xs.append(x)
            return x<.82
        with self.assertRaisesRegex(PlanRejected,"Moving scene rejected painting state"):
            self.run_paint(self.f.inputs(),blocked)
        self.assertTrue(any(x>=.82 for x in xs))

    def test_overlapping_windows_rejected_before_collision_search(self):
        f=self.f
        items=prepare([f.atx_group(1,.72),f.atx_group(2,.725)],f.model,f.limits,f.settings,lambda:None)
        with self.assertRaisesRegex(PlanRejected,"overlapping"):
            self.run_paint(items,lambda *_:self.fail("unexpected collision check"))

    def test_cancel_propagates(self):
        def cancel(*_): raise Cancelled("cancelled")
        with self.assertRaises(Cancelled): self.run_paint(self.f.inputs(),cancel)

    def test_disconnected_csv_preserves_all_group_endpoints_and_scope(self):
        f=self.f
        phases,chosen=self.run_paint(f.inputs())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"paint.csv"
            export_csv(path,phases,f.model,chosen)
            with path.open() as file: rows=list(csv.DictReader(file))
            self.assertEqual({r["validation_scope"] for r in rows},{"PAINT_ONLY_SIMULATION"})
            self.assertEqual({r["execution_preflight_required"] for r in rows},{"1"})
            self.assertEqual({r["spray_on"] for r in rows},{"1"})
            self.assertEqual({r["phase"] for r in rows},{"PAINT"})
            for start,plan,item in phases:
                group=[r for r in rows if r["surface_group_id"]==str(item["group"])]
                self.assertAlmostEqual(float(group[0]["at4_time_s"]),start)
                self.assertAlmostEqual(float(group[-1]["at4_time_s"]),start+plan["duration"])
                self.assertEqual(len(group),len(sample_times(plan,.03)))
            # A positive time gap remains, but no unvalidated transfer rows.
            self.assertFalse(any(.745<float(r["product_world_x_m"])<.82 for r in rows))
            self.assertNotIn("x",rows[0])
            self.assertFalse(Path(str(path)+".joints.json").exists())
            self.assertFalse(Path(str(path)+".plan.json").exists())


if __name__=="__main__":
    unittest.main()
