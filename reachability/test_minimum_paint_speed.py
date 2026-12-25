"""Regression for the 30 mm/s policy; no real motion or ROS."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

from Adaptive_Paint_Speed import speed_range, search_speed
from AT4_Planner import PlanRejected, prepare, schedule_paint_only, export_csv
import test_at4_planner as fixtures

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
sys.path.insert(0,str(ROOT/"openarmx-control/scripts"))
from core.atx_route_draft import group_speed, SPEED_FIELD
from openarmx_at4_replay import load_pair, COLUMNS


class MinimumPaintSpeedTests(unittest.TestCase):
    def test_at2_floor_and_search(self):
        self.assertEqual(speed_range(30.,300.),(30.,300.))
        for low,high in [(29.99,300.),(30.,300.01),(40.,30.)]:
            with self.assertRaises(ValueError):
                speed_range(low,high)
        calls=[]
        def attempt(speed):
            calls.append(speed)
            return ("certified",None) if speed==30. else (None,"failed")
        speed,value,_=search_speed(30.,300.,attempt)
        self.assertEqual((speed,value),(30.,"certified"))
        self.assertIn(30.,calls)

    def test_atx_retains_exact_speed(self):
        rows=[{SPEED_FIELD:30.},{SPEED_FIELD:30.}]
        self.assertEqual(group_speed(rows,30.,300.),30.)
        with self.assertRaises(ValueError):
            group_speed(rows,50.,300.)

    def test_at4_prepare_certify_export_at_30(self):
        f=fixtures.AT4Tests()
        f.setUp()
        group=f.atx_group(1,.72,30.)
        settings=dict(f.settings,atx_min_speed=.03)
        items=prepare([group],f.model,f.limits,settings,lambda:None)
        with self.assertRaises(PlanRejected):
            prepare([group],f.model,f.limits,dict(settings,atx_min_speed=.05),lambda:None)
        checked=[]
        phases,chosen=schedule_paint_only(items,f.model,f.limits,settings,
            lambda x,q:checked.append((x,q.copy())) or True,ik=fixtures.exact_ik)
        self.assertTrue(checked)
        report=[dict(phase="PAINT",group=i["group"],stroke=i["stroke"],
            start_s=t,end_s=t+p["duration"],start_x_m=chosen["current_x"]+.03*t,
            end_x_m=chosen["current_x"]+.03*(t+p["duration"]),
            target_mm_s=1000*i["speed"],validation_scope="PAINT_ONLY_SIMULATION",
            execution_preflight_required=True) for t,p,i in phases]
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"analysis.csv"
            export_csv(src,phases,f.model,chosen)
            from core.trajectory_4 import save_at4_exports
            path,_,_=save_at4_exports(Path(d)/"moving.csv",dict(phases=report,csv=src.read_bytes()))
            samples=load_pair(path,30.)
            self.assertTrue(samples)
            self.assertAlmostEqual(samples[0].speed_mm_s,30.)
            self.assertAlmostEqual(samples[-1].world_x-samples[0].world_x,.15)

    def test_replay_refuses_below_minimum(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"moving.csv"
            with path.open("w") as f:
                writer=csv.writer(f)
                writer.writerow(COLUMNS)
                writer.writerows([[t,.41+.03*t,0,0,0,0,0,0,1,"1"] for t in [0.,1.]])
            sidecar=Path(str(path)+".joints.json")
            group=dict(group_id="1",velocity="0.029",joints=[[0.]*7]*2,time_s=[0.,1.],
                world_x_m=[.41,.44],validation_scope="PAINT_ONLY_SIMULATION",
                executable=False,execution_preflight_required=True)
            sidecar.write_text(json.dumps([group]))
            with self.assertRaises(ValueError):
                load_pair(path,30.)


if __name__=="__main__":
    unittest.main()
