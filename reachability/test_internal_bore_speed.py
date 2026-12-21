"""Offline mixed-surface speed, companion and controller-spline regressions."""
import csv
import json
import unittest
from types import SimpleNamespace

import numpy as np
from test_validated_painting import control, LinearModel, path, poses
import test_validated_painting as fixtures
from core.standard_waypoints import route_records
from Painting_Timing import PlanRejected, validation_samples, validate_paint_geometry, retime


class InternalBoreSpeedTests(unittest.TestCase):
    def test_route_times(self):
        points=[dict(nozzle=[x,0,0],surface=[x,0,50],normal=[0,0,-1],
                     quat=[0,0,0,1],face=0) for x in (0,150)]
        rows=route_records([dict(pattern="internal_ring",points=points),
                            dict(pattern="linear",points=points)],1.,np.eye(4),150.)
        self.assertAlmostEqual(rows[1]["timestamp"]-rows[0]["timestamp"],3.)
        self.assertAlmostEqual(rows[3]["timestamp"]-rows[2]["timestamp"],1.)

    def test_mixed_companion_and_tamper_rejection(self):
        fixture=fixtures.ContractTests()
        fixture.setUp()
        self.addCleanup(fixture.tmp.cleanup)
        second=[dict(row,group_id="2") for row in fixture.rows]
        fixture.rows += second
        fixture.data["sections"] += [dict(fixture.data["sections"][0],section=8)]
        for i,row in enumerate(fixture.rows):
            row["surface_point_source"]="INTERNAL_BORE_SURFACE" if i<2 else "EXTERIOR"
        fixture.records=[{"surface_point_source":row["surface_point_source"]} for row in fixture.rows]
        fixture.data["sections"][0].update(internal_bore=True,painting_speed_mm_s=50.)
        fixture.data["sections"][1].update(internal_bore=False,painting_speed_mm_s=150.)
        fixture.data["adaptive_min_paint_speed_mm_s"]=100.
        with fixture.csv.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(fixture.rows[0]))
            writer.writeheader();writer.writerows(fixture.rows)
        plan=fixture.export()
        job=control.load_job(fixture.csv)
        self.assertEqual([s["painting_speed_mm_s"] for s in job["sections"]],[50.,150.])
        for field,value in [("painting_speed_mm_s",150.),("internal_bore",False)]:
            altered=json.loads(plan.read_text())
            altered["sections"][0][field]=value
            plan.write_text(json.dumps(altered))
            with self.assertRaises(PlanRejected):
                control.load_job(fixture.csv)
            fixture.export()
        fixture.data["sections"][0]["painting_speed_mm_s"]=150.
        with self.assertRaises(ValueError):
            fixture.export()

    def test_mixed_controller_spline_and_collision_gate(self):
        model=LinearModel()
        seen=[]
        runtime=SimpleNamespace(model=model,velocity=np.full(7,2.),
            acceleration=np.full(7,5.),jerk=np.full(7,100.),speed=.15,
            adaptive_min_speed=.10,checked=set(),check_cancel=lambda:None,
            validity=lambda q,label,**kw:seen.append(q))
        runtime.prepare=lambda *a,**kw: control.Runtime.prepare(runtime,*a,**kw)
        x=np.linspace(0,.3,31)
        other=np.linspace(.3,.6,31)
        sections=[dict(group_id="1",internal_bore=True,painting_speed_mm_s=50.,poses=poses(x),
                       segments=[dict(kind="paint",positions=path(x))]),
                  dict(group_id="2",internal_bore=False,painting_speed_mm_s=150.,poses=poses(other),
                       segments=[dict(kind="paint",positions=path(other))])]
        queue=control.make_queue(dict(sections=sections),path(x)[0],lambda *a:None,runtime.prepare,
            paint_prepare=lambda q,s:control.Runtime.prepare_paint(runtime,q,s))
        self.assertEqual([k for k,_,_ in queue],["paint","paint"])
        bore,exterior=[p for _,_,p in queue]
        peak=max(np.linalg.norm(model.fk(q)[2]@bore["spline"](t,1)) for t,q in validation_samples(bore))
        self.assertLessEqual(peak,.05+1e-10)
        self.assertAlmostEqual(exterior["cruise_speed"],.15)
        self.assertGreater(len(seen),100)
        print(f"Mixed offline simulation: bore peak={peak*1000:.3f} mm/s, exterior cruise={exterior['cruise_speed']*1000:.3f} mm/s")
        with self.assertRaisesRegex(PlanRejected,"exceeds.*cap"):
            validate_paint_geometry(exterior,model,poses(other),list(validation_samples(exterior)),maximum_speed=.05)
        runtime.checked.clear()
        def collision(q,label,**kw):
            raise PlanRejected("simulated collision")
        runtime.validity=collision
        with self.assertRaisesRegex(PlanRejected,"simulated collision"):
            control.Runtime.prepare_paint(runtime,path(x),sections[0])


if __name__=="__main__":
    unittest.main()
