"""Offline mixed-surface speed, companion and controller-spline regressions."""
import csv
import json
import unittest
from types import SimpleNamespace
from Fixed_X_Candidates import choose_bore_speed, bore_speed_candidates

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
        self.assertAlmostEqual(rows[1]["timestamp"]-rows[0]["timestamp"],1.)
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
            row["painting_speed_mm_s"]=50. if i<2 else 150.
        fixture.records=[{"surface_point_source":row["surface_point_source"]} for row in fixture.rows]
        fixture.data["sections"][0].update(internal_bore=True,painting_speed_mm_s=50.)
        fixture.data["sections"][1].update(internal_bore=False,painting_speed_mm_s=150.)
        fixture.data["adaptive_min_paint_speed_mm_s"]=100.
        fixture.data["internal_bore_speed_policy"]="configured_first_v1"
        with fixture.csv.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(fixture.rows[0]))
            writer.writeheader();writer.writerows(fixture.rows)
        plan=fixture.export()
        job=control.load_job(fixture.csv)
        self.assertEqual([s["painting_speed_mm_s"] for s in job["sections"]],[50.,150.])
        for field,value in [("painting_speed_mm_s",150.),("painting_speed_mm_s",49.),("painting_speed_mm_s",151.),("internal_bore",False)]:
            altered=json.loads(plan.read_text())
            altered["sections"][0][field]=value
            plan.write_text(json.dumps(altered))
            with self.assertRaises(PlanRejected):
                control.load_job(fixture.csv)
            fixture.export()
        fixture.data["sections"][0]["painting_speed_mm_s"]=150.
        with self.assertRaises(ValueError):
            fixture.export()
        # Full-speed and intermediate-speed bore plans are valid only with
        # matching CSV and companion metadata, not an unconditional 50 cap.
        for selected in (150.,125.,75.):
            fixture.data["sections"][0]["painting_speed_mm_s"]=selected
            for row in fixture.rows[:2]:
                row["painting_speed_mm_s"]=selected
            with fixture.csv.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(fixture.rows[0]))
                writer.writeheader();writer.writerows(fixture.rows)
            fixture.export()
            self.assertEqual(control.load_job(fixture.csv)["sections"][0]["painting_speed_mm_s"],selected)
        fixture.data.pop("internal_bore_speed_policy")
        with self.assertRaisesRegex(ValueError,"Old bore analysis"):
            fixture.export()

    def test_configured_first_adaptive_numerical_simulation(self):
        x=np.linspace(0,.3,31)
        q=path(x)
        model=LinearModel()
        for velocity,expected,order in [
            (2.,150.,[150.]),
            (.09,75.,[150.,125.,100.,75.]),
            (.06,50.,[150.,125.,100.,75.,50.]),
            (.035,None,[150.,125.,100.,75.,50.]),
        ]:
            with self.subTest(velocity=velocity):
                attempted=[]
                runtime=SimpleNamespace(model=model,velocity=np.full(7,velocity),
                    acceleration=np.full(7,5.),jerk=np.full(7,100.),speed=.15,
                    adaptive_min_speed=.10,checked=set(),check_cancel=lambda:None,
                    validity=lambda q,label,**kw:None)
                runtime.prepare=lambda *a,**kw:control.Runtime.prepare(runtime,*a,**kw)
                node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.),
                    check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda s:None))
                def choose(node,current,targets,candidates,cache):
                    speed=node.args.fixed_x_paint_speed_mm_s
                    attempted.append(speed)
                    self.assertEqual(list(candidates),["geometry"])
                    try:
                        plan=control.Runtime.prepare_paint(runtime,q,dict(
                            internal_bore=True,painting_speed_mm_s=speed,poses=poses(x)))
                        node._fixed_x_timing_profile=plan
                        return ("geometry",),"synthetic",None
                    except PlanRejected as exc:
                        return ("geometry",),"synthetic",str(exc)
                result,method,error,selected=choose_bore_speed(node,q[0],
                    [SimpleNamespace(row_index=1),SimpleNamespace(row_index=31)],
                    lambda:iter(["geometry"]),choose=choose)
                self.assertEqual(attempted,order)
                self.assertEqual(selected,expected)
                self.assertEqual(node.args.fixed_x_paint_speed_mm_s,150.)
                if expected is None:
                    self.assertIsNotNone(error)
                    self.assertIsNone(node._fixed_x_timing_profile)
                else:
                    self.assertIsNone(error)
                    self.assertAlmostEqual(node._fixed_x_timing_profile["cruise_speed"]*1000,expected)
                print(f"Offline speed search: velocity limit {velocity}, attempts {attempted}, selected {selected}")
        self.assertEqual(list(bore_speed_candidates(40.)),[40.])
        self.assertEqual(list(bore_speed_candidates(130.)),[130.,125.,100.,75.,50.])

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
        self.assertLessEqual(peak,.05*1.05+1e-10)
        self.assertAlmostEqual(bore["cruise_speed"],.05)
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
