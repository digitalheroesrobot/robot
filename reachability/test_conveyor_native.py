"""Headless synthetic moving-product geometry and scheduling simulation."""
import ast
import csv
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.conveyor_native import generate, reach_interval, schedule, Stroke, save_preview_csv
from test_conveyor_assisted import plate, PROFILE, MOTION, CPU, HAS_VTK

class NativeTests(unittest.TestCase):
    def case(self,v=None,f=None,labels=None,allowed=None,selected=(1,),**kwargs):
        if v is None: v,f=plate()
        if labels is None: labels=np.ones(len(f),int)
        if allowed is None: allowed=np.ones(len(f),bool)
        wp=kwargs.pop("world_product",np.eye(4)); wr=np.eye(4); wr[0,3]=.4
        return generate(v,f,labels,allowed,selected,kwargs.pop("profile",PROFILE),10.,wp,wr,
            kwargs.pop("motion",MOTION),kwargs.pop("paint_speed",150.),
            kwargs.pop("cancel",threading.Event()),backend=CPU,tilt_deg=0.,**kwargs)

    def test_adaptive_sampling_retains_every_triangle_and_area(self):
        from core.fast_paint_coverage import _triangle_samples
        v,f=plate()
        target=np.ones(len(f),bool)
        cancel=threading.Event()
        with self.assertRaisesRegex(ValueError,"Surface sampling budget exceeded"):
            _triangle_samples(v,f,target,.01,cancel,12,backend=CPU)
        report={}
        points,ids,weights,_,areas=_triangle_samples(v,f,target,.01,cancel,12,
            backend=CPU,adaptive=True,sampling_report=report)
        self.assertTrue(report["coarsened"])
        self.assertLessEqual(len(points),12)
        self.assertEqual(report["sample_count"],len(points))
        np.testing.assert_allclose(np.bincount(ids,weights=weights,minlength=len(f)),areas)
        self.assertGreater(report["effective_resolution_mm"],.01)

    def test_adaptive_sampling_triangle_floor_and_unchanged_small_grid(self):
        from core.fast_paint_coverage import _triangle_samples
        v,f=plate()
        target=np.ones(len(f),bool)
        cancel=threading.Event()
        report={}
        points,ids,weights,_,areas=_triangle_samples(v,f,target,.01,cancel,1,
            backend=CPU,adaptive=True,sampling_report=report)
        self.assertTrue(report["triangle_floor_increased"])
        self.assertEqual(len(points),len(f))
        np.testing.assert_allclose(np.bincount(ids,weights=weights,minlength=len(f)),areas)
        before=_triangle_samples(v,f,target,10.,cancel,100000,backend=CPU)
        report={}
        after=_triangle_samples(v,f,target,10.,cancel,100000,backend=CPU,
            adaptive=True,sampling_report=report)
        self.assertFalse(report["coarsened"])
        for a,b in zip(before,after): np.testing.assert_array_equal(a,b)

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_native_small_sampling_budget_does_not_coarsen_pose_checks(self):
        normal=self.case()
        r=self.case(sample_budget=12)
        self.assertEqual(r["status"],"TIMED_GEOMETRY_PROPOSAL_ONLY")
        self.assertTrue(r["coverage_sampling"]["coarsened"])
        self.assertLessEqual(r["coverage_sampling"]["sample_count"],12)
        self.assertEqual(r["resolution_mm"],normal["resolution_mm"])
        self.assertAlmostEqual(r["target_area_mm2"],normal["target_area_mm2"])
        self.assertIn("effective_resolution_mm",r["repair_sampling"])

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_flat_full_area_and_clock(self):
        r=self.case()
        self.assertEqual(r["status"],"TIMED_GEOMETRY_PROPOSAL_ONLY")
        self.assertTrue(r["all_samples_covered"])
        self.assertAlmostEqual(r["covered_area_mm2"],2160.)
        self.assertEqual(r["ik_area_mm2"],0.)
        for p in r["proposals"]:
            np.testing.assert_allclose(p["start_x_m"],r["start_x_m"]+p["start_s"]*.03)
            self.assertLessEqual(p["relative_speed_mm_s"],150.)
            q=Rotation.from_quat(p["world_quat_xyzw"])
            np.testing.assert_allclose(q.apply([0.,0.,1.]),np.tile([0.,0.,-1.],(len(q),1)),atol=1e-7)
            if p["strategy"]=="STATIONARY_TCP":
                self.assertLess(np.ptp(p["world_tcp_m"],axis=0).max(),1e-8)
        for a,b in zip(r["proposals"],r["proposals"][1:]):
            self.assertGreaterEqual(b["start_s"],a["end_s"])
            self.assertAlmostEqual(b["start_s"]-a["end_s"],b["reserved_before_s"])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"preview.csv"; save_preview_csv(path,r)
            with path.open() as f: rows=list(csv.DictReader(f))
            self.assertTrue(all(x["status"]=="TIMED_GEOMETRY_PROPOSAL_ONLY" for x in rows))
            self.assertTrue(all(a["native_preview_time_s"]!="" for a in rows))
            Path(str(path)+".plan.json").touch()
            with self.assertRaises(ValueError): save_preview_csv(path,r)

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_obstruction_and_unselected_faces(self):
        v,f=plate(); v=np.vstack([v,v+[0,0,20]]); f=np.vstack([f,f+4])
        r=self.case(v,f,labels=[1,1,2,2],allowed=[True,True,False,False])
        self.assertEqual(r["covered_area_mm2"],0.)
        self.assertFalse(r["all_samples_covered"])
        self.assertFalse(r["target_mask"][2:].any())

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_groups_share_one_clock_not_independent_windows(self):
        v,f=plate(); v=np.vstack([v,v+[0,60,0]]); f=np.vstack([f,f+4])
        r=self.case(v,f,labels=[1,1,2,2],selected=(1,2),surface_groups={1:2,2:4},
                    motion=dict(MOTION,workspace_x_max_m=.03))
        self.assertEqual([g["group_id"] for g in r["groups"]],[2,4])
        self.assertLess(r["covered_area_mm2"],r["target_area_mm2"])
        self.assertGreater(r["potential_area_mm2"],r["covered_area_mm2"])
        self.assertTrue(all(p["end_s"]<=1.+1e-8 for p in r["proposals"]))
        self.assertTrue(all(a["end_s"]<=b["start_s"] for a,b in zip(r["proposals"],r["proposals"][1:])))

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_impossible_reach_envelope_does_not_credit_area(self):
        r=self.case(reach=(np.array([0.,0.,2.]),.1,0.))
        self.assertTrue(r["reach_envelope_checked"])
        self.assertEqual(r["covered_area_mm2"],0.)
        self.assertEqual(r["potential_area_mm2"],0.)

    def test_numerical_screen_rejects_joint_violation(self):
        import time
        from core.conveyor_native_model import screen_proposal
        class Fake:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,q): return np.full(7,2.),0.,0.,0.
            def fk(self,q): raise AssertionError("Out-of-bounds must be rejected first")
        p=dict(world_tcp_m=np.zeros((2,3)),world_quat_xyzw=np.tile([0.,0.,0.,1.],(2,1)))
        result=screen_proposal(p,Fake(),np.eye(4),CPU,lambda:None,time.monotonic()+2.)
        self.assertEqual(result,("IK_UNRESOLVED",0))

    def test_reach_intersection_entire_clock(self):
        p=np.array([[0.,0.,0.],[100.,0.,0.]])
        q=np.tile([0.,0.,0.,1.],(2,1)); t=np.array([0.,1.])
        robot=np.eye(4); robot[0,3]=.3
        a,b=reach_interval(p,q,t,np.eye(4),robot,100.,0.,5.,(np.zeros(3),.2,0.))
        self.assertAlmostEqual(a,1.); self.assertAlmostEqual(b,3.)

    def test_schedule_time_conflict_uses_area_not_count(self):
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3)); t=np.array([0.,1.])
        candidates=[Stroke(1,"A",p,q,t,np.array([0]),0.,0.,100.),
                    Stroke(2,"B",p,q,t,np.array([1,2]),0.,0.,100.)]
        result=schedule(candidates,np.array([20.,2.,2.]),np.eye(4),30.,150.,0.,1.)
        self.assertEqual(len(result),1); self.assertEqual(result[0][0].group,1)

    def test_invalid_settings_cancel_and_isolated_button(self):
        for motion in (dict(MOTION,workspace_conveyor_speed_mm_s=0.),dict(MOTION,workspace_x_max_m=-.1)):
            with self.assertRaises(ValueError): self.case(motion=motion)
        event=threading.Event(); event.set()
        with self.assertRaisesRegex(RuntimeError,"cancelled"): self.case(cancel=event)
        path=ROOT/"openarmx-painting-robot/app/main_window.py"
        text=path.read_text()
        self.assertIn('QPushButton("GENERATE MOVING-CONVEYOR WAYPOINTS")',text)
        functions=[n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef)
                   and n.name in {"_generate_conveyor_native_waypoints","_conveyor_native_completed"}]
        self.assertEqual(len(functions),2)
        for fn in functions:
            for forbidden in ("append_route_records","_interactive_spray_records =","_confirmed_x_export_state ="):
                self.assertNotIn(forbidden,ast.unparse(fn))

if __name__=="__main__": unittest.main()
