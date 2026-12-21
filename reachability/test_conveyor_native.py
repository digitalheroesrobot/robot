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
from core.conveyor_native import generate, reach_interval, schedule, Stroke, save_preview_csv, _placement_window, save_ik_diagnostics_csv, save_workspace_csv
from core.conveyor_native_workspace import map_workspace, optimize, Placement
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
    def test_offline_full_range_independent_of_current_x(self):
        wp=np.eye(4); wp[:3,:3]=Rotation.from_euler("z",30,degrees=True).as_matrix()
        wp[:3,3]=[0.,.025,.015]
        motion=dict(MOTION,workspace_x_min_m=-.1,workspace_x_max_m=.8)
        baseline=self.case(world_product=wp,motion=motion,reach=(np.zeros(3),.8,0.))
        self.assertTrue(baseline["proposals"])
        for x in (-.2,.59,2.):
            with self.subTest(current_x=x):
                wp[0,3]=x; saved=wp.copy()
                r=self.case(world_product=wp,motion=motion,reach=(np.zeros(3),.8,0.))
                np.testing.assert_array_equal(wp,saved)
                self.assertEqual(r["start_x_m"],-.1)
                self.assertEqual(r["planning_origin_x_m"],-.1)
                self.assertEqual(r["current_product_x_m"],x)
                self.assertEqual(r["window_start_s"],0.)
                self.assertAlmostEqual(r["window_end_s"],30.)
                self.assertEqual(r["time_reference"],"OFFLINE_CONFIGURED_WORKSPACE_START")
                self.assertEqual(r["covered_area_mm2"],baseline["covered_area_mm2"])
                self.assertEqual(len(r["proposals"]),len(baseline["proposals"]))
                previous_end=0.
                for a,b in zip(r["proposals"],baseline["proposals"]):
                    np.testing.assert_allclose(a["times_s"],b["times_s"])
                    np.testing.assert_allclose(a["world_tcp_m"],b["world_tcp_m"])
                    np.testing.assert_allclose(a["world_quat_xyzw"],b["world_quat_xyzw"])
                    self.assertGreaterEqual(a["start_s"],previous_end)
                    self.assertAlmostEqual(a["start_x_m"],-.1+a["start_s"]*.03)
                    self.assertLessEqual(a["end_x_m"],.8+1e-9)
                    self.assertGreaterEqual(a["end_x_m"],a["start_x_m"])
                    previous_end=a["end_s"]
                if x==2.:
                    self.assertEqual(r["strokes_before_current_x"],len(r["proposals"]))
                if x==-.2:
                    self.assertEqual(r["strokes_before_current_x"],0)
                if x==.59:
                    self.assertGreater(r["strokes_before_current_x"],0)
                    with tempfile.TemporaryDirectory() as td:
                        path=Path(td)/"preview.csv"; save_preview_csv(path,r)
                        with path.open() as f: rows=list(csv.DictReader(f))
                        self.assertTrue(any(row["before_current_product_x"]=="True" for row in rows))
                        for row in rows:
                            self.assertEqual(row["time_reference"],r["time_reference"])
                            self.assertAlmostEqual(float(row["planning_origin_x_m"]),-.1)
                            self.assertAlmostEqual(float(row["current_product_x_m"]),x)
                            self.assertAlmostEqual(float(row["product_world_x_m"]),
                                -.1+float(row["native_preview_time_s"])*.03)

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

    def test_ik_schedule_retries_later_x_and_never_credits_failed_stroke(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3)); t=np.array([0.,1.])
        candidates=[Stroke(1,"fails",p,q,t,np.array([0]),0.,4.,100.),
                    Stroke(2,"later",p,q,t,np.array([1]),0.,4.,100.),
                    Stroke(3,"good",p,q,t,np.array([2]),0.,4.,100.)]
        def screen(s,start,deadline,**kwargs):
            passed=s.group==3 or (s.group==2 and start>=1.)
            return ("IK_KNOTS_PASSED",2,{}) if passed else ("IK_UNRESOLVED",0,{"failed_knot":0})
        r,d,stats,records,union=map_workspace(candidates,np.array([100.,20.,5.]),np.eye(4),
            30.,150.,0.,6.,30.,screen,lambda:None,time.monotonic()+5.,workers=2)
        self.assertEqual({p[0].group for p in r},{2,3})
        self.assertGreaterEqual(next(p[1] for p in r if p[0].group==2),1.)
        self.assertTrue(all(a[1]+a[0].duration<=b[1] for a,b in zip(r,r[1:])))
        self.assertTrue(any(x["group_id"]==1 for x in d))
        self.assertGreater(stats["placements_passed"],0)

    def test_exact_transfer_window_for_fast_conveyor(self):
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.tile([-100.,0.,0.],(2,1))
        stroke=Stroke(1,"A",p,q,np.array([0.,1.]),np.array([0]),0.,10.,100.)
        a,b=_placement_window(stroke,0.,np.zeros(3),np.eye(4),200.,100.)
        self.assertAlmostEqual(a,1/3); self.assertAlmostEqual(b,1.)
        a,b=_placement_window(stroke,0.,np.zeros(3),np.eye(4),100.,100.)
        self.assertAlmostEqual(a,.5); self.assertAlmostEqual(b,10.)

    def test_ik_deadline_never_admits_untested(self):
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3))
        stroke=Stroke(1,"A",p,q,np.array([0.,1.]),np.array([0]),0.,1.,100.)
        r,d,stats,records,union=map_workspace([stroke],np.ones(1),np.eye(4),30.,150.,0.,2.,5.,
            lambda *args,**kwargs: ("UNTESTED_BUDGET",0,{}),lambda:None,10.,clock=lambda:0.,workers=1)
        self.assertFalse(r); self.assertTrue(d); self.assertEqual(stats["placements_passed"],0)
        self.assertTrue(all(x["ik_status"]=="UNTESTED_BUDGET" for x in d))

    def test_recovery_candidate_is_screened_before_credit(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3))
        stroke=Stroke(1,"A",p,q,np.array([0.,1.]),np.array([0]),0.,1.,100.)
        candidates=[stroke]
        def recover(s,deadline):
            if len(candidates)==1:
                candidates.append(Stroke(1,"IK_POSE_ALTERNATIVE",p,q,s.offsets,s.hits,0.,1.,100.))
        def screen(s,*_,**kwargs):
            return ("IK_KNOTS_PASSED",2,{}) if s.strategy!="A" else ("IK_UNRESOLVED",0,{})
        r,d,_,records,union=map_workspace(candidates,np.ones(1),np.eye(4),30.,150.,0.,2.,5.,screen,
            lambda:None,time.monotonic()+3.,recover=recover,workers=1)
        self.assertEqual(r[0][0].strategy,"IK_POSE_ALTERNATIVE")
        self.assertEqual(d[0]["strategy"],"A")

    def test_workspace_round_robin_all_groups_before_repeats(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3)); t=np.array([0.,.1])
        candidates=[Stroke(g,"A",p,q,t,np.array([g-1]),0.,2.,100.) for g in range(1,13)]
        def screen(s,*args,**kwargs):
            return ("IK_UNRESOLVED",0,{}) if s.group==1 else ("IK_KNOTS_PASSED",2,{})
        r,d,stats,records,union=map_workspace(candidates,np.ones(12),np.eye(4),30.,150.,0.,3.,5.,
            screen,lambda:None,time.monotonic()+5.,workers=4,max_trials=12)
        self.assertEqual({x["group_id"] for x in records},set(range(1,13)))
        self.assertEqual(stats["placements_tested"],12)
        self.assertEqual(stats["placements_passed"],11)
        self.assertFalse(union[0]); self.assertTrue(union[1:].all())
        self.assertTrue(all(x["group_id"]!=1 for x in records if x["scheduled"]))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"workspace.csv"
            save_workspace_csv(path,dict(workspace_records=records,start_x_m=.59,speed_mm_s=30.))
            with path.open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertTrue(all(x["record_type"]=="EXACT_TESTED_PLACEMENT_NOT_EXECUTABLE" for x in rows))
            self.assertTrue(all(float(x["product_world_x_m"])>=.59 for x in rows))

    def test_parallel_workspace_workers_really_overlap(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3)); t=np.array([0.,.1])
        candidates=[Stroke(i,"A",p,q,t,np.array([i]),0.,0.,100.) for i in range(3)]
        barrier=threading.Barrier(3)
        def screen(s,*args,**kwargs):
            barrier.wait(timeout=3.)
            return "IK_KNOTS_PASSED",2,{}
        r,d,stats,records,union=map_workspace(candidates,np.ones(3),np.eye(4),30.,150.,0.,1.,5.,
            screen,lambda:None,time.monotonic()+5.,workers=3,max_trials=3)
        self.assertEqual(stats["placements_passed"],3)
        self.assertTrue(union.all())
        self.assertEqual(len(r),1)  # competing times cannot overlap

    def test_global_optimizer_beats_late_short_stroke_regression(self):
        q=np.tile([0.,0.,0.,1.],(2,1))
        def place(i,t,d,hits,x=0.):
            # Product coordinates chosen so all endpoint World TCPs match.
            p=np.array([[x-30*t,0.,0.],[x-30*(t+d),0.,0.]])
            return Placement(i,Stroke(i,"A",p,q,np.array([0.,d]),np.array(hits),
                t,t,100.),t,{"ik_status":"IK_KNOTS_PASSED"})
        placements=[place(0,4.,.05,[0]),place(1,0.,2.,[0,1,2]),
                    place(2,2.1,1.5,[2,3,4]),place(3,3.7,.2,[4,5])]
        weights=np.array([1.,20.,20.,20.,20.,20.])
        for use_milp in (False,True):
            r,method=optimize(placements,weights,np.eye(4),30.,150.,0.,5.,
                lambda:None,use_milp=use_milp)
            self.assertEqual([s.group for s,*_ in r],[1,2,3])
            self.assertAlmostEqual(sum(gain for _,_,gain,_,_ in r),weights.sum())
            self.assertTrue(all(a[1]+a[0].duration<=b[1] for a,b in zip(r,r[1:])))

    def test_global_optimizer_checks_consecutive_not_all_pair_transfers(self):
        q=np.tile([0.,0.,0.,1.],(2,1))
        def place(i,t,d,start_world,end_world):
            p=np.array([[start_world-30*t,0.,0.],[end_world-30*(t+d),0.,0.]])
            return Placement(i,Stroke(i,"A",p,q,np.array([0.,d]),np.array([i]),
                t,t,100.),t,{})
        # The middle painting stroke itself travels quickly. It is not a
        # transfer; pairwise conflict between non-neighbour strokes is false.
        placements=[place(0,0.,.1,0.,0.),place(1,.1,1.,0.,200.),place(2,1.1,.1,200.,200.)]
        for use_milp in (False,True):
            r,_=optimize(placements,np.ones(3),np.eye(4),30.,150.,0.,2.,
                         lambda:None,use_milp=use_milp)
            self.assertEqual(len(r),3)

    def test_workspace_partial_pass_is_not_a_feasible_placement(self):
        import time
        p=np.zeros((2,3)); q=np.tile([0.,0.,0.,1.],(2,1))
        s=Stroke(1,"A",p,q,np.array([0.,.1]),np.array([0]),0.,0.,100.)
        r,d,stats,records,union=map_workspace([s],np.ones(1),np.eye(4),30.,150.,0.,1.,5.,
            lambda *args,**kwargs: ("IK_KNOTS_PASSED",1,{}),lambda:None,time.monotonic()+2.,workers=1)
        self.assertFalse(r); self.assertFalse(union.any()); self.assertEqual(d[0]["ik_status"],"IK_INCOMPLETE")

    def test_timeout_resume_rechecks_prefix_and_avoids_repeated_solves(self):
        from unittest.mock import patch
        from core.conveyor_native_model import screen_proposal
        clock=[0.]
        class Model:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def __init__(self): self.calls=0; self.fk_calls=0
            def solve(self,p,r,q):
                self.calls+=1; clock[0]+=.1
                return np.r_[p,np.zeros(4)],0.,0.,0.
            def fk(self,q):
                self.fk_calls+=1
                return q[:3],np.eye(3)
        model=Model()
        proposal=dict(world_tcp_m=np.column_stack((np.arange(10)*.01,np.zeros((10,2)))),
                      world_quat_xyzw=np.tile([0.,0.,0.,1.],(10,1)))
        with patch("core.conveyor_native_model.time.monotonic",side_effect=lambda:clock[0]):
            detail={}; status,count=screen_proposal(proposal,model,np.eye(4),CPU,lambda:None,.35,details=detail)
            self.assertEqual((status,count),("UNTESTED_BUDGET",3))
            self.assertNotIn("joint_positions_rad",detail)
            checked_before=model.fk_calls
            resumed={}; status,count=screen_proposal(proposal,model,np.eye(4),CPU,lambda:None,2.,
                details=resumed,seed_hint={"resume":detail["resume"]})
            self.assertEqual((status,count),("IK_KNOTS_PASSED",10))
            self.assertEqual(model.calls,11) # 3 reused, interrupted knot re-solved
            self.assertGreaterEqual(model.fk_calls-checked_before,10)
            np.testing.assert_allclose(resumed["actual_world_tcp_m"],proposal["world_tcp_m"])
            # Stale/out-of-limit checkpoint cannot be trusted: restart at its invalid knot.
            checkpoint=dict(detail["resume"],path=detail["resume"]["path"].copy())
            checkpoint["path"][1,0]=5.
            repaired={}; status,count=screen_proposal(proposal,model,np.eye(4),CPU,lambda:None,4.,
                details=repaired,seed_hint={"resume":checkpoint})
            self.assertEqual((status,count),("IK_KNOTS_PASSED",10))
            self.assertTrue(np.all(np.abs(repaired["joint_positions_rad"])<=1.))
            np.testing.assert_allclose(repaired["actual_world_tcp_m"],proposal["world_tcp_m"])

    def test_stationary_tcp_reuses_ik_but_validates_every_knot(self):
        import time
        from core.conveyor_native_model import screen_proposal
        class Model:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def __init__(self): self.calls=0; self.fk_calls=0
            def solve(self,p,r,q): self.calls+=1; return np.r_[p,np.zeros(4)],0.,0.,0.
            def fk(self,q): self.fk_calls+=1; return q[:3],np.eye(3)
        m=Model(); n=100
        p=dict(world_tcp_m=np.tile([.1,.2,.3],(n,1)),
               world_quat_xyzw=np.tile([0.,0.,0.,1.],(n,1)))
        details={}
        self.assertEqual(screen_proposal(p,m,np.eye(4),CPU,lambda:None,time.monotonic()+2.,
                         details=details),("IK_KNOTS_PASSED",n))
        self.assertEqual(m.calls,1)
        self.assertGreaterEqual(m.fk_calls,n)
        np.testing.assert_allclose(details["actual_world_tcp_m"],p["world_tcp_m"])

    def test_adaptive_workspace_resume_has_one_final_record_and_no_false_credit(self):
        import time
        n=209; q=np.tile([0.,0.,0.,1.],(n,1)); p=np.zeros((n,3))
        s=Stroke(1,"A",p,q,np.linspace(0,1,n),np.array([0]),0.,0.,100.)
        calls=[]
        def screen(stroke,t,deadline,seed_hint=None):
            calls.append((t,seed_hint))
            if seed_hint and "resume" in seed_hint:
                return "IK_KNOTS_PASSED",n,{}
            return "UNTESTED_BUDGET",175,{"failed_knot":175,"resume":{"path":np.zeros((175,7))}}
        def preseed(tasks,hints,deadline):
            self.assertTrue(all("resume" not in v for v in hints.values() if isinstance(v,dict)))
            return hints
        r,d,stats,rows,union=map_workspace([s],np.ones(1),np.eye(4),30.,150.,0.,2.,5.,
            screen,lambda:None,time.monotonic()+3.,workers=1,max_trials=2,preseed=preseed)
        self.assertEqual(len(calls),2); self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["attempts"],2)
        self.assertEqual(rows[0]["ik_status"],"IK_KNOTS_PASSED")
        self.assertEqual(stats["resumed_passed"],1)
        self.assertEqual(stats["total_attempts"],2)
        self.assertFalse(d); self.assertTrue(union.all()); self.assertEqual(len(r),1)
        r,d,stats,rows,union=map_workspace([s],np.ones(1),np.eye(4),30.,150.,0.,2.,5.,
            screen,lambda:None,time.monotonic()+3.,workers=1,max_trials=1)
        self.assertFalse(r); self.assertFalse(union.any()); self.assertEqual(d[0]["ik_status"],"UNTESTED_BUDGET")

    def test_adaptive_split_candidates_are_screened_independently(self):
        import time
        n=20; q=np.tile([0.,0.,0.,1.],(n,1)); p=np.zeros((n,3))
        s=Stroke(1,"long",p,q,np.linspace(0,1,n),np.array([0,1]),0.,2.,100.)
        candidates=[s]; checked=[]
        def split(stroke,failed,deadline):
            if stroke.strategy=="long":
                candidates.append(Stroke(1,"short",p[:10],q[:10],np.linspace(0,.4,10),
                    np.array([0]),0.,2.,100.))
        def screen(stroke,t,deadline,**kwargs):
            checked.append(stroke.strategy)
            return ("IK_KNOTS_PASSED",10,{}) if stroke.strategy=="short" else ("IK_UNRESOLVED",8,{"failed_knot":8})
        r,d,stats,rows,union=map_workspace(candidates,np.ones(2),np.eye(4),30.,150.,0.,3.,30.,
            screen,lambda:None,time.monotonic()+3.,workers=1,split=split,max_trials=12)
        self.assertIn("short",checked); self.assertTrue(r)
        self.assertTrue(union[0]); self.assertFalse(union[1])
        self.assertTrue(all(s.strategy=="short" for s,*_ in r))

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_native_split_rechecks_real_geometry_before_ik(self):
        from unittest.mock import patch
        class Model: pass
        def screen(p,m,wr,backend,cancel,deadline,*,details,seed_hint):
            n=len(p["times_s"])
            if p["strategy"]=="IK_SPLIT_TRACKING":
                return "IK_KNOTS_PASSED",n
            details.update(failed_knot=n//2)
            return "IK_UNRESOLVED",n//2
        with patch("core.conveyor_native_model.screen_proposal",side_effect=screen):
            r=self.case(model_loader=Model,reach=(np.zeros(3),2.,0.),
                        ik_search_seconds=5.,ik_workers=1)
        self.assertGreater(r["ik_split_attempts"],0)
        self.assertTrue(any(p["strategy"]=="IK_SPLIT_TRACKING" for p in r["proposals"]))
        self.assertGreater(r["ik_area_mm2"],0.)
        self.assertLessEqual(r["ik_area_mm2"],r["target_area_mm2"]+1e-6)
        self.assertTrue(all(p["ik_status"]=="IK_KNOTS_PASSED" for p in r["proposals"]))

    def test_adaptive_group_allocation_keeps_broad_fairness(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3)); offsets=np.array([0.,.1])
        candidates=[Stroke(g,"A",p,q,offsets,np.array([g-1]),0.,4.,100.) for g in (1,2)]
        call_order=[]
        def screen(s,*args,**kwargs):
            call_order.append(s.group)
            return ("IK_KNOTS_PASSED",2,{}) if s.group==2 else ("IK_UNRESOLVED",0,{})
        r,d,stats,rows,union=map_workspace(candidates,np.ones(2),np.eye(4),30.,150.,0.,5.,5.,
            screen,lambda:None,time.monotonic()+3.,workers=1,max_trials=12)
        self.assertEqual(call_order[:4],[1,2,1,2])
        self.assertGreater(call_order.count(1),call_order.count(2))
        self.assertFalse(union[0]); self.assertTrue(union[1])

    def test_equal_area_optimizer_prefers_compact_schedule(self):
        q=np.tile([0.,0.,0.,1.],(2,1))
        def place(i,g,t):
            p=np.array([[-30*t,0.,0.],[-30*(t+1),0.,0.]])
            return Placement(i,Stroke(g,"A",p,q,np.array([0.,1.]),np.array([g]),
                t,t,100.),t,{})
        # Both routes cover the same samples. The later start eliminates idle.
        placements=[place(0,0,0.),place(1,0,4.),place(2,1,5.)]
        for use_milp in (False,True):
            r,_=optimize(placements,np.ones(2),np.eye(4),30.,150.,0.,7.,
                         lambda:None,use_milp=use_milp)
            self.assertEqual([t for _,t,*_ in r],[4.,5.])
            self.assertAlmostEqual(sum(gain for _,_,gain,_,_ in r),2.)
            self.assertEqual(r[1][3],0.)

    def test_numerical_model_fk_and_joint_export(self):
        import time
        from core.conveyor_native_model import screen_proposal
        from Axial_IK import AxialIK
        # Real numerical solver on a synthetic seven-revolute-joint URDF.
        joints=[]
        for i in range(7):
            joints.append(f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i+1}"/>'
                '<origin xyz="0.1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>')
        model=AxialIK("<robot>"+"".join(joints)+"</robot>","l0","l7",[f"j{i}" for i in range(7)])
        targets=[model.fk(np.linspace(.01,.07,7)+t)[:2] for t in np.linspace(0,.025,10)]
        proposal=dict(world_tcp_m=np.asarray([p for p,r in targets]),
            world_quat_xyzw=Rotation.from_matrix([r for p,r in targets]).as_quat())
        details={}; status,count=screen_proposal(proposal,model,np.eye(4),CPU,
            lambda:None,time.monotonic()+5.,details=details)
        self.assertEqual((status,count),("IK_KNOTS_PASSED",10))
        np.testing.assert_allclose(details["actual_world_tcp_m"],proposal["world_tcp_m"],atol=1e-5)
        self.assertEqual(details["joint_positions_rad"].shape,(10,7))

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_integrated_ik_filtered_area_and_export(self):
        # Stubbed model only: known feasibility interval and exact FK.
        # Headless geometry still uses the real CAD ray/clearance checks.
        class Model:
            names=[f"openarmx_left_joint{i}" for i in range(1,8)]
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,q):
                if p[0]<-.2: return None
                return np.r_[p,np.zeros(4)],0.,0.,0.
            def fk(self,q): return q[:3],Rotation.from_euler("x",180,degrees=True).as_matrix()
        wp=np.eye(4); wp[0,3]=.59
        r=self.case(world_product=wp,model_loader=Model,reach=(np.zeros(3),2.,0.))
        self.assertEqual(r["schedule_kind"],"IK_SCREENED")
        self.assertGreater(r["ik_area_mm2"],0.)
        self.assertEqual(r["covered_area_mm2"],r["ik_area_mm2"])
        self.assertTrue(all(p["ik_status"]=="IK_KNOTS_PASSED" for p in r["proposals"]))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"p.csv"; save_preview_csv(path,r)
            with path.open() as f: rows=list(csv.DictReader(f))
            knots=[x for x in rows if x["row_kind"]=="STROKE_KNOT"]
            self.assertTrue(knots)
            self.assertTrue(all(x["stroke_id"] and x["surface_ids"] and x["openarmx_left_joint1_rad"] for x in knots))
            self.assertTrue(all(x["validation_scope"]=="AXIAL_IK_KNOTS_ONLY" for x in knots))
            self.assertTrue(all(not x["preview_world_tcp_x_m"] and x["preview_spray_intent"]=="OFF"
                for x in rows if x["row_kind"]=="TRANSFER_GAP"))
            path=Path(td)/"diagnostics.csv"; save_ik_diagnostics_csv(path,r)
            with path.open() as f: diagnostics=list(csv.DictReader(f))
            self.assertTrue(all(x["record_type"]=="REJECTED_TRIAL_NOT_SCHEDULED" for x in diagnostics))
            path=Path(td)/"workspace.csv"; save_workspace_csv(path,r)
            with path.open() as f: workspace=list(csv.DictReader(f))
            self.assertTrue(any(float(x["product_world_x_m"])<.59 and
                                x["ik_status"]=="IK_KNOTS_PASSED" for x in workspace))
            for row in workspace+diagnostics:
                self.assertEqual(row["time_reference"],"OFFLINE_CONFIGURED_WORKSPACE_START")
                self.assertEqual(float(row["planning_origin_x_m"]),0.)
                self.assertEqual(float(row["current_product_x_m"]),.59)
                self.assertAlmostEqual(float(row["product_world_x_m"]),float(row["start_s"])*.03)
                self.assertEqual(row["before_current_product_x"],
                                 str(float(row["product_world_x_m"])<.59-1e-9))

    def test_gpu_seed_proposal_is_rechecked_on_cpu(self):
        import time
        from unittest.mock import patch
        from types import SimpleNamespace
        from core.conveyor_native_model import screen_proposal
        class Model:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def seeds(self,q,count): return [q,np.full(7,.1)]
            def solve(self,p,r,q):
                if q[0]<.4: return None
                return np.r_[p,np.zeros(4)],0.,0.,0.
            def fk(self,q): return q[:3],np.eye(3)
        proposal=dict(world_tcp_m=np.array([[.5,0.,0.],[.51,0.,0.]]),
            world_quat_xyzw=np.tile([0.,0.,0.,1.],(2,1)))
        def seeds(model,positions,orientations,seeds,backend,cancel):
            return [np.full(7,.5) for _ in seeds]
        with patch("core.conveyor_native_model.axial_gpu_seed_batch",side_effect=seeds) as gpu:
            status,count=screen_proposal(proposal,Model(),np.eye(4),
                SimpleNamespace(cp=object()),lambda:None,time.monotonic()+2.)
            self.assertEqual((status,count),("IK_KNOTS_PASSED",2))
            self.assertGreater(gpu.call_count,0)
        # Invalid CPU FK still cannot be accepted after a GPU proposal.
        class Invalid(Model):
            def fk(self,q): return q[:3]+.01,np.eye(3)
        with patch("core.conveyor_native_model.axial_gpu_seed_batch",side_effect=seeds):
            status,count=screen_proposal(proposal,Invalid(),np.eye(4),
                SimpleNamespace(cp=object()),lambda:None,time.monotonic()+2.)
            self.assertNotEqual(status,"IK_KNOTS_PASSED")
            self.assertEqual(count,0)

    def test_csv_marks_transfer_as_unplanned_not_a_joint_path(self):
        def stroke(i,start):
            return dict(stroke_id=i,group_id=i,strategy="FULL_TRACKING",surface_ids=(i,),
                start_s=start,end_s=start+1.,times_s=np.array([start,start+1]),
                relative_speed_mm_s=150.,world_tcp_m=np.zeros((2,3)),
                world_quat_xyzw=np.tile([0.,0.,0.,1.],(2,1)),
                ik_status="IK_KNOTS_PASSED",ik_knots_checked=2,
                joint_names=[f"openarmx_left_joint{j}" for j in range(1,8)],
                joint_positions_rad=np.zeros((2,7)),actual_world_tcp_m=np.ones((2,3))*.001,
                actual_world_quat_xyzw=np.tile([0.,0.,0.,1.],(2,1)))
        result=dict(status="TIMED_GEOMETRY_PROPOSAL_ONLY",start_x_m=.59,speed_mm_s=30.,
            proposals=[stroke(1,0.),stroke(2,2.)],transfers=[
                dict(from_stroke=1,to_stroke=2,start_s=1.,end_s=2.,duration_s=1.)])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"preview.csv"; save_preview_csv(path,result)
            with path.open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),5)
            gap=rows[2]
            self.assertEqual(gap["row_kind"],"TRANSFER_GAP")
            self.assertEqual(gap["preview_spray_intent"],"OFF")
            self.assertEqual(gap["validation_scope"],"UNPLANNED_TRANSFER_GAP")
            self.assertEqual(gap["native_preview_time_s"],"1.5")
            self.assertFalse(gap["preview_world_tcp_x_m"])
            self.assertFalse(gap["openarmx_left_joint1_rad"])
            self.assertEqual(rows[0]["ik_fk_world_tcp_x_m"],"0.001")
            self.assertEqual(rows[0]["openarmx_left_joint1_rad"],"0.0")
            times=[float(r["native_preview_time_s"]) for r in rows]
            self.assertEqual(times,sorted(times))

    def test_v3_area_target_round_robin_and_protected_surfaces(self):
        from core.conveyor_native_coverage import CoverageTargets
        pts=np.array([[0.,0,0],[1.,0,0],[20.,0,0],[40.,0,0],[60.,0,0]])
        targets=CoverageTargets(pts,np.array([1,1,2,3,4]),np.array([1,1,1,2,2]),
            np.array([1.,4.,2.,3.,100.]),np.array([1,1,1,1,0],bool),10.)
        seen=np.zeros(5,bool)
        self.assertEqual(list(targets.targets(seen,"geometry",3)),[1,3,2])
        self.assertEqual(list(targets.targets(seen,"geometry",3)),[])
        seen[1]=True
        self.assertEqual(list(targets.targets(seen,"ik",2)),[2,3])

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_v3_geometry_recovers_missing_baseline_and_exports_unique_area(self):
        from unittest.mock import patch
        from core.conveyor_native import save_surface_coverage_csv
        # Isolate the targeted algorithm from all existing stroke generators.
        base=dict(strokes=[],patch_summary={1:{"method":"raster"}},pitch_mm=10.,rejected={})
        with patch("core.conveyor_native.standard_generate",return_value=base), \
             patch("core.conveyor_native.optimize_group_coverage",return_value=([],{"blocked_stroke_indices":[]})):
            r=self.case(paint_speed=20.)  # no fixed-TCP baseline (conveyor > paint)
            self.assertEqual(r["baseline_geometry_area_mm2"],0.)
            self.assertGreater(r["potential_area_mm2"],0.)
            self.assertGreater(r["coverage_repair"]["geometry_admitted"],0)
            self.assertTrue(all(p["coverage_phase"]=="geometry" for p in r["proposals"]))
            self.assertLessEqual(r["covered_area_mm2"],r["target_area_mm2"]+1e-8)
            v,f=plate(); v=np.vstack([v,v+[0,0,20]]); f=np.vstack([f,f+4])
            blocked=self.case(v,f,labels=[1,1,2,2],allowed=[True,True,False,False],paint_speed=20.)
            self.assertEqual(blocked["potential_area_mm2"],0.)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"area.csv"; save_surface_coverage_csv(out,r)
            with out.open() as stream: rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["workspace_ik_percent"],"")
            self.assertEqual(float(rows[0]["covered_area_mm2"]),r["covered_area_mm2"])

    def test_v3_workspace_feedback_new_group_is_screened_at_exact_x(self):
        import time
        q=np.tile([0.,0.,0.,1.],(2,1)); p=np.zeros((2,3))
        def stroke(g,i):
            return Stroke(g,"repair",p,q,np.array([0.,.1]),np.array([i]),0.,1.,100.)
        candidates=[stroke(1,0)]
        calls=[]
        def repair(seen,deadline,phase):
            if len(candidates)==1:
                candidates.append(stroke(2,1))
        def screen(s,t,deadline,*,seed_hint=None):
            calls.append((s.group,t))
            return "IK_KNOTS_PASSED",len(s.local),{}
        result,_,stats,_,union=map_workspace(candidates,np.ones(2),np.eye(4),30.,150.,0.,2.,
            10.,screen,lambda:None,time.monotonic()+2.,workers=1,coverage_repair=repair,max_trials=30)
        self.assertIn(2,stats["groups"])
        self.assertTrue(any(g==2 for g,t in calls))
        self.assertTrue(union.all())
        self.assertEqual({s.group for s,*_ in result},{1,2})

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
