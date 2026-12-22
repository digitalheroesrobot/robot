"""Headless moving-conveyor numerical simulation; no ROS or real hardware."""
import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from AT4_Planner import (PlanRejected, Cancelled, prepare, schedule, export_csv,
                         sample_times, transfer, full_pose_ik, initial_x_candidates,
                         schedule_initial_x, _continuation_ik)
from Painting_Timing import retime_paint


class LinearRobot:
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    def fk(self,q):
        jac=np.zeros((3,7)); jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


def exact_ik(model,p,r,seed):
    q=seed.copy(); q[:3]=p
    return q


class AT4Tests(unittest.TestCase):
    def setUp(self):
        self.model=LinearRobot()
        self.limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        self.settings=dict(conveyor=.03,current_x=.59,axis=[1.,0.,0.],
            x_min=.59,x_max=1.2,resolution=.005,paint_speed=.15,nominal_mm=50.,scale=1.)
        self.initial=np.array([0.,0.,.2,0.,0.,0.,0.])

    def group(self,gid,x,y):
        q=np.zeros((21,7)); q[:,0]=np.linspace(0.,.15,21); q[:,1]=y; q[:,2]=.2
        poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
        source=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
                     surface_point_product=p[:3]+[0,0,.05]) for p in poses]
        section=dict(poses=poses,source_rows=list(range(1,len(q)+1)),section=1,internal_bore=False,
            painting_speed_mm_s=150.,segments=[dict(kind="paint",positions=q)])
        return dict(group_id=gid,selected_x_m=x,validated_job=dict(
            source_records=source,approved_tilt_deg=10.,robot_product_transform=np.eye(4),
            plan=dict(world_x_m=x,sections=[section])))

    def inputs(self,x2=.66):
        return prepare([self.group(1,.59,0),self.group(2,x2,.1)],self.model,self.limits,self.settings,lambda:None)

    def run_schedule(self,items,collision=lambda t,q:True):
        return schedule(items,self.model,self.limits,self.initial,self.settings,collision,ik=exact_ik)

    def atx_group(self,gid,x,speed=200.,window=None):
        group=self.group(gid,x,.01*gid)
        job=group["validated_job"]
        duration=150./speed
        window=duration if window is None else window
        for row in job["source_records"]:
            row.update(_atx_target_speed_mm_s=speed,_atx_end_x_m=x+.03*window,
                       _atx_window_s=window,_atx_painting_time_s=duration)
        job["plan"]["at2_speed_range_mm_s"]=[speed,speed]
        job["plan"]["sections"][0]["painting_speed_mm_s"]=speed
        return group

    def test_atx_fixed_start_speed_time_and_moving_compensation(self):
        settings=dict(self.settings,paint_speed=.3,current_x=.9)
        groups=[self.atx_group(1,.72),self.atx_group(2,.82,175.)]
        items=prepare(groups,self.model,self.limits,settings,lambda:None)
        checked=[]
        with patch("AT4_Planner.initial_x_candidates",side_effect=AssertionError("Unexpected X search")):
            phases,chosen=schedule_initial_x(items,self.model,self.limits,self.initial,settings,
                lambda x,q:checked.append(x) or True,ik=exact_ik)
        painting=[(t,p,i) for t,p,i in phases if i]
        for (t,p,i),g in zip(painting,groups):
            x=g["selected_x_m"]
            self.assertAlmostEqual(chosen["current_x"]+.03*t,x)
            self.assertAlmostEqual(i["speed"],g["validated_job"]["source_records"][0]["_atx_target_speed_mm_s"]/1000)
            self.assertAlmostEqual(p["duration"],.15/i["speed"])
            self.assertAlmostEqual(p["spline"](p["duration"])[0],.15+.03*p["duration"])
        for (t,a,_),(u,b,_) in zip(phases,phases[1:]):
            self.assertAlmostEqual(t+a["duration"],u)
            for n in range(3):
                np.testing.assert_allclose(a["spline"](a["duration"],n),b["spline"](0.,n),atol=1e-8)
        self.assertTrue(checked)

    def test_atx_reference_failure_recovers_in_moving_frame(self):
        settings=dict(self.settings,paint_speed=.3,current_x=.9)
        g=self.atx_group(1,.72)
        q=g["validated_job"]["plan"]["sections"][0]["segments"][0]["positions"]
        # A redundant joint can make the stationary ref timing invalid;
        # direct moving IK may choose a smoother redundant configuration.
        q[:,6]=.1*np.sin(np.arange(len(q))*np.pi/2.)
        logs=[]
        items=prepare([g],self.model,self.limits,settings,lambda:None,logs.append)
        self.assertTrue(items[0]["variants"][0][1]["_at4_pose_proposal"])
        self.assertTrue(any("reference rejected" in line for line in logs))
        def smooth_ik(model,p,r,seed):
            q=exact_ik(model,p,r,seed)
            q[6]=0.
            return q
        phases,chosen=schedule_initial_x(items,self.model,self.limits,self.initial,settings,
            lambda x,q:True,ik=smooth_ik)
        start,p,item=next(phase for phase in phases if phase[2])
        self.assertAlmostEqual(chosen["current_x"]+.03*start,.72)
        self.assertAlmostEqual(p["duration"],.75)
        self.assertAlmostEqual(p["spline"](.75)[0],.15+.03*.75)
        # Proposals may never pass on IK alone.
        with self.assertRaisesRegex(PlanRejected,"moving schedule"):
            schedule_initial_x(items,self.model,self.limits,self.initial,settings,
                lambda x,q:x<.72,ik=smooth_ik)

    def test_atx_bad_duration_preserves_detailed_failure(self):
        g=self.atx_group(1,.72)
        for r in g["validated_job"]["source_records"]:
            r["_atx_painting_time_s"]=.3
        with self.assertRaisesRegex(PlanRejected,"requires .*mm/s"):
            prepare([g],self.model,self.limits,dict(self.settings,paint_speed=.3),lambda:None)

    def test_atx_stale_or_incomplete_timing_rejected(self):
        settings=dict(self.settings,paint_speed=.3)
        g=self.atx_group(1,.72)
        with self.assertRaises(PlanRejected):
            prepare([g],self.model,self.limits,dict(settings,conveyor=.04),lambda:None)
        g["validated_job"]["source_records"][0].pop("_atx_window_s")
        with self.assertRaisesRegex(PlanRejected,"metadata incomplete"):
            prepare([g],self.model,self.limits,settings,lambda:None)

    def test_atx_conflicting_windows_do_not_shift_or_drop(self):
        settings=dict(self.settings,paint_speed=.3)
        items=prepare([self.atx_group(1,.72),self.atx_group(2,.725)],self.model,self.limits,settings,lambda:None)
        with self.assertRaises(PlanRejected):
            schedule_initial_x(items,self.model,self.limits,self.initial,settings,lambda x,q:True,ik=exact_ik)

    def test_at2_adaptive_speed_intersection_and_moving_revalidation(self):
        group=self.group(1,.59,0.)
        plan=group["validated_job"]["plan"]
        plan["at2_speed_range_mm_s"]=[50.,300.]
        section=plan["sections"][0]
        for selected,expected in [(300.,.15),(175.,.15),(100.,.1),(50.,.05)]:
            section["painting_speed_mm_s"]=selected
            items=prepare([group],self.model,self.limits,self.settings,lambda:None)
            speeds=[speed for speed,_ in items[0]["variants"]]
            self.assertAlmostEqual(speeds[0],expected)
            self.assertTrue(all(.05<=v<=expected for v in speeds))
        section["painting_speed_mm_s"]=175.
        items=prepare([group],self.model,self.limits,self.settings,lambda:None)
        checked=[]
        phases=self.run_schedule(items,lambda t,q:checked.append(t) or True)
        self.assertEqual([item["group"] for _,_,item in phases if item],[1])
        self.assertTrue(checked)
        self.assertLessEqual(next(item["speed"] for _,_,item in phases if item),.15)

    def test_at2_speed_policy_rejects_invalid_or_nonoverlapping_ranges(self):
        group=self.group(1,.59,0.)
        plan=group["validated_job"]["plan"]
        section=plan["sections"][0]
        for bounds,selected in [([50.,300.],301.),([49.,300.],150.),
                                ([200.,300.],250.),([50.,300.],49.),
                                ([50.,300.],float("nan"))]:
            plan["at2_speed_range_mm_s"]=bounds
            section["painting_speed_mm_s"]=selected
            with self.assertRaises(PlanRejected):
                prepare([group],self.model,self.limits,self.settings,lambda:None)
        plan.pop("at2_speed_range_mm_s")
        section["painting_speed_mm_s"]=100.
        with self.assertRaises(PlanRejected):
            prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_two_groups_motion_and_transfers(self):
        checks=[]
        result=self.run_schedule(self.inputs(),lambda t,q:checks.append((t,q.copy())) or True)
        self.assertEqual([item["group"] for _,_,item in result if item],[1,2])
        for (t,a,_),(u,b,_) in zip(result,result[1:]):
            self.assertAlmostEqual(t+a["duration"],u)
            for derivative in range(3):
                np.testing.assert_allclose(a["spline"](a["duration"],derivative),b["spline"](0.,derivative),atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"at4.csv"
            export_csv(path,result,self.model,self.settings)
            with path.open() as f: rows=list(csv.DictReader(f))
            t=np.array([float(r["at4_time_s"]) for r in rows])
            self.assertTrue(np.all(np.diff(t)>0))
            np.testing.assert_allclose([float(r["product_world_x_m"]) for r in rows],.59+.03*t,atol=1e-8)
            self.assertEqual({r["spray_on"] for r in rows},{"0","1"})
            self.assertNotIn("x",rows[0]) # rejects legacy Cartesian execution
            self.assertGreater(len(checks),len(rows))
            Path(str(path)+".plan.json").touch()
            with self.assertRaises(ValueError): export_csv(path,result,self.model,self.settings)

    def test_initial_x_search_both_directions_and_more_time(self):
        self.settings.update(x_min=.45,x_max=1.2)
        items=self.inputs()
        candidates=initial_x_candidates(items,self.settings)
        self.assertTrue(any(x<.59 for x in candidates))
        self.assertTrue(any(x>.59 for x in candidates))
        self.assertIn(.45,candidates)
        logs=[]; checks=[]
        phases,chosen=schedule_initial_x(items,self.model,self.limits,self.initial,
            self.settings,lambda x,q:checks.append(x) or True,log=logs.append,ik=exact_ik)
        self.assertEqual([item["group"] for _,_,item in phases if item],[1,2])
        self.assertTrue(any("from configured" in line and "-" in line.split("(")[-1] for line in logs))
        self.assertTrue(any("from configured" in line and "+" in line.split("(")[-1] for line in logs))
        self.assertTrue(checks)
        self.assertEqual(self.settings["current_x"],.59)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"moving.csv"
            export_csv(path,phases,self.model,chosen)
            with path.open() as f: rows=list(csv.DictReader(f))
            t=np.array([float(r["at4_time_s"]) for r in rows])
            x=np.array([float(r["product_world_x_m"]) for r in rows])
            self.assertAlmostEqual(x[0],chosen["current_x"],places=8)
            np.testing.assert_allclose(x,chosen["current_x"]+.03*t,atol=1e-8)
            self.assertTrue(np.all(np.diff(x)>0))

    def test_bidirectional_initial_candidates_can_recover_failed_configured_x(self):
        self.settings.update(x_min=.45,x_max=1.2)
        # Simulated collision at the configured initial placement and downstream.
        # A valid upstream initial placement must be found without reversing motion.
        items=self.inputs()
        calls=[]
        def collision(x,q):
            calls.append(x)
            return not (abs(x-.59)<1e-9 and np.allclose(q,self.initial,atol=1e-12))
        phases,selected=schedule_initial_x(items,self.model,self.limits,self.initial,
            self.settings,collision,ik=exact_ik)
        self.assertNotAlmostEqual(selected["current_x"],.59,places=9)
        self.assertEqual(len([i for _,_,i in phases if i]),2)

    def test_continuation_retries_at2_seed_without_relaxing_ik(self):
        stationary=np.zeros(7); predicted=np.ones(7)*.1
        calls=[]
        def solve(model,p,r,seed):
            calls.append(seed.copy())
            if np.allclose(seed,predicted): raise PlanRejected("seed failed")
            return exact_ik(model,p,r,seed)
        q=_continuation_ik(self.model,np.array([.2,.1,.3]),np.eye(3),
            stationary,predicted,None,lambda:None,solve,lambda _:None)
        self.assertEqual(len(calls),2)
        np.testing.assert_allclose(q[:3],[.2,.1,.3])
        with self.assertRaises(PlanRejected):
            _continuation_ik(self.model,np.zeros(3),np.eye(3),stationary,predicted,
                None,lambda:None,lambda *_: (_ for _ in ()).throw(PlanRejected("no pose")),
                lambda _:None)

    def test_initial_x_search_never_accepts_collision_or_partial(self):
        self.settings.update(x_min=.45,x_max=1.2)
        # Fast isolated orchestration test: simulate each candidate rejecting.
        with patch("AT4_Planner.schedule",side_effect=PlanRejected("Moving scene rejected")) as attempt:
            with self.assertRaisesRegex(PlanRejected,"not proof of infeasibility"):
                schedule_initial_x(self.inputs(),self.model,self.limits,self.initial,
                    self.settings,lambda *_:True,ik=exact_ik)
        self.assertGreater(attempt.call_count,6)

    def test_all_initial_collisions_block_before_ik(self):
        self.settings.update(x_min=.45,x_max=1.2)
        with patch("AT4_Planner.schedule") as attempt:
            with self.assertRaisesRegex(PlanRejected,"initial collision"):
                schedule_initial_x(self.inputs(),self.model,self.limits,self.initial,
                    self.settings,lambda *_:False,ik=exact_ik)
        attempt.assert_not_called()

    def test_zero_speed_does_not_reposition(self):
        self.settings.update(conveyor=0.,x_min=.45,x_max=1.2)
        self.assertEqual(initial_x_candidates(self.inputs(),self.settings),[.59])
        with self.assertRaises(PlanRejected):
            schedule_initial_x(self.inputs(),self.model,self.limits,self.initial,
                 self.settings,lambda *_:True,ik=exact_ik)

    def test_zero_speed_and_different_confirmed_x(self):
        self.settings["conveyor"]=0.
        with self.assertRaisesRegex(PlanRejected,"Zero conveyor"):
            self.run_schedule(self.inputs())
        result=self.run_schedule(self.inputs(x2=.59))
        self.assertEqual(sum(item is not None for _,_,item in result),2)

    def test_collision_rejects_entire_schedule(self):
        with self.assertRaisesRegex(PlanRejected,"No complete"):
            self.run_schedule(self.inputs(),lambda t,q:False)

    def test_missing_rows_and_repeats_rejected(self):
        g=self.group(1,.59,0)
        g["validated_job"]["source_records"][0]["_repeat_count"]=2
        with self.assertRaisesRegex(PlanRejected,"repeated"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)

    def test_cancelled(self):
        def stop(): raise Cancelled("stop")
        with self.assertRaises(Cancelled):
            schedule(self.inputs(),self.model,self.limits,self.initial,self.settings,lambda *_:True,stop=stop)

    def test_joint_bounds_on_transfer(self):
        with self.assertRaises(PlanRejected):
            transfer(self.model,self.limits,np.zeros(7),np.zeros(7),np.zeros(7),
                     np.ones(7)*4,np.zeros(7),np.zeros(7),10.)

    def test_default_full_pose_ik_and_bore_ladder(self):
        q=full_pose_ik(self.model,np.array([.2,.1,.3]),np.eye(3),self.initial)
        np.testing.assert_allclose(q[:3],[.2,.1,.3],atol=1e-5)
        group=self.group(1,.59,0)
        group["validated_job"]["plan"]["sections"][0]["internal_bore"]=True
        for row in group["validated_job"]["source_records"]:
            row["surface_point_source"]="INTERNAL_BORE_SURFACE"
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertEqual([round(speed*1000) for speed,_ in item["variants"]],[150,125,100,75,50])

    def test_surface_hit_and_standoff_rejection(self):
        group=self.group(1,.59,0)
        group["validated_job"]["source_records"][4]["surface_point_product"]-=np.array([0,0,.01])
        with self.assertRaisesRegex(PlanRejected,"surface witness"):
            prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_unreachable_window(self):
        items=self.inputs()
        self.settings["x_max"]=.60
        with self.assertRaises(PlanRejected): self.run_schedule(items)

if __name__=="__main__": unittest.main()
