"""Headless checks for the side-only AT4 adaptive clock."""
import time
import unittest
from unittest.mock import patch
import numpy as np
from AT4_Side_Timing import clock_bounds,project_clock,adaptive_clock_candidates
import test_at2_moving_side as moving_tests
from AT4_Planner import prepare,schedule_paint_only,PlanRejected
from AT4_Scene import AnalysisBudget,BudgetExceeded

class SideTimingTests(unittest.TestCase):
    def test_clock_respects_window_corridor_and_speed(self):
        poses=np.c_[np.array([0.,-.02,-.04,-.06,-.09]),np.linspace(0,.1,5),
                    np.full(5,.2),np.tile([0,0,0,1],(5,1))]
        t=np.linspace(0.,3.,5)
        v=np.array([.03,0.,0.])
        bounds=clock_bounds(poses,t,v,np.zeros(3),(0.,.025),.35)
        self.assertIsNotNone(bounds)
        trial=project_clock(np.array([0.,.1,.2,2.9,3.]),t,bounds)
        self.assertIsNotNone(trial)
        self.assertEqual(trial[0],0.);self.assertEqual(trial[-1],3.)
        self.assertTrue(np.all(np.diff(trial)>=bounds[2]-1e-9))
        self.assertTrue(np.max(np.abs(poses[:,0]+.03*trial))<=.025+1e-9)
        self.assertIsNone(clock_bounds(poses,t,v,np.zeros(3),(.1,.005),.35))

    def test_changed_clock_reprojects_every_source(self):
        class Solver(moving_tests.Model):
            center=np.zeros(7);span=np.full(7,6.)
        m=Solver()
        t=np.array([0.,.02,.4,1.,3.])
        poses=np.c_[np.zeros(5),np.array([0,.006,.07,.08,.12]),
                    np.full(5,.2),np.tile([0,0,0,1],(5,1))]
        v=np.array([.03,0.,0.]);q=np.c_[poses[:,:3]+t[:,None]*v,np.zeros((5,4))]
        limits=(np.ones(7),np.ones(7)*5,np.ones(7)*np.inf)
        trials=list(adaptive_clock_candidates(m,poses,t,q,limits,v,np.zeros(3),.35,
                   (.045,.06),lambda:None,lambda _:None,time.monotonic()+5,rounds=2))
        self.assertTrue(trials)
        clock,result,_=trials[0]
        self.assertGreater(np.max(abs(clock-t)),1e-5)
        self.assertEqual(clock[-1],3.)
        np.testing.assert_allclose(result[:,:3],poses[:,:3]+clock[:,None]*v,atol=1e-12)

    def test_nonuniform_constrained_fit_preserves_source_clock_and_speed_cap(self):
        from AT4_Constrained_Recovery import constrained_spline_candidates
        from AT4_Planner import check_bounds
        m=moving_tests.Model()
        t=np.array([0.,.03,.15,.8,1.])
        velocity=np.array([.03,0.,0.])
        relative=np.c_[np.zeros(5),.08*t,np.full(5,.2)]
        points=relative+t[:,None]*velocity
        q=np.c_[points,np.zeros((5,4))]
        limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        fit=constrained_spline_candidates(t,list(zip(points,[np.eye(3)]*5)),
            q,m,limits,velocity,np.zeros(3),.08,lambda:None,lambda _:None,
            time.monotonic()+5.,source_times=t,axial=True,adaptive_speed_cap=.35)
        curve=next(fit)
        np.testing.assert_allclose(curve.x,t,atol=1e-12)
        np.testing.assert_allclose(curve(t),q,atol=1e-8)
        check_bounds(curve,m,limits)

    def test_side_budget_bounded_and_legacy_default_unchanged(self):
        now=[0.]
        budget=AnalysisBudget(clock=lambda:now[0])
        self.assertEqual(budget.remaining(),270.)
        before,after=budget.reserve_moving_side_search(150)
        self.assertEqual(before,270.);self.assertEqual(after,470.)
        for i in range(1,6):
            now[0]=min(i*300.,budget.end-1.)
            budget.reserve_moving_side_search(500)
        self.assertLessEqual(budget.end,1800.)
        now[0]=1800.
        with self.assertRaises(BudgetExceeded):budget.remaining()

    def test_side_reservation_and_collision_remain_mandatory(self):
        setup=moving_tests.MovingSideTests();setup.setUp()
        limits=(setup.v,setup.a,setup.j)
        item=prepare([setup.group()],setup.model,limits,setup.settings,lambda:None)[0]
        reservations=[]
        with self.assertRaises(PlanRejected):
            with patch("AT4_Side_Timing.adaptive_clock_candidates",return_value=iter(())), \
                 patch("AT4_Constrained_Recovery.constrained_spline_candidates",return_value=iter(())):
                schedule_paint_only([item],setup.model,limits,setup.settings,
                    lambda x,q:False,search_budget=lambda n:reservations.append(n) or (270.,350.))
        self.assertEqual(reservations,[5])

if __name__=="__main__":unittest.main()
