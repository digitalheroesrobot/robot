"""Numerical simulation and export regressions for the AT2-only speed policy."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from Adaptive_Paint_Speed import search_speed, speed_range
from Fixed_X_Dynamics import certify_or_optimize
from Painting_Timing import PlanRejected, validate_bounds, validate_paint_geometry, validation_samples
from test_validated_painting import control, LinearModel, path, poses, ContractTests
from core.painting_plan_export import write_plan


class AdaptiveSpeedTests(unittest.TestCase):
    def test_range_and_search(self):
        for bounds in [(19,350),(50,351),(200,100),(50,float('nan'))]:
            with self.assertRaises(ValueError):
                speed_range(*bounds)
        self.assertEqual(speed_range(20,350),(20.,350.))
        self.assertEqual(speed_range(350,350),(350.,350.))
        self.assertEqual(speed_range(22.1,22.1),(22.1,22.1))
        self.assertEqual(search_speed(22.1,22.1,lambda s:(s,None))[0],22.1)
        attempted=[]
        def attempt(speed):
            attempted.append(speed)
            return speed, None if speed<=172 else 'rejected'
        selected,value,_=search_speed(50,300,attempt)
        self.assertEqual((selected,value),(162.5,162.5))
        self.assertEqual(attempted,[300,250,200,150,175,162.5])
        self.assertEqual(search_speed(50,300,lambda s:(None,'failed'))[0],None)
        self.assertEqual(search_speed(50,50,lambda s:(s,None))[0],50)

    def test_real_retimer_with_joint_velocity_and_collision_checks(self):
        x=np.linspace(0,1,101)
        q=path(x)
        model=LinearModel()
        for limit,expected in [(1.,300.),(.18,175.),(.035,None)]:
            runtime=SimpleNamespace(model=model,velocity=np.full(7,limit),
                acceleration=np.full(7,10.),jerk=np.full(7,100.),
                speed=.3,checked=set(),check_cancel=lambda:None,
                at2_adaptive_speed=True,validity=lambda *a,**k:None)
            runtime.prepare=lambda *a,**kw:control.Runtime.prepare(runtime,*a,**kw)
            def attempt(speed):
                try:
                    plan=control.Runtime.prepare_paint(runtime,q,
                        dict(poses=poses(x),painting_speed_mm_s=speed))
                    return plan,None
                except PlanRejected as exc:
                    return None,str(exc)
            speed,plan,_=search_speed(50,300,attempt)
            self.assertEqual(speed,expected)
            if plan:
                validate_bounds(plan['spline'],model.lower,model.upper,runtime.velocity,
                                runtime.acceleration,runtime.jerk,subdivide_derivatives=True)
                validate_paint_geometry(plan,model,poses(x),list(validation_samples(plan)))
        runtime.velocity=np.ones(7)
        def invalid(*a,**kw): raise PlanRejected('collision')
        runtime.checked=set()
        runtime.validity=invalid
        self.assertIsNone(search_speed(50,300,attempt)[0])

    def test_wrapper_retains_winning_timing_and_geometry_on_failure(self):
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=300.,
            fixed_x_min_paint_speed_mm_s=50.), check_stop=lambda:None,
            get_logger=lambda:SimpleNamespace(info=lambda s:None))
        result=('original',)
        def preflight(node,*args,**kwargs):
            s=node.args.fixed_x_paint_speed_mm_s
            node._fixed_x_timing_profile={'speed':s}
            return result,'same',None if s<=180 else 'limit'
        with patch('Fixed_X_Dynamics._certify_at_speed',side_effect=preflight):
            self.assertEqual(certify_or_optimize(node,None,[],result,'same'),(result,'same',None))
        self.assertEqual(node._fixed_x_selected_speed_mm_s,175.)
        self.assertEqual(node._fixed_x_timing_profile,{'speed':175.})
        self.assertEqual(node.args.fixed_x_paint_speed_mm_s,300.)
        with patch('Fixed_X_Dynamics._certify_at_speed',return_value=(result,'same','collision')):
            checked,_,error=certify_or_optimize(node,None,[],result,'same')
        self.assertIs(checked,result)
        self.assertIn('No certified AT2 speed',error)
        self.assertIsNone(node._fixed_x_selected_speed_mm_s)
        self.assertIsNone(node._fixed_x_timing_profile)

    def test_export_preserves_selected_speed_and_real_motion_gate(self):
        fixture=ContractTests()
        fixture.setUp()
        self.addCleanup(fixture.tmp.cleanup)
        fixture.records=[dict(group_id=1,stroke_id=0),dict(group_id=1,stroke_id=0)]
        fixture.data['at2_speed_range_mm_s']=[50.,300.]
        fixture.data['sections'][0].update(internal_bore=False,painting_speed_mm_s=250.)
        plan=write_plan(fixture.csv,fixture.rows,fixture.data,fixture.records,np.eye(4),150.,plain_csv=True)
        job=control.load_job(fixture.csv)
        self.assertEqual(job['painting_speed_mm_s'],250.)
        self.assertEqual(job['sections'][0]['painting_speed_mm_s'],250.)
        with self.assertRaises(PlanRejected):
            control.Runtime.run(SimpleNamespace(real_motion=True),job)
        self.assertEqual(json.loads(plan.read_text())['at2_speed_range_mm_s'],[50.,300.])
        fixture.data['sections'][0]['painting_speed_mm_s']=49.
        with self.assertRaises(ValueError):
            write_plan(fixture.csv,fixture.rows,fixture.data,fixture.records,np.eye(4),150.,plain_csv=True)

