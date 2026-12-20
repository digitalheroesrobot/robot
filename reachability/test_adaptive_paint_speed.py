"""Offline tests for the explicitly bounded 100–150 mm/s simulation policy."""
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from Painting_Timing import (PlanRejected, retime, retime_paint, paint_timing_summary,
                             validation_samples, validate_paint_geometry, validate_bounds)
import test_validated_painting as fixtures
from test_validated_painting import LinearModel, control


class AdaptiveTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=LinearModel()
        x=np.linspace(0.,.6,121)
        cls.q=np.zeros((len(x),7))
        cls.q[:,0]=x
        cls.q[:,5]=.15*np.tanh((x-.3)/.06)
        cls.v=np.ones(7)
        cls.v[5]=.28
        cls.a=np.full(7,6.)
        cls.poses=np.column_stack((cls.q[:,:3],np.zeros((len(x),3)),np.ones(len(x))))
        cls.plan=retime_paint(cls.q,cls.model,cls.v,cls.a,paint_speed=.15,minimum_speed=.1,
            geometry_check=lambda p:validate_paint_geometry(p,cls.model,cls.poses,list(validation_samples(p))))

    def test_local_target_range_and_full_geometry_bounds(self):
        p=self.plan
        report=paint_timing_summary(p)
        self.assertEqual(report["profile"],"ADAPTIVE_LOCAL_C2")
        self.assertGreaterEqual(report["min_cruise_mm_s"],100.-1e-8)
        self.assertAlmostEqual(report["max_cruise_mm_s"],150.,places=6)
        self.assertLess(report["min_cruise_mm_s"],125.)
        self.assertTrue(all(100.<=v<=150. for _,v in report["cruise_reference_knots"]))
        json.dumps(report,allow_nan=False)
        np.testing.assert_allclose(p["positions"][[0,-1]],self.q[[0,-1]],atol=1e-10)
        np.testing.assert_allclose(p["velocities"][[0,-1]],0.,atol=1e-10)
        np.testing.assert_allclose(p["accelerations"][[0,-1]],0.,atol=1e-10)
        validate_bounds(p["spline"],self.model.lower,self.model.upper,self.v,self.a,
                        subdivide_derivatives=True)
        validate_paint_geometry(p,self.model,self.poses,list(validation_samples(p)))
        base=retime(self.q,self.model,self.v,self.a,paint_speed=.1)
        self.assertLess(p["duration"],base["duration"])

    def test_local_acceleration_limited_sixth_joint(self):
        v=np.full(7,2.)
        a=np.full(7,6.)
        a[5]=.45
        with self.assertRaisesRegex(PlanRejected,"Acceleration"):
            retime(self.q,self.model,v,a,paint_speed=.15)
        p=retime_paint(self.q,self.model,v,a,paint_speed=.15,minimum_speed=.1,
            geometry_check=lambda p:validate_paint_geometry(p,self.model,self.poses,list(validation_samples(p))))
        self.assertEqual(p["speed_profile"],"ADAPTIVE_LOCAL_C2")
        self.assertGreaterEqual(p["min_cruise_speed"],.1)
        self.assertAlmostEqual(p["max_cruise_speed"],.15)
        validate_bounds(p["spline"],self.model.lower,self.model.upper,v,a,subdivide_derivatives=True)

    def test_unsupported_policy_rejected_even_on_fast_path(self):
        with self.assertRaisesRegex(PlanRejected,"Unsupported adaptive"):
            retime_paint(self.q,self.model,self.v,self.a,paint_speed=.15,minimum_speed=.09)

    def test_legacy_strict_rejection_unmodified(self):
        with self.assertRaises(PlanRejected):
            retime_paint(self.q,self.model,self.v,self.a,paint_speed=.15)

    def test_fast_path_does_not_enter_adaptive_search(self):
        with patch("Painting_Timing._adaptive_warp") as fallback:
            q=self.q.copy()
            q[:,5]=0.
            p=retime_paint(q,self.model,self.v,self.a,paint_speed=.15,minimum_speed=.1)
            self.assertEqual(p["cruise_speed"],.15)
            fallback.assert_not_called()

    def test_does_not_permit_below_minimum(self):
        with self.assertRaisesRegex(PlanRejected,"100 mm/s minimum not certified"):
            retime_paint(self.q,self.model,self.v*.01,self.a,paint_speed=.15,minimum_speed=.1)

    def test_outside_position_bounds_never_clipped(self):
        q=self.q.copy()
        q[3,5]=3.
        with self.assertRaises(PlanRejected):
            retime_paint(q,self.model,self.v,self.a,paint_speed=.15,minimum_speed=.1)

    def test_bad_geometry_rejects_even_at_minimum(self):
        bad=self.poses.copy()
        bad[60,1]=.02
        with self.assertRaises(PlanRejected):
            retime_paint(self.q,self.model,self.v,self.a,paint_speed=.15,minimum_speed=.1,
                geometry_check=lambda p:validate_paint_geometry(p,self.model,bad,list(validation_samples(p))))

    def test_uniform_fallback_reports_reduced_target(self):
        with patch("Painting_Timing._adaptive_warp",side_effect=PlanRejected("test")):
            p=retime_paint(self.q,self.model,self.v,self.a,paint_speed=.15,minimum_speed=.1)
        report=paint_timing_summary(p)
        self.assertEqual(report["profile"],"ADAPTIVE_UNIFORM_MINIMUM")
        self.assertEqual(report["min_cruise_mm_s"],100.)
        self.assertEqual(report["target_mm_s"],150.)

    def test_analysis_certifies_same_policy_and_reports_profile(self):
        import Fixed_X_Dynamics as dynamics
        logs=[]
        seen=[]
        node=SimpleNamespace(check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=logs.append),
                             state_valid=lambda q:(seen.append(q) is None,SimpleNamespace(contacts=[])))
        section={"segments":[{"kind":"paint","positions":self.q.tolist()}],"poses":self.poses.tolist()}
        stub=SimpleNamespace(left_positions=lambda state:state,set_left_positions=lambda state,q:q)
        with patch.dict(sys.modules,{"Reachability_Search":stub}), \
             patch.object(dynamics,"retime_paint",return_value=self.plan) as timer:
            dynamics.certify(node,self.q[0],section,(self.model,self.v,self.a,None),.15)
            self.assertEqual(timer.call_args.kwargs["minimum_speed"],.1)
            self.assertEqual(node._fixed_x_timing_profile["profile"],"ADAPTIVE_LOCAL_C2")
            self.assertEqual(len(seen),len(list(validation_samples(self.plan))))
            node.state_valid=lambda q:(False,SimpleNamespace(contacts=[]))
            with self.assertRaisesRegex(PlanRejected,"collision"):
                dynamics.certify(node,self.q[0],section,(self.model,self.v,self.a,None),.15)

    def test_controller_checks_every_adaptive_sample_and_rejects_collision(self):
        runtime=control.Runtime.__new__(control.Runtime)
        runtime.model=self.model
        runtime.velocity=self.v
        runtime.acceleration=self.a
        runtime.jerk=None
        runtime.speed=.15
        runtime.adaptive_min_speed=.1
        runtime.checked=set()
        runtime.check_cancel=lambda:None
        calls=[]
        def validity(q,label,**kw):
            calls.append(label)
            if len(calls)==10:
                raise PlanRejected("Synthetic collision")
        runtime.validity=validity
        # Inject only the already-certified timing; keep actual Runtime.prepare
        # geometry and per-sample collision gate.
        with patch.object(control,"retime_paint",return_value=self.plan) as timer:
            with self.assertRaisesRegex(PlanRejected,"Synthetic collision"):
                runtime.prepare(self.q,self.poses)
            self.assertEqual(timer.call_args.kwargs["minimum_speed"],.1)
        self.assertEqual(len(calls),10)


class AdaptiveContractTests(unittest.TestCase):
    def setUp(self):
        # Reuse the established exact CSV/JSON export fixture without inheriting
        # unrelated STL tests.
        self.fixture=fixtures.ContractTests("test_export_and_load")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_policy_survives_export_and_load(self):
        self.fixture.data["adaptive_min_paint_speed_mm_s"]=100.
        p=self.fixture.export()
        self.assertEqual(control.load_job(self.fixture.csv)["adaptive_min_paint_speed_mm_s"],100.)
        with self.assertRaisesRegex(ValueError,"Adaptive painting range changed"):
            fixtures.write_plan(self.fixture.csv,self.fixture.rows,self.fixture.data,self.fixture.records,np.eye(4),120.)
        # Malformed or unauthorized lower minimum cannot be accepted.
        for value in (99.,0.,True,"100"):
            data=json.loads(p.read_text());data["adaptive_min_paint_speed_mm_s"]=value;p.write_text(json.dumps(data))
            with self.assertRaises(PlanRejected):
                control.load_job(self.fixture.csv)

    def test_legacy_plan_remains_strict(self):
        self.fixture.export()
        self.assertNotIn("adaptive_min_paint_speed_mm_s",control.load_job(self.fixture.csv))
