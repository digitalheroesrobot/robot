"""Offline regressions for acceleration-aware stationary painting."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Painting_Dynamics import optimize_configurations
from Painting_Timing import (retime, validation_samples, validate_paint_geometry, PlanRejected,
                             validate_bounds, _bounded_joint_path)
from Fixed_X_Dynamics import source_seeds, certify_or_optimize
from Waypoint_Alternatives import confirmed_nominal_constraints


class LinearModel:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q):
        jac=np.zeros((3,7))
        jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


class DynamicsTests(unittest.TestCase):
    def test_global_smoothing_preserves_tcp_and_removes_nullspace_spikes(self):
        n=31
        poses=np.column_stack((np.linspace(0,.45,n),np.zeros((n,5)),np.ones(n)))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((n,4))))
        seed[:,4]=.1*np.sin(np.arange(n)*2)
        model=LinearModel()
        v=np.ones(7)*2; a=np.ones(7)*1.6
        with self.assertRaises(PlanRejected):
            retime(seed,model,v,a,paint_speed=.15)
        q,corrected,d=optimize_configurations(model,targets,poses,seed,
            confirmed_nominal_constraints(targets,50),v,a,.15,45,180)
        plan=retime(q,model,v,a,paint_speed=.15)
        validate_paint_geometry(plan,model,corrected,list(validation_samples(plan)))
        self.assertEqual(plan["cruise_speed"],.15)
        np.testing.assert_allclose(corrected[:,:3],poses[:,:3],atol=1e-4)
        np.testing.assert_allclose(d,.05)
        self.assertLess(np.max(np.abs(np.diff(q[:,4],n=2))),
                        np.max(np.abs(np.diff(seed[:,4],n=2)))*.1)

    def test_source_seed_does_not_skip_to_second_loop(self):
        p=np.array([[0,0,0],[.1,0,0],[.2,0,0],[.1,0,0],[0,0,0]])
        q=np.column_stack((p,np.arange(len(p))*.1,np.zeros((len(p),3))))
        poses=np.column_stack((p,np.zeros((len(p),3)),np.ones(len(p))))
        np.testing.assert_array_equal(source_seeds(LinearModel(),q,poses),q)

    def test_sparse_joint_samples_recover_between_waypoint_seeds(self):
        q=np.zeros((2,7)); q[1,0]=.12; q[1,4]=.2
        p=np.column_stack((np.linspace(0,.12,25),np.zeros((25,5)),np.ones(25)))
        logs=[]
        seeds=source_seeds(LinearModel(),q,p,log=logs.append)
        np.testing.assert_allclose(seeds[:,0],p[:,0],atol=.00051)
        np.testing.assert_allclose(seeds[:,4],seeds[:,0]/.12*.2,atol=1e-12)
        self.assertTrue(any("between recorded" in line for line in logs))

    def test_missing_geometric_match_uses_ordered_arc_length_initializers(self):
        q=np.zeros((3,7)); q[:,0]=[0,.1,.2]; q[:,4]=[0,.2,.4]
        p=np.column_stack((np.linspace(0,.2,11),np.ones(11)*.005,
                           np.zeros((11,4)),np.ones(11)))
        logs=[]
        seeds=source_seeds(LinearModel(),q,p,log=logs.append)
        np.testing.assert_allclose(seeds[:,0],p[:,0],atol=1e-12)
        np.testing.assert_array_equal(seeds[[0,-1]],q[[0,-1]])
        self.assertTrue(any("not certified" in line for line in logs))

    def test_position_hull_subdivision_distinguishes_real_overshoot(self):
        from scipy.interpolate import BPoly
        coeff=np.zeros((3,1,7)); coeff[1,0,4]=2.0
        model=LinearModel(); model.upper[4]=1.0
        # Quadratic peak is exactly 1, despite its original Bernstein hull.
        spline=BPoly(coeff,[0.,1.])
        validate_bounds(spline,model.lower,model.upper,np.ones(7)*100,np.ones(7)*100)
        coeff[1,0,4]=2.02
        with self.assertRaisesRegex(PlanRejected,"Position limit exceeded.*joint 5"):
            validate_bounds(BPoly(coeff,[0.,1.]),model.lower,model.upper,np.ones(7)*100,np.ones(7)*100)

    def test_bounded_c2_retiming_preserves_knots_and_paint_speed(self):
        from scipy.interpolate import CubicSpline
        model=LinearModel()
        x=np.linspace(0,.6,31)
        q=np.zeros((len(x),7)); q[:,0]=x
        q[:,4]=1.998
        q[12:19,4]=2.0
        natural=CubicSpline(x,q,axis=0,bc_type="natural")
        self.assertGreater(np.max(natural(np.linspace(0,.6,3001))[:,4]),2.00001)
        bounded=_bounded_joint_path(x,q)
        np.testing.assert_allclose(bounded(x),q,atol=1e-12)
        self.assertLessEqual(float(np.max(bounded.c[:,:,4])),2.+1e-12)
        plan=retime(q,model,np.full(7,2.),np.full(7,3.),paint_speed=.15)
        self.assertEqual(plan["path_mode"],"BOUNDED_C2")
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        validate_paint_geometry(plan,model,poses,list(validation_samples(plan)))
        self.assertEqual(plan["cruise_speed"],.15)
        self.assertLessEqual(float(np.max(plan["positions"][:,4])),2.+1e-9)

    def test_true_out_of_bounds_source_knot_not_clipped(self):
        model=LinearModel()
        q=np.zeros((5,7)); q[:,0]=np.linspace(0,.4,5); q[2,4]=2.001
        with self.assertRaisesRegex(PlanRejected,"Position limit exceeded"):
            retime(q,model,np.full(7,100.),np.full(7,100.),paint_speed=.15)

    def test_fast_path_not_replanned(self):
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.),
                             _fixed_x_live_limits="live")
        result=(None,[],[],"FAST")
        with patch("Fixed_X_Dynamics.capture_section"),patch("Fixed_X_Dynamics.certify"), \
             patch("Fixed_X_Dynamics.optimize_configurations") as optimize:
            self.assertEqual(certify_or_optimize(node,None,[],result),(result,"FAST",None))
            optimize.assert_not_called()

    def test_missing_live_limits_retains_geometry_but_blocks_companion(self):
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.))
        result=(None,[],[],"FAST")
        with patch("Fixed_X_Dynamics.get_limits",side_effect=PlanRejected("missing acceleration")):
            returned,method,error=certify_or_optimize(node,None,[],result)
        self.assertIs(returned,result)
        self.assertEqual(error,"missing acceleration")
