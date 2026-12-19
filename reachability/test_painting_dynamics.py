"""Offline regressions for acceleration-aware stationary painting."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Painting_Dynamics import optimize_configurations
from Painting_Timing import retime, validation_samples, validate_paint_geometry, PlanRejected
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
