"""Actual TCP arc timing retains the exact target and conservative bounds."""
import unittest
import numpy as np
from Painting_Timing import (PlanRejected, retime, retime_paint,
                             validate_bounds, validate_paint_geometry, validation_samples,
                             retime_actual_tcp_arc)

class NonlinearModel:
    lower=np.full(7,-1.)
    upper=np.full(7,1.)
    def fk(self,q):
        jac=np.zeros((3,7));jac[0,0]=1.+.5*np.cos(50.*q[0])
        return np.array([q[0]+.01*np.sin(50.*q[0]),0.,0.]),np.eye(3),jac,np.zeros((3,7))

class HoleArcTimingTests(unittest.TestCase):
    def setUp(self):
        self.model=NonlinearModel()
        self.q=np.zeros((6,7));self.q[:,0]=np.linspace(0.,.2,6)
        self.poses=np.array([[*self.model.fk(q)[0],0.,0.,0.,1.] for q in self.q])
        self.v=np.full(7,2.);self.a=np.full(7,10.);self.speed=.0604
    def geometry(self,plan):
        validate_paint_geometry(plan,self.model,self.poses,list(validation_samples(plan)))
    def test_fk_arc_correction_recovers_exact_cruise(self):
        old=retime(self.q,self.model,self.v,self.a,paint_speed=self.speed)
        with self.assertRaisesRegex(PlanRejected,"cruise speed"):
            self.geometry(old)
        plan=retime_paint(self.q,self.model,self.v,self.a,paint_speed=self.speed,
                          geometry_check=self.geometry,actual_tcp_arc=True)
        self.assertEqual(plan["cruise_speed"],self.speed)
        self.assertTrue(plan["path_mode"].startswith("TCP_ARC_"))
        self.geometry(plan)
        validate_bounds(plan["spline"],self.model.lower,self.model.upper,self.v,self.a,
                        subdivide_derivatives=True)
    def test_invalid_live_limit_rejects(self):
        for invalid in (np.full(7,np.nan),np.zeros(7)):
            with self.assertRaisesRegex(PlanRejected,"live velocity"):
                retime_actual_tcp_arc(self.q,self.model,invalid,self.a,
                    paint_speed=self.speed,geometry_check=self.geometry)

    def test_never_accept_rejected_geometry(self):
        def reject(plan):
            raise PlanRejected("Original geometry rejected")
        with self.assertRaisesRegex(PlanRejected,"Original geometry rejected"):
            retime_paint(self.q,self.model,self.v,self.a,paint_speed=self.speed,
                         geometry_check=reject,actual_tcp_arc=True)
if __name__=="__main__": unittest.main()
