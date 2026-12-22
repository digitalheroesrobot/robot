"""Numerical tests for explicit bore impact speed; no ROS or motor commands."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Painting_Timing import (SurfaceSpeedModel, bore_surface_distance, surface_path_points,
    retime_paint, validate_paint_geometry, validation_samples, PlanRejected)

class ArcModel:
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    def fk(self,q):
        r=Rotation.from_euler("y",q[0]).as_matrix()
        axis=r[:,2]
        derivative=np.cross([0.,1.,0.],axis)
        jp=np.zeros((3,7));ja=jp.copy()
        jp[:,0]=.01*derivative;ja[:,0]=derivative
        return .01*axis,r,jp,ja

class SurfaceTimingTests(unittest.TestCase):
    def setUp(self):
        self.model=ArcModel()
        self.q=np.zeros((31,7));self.q[:,0]=np.linspace(-.5,.5,31)
        self.poses=np.array([[*p,*Rotation.from_matrix(r).as_quat()]
            for p,r,*_ in (self.model.fk(q) for q in self.q)])
        self.v=np.ones(7)*5.;self.a=np.ones(7)*10.
    def test_impact_jacobian_and_arc(self):
        adapter=SurfaceSpeedModel(self.model,.05)
        q=self.q[10]
        p,r,jac,_=adapter.fk(q)
        h=np.zeros(7);h[0]=1e-6
        np.testing.assert_allclose(jac[:,0],(adapter.fk(q+h)[0]-adapter.fk(q-h)[0])/2e-6,atol=1e-9)
        np.testing.assert_allclose(surface_path_points(self.poses,.05),
            [adapter.fk(q)[0] for q in self.q])
        self.assertAlmostEqual(np.linalg.norm(p),.06)
    def test_surface_cruise_and_original_corridor(self):
        plan=retime_paint(self.q,self.model,self.v,self.a,paint_speed=.03,surface_distance_m=.05)
        samples=list(validation_samples(plan))
        validate_paint_geometry(plan,self.model,self.poses,samples,maximum_speed=.0315,surface_distance_m=.05)
        # The same joint trajectory does not meet 30 mm/s TCP cruise.
        with self.assertRaises(PlanRejected):
            validate_paint_geometry(plan,self.model,self.poses,samples,maximum_speed=.0315)
        # The new speed metric cannot admit a moved TCP target.
        bad=self.poses.copy();bad[0,0]+=.005
        with self.assertRaises(PlanRejected):
            validate_paint_geometry(plan,self.model,bad,samples,maximum_speed=.0315,surface_distance_m=.05)
    def test_metadata_is_explicit_bore_only(self):
        self.assertIsNone(bore_surface_distance({}))
        self.assertEqual(bore_surface_distance(dict(internal_bore=True,paint_surface_distance_m=.05)),.05)
        for value in (0.,-.05,float("nan"),True,.04):
            with self.assertRaises(PlanRejected):
                bore_surface_distance(dict(internal_bore=True,paint_surface_distance_m=value))
        with self.assertRaises(PlanRejected):
            bore_surface_distance(dict(internal_bore=False,paint_surface_distance_m=.05))
    def test_joint_position_limits_still_apply(self):
        bad=self.q.copy();bad[15,0]=3.1
        with self.assertRaises(PlanRejected):
            retime_paint(bad,self.model,self.v,self.a,paint_speed=.03,surface_distance_m=.05)
if __name__=="__main__":unittest.main()
