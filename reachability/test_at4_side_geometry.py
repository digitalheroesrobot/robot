"""Geometry-first moving side AT4 regressions (no ROS or execution)."""
import time
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import BPoly,CubicSpline

from AT4_Side_Geometry import surface_guide_pose,geometry_guided_candidates,_targeted_clock
from AT4_Side_Timing import clock_bounds,dynamic_demand
from AT4_Planner import check_bounds
from test_at2_moving_side import Model as LinearModel

class GeometryTests(unittest.TestCase):
    def test_intermediate_guide_aims_at_same_surface_and_projected_phase(self):
        p0=np.zeros(3);p1=np.array([.002,0,0])
        r0=Rotation.identity();r1=Rotation.from_euler("x",3.5,degrees=True)
        d0,d1=.075,.05
        h0=p0+d0*r0.as_matrix()[:,2];h1=p1+d1*r1.as_matrix()[:,2]
        for a in (.2,.5,.8):
            guide=surface_guide_pose(p0,p1,h0,h1,d0,d1,r0,r1,a)
            self.assertIsNotNone(guide)
            p=guide[:3];r=Rotation.from_quat(guide[3:])
            np.testing.assert_allclose(p+((1-a)*d0+a*d1)*r.as_matrix()[:,2],(1-a)*h0+a*h1,atol=1e-10)
            self.assertAlmostEqual(p[0]/.002,a,places=8)
            self.assertLessEqual(np.linalg.norm(p-(p0+a*(p1-p0))),.0005)
            expected=r0*Rotation.from_rotvec(a*(r0.inv()*r1).as_rotvec())
            self.assertLessEqual((expected.inv()*r).magnitude(),np.deg2rad(.5))
        self.assertIsNone(surface_guide_pose(p0,p0,h0,h1,d0,d1,r0,r1,.5))
        self.assertIsNone(surface_guide_pose(p0,p1,h0,h1,d0,d1,r0,r1,0.))

    def test_local_clock_fit_retains_exact_conveyor_window(self):
        m=LinearModel()
        t=np.array([0.,.10,.23,.6,1.])
        v=np.array([.03,0,0])
        poses=np.c_[np.zeros(5),np.array([0.,.02,.04,.06,.08]),
                    np.full(5,.2),np.tile([0,0,0,1],(5,1))]
        q=np.c_[poses[:,:3]+v*t[:,None],np.zeros((5,4))]
        limits=(np.ones(7),np.full(7,.4),np.full(7,np.inf))
        bounds=clock_bounds(poses,t,v,np.zeros(3),(.015,.1),.35)
        trial=_targeted_clock(m,t,q,bounds,limits,v,lambda:None)
        self.assertIsNotNone(trial)
        self.assertEqual(trial[0],0.);self.assertEqual(trial[-1],t[-1])
        self.assertTrue(np.all(np.diff(trial)>=bounds[2]-1e-9))
        predicted=q.copy();predicted[:,:3]+=(trial-t)[:,None]*v
        before=dynamic_demand(BPoly.from_power_basis(CubicSpline(t,q,axis=0)),limits).max()
        after=dynamic_demand(BPoly.from_power_basis(CubicSpline(trial,predicted,axis=0)),limits).max()
        self.assertLess(after,before)
    
    def test_axial_roll_is_free_only_for_moving_side_not_spray_tilt(self):
        from Painting_Timing import validate_paint_geometry,PlanRejected,SIDE_ADAPTIVE_PROFILE
        class RollModel(LinearModel):
            def fk(self,q):
                p,_,jp,ja=super().fk(q)
                r=Rotation.from_rotvec([q[4],0.,q[3]]).as_matrix()
                return p,r,jp,ja
        model=RollModel()
        t=np.array([0.,.5,1.])
        q=np.zeros((3,7));q[:,0]=.08*t;q[1,3]=np.deg2rad(8.)
        poses=np.c_[q[[0,2],:3],np.tile([0,0,0,1],(2,1))]
        source=t[[0,2]]
        def make_plan(joints):
            spline=BPoly.from_power_basis(CubicSpline(t,joints,axis=0))
            samples=[(float(x),spline(x)) for x in np.linspace(0,1,21)]
            return dict(spline=spline,times=t,duration=1.,cruise_speed=.08,
                side_max_speed=.35,speed_profile=SIDE_ADAPTIVE_PROFILE,_at4_moving_side=True),samples
        plan,samples=make_plan(q)
        checked=[]
        validate_paint_geometry(plan,model,poses,samples,source_times=source,
            axial_roll_free=True,sample_validator=lambda *args:checked.append(args))
        self.assertEqual(len(checked),len(samples))
        with self.assertRaisesRegex(PlanRejected,"TCP corridor"):
            validate_paint_geometry(plan,model,poses,samples,source_times=source)
        with self.assertRaisesRegex(PlanRejected,"requires a moving side"):
            validate_paint_geometry(dict(plan,_at4_moving_side=False),model,poses,samples,
                source_times=source,axial_roll_free=True)
        q[1,4]=np.deg2rad(2.)
        bad,bad_samples=make_plan(q)
        with self.assertRaisesRegex(PlanRejected,"spray axis"):
            validate_paint_geometry(bad,model,poses,bad_samples,source_times=source,axial_roll_free=True)

    def test_original_source_witnesses_and_fixed_window_survive_guides(self):
        m=LinearModel()
        t=np.array([0.,.8,1.6,2.4,3.])
        v=np.array([.03,0,0]);offset=np.array([.05,0,0])
        poses=np.c_[np.zeros(5),.03*t,np.full(5,.2),np.tile([0,0,0,1],(5,1))]
        hits=poses[:,:3]+[0,0,.05];dist=np.full(5,.05)
        q=np.c_[poses[:,:3]+offset+t[:,None]*v,np.zeros((5,4))]
        limits=(np.ones(7),np.full(7,10.),np.full(7,np.inf))
        snapshots=[]
        # Force one ordered intermediate guide; it may never replace source 1 or 2.
        def insertion(curve,clock,u,*args,**kwargs):
            snapshots.append(u.copy())
            if len(snapshots)>1:return [],0.
            a=.5;when=(clock[1]+clock[2])/2
            p=(poses[1]+poses[2])/2
            return [(2.,1.5,when,p,curve(when))],2.
        with patch("AT4_Side_Geometry._insertion_candidates",side_effect=insertion):
            result=list(geometry_guided_candidates(m,poses,t,q,limits,v,offset,.35,(.095,.1),
                (hits,dist),lambda:None,lambda _:None,time.monotonic()+5,rounds=2))
        self.assertEqual(len(result),2)
        spline,clock=result[-1]
        self.assertEqual(len(spline.x),6)
        self.assertEqual(len(clock),5)
        np.testing.assert_allclose(clock,t)
        np.testing.assert_allclose(spline(clock)[:,:3],poses[:,:3]+offset+clock[:,None]*v,atol=1e-10)
        check_bounds(spline,m,limits)
        self.assertEqual(clock[0],0.)
        self.assertEqual(clock[-1],t[-1])

if __name__=="__main__":unittest.main()
