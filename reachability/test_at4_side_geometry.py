"""Geometry-first moving side AT4 regressions (no ROS or execution)."""
import time
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import BPoly,CubicSpline

from AT4_Side_Geometry import surface_guide_pose,balanced_surface_guide,geometry_guided_candidates,_targeted_clock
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

    def test_balanced_side_guide_handles_sharp_standoff_change(self):
        # Synthetic example: exact hit and unchanged projected phase would
        # require exceeding the allowed axis or position corridor. All three
        # original tolerances nevertheless have a simultaneous solution.
        p0=np.zeros(3);p1=np.array([.0045,0.,0.])
        r0=Rotation.identity();r1=Rotation.from_euler("x",2.5,degrees=True)
        d0,d1=.05,.16
        h0=p0+d0*r0.as_matrix()[:,2];h1=p1+d1*r1.as_matrix()[:,2]
        a=.35
        self.assertIsNone(surface_guide_pose(p0,p1,h0,h1,d0,d1,r0,r1,a))
        guide=balanced_surface_guide(p0,p1,h0,h1,d0,d1,r0,r1,a)
        self.assertIsNotNone(guide)
        p=guide[:3];r=Rotation.from_quat(guide[3:])
        axis=r.as_matrix()[:,2];expected=(r0*Rotation.from_rotvec(
            a*(r0.inv()*r1).as_rotvec())).as_matrix()[:,2]
        self.assertAlmostEqual(float((p-p0)@(p1-p0)/((p1-p0)@(p1-p0))),a,places=10)
        self.assertLess(np.linalg.norm(p-(p0+a*(p1-p0))),.0005)
        self.assertLess(np.arctan2(np.linalg.norm(np.cross(expected,axis)),expected@axis),np.deg2rad(.5))
        self.assertLess(np.linalg.norm(p+((1-a)*d0+a*d1)*axis-((1-a)*h0+a*h1)),.0001)
        self.assertIsNone(balanced_surface_guide(p0,p0,h0,h1,d0,d1,r0,r1,a))
        self.assertIsNone(balanced_surface_guide(p0,p1,h0,h1,d0,d1,r0,r1,0.))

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

    def test_spatial_recovery_matches_projected_phase_and_exact_witnesses(self):
        from AT4_Constrained_Recovery import _side_spatial_targets
        anchors=np.array([0.,1.,2.])
        grid=np.array([0.,.5,1.,1.5,2.])
        xyz=np.array([[0.,0.,.2],[0.,.04,.2],[0.,.08,.2]])
        rotations=Rotation.from_euler("x",np.array([[0.],[10.],[20.]]),degrees=True)
        distances=np.array([.05,.06,.07])
        hits=xyz+distances[:,None]*rotations.as_matrix()[:,:,2]
        v=np.array([.03,0.,0.]);offset=np.array([.1,0.,0.])
        points=np.array([[0.,0.,.2],[0.,.03,.2],[0.,.043,.2],[0.,.05,.2],[0.,.08,.2]])+offset+grid[:,None]*v
        result=_side_spatial_targets(grid,anchors,xyz,rotations,hits,distances,points,v,offset)
        pp,axes,aim,d,phase_jac,edge,axis_d,hit_edge,distance_edge=result
        np.testing.assert_allclose(pp[[0,2,4]],xyz+offset+anchors[:,None]*v)
        np.testing.assert_allclose(pp[[1,3]],points[[1,3]])
        np.testing.assert_allclose(axes[1],Rotation.from_euler("x",7.5,degrees=True).as_matrix()[:,2])
        np.testing.assert_allclose(aim[1],.25*hits[0]+.75*hits[1]+offset+grid[1]*v)
        np.testing.assert_allclose(phase_jac[[0,2,4]],0.)
        # Verify the projected-phase Jacobian against a finite difference.
        delta=np.array([0.,1e-7,0.])
        perturbed=points.copy();perturbed[1]+=delta
        pp2,axes2,aim2,d2,*_=_side_spatial_targets(grid,anchors,xyz,rotations,hits,distances,perturbed,v,offset)
        for change,derivative in ((pp2-pp,edge),(axes2-axes,axis_d),(aim2-aim,hit_edge)):
            np.testing.assert_allclose(change[1],derivative[1]*(phase_jac[1]@delta),atol=1e-10)
        self.assertAlmostEqual(d2[1]-d[1],distance_edge[1]*(phase_jac[1]@delta),places=10)

    def test_spatial_spline_candidate_passes_original_dense_checks(self):
        from AT4_Constrained_Recovery import constrained_spline_candidates
        from Painting_Timing import validate_paint_geometry,SIDE_ADAPTIVE_PROFILE
        from AT4_Planner import RelativeModel,RelativeSpline,sample_times
        m=LinearModel()
        t=np.array([0.,.13,.4,.75,1.])
        v=np.array([.03,0.,0.]);offset=np.array([.1,0.,0.])
        xyz=np.c_[np.zeros(5),.08*t,np.full(5,.2)]
        points=xyz+offset+t[:,None]*v
        q=np.c_[points,np.zeros((5,4))]
        poses=np.c_[xyz,np.tile([0,0,0,1],(5,1))]
        hits=xyz+[0,0,.05]
        limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        warm_times=np.sort(np.r_[t,.25,.55])
        warm=BPoly.from_power_basis(CubicSpline(warm_times,
            CubicSpline(t,q,axis=0)(warm_times),axis=0))
        fit=constrained_spline_candidates(t,list(zip(points,[np.eye(3)]*5)),
            q,m,limits,v,offset,.08,lambda:None,lambda _:None,time.monotonic()+5.,
            source_times=t,surface=(hits,np.full(5,.05)),axial=True,
            adaptive_speed_cap=.35,spatial_side=True,warm_start=warm)
        spline=next(fit)
        np.testing.assert_array_equal(spline.x,warm_times)
        check_bounds(spline,m,limits)
        plan=dict(spline=spline,times=spline.x,positions=spline(spline.x),duration=1.,
            paint=True,cruise_speed=.08,side_max_speed=.35,speed_profile=SIDE_ADAPTIVE_PROFILE,
            _at4_moving_side=True,_at4_source_times=t)
        samples=[(float(x),np.r_[spline(x),x]) for x in sample_times(plan,.03)]
        validate_paint_geometry(dict(plan,spline=RelativeSpline(spline)),RelativeModel(m,offset,v),
            poses,samples,source_times=t,axial_roll_free=True)
        np.testing.assert_allclose(spline(t),q,atol=1e-8)

    def test_side_witness_error_distinguishes_pose_and_timestamp(self):
        from Painting_Timing import validate_paint_geometry,PlanRejected,SIDE_ADAPTIVE_PROFILE
        m=LinearModel()
        t=np.array([0.,.5,1.])
        joints=np.zeros((3,7));joints[:,0]=.08*t
        spline=BPoly.from_power_basis(CubicSpline(t,joints,axis=0))
        poses=np.c_[joints[:,:3],np.tile([0,0,0,1],(3,1))]
        plan=dict(spline=spline,times=t,duration=1.,cruise_speed=.08,
            side_max_speed=.35,speed_profile=SIDE_ADAPTIVE_PROFILE,_at4_moving_side=True)
        samples=[(float(x),spline(x)) for x in t]
        with self.assertRaisesRegex(PlanRejected,"source-time witness 2 at"):
            validate_paint_geometry(plan,m,poses,[samples[0],samples[-1]],source_times=t,axial_roll_free=True)
        poses[1,1]=.001
        with self.assertRaisesRegex(PlanRejected,"witness 2 .*fails pose: position 1.000/0.500"):
            validate_paint_geometry(plan,m,poses,samples,source_times=t,axial_roll_free=True)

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
