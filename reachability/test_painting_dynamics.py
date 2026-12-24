"""Offline regressions for acceleration-aware stationary painting."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Painting_Dynamics import optimize_configurations, hole_corner_allowance, ramp_derivative_factors
from Painting_Timing import (retime, validation_samples, validate_paint_geometry, PlanRejected,
                             validate_bounds, _bounded_joint_path)
from Fixed_X_Dynamics import source_seeds, certify_or_optimize, hole_sample_validator
from Waypoint_Alternatives import confirmed_nominal_constraints


class LinearModel:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q):
        jac=np.zeros((3,7))
        jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


class DynamicsTests(unittest.TestCase):
    def test_short_exterior_recovery_uses_physical_length_and_exact_speed(self):
        from Painting_Leads import short_surface_stroke, interior_surface_seeds
        from Painting_Timing import retime_paint
        model=LinearModel()
        poses=np.zeros((6,7)); poses[:,0]=np.linspace(0.,.008,6); poses[:,6]=1.
        seed=np.zeros((6,7)); seed[:,0]=poses[:,0]
        seed[:,4]=model.lower[4]
        speed=.2249
        self.assertTrue(short_surface_stroke(poses,speed))
        self.assertFalse(short_surface_stroke(poses,.15))
        # The configured high-speed recovery ceiling is 350 mm/s.
        self.assertTrue(short_surface_stroke(poses,.31))
        self.assertFalse(short_surface_stroke(poses,.36))
        long=poses.copy(); long[:,0]*=5.
        self.assertFalse(short_surface_stroke(long,speed))
        self.assertFalse(short_surface_stroke(poses[:3],speed))
        q=next(interior_surface_seeds(model,poses,seed,speed))
        self.assertTrue(np.all(q>=model.lower+.01-1e-10))
        np.testing.assert_allclose(q[:,:3],poses[:,:3],atol=1e-5)
        def check(plan):
            validate_paint_geometry(plan,model,poses,list(validation_samples(plan)))
        plan=retime_paint(q,model,np.ones(7)*5,np.ones(7)*10,
            paint_speed=speed,geometry_check=check,short_stroke=True,
            spray_off_leads=True,fixed_adaptive_speed=True)
        check(plan)
        self.assertEqual(plan["cruise_speed"],speed)
        validate_bounds(plan["spline"],model.lower,model.upper,np.ones(7)*5,np.ones(7)*10,
                        subdivide_derivatives=True)

    def test_sparse_pose_jacobian_preserves_every_original_entry(self):
        from scipy.sparse import csr_matrix
        from scipy.interpolate import BSpline
        from Painting_Dynamics import sparse_pose_jacobian
        count=40; n=257
        knots=np.r_[[0.]*4,np.linspace(0.,1.,count-2)[1:-1],[1.]*4]
        B=BSpline(knots,np.eye(count),3)(np.linspace(0,1,n))
        deriv=np.random.default_rng(42).normal(size=(n,7,7))
        deriv[:,2,:]=0.
        basis=csr_matrix(B)
        rows=np.repeat(np.arange(n),np.diff(basis.indptr))
        old=csr_matrix(np.einsum("nkj,nc->nkcj",deriv,B).reshape(n*7,count*7))
        actual=sparse_pose_jacobian(basis,rows,deriv)
        np.testing.assert_array_equal(actual.indptr,old.indptr)
        np.testing.assert_array_equal(actual.indices,old.indices)
        np.testing.assert_array_equal(actual.data,old.data)

    def test_chord_chain_rule_uses_all_original_derivatives(self):
        from Integrated_Painting import chord_chain_rule
        rng=np.random.default_rng(21)
        n=40; m=200
        derivatives=rng.normal(size=(m,n-1))
        jac=np.zeros((n-1,n,7))
        for i in range(n-1):
            jac[i,i:i+2]=rng.normal(size=(2,7))
        jac=jac.reshape(n-1,n*7)
        expected=derivatives@jac
        actual=chord_chain_rule(derivatives,jac).toarray()
        np.testing.assert_allclose(actual,expected,rtol=1e-14,atol=1e-14)

    def test_surface_validator_reuses_fk_and_preserves_all_rejections(self):
        from Fixed_X_Dynamics import surface_sample_validator
        from Waypoint_Alternatives import SurfaceConstraint
        from scipy.spatial.transform import Rotation
        model=LinearModel()
        targets=[SimpleNamespace(row_index=i,x=x,y=0.,z=0.,qx=0.,qy=0.,qz=0.,qw=1.)
                 for i,x in enumerate((0.,.1))]
        constraints={i:SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE") for i in range(2)}
        node=SimpleNamespace(check_stop=lambda:None,args=SimpleNamespace(fixed_x_max_tilt_deg=10.,orientation_limit_deg=10.))
        check=surface_sample_validator(node,targets,constraints,model,[.05,.05])
        q=np.zeros(7); q[0]=.05
        p,r,*_=model.fk(q)
        with patch.object(model,"fk",wraps=model.fk) as fk:
            check(0,.5,q,p,r)
            self.assertEqual(fk.call_count,0)
        for invalid,xyz,rotation in [(q+np.array([0,0,0,0,0,0,3]),p,r),
                (q,p+np.array([.001,0.,0.]),r),
                (q,p, Rotation.from_euler("z",20,degrees=True).as_matrix()),
                (q,p, Rotation.from_euler("x",20,degrees=True).as_matrix())]:
            with self.assertRaises(PlanRejected):
                check(0,.5,invalid,xyz,rotation)
        bad=surface_sample_validator(node,targets,constraints,model,[.06,.06])
        with self.assertRaises(PlanRejected):
            bad(0,.5,q,p,r)

    def test_asymmetric_high_speed_profile_has_continuous_ramps_and_exact_distance(self):
        from Painting_Timing import asymmetric_paint_profile,_paint_knot_times
        length,speed=.45,.25
        first,last=.3,.75
        duration=length/speed+.5*(first+last)
        t=np.array([0.,first,duration-last,duration])
        x,v,a=asymmetric_paint_profile(t,length,speed,first,last)
        np.testing.assert_allclose(x,[0.,speed*first/2,length-speed*last/2,length],atol=1e-12)
        np.testing.assert_allclose(v,[0.,speed,speed,0.],atol=1e-12)
        np.testing.assert_allclose(a,0.,atol=1e-12)
        s=np.linspace(0.,length,101)
        inverse=_paint_knot_times(s,speed,first,last,True)
        np.testing.assert_allclose(asymmetric_paint_profile(inverse,length,speed,first,last)[0],s,atol=1e-10)
        for edge in [first,duration-last]:
            around=np.array([edge-1e-7,edge,edge+1e-7])
            _,_,a=asymmetric_paint_profile(around,length,speed,first,last)
            self.assertLess(np.max(np.abs(np.diff(a)/1e-7)),1e-3)

    def test_250_mms_preserves_cruise_and_all_dynamic_bounds(self):
        model=LinearModel()
        q=np.zeros((31,7));q[:,0]=np.linspace(0.,.45,31)
        poses=np.column_stack((q[:,:3],np.zeros((len(q),3)),np.ones(len(q))))
        v=np.full(7,2.);a=np.full(7,1.6);j=np.full(7,30.)
        fast=retime(q,model,v,a,paint_speed=.25,jerk=j)
        slow=retime(q,model,v,a,paint_speed=.15,jerk=j)
        self.assertEqual(fast["cruise_speed"],.25)
        self.assertIn(fast["speed_profile"],("ASYMMETRIC_QUINTIC","ASYMMETRIC_COSINE"))
        self.assertLess(fast["duration"],slow["duration"])
        samples=list(validation_samples(fast))
        self.assertLessEqual(np.max(np.diff([t for t,_ in samples])),.004+1e-12)
        validate_bounds(fast["spline"],model.lower,model.upper,v,a,j)
        validate_paint_geometry(fast,model,poses,samples)
        np.testing.assert_allclose(fast["positions"][[0,-1]],q[[0,-1]],atol=1e-12)

    def test_250_mms_rejects_dynamically_impossible_route_without_lowering_speed(self):
        q=np.zeros((3,7));q[:,0]=[0.,.005,.01]
        with self.assertRaisesRegex(PlanRejected,"requested painting speed preserved"):
            retime(q,LinearModel(),np.full(7,.1),np.full(7,.01),paint_speed=.25)

    def test_high_speed_integrated_hole_retains_original_corridor(self):
        from Integrated_Painting import optimize_integrated_hole
        x=np.linspace(0,.30,9)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        q=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        q[:,4]=.005*np.sin(np.arange(len(q))*2)
        q[[0,-1],4]=0.
        checks=[]
        def check(joints,selected,d,r):
            model=LinearModel()
            plan=retime(joints,model,np.full(7,2.),np.full(7,2.),paint_speed=.25)
            validate_paint_geometry(plan,model,selected,list(validation_samples(plan)),
                                    sample_validator=hole_sample_validator(poses,r))
            checks.append(plan)
        optimize_integrated_hole(LinearModel(),targets,poses,q,np.full(7,2.),np.full(7,2.),
            .25,180,np.zeros(len(q)),budget=6.,candidate_validator=check)
        self.assertTrue(checks)
        self.assertEqual(checks[0]["cruise_speed"],.25)

    def test_high_speed_derivative_subdivision_proves_same_limit_not_relaxation(self):
        from scipy.interpolate import BPoly
        # Actual acceleration polynomial 6u(1-u) peaks at 1.5;
        # its two internal Bernstein coefficients are 2.0.
        coefficients=np.zeros((4,1,7))
        coefficients[1:3,0,0]=2.
        spline=BPoly(coefficients,[0.,1.]).antiderivative(2)
        model=LinearModel()
        with self.assertRaisesRegex(PlanRejected,"Acceleration limit"):
            validate_bounds(spline,model.lower,model.upper,np.full(7,10.),np.full(7,1.6))
        validate_bounds(spline,model.lower,model.upper,np.full(7,10.),np.full(7,1.6),
                        subdivide_derivatives=True)
        with self.assertRaisesRegex(PlanRejected,"Acceleration limit"):
            validate_bounds(spline,model.lower,model.upper,np.full(7,10.),np.full(7,1.4),
                            subdivide_derivatives=True)

    def test_standard_150_mms_does_not_enter_high_speed_recovery(self):
        n=5
        poses=np.column_stack((np.linspace(0,.15,n),np.zeros((n,5)),np.ones(n)))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((n,4))))
        allowance=np.array([0.,.001,.002,.001,0.])
        model=LinearModel()
        with patch("Painting_Timing._high_speed_paint_retime") as fast_retime:
            plan=retime(seed,model,np.ones(7),np.full(7,2.),paint_speed=.15)
            self.assertEqual(plan["cruise_speed"],.15)
            fast_retime.assert_not_called()
        with patch("Painting_Dynamics._optimize_once",side_effect=PlanRejected("fit rejected")), \
             patch("Integrated_Painting.optimize_integrated_hole",side_effect=PlanRejected("integrated rejected")) as integrated, \
             patch("Painting_Dynamics._recover_high_speed_hole") as recovery:
            with self.assertRaisesRegex(PlanRejected,"integrated rejected"):
                optimize_configurations(model,targets,poses,seed,{},np.ones(7),np.full(7,20.),
                    .15,45.,180.,corner_allowance=allowance,candidate_validator=lambda *a:None)
            recovery.assert_not_called()
            integrated.assert_called_once()
            self.assertEqual(integrated.call_args.args[6],.15)
            self.assertEqual(integrated.call_args.kwargs["budget"],30.)

    def test_standard_speed_failed_legacy_timing_uses_same_speed_stable_fallback(self):
        import Painting_Timing as timing
        model=LinearModel()
        x=np.linspace(0.,.3,31);q=np.zeros((len(x),7));q[:,0]=x
        v=np.full(7,2.);a=np.full(7,2.)
        real_validate=timing.validate_bounds
        calls=[]
        def legacy_failure(spline,*args,subdivide_derivatives=False,**kwargs):
            calls.append(subdivide_derivatives)
            if not subdivide_derivatives:
                raise PlanRejected("Acceleration limit exceeded in conservative spline bound")
            return real_validate(spline,*args,subdivide_derivatives=True,**kwargs)
        with patch("Painting_Timing.validate_bounds",side_effect=legacy_failure):
            plan=retime(q,model,v,a,paint_speed=.15)
        self.assertIn(False,calls)
        self.assertIn(True,calls)
        self.assertEqual(plan["cruise_speed"],.15)
        self.assertIn(plan["speed_profile"],("ASYMMETRIC_QUINTIC","ASYMMETRIC_COSINE"))
        real_validate(plan["spline"],model.lower,model.upper,v,a,subdivide_derivatives=True)
        poses=np.column_stack((q[:,:3],np.zeros((len(q),3)),np.ones(len(q))))
        validate_paint_geometry(plan,model,poses,list(validation_samples(plan)))
        np.testing.assert_allclose(plan["positions"][[0,-1]],q[[0,-1]],atol=1e-12)

    def test_standard_speed_fallback_never_reduces_impossible_speed(self):
        q=np.zeros((3,7));q[:,0]=[0.,.005,.01]
        with self.assertRaisesRegex(PlanRejected,"requested painting speed preserved"):
            retime(q,LinearModel(),np.full(7,.1),np.full(7,.01),paint_speed=.15)

    def test_high_speed_hole_restart_uses_slower_geometry_seed_only(self):
        x=np.linspace(0,.15,5)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        shape=seed.copy();shape[2,4]=.1
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        allowance=np.array([0.,.001,.002,.001,0.])
        speeds=[];calls=[];certified=[]
        def trial(*args):
            speeds.append(args[7])
            if args[7]==.15:
                return shape,poses,np.zeros(len(x))
            raise PlanRejected("first fit failed")
        def integrated(*args,**kwargs):
            calls.append(args[3].copy())
            if len(calls)==1:
                raise PlanRejected("primary integrated seed failed")
            self.assertEqual(args[6],.25)
            np.testing.assert_array_equal(args[5],np.full(7,20.))
            np.testing.assert_array_equal(args[3],shape)
            kwargs["candidate_validator"](shape,poses,np.zeros(len(x)),allowance)
            return shape,poses,np.zeros(len(x))
        with patch("Painting_Dynamics._optimize_once",side_effect=trial), \
             patch("Integrated_Painting.optimize_integrated_hole",side_effect=integrated):
            optimize_configurations(LinearModel(),targets,poses,seed,{},np.ones(7),
                np.full(7,20.),.25,45.,180.,corner_allowance=allowance,
                candidate_validator=lambda *a:certified.append(a))
        self.assertEqual(speeds.count(.15),1)
        self.assertEqual(len(calls),2)
        self.assertEqual(len(certified),1)
        np.testing.assert_array_equal(certified[0][3],allowance)

    def test_high_speed_hole_alternative_branch_requires_independent_certificate(self):
        n=5
        poses=np.column_stack((np.linspace(0,.15,n),np.zeros((n,5)),np.ones(n)))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((n,4))))
        other=seed.copy(); other[:,4]=.2
        allowance=np.array([0.,.001,.002,.001,0.])
        model=LinearModel()
        model.candidates=lambda *a,**kw: [[(q,0.) for q in path] for path in (seed,other)]
        attempts=[];certified=[]
        def integrated(*args,**kwargs):
            attempts.append(args[3])
            if np.array_equal(args[3],seed):
                raise PlanRejected("original branch infeasible")
            self.assertEqual(args[6],.25)
            np.testing.assert_array_equal(args[5],np.full(7,20.))
            kwargs["candidate_validator"](other,poses,np.zeros(n),allowance)
            return other,poses,np.zeros(n)
        with patch("Painting_Dynamics._optimize_once",side_effect=PlanRejected("fit failed")), \
             patch("Integrated_Painting.optimize_integrated_hole",side_effect=integrated):
            q,_,_=optimize_configurations(model,targets,poses,seed,{},np.ones(7),
                np.full(7,20.),.25,45.,180.,corner_allowance=allowance,
                candidate_validator=lambda *a:certified.append(a))
        np.testing.assert_array_equal(q,other)
        self.assertEqual(len(attempts),2)
        self.assertEqual(len(certified),1)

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

    def test_ramp_chain_rule_matches_controller_profile(self):
        from Painting_Timing import _profile
        length_time=1.2
        ramp=.9*length_time
        duration=length_time+ramp
        times=np.linspace(0.,duration,51)
        progress,v,a=_profile(times,duration,ramp,1.)
        got_v,got_a=ramp_derivative_factors(progress,length_time,.9)
        np.testing.assert_allclose(got_v,v,atol=1e-9)
        np.testing.assert_allclose(got_a,a,atol=1e-9)
        self.assertAlmostEqual(got_v[0],0.)
        self.assertAlmostEqual(got_v[-1],0.)
        self.assertAlmostEqual(np.max(got_v),1.)
        self.assertGreater(np.count_nonzero(np.isclose(got_v,1.)),0)
        # q(u)=u^2; q''(t)=2 v^2+2 u a.
        dt=1e-5
        t=times[1:-1]
        def q(t): return _profile(t,duration,ramp,1.)[0]**2
        fd=(q(t+dt)-2*q(t)+q(t-dt))/dt**2
        np.testing.assert_allclose(2*got_v[1:-1]**2+2*progress[1:-1]*got_a[1:-1],
                                   fd,atol=2e-5)

    def test_integrated_derivatives_use_actual_chord_and_ramp(self):
        from Integrated_Painting import _timed_derivatives, _profile_inverse
        from Painting_Timing import _profile
        lengths=np.array([.01,.04,.02,.08])
        s=np.r_[0.,np.cumsum(lengths)]
        q=np.column_stack((s,np.zeros((len(s),6))))
        speed=.15
        v,a=_timed_derivatives(lengths,speed,.9,q,_profile_inverse(.9))
        u=(s[:-1,None]+lengths[:,None]*np.linspace(0.,1.,5)).ravel()
        total=s[-1]
        t=_profile_inverse(.9)(u/total)
        _,expect_v,expect_a=_profile(t,1.9,.9,1.)
        np.testing.assert_allclose(v[:,0],expect_v*speed,atol=1e-9)
        np.testing.assert_allclose(a[:,0],expect_a*speed**2/total,atol=1e-9)
        np.testing.assert_allclose(v[:,1:],0.)
        self.assertAlmostEqual(np.max(v[:,0]),speed)

    def test_integrated_optimizer_certifies_irregular_source_knots(self):
        from Integrated_Painting import optimize_integrated_hole
        x=np.array([0.,.04,.04005,.075,.12,.16,.22,.30])
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        # Interior nullspace perturbations violate acceleration on close knots.
        seed[:,4]=[0.,.001,.00101,-.001,.001,-.001,.001,0.]
        model=LinearModel()
        v=np.full(7,2.); a=np.full(7,2.)
        checked=[]
        def check(q,p,d,r):
            plan=retime(q,model,v,a,paint_speed=.15)
            validate_paint_geometry(plan,model,p,list(validation_samples(plan)))
            self.assertEqual(plan["cruise_speed"],.15)
            checked.append(plan)
        q,corrected,d=optimize_integrated_hole(model,targets,poses,seed,v,a,
            .15,180,np.zeros(len(x)),budget=5.,candidate_validator=check)
        self.assertTrue(checked)
        self.assertEqual(len(corrected),len(poses))
        np.testing.assert_allclose(corrected[:,:3],poses[:,:3],atol=1e-5)

    def test_integrated_reprojects_inaccurate_hole_endpoint_seeds(self):
        from Integrated_Painting import optimize_integrated_hole
        class EndpointModel(LinearModel):
            def solve(self,p,r,q,**kwargs):
                q=q.copy()
                q[:3]=p
                return q,0.,0.,0.
        model=EndpointModel()
        x=np.linspace(0,.30,9)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[SimpleNamespace(row_index=252+i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        seed[0,0]+=.0006692
        seed[-1,0]-=.0005
        v=np.full(7,2.);a=np.full(7,2.)
        messages=[]
        def check(q,p,d,r):
            plan=retime(q,model,v,a,paint_speed=.15)
            validate_paint_geometry(plan,model,p,list(validation_samples(plan)),
                                    sample_validator=hole_sample_validator(poses,r))
        q,p,d=optimize_integrated_hole(model,targets,poses,seed,v,a,.15,180,
                np.zeros(len(x)),budget=6.,candidate_validator=check,log=messages.append)
        np.testing.assert_allclose(p[[0,-1],:3],poses[[0,-1],:3],atol=1e-9)
        self.assertTrue(any("endpoint 252: strict axial IK seed restored" in m for m in messages))
        self.assertTrue(any("endpoint 260: strict axial IK seed restored" in m for m in messages))
        self.assertEqual(seed[0,0],.0006692)

    def test_strict_bore_recovery_smooths_spikes_without_moving_tcp(self):
        from Painting_Dynamics import recover_strict_bore
        class BoreModel(LinearModel):
            def solve(self,p,r,seed,**kwargs):
                q=seed.copy()
                q[:3]=p
                return q,0.,0.,0.
        model=BoreModel()
        x=np.linspace(0.,.1,21)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        seed[:,6]=.7*(-1.)**np.arange(len(x))
        v=np.full(7,5.);a=np.full(7,10.)
        with self.assertRaises(PlanRejected):
            retime(seed,model,v,a,paint_speed=.05)
        checked=[]
        def check(q,p,d,r):
            self.assertTrue(np.all(r==0.) and np.all(d==0.))
            np.testing.assert_allclose(p,poses,atol=1e-10)
            plan=retime(q,model,v,a,paint_speed=.05)
            validate_paint_geometry(plan,model,p,list(validation_samples(plan)),
                                    sample_validator=hole_sample_validator(poses,r),
                                    maximum_speed=.0525)
            checked.append(plan)
        q=recover_strict_bore(model,targets,poses,[seed],v,a,.05,180,check)
        self.assertTrue(checked)
        self.assertLess(np.max(abs(np.diff(q[:,6]))),.2)
        self.assertEqual(checked[-1]["cruise_speed"],.05)

    def test_strict_bore_requires_live_candidate_acceptance_and_exact_tcp(self):
        from Painting_Dynamics import recover_strict_bore
        class BoreModel(LinearModel):
            def solve(self,p,r,seed,**kwargs):
                q=seed.copy()
                q[:3]=p
                q[0]+=.001 # cannot grant a hole-only corner allowance
                return q,0.,0.,0.
        x=np.linspace(0.,.1,8)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        with patch("Integrated_Painting.optimize_integrated_hole",side_effect=PlanRejected("collision")) as integrated:
            with self.assertRaisesRegex(PlanRejected,"not certified"):
                recover_strict_bore(BoreModel(),targets,poses,[seed],np.ones(7),np.ones(7),
                    .05,180,lambda *a:self.fail("Off-axis proposal reached certification"))
            self.assertTrue(integrated.call_args.kwargs["strict_bore"])
            self.assertTrue(np.all(integrated.call_args.args[8]==0.))
        from Integrated_Painting import optimize_integrated_hole
        radius=np.zeros(len(x));radius[3]=.001
        with self.assertRaisesRegex(PlanRejected,"cannot round"):
            optimize_integrated_hole(BoreModel(),targets,poses,seed,np.ones(7),np.ones(7),
                .05,180,radius,strict_bore=True,candidate_validator=lambda *a:None)

    def test_at2_internal_bore_dispatches_recovery_and_live_certificate(self):
        from dataclasses import make_dataclass
        from unittest.mock import Mock
        from Fixed_X_Dynamics import _certify_at_speed
        class BoreModel(LinearModel):
            def solve(self,p,r,seed,**kwargs):
                q=seed.copy()
                q[:3]=p
                return q,0.,0.,0.
        target_type=make_dataclass("Target",[(k,float) for k in "row_index x y z qx qy qz qw".split()])
        model=BoreModel()
        x=np.linspace(0.,.1,21)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[target_type(i,*p) for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        seed[:,6]=.7*(-1.)**np.arange(len(x))
        limits=(model,np.full(7,5.),np.full(7,10.),np.full(7,np.inf))
        result=(None,[],[0.]*len(x),"FAST")
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=50.,
            fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
            fixed_x_internal_rows=set(range(len(x))),alternative_constraints={},
            check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda _:None),
            _fixed_x_live_limits=limits,sampled_axial_stroke=Mock(return_value=result))
        section={"poses":poses,"segments":[{"positions":seed}]}
        with patch("Fixed_X_Dynamics.capture_section",return_value=section), \
             patch("Fixed_X_Dynamics.source_seeds",return_value=seed), \
             patch("Fixed_X_Dynamics.certify",side_effect=[PlanRejected("joint spike"),None]) as certify, \
             patch("Fixed_X_Dynamics.optimize_configurations") as fallback:
            checked,method,error=_certify_at_speed(node,None,targets,result)
        self.assertIsNone(error)
        self.assertEqual(method,"BORE_DYNAMICS_COMPLETE")
        fallback.assert_not_called()
        self.assertEqual(certify.call_count,2)
        self.assertEqual(certify.call_args.args[3],limits)
        self.assertEqual(certify.call_args.args[4],.05)
        self.assertTrue(callable(certify.call_args.args[5]))
        self.assertEqual(len(checked[4]),len(targets))
        np.testing.assert_allclose([[p.x,p.y,p.z] for p in checked[4]],poses[:,:3],atol=1e-10)

    def test_hole_optimizer_retries_after_live_rejections(self):
        from dataclasses import make_dataclass
        from unittest.mock import Mock
        from Fixed_X_Dynamics import _certify_at_speed
        from types import ModuleType
        legacy=ModuleType("Reachability_Search")
        legacy.left_positions=lambda _:np.zeros(7)
        target_type=make_dataclass("Target",[(k,float) for k in "row_index x y z qx qy qz qw".split()])
        model=LinearModel()
        x=np.linspace(0.,.1,5)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        targets=[target_type(i,*p) for i,p in enumerate(poses)]
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        limits=(model,np.ones(7),np.ones(7),np.full(7,np.inf))
        result=(None,[],[0.]*len(x),"FAST")
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=60.4,
            fixed_x_min_paint_speed_mm_s=60.4,fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
            fixed_x_hole_rows=set(range(len(x))),alternative_constraints={},
            check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda _:None),
            _fixed_x_live_limits=limits,last_failure_reason="AXIAL_GRAPH_COLLISION",
            sampled_axial_stroke=Mock(side_effect=[None,result,result]))
        section={"poses":poses,"segments":[{"positions":seed}]}
        rejections=[]
        def optimize(*args,**kwargs):
            for _ in range(3):
                try:
                    kwargs["candidate_validator"](seed,poses,np.zeros(len(x)),np.zeros(len(x)))
                    return seed,poses,np.zeros(len(x))
                except PlanRejected as exc:
                    rejections.append(str(exc))
            raise PlanRejected("No live candidate")
        with patch.dict("sys.modules",{"Reachability_Search":legacy}), \
             patch("Fixed_X_Dynamics.capture_section",return_value=section), \
             patch("Fixed_X_Dynamics.source_seeds",return_value=seed), \
             patch("Fixed_X_Dynamics.retime_paint",return_value={}), \
             patch("Fixed_X_Dynamics.validation_samples",return_value=[]), \
             patch("Fixed_X_Dynamics.validate_paint_geometry"), \
             patch("Fixed_X_Dynamics.certify",side_effect=[PlanRejected("joint spike"),PlanRejected("retimed collision"),None]) as cert, \
             patch("Fixed_X_Dynamics.optimize_configurations",side_effect=optimize):
            checked,method,error=_certify_at_speed(node,None,targets,result)
        self.assertIsNone(error)
        self.assertEqual(len(checked[4]),len(targets))
        self.assertEqual(method,"SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE")
        self.assertEqual(node.sampled_axial_stroke.call_count,3)
        self.assertEqual(cert.call_count,3)
        self.assertIn("AXIAL_GRAPH_COLLISION",rejections[0])
        self.assertIn("retimed collision",rejections[1])
        self.assertAlmostEqual(cert.call_args.args[4],.0604)

    def test_unplanned_hole_requires_complete_live_certificate(self):
        from dataclasses import make_dataclass
        from unittest.mock import Mock
        from types import ModuleType
        from Fixed_X_Dynamics import recover_unplanned_hole
        legacy=ModuleType("Reachability_Search")
        legacy.left_positions=lambda _:np.zeros(7)
        target_type=make_dataclass("Target",[(k,float) for k in "row_index x y z qx qy qz qw".split()])
        poses=np.column_stack((np.linspace(0.,.1,5),np.zeros((5,5)),np.ones(5)))
        targets=[target_type(i,*p) for i,p in enumerate(poses)]
        model=LinearModel()
        seed=np.column_stack((poses[:,:3],np.zeros((5,4))))
        model.candidates=Mock(return_value=[[(q,0.,0.,0.) for q in seed]])
        limits=(model,np.ones(7),np.ones(7),np.full(7,np.inf))
        result=(None,[],[0.]*5,"FAST")
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=60.4,
            fixed_x_min_paint_speed_mm_s=60.4,fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
            fixed_x_hole_rows=set(range(5)),alternative_constraints={},MAX_CARTESIAN_JUMP_RAD=.3,
            check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda _:None),
            _fixed_x_live_limits=limits,sampled_axial_stroke=Mock(side_effect=[None,result]))
        def optimize(*args,**kwargs):
            kwargs["candidate_validator"](seed,poses,np.zeros(5),np.zeros(5))
            return seed,poses,np.zeros(5)
        with patch.dict("sys.modules",{"Reachability_Search":legacy}), \
             patch("Fixed_X_Dynamics.capture_section"), \
             patch("Fixed_X_Dynamics.retime_paint",return_value={}), \
             patch("Fixed_X_Dynamics.validation_samples",return_value=[]), \
             patch("Fixed_X_Dynamics.validate_paint_geometry"), \
             patch("Fixed_X_Dynamics.certify") as cert, \
             patch("Fixed_X_Dynamics.optimize_configurations",side_effect=optimize):
            self.assertIsNone(recover_unplanned_hole(node,None,targets))
            self.assertIsNone(node._fixed_x_selected_speed_mm_s)
            cert.assert_not_called()
            checked=recover_unplanned_hole(node,None,targets)
        self.assertEqual(len(checked[4]),5)
        self.assertEqual(node._fixed_x_selected_speed_mm_s,60.4)
        cert.assert_called_once()
        self.assertAlmostEqual(cert.call_args.args[4],.0604)

    def test_integrated_cannot_bypass_independent_validation(self):
        from Integrated_Painting import optimize_integrated_hole
        with self.assertRaisesRegex(PlanRejected,"independent certification"):
            optimize_integrated_hole(LinearModel(),[],np.zeros((4,7)),np.zeros((4,7)),
                np.ones(7),np.ones(7),.15,180,np.zeros(4))

    def test_integrated_fallback_is_explicit_hole_only(self):
        x=np.linspace(0,.15,5)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        with patch("Painting_Dynamics._optimize_once",side_effect=PlanRejected("timing")), \
             patch("Integrated_Painting.optimize_integrated_hole",
                   return_value=(seed,poses,np.zeros(len(x)))) as integrated:
            with self.assertRaises(PlanRejected):
                optimize_configurations(LinearModel(),targets,poses,seed,{},
                    np.ones(7),np.ones(7),.15,45,180,candidate_validator=lambda *a:None)
            integrated.assert_not_called()
            optimize_configurations(LinearModel(),targets,poses,seed,{},
                np.ones(7),np.ones(7),.15,45,180,corner_allowance=np.zeros(len(x)),
                candidate_validator=lambda *a:None)
            integrated.assert_called_once()

    def test_conservative_seed_does_not_change_certification_limit(self):
        x=np.linspace(0,.15,5)
        poses=np.column_stack((x,np.zeros((len(x),5)),np.ones(len(x))))
        seed=np.column_stack((poses[:,:3],np.zeros((len(x),4))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        radii=np.array([0.,.001,.002,.001,0.])
        limits=[]
        def trial(*args):
            limits.append(np.asarray(args[6]).copy())
            if len(limits)<7:
                raise PlanRejected("ordinary candidate rejected")
            return seed,poses,np.zeros(len(x))
        checks=[]
        with patch("Painting_Dynamics._optimize_once",side_effect=trial), \
             patch("Integrated_Painting.optimize_integrated_hole") as integrated:
            optimize_configurations(LinearModel(),targets,poses,seed,{},
                np.ones(7),np.full(7,20.),.15,45,180,corner_allowance=radii,
                candidate_validator=lambda *a:checks.append(a))
            integrated.assert_not_called()
        # The small (5-point) source has six ordinary stages, then the
        # conservative seed and its actual-limit refit. Every export is
        # independently checked after refitting, never at the shaping limit.
        self.assertEqual(len(checks),1)
        self.assertTrue(any(np.all(a==2.) for a in limits))
        np.testing.assert_array_equal(limits[-1],np.full(7,20.))

    def test_adaptive_optimizer_retries_exact_preflight_rejection(self):
        n=15
        x=np.linspace(0,.2,n)**1.3
        poses=np.column_stack((x,np.zeros((n,5)),np.ones(n)))
        seed=np.column_stack((poses[:,:3],np.zeros((n,4))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        checked=[]
        def validate(q,p,d,r):
            checked.append(q.copy())
            if len(checked)==1:
                raise PlanRejected("Reject first timing candidate")
        q,corrected,d=optimize_configurations(LinearModel(),targets,poses,seed,{},
            np.ones(7)*2,np.ones(7)*2,.15,45,180,candidate_validator=validate)
        self.assertGreaterEqual(len(checked),2)
        np.testing.assert_allclose(corrected[:,:3],poses[:,:3],atol=1e-5)
        np.testing.assert_allclose(corrected[[0,-1],:3],poses[[0,-1],:3],atol=1e-12)

    def test_hole_local_corner_allowance_and_exact_corridor(self):
        xyz=np.array([[0,0,0],[.01,0,0],[.02,0,0],[.024,0,0],
                      [.024,.004,0],[.024,.014,0],[.024,.024,0]])
        poses=np.column_stack((xyz,np.zeros((len(xyz),3)),np.ones(len(xyz))))
        radius=hole_corner_allowance(poses)
        self.assertEqual(radius[3],.002)
        np.testing.assert_array_equal(radius[[0,1,-1]],0.)
        self.assertGreater(radius[2],0.)
        self.assertLess(radius[2],.002)
        check=hole_sample_validator(poses,radius)
        check(3,0.,None,xyz[3]+[0,0,.0019],np.eye(3))
        with self.assertRaisesRegex(PlanRejected,"original TCP/axis corridor"):
            check(3,0.,None,xyz[3]+[0,0,.0021],np.eye(3))
        with self.assertRaises(PlanRejected):
            check(0,0.,None,xyz[0]+[0,0,.001],np.eye(3))
        from scipy.spatial.transform import Rotation
        with self.assertRaises(PlanRejected):
            check(3,0.,None,xyz[3],Rotation.from_euler("x",1.,degrees=True).as_matrix())

    def test_hole_allowance_never_granted_to_surface_constraint(self):
        poses=np.column_stack((np.linspace(0,.15,5),np.zeros((5,5)),np.ones(5)))
        seed=np.column_stack((poses[:,:3],np.zeros((5,4))))
        targets=[SimpleNamespace(row_index=i,**dict(zip("x y z qx qy qz qw".split(),p)))
                 for i,p in enumerate(poses)]
        with self.assertRaisesRegex(PlanRejected,"Invalid hole-only"):
            optimize_configurations(LinearModel(),targets,poses,seed,
                confirmed_nominal_constraints(targets,50),np.ones(7),np.ones(7),.15,45,180,
                corner_allowance=np.array([0,0,.002,0,0]))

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
