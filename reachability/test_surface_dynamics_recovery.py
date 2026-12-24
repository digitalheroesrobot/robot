"""Strict-speed exterior recovery, including long strokes and safety gates."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from dataclasses import make_dataclass
import numpy as np
from Painting_Timing import (PlanRejected,retime_paint,validate_bounds,
                             validate_paint_geometry,validation_samples)
from Fixed_X_Dynamics import (_exterior_surface_arc,surface_sample_validator,_certify_at_speed)
from Surface_Dynamics_Recovery import chord_dynamics,surface_dynamics_candidates
from Waypoint_Alternatives import SurfaceConstraint


class Model:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    names=[f"openarmx_left_joint{i}" for i in range(1,8)]
    def fk(self,q):
        jp=np.zeros((3,7));jp[:,:3]=np.eye(3)
        return q[:3].copy(),np.eye(3),jp,np.zeros((3,7))


def source(n=98):
    poses=np.column_stack((np.linspace(0.,.468,n),np.zeros((n,5)),np.ones(n)))
    Target=make_dataclass('Target',[(k,float) for k in 'row_index x y z qx qy qz qw'.split()])
    targets=[Target(i,*p) for i,p in enumerate(poses,1)]
    constraints={t.row_index:SurfaceConstraint((0.,0.,.05),.05,.05,"PICKED_SURFACE") for t in targets}
    q=np.c_[poses[:,:3],np.zeros((n,4))]
    return targets,poses,constraints,q


class SurfaceDynamicsTests(unittest.TestCase):
    def test_fk_clock_jacobian_matches_finite_difference(self):
        rng=np.random.default_rng(42)
        q=rng.normal(0,.1,(8,7))
        def state(q):
            xyz=np.c_[q[:,0]+.02*np.sin(q[:,3]),q[:,1],q[:,2]]
            jp=np.repeat(np.eye(3,7)[None,:,:],len(q),axis=0)
            jp[:,0,3]=.02*np.cos(q[:,3])
            return xyz,jp
        xyz,jp=state(q)
        v,a,jv,ja=chord_dynamics(q,xyz,jp,.0936)
        delta=rng.normal(0,.1,q.shape)
        vp,ap,*_=chord_dynamics(q+1e-6*delta,*state(q+1e-6*delta),.0936)
        np.testing.assert_allclose((vp-v).ravel()/1e-6,jv@delta.ravel(),rtol=2e-5,atol=1e-6)
        np.testing.assert_allclose((ap-a).ravel()/1e-6,ja@delta.ravel(),rtol=2e-5,atol=1e-5)

    def test_long_surface_recovers_without_reducing_speed_or_removing_rows(self):
        targets,poses,constraints,q=source()
        speed=.0936
        v=np.full(7,5.);a=np.full(7,10.);j=np.full(7,np.inf)
        q[:,6]=.07*(-1.)**np.arange(len(q))
        m=Model()
        node=NS(args=NS(fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),check_stop=lambda:None)
        with self.assertRaises(PlanRejected):
            retime_paint(q,m,v,a,paint_speed=speed,jerk=j)
        cand=surface_dynamics_candidates(m,targets,poses,q,constraints,v,a,speed,45.,180.,budget=12.)
        q2,p,d=next(cand)
        self.assertEqual(len(q2),98)
        np.testing.assert_allclose(p[:,:3],poses[:,:3],atol=.0001)
        np.testing.assert_allclose(d,.05)
        def check(plan):
            validate_paint_geometry(plan,m,p,list(validation_samples(plan)),
                sample_validator=surface_sample_validator(node,targets,constraints,m,d))
        result=retime_paint(q2,m,v,a,paint_speed=speed,jerk=j,geometry_check=check,actual_tcp_arc=True)
        self.assertEqual(result['cruise_speed'],speed)
        check(result)
        validate_bounds(result['spline'],m.lower,m.upper,v,a,j,subdivide_derivatives=True)
        # Exercise the later cubic-collocation trials, too. No returned
        # proposal is allowed to omit a source row or deviate its standoff.
        for q3,p3,d3 in cand:
            self.assertEqual(len(q3),98)
            np.testing.assert_allclose(p3[:,:3],poses[:,:3],atol=.0001)
            np.testing.assert_allclose(d3,.05)

    def test_joint_limit_clearance_is_only_a_search_constraint(self):
        targets,poses,constraints,q=source(12)
        m=Model()
        q[:,5]=m.upper[5]
        v=np.full(7,5.);a=np.full(7,10.)
        messages=[]
        cand=surface_dynamics_candidates(m,targets,poses,q,constraints,v,a,.0936,
                                         45.,180.,budget=6.,log=messages.append)
        recovered,p,d=next(cand)
        self.assertTrue(any("clearance on joints 6" in msg for msg in messages))
        self.assertLessEqual(np.max(recovered[:,5]),m.upper[5]-.01+1e-9)
        self.assertEqual(m.upper[5],2.)
        np.testing.assert_allclose(p[:,:3],poses[:,:3],atol=1e-5)
        np.testing.assert_allclose(d,.05)
        # Exact-limit solutions are still possible if the interior search
        # would exclude a physically necessary configuration.
        q2,_,_=next(surface_dynamics_candidates(m,targets,poses,q,constraints,
            v,a,.0936,45.,180.,budget=6.,interior=False))
        np.testing.assert_allclose(q2[:,5],m.upper[5],atol=1e-6)

    def test_exterior_exact_arc_all_real_robot_joint_names(self):
        node=NS(alternative_constraints={1:object(),2:object()})
        for prefix in ['openarmx','openarmx_robot2','openarmx_robot3']:
            model=NS(names=[f"{prefix}_left_joint{i}" for i in range(1,8)])
            self.assertTrue(_exterior_surface_arc(model,node,[1,2]))
            self.assertFalse(_exterior_surface_arc(model,node,[1,3]))
            node.fixed_x_hole_rows={2}
            self.assertFalse(_exterior_surface_arc(model,node,[1,2]))
            node.fixed_x_hole_rows=set()
            node.fixed_x_internal_rows={2}
            self.assertFalse(_exterior_surface_arc(model,node,[1,2]))
            node.fixed_x_internal_rows=set()

    def test_sparse_fallback_never_certifies_rejected_live_candidate(self):
        from types import ModuleType
        legacy=ModuleType("Reachability_Search")
        legacy.left_positions=lambda _:np.zeros(7)
        targets,poses,constraints,q=source(6)
        limits=(Model(),np.full(7,5.),np.full(7,10.),np.full(7,np.inf))
        result=(None,[],[0.]*len(q),"FAST")
        node=NS(args=NS(fixed_x_paint_speed_mm_s=93.6,fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
                alternative_constraints=constraints,check_stop=lambda:None,
                get_logger=lambda:NS(info=lambda _:None),_fixed_x_live_limits=limits)
        section={"poses":poses,"segments":[{"positions":q}],"source_rows":list(constraints)}
        hypotheses=[(q,poses,np.full(len(q),.05))]*2
        with patch.dict("sys.modules",{"Reachability_Search":legacy}), \
             patch("Fixed_X_Dynamics.capture_section",return_value=section), \
             patch("Fixed_X_Dynamics.certify",side_effect=PlanRejected("initial acceleration")), \
             patch("Fixed_X_Dynamics.source_seeds",return_value=q), \
             patch("Fixed_X_Dynamics.optimize_configurations",side_effect=PlanRejected("legacy optimizer")), \
             patch("Surface_Dynamics_Recovery.surface_dynamics_candidates",return_value=iter(hypotheses)) as sparse, \
             patch("Fixed_X_Dynamics.retime_paint",return_value={}), \
             patch("Fixed_X_Dynamics.validation_samples",return_value=[]), \
             patch("Fixed_X_Dynamics.validate_paint_geometry"), \
             patch("Fixed_X_Dynamics._live_smoothed_candidate",side_effect=PlanRejected("live collision")) as live:
            checked,method,error=_certify_at_speed(node,None,targets,result)
        self.assertIs(checked,result)
        self.assertIn("live collision",error)
        self.assertIn("93.600 mm/s cruise retained",error)
        self.assertEqual(live.call_count,2)
        sparse.assert_called_once()
        self.assertAlmostEqual(sparse.call_args.args[7],.0936)

    def test_sparse_fallback_accepts_only_exact_speed_after_live_preflight(self):
        from types import ModuleType
        legacy=ModuleType("Reachability_Search")
        legacy.left_positions=lambda _:np.zeros(7)
        targets,poses,constraints,q=source(6)
        limits=(Model(),np.full(7,5.),np.full(7,10.),np.full(7,np.inf))
        result=(None,[],[0.]*len(q),"FAST")
        valid=(None,[],[0.]*len(q),"SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE",targets)
        node=NS(args=NS(fixed_x_paint_speed_mm_s=93.6,fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
                alternative_constraints=constraints,check_stop=lambda:None,
                get_logger=lambda:NS(info=lambda _:None),_fixed_x_live_limits=limits)
        section={"poses":poses,"segments":[{"positions":q}],"source_rows":list(constraints)}
        hypotheses=[(q,poses,np.full(len(q),.05))]*2
        cruises=iter([80.,93.6])
        def live_candidate(*args,**kwargs):
            speed=next(cruises)
            node._fixed_x_timing_profile=dict(min_cruise_mm_s=speed,max_cruise_mm_s=speed)
            return valid
        with patch.dict("sys.modules",{"Reachability_Search":legacy}), \
             patch("Fixed_X_Dynamics.capture_section",return_value=section), \
             patch("Fixed_X_Dynamics.certify",side_effect=PlanRejected("initial acceleration")), \
             patch("Fixed_X_Dynamics.source_seeds",return_value=q), \
             patch("Fixed_X_Dynamics.optimize_configurations",side_effect=PlanRejected("legacy optimizer")), \
             patch("Surface_Dynamics_Recovery.surface_dynamics_candidates",return_value=iter(hypotheses)), \
             patch("Fixed_X_Dynamics.retime_paint",return_value={}), \
             patch("Fixed_X_Dynamics.validation_samples",return_value=[]), \
             patch("Fixed_X_Dynamics.validate_paint_geometry"), \
             patch("Fixed_X_Dynamics._live_smoothed_candidate",side_effect=live_candidate) as live:
            checked,method,error=_certify_at_speed(node,None,targets,result)
        self.assertIs(checked,valid)
        self.assertIsNone(error)
        self.assertEqual(live.call_count,2)

if __name__=="__main__":unittest.main()
