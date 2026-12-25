"""Strict-speed exterior recovery, including long strokes and safety gates."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from dataclasses import make_dataclass
import numpy as np
from Painting_Timing import (PlanRejected,retime_paint,validate_bounds,
                             validate_paint_geometry,validation_samples)
from Fixed_X_Dynamics import (_exterior_surface_arc,surface_sample_validator,_certify_at_speed,_curvature_surface_enabled)
from Surface_Dynamics_Recovery import chord_dynamics,surface_dynamics_candidates,curvature_clock,curvature_pose_seed,task_space_surface_guide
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

    def test_curvature_clock_preserves_total_length_and_source_order(self):
        pts=np.c_[np.r_[np.arange(12),np.full(12,11.)],
                  np.r_[np.zeros(12),np.arange(1,13)],np.zeros(24)]*.005
        lengths,turns=curvature_clock(pts)
        self.assertAlmostEqual(lengths.sum(),np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())
        self.assertEqual(len(lengths),len(pts)-1)
        self.assertTrue(np.all(lengths>0))
        self.assertGreater(lengths[10],lengths[0]*1.5)
        self.assertGreater(lengths[11],lengths[-1]*1.5)
        straight=np.c_[np.arange(12)*.005,np.zeros((12,2))]
        np.testing.assert_allclose(curvature_clock(straight)[0],.005)
        # Seed smoothing modifies nozzle position only, not source hits,
        # and cannot exceed the original approved tilt or standoff.
        r=np.repeat(np.eye(3)[None],len(pts),axis=0)
        d=np.full(len(pts),.05)
        h=pts+d[:,None]*r[:,:,2]
        ref=np.c_[pts,np.zeros((len(pts),3)),np.ones(len(pts))]
        p,axis=curvature_pose_seed(h,r,d,ref,lengths,45.)
        np.testing.assert_allclose(p+d[:,None]*axis,h,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(axis,axis=1),1.,atol=1e-12)
        self.assertTrue(np.all(axis[:,2]>=np.cos(np.radians(45.))))
        self.assertGreater(np.linalg.norm(p-pts),1e-5)

    def test_exterior_adaptive_window_retains_source_and_limits(self):
        from Painting_Timing import retime_exterior_window,EXTERIOR_ADAPTIVE_PROFILE,paint_timing_summary
        targets,poses,constraints,q=source(31)
        model=Model();v=np.full(7,5.);a=np.full(7,10.);speed=.0936
        q[15,6]=.12
        window=.468/speed
        node=NS(args=NS(fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),check_stop=lambda:None)
        def geometry(plan):
            validate_paint_geometry(plan,model,poses,list(validation_samples(plan)),
                sample_validator=surface_sample_validator(node,targets,constraints,model,np.full(len(q),.05)))
        with self.assertRaises(PlanRejected):
            retime_paint(q,model,v,a,paint_speed=speed,geometry_check=geometry,actual_tcp_arc=True)
        plan=retime_exterior_window(q,model,v,a,paint_speed=speed,window=window,
                                   geometry_check=geometry,maximum_speed=.35)
        self.assertEqual(plan["speed_profile"],EXTERIOR_ADAPTIVE_PROFILE)
        self.assertAlmostEqual(plan["duration"],window)
        np.testing.assert_allclose(plan["spline"](plan["side_source_times_s"]),q,atol=1e-9)
        self.assertGreater(plan["max_cruise_speed"],speed)
        self.assertLessEqual(plan["max_cruise_speed"],.35+1e-8)
        self.assertAlmostEqual(paint_timing_summary(plan)["target_mm_s"],93.6)
        validate_bounds(plan["spline"],model.lower,model.upper,v,a,subdivide_derivatives=True)
        with self.assertRaises(PlanRejected):
            retime_exterior_window(q,model,v,a,paint_speed=speed,window=.1,
                                   geometry_check=geometry,maximum_speed=.35)

    def test_adaptive_joint_optimizer_produces_clock_and_all_source_witnesses(self):
        from Painting_Timing import retime_exterior_window
        targets,poses,constraints,q=source(12)
        q[:,6]=.04*(-1.)**np.arange(len(q))
        model=Model();v=np.full(7,5.);a=np.full(7,10.)
        clock={}
        candidate=next(surface_dynamics_candidates(model,targets,poses,q,constraints,v,a,.0936,
            45.,180.,budget=8.,adaptive_window=5.,adaptive_cap=.35,clock_out=clock))
        self.assertAlmostEqual(clock["clock"][-1],5.)
        self.assertEqual(len(clock["clock"]),len(q))
        self.assertEqual(len(candidate[0]),len(q))
        np.testing.assert_allclose(candidate[1][:,:3],poses[:,:3],atol=1e-4)
        def geometry(plan):
            validate_paint_geometry(plan,model,candidate[1],list(validation_samples(plan)))
        plan=retime_exterior_window(candidate[0],model,v,a,paint_speed=.0936,window=5.,
            geometry_check=geometry,preferred_clock=clock["clock"])
        self.assertAlmostEqual(plan["duration"],5.)

    def test_exterior_adaptive_opt_in_requires_complete_explicit_window(self):
        from Fixed_X_Dynamics import _exterior_adaptive_window
        targets,_,constraints,_=source(6);rows=list(constraints)
        node=NS(alternative_constraints=constraints,fixed_x_curvature_rows=set(rows),
                fixed_x_exterior_windows={r:(5.,.35) for r in rows})
        for prefix in ("openarmx","openarmx_robot2","openarmx_robot3"):
            model=Model();model.names=[f"{prefix}_left_joint{i}" for i in range(1,8)]
            self.assertEqual(_exterior_adaptive_window(model,node,rows,.0936),(5.,.35))
            self.assertIsNone(_exterior_adaptive_window(model,node,rows[:-1],.0936))
            node.fixed_x_hole_rows={rows[0]}
            self.assertIsNone(_exterior_adaptive_window(model,node,rows,.0936))
            node.fixed_x_hole_rows=set()
            node.fixed_x_side_windows={rows[0]:5.}
            self.assertIsNone(_exterior_adaptive_window(model,node,rows,.0936))
            node.fixed_x_side_windows={}
        node.fixed_x_exterior_windows[rows[0]]=(4.,.35)
        self.assertIsNone(_exterior_adaptive_window(model,node,rows,.0936))

    def test_task_space_guide_preserves_every_hit_and_standoff(self):
        pts=np.c_[np.r_[np.arange(12),np.full(12,11.)],
                  np.r_[np.zeros(12),np.arange(1,13)],np.zeros(24)]*.005
        r=np.repeat(np.eye(3)[None],len(pts),axis=0)
        d=np.full(len(pts),.05)
        hits=pts+d[:,None]*r[:,:,2]
        clock,_=curvature_clock(hits,gain=3.)
        p,axis=task_space_surface_guide(hits,r,d,clock,.0936,45.)
        np.testing.assert_allclose(p+d[:,None]*axis,hits,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(axis,axis=1),1.,atol=1e-12)
        np.testing.assert_allclose(p[[0,-1]],pts[[0,-1]],atol=1e-9)
        self.assertTrue(np.all(axis[:,2]>=np.cos(np.radians(45.))))
        self.assertGreater(np.linalg.norm(p-pts),1e-5)
        original=np.linalg.norm(np.diff(pts,axis=0),axis=1)
        revised=np.linalg.norm(np.diff(p,axis=0),axis=1)
        self.assertLess(np.linalg.norm(revised-clock),np.linalg.norm(original-clock))
        self.assertGreater(revised[10],original[10])
        self.assertGreater(revised[11],original[11])

    def test_opt_in_derivative_bounds_do_not_change_default_route(self):
        import Painting_Timing as timing
        _,_,_,q=source(12)
        m=Model();v=np.full(7,5.);a=np.full(7,10.)
        real=timing.validate_bounds
        calls=[]
        def checked(*args,subdivide_derivatives=False,**kwargs):
            calls.append(subdivide_derivatives)
            return real(*args,subdivide_derivatives=subdivide_derivatives,**kwargs)
        with patch("Painting_Timing.validate_bounds",side_effect=checked):
            old=retime_paint(q,m,v,a,paint_speed=.0936)
            self.assertTrue(calls)
            self.assertFalse(any(calls))
            calls.clear()
            new=retime_paint(q,m,v,a,paint_speed=.0936,tight_derivatives=True)
            self.assertTrue(calls and all(calls))
        self.assertEqual(new["cruise_speed"],old["cruise_speed"])
        np.testing.assert_array_equal(new["positions"],old["positions"])
        np.testing.assert_array_equal(new["times"],old["times"])

    def test_curvature_candidate_passes_constant_speed_dense_surface_certificate(self):
        from dataclasses import replace
        targets,p,constraints,q=source(12)
        xyz=np.r_[np.c_[np.arange(6)*.001,np.zeros((6,2))],
            np.array([.005,0,0])+np.arange(1,7)[:,None]*.001*
            np.array([np.cos(np.radians(30)),np.sin(np.radians(30)),0])]
        p[:,:3]=xyz;q[:,:3]=xyz
        targets=[replace(t,x=x,y=y,z=z) for t,(x,y,z) in zip(targets,xyz)]
        m=Model();v=np.full(7,5.);a=np.full(7,10.);j=np.full(7,np.inf)
        speed=.020
        node=NS(args=NS(fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),check_stop=lambda:None)
        candidates=surface_dynamics_candidates(m,targets,p,q,constraints,v,a,speed,
                                              45.,180.,budget=8.,curvature=True)
        q2,p2,d=next(candidates)
        self.assertEqual(len(q2),len(targets))
        def check(plan):
            validate_paint_geometry(plan,m,p2,list(validation_samples(plan)),
                sample_validator=surface_sample_validator(node,targets,constraints,m,d))
        plan=retime_paint(q2,m,v,a,paint_speed=speed,jerk=j,
                          actual_tcp_arc=True,geometry_check=check)
        self.assertEqual(plan["cruise_speed"],speed)
        check(plan)
        validate_bounds(plan["spline"],m.lower,m.upper,v,a,j,subdivide_derivatives=True)

    def test_curvature_is_explicitly_scoped_to_general_surface_for_all_robots(self):
        from core.atx_route_draft import curvature_surface_route
        self.assertTrue(curvature_surface_route(dict(manual_controls=True),[{}]))
        self.assertTrue(curvature_surface_route(dict(surface_methods={"1":"auto"}),[dict(source_pattern="contour")]))
        for mode in ("circular","contour","side_surface","internal_helical","internal_circular"):
            self.assertFalse(curvature_surface_route(dict(surface_methods={"1":mode},manual_controls=True),[{}]))
        self.assertFalse(curvature_surface_route(dict(surface_methods={"1":"auto"}),[dict(source_pattern="planar_circle")]))
        self.assertFalse(curvature_surface_route(dict(manual_controls=True),[dict(hole_route=True)]))
        self.assertFalse(curvature_surface_route(dict(surface_methods={"1":"auto"}),[{}]))
        targets,_,constraints,_=source(6); rows=list(constraints)
        node=NS(alternative_constraints=constraints,fixed_x_curvature_rows=set(rows))
        m=Model()
        for prefix in ("openarmx","openarmx_robot2","openarmx_robot3"):
            m.names=[f"{prefix}_left_joint{i}" for i in range(1,8)]
            self.assertTrue(_curvature_surface_enabled(m,node,rows))
            node.fixed_x_hole_rows={rows[0]}
            self.assertFalse(_curvature_surface_enabled(m,node,rows))
            node.fixed_x_hole_rows=set()
            node.fixed_x_side_windows={rows[0]:3.}
            self.assertFalse(_curvature_surface_enabled(m,node,rows))
            node.fixed_x_side_windows={}
        node.fixed_x_curvature_rows=set(rows[1:])
        self.assertFalse(_curvature_surface_enabled(m,node,rows))

    def test_curvature_cache_does_not_leak_to_existing_modes(self):
        from Fixed_X_Candidates import cache_key
        targets,p,constraints,_=source(6)
        targets=[NS(**vars(t),group_id="1",t=float(i)) for i,t in enumerate(targets)]
        m=Model();m.chain=[]
        node=NS(alternative_constraints=constraints,
            _fixed_x_live_limits=(m,np.ones(7),np.ones(7),np.full(7,np.inf)),
            world_x_context=NS(current_x=.15),args=NS(frame="base",
                fixed_x_paint_speed_mm_s=93.6,fixed_x_max_tilt_deg=45.,
                orientation_limit_deg=180.,fixed_x_velocity_scale=1.,fixed_x_acceleration_scale=1.))
        old=cache_key(node,targets)
        self.assertIsNotNone(old)
        node.fixed_x_curvature_rows=set(constraints)
        self.assertNotEqual(cache_key(node,targets),old)
        node.fixed_x_curvature_rows=set()
        self.assertEqual(cache_key(node,targets),old)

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

    def test_task_space_fallback_dispatch_is_tagged_and_failure_closed(self):
        from types import ModuleType
        legacy=ModuleType("Reachability_Search")
        legacy.left_positions=lambda _:np.zeros(7)
        targets,poses,constraints,q=source(6)
        limits=(Model(),np.full(7,5.),np.full(7,10.),np.full(7,np.inf))
        result=(None,[],[0.]*len(q),"FAST")
        section={"poses":poses,"segments":[{"positions":q}],"source_rows":list(constraints)}
        for tagged in (False,True):
            node=NS(args=NS(fixed_x_paint_speed_mm_s=93.6,fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
                    alternative_constraints=constraints,check_stop=lambda:None,
                    fixed_x_curvature_rows=set(constraints) if tagged else set(),
                    get_logger=lambda:NS(info=lambda _:None),_fixed_x_live_limits=limits)
            with patch.dict("sys.modules",{"Reachability_Search":legacy}), \
                 patch("Fixed_X_Dynamics.capture_section",return_value=section), \
                 patch("Fixed_X_Dynamics.certify",side_effect=PlanRejected("initial acceleration")), \
                 patch("Fixed_X_Dynamics.source_seeds",return_value=q), \
                 patch("Fixed_X_Dynamics.optimize_configurations",side_effect=PlanRejected("legacy optimizer")), \
                 patch("Surface_Dynamics_Recovery.surface_dynamics_candidates",side_effect=lambda *a,**k:iter(())) as sparse:
                checked,method,error=_certify_at_speed(node,None,targets,result)
            self.assertIs(checked,result)
            self.assertIn("not certified",error)
            task=[c for c in sparse.call_args_list if c.kwargs.get("task_space")]
            self.assertEqual(len(task),1 if tagged else 0)
            if task:
                self.assertAlmostEqual(task[0].args[7],.0936)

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
