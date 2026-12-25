"""Synthetic regressions for the three stationary-recovery improvements."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from Fixed_X_Continuity import continuous_paths
from Fixed_X_Analysis import run_fixed_x, ISOLATED_STATUS
from Painting_Timing import (PlanRejected, retime, retime_paint,
    validate_bounds, validate_paint_geometry, validation_samples)
from test_fixed_x_analysis import Target, Node, Stopped
from test_painting_dynamics import LinearModel


class RedundantModel(LinearModel):
    """Synthetic exact TCP with two possible redundant joint branches."""
    def seeds(self,current,count):
        yield current
        yield np.zeros(7)
        yield np.ones(7)*.5

    def solve(self,position,rotation,seed):
        q=np.zeros(7)
        q[:3]=position
        q[4]=.5 if seed[4]>.25 else 0.
        return q,0.,0.,0.


class ContinuityTests(unittest.TestCase):
    def test_prefers_consistent_branch_over_alternating_recorded_seeds(self):
        q=np.zeros((8,7))
        q[:,0]=np.arange(8)*.005
        q[::2,4]=.5
        poses=np.column_stack((q[:,:3],np.zeros((8,3)),np.ones(8)))
        paths=list(continuous_paths(RedundantModel(),poses,q,np.ones(7),
                                    np.full(7,10.),.1,45.,.2))
        self.assertTrue(paths)
        for path in paths:
            self.assertEqual(len(path),8)
            actual=np.asarray([p[0] for p in path])
            np.testing.assert_allclose(actual[:,:3],q[:,:3])
            self.assertLess(np.max(np.abs(np.diff(actual[:,4]))),1e-10)

    def test_disconnected_branch_not_returned_as_complete(self):
        class Bad(RedundantModel):
            def solve(self,position,rotation,seed):
                if .004<position[0]<.006:
                    return None
                return super().solve(position,rotation,seed)
        poses=np.column_stack((np.arange(4)*.005,np.zeros((4,5)),np.ones(4)))
        self.assertEqual(list(continuous_paths(Bad(),poses,np.zeros((4,7)),
                                 np.ones(7),np.ones(7),.1,45.,.2)),[])

    def test_cancellation_propagates(self):
        def stop(): raise Stopped()
        poses=np.column_stack((np.arange(3)*.005,np.zeros((3,5)),np.ones(3)))
        with self.assertRaises(Stopped):
            list(continuous_paths(RedundantModel(),poses,np.zeros((3,7)),
                                  np.ones(7),np.ones(7),.1,45.,.2,stop))

    def test_live_certification_is_required_before_using_new_branch(self):
        from Fixed_X_Dynamics import certify_or_optimize
        q=np.zeros((2,7)); q[1,0]=.005
        poses=np.column_stack((q[:,:3],np.zeros((2,3)),np.ones(2)))
        targets=[Target(i,p[0]) for i,p in enumerate(poses,1)]
        result=(q[-1],[],[0.,0.],"ORIGINAL")
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.,
            fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
            MAX_CARTESIAN_JUMP_RAD=.2,alternative_constraints={},
            _fixed_x_live_limits=(RedundantModel(),np.ones(7),np.full(7,10.),np.full(7,np.inf)),
            check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda s:None),
            sampled_axial_stroke=lambda *a,**kw:result)
        section={"poses":poses.tolist(),"segments":[{"positions":q.tolist()}]}
        path=[(x,0.,0.,0.) for x in q]
        import sys
        stub=SimpleNamespace(left_positions=lambda state:state)
        for reject in (False,True):
            with patch.dict(sys.modules,{"Reachability_Search":stub}), \
                 patch("Fixed_X_Dynamics.capture_section",return_value=section), \
                 patch("Fixed_X_Dynamics.source_seeds",return_value=q), \
                 patch("Fixed_X_Continuity.continuous_paths",return_value=iter([path])), \
                 patch("Fixed_X_Dynamics.certify",side_effect=[PlanRejected("dynamic failure"),
                      PlanRejected("collision") if reject else None]) as certificate, \
                 patch("Fixed_X_Dynamics.optimize_configurations",side_effect=PlanRejected("unreachable")):
                candidate,method,error=certify_or_optimize(node,q[0],targets,result)
                self.assertEqual(certificate.call_count,2)
                if reject:
                    self.assertIs(candidate,result)
                    self.assertIsNotNone(error)
                else:
                    self.assertEqual(method,"CONTINUITY_DYNAMICS_COMPLETE")
                    self.assertIsNone(error)


class ShortStrokeTests(unittest.TestCase):
    def test_two_point_short_stroke_gets_certified_ramps(self):
        q=np.zeros((2,7)); q[1,0]=.002
        m=LinearModel(); v=np.ones(7); a=np.full(7,20.)
        poses=np.column_stack((q[:,:3],np.zeros((2,3)),np.ones(2)))
        with self.assertRaises(PlanRejected):
            retime(q,m,v,a,paint_speed=.15)
        p=retime_paint(q,m,v,a,paint_speed=.15,minimum_speed=.1,short_stroke=True,
             geometry_check=lambda plan:validate_paint_geometry(plan,m,poses,list(validation_samples(plan))))
        self.assertEqual(p["cruise_speed"],.15)
        self.assertLess(p["ramp"],.025)
        np.testing.assert_allclose(p["positions"][[0,-1]],q,atol=1e-10)
        np.testing.assert_allclose(p["velocities"][[0,-1]],0.,atol=1e-10)
        validate_bounds(p["spline"],m.lower,m.upper,v,a,subdivide_derivatives=True)
        validate_paint_geometry(p,m,poses,list(validation_samples(p)))

    def test_infeasible_short_stroke_does_not_lower_cruise_under_100(self):
        q=np.zeros((2,7)); q[1,0]=.002
        with self.assertRaisesRegex(PlanRejected,"100 mm/s minimum not certified"):
            retime_paint(q,LinearModel(),np.ones(7),np.full(7,.01),
                         paint_speed=.15,minimum_speed=.1,short_stroke=True)

    def test_rejected_geometry_never_certified_by_short_stroke_fallback(self):
        q=np.zeros((2,7)); q[1,0]=.002
        def reject(plan): raise PlanRejected("bad geometry")
        with self.assertRaises(PlanRejected):
            retime_paint(q,LinearModel(),np.ones(7),np.full(7,20.),
                paint_speed=.15,minimum_speed=.1,short_stroke=True,geometry_check=reject)

    def test_legacy_companion_does_not_opt_into_short_stroke_policy(self):
        q=np.zeros((2,7));q[1,0]=.002
        with patch("Painting_Timing._short_stroke_retime") as short:
            with self.assertRaises(PlanRejected):
                retime_paint(q,LinearModel(),np.ones(7),np.full(7,20.),
                             paint_speed=.15,short_stroke=True)
            short.assert_not_called()

    def test_normal_fast_path_not_changed(self):
        q=np.zeros((3,7));q[:,0]=[0.,.1,.2]
        with patch("Painting_Timing._short_stroke_retime") as short:
            p=retime_paint(q,LinearModel(),np.ones(7),np.full(7,20.),
                paint_speed=.15,minimum_speed=.1,short_stroke=True)
            self.assertEqual(p["cruise_speed"],.15)
            short.assert_not_called()


class NeighborTests(unittest.TestCase):
    def node(self):
        node=Node(lambda ts:len(ts)>16 or ts[0].row_index in (1,2))
        node.args=SimpleNamespace(fixed_x_max_tilt_deg=45.)
        node.fixed_x_recovery_runs=lambda state,ts:[(ts[:1],None),(ts[1:2],None),
                              (ts[2:],[(t,np.zeros(7)) for t in ts[2:]])]
        node.validate_fixed_x_recovery_run=lambda state,p:(20,[],[0]*len(p),"EXISTING")
        return node

    def test_two_isolated_neighbors_recovered_in_original_order(self):
        node=self.node()
        seen=[]
        def recover(state,ts,hints):
            seen.append([t.row_index for t in ts])
            self.assertEqual(len(hints),1)
            return (20,[],[0]*len(ts),"NEIGHBOR_SEEDED_COMPLETE")
        node.fixed_x_neighbor_stroke=recover
        self.assertTrue(run_fixed_x(node,[[Target(i,.2) for i in range(1,21)]],Stopped))
        self.assertEqual(seen,[list(range(1,21))])
        self.assertEqual([r["row_index"] for r in node.report_rows],list(range(1,21)))
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows))

    def test_failed_neighbor_recovery_keeps_original_good_section(self):
        node=self.node()
        node.fixed_x_neighbor_stroke=lambda *args:None
        self.assertFalse(run_fixed_x(node,[[Target(i,.2) for i in range(1,21)]],Stopped))
        self.assertEqual([r["path_status"] for r in node.report_rows[:2]],[ISOLATED_STATUS]*2)
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows[2:]))

    def test_dynamic_failure_in_combined_path_preserves_original_partition(self):
        node=self.node()
        node.args.fixed_x_paint_speed_mm_s=150.
        node.fixed_x_neighbor_stroke=lambda state,ts,hints:(20,[],[0]*len(ts),"NEIGHBOR_SEEDED_COMPLETE")
        node.fixed_x_dynamics=lambda state,ts,result,method:(result,method,
            "collision" if method=="NEIGHBOR_SEEDED_COMPLETE" else None)
        self.assertFalse(run_fixed_x(node,[[Target(i,.2) for i in range(1,21)]],Stopped))
        self.assertEqual([r["path_status"] for r in node.report_rows[:2]],[ISOLATED_STATUS]*2)
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows[2:]))
