"""Regression coverage for reverse endpoint extension and acceptance gates."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from Fixed_X_Endpoint import endpoint_candidates, optimized_endpoint_candidates, _cone_projection
from Fixed_X_Analysis import run_fixed_x, ISOLATED_STATUS
from Waypoint_Alternatives import confirmed_nominal_constraints
from Painting_Timing import PlanRejected
from Fixed_X_Dynamics import certify_or_optimize
import test_fixed_x_continuity as previous
import test_fixed_x_analysis as fixtures


class Model(previous.RedundantModel):
    span=np.full(7,4.)

    def checked_samples(self,targets,path,stop):
        return [(0,0.,path[0][0])]+[(i,1.,p[0]) for i,p in enumerate(path[1:],1)]


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.model=Model()
        self.targets=[fixtures.Target(i,x) for i,x in enumerate(np.arange(8)*.005,1)]
        self.constraints=confirmed_nominal_constraints(self.targets,50)
        self.anchors={t.row_index:(t,np.array([t.x,0.,0.,0.,.5,0.,0.]),.05,0.,0.)
                      for t in self.targets[2:]}

    def candidates(self,**kwargs):
        return endpoint_candidates(self.model,self.targets,self.anchors,np.ones(7),
            self.constraints,180.,.2,kwargs.pop("stop",lambda:None),lambda _:None,
            tilt_deg=45.,**kwargs)

    def test_two_missing_leading_rows_freeze_suffix_and_keep_order(self):
        with patch("Fixed_X_Endpoint.solve_replacement",return_value=None):
            path=next(self.candidates(),None)
        self.assertIsNotNone(path)
        self.assertEqual([z[0].row_index for z in path],list(range(1,9)))
        for i,item in enumerate(path):
            self.assertAlmostEqual(item[1][4],.5)
            self.assertAlmostEqual(item[2],.05)
            if i>=2:
                self.assertIs(item,self.anchors[i+1])

    def test_cone_projection_keeps_continuation_inside_approved_tilt(self):
        from scipy.spatial.transform import Rotation
        r=Rotation.from_euler("y",50.,degrees=True).as_matrix()
        projected=_cone_projection(r,np.eye(3),45.)
        angle=np.degrees(np.arccos(np.clip(projected[2,2],-1.,1.)))
        self.assertLessEqual(angle,45.)
        self.assertGreater(angle,44.99)

    def test_coupled_local_fit_keeps_fixed_boundary_and_tail(self):
        candidates=list(optimized_endpoint_candidates(self.model,self.targets,self.anchors,
            np.ones(7),np.full(7,10.),self.constraints,180.,.2,lambda:None,lambda _:None,
            tilt_deg=45.,budget=3.))
        self.assertTrue(candidates)
        for path in candidates:
            self.assertEqual([z[0].row_index for z in path],list(range(1,9)))
            self.assertIs(path[-1],self.anchors[8])
            self.assertIs(path[-2],self.anchors[7])
            for t,item in zip(self.targets,path):
                self.assertAlmostEqual(item[1][0],t.x,places=5)

    def test_one_missing_leading_row(self):
        t=self.targets[1]
        self.anchors[t.row_index]=(t,np.array([t.x,0.,0.,0.,.5,0.,0.]),.05,0.,0.)
        with patch("Fixed_X_Endpoint.solve_replacement",return_value=None):
            path=next(self.candidates(),None)
        self.assertIsNotNone(path)
        self.assertIs(path[1],self.anchors[2])

    def test_interior_gap_not_handled_as_endpoint(self):
        self.anchors.pop(5)
        self.assertEqual(list(self.candidates()),[])

    def test_no_cross_group_or_missing_source_row(self):
        self.targets[-1].group_id="another"
        self.assertEqual(list(self.candidates()),[])
        self.targets[-1].group_id=self.targets[0].group_id
        self.targets.pop(1)
        self.assertEqual(list(self.candidates()),[])

    def test_missing_constraints_not_adjusted(self):
        self.constraints.pop(1)
        self.assertEqual(list(self.candidates()),[])

    def test_no_path_when_joint_or_surface_invalid(self):
        self.model.lower=self.model.lower.copy()
        self.model.lower[0]=.006
        with patch("Fixed_X_Endpoint.solve_replacement",return_value=None):
            self.assertEqual(list(self.candidates()),[])

    def test_forward_edge_validation_mandatory(self):
        with patch("Fixed_X_Endpoint.solve_replacement",return_value=None), \
             patch("Fixed_X_Endpoint.validate_alternative_path",return_value=False):
            self.assertEqual(list(self.candidates()),[])

    def test_cancellation_propagates(self):
        def stop(): raise fixtures.Stopped()
        with self.assertRaises(fixtures.Stopped):
            list(self.candidates(stop=stop))

    def test_local_window_can_repair_adjacent_anchor(self):
        # First two rows require the alternative redundant branch. The first
        # anchor cannot connect to it, even though the final anchor is valid.
        t=self.targets[2]
        self.anchors[3]=(t,np.array([t.x,0.,0.,0.,0.,0.,0.]),.05,0.,0.)
        solve=self.model.solve
        def solve_branch(position,rotation,seed):
            if position[0]<.01 and seed[4]<.25:
                return None
            return solve(position,rotation,seed)
        self.model.solve=solve_branch
        with patch("Fixed_X_Endpoint.solve_replacement",return_value=None):
            path=next(self.candidates(),None)
        self.assertIsNotNone(path)
        self.assertAlmostEqual(path[2][1][4],.5)
        self.assertIs(path[-1],self.anchors[8])


class IntegrationTests(unittest.TestCase):
    def node(self):
        node=previous.NeighborTests().node()
        node.args.fixed_x_paint_speed_mm_s=150.
        node.fixed_x_neighbor_stroke=lambda *args:None
        return node

    def test_endpoint_attempt_precedes_generic_gap_and_only_commits_pass(self):
        node=self.node()
        seen=[]
        def end(state,ts,anchors):
            self.assertEqual(sorted(anchors),list(range(3,21)))
            seen.append("endpoint")
            for method in ("REJECTED","ENDPOINT_REVERSE_COMPLETE"):
                yield (20,[],[0]*len(ts),method)
        node.fixed_x_endpoint_candidates=end
        def generic(*a):
            self.fail("Successful endpoint must not call generic gap recovery")
        node.fixed_x_neighbor_candidates=generic
        def dynamics(state,ts,result,method):
            seen.append(method)
            return result,method,"collision" if method=="REJECTED" else None
        node.fixed_x_dynamics=dynamics
        self.assertTrue(run_fixed_x(node,[[fixtures.Target(i,.2) for i in range(1,21)]],fixtures.Stopped))
        self.assertEqual(seen,["endpoint","REJECTED","ENDPOINT_REVERSE_COMPLETE"])
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows))

    def test_endpoint_timeout_preserves_existing_gap_recovery(self):
        node=self.node()
        def timeout(*a):
            raise TimeoutError("local budget")
        node.fixed_x_endpoint_candidates=timeout
        node.fixed_x_neighbor_stroke=lambda state,ts,hints:(20,[],[0]*len(ts),"NEIGHBOR")
        node.fixed_x_dynamics=lambda state,ts,result,method:(result,method,None)
        self.assertTrue(run_fixed_x(node,[[fixtures.Target(i,.2) for i in range(1,21)]],fixtures.Stopped))

    def test_failed_recovery_retains_good_suffix_and_original_rows(self):
        node=self.node()
        node.fixed_x_endpoint_candidates=lambda state,ts,anchors:iter([
            (20,[],[0]*len(ts),"ENDPOINT_REVERSE_COMPLETE")])
        node.fixed_x_dynamics=lambda state,ts,result,method:(result,method,
            "collision" if method=="ENDPOINT_REVERSE_COMPLETE" else None)
        self.assertFalse(run_fixed_x(node,[[fixtures.Target(i,.2) for i in range(1,21)]],fixtures.Stopped))
        self.assertEqual([r["path_status"] for r in node.report_rows[:2]],[ISOLATED_STATUS]*2)
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows[2:]))
        self.assertEqual([r["row_index"] for r in node.report_rows],list(range(1,21)))

    def test_failed_strict_preflight_does_not_run_global_optimizer(self):
        targets=[fixtures.Target(i,x) for i,x in enumerate([0.,.005],1)]
        q=np.zeros((2,7)); q[1,0]=.005
        poses=np.column_stack((q[:,:3],np.zeros((2,3)),np.ones(2)))
        model=Model()
        node=SimpleNamespace(args=SimpleNamespace(fixed_x_paint_speed_mm_s=150.,
            fixed_x_max_tilt_deg=45.,orientation_limit_deg=180.),
            alternative_constraints=confirmed_nominal_constraints(targets,50),
            _fixed_x_live_limits=(model,np.ones(7),np.ones(7),None),
            check_stop=lambda:None,get_logger=lambda:SimpleNamespace(info=lambda _:None))
        result=(q[-1],[],[0.,0.],"ENDPOINT_REVERSE_COMPLETE")
        section={"poses":poses.tolist(),"segments":[{"positions":q.tolist()}]}
        with patch("Fixed_X_Dynamics.capture_section",return_value=section), \
             patch("Fixed_X_Dynamics.certify",side_effect=PlanRejected("collision")) as certify, \
             patch("Fixed_X_Dynamics.source_seeds") as globally_optimize:
            actual,method,error=certify_or_optimize(node,q[0],targets,result)
            self.assertIs(actual,result)
            self.assertEqual(method,"ENDPOINT_REVERSE_COMPLETE")
            self.assertEqual(error,"collision")
            self.assertEqual(certify.call_count,1)
            globally_optimize.assert_not_called()


if __name__=="__main__":
    unittest.main()
