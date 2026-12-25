"""Offline safety and recovery regressions for integrated surface and lead paths."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from Integrated_Surface import integrated_surface_candidates, corner_weights
from Painting_Leads import lead_candidates
from Painting_Timing import (PlanRejected, retime_paint, validate_paint_geometry,
                             validate_bounds, validation_samples, paint_timing_summary)
from Waypoint_Alternatives import confirmed_nominal_constraints, pose_geometry, valid_replacement
from Fixed_X_Rescue import anchored_gap_candidates
from Fixed_X_Analysis import run_fixed_x
from test_fixed_x_analysis import Target, Stopped
from test_fixed_x_continuity import RedundantModel
import test_fixed_x_continuity as previous_tests
from test_painting_dynamics import LinearModel


def poses_for(q):
    return np.column_stack((q[:,:3],np.zeros((len(q),3)),np.ones(len(q))))


class SurfaceTests(unittest.TestCase):
    def test_corner_weights_only_interior(self):
        weights=corner_weights([[0,0,0],[.005,0,0],[0,.002,0],[0,.005,0]])
        self.assertEqual(weights[0],0.)
        self.assertEqual(weights[-1],0.)
        self.assertGreater(weights[1],.8)

    def test_integrated_surface_keeps_exact_hit_and_smooths_redundancy(self):
        model=LinearModel()
        q=np.zeros((5,7));q[:,0]=np.linspace(0.,.04,5);q[1::2,4]=.15
        targets=[Target(i,x) for i,x in enumerate(q[:,0],1)]
        c=confirmed_nominal_constraints(targets,50)
        result=next(integrated_surface_candidates(model,targets,poses_for(q),q,c,np.ones(7),
                            np.full(7,10.),45.,180.,budget=4.),None)
        self.assertIsNotNone(result)
        new,poses,d=result
        np.testing.assert_allclose(d,.05,atol=1e-10)
        for t,joints,dist in zip(targets,new,d):
            hit,rot=pose_geometry(t,c[t.row_index])
            self.assertIsNotNone(valid_replacement(model,joints,dist,hit,rot,c[t.row_index],45.))
        self.assertLess(np.max(np.abs(np.diff(new[:,4],n=2))),.01)
        np.testing.assert_allclose(poses[:,:3],q[:,:3],atol=1e-4)

    def test_sharp_corner_tcp_can_change_without_moving_surface_hits(self):
        from scipy.spatial.transform import Rotation
        class TiltModel(LinearModel):
            def fk(self,q):
                r=Rotation.from_euler("y",q[3]).as_matrix()
                jp=np.zeros((3,7));jp[:3,:3]=np.eye(3)
                ja=np.zeros((3,7));ja[:,3]=np.cross([0,1,0],r[:,2])
                return q[:3],r,jp,ja
        m=TiltModel()
        q=np.zeros((4,7));q[:,0]=[0.,.003,.0005,.0003]
        targets=[Target(i,x) for i,x in enumerate(q[:,0],1)]
        constraints=confirmed_nominal_constraints(targets,50)
        candidates=list(integrated_surface_candidates(m,targets,poses_for(q),q,constraints,
                       np.full(7,2.),np.full(7,10.),45.,180.,budget=4.))
        self.assertTrue(candidates)
        new,poses,d=candidates[0]
        self.assertLess(np.linalg.norm(np.diff(poses[:,:3],n=2,axis=0)),
                        np.linalg.norm(np.diff(q[:,:3],n=2,axis=0)))
        for t,joints,distance in zip(targets,new,d):
            hit,rot=pose_geometry(t,constraints[t.row_index])
            self.assertIsNotNone(valid_replacement(m,joints,distance,hit,rot,constraints[t.row_index],45.))

    def test_missing_surface_metadata_does_not_authorize_adjustment(self):
        q=np.zeros((3,7));q[:,0]=[0.,.005,.01]
        targets=[Target(i,x) for i,x in enumerate(q[:,0],1)]
        self.assertEqual(list(integrated_surface_candidates(LinearModel(),targets,poses_for(q),q,{},
                            np.ones(7),np.ones(7),45.,180.)),[])

    def test_stop_propagates(self):
        q=np.zeros((3,7));q[:,0]=[0.,.005,.01]
        targets=[Target(i,x) for i,x in enumerate(q[:,0],1)]
        def stop(): raise Stopped()
        with self.assertRaises(Stopped):
            list(integrated_surface_candidates(LinearModel(),targets,poses_for(q),q,
                 confirmed_nominal_constraints(targets,50),np.ones(7),np.ones(7),45.,180.,stop))


class LeadTests(unittest.TestCase):
    def fixture(self):
        q=np.zeros((2,7));q[1,0]=.004
        return q,LinearModel(),np.ones(7),np.full(7,3.)

    def test_leads_reach_cruise_without_changing_paint_or_queue_endpoints(self):
        q,m,v,a=self.fixture()
        p=next(lead_candidates(q,m,v,a,None))
        start,end=p["paint_window"]
        self.assertGreater(start,0.)
        self.assertLess(end,p["duration"])
        np.testing.assert_allclose(p["positions"][[0,-1]],q,atol=1e-12)
        np.testing.assert_allclose(p["spline"]([start,end]),q,atol=1e-12)
        np.testing.assert_allclose(p["velocities"][[0,-1]],0.,atol=1e-12)
        np.testing.assert_allclose(p["spline"]([start,end],1)[:,0],p["cruise_speed"],atol=1e-10)
        validate_bounds(p["spline"],m.lower,m.upper,v,a,subdivide_derivatives=True)
        samples=list(validation_samples(p))
        validate_paint_geometry(p,m,poses_for(q),samples)
        self.assertTrue(any(t<start and joints[0]<0 for t,joints in samples))
        self.assertTrue(any(t>end and joints[0]>.004 for t,joints in samples))
        self.assertEqual(paint_timing_summary(p)["paint_window_s"],[start,end])

    def test_impossible_limits_not_relaxed(self):
        q,m,v,a=self.fixture()
        self.assertEqual(list(lead_candidates(q,m,v,a*.00001,None)),[])

    def test_outside_joint_position_limits_rejected(self):
        q,m,v,a=self.fixture()
        m.lower=m.lower.copy();m.lower[0]=0.
        # The return-to-boundary loop would leave the allowed joint interval.
        self.assertEqual(list(lead_candidates(q,m,v,a,None)),[])

    def test_leads_are_opt_in_and_need_geometry_callback(self):
        q,m,v,a=self.fixture()
        def check(p): validate_paint_geometry(p,m,poses_for(q),list(validation_samples(p)))
        with patch("Painting_Timing.retime",side_effect=PlanRejected("no ramps")), \
             patch("Painting_Timing._short_stroke_retime",side_effect=PlanRejected("no ramps")):
            with self.assertRaises(PlanRejected):
                retime_paint(q,m,v,a,paint_speed=.15,minimum_speed=.1,short_stroke=True)
            p=retime_paint(q,m,v,a,paint_speed=.15,minimum_speed=.1,short_stroke=True,
                           spray_off_leads=True,geometry_check=check)
            self.assertEqual(p["speed_profile"],"SPRAY_OFF_LEADS_C2")
            with self.assertRaises(PlanRejected):
                retime_paint(q,m,v,a,paint_speed=.15,short_stroke=True,spray_off_leads=True,geometry_check=check)

    def test_live_rejected_lead_candidate_is_retried(self):
        q,m,v,a=self.fixture()
        candidates=list(lead_candidates(q,m,v,a,None))
        self.assertGreaterEqual(len(candidates),2)
        checked=[]
        def live(plan):
            checked.append(plan)
            if len(checked)==1:
                raise PlanRejected("lead collision")
        with patch("Painting_Timing.retime",side_effect=PlanRejected("no ramps")), \
             patch("Painting_Timing._short_stroke_retime",side_effect=PlanRejected("no ramps")), \
             patch("Painting_Leads.lead_candidates",return_value=iter(candidates)):
            plan=retime_paint(q,m,v,a,paint_speed=.15,minimum_speed=.1,short_stroke=True,
                spray_off_leads=True,geometry_check=lambda p:None,lead_check=live)
        self.assertEqual(len(checked),2)
        self.assertIs(plan,candidates[1])

    def test_lead_collision_samples_are_not_filtered_out_of_live_analysis(self):
        from Fixed_X_Dynamics import certify
        import sys
        q,m,v,a=self.fixture()
        p=next(lead_candidates(q,m,v,a,None))
        node=SimpleNamespace(check_stop=lambda:None,
             get_logger=lambda:SimpleNamespace(info=lambda s:None),
             state_valid=lambda z:(z[0]>=0.,SimpleNamespace(contacts=[])))
        section={"segments":[{"kind":"paint","positions":q.tolist()}],"poses":poses_for(q).tolist()}
        with patch.dict(sys.modules,{"Reachability_Search":SimpleNamespace(
                left_positions=lambda z:z,set_left_positions=lambda _,z:z)}), \
                patch("Fixed_X_Dynamics.retime_paint",return_value=p):
            with self.assertRaisesRegex(PlanRejected,"collision"):
                certify(node,q[0],section,(m,v,a,None),.15)


class AnchoredTests(unittest.TestCase):
    def test_anchored_gap_exact_branch_search_recovers_two_rows(self):
        class Model(RedundantModel):
            span=np.full(7,4.)
            def checked_samples(self,targets,path,stop):
                return [(0,0.,path[0][0])]+[(i,1.,z[0]) for i,z in enumerate(path[1:],1)]
        model=Model()
        targets=[Target(i,x) for i,x in enumerate(np.arange(4)*.005,1)]
        c=confirmed_nominal_constraints(targets,50)
        anchors={t.row_index:(t,np.array([t.x,0,0,0,0,0,0]),.05,0.,0.)
                 for t in (targets[0],targets[-1])}
        with patch("Fixed_X_Rescue.solve_replacement",return_value=None):
            result=next(anchored_gap_candidates(model,targets,np.arange(4)*.05,anchors,np.ones(7),
                        c,180.,.2,lambda:None,time.monotonic()+3.,45.),None)
        self.assertIsNotNone(result)
        self.assertEqual([z[0].row_index for z in result],[1,2,3,4])

    def test_retries_after_first_complete_branch_fails_dynamics(self):
        node=previous_tests.NeighborTests().node()
        node.args.fixed_x_paint_speed_mm_s=150.
        node.fixed_x_neighbor_stroke=lambda *args:None
        node.fixed_x_neighbor_candidates=lambda state,ts,hints:iter([
            (20,[],[0]*len(ts),"BAD"),(20,[],[0]*len(ts),"GOOD")])
        calls=[]
        def dynamics(state,ts,result,method):
            calls.append(method)
            return result,method,"collision" if method=="BAD" else None
        node.fixed_x_dynamics=dynamics
        self.assertTrue(run_fixed_x(node,[[Target(i,.2) for i in range(1,21)]],Stopped))
        self.assertEqual(calls,["BAD","GOOD"])
        self.assertTrue(all(r["result"]=="PASS" for r in node.report_rows))
