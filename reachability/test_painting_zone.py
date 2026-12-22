"""Headless synthetic moving-workpiece regression; no hardware commands."""
import threading
import unittest
from unittest.mock import patch
import numpy as np
from test_dynamic_waypoints import SimModel
from core.painting_zone import JointFeedback, PaintingZone, joint_quality, plan_seeds, JOINT_NAMES
from core.conveyor_native import generate
from core.conveyor_native_inverse_map import InverseWorkspace

class FeedbackModel(SimModel):
    names=JOINT_NAMES
    def solve(self,p,r,seed):
        # Synthetic comfortable zone; no IK outside it.
        if not .12<=p[0]<=.38: return None
        return super().solve(p,r,seed)

class ZoneTests(unittest.TestCase):
    def test_feedback_geometry_only_and_joint_bounds(self):
        q=np.zeros((3,7)); q[2,0]=3.
        plan=dict(robot="robot1",status="JOINT_GEOMETRY_ONLY",joint_names=JOINT_NAMES,
                  sections=[dict(segments=[dict(kind="paint",positions=q.tolist())])])
        seeds=plan_seeds(plan)
        self.assertEqual(len(seeds),3)
        feedback=JointFeedback(FeedbackModel(),seeds)
        self.assertEqual(len(feedback.q),2)
        self.assertEqual(plan_seeds(dict(plan,status="FAILED")),[])
        self.assertEqual(plan_seeds(dict(plan,joint_names=JOINT_NAMES[::-1])),[])
        self.assertEqual(len(JointFeedback(SimModel(),seeds).q),0)

    def test_zone_ranking_preserves_range(self):
        zone=PaintingZone([0.,1.,2.,3.],[0.,1.,.5,0.],{})
        ranked=zone.rank(0.,3.,[0.,3.],[0.])
        self.assertEqual(ranked[0],1.)
        self.assertIn(0.,ranked)
        self.assertIn(3.,ranked)
        self.assertTrue(all(1.5<=x<=2.5 for x in zone.rank(1.5,2.5,[2.],[0.])))

    def test_smoother_path_ranks_higher(self):
        model=FeedbackModel()
        q=np.zeros((3,7)); other=q.copy(); other[1,0]=.4
        args=(model.motion_velocity,model.motion_acceleration,150.,300.)
        self.assertGreater(joint_quality(model,[0,1,2],q,*args)["score"],
                           joint_quality(model,[0,1,2],other,*args)["score"])

    def test_empty_inverse_workspace_seed_batch(self):
        index=InverseWorkspace(np.zeros((1,7)),np.array([[.25,0,0,0,0,1.]]),np.ones(7))
        self.assertEqual(index.seeds(np.empty((0,3)),np.empty((0,3))),[])
        self.assertEqual(len(index.seeds(np.array([[.25,0,0]]),np.array([[0,0,1.]]))),1)

    def test_live_model_failure_reports_root_error(self):
        v=np.array([[0,0,0],[0,0,40],[40,0,40],[40,0,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=45.,overlap_percent=30.)
        motion=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,
            workspace_x_max_m=.5,workspace_x_resolution_mm=10.)
        def failed():
            raise RuntimeError("Missing enabled acceleration limit for openarmx_left_joint4")
        with self.assertRaisesRegex(RuntimeError,"Missing enabled acceleration limit for openarmx_left_joint4"):
            generate(v,f,np.ones(2,int),np.ones(2,bool),[1],profile,5.,np.eye(4),np.eye(4),
                motion,150.,threading.Event(),zone=True,model_loader=failed)

    def test_full_zone_preview(self):
        self._check_full_zone_preview()

    def test_full_zone_preview_with_inverse_workspace(self):
        # Use the real nearest-neighbour index, including outside-envelope
        # stations, without requiring a live Robot 1 chain to build samples.
        q=np.zeros((8,7))
        q[:,0]=np.linspace(.12,.38,len(q))
        poses=np.column_stack((q[:,:3],np.tile([0.,0.,-1.],(len(q),1))))
        index=InverseWorkspace(q,poses,np.full(7,4.))
        class IndexedFeedbackModel(FeedbackModel):
            chain=[]
        with patch("core.conveyor_native_inverse_map.load_or_build",return_value=index):
            self._check_full_zone_preview(IndexedFeedbackModel,workspace_samples=8)

    def _check_full_zone_preview(self,model_class=FeedbackModel,workspace_samples=0):
        v=np.array([[0,0,0],[0,0,40],[40,0,40],[40,0,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=45.,overlap_percent=30.)
        motion=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,
            workspace_x_max_m=.5,workspace_x_resolution_mm=10.)
        product=np.eye(4); product[0,3]=.45
        result=generate(v,f,np.ones(2,int),np.ones(2,bool),[1],profile,5.,product,np.eye(4),
            motion,150.,threading.Event(),zone=True,model_loader=model_class,
            at2_seeds=[np.zeros(7).tolist()],reach=(np.array([.25,0,0]),.16,0.),
            anchor_budget=4,max_candidates=60,ik_search_seconds=8.,ik_workers=2,workspace_samples=workspace_samples)
        report=result["painting_zone"]
        self.assertEqual(result["coverage_version"],"ZONE_V2")
        self.assertEqual(result["status"],"TIMED_GEOMETRY_PROPOSAL_ONLY")
        self.assertAlmostEqual(report["x_m"][0],0.)
        self.assertAlmostEqual(report["x_m"][-1],.5)
        self.assertEqual(report["feedback_seeds"],1)
        self.assertTrue(.07<report["best_x_m"]<.4)
        self.assertTrue(any(c["passed"] for c in report["spot_checks"]))
        self.assertTrue(any(c["checked"]==0 for c in report["spot_checks"]))
        self.assertGreater(len(result["proposals"]),0)
        for p in result["proposals"]:
            self.assertEqual(p["ik_status"],"IK_KNOTS_PASSED")
            self.assertEqual(p["dynamic_preview_status"],"SPLINE_BOUNDS_PASSED")
            self.assertIn("zone_quality",p)
            self.assertGreaterEqual(p["relative_speed_mm_s"],50.)
            self.assertLessEqual(p["relative_speed_mm_s"],150.)
        print("Zone simulation:",report["band_x_m"],"coverage",result["covered_area_mm2"],
              "/",result["target_area_mm2"],"mm²",len(result["proposals"]),"strokes")

if __name__=="__main__": unittest.main()
