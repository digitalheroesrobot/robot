"""Headless CAD/conveyor preview simulations; no hardware or ROS commands."""
import threading
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.compute_backend import get_backend
from core.hybrid_waypoints import HybridContours
from core.standard_waypoints import generate as standard_generate
from core.conveyor_native import generate


class HybridWaypointTests(unittest.TestCase):
    def setUp(self):
        self.vertices=np.array([[0,0,0],[0,0,100],[100,0,100],[100,0,0]],float)
        self.faces=np.array([[0,1,2],[0,2,3]])
        self.labels=np.ones(2,int)
        self.allowed=np.ones(2,bool)
        self.profile=dict(standoff_mm=50.,spray_cone_angle_deg=45.,overlap_percent=30.)

    def standard(self, optimizer=None):
        return standard_generate(self.vertices,self.faces,self.labels,self.allowed,[1],
            self.profile,5.,hybrid_contour=optimizer)

    def optimizer(self, window=lambda p,t:(0.,10.-t)):
        return HybridContours(self.profile,5.,10.,30.,150.,np.eye(4),window,
            lambda:None,lambda _:None)

    def test_sparse_then_interpolate_vertical_serpentine(self):
        optimizer=self.optimizer()
        result=self.standard(optimizer)
        self.assertEqual(len(result["strokes"]),4)
        self.assertEqual(optimizer.stats["sparse_controls"],12)
        self.assertGreater(optimizer.stats["interpolated_waypoints"],12)
        for i, stroke in enumerate(result["strokes"]):
            pts=np.array([p["nozzle"] for p in stroke["points"]])
            self.assertTrue(np.allclose(pts[:,0],pts[0,0]))
            self.assertTrue(np.allclose(pts[:,1],50.))
            self.assertAlmostEqual(pts[-1,2]-pts[0,2],100.*(-1)**i)
            self.assertLessEqual(np.max(np.linalg.norm(np.diff(pts,axis=0),axis=1)),5.+1e-8)
        self.assertFalse(any(s.get("hybrid") for s in self.standard()["strokes"]))

    def test_unreachable_sparse_window_does_not_generate(self):
        optimizer=self.optimizer(lambda p,t:(2.,1.))
        self.assertEqual(self.standard(optimizer)["strokes"],[])
        self.assertEqual(optimizer.stats["deferred_contours"],4)

    def test_forward_schedule_and_original_mode(self):
        motion=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,
            workspace_x_max_m=1.,workspace_x_resolution_mm=5.)
        pose=np.eye(4); pose[0,3]=.59
        backend=get_backend()
        args=(self.vertices,self.faces,self.labels,self.allowed,[1],self.profile,
              5.,pose,np.eye(4),motion,150.)
        for hybrid,version in [(False,"V6"),(True,"HYBRID_V1")]:
            result=generate(*args,threading.Event(),hybrid=hybrid,
                reach=(np.zeros(3),2.,0.),anchor_budget=8,max_candidates=100,backend=backend)
            self.assertEqual(result["coverage_version"],version)
            self.assertEqual(result["status"],"TIMED_GEOMETRY_PROPOSAL_ONLY")
            self.assertEqual(result["schedule_kind"],"GEOMETRY_ONLY")
            self.assertAlmostEqual(result["covered_area_mm2"],10000.)
            self.assertEqual(result["planning_origin_x_m"],0.)
            self.assertEqual(result["current_product_x_m"],.59)
            self.assertTrue(result["proposals"])
            for p in result["proposals"]:
                self.assertLessEqual(p["start_x_m"],p["end_x_m"])
                self.assertLessEqual(p["end_x_m"],1.+1e-9)
            for a,b in zip(result["proposals"],result["proposals"][1:]):
                self.assertLessEqual(a["end_s"],b["start_s"]+1e-9)
            if hybrid:
                self.assertEqual(result["hybrid_optimization"]["catalogue_strokes"],4)


if __name__=="__main__":
    unittest.main()
