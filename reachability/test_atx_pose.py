"""Synthetic independent-pose and CAD regression; no ROS hardware."""
import sys
from pathlib import Path
import unittest
import threading
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from ATX_Pose_Feasibility import scan, intervals, x_grid
from Compute_Backend import ComputeBackend
from core.standard_waypoints import generate

class SimModel:
    center=np.zeros(7)
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q): return np.asarray(q[:3]),np.eye(3),None,None
    def solve(self,p,r,seed):
        if abs(p[0])>1.01: return None
        q=np.r_[p,np.zeros(4)]
        return q,0.,0.,0.
    def seeds(self,current,count):
        yield current
        yield self.center

class Scene:
    arm=np.zeros(7)
    def __init__(self): self.verified=[]; self.x=None
    def place(self,m): self.x=round(float(m[0,3]),6)
    def valid(self,q): return abs(self.x-.5)>1e-8 and q[1]<.5
    def verify(self): self.verified.append(self.x)

def pose(y):
    return dict(nozzle_mm=[0.,float(y),0.],quat_xyzw=[0.,0.,0.,1.])

class TestATX(unittest.TestCase):
    def test_parallel_scan_independent_collision_and_intervals(self):
        product=np.eye(4); product[0,3]=.9
        cpu=ComputeBackend("cpu",log=lambda _:None)
        def run(workers):
            scene=Scene()
            result=scan(SimModel(),[pose(0),pose(1000)],product,np.eye(4),0,1,.25,scene,
                        workers=workers,backend=cpu,envelope=False,progress=lambda _:None)
            self.assertEqual(set(scene.verified),{0,.25,.5,.75,1.})
            self.assertTrue(result["complete"])
            self.assertFalse(result["executable"])
            self.assertEqual(result["sampled_intervals"],[[[0,.25],[.75,1]],[]])
            for station in result["stations"]:
                for row in station["solutions"]:
                    self.assertAlmostEqual(row["joints_rad"][0],station["x_m"])
            return result["sampled_intervals"]
        self.assertEqual(run(1),run(2))
    def test_budget_and_grid(self):
        result=scan(SimModel(),[pose(0)],np.eye(4),np.eye(4),0,1,.25,Scene(),
            workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,budget_s=0,progress=lambda _:None)
        self.assertFalse(result["complete"])
        self.assertEqual(result["sampled_intervals"],[[]])
        np.testing.assert_allclose(x_grid(0,1,.3),[0,.3,.6,.9,1])
        self.assertEqual(intervals([0,1,2,3],[0,2,3]),[[0,0],[2,3]])
    def test_standard_preview_before_scan_and_cancel(self):
        from core.trajectory_x_pose import generate_and_scan
        event=threading.Event()
        controls=[dict(pose_id=1,group_id=2,nozzle_mm=[0.,0.,50.])]
        shown=[]
        def preview(poses):
            shown.extend(poses)
            event.set()
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(controls,{})), \
             patch("core.trajectory_x_pose.subprocess.Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"ATX cancelled"):
                generate_and_scan(None,None,None,None,[1],{},5.,np.eye(4),np.eye(4),{},event,
                    directory="unused",surface_groups={1:2},methods={1:"auto"},tilt_deg=45.,
                    progress_callback=lambda _:None,preview_callback=preview)
        self.assertEqual(shown,controls)
        spawn.assert_not_called()

    def test_atx_uses_repaired_standard_geometry_and_control_indices(self):
        from core.trajectory_x_pose import generate_sparse_controls
        def point(x,face):
            return dict(nozzle=np.array([x,0.,50.]),surface=np.array([x,0.,0.]),
                        normal=np.array([0.,0.,1.]),quat=np.array([1.,0.,0.,0.]),face=face)
        geometry=dict(strokes=[
            dict(patch_id=41,points=[point(0.,0),point(5.,0),point(10.,0)],control_indices=[0,2]),
            dict(patch_id=8,points=[point(20.,1),point(25.,1),point(30.,1)],control_indices=[0,2],
                 coverage_repair=True)],rejected={"occluded":2})
        captured=[]
        with patch("core.trajectory_x_pose.generate_standard_geometry",return_value=(geometry,None,None,None)) as shared:
            poses,rejected=generate_sparse_controls(None,None,None,None,[41,8],{},5.,
                surface_groups={41:1,8:1},methods={41:"auto",8:"auto"},tilt_deg=45.,
                stop=lambda:None,progress_callback=lambda _:None,geometry_callback=captured.append)
        shared.assert_called_once()
        self.assertEqual([p["surface_id"] for p in poses],[41,41,8,8])
        self.assertEqual([p["standard_point_index"] for p in poses],[0,2,0,2])
        self.assertEqual(captured,[geometry])
        self.assertEqual(rejected,{"occluded":2})

    def test_sparse_actual_surface_samples(self):
        class Clear:
            def visible(self,origin,targets): return [True]*len(targets)
            def collides(self,*_): return False
            def closest_point(self,p): return p,0,50.
        class Gap:
            def too_close(self,*_): return False
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        args=(v,f,[1,1],[True,True],[1],profile,5.)
        dense=generate(*args,surface=Clear(),clearance=Gap())
        sparse=generate(*args,surface=Clear(),clearance=Gap(),independent_poses=True)
        count=lambda r:sum(len(s["points"]) for s in r["strokes"])
        self.assertLess(count(sparse),count(dense))
        self.assertGreater(count(sparse),0)
        for s in sparse["strokes"]:
            for p in s["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertGreaterEqual(p["face"],0)

if __name__=="__main__": unittest.main()
