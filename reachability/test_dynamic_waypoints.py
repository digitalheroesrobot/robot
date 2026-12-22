"""Headless feasibility/overlay simulation; no robot commands."""
import unittest
import threading
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.compute_backend import get_backend
from core.dynamic_waypoints import DynamicFeasibility, dynamic_bounds, speed_choices
from core.conveyor_overlay import preview_strokes
from core.conveyor_native import generate

class SimModel:
    """Deterministic Cartesian test double; not the physical Robot 1 chain."""
    center=np.zeros(7); lower=np.full(7,-2.); upper=np.full(7,2.)
    span=upper-lower
    names=[str(i) for i in range(7)]
    motion_velocity=np.full(7,1.)
    motion_acceleration=np.full(7,10.)
    def fk(self,q):
        return q[:3],Rotation.from_rotvec(q[3:6]).as_matrix(),None,None
    def solve(self,p,r,seed):
        return np.r_[p,Rotation.from_matrix(r).as_rotvec(),0.],0.,0.,0.
    def seeds(self,q,n):
        return [q,self.center]

class DynamicTests(unittest.TestCase):
    def test_bounds_and_speed_policy(self):
        model=SimModel()
        q=np.zeros((3,7)); q[:,0]=[0.,.1,.2]
        self.assertTrue(dynamic_bounds(model,[0.,1.,2.],q,model.motion_velocity,model.motion_acceleration)[0])
        self.assertFalse(dynamic_bounds(model,[0.,.01,.02],q,model.motion_velocity,model.motion_acceleration)[0])
        q[:,0]=[0.,.1,0.]
        self.assertFalse(dynamic_bounds(model,[0.,.1,.2],q,model.motion_velocity*10,model.motion_acceleration*.01)[0])
        self.assertEqual(speed_choices(50,150),(150.,112.5,75.,50.))
        with self.assertRaises(ValueError): speed_choices(30,150)

    def test_sparse_selects_slower_speed(self):
        model=SimModel(); model.motion_velocity=np.full(7,.12)
        planner=DynamicFeasibility(model,np.eye(4),np.eye(4),30.,50.,150.,1.,1.,
            get_backend(),None,lambda p,q,t:(0.,1.),lambda:None,lambda _:None)
        history=[dict(nozzle=np.array([0.,50.,z]),quat=np.array([0.,0.,0.,1.])) for z in [0.,100.,200.]]
        result=planner.select(history)
        self.assertIsNotNone(result)
        self.assertLess(result["speed_mm_s"],150.)
        self.assertGreater(planner.stats["sparse_dynamic_rejected"],0)

    def test_overlay_undoes_motion_and_applies_display_transform(self):
        product=np.eye(4); product[0,3]=.59
        product[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
        actor=np.eye(4); actor[:3,3]=[1.,2.,3.]
        local=np.array([[10.,0.,0.],[10.,0.,5.]])
        t=np.array([1.,2.]); wp=product.copy(); wp[0,3]=0.
        world=local@wp[:3,:3].T/1000.+wp[:3,3]
        world[:,0]+=.03*t
        result=dict(planning_origin_x_m=0.,speed_mm_s=30.,
            proposals=[dict(times_s=t,world_tcp_m=world,sparse_indices=[0],
                dynamic_preview_status="SPLINE_BOUNDS_PASSED")])
        stroke=preview_strokes(result,product,actor,1.)[0]
        np.testing.assert_allclose(stroke["points"],local+actor[:3,3],atol=1e-12)
        np.testing.assert_allclose(stroke["controls"],[local[0]+actor[:3,3]],atol=1e-12)

    def test_full_geometry_and_simulated_joint_schedule(self):
        v=np.array([[0,0,0],[0,0,40],[40,0,40],[40,0,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=45.,overlap_percent=30.)
        motion=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,
            workspace_x_max_m=.5,workspace_x_resolution_mm=10.)
        args=(v,f,np.ones(2,int),np.ones(2,bool),[1],profile,5.,np.eye(4),np.eye(4),motion,150.)
        with self.assertRaisesRegex(RuntimeError,"requires live Robot 1"):
            generate(*args,threading.Event(),dynamic=True)
        result=generate(*args,threading.Event(),dynamic=True,model_loader=SimModel,
            reach=(np.zeros(3),2.,0.),anchor_budget=4,max_candidates=60,
            ik_search_seconds=6.,ik_workers=2,workspace_samples=0)
        self.assertEqual(result["coverage_version"],"DYNAMIC_V1")
        self.assertEqual(result["status"],"TIMED_GEOMETRY_PROPOSAL_ONLY")
        self.assertGreater(result["dynamic_preview"]["sparse_placements_passed"],0)
        self.assertGreater(len(result["proposals"]),0)
        for p in result["proposals"]:
            self.assertEqual(p["dynamic_preview_status"],"SPLINE_BOUNDS_PASSED")
            self.assertEqual(p["ik_status"],"IK_KNOTS_PASSED")
            self.assertGreaterEqual(p["relative_speed_mm_s"],50.)
            self.assertLessEqual(p["relative_speed_mm_s"],150.)
        print("Synthetic schedule:",result["covered_area_mm2"],"/",result["target_area_mm2"],
              "mm²;", len(result["proposals"]),"strokes",result["dynamic_preview"])

if __name__=="__main__": unittest.main()
