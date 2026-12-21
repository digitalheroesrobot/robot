"""Synthetic Robot 1 workspace/V4 regressions; no live controller or ROS."""
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import test_conveyor_native
from test_conveyor_assisted import CPU,HAS_VTK
from core.conveyor_native_inverse_map import load_or_build,batch_pose,model_key
from core.conveyor_native_model import screen_proposal
from core.conveyor_native import Stroke
from core.conveyor_native_workspace import map_workspace
from Axial_IK import AxialIK


def robot(length=.1):
    joints=[]
    for i in range(7):
        axis=("0 0 1","0 1 0","1 0 0")[i%3]
        joints.append(f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i+1}"/>'
                      f'<origin xyz="{length} 0 0"/><axis xyz="{axis}"/><limit lower="-2" upper="2"/></joint>')
    return AxialIK("<robot>"+"".join(joints)+"</robot>","l0","l7",[f"j{i}" for i in range(7)])


class WorkspaceV4Tests(unittest.TestCase):
    def test_batched_fk_matches_independent_reference_and_cache(self):
        m=robot()
        q=np.random.default_rng(7).uniform(m.lower,m.upper,(128,7))
        ref=np.array([np.r_[p,r[:,2]] for p,r,*_ in map(m.fk,q)])
        np.testing.assert_allclose(batch_pose(m,q,CPU,lambda:None),ref,atol=1e-12)
        with tempfile.TemporaryDirectory() as td:
            a=load_or_build(m,CPU,lambda:None,lambda _:None,count=2048,cache_dir=td)
            b=load_or_build(m,CPU,lambda:None,lambda _:None,count=2048,cache_dir=td)
            self.assertEqual(a.info["source"],"built")
            self.assertEqual(b.info["source"],"cache")
            np.testing.assert_array_equal(a.q,b.q)
            np.testing.assert_array_equal(a.pose,b.pose)
            self.assertNotEqual(model_key(m,2048),model_key(robot(.2),2048))
            key=model_key(m,2048)
            Path(td,key+".npz").write_bytes(b"bad cache")
            c=load_or_build(m,CPU,lambda:None,lambda _:None,count=2048,cache_dir=td)
            self.assertEqual(c.info["source"],"built")
            seeds=c.seeds(c.pose[:3,:3],c.pose[:3,3:])
            for i,ss in enumerate(seeds):
                np.testing.assert_array_equal(ss[0],c.q[i])
                self.assertTrue(np.all(ss<=m.upper) and np.all(ss>=m.lower))

    def test_exact_moving_x_ranking_and_robot_frame(self):
        from core.conveyor_native_inverse_map import InverseWorkspace
        # Known ideal sample at product time 2s, with a nonidentity robot frame.
        robot_pose=np.eye(4); robot_pose[:3,:3]=Rotation.from_euler("z",30,degrees=True).as_matrix()
        robot_pose[:3,3]=[.1,.2,.3]
        product=np.eye(4); product[:3,3]=[.15,.24,.35]
        inv=np.linalg.inv(robot_pose)
        pos=(product[:3,3]+[.06,0,0])@inv[:3,:3].T+inv[:3,3]
        axis=inv[:3,:3]@[0,0,1.]
        index=InverseWorkspace(np.zeros((2,7)),np.array([np.r_[pos,axis],np.r_[pos+[3,0,0],axis]]),np.ones(7))
        local=np.array([[0.,0,0],[-3.,0,0]])
        q=np.tile([0.,0.,0.,1.],(2,1))
        ranked,score=index.rank_starts(local,q,np.array([0.,.1]),[0.,1.,2.,3.],product,robot_pose,30.)
        self.assertEqual(ranked[0],2.)
        self.assertAlmostEqual(score,0.,places=12)

    def test_ranked_x_promotes_exact_trial_without_false_credit(self):
        s=Stroke(1,"test",np.zeros((2,3)),np.tile([0.,0.,0.,1.],(2,1)),
                 np.array([0.,.1]),np.array([0]),0.,10.,100.)
        calls=[]
        def solve(stroke,t,deadline,*,seed_hint=None):
            calls.append(t)
            return ("IK_KNOTS_PASSED",2,{}) if t==7.23 else ("IK_UNRESOLVED",0,{})
        r,_,stats,_,union=map_workspace([s],np.ones(1),np.eye(4),30.,150.,0.,12.,
            10.,solve,lambda:None,time.monotonic()+3.,rank_starts=lambda *args:([7.23],0.),
            workers=1,max_trials=5)
        self.assertEqual(calls[0],7.23)
        self.assertTrue(union[0])
        self.assertEqual(r[0][1],7.23)
        self.assertEqual(stats["workspace_ranked_candidates"],1)

    def test_map_hints_cannot_bypass_joint_limits(self):
        class Bad:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,q): return np.full(7,2.),0.,0.,0.
            def fk(self,q): raise AssertionError("invalid joint solution must be rejected before FK")
        p=dict(world_tcp_m=np.zeros((2,3)),world_quat_xyzw=np.tile([0,0,0,1.],(2,1)))
        hint={"workspace_knots":{0:[np.ones(7)],1:[np.ones(7)]}}
        self.assertEqual(screen_proposal(p,Bad(),np.eye(4),CPU,lambda:None,time.monotonic()+2.,seed_hint=hint),
                         ("IK_UNRESOLVED",0))

    def test_graph_recovers_early_branch_dead_end(self):
        class BranchModel:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,seed):
                q=seed.copy()
                if p[0]>.09: q[0]=.5
                q[1]=p[0]
                return q,0.,0.,0.
            def fk(self,q):
                return np.array([q[1],0.,0.]),np.eye(3)
        p=dict(world_tcp_m=np.array([[0.,0,0],[.05,0,0],[.1,0,0]]),
               world_quat_xyzw=np.tile([0,0,0,1.],(3,1)))
        a=np.zeros(7); b=a.copy(); b[0]=.5
        hint=dict(first=a,workspace_knots={i:np.array([a,b]) for i in range(3)})
        detail={}
        self.assertEqual(screen_proposal(p,BranchModel(),np.eye(4),CPU,lambda:None,
            time.monotonic()+2.,seed_hint=hint,details=detail),("IK_KNOTS_PASSED",3))
        self.assertTrue(detail.get("workspace_graph_recovered"))
        self.assertTrue(np.allclose(detail["joint_positions_rad"][:,0],.5))
        self.assertLessEqual(np.max(np.abs(np.diff(detail["joint_positions_rad"],axis=0))),math.radians(15))

    @unittest.skipUnless(HAS_VTK,"VTK required")
    def test_full_geometry_uses_workspace_and_diagnostics(self):
        m=robot()
        with tempfile.TemporaryDirectory() as td:
            index=load_or_build(m,CPU,lambda:None,lambda _:None,count=2048,cache_dir=td)
            def screen(p,m,wr,backend,cancel,deadline,*,details,seed_hint):
                # Stub only the model screening result to verify the full
                # geometry pipeline supplies distinct map seed proposals.
                self.assertTrue(seed_hint["workspace_knots"])
                return "IK_KNOTS_PASSED",len(p["times_s"])
            with patch("core.conveyor_native_inverse_map.load_or_build",return_value=index),\
                 patch("core.conveyor_native_model.screen_proposal",side_effect=screen):
                r=test_conveyor_native.NativeTests().case(model_loader=lambda:m,reach=(np.zeros(3),2.,0.),
                    ik_search_seconds=8.,ik_workers=1,workspace_samples=2048)
            self.assertEqual(r["coverage_version"],"V6")
            self.assertEqual(r["inverse_workspace"]["samples"],2048)
            self.assertGreater(r["coverage_repair"]["workspace_map_ranked"],0)
            self.assertGreater(r["ik_search"]["workspace_ranked_candidates"],0)
            self.assertGreater(r["ik_area_mm2"],0.)
            self.assertTrue(all(p["ik_status"]=="IK_KNOTS_PASSED" for p in r["proposals"]))
            self.assertIn("generation_method",r["surface_coverage"][0])


if __name__=="__main__": unittest.main()
