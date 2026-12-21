"""Headless regression tests of V6 continuation and exact timing."""
import time
import unittest
import numpy as np
from test_conveyor_assisted import CPU
from core.conveyor_native_model import screen_proposal
from core.conveyor_native_workspace import _insertion_interval, _world, map_workspace
from core.conveyor_native import Stroke


def proposal():
    return dict(world_tcp_m=np.c_[np.arange(6)*.01,np.zeros((6,2))],
                world_quat_xyzw=np.tile([0.,0.,0.,1.],(6,1)))


class V6Tests(unittest.TestCase):
    def test_bidirectional_join_and_discontinuous_rejection(self):
        class Model:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,q):
                # Each branch dead-ends on the opposite side of the path.
                if (q[3]<.05 and p[0]>=.04) or (q[3]>=.05 and p[0]<=.01): return None
                return np.r_[p,q[3],0.,0.,0.],0.,0.,0.
            def fk(self,q): return q[:3],np.eye(3)
        for branch in (.1,.5):
            with self.subTest(branch=branch):
                end=np.r_[.05,0.,0.,branch,0.,0.,0.]
                detail={}
                status,count=screen_proposal(proposal(),Model(),np.eye(4),CPU,lambda:None,
                    time.monotonic()+2.,details=detail,seed_hint={"first":np.zeros(7),"last":end})
                if branch==.1:
                    self.assertEqual((status,count),("IK_KNOTS_PASSED",6))
                    self.assertTrue(detail["bidirectional_joined"])
                    self.assertLessEqual(np.max(np.abs(np.diff(detail["joint_positions_rad"],axis=0))),np.deg2rad(15))
                else:
                    self.assertNotEqual(status,"IK_KNOTS_PASSED")
                    self.assertNotIn("joint_positions_rad",detail)

    def test_gpu_direct_seeds_must_pass_every_cpu_gate(self):
        class Model:
            center=np.zeros(7); lower=-np.ones(7); upper=np.ones(7)
            def solve(self,p,r,q): return None
            def fk(self,q): return q[:3],np.eye(3)
        p=proposal()
        good={i:[np.r_[xyz,np.zeros(4)]] for i,xyz in enumerate(p["world_tcp_m"])}
        detail={}
        self.assertEqual(screen_proposal(p,Model(),np.eye(4),CPU,lambda:None,time.monotonic()+2.,
            details=detail,seed_hint={"gpu_alternatives":good}),("IK_KNOTS_PASSED",6))
        self.assertEqual(detail["gpu_direct_knots"],6)
        good[3][0][4]=5.
        self.assertNotEqual(screen_proposal(p,Model(),np.eye(4),CPU,lambda:None,time.monotonic()+2.,
            seed_hint={"gpu_alternatives":good})[0],"IK_KNOTS_PASSED")

    def test_both_transfer_bounds_and_exact_x(self):
        s=Stroke(1,"A",np.array([[0.,0.,0.],[15.,0.,0.]]),
            np.tile([0.,0.,0.,1.],(2,1)),np.array([0.,.1]),np.array([0]),0.,10.,150.)
        product=np.eye(4); prev=np.array([0.,150.,0.]); following=np.array([100.,100.,0.])
        interval=_insertion_interval(s,0.,prev,4.,following,product,30.,150.)
        self.assertIsNotNone(interval)
        a,b=interval
        self.assertGreater(a,0.); self.assertLess(b,3.9)
        for t in np.linspace(a,b,20):
            self.assertLessEqual(np.linalg.norm(_world(s.local[0],t,product,30.)-prev),150*t+1e-7)
            self.assertLessEqual(np.linalg.norm(_world(s.local[-1],t+s.duration,product,30.)-following),
                                 150*(4.-t-s.duration)+1e-7)
        self.assertIsNone(_insertion_interval(s,0.,prev,.2,following,product,30.,150.))

    def test_unserved_group_continuation_completes_without_false_credit(self):
        s=Stroke(1,"A",np.zeros((10,3)),np.tile([0.,0.,0.,1.],(10,1)),
                 np.linspace(0,.2,10),np.array([0]),0.,0.,150.)
        calls=[]
        def solve(stroke,t,deadline,*,seed_hint=None):
            calls.append(t)
            if len(calls)>=4: return "IK_KNOTS_PASSED",10,{}
            return "UNTESTED_BUDGET",len(calls),{"resume":{"path":np.zeros((len(calls),7))}}
        result,_,stats,rows,union=map_workspace([s],np.ones(1),np.eye(4),30.,150.,0.,2.,5.,
            solve,lambda:None,time.monotonic()+2.,workers=1,max_trials=5)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["attempts"],4)
        self.assertEqual(stats["resumed_passed"],1)
        self.assertTrue(union[0]); self.assertTrue(result)


if __name__=="__main__": unittest.main()
