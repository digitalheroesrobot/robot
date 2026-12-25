"""Partial ATX geometry and complete-subset moving simulation regressions."""
import unittest
import copy
from unittest.mock import patch
import numpy as np
from test_atx_adaptive import request,LinearRobot,exact_ik
from ATX_Adaptive_Planner import schedule_partial,PlanRejected
from core.atx_adaptive_speed import fragment_candidates,prepare_geometry
import test_atx_dense_anchors
from Compute_Backend import ComputeBackend


def partial_request():
    r=request()
    g=r["groups"][0];g["windows"]=[]
    grid=[.405,.45,.5];r["catalogue"]["world_x_m"]=grid
    for i,s in enumerate(r["catalogue"]["stations"]):
        s["index"]=i
        s["solutions"]=[p for p in s["solutions"] if p["pose_index"]!=3]
    for j,p in enumerate(g["strokes"][0]["points"][::5],1):
        p["atx_pose_ids"]=[j]
    r["partial_mode"]=True
    return r


class PartialTests(unittest.TestCase):
    def fragments(self,r):
        return fragment_candidates(r["groups"],r["catalogue"],.03,.3)
    def test_split_at_failed_anchor_no_bridge(self):
        r=partial_request();g=self.fragments(r)
        self.assertEqual(len(g),2)
        self.assertEqual([s["strokes"][0]["covered_pose_ids"] for s in g],[[1,2,3],[5,6,7]])
        self.assertEqual([s["required_pose_indices"] for s in g],[[0,1,2],[4,5,6]])
        self.assertLess(g[0]["strokes"][0]["points"][-1]["nozzle_mm"][1],
                        g[1]["strokes"][0]["points"][0]["nozzle_mm"][1])
        self.assertTrue(all(s["source_group"]==1 for s in g))
    def test_prepare_geometry_uses_partial_windows_only_when_requested(self):
        fixture=test_atx_dense_anchors.DenseAnchorTests();fixture.setUp()
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        args,catalogue=fixture.catalogue(v,f,"contour")
        for station in catalogue["stations"]:
            station["solutions"]=station["solutions"][1:]
        with patch("core.atx_adaptive_speed.generate",fixture.checked_generate):
            with self.assertRaisesRegex(ValueError,"no full-availability"):
                prepare_geometry(catalogue,*args[:4],args[5],args[6],45.,lambda:None,lambda _:None)
            groups=prepare_geometry(catalogue,*args[:4],args[5],args[6],45.,lambda:None,lambda _:None,
                allow_partial=True)
        self.assertEqual(groups[0]["windows"],[])
        candidates=fragment_candidates(groups,catalogue,.03,.3)
        self.assertTrue(candidates)
        self.assertTrue(all(0 not in g["required_pose_indices"] for g in candidates))
    def test_no_common_positive_window_rejects(self):
        r=partial_request()
        for s in r["catalogue"]["stations"][1:]:s["solutions"]=[]
        with self.assertRaisesRegex(ValueError,"No contiguous"):self.fragments(r)
    def test_internal_stroke_is_not_split(self):
        r=partial_request();r["groups"][0]["strokes"][0]["internal"]=True
        with self.assertRaises(ValueError):self.fragments(r)
    def test_partial_live_style_dynamic_and_collision_validation(self):
        r=partial_request();r["groups"]=self.fragments(r)
        model=LinearRobot();limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        checked=[]
        phases,settings=schedule_partial(r,model,limits,np.array([.375,0.,.2,0.,0.,0.,0.]),
            lambda x,q:checked.append(x) or True,backend=ComputeBackend("cpu",log=lambda _:None),
            log=lambda _:None,ik=exact_ik,budget_s=20.)
        covered={i for _,_,item in phases if item for i in item["covered_pose_ids"]}
        self.assertTrue(covered);self.assertNotIn(4,covered);self.assertTrue(covered<={1,2,3,5,6,7})
        self.assertTrue(all(item["group"]==1 for _,_,item in phases if item))
        self.assertIsNone(phases[0][2]);self.assertIsNone(phases[-1][2])
        self.assertGreater(len(checked),50)
        for (t,p,_),(u,q,_) in zip(phases,phases[1:]):
            self.assertAlmostEqual(t+p["duration"],u)
            for d in range(3):
                np.testing.assert_allclose(p["spline"](p["duration"],d),q["spline"](0,d),atol=1e-7)
    def test_all_collisions_block_export(self):
        r=partial_request();r["groups"]=self.fragments(r)
        with self.assertRaises(PlanRejected):
            schedule_partial(r,LinearRobot(),(np.full(7,2.),np.full(7,10.),np.full(7,np.inf)),
                np.array([.375,0.,.2,0.,0.,0.,0.]),lambda *_:False,
                backend=ComputeBackend("cpu",log=lambda _:None),log=lambda _:None,
                ik=exact_ik,budget_s=3.,max_attempts=1)
    def test_retry_subset_never_returns_failed_prefix(self):
        r=partial_request();r["groups"]=self.fragments(r)
        calls=[]
        def fake(request,*a,**kw):
            g=request["groups"];calls.append(len(g))
            if len(g)>1:raise PlanRejected("blocked transfer")
            return [(0.,{"duration":1.},dict(group=1,length_mm=g[0]["strokes"][0]["length_mm"],
                covered_pose_ids=g[0]["strokes"][0]["covered_pose_ids"]))],{}
        with patch("ATX_Adaptive_Planner.schedule",side_effect=fake):
            phases,_=schedule_partial(r,None,None,None,None,budget_s=5.,log=lambda _:None)
        self.assertEqual(calls[0],2);self.assertEqual(len(phases),1)
        self.assertEqual(len(phases[0][2]["covered_pose_ids"]),3)


if __name__=="__main__":unittest.main()
