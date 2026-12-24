"""Headless checks for side-only CAD-checked continuous serpentine routes."""
import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import test_atx_side_surface as fixture
from core.atx_route_draft import select_sampled_groups, sparse_group_records, finish_sparse_groups
from core.atx_catalogue import context_signature
from core.atx_side_continuous import checked_chain_timing, verify_chain, connect_side_runs
from core.confirmed_world_x import FIELD


class PlaneSearch:
    """A bounded planar CAD witness, no claim of live robot validity."""
    spacing=5.
    minimum=50.
    cos=.9
    ok=np.array([True,True])
    normal=np.array([[0.,-1.,0.],[0.,-1.,0.]])
    labels=np.array([1,1])
    clearance=SimpleNamespace(too_close=lambda *args:False)

    def __init__(self,*args,blocked=False,**kw):
        self.blocked=blocked

    def witness(self,p,q):
        p=np.asarray(p,float);q=np.asarray(q,float)
        if (not 0<=p[0]<=80 or not 0<=p[2]<=100
                or abs(p[1]+50.)>1e-6 or (self.blocked and 15<p[0]<30)
                or np.linalg.norm(Rotation.from_quat(q).as_matrix()[:,2]-[0.,1.,0.])>1e-6):return None
        return dict(nozzle_mm=p.tolist(),surface_mm=[p[0],0.,p[2]],quat_xyzw=q.tolist(),
                    face=0,surface_id=1,surface_normal=[0.,-1.,0.])

    def segment(self,a,b):
        p,q=np.asarray(a["nozzle_mm"]),np.asarray(b["nozzle_mm"])
        n=max(1,int(np.ceil(np.linalg.norm(q-p))))
        t=np.linspace(0,1,n+1)
        rotations=Slerp([0,1],Rotation.from_quat([a["quat_xyzw"],b["quat_xyzw"]]))(t).as_quat()
        if any(self.witness(x,r) is None for x,r in zip(p+(q-p)*t[:,None],rotations)):return None
        return []

    def connect(self,a,b):
        return self.segment(a,b)


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.f=fixture.SideTests()
        self.f.setUp()
        self.cat=self.f.cat
        for st in self.cat["stations"]:
            st["solutions"]=[dict(pose_index=j,joints_rad=[0.]*7) for j in range(9)]
            st["checked_ids"]=list(range(9));st["reach_bound_count"]=9
        self.cat["reach_bound_counts"]=[9]*len(self.cat["stations"])
        self.context=(*self.f.mesh,self.f.profile,5.,45.)

    def run_select(self,robot,search,*,expect_success=True):
        cat=copy.deepcopy(self.cat);cat["robot_name"]=robot
        with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
            result=select_sampled_groups(cat,selected_windows={1:(0,18)},side_context=self.context)
        if expect_success:
            self.assertEqual(result["failed_groups"],[])
            return result["groups"][0]
        self.assertEqual(result["groups"],[])
        self.assertEqual(len(result["failed_groups"]),1)
        return result["failed_groups"][0]["preview_route"]

    def test_both_robots_keep_all_anchors_and_dense_points_and_use_exact_time(self):
        for name in ("robot1","robot3"):
            with self.subTest(robot=name):
                route=self.run_select(name,PlaneSearch())
                self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
                self.assertEqual(len(route["side_partials"]),1)
                self.assertEqual(route["continuous_connection_count"],2)
                self.assertEqual(route["baseline_first_status"],"FULL_WINDOW_SINGLE_RUN")
                self.assertTrue(route["side_partials"][0]["baseline_first"])
                self.assertLess(route["side_baseline"]["span_mm"],route["side_baseline"]["original_span_mm"])
                self.assertEqual(set(route["side_partials"][0]["pose_ids"][:3]),{7,8,9})
                p=route["side_partials"][0]
                self.assertEqual(p["start_x_m"],route["start_x_m"])
                self.assertAlmostEqual(p["end_x_m"],route["end_x_m"])
                self.assertAlmostEqual(route["spray_off_time_s"],0.)
                self.assertGreater(p["length_mm"],120.)
                self.assertAlmostEqual(p["speed_mm_s"],p["length_mm"]/route["available_time_s"])
                actual=np.asarray([v["nozzle_mm"] for v in p["connected_points"]])
                for raw in self.cat["_standard_geometry"]["strokes"]:
                    for v in raw["points"]:
                        self.assertTrue(np.any(np.linalg.norm(actual-v["nozzle"],axis=1)<1e-8))
                # Exercise the real Finish path and exact group speed metadata.
                sig=context_signature(*self.f.mesh,self.f.profile,5.,45.)
                records=sparse_group_records(route,1.,np.eye(4),150.,sig)
                with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()):
                    dense=finish_sparse_groups(records,*self.f.mesh,self.f.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
                self.assertEqual(len({r["group_id"] for r in dense}),1)
                self.assertTrue(all(r["spray_on"] and r.get("_atx_side_continuous")
                                    and r.get("_atx_side_baseline_first") for r in dense))
                length=np.linalg.norm(np.diff([r["nozzle_point_product"] for r in dense],axis=0),axis=1).sum()
                self.assertAlmostEqual(length,p["length_mm"])
                self.assertAlmostEqual(dense[0]["_atx_target_speed_mm_s"],length/route["available_time_s"])
                self.assertEqual(dense[0][FIELD],route["start_x_m"])

    def test_disconnected_face_keeps_anchors_in_preview_not_separate_jobs(self):
        route=self.run_select("robot1",PlaneSearch(blocked=True),expect_success=False)
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertGreaterEqual(len(route["side_partials"]),2)
        self.assertEqual(route["baseline_first_status"],"CONTINUOUS_ROUTE_UNRESOLVED")
        self.assertTrue(route["preview_only"])
        self.assertTrue(route["_standard_strokes"])
        from core.atx_side_surface import side_part_points
        for part in route["side_partials"]:
            self.assertTrue(side_part_points(part,route["_standard_strokes"],
                {p["pose_id"]:p for p in route["poses"]})[0])
        with self.assertRaisesRegex(ValueError,"preview-only"):
            sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.context))
        self.assertGreater(route["spray_off_time_s"],0.)
        for a,b in zip(route["side_partials"],route["side_partials"][1:]):
            self.assertLess(a["end_x_m"],b["start_x_m"])

    def test_staggered_sampled_x_brackets_are_not_forged(self):
        old=fixture.SideTests();old.setUp()
        self.cat=old.cat
        route=self.run_select("robot3",PlaneSearch())
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertEqual(len(route["side_partials"]),1)
        self.assertEqual(route["continuous_connection_count"],2)
        p=route["side_partials"][0]
        self.assertFalse(p["stationary_start_checked"])
        self.assertAlmostEqual(route["spray_off_time_s"],0.)
        self.assertEqual(len(p["continuous_anchor_windows"]),9)
        verify_chain(p,p["connected_points"],.03)
        invalid=copy.deepcopy(p)
        invalid["continuous_anchor_windows"][0]["bracket_x_m"]=[.6,.68]
        with self.assertRaisesRegex(ValueError,"arrival window"):
            verify_chain(invalid,invalid["connected_points"],.03)
        invalid=copy.deepcopy(p)
        invalid["continuous_anchor_windows"].pop()
        with self.assertRaisesRegex(ValueError,"Incomplete continuous side anchor timing"):
            verify_chain(invalid,invalid["connected_points"],.03)

    def test_surface_detour_is_smoothed_and_rechecked(self):
        from core.atx_side_continuous import rounded_connector
        class DetourSearch(PlaneSearch):
            def witness(self,p,q):
                if 25<p[0]<45 and p[2]<82:return None
                return super().witness(p,q)
            def connect(self,a,b):
                q=a["quat_xyzw"]
                return [self.witness([x,-50.,z],q) for x,z in
                        [(10,70),(13,84),(24,92),(35,94),(46,92),(57,84),(60,70)]]
        search=DetourSearch()
        q=self.cat["poses"][0]["quat_xyzw"]
        left=[search.witness([10,-50.,z],q) for z in (30,50)]
        right=[search.witness([60,-50.,z],q) for z in (50,30)]
        points=rounded_connector(left,right,search,lambda:None)
        self.assertIsNotNone(points)
        self.assertTrue(all(search.witness(p["nozzle_mm"],p["quat_xyzw"]) is not None for p in points))
        self.assertGreater(max(p["nozzle_mm"][2] for p in points),82.)

    def test_three_second_area_uses_full_window_without_transfers(self):
        self.cat["world_x_m"]=np.linspace(.960,1.050,19).tolist()
        for i,st in enumerate(self.cat["stations"]):st["x_m"]=self.cat["world_x_m"][i]
        for name in ("robot1","robot3"):
            with self.subTest(robot=name):
                route=self.run_select(name,PlaneSearch())
                self.assertEqual(route["baseline_first_status"],"FULL_WINDOW_SINGLE_RUN")
                self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
                self.assertAlmostEqual(route["available_time_s"],3.)
                p=route["side_partials"][0]
                self.assertAlmostEqual(p["speed_mm_s"],p["length_mm"]/3.)
                self.assertAlmostEqual(p["painting_time_s"],3.)
                self.assertAlmostEqual(route["spray_off_time_s"],0.)

    def test_baseline_trace_audits_selected_geometry_and_arrival_clock(self):
        from core.atx_side_baseline import audit_baseline_trace
        route=self.run_select("robot3",PlaneSearch())
        p=route["side_partials"][0]
        pts=p["connected_points"]
        rows=[dict(nozzle_point_product=q["nozzle_mm"],quaternion_product_xyzw=q["quat_xyzw"],
                   _atx_side_baseline_first=True,_atx_window_s=p["window_s"]) for q in pts]
        xyz=np.asarray([q["nozzle_mm"] for q in pts])
        axis=Rotation.from_quat([q["quat_xyzw"] for q in pts]).as_matrix()[:,:,2]
        audit_baseline_trace(rows,xyz,axis,1.)
        bad=xyz.copy();bad[1,2]+=.03
        with self.assertRaisesRegex(ValueError,"TCP or spray axis"):
            audit_baseline_trace(rows,bad,axis,1.)
        bad=xyz.copy();bad[1,2]+=.005
        # An interior point moving along the same straight line leaves total
        # length unchanged but changes its exact conveyor arrival.
        with self.assertRaisesRegex(ValueError,"arrival times"):
            audit_baseline_trace(rows,bad,axis,1.)

    def test_speed_ceiling_and_bracket_checks(self):
        points=[dict(nozzle_mm=[0,0,z]) for z in (0,10,20,30)]
        spans=[dict(indices=[0,1],bracket_x_m=[.9,.91]),
               dict(indices=[2,3],bracket_x_m=[.92,.93])]
        timing=checked_chain_timing(points,spans,.9,.93,.03,350.)
        self.assertIsNotNone(timing)
        verify_chain(dict(timing,continuous_subpaths=spans),points,.03)
        self.assertIsNone(checked_chain_timing(points,spans,.9,.93,.03,25.))
        with self.assertRaises(ValueError):
            verify_chain(dict(timing,continuous_subpaths=spans,speed_mm_s=timing["speed_mm_s"]*2),points,.03)


if __name__=="__main__":unittest.main()
