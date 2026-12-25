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

    def test_gap_connector_is_spray_on_not_a_fake_cad_anchor(self):
        from core.atx_group_connection import ConnectionSearch
        class GapSearch(PlaneSearch):
            gap_witness=ConnectionSearch.gap_witness
            gap_segment=ConnectionSearch.gap_segment
            gap_bridge=ConnectionSearch.gap_bridge
            def __init__(self,collision=False):
                super().__init__(blocked=True);self.stop=lambda:None
                self.surface=SimpleNamespace(
                    closest_point=lambda p: (None,None,50.),
                    collides=lambda p,axis: collision and 15<p[0]<30,
                    visible=lambda origin,targets:np.zeros(len(targets),bool))
            def segment(self,a,b):
                if a.get("side_gap_connector") or b.get("side_gap_connector"):
                    return self.gap_segment(a,b)
                return super().segment(a,b)
        search=GapSearch()
        route=self.run_select("robot3",search)
        self.assertEqual(set(route["covered_pose_ids"]),set(range(1,10)))
        part=route["side_partials"][0]
        gaps=[p for p in part["connected_points"] if p.get("side_gap_connector")]
        self.assertTrue(gaps)
        self.assertTrue(all(p["face"]==-1 and not p["atx_pose_ids"] for p in gaps))
        self.assertAlmostEqual(route["spray_off_time_s"],0.)
        from core.atx_side_fixed_baseline import audit_fixed_baseline
        with self.assertRaises(ValueError):
            audit_fixed_baseline(part,part["connected_points"],GapSearch(collision=True),
                self.f.profile,np.eye(4),.03)
        sig=context_signature(*self.context)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
            dense=finish_sparse_groups(records,*self.context,1.,np.eye(4),.03,20.,350.)
        gap_rows=[r for r in dense if r.get("_atx_side_gap_connector")]
        self.assertEqual(len(gaps),len(gap_rows))
        self.assertTrue(all(r["spray_on"] and r["surface_point_source"]=="SIDE_SPRAY_ON_CONNECTOR"
                            and r["face_index"]==-1 for r in gap_rows))
        self.assertEqual(len({r["group_id"] for r in dense}),1)

    def test_coverage_graph_finds_connected_component_not_only_one_guide(self):
        from core.atx_side_baseline import coverage_graph_route
        poses=self.cat["poses"]
        guides=self.cat["_standard_geometry"]["strokes"]
        tracks=[]
        for si,guide in enumerate(guides):
            items=[(i,p) for i,p in enumerate(poses) if p["standard_stroke_index"]==si]
            xyz=np.asarray([p["nozzle"] for p in guide["points"]])
            tracks.append((si,items,xyz,np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]))
        by_id={p["pose_id"]:p for p in poses}
        indices={p["pose_id"]:i for i,p in enumerate(poses)}
        grid=np.asarray(self.cat["world_x_m"])
        passed={i:set(range(len(poses))) for i in range(len(grid))}
        for blocked,expected in ((False,set(range(1,10))),(True,set(range(4,10)))):
            with self.subTest(blocked=blocked):
                search=PlaneSearch(blocked=blocked)
                route=coverage_graph_route(tracks,guides,by_id,indices,grid,passed,
                    np.zeros(len(grid)-1,bool),0,len(grid)-1,np.eye(4),.03,350.,
                    search,lambda:None,set(by_id),self.f.profile,20.,incumbent=3)
                self.assertIsNotNone(route)
                self.assertEqual(set(route["pose_ids"]),expected)
                self.assertTrue(route["coverage_graph"])
                self.assertAlmostEqual(route["speed_mm_s"],route["length_mm"]/6.)
                self.assertEqual(route["start_x_m"],grid[0])
                self.assertEqual(route["end_x_m"],grid[-1])
                from core.atx_side_fixed_baseline import audit_fixed_baseline
                audit_fixed_baseline(route,route["connected_points"],search,self.f.profile,np.eye(4),.03)

    def test_both_robots_keep_all_anchors_and_dense_points_and_use_exact_time(self):
        for name in ("robot1","robot2","robot3"):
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

    def test_fixed_baseline_real_motion_and_source_coverage_both_robots(self):
        self.cat["world_x_m"]=np.linspace(.5,.55,19).tolist()
        for i,st in enumerate(self.cat["stations"]):st["x_m"]=self.cat["world_x_m"][i]
        self.cat["_side_schedule"]["corridor_mm"]=4.
        for name in ("robot1","robot2","robot3"):
            with self.subTest(robot=name):
                search=PlaneSearch()
                search.surface=SimpleNamespace(visible=lambda origin,targets:np.ones(len(targets),bool))
                route=self.run_select(name,search)
                self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
                self.assertEqual(len(route["side_partials"]),1)
                self.assertTrue(route["side_baseline"]["fixed_baseline"])
                self.assertAlmostEqual(route["spray_off_time_s"],0.)
                part=route["side_partials"][0]
                original=part["fixed_baseline_source_points"]
                actual=part["connected_points"]
                self.assertEqual(len(original),len(actual))
                self.assertGreater(route["side_baseline"]["max_tcp_shift_mm"],1.)
                self.assertLess(route["side_baseline"]["span_mm"],8.)
                from core.atx_side_fixed_baseline import audit_fixed_baseline
                world=audit_fixed_baseline(part,actual,search,self.f.profile,np.eye(4),.03)
                self.assertLessEqual(max(abs(world-1000*route["side_baseline"]["world_x_m"])),4.)
                for raw in self.cat["_standard_geometry"]["strokes"]:
                    for v in raw["points"]:
                        self.assertTrue(any(np.allclose(q["nozzle_mm"],v["nozzle"]) for q in original))
                for ref,point in zip(original,actual):
                    np.testing.assert_allclose(ref["quat_xyzw"],point["quat_xyzw"])
                sig=context_signature(*self.context)
                records=sparse_group_records(route,1.,np.eye(4),150.,sig)
                with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
                    dense=finish_sparse_groups(records,*self.context,1.,np.eye(4),.03,30.,300.)
                self.assertEqual(len(dense),len(original))
                self.assertTrue(all(r["spray_on"] and r["_atx_side_fixed_baseline"] for r in dense))
                self.assertEqual(len({r["group_id"] for r in dense}),1)
                np.testing.assert_allclose([r["nozzle_point_product"] for r in dense],
                                           [p["nozzle_mm"] for p in actual])
                np.testing.assert_allclose([r["_atx_side_original_surface_mm"] for r in dense],
                                           [p["surface_mm"] for p in original])
                duration=(.55-.5)/.03
                self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],duration)
                self.assertAlmostEqual(dense[0]["_atx_target_speed_mm_s"],part["length_mm"]/duration)
                search.surface.visible=lambda origin,targets:np.zeros(len(targets),bool)
                with self.assertRaisesRegex(ValueError,"lost its visible CAD spray coverage"):
                    audit_fixed_baseline(part,actual,search,self.f.profile,np.eye(4),.03)
                with self.assertRaisesRegex(ValueError,"Product orientation changed"):
                    audit_fixed_baseline(part,actual,search,self.f.profile,
                        np.block([[Rotation.from_euler("z",10,degrees=True).as_matrix(),np.zeros((3,1))],
                                  [np.zeros((1,3)),np.ones((1,1))]]),.03)

    def test_projected_clock_is_arc_length_consistent(self):
        from core.atx_side_fixed_baseline import projected_clock
        xyz=np.array([[10.,0.,0.],[20.,0.,20.],[25.,0.,10.],[40.,0.,30.]])
        for alpha in (1.,.95,.5,0.):
            x,f=projected_clock(xyz,50.,alpha)
            shifted=xyz.copy();shifted[:,0]=x+alpha*40.
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(shifted,axis=0),axis=1))]
            np.testing.assert_allclose(f,arc/arc[-1],atol=1e-9)
            if alpha==1.:np.testing.assert_allclose(x+50.*f,0.,atol=1e-9)

    def test_narrow_baseline_without_visible_shift_uses_approved_adaptive_recovery(self):
        self.cat["world_x_m"]=np.linspace(.5,.55,19).tolist()
        for i,st in enumerate(self.cat["stations"]):st["x_m"]=self.cat["world_x_m"][i]
        self.cat["_side_schedule"]["corridor_mm"]=4.
        search=PlaneSearch()
        search.surface=SimpleNamespace(visible=lambda origin,targets:np.zeros(len(targets),bool))
        # Old optimizer blocked Apply here. Recovery must preserve original
        # visible targets rather than accept invalid projected coverage.
        for robot in ("robot1","robot2","robot3"):
            with self.subTest(robot=robot):
                route=self.run_select(robot,search)
                self.assertFalse(route.get("preview_only",False))
                self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
                self.assertEqual(len(route["side_partials"]),1)
                self.assertTrue(route["side_baseline"]["adaptive_baseline"])
                self.assertEqual(route["side_baseline"]["target_corridor_mm"],4.)
                self.assertGreater(route["side_baseline"]["corridor_mm"],4.)
                self.assertLessEqual(route["side_baseline"]["max_deviation_mm"],route["side_baseline"]["corridor_mm"])
                self.assertAlmostEqual(route["spray_off_time_s"],0.)
                part=route["side_partials"][0]
                self.assertAlmostEqual(part["speed_mm_s"],part["length_mm"]/route["available_time_s"])
                rows=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.context))
                with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
                    dense=finish_sparse_groups(rows,*self.context,1.,np.eye(4),.03,20.,350.)
                self.assertEqual(len({r["group_id"] for r in dense}),1)
                self.assertTrue(all(r["spray_on"] for r in dense))
                self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],(.55-.5)/.03)
                self.assertTrue(all(r["_atx_side_corridor_mm"]==route["side_baseline"]["corridor_mm"] for r in dense))

    def test_wider_full_coverage_precedes_any_narrow_partial_search(self):
        from core.atx_side_baseline import baseline_first_route
        self.cat["_side_schedule"]["corridor_mm"]=20.
        calls=[]
        def checked(*args,**kwargs):
            # The final positional parameter is the required anchor set;
            # the old code searched partial candidates at width 20 first.
            ids=args[14]
            width=kwargs["fixed_context"][1]
            calls.append((len(ids),width))
            if width<=20.:
                self.assertEqual(len(ids),9,"narrow subset must not preempt full coverage")
                return None
            return baseline_first_route(*args,**kwargs)
        with patch("core.atx_side_baseline.baseline_first_route",side_effect=checked):
            route=self.run_select("robot3",PlaneSearch())
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertIn((9,500.),calls)
        baseline=route["side_baseline"]
        self.assertGreater(baseline["max_deviation_mm"],20.)
        self.assertLess(baseline["corridor_mm"],500.)
        self.assertAlmostEqual(route["spray_off_time_s"],0.)
        self.assertEqual(len(route["side_partials"]),1)

    def test_adaptive_recovery_never_activates_unsafe_geometry(self):
        self.cat["_side_schedule"]["corridor_mm"]=4.
        search=PlaneSearch()
        search.witness=lambda *args:None
        route=self.run_select("robot3",search,expect_success=False)
        self.assertTrue(route["preview_only"])

    def test_disconnected_face_offers_one_partial_run_without_separate_jobs(self):
        route=self.run_select("robot1",PlaneSearch(blocked=True))
        self.assertEqual(route["baseline_first_status"],"PARTIAL_WINDOW_SINGLE_RUN")
        self.assertEqual(len(route["side_partials"]),1)
        self.assertFalse(route.get("preview_only",False))
        self.assertEqual(set(route["covered_pose_ids"])|set(route["uncovered_reachable_pose_ids"]),set(range(1,10)))
        self.assertTrue(route["uncovered_reachable_pose_ids"])
        self.assertEqual(len(route["source_poses"]),9)
        self.assertAlmostEqual(route["spray_off_time_s"],0.)
        p=route["side_partials"][0]
        self.assertAlmostEqual(p["painting_time_s"],route["available_time_s"])
        self.assertEqual(p["start_x_m"],route["start_x_m"])
        self.assertEqual(p["end_x_m"],route["end_x_m"])
        # The actual Finish operation yields one spray-on group only. The
        # unselected anchors are retained as display-only reference metadata.
        search=PlaneSearch(blocked=True)
        rows=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.context))
        with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
            dense=finish_sparse_groups(rows,*self.context,1.,np.eye(4),.03,20.,350.)
        self.assertEqual(len({r["group_id"] for r in dense}),1)
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertEqual(len(dense[0]["_atx_side_unscheduled_anchors"]),len(route["uncovered_reachable_pose_ids"]))

    def test_endpoint_first_when_old_connectors_fail(self):
        self.cat["world_x_m"]=np.linspace(.5,.55,19).tolist()
        for i,st in enumerate(self.cat["stations"]):st["x_m"]=self.cat["world_x_m"][i]
        self.cat["_side_schedule"]["corridor_mm"]=4.
        search=PlaneSearch()
        search.surface=SimpleNamespace(visible=lambda origin,targets:np.ones(len(targets),bool))
        with patch("core.atx_side_baseline.rounded_connector",return_value=None):
            route=self.run_select("robot2",search)
        part=route["side_partials"][0]
        self.assertTrue(part["endpoint_first"])
        self.assertEqual(set(part["pose_ids"]),set(range(1,10)))
        self.assertAlmostEqual(route["spray_off_time_s"],0.)
        self.assertLessEqual(route["side_baseline"]["max_deviation_mm"],4.)
        self.assertGreater(part["fixed_baseline"]["max_tcp_shift_mm"],1.)
        self.assertTrue(any(q.get("connector_only") for q in part["fixed_baseline_source_points"]))
        sig=context_signature(*self.context)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
            dense=finish_sparse_groups(records,*self.context,1.,np.eye(4),.03,20.,350.)
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],(.55-.5)/.03)

    def test_endpoint_first_rechecks_changed_arrivals_without_forging_ATX(self):
        old=fixture.SideTests();old.setUp()
        self.cat=old.cat
        self.cat["world_x_m"]=np.linspace(.5,.55,19).tolist()
        for i,st in enumerate(self.cat["stations"]):st["x_m"]=self.cat["world_x_m"][i]
        self.cat["_side_schedule"]["corridor_mm"]=4.
        search=PlaneSearch()
        search.surface=SimpleNamespace(visible=lambda origin,targets:np.ones(len(targets),bool))
        with patch("core.atx_side_baseline.rounded_connector",return_value=None):
            route=self.run_select("robot3",search)
        part=route["side_partials"][0]
        self.assertEqual(set(part["pose_ids"]),set(range(1,10)))
        self.assertTrue(part["endpoint_first"])
        self.assertGreater(part["deferred_arrival_count"],0)
        self.assertFalse(part["stationary_start_checked"])
        self.assertEqual(len(part["continuous_anchor_windows"]),9)
        verify_chain(part,part["connected_points"],.03)
        invalid=copy.deepcopy(part)
        invalid["stationary_start_checked"]=True
        with self.assertRaisesRegex(ValueError,"deferred side anchor"):
            verify_chain(invalid,invalid["connected_points"],.03)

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
        for name in ("robot1","robot2","robot3"):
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




class StationaryProjectionRiskTests(unittest.TestCase):
    def test_side_projection_prefers_equivalent_sampled_station(self):
        from core.atx_side_fixed_baseline import anchor_reach_risk
        points=[dict(atx_pose_ids=[1]),dict(atx_pose_ids=[]),dict(atx_pose_ids=[2])]
        brackets={1:[(.9,1.1)],2:[(.94,1.15)]}
        safe=anchor_reach_risk(brackets,points,[.96,.97,.98],[.96,1.,1.07])
        risky=anchor_reach_risk(brackets,points,[.96,.97,.89],[.96,1.,.98])
        self.assertEqual(safe,(0,0,0.))
        self.assertEqual(risky[:2],(1,0))
        self.assertLess(safe,risky)
        edge=anchor_reach_risk(brackets,points,[.96,.97,.941],[.96,1.,1.07])
        self.assertEqual(edge[:2],(0,0))
        self.assertGreater(edge[2],0.)

if __name__=="__main__":unittest.main()
