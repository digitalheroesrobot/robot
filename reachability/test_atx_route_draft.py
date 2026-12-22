"""ATX rank-one editable route handoff without executable-motion claims."""
import copy
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.atx_route_draft import rank_group,draft_records,group_speed,SPEED_FIELD
from core.standard_drafts import expand_standard_drafts,has_standard_drafts
from core.confirmed_world_x import confirmed_x
from core.trajectory_x_search import ordered_groups,search
from test_atx_adaptive import request
from test_atx_partial import partial_request


def fixture(partial=False):
    r=partial_request() if partial else request(circle=True)
    c=r["catalogue"];g=r["groups"][0]
    c["world_x_m"]=[s["x_m"] for s in c["stations"]]
    for i,s in enumerate(c["stations"]):s["index"]=i
    for i,p in enumerate(g["strokes"][0]["points"][::5],1):
        p["atx_pose_ids"]=[i]
    if not partial:
        # Close-loop endpoint also corresponds to the first anchor.
        g["strokes"][0]["points"][-1]["atx_pose_ids"]=[1]
    return r


class RankDraftTests(unittest.TestCase):
    def test_circle_speed_and_confirmed_x(self):
        r=fixture();result=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        self.assertEqual(result["start_x_m"],.405)
        self.assertEqual(result["end_x_m"],.5)
        self.assertAlmostEqual(result["window_s"],.095/.03)
        self.assertAlmostEqual(result["speed_mm_s"],result["length_mm"]/result["window_s"])
        self.assertEqual(len(result["covered_pose_ids"]),result["total"])
        rows=draft_records(result,1.,np.eye(4),5.)
        self.assertTrue(has_standard_drafts(rows))
        self.assertLess(len(rows),len(result["strokes"][0]["points"]))
        final=expand_standard_drafts(rows,1.,np.eye(4),5.)
        self.assertEqual(len(final),len(result["strokes"][0]["points"]))
        self.assertFalse(has_standard_drafts(final))
        self.assertEqual(confirmed_x(final,.8),.405)
        self.assertEqual(group_speed(final,50.,300.),result["speed_mm_s"])
        for row in final:
            self.assertEqual(row["_atx_end_x_m"],result["end_x_m"])
            self.assertEqual(row["_atx_window_s"],result["window_s"])
            self.assertEqual(row["_atx_painting_time_s"],result["painting_time_s"])
        self.assertEqual(len(ordered_groups(final)),1)
        # Editing a finished waypoint must not substitute a new speed or X.
        final[2]["nozzle_point_product"]+=np.array([.1,0,0])
        self.assertEqual(group_speed(final,50.,300.),result["speed_mm_s"])

    def test_partial_rank_one_never_bridges_failed_anchor(self):
        r=fixture(True);out=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        self.assertNotIn(4,out["covered_pose_ids"])
        self.assertIn(out["covered_pose_ids"],([1,2,3],[5,6,7]))
        self.assertLess(len(out["covered_pose_ids"]),out["total"])
        self.assertEqual(len(out["strokes"]),1)

    def test_at2_dispatch_at_confirmed_x_and_exact_speed(self):
        r=fixture();out=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        rows=expand_standard_drafts(draft_records(out,1.,np.eye(4),5.),1.,np.eye(4),5.)
        base=np.eye(4);base[0,3]=.8
        calls=[]
        class Scene:
            def __init__(self,*a):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def place(self,t):self.target=t
            def verify(self):pass
        def analyse(*a,**kw):
            calls.append(kw)
            return dict(stopped=False,pass_count=0,painting_plan_error="test rejection")
        report=search(rows,np.eye(4),"mm",".",robot_product_transform=base,
            product_world_x_m=.8,world_x_robot_direction=[1.,0.,0.],
            search_context=dict(vertices_m=np.zeros((3,3)),faces=np.array([[0,1,2]]),
                world_product=base,world_robot=np.eye(4)),
            robot_name="robot1",fixed_x_filter=True,fixed_x_min_paint_speed_mm_s=50.,
            fixed_x_paint_speed_mm_s=300.,confirmed_only=True,analyse=analyse,scene_factory=Scene)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["product_world_x_m"],.405)
        self.assertAlmostEqual(calls[0]["robot_product_transform"][0,3],.405)
        self.assertEqual(calls[0]["fixed_x_paint_speed_mm_s"],out["speed_mm_s"])
        self.assertEqual(calls[0]["fixed_x_min_paint_speed_mm_s"],out["speed_mm_s"])
        self.assertIsNone(report["groups"][0]["selected_x_m"])

    def test_top_common_window_is_sparse_until_finish(self):
        from unittest.mock import patch
        from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        from test_atx_anchor_recovery import fixture as mesh_fixture
        c,mesh=mesh_fixture()
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        signature=context_signature(*mesh,profile,5.,45.)
        selected=select_sampled_groups(c)["groups"][0]
        self.assertEqual(selected["covered_pose_ids"],[1,2,3,4])
        self.assertEqual((selected["start_x_m"],selected["end_x_m"]),(.405,.5))
        sparse=sparse_group_records(selected,1.,np.eye(4),150.,signature)
        self.assertEqual(len(sparse),4)
        self.assertFalse(has_standard_drafts(sparse))
        self.assertNotIn(SPEED_FIELD,sparse[0])
        with patch("core.atx_anchor_recovery.generate",return_value=dict(strokes=[],rejected={})):
            dense=finish_sparse_groups(sparse,*mesh,profile,5.,45.,1.,np.eye(4),.03,50.,300.)
        self.assertGreater(len(dense),len(sparse))
        self.assertEqual(confirmed_x(dense,.8),.405)
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertEqual(set(r["group_id"] for r in dense),{1})
        self.assertGreaterEqual(group_speed(dense,50.,300.),50.)
        self.assertTrue(all("_atx_sparse_control_id" not in r for r in dense))
        self.assertEqual(len(sparse),4)
        self.assertRaises(ValueError,finish_sparse_groups,sparse[1:],*mesh,profile,5.,45.,1.,np.eye(4),.03,50.,300.)

    def test_window_intersection_does_not_mix_different_controls(self):
        from core.atx_route_draft import select_sampled_groups
        from test_atx_anchor_recovery import fixture as mesh_fixture
        c,_=mesh_fixture()
        for s,ids in zip(c["stations"],([0,1,2],[1,2,3],[1,2])):
            s["solutions"]=[dict(pose_index=i) for i in ids]
        selected=select_sampled_groups(c)["groups"][0]
        self.assertEqual(selected["covered_pose_ids"],[2,3])
        self.assertEqual((selected["start_x_m"],selected["end_x_m"]),(.405,.5))
        self.assertEqual(selected["uncovered_pose_ids"],[1,4])

    def test_new_standard_guide_materializes_exact_saved_control_indices(self):
        from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        from core.trajectory_x_pose import standard_controls
        from test_atx_anchor_recovery import fixture as mesh_fixture
        c,mesh=mesh_fixture()
        p=c["poses"][0]
        q=np.asarray(p["quat_xyzw"])
        from scipy.spatial.transform import Rotation
        n=-Rotation.from_quat(q).as_matrix()[:,2]
        points=[dict(nozzle=np.asarray(p["nozzle_mm"])+[i,0,0],
            surface=np.asarray(p["surface_mm"])+[i,0,0],normal=n,quat=q,face=p["face"])
            for i in range(0,21,5)]
        patch=p["surface_id"]
        geometry=dict(strokes=[dict(patch_id=patch,surface_group_id=1,points=points,control_indices=[0,4])])
        poses=standard_controls(geometry,{patch:1})
        c.update(poses=poses,surface_groups={str(patch):1},surface_methods={str(patch):"contour"},
            selected_surface_ids=[patch],reach_bound_counts=[2]*3,_standard_geometry=geometry)
        for s in c["stations"]:
            s.update(checked_ids=[0,1],reach_bound_count=2,solutions=[dict(pose_index=0),dict(pose_index=1)])
        route=select_sampled_groups(c)["groups"][0]
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        sparse=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*mesh,profile,5.,45.))
        from unittest.mock import patch
        with patch("core.standard_waypoints.generate_standard_geometry",
            side_effect=AssertionError("must reuse checked live standard guide")):
            dense=finish_sparse_groups(sparse,*mesh,profile,5.,45.,1.,np.eye(4),.03,50.,300.)
        self.assertEqual(len(dense),len(points))
        np.testing.assert_allclose([r["nozzle_point_product"] for r in dense],[p["nozzle"] for p in points])

    def test_terminal_single_station_uses_minimum_without_extrapolating_atx_passes(self):
        from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups,SINGLE_STATION_FIELD,TIMING_FIELDS
        from core.atx_catalogue import context_signature
        from core.trajectory_x_pose import standard_controls
        from test_atx_anchor_recovery import fixture as mesh_fixture
        c,mesh=mesh_fixture()
        source=c["poses"][0]
        q=np.asarray(source["quat_xyzw"])
        from scipy.spatial.transform import Rotation
        n=-Rotation.from_quat(q).as_matrix()[:,2]
        patch=source["surface_id"]
        points=[dict(nozzle=np.asarray(source["nozzle_mm"])+[i,0,0],
            surface=np.asarray(source["surface_mm"])+[i,0,0],normal=n,quat=q,face=source["face"])
            for i in range(0,21,5)]
        geometry=dict(strokes=[dict(patch_id=patch,surface_group_id=1,points=points,control_indices=[0,4])])
        c.update(poses=standard_controls(geometry,{patch:1}),surface_groups={str(patch):1},
            surface_methods={str(patch):"contour"},selected_surface_ids=[patch],
            reach_bound_counts=[2]*3,_standard_geometry=geometry)
        for s in c["stations"]:
            s.update(checked_ids=[0,1],reach_bound_count=2,solutions=[])
        c["stations"][0]["solutions"]=[dict(pose_index=i) for i in (0,1)]
        route=select_sampled_groups(c)["groups"][0]
        self.assertTrue(route["single_station"])
        self.assertEqual(route["start_x_m"],route["end_x_m"])
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        signature=context_signature(*mesh,profile,5.,45.)
        def finish(route,other=None):
            rows=sparse_group_records(route,1.,np.eye(4),150.,signature)
            return finish_sparse_groups(rows+([other] if other else []),*mesh,profile,5.,45.,
                                        1.,np.eye(4),.03,50.,300.)
        dense=finish(route)
        self.assertTrue(all(r[SINGLE_STATION_FIELD] for r in dense))
        self.assertEqual(group_speed(dense,50.,300.),50.)
        self.assertEqual(confirmed_x(dense,.8),route["start_x_m"])
        np.testing.assert_allclose([dense[0][k] for k in TIMING_FIELDS],
                                  [route["start_x_m"]+.012,.4,.4])
        # Insufficient range: still usable by stationary AT2, not AT4.
        short=finish(dict(route,forward_x_limit_m=route["start_x_m"]+.001))
        self.assertEqual(group_speed(short,50.,300.),50.)
        self.assertTrue(all(not any(k in r for k in TIMING_FIELDS) for r in short))
        # A group saved from a separate ATX scan must also prevent extrapolation.
        from core.confirmed_world_x import FIELD
        other=dict(group_id=2,stroke_id=2,timestamp=0.,t_product_s=0.,
                   **{FIELD:route["start_x_m"]+.001})
        conflicting=finish(route,other)[:-1]
        self.assertTrue(all(not any(k in r for k in TIMING_FIELDS) for r in conflicting))

    def test_single_station_must_follow_other_ranked_group_areas(self):
        from core.atx_route_draft import select_sampled_groups
        from test_atx_anchor_recovery import fixture as mesh_fixture
        c,_=mesh_fixture()
        poses=c["poses"]
        poses[2]["group_id"]=poses[3]["group_id"]=2
        for p in poses[2:]: p["surface_id"]=42
        c["selected_group_ids"]=[1,2]
        c["selected_surface_ids"].append(42)
        c["surface_groups"]["42"]=2
        c["surface_methods"]["42"]="contour"
        def set_passes(passes):
            for station,ids in zip(c["stations"],passes):
                station["solutions"]=[dict(pose_index=i) for i in ids]
            return select_sampled_groups(c)
        earlier=set_passes([[0,1],[2,3],[2,3]])
        self.assertEqual([r["group"] for r in earlier["groups"]],[2])
        self.assertIn("conflicts",earlier["failed_groups"][0]["reason"])
        overlap=set_passes([[2,3],[0,1,2,3],[]])
        self.assertEqual([r["group"] for r in overlap["groups"]],[2])
        self.assertIn("conflicts",overlap["failed_groups"][0]["reason"])
        terminal=set_passes([[2,3],[2,3],[0,1]])
        self.assertEqual([r["group"] for r in terminal["groups"]],[2,1])
        self.assertTrue(terminal["groups"][-1]["single_station"])

    def test_speed_is_not_silently_changed(self):
        rows=[{SPEED_FIELD:160.},{SPEED_FIELD:160.}]
        self.assertEqual(group_speed(rows,50.,300.),160.)
        with self.assertRaises(ValueError):group_speed(rows,50.,150.)
        with self.assertRaises(ValueError):group_speed([rows[0],{}],50.,300.)
        self.assertIsNone(group_speed([{},{}],50.,300.))
        with self.assertRaises(ValueError):group_speed([rows[0],{SPEED_FIELD:170.}],50.,300.)

class PartialBoreDraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from core.standard_waypoints import generate_standard_geometry
        from core.trajectory_x_pose import standard_controls
        n=48; theta=np.arange(n)*2*np.pi/n
        rim=np.column_stack((160*np.cos(theta),160*np.sin(theta),np.zeros(n)))
        v=np.r_[rim,rim+[0,0,100.]]
        f=np.array([(i,(i+1)%n,n+(i+1)%n) for i in range(n)]+
                   [(i,n+(i+1)%n,n+i) for i in range(n)])[:,::-1]
        cls.mesh=(v,f,np.ones(len(f),int),np.ones(len(f),bool))
        cls.profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        cls.geometry,*_=generate_standard_geometry(*cls.mesh,[1],cls.profile,5.,
            cancel=lambda:None,progress_callback=lambda _:None,methods={1:"internal_circular"},
            surface_groups={1:2})
        cls.poses=standard_controls(cls.geometry,{1:2})

    def catalogue(self,passed):
        n=len(self.poses)
        return dict(poses=self.poses,selected_group_ids=[2],selected_surface_ids=[1],
            surface_groups={"1":2},surface_methods={"1":"internal_circular"},
            world_x_m=[.405,.45,.5],reach_bound_counts=[n]*3,_standard_geometry=self.geometry,
            stations=[dict(index=i,checked_ids=list(range(n)),reach_bound_count=n,
                solutions=[dict(pose_index=j) for j in passed]) for i in range(3)])

    def finish(self,route):
        from core.atx_catalogue import context_signature
        from core.atx_route_draft import sparse_group_records,finish_sparse_groups
        sparse=sparse_group_records(route,1.,np.eye(4),150.,
                                    context_signature(*self.mesh,self.profile,5.,45.))
        for r in sparse:r["group_id"]=route["group"]
        return finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,50.,300.)

    def test_partial_bore_is_paintable_on_checked_guide(self):
        from core.atx_route_draft import select_sampled_groups
        route=select_sampled_groups(self.catalogue(range(5,14)))["groups"][0]
        self.assertEqual(route["covered_pose_ids"],list(range(6,15)))
        dense=self.finish(route)
        lo,hi=[p["standard_point_index"] for p in (route["poses"][0],route["poses"][-1])]
        guide=self.geometry["strokes"][0]["points"][lo:hi+1]
        self.assertGreater(len(dense),len(route["poses"]))
        np.testing.assert_allclose([r["nozzle_point_product"] for r in dense],[p["nozzle"] for p in guide])
        self.assertTrue(all(r["spray_on"] and r["surface_point_source"]=="INTERNAL_BORE_SURFACE" for r in dense))
        self.assertEqual(confirmed_x(dense,.8),.405)
        self.assertTrue(all(r["group_id"]==2 for r in dense))
        self.assertLess(len(route["covered_pose_ids"]),route["total"])

    def test_disjoint_runs_rank_only_best_and_report_remaining(self):
        from core.atx_route_draft import select_sampled_groups
        c=self.catalogue([*range(1,4),*range(8,16)])
        c["surface_methods"]={"1":"auto"} # live geometry identifies internal strokes
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],list(range(9,17)))
        self.assertTrue({2,3,4}.issubset(route["uncovered_pose_ids"]))
        self.assertTrue(self.finish(route))

    def test_loaded_auto_bore_splits_disjoint_arcs_without_bridging(self):
        from core.atx_route_draft import select_sampled_groups,finish_sparse_groups,sparse_group_records
        from core.atx_catalogue import context_signature
        from core.confirmed_world_x import BATCH
        from unittest.mock import patch
        c=self.catalogue([*range(1,4),*range(8,16)])
        c.pop("_standard_geometry")
        c["surface_methods"]={"1":"auto"}
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],[2,3,4,*range(9,17)])
        signature=context_signature(*self.mesh,self.profile,5.,45.)
        sparse=sparse_group_records(route,1.,np.eye(4),150.,signature)
        for r in sparse:r["group_id"]=2
        # An unrelated saved group reserves its IDs, even when after this one.
        existing=dict(group_id=3,stroke_id=10,timestamp=0.,t_product_s=0.)
        with patch("core.standard_waypoints.generate_standard_geometry",return_value=(self.geometry,None,None,None)):
            dense=finish_sparse_groups([*sparse,existing],*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,50.,300.)
        self.assertEqual(dense[-1]["group_id"],3)
        self.assertEqual({r["group_id"] for r in dense[:-1]},{2,4})
        for gid,ids in ((2,[2,3,4]),(4,list(range(9,17)))):
            rows=[r for r in dense if r["group_id"]==gid]
            poses=[p for p in route["poses"] if p["pose_id"] in ids]
            lo,hi=[p["standard_point_index"] for p in (poses[0],poses[-1])]
            guide=self.geometry["strokes"][0]["points"][lo:hi+1]
            np.testing.assert_allclose([r["nozzle_point_product"] for r in rows],[p["nozzle"] for p in guide])
            self.assertTrue(all(r["spray_on"] and r[BATCH]==sparse[0][BATCH] for r in rows))
            self.assertEqual(confirmed_x(rows,.8),.405)
            self.assertEqual({r["stroke_id"] for r in rows},{0 if gid==2 else 11})
            length=sum(np.linalg.norm(b["nozzle"]-a["nozzle"]) for a,b in zip(guide,guide[1:]))
            self.assertAlmostEqual(group_speed(rows,50.,300.),max(50.,length/(.095/.03)))
        self.assertTrue(all(a["t_product_s"]<b["t_product_s"] for a,b in zip(dense,dense[1:])))

    def test_new_arc_blocked_entry_rejected(self):
        from core.atx_route_draft import select_sampled_groups
        from unittest.mock import patch
        route=select_sampled_groups(self.catalogue(range(5,14)))["groups"][0]
        with patch("core.fast_paint_coverage.VTKSurface.collides",return_value=True):
            with self.assertRaisesRegex(ValueError,"entry or withdrawal blocked"):
                self.finish(route)

    def test_loaded_indexed_guide_and_legacy_controls_remap(self):
        from core.atx_route_draft import select_sampled_groups
        from unittest.mock import patch
        route=select_sampled_groups(self.catalogue(range(5,14)))["groups"][0]
        route.pop("_standard_strokes")
        with patch("core.standard_waypoints.generate_standard_geometry",return_value=(self.geometry,None,None,None)):
            indexed=self.finish(route)
            old=copy.deepcopy(route)
            for p in old["source_poses"]+old["poses"]:
                p.pop("standard_stroke_index",None);p.pop("standard_point_index",None)
            legacy=self.finish(old)
        np.testing.assert_allclose([r["nozzle_point_product"] for r in indexed],
                                   [r["nozzle_point_product"] for r in legacy])

if __name__=="__main__":unittest.main()
