"""Real CAD cross-face side route regressions, no ROS or robot execution."""
import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.atx_catalogue import context_signature
from core.atx_side_surface import schedule_config,side_part_points
from core.trajectory_x_pose import standard_controls
from test_atx_group_connection import grid,search,point


class CrossFaceTests(unittest.TestCase):
    def fixture(self,excluded=False):
        mesh=grid(excluded=excluded)
        profile=dict(standoff_mm=50.)
        s=search(mesh)
        strokes=[]
        for i,x in enumerate((10,30,90,110),1):
            p=point(s,x,20,i)
            # Every anchor is on a different original guide; two CAD patches.
            q=dict(nozzle=np.asarray(p["nozzle_mm"]),surface=np.asarray(p["surface_mm"]),
                   quat=np.asarray(p["quat_xyzw"]),normal=np.asarray(p["surface_normal"]),
                   face=p["face"],patch_id=p["surface_id"])
            strokes.append(dict(patch_id=p["surface_id"],surface_group_id=1,
                                pattern="contour",points=[q],control_indices=[0]))
        geom=dict(strokes=strokes)
        poses=standard_controls(geom,{1:1,2:1})
        xs=np.linspace(.885,1.05,12).tolist()
        stations=[dict(index=i,x_m=x,checked_ids=list(range(4)),reach_bound_count=4,
                       solutions=[dict(pose_index=j) for j in range(4)]) for i,x in enumerate(xs)]
        product=np.eye(4);product[:3,:3]=Rotation.from_euler("y",-90.,degrees=True).as_matrix()
        c=dict(poses=poses,world_x_m=xs,stations=stations,reach_bound_counts=[4]*len(xs),
               surface_methods={"1":"side_surface","2":"side_surface"},surface_groups={"1":1,"2":1},
               selected_surface_ids=[1,2],selected_group_ids=[1],product_world_transform=product.tolist(),
               _standard_geometry=geom,_side_schedule=schedule_config(
                   {"workspace_conveyor_speed_mm_s":30.},(30.,150.,300.)))
        c["_side_schedule"]["corridor_mm"]=200.
        return c,(*mesh,profile,5.,45.)

    def test_connect_all_anchors_across_faces_and_finish_exact_clock(self):
        c,context=self.fixture()
        old=select_sampled_groups(c)
        self.assertFalse(old["groups"])
        before=copy.deepcopy(c["poses"])
        route=select_sampled_groups(c,selected_windows={1:(0,11)},side_context=context)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],[1,2,3,4])
        self.assertEqual(route["uncovered_reachable_pose_ids"],[])
        self.assertEqual(c["poses"],before)
        self.assertEqual(len(route["side_partials"]),1)
        p=route["side_partials"][0]
        self.assertEqual(p["pose_ids"],[1,2,3,4])
        self.assertAlmostEqual(p["length_mm"],100.)
        self.assertAlmostEqual(p["speed_mm_s"],100./5.5)
        local,indices=side_part_points(p,route["_standard_strokes"],{a["pose_id"]:a for a in c["poses"]})
        np.testing.assert_allclose(np.asarray(local)[indices],[a["nozzle_mm"] for a in c["poses"]])
        actor=np.asarray(c["product_world_transform"])
        rows=sparse_group_records(route,1.,actor,150.,context_signature(*context))
        dense=finish_sparse_groups(rows,*context,1.,actor,.03,30.,300.)
        self.assertEqual({r["surface_id"] for r in dense},{1,2})
        self.assertTrue(all(np.isclose(r["_atx_target_speed_mm_s"],100./5.5) for r in dense))
        self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],5.5)

    def test_unselected_gap_allows_explicit_collision_checked_spray_on_bridge(self):
        c,context=self.fixture(excluded=True)
        result=select_sampled_groups(c,side_context=context)
        self.assertEqual(len(result["groups"]),1)
        self.assertEqual(result["failed_groups"],[])
        route=result["groups"][0]
        self.assertEqual(route["baseline_first_status"],"FULL_WINDOW_SINGLE_RUN")
        self.assertEqual(len(route["side_partials"]),1)
        self.assertEqual(route["uncovered_pose_ids"],[])
        self.assertEqual(len(route["source_poses"]),4)
        self.assertEqual(route["spray_off_time_s"],0.)
        part=route["side_partials"][0]
        self.assertEqual(set(part["pose_ids"]),{1,2,3,4})
        connectors=[p for p in part["connected_points"] if p.get("side_gap_connector")]
        self.assertTrue(connectors)
        self.assertTrue(all(p["face"]==-1 and not p["atx_pose_ids"] for p in connectors))
        actor=np.asarray(c["product_world_transform"])
        rows=sparse_group_records(route,1.,actor,150.,context_signature(*context))
        dense=finish_sparse_groups(rows,*context,1.,actor,.03,30.,300.)
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertEqual(len([r for r in dense if r.get("_atx_side_gap_connector")]),len(connectors))
        self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],5.5)

    def test_sequential_availability_is_checked_at_each_anchor_arrival(self):
        c,context=self.fixture()
        for st in c["stations"]:
            st["solutions"]=[dict(pose_index=j) for j in (range(2) if st["index"]<6 else (2,3))]
        route=select_sampled_groups(c,side_context=context)["groups"][0]
        self.assertEqual(len(route["side_partials"]),1)
        part=route["side_partials"][0]
        self.assertEqual(part["pose_ids"],[1,2,3,4])
        self.assertFalse(part["stationary_start_checked"])
        from core.atx_side_continuous import verify_chain
        verify_chain(part,part["connected_points"],.03)
        for w in part["continuous_anchor_windows"]:
            if w["pose_id"]<=2:self.assertLessEqual(w["bracket_x_m"][1],c["world_x_m"][5])
            else:self.assertGreaterEqual(w["bracket_x_m"][0],c["world_x_m"][6])


if __name__=="__main__":unittest.main()
