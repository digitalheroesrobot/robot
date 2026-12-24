"""Headless side-surface grouping by checked guides and sampled X windows."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.atx_catalogue import context_signature
from core.atx_side_surface import schedule_config
from core.trajectory_x_pose import standard_controls
from core.standard_waypoints import generate
from core.confirmed_world_x import FIELD


class SideTests(unittest.TestCase):
    def setUp(self):
        self.profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        self.v=np.array([[0.,0.,0.],[80.,0.,0.],[80.,0.,100.],[0.,0.,100.]])
        self.f=np.array([[0,1,2],[0,2,3]])
        self.labels=np.ones(2,int);self.allowed=np.ones(2,bool)
        self.mesh=(self.v,self.f,self.labels,self.allowed)
        # Three independent CAD-checked vertical guides with distinct windows.
        strokes=[]
        for x in (10.,35.,60.):
            points=[dict(nozzle=np.array([x,-50.,z]),surface=np.array([x,0.,z]),
                         normal=np.array([0.,-1.,0.]),quat=np.array([-.7071067811865476,0.,0.,.7071067811865476]),face=0,patch_id=1)
                    for z in (10.,20.,30.,40.,50.)]
            strokes.append(dict(patch_id=1,surface_group_id=1,pattern="contour",points=points,control_indices=[0,2,4]))
        geom=dict(strokes=strokes)
        poses=standard_controls(geom,{1:1})
        grid=np.linspace(.5,.68,19).tolist()
        stations=[]
        for i,x in enumerate(grid):
            ids=[j for j in range(9) if (0<=i<=5 and j<3) or (6<=i<=11 and 3<=j<6) or (12<=i<=18 and j>=6)]
            stations.append(dict(index=i,x_m=x,checked_ids=ids,reach_bound_count=len(ids),
                                 solutions=[dict(pose_index=j) for j in ids]))
        self.cat=dict(poses=poses,world_x_m=grid,stations=stations,reach_bound_counts=[s["reach_bound_count"] for s in stations],
            surface_methods={"1":"side_surface"},surface_groups={"1":1},selected_surface_ids=[1],selected_group_ids=[1],
            product_world_transform=np.eye(4).tolist(),_standard_geometry=geom,
            _side_schedule=schedule_config({"workspace_conveyor_speed_mm_s":30.},(30.,150.,300.)))

        self.cat["_side_schedule"]["corridor_mm"]=200.

    def test_robot3_joint_aware_retime_keeps_coverage_and_selected_clock(self):
        original=select_sampled_groups(self.cat,selected_windows={1:(0,18)})["groups"][0]
        self.cat["robot_name"]="robot3"
        for station in self.cat["stations"]:
            for solution in station["solutions"]:
                i=solution["pose_index"]
                solution["joints_rad"]=[(i%3)*(.3 if 3<=i<6 else .02)]+[0.]*6
        updated=select_sampled_groups(self.cat,selected_windows={1:(0,18)})["groups"][0]
        self.assertEqual(updated["covered_pose_ids"],original["covered_pose_ids"])
        self.assertEqual(updated["start_x_m"],original["start_x_m"])
        self.assertEqual(updated["end_x_m"],original["end_x_m"])
        parts=updated["side_partials"]
        self.assertEqual(parts[0]["start_x_m"],updated["start_x_m"])
        self.assertTrue(all("joint_timing_weight" in p for p in parts))
        self.assertGreater(parts[1]["joint_timing_weight"],parts[0]["joint_timing_weight"])
        for i,p in enumerate(parts):
            self.assertAlmostEqual(p["length_mm"],p["speed_mm_s"]*p["painting_time_s"])
            self.assertLessEqual(p["end_x_m"],p["checked_bracket_x_m"][1]+1e-9)
            self.assertGreaterEqual(p["start_x_m"],p["checked_bracket_x_m"][0]-1e-9)
            if i:self.assertGreaterEqual(p["start_x_m"]+1e-9,parts[i-1]["reserved_until_x_m"])

    def test_independent_windows_and_materialization(self):
        result=select_sampled_groups(self.cat)
        self.assertEqual(result["failed_groups"],[])
        route=result["groups"][0]; parts=route["side_partials"]
        self.assertEqual(len(parts),3)
        self.assertEqual(route["uncovered_pose_ids"],[])
        self.assertEqual([p["pose_ids"] for p in parts],[[1,2,3],[6,5,4],[7,8,9]])
        for a,b in zip(parts,parts[1:]):self.assertLess(a["end_x_m"],b["start_x_m"])
        for part in parts:
            self.assertLessEqual(part["painting_time_s"],part["window_s"]+1e-8)
            ids={k-1 for k in part["pose_ids"]}
            for station in self.cat["stations"]:
                if part["start_x_m"]<=station["x_m"]<=part["end_x_m"]:
                    self.assertTrue(ids<={s["pose_index"] for s in station["solutions"]})
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        rows=sparse_group_records(route,1.,np.eye(4),150.,sig)
        with patch("core.atx_group_connection.join_strokes",side_effect=AssertionError("must not join")):
            dense=finish_sparse_groups(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        self.assertEqual(len({r["group_id"] for r in dense}),3)
        self.assertEqual({r["_atx_side_source_group"] for r in dense},{1})
        from core.recorded_painting_areas import recorded_areas
        self.assertEqual(len(recorded_areas(dense)),1)
        self.assertEqual({r["_atx_side_area_start_x_m"] for r in dense},{route["start_x_m"]})
        self.assertEqual({r["_atx_side_area_end_x_m"] for r in dense},{route["end_x_m"]})
        from core.trajectory_x_search import ordered_groups
        from core.confirmed_world_x import confirmed_x
        grouped=ordered_groups(dense)
        self.assertEqual(len(grouped),3)
        for rows in grouped.values():confirmed_x(rows,.5)
        for part,gid in zip(parts,sorted({r["group_id"] for r in dense})):
            group=[r for r in dense if r["group_id"]==gid]
            self.assertAlmostEqual(group[0][FIELD],part["start_x_m"])
            self.assertAlmostEqual(group[0]["_atx_end_x_m"],part["end_x_m"])
            self.assertAlmostEqual(group[0]["_atx_target_speed_mm_s"],part["speed_mm_s"])
            self.assertTrue(all(r["spray_on"] for r in group))

    def test_explicit_optimizer_only_after_atx_report(self):
        import threading
        from core.ui_analysis_preparation import prepare_atx_report,prepare_side_optimization
        context=(*self.mesh,self.profile,5.,45.)
        progress=lambda _:None
        with patch("core.atx_side_surface.select_side_groups",side_effect=AssertionError("premature optimization")):
            catalogue,selection,availability,signature=prepare_atx_report(
                lambda **kw:self.cat,context,progress_callback=progress)
        self.assertIs(catalogue,self.cat)
        self.assertEqual(selection,dict(groups=[],failed_groups=[]))
        self.assertGreater(availability[1]["best_pass_count"],0)
        before=copy.deepcopy(catalogue["stations"])
        selection=prepare_side_optimization(catalogue,availability,{1:(6,11)},
                                            threading.Event(),progress_callback=progress)
        self.assertEqual(selection["groups"][0]["covered_pose_ids"],[4,5,6])
        self.assertEqual(catalogue["stations"],before)
        stopped=threading.Event();stopped.set()
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            prepare_side_optimization(catalogue,availability,{},stopped,progress_callback=progress)

    def test_deferred_mixed_report_keeps_regular_group_selection(self):
        import threading
        from core.ui_analysis_preparation import prepare_atx_report,prepare_side_optimization
        c=copy.deepcopy(self.cat)
        # Independent regular group added to the same catalogue, beyond the
        # last side guide's window. The explicit optimizer may not modify it.
        c["surface_groups"]["2"]=2;c["surface_methods"]["2"]="circular"
        c["selected_surface_ids"].append(2);c["selected_group_ids"].append(2)
        for p in c["poses"][:2]:
            row=copy.deepcopy(p);row.update(group_id=2,surface_id=2,pose_id=len(c["poses"])+1)
            c["poses"].append(row)
        for st in c["stations"][-3:]:
            st["checked_ids"]+=[9,10];st["solutions"] += [dict(pose_index=9),dict(pose_index=10)]
            st["reach_bound_count"]+=2;c["reach_bound_counts"][st["index"]]+=2
        progress=lambda _:None
        _,initial,availability,_=prepare_atx_report(lambda **kw:c,
            (*self.mesh,self.profile,5.,45.),progress_callback=progress)
        self.assertEqual([r["group"] for r in initial["groups"]],[2])
        after=prepare_side_optimization(c,availability,{},threading.Event(),progress_callback=progress)
        regular=[r for r in after["groups"] if r["group"]==2]
        self.assertEqual(regular[0]["covered_pose_ids"],initial["groups"][0]["covered_pose_ids"])
        self.assertEqual(regular[0]["start_x_m"],initial["groups"][0]["start_x_m"])
        self.assertEqual(regular[0]["end_x_m"],initial["groups"][0]["end_x_m"])
        self.assertTrue(any(r.get("side_partials") for r in after["groups"]))
        for r in after["groups"]:
            for part in r.get("side_partials",[]):
                self.assertLessEqual(part["end_x_m"],regular[0]["start_x_m"])

    def test_compact_schedule_recovers_extra_connected_vertical_strokes(self):
        c=copy.deepcopy(self.cat)
        for st in c["stations"]:
            ids=list(range(9)) if st["index"]<=4 else []
            st.update(checked_ids=ids,reach_bound_count=len(ids),solutions=[dict(pose_index=j) for j in ids])
            c["reach_bound_counts"][st["index"]]=len(ids)
        route=select_sampled_groups(c,selected_windows={1:(0,4)})["groups"][0]
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertEqual(route["dense_waypoint_count"],15)
        self.assertEqual(route["uncovered_reachable_pose_ids"],[])
        self.assertEqual(len(route["side_partials"]),3)
        self.assertEqual(route["start_x_m"],c["world_x_m"][0])
        self.assertEqual(route["end_x_m"],c["world_x_m"][4])
        for i,p in enumerate(route["side_partials"]):
            a,b=p["checked_bracket_x_m"]
            self.assertLessEqual(a,p["start_x_m"])
            self.assertLessEqual(p["end_x_m"],b)
            self.assertLessEqual(p["end_x_m"],route["end_x_m"])
            self.assertLessEqual(p["speed_mm_s"],300.)
            self.assertAlmostEqual(p["painting_time_s"],p["length_mm"]/p["speed_mm_s"])
            for st in c["stations"]:
                if a<=st["x_m"]<=b:
                    self.assertTrue({k-1 for k in p["pose_ids"]}<={r["pose_index"] for r in st["solutions"]})
            if i:
                self.assertGreaterEqual(p["start_x_m"]+1e-10,route["side_partials"][i-1]["reserved_until_x_m"])
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        rows=sparse_group_records(route,1.,np.eye(4),150.,sig)
        dense=finish_sparse_groups(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        self.assertEqual(len(dense),15)
        from core.trajectory_x_search import ordered_groups
        for part,rows in zip(route["side_partials"],ordered_groups(dense).values()):
            self.assertAlmostEqual(rows[0][FIELD],part["start_x_m"])
            self.assertAlmostEqual(rows[0]["_atx_end_x_m"],part["end_x_m"])

    def test_baseline_aligns_arrivals_without_moving_local_guides(self):
        from core.atx_side_surface import compensated_guide_points
        c=copy.deepcopy(self.cat)
        for st in c["stations"]:
            ids=list(range(9))
            st.update(checked_ids=ids,reach_bound_count=9,solutions=[dict(pose_index=j) for j in ids])
            c["reach_bound_counts"][st["index"]]=9
        c["_side_schedule"]["corridor_mm"]=20.
        original=copy.deepcopy(c["poses"])
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertEqual(len(route["side_partials"]),3)
        self.assertEqual([p["pose_ids"] for p in route["side_partials"]],[[7,8,9],[6,5,4],[1,2,3]])
        baseline=route["side_baseline"]
        # A strict 40 mm envelope would force unnecessary high-speed
        # painting here. Use the conveyor clock and report the actual width.
        self.assertLessEqual(baseline["span_mm"],2*baseline["corridor_mm"]+1e-6)
        self.assertAlmostEqual(sum(p["painting_time_s"] for p in route["side_partials"]),120./22.5)
        self.assertTrue(all(np.isclose(p["speed_mm_s"],22.5) for p in route["side_partials"]))
        self.assertGreater(baseline["original_span_mm"],90.)
        self.assertEqual(c["poses"],original)
        for part in route["side_partials"]:
            self.assertGreater(part["speed_mm_s"],0.)
            self.assertAlmostEqual(part["speed_mm_s"],part["length_mm"]/part["window_s"])
            self.assertLessEqual(part["speed_mm_s"],300.)
            self.assertGreaterEqual(part["start_x_m"],route["start_x_m"])
            self.assertLessEqual(part["end_x_m"],route["end_x_m"])
            guide=c["_standard_geometry"]["strokes"][part["standard_stroke_index"]]["points"]
            xyz=[p["nozzle"] for p in guide]
            if part["reverse"]:xyz.reverse()
            world=compensated_guide_points(xyz,c["product_world_transform"],part["start_x_m"],.03,part["speed_mm_s"])
            np.testing.assert_allclose(world[:,0].min()/1000.,part["compensated_world_x_m"][0])
            np.testing.assert_allclose(world[:,0].max()/1000.,part["compensated_world_x_m"][1])
            self.assertAlmostEqual(world[-1,0]-world[0,0],30.*part["painting_time_s"])
        rows=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.mesh,self.profile,5.,45.))
        dense=finish_sparse_groups(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        self.assertEqual(len(dense),15)
        for p in route["side_partials"]:
            group=[r for r in dense if abs(r[FIELD]-p["start_x_m"])<1e-9]
            self.assertEqual(len(group),5)
            self.assertAlmostEqual(group[0]["_atx_end_x_m"],p["end_x_m"])

    def test_compensated_preview_uses_world_axis_and_reverse_arc(self):
        from core.atx_side_surface import compensated_guide_points
        from scipy.spatial.transform import Rotation
        matrix=np.eye(4);matrix[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
        matrix[:3,3]=[.9,.2,.1]
        points=np.array([[10.,20.,30.],[10.,20.,70.]])
        world=compensated_guide_points(points,matrix,.785,.03,100.)
        np.testing.assert_allclose(world,[[765.,210.,130.],[777.,210.,170.]],atol=1e-9)
        reverse=compensated_guide_points(points[::-1],matrix,.785,.03,100.)
        np.testing.assert_allclose(reverse,[[765.,210.,170.],[777.,210.,130.]],atol=1e-9)

    def test_same_side_id_multiple_surfaces_one_area_with_distinct_timed_strokes(self):
        from core.atx_side_surface import separate_side_assignments
        from core.recorded_painting_areas import recorded_areas,aggregate_area_metrics,area_member_ids
        from core.confirmed_world_x import BATCH
        c=copy.deepcopy(self.cat)
        c["surface_groups"]={"1":7,"2":7,"3":7}
        c["surface_methods"]={str(i):"side_surface" for i in (1,2,3)}
        c["selected_surface_ids"]=[1,2,3];c["selected_group_ids"]=[7]
        for i,pose in enumerate(c["poses"]):
            pose.update(group_id=7,surface_id=i//3+1)
        for i,stroke in enumerate(c["_standard_geometry"]["strokes"],1):
            stroke.update(patch_id=i,surface_group_id=7)
        result=select_sampled_groups(c)
        self.assertEqual(len(result["groups"]),1)
        route=result["groups"][0]
        self.assertEqual(route["group"],7)
        self.assertEqual(len(route["surface_methods"]),3)
        self.assertEqual(len(route["side_partials"]),3)
        self.assertEqual(separate_side_assignments({1:7,2:7,3:7},{i:"side_surface" for i in (1,2,3)}),
                         {1:7,2:7,3:7})
        # The recorded panel groups independently timed machine-stroke IDs
        # by original source area; repeated source IDs from other batches
        # and normal Circle/Edge/Hole IDs are not accidentally merged.
        rows=[];metrics=[]
        for i,part in enumerate(route["side_partials"],10):
            rows.append(dict(group_id=i,stroke_id=i-1,_atx_side_source_group=7,
                surface_id=i-9,**{BATCH:"batch-A",FIELD:part["start_x_m"],
                "_atx_end_x_m":part["end_x_m"],"_atx_side_area_start_x_m":route["start_x_m"],
                "_atx_side_area_end_x_m":route["end_x_m"]}))
            metrics.append(dict(group_id=i,draw_order=i,duration_s=part["painting_time_s"],
                distance_mm=part["length_mm"],repeat_count=1,atx_speed=part["speed_mm_s"]))
        normal=dict(group_id=7,stroke_id=6,surface_id=4)
        other=dict(rows[0],group_id=20,stroke_id=19,**{BATCH:"batch-B"})
        rows.extend([normal,other])
        metrics.extend([dict(metrics[0],group_id=7),dict(metrics[0],group_id=20)])
        areas=recorded_areas(rows)
        self.assertEqual([a["member_ids"] for a in areas],[[10,11,12],[7],[20]])
        self.assertEqual(area_member_ids(rows,10),{10,11,12})
        self.assertEqual(area_member_ids(rows,7),{7})
        merged=aggregate_area_metrics(rows,metrics)
        self.assertEqual(len(merged),3)
        self.assertEqual(merged[0]["side_source_group"],7)
        self.assertEqual(merged[0]["surface_count"],3)
        self.assertEqual(merged[0]["stroke_count"],3)
        self.assertAlmostEqual(merged[0]["distance_mm"],sum(p["length_mm"] for p in route["side_partials"]))
        self.assertEqual(merged[0]["area_x"],(route["start_x_m"],route["end_x_m"]))
        self.assertEqual(merged[1],metrics[3])

    def test_coverage_first_retains_all_anchors_with_reported_envelope(self):
        c=copy.deepcopy(self.cat)
        c["_side_schedule"]["corridor_mm"]=20.
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],list(range(1,10)))
        self.assertFalse(route["uncovered_reachable_pose_ids"])
        baseline=route["side_baseline"]
        self.assertEqual(baseline["target_corridor_mm"],20.)
        self.assertGreater(baseline["span_mm"],40.)
        for part in route["side_partials"]:
            center=baseline["world_x_m"]
            self.assertLessEqual(max(abs(x-center) for x in part["compensated_world_x_m"]),baseline["corridor_mm"]/1000.+1e-9)

    def test_conveyor_clock_and_unscheduled_pose_retention(self):
        from core.atx_side_surface import unscheduled_anchors,recorded_unscheduled_points
        c=copy.deepcopy(self.cat)
        # One isolated reachable anchor cannot form a checked stroke.
        for st in c["stations"]:
            st["solutions"]=[r for r in st["solutions"] if r["pose_index"] not in (7,8)]
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual([p["pose_id"] for p in unscheduled_anchors(route)],[7])
        self.assertEqual(set(route["covered_pose_ids"])|set(route["uncovered_reachable_pose_ids"]),set(range(1,8)))
        previous=0.
        for part in route["side_partials"]:
            self.assertAlmostEqual(part["start_time_s"],(part["start_x_m"]-route["start_x_m"])/.03)
            self.assertAlmostEqual(part["end_time_s"]-part["start_time_s"],part["length_mm"]/part["speed_mm_s"])
            self.assertAlmostEqual(part["spray_off_gap_before_s"],part["start_time_s"]-previous)
            self.assertGreaterEqual(part["start_time_s"],previous)
            previous=part["end_time_s"]
        self.assertAlmostEqual(route["spray_off_time_s"]+sum(p["painting_time_s"] for p in route["side_partials"]),route["available_time_s"])
        sparse=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.mesh,self.profile,5.,45.))
        dense=finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        self.assertEqual(len(recorded_unscheduled_points(dense,np.eye(4),1.)),1)
        np.testing.assert_allclose(recorded_unscheduled_points(dense,np.eye(4),1.)[0],c["poses"][6]["nozzle_mm"])
        from core.trajectory_x_search import ordered_groups
        for part,rows in zip(route["side_partials"],ordered_groups(dense).values()):
            self.assertAlmostEqual(rows[0]["_atx_side_start_time_s"],part["start_time_s"])
            self.assertAlmostEqual(rows[-1]["t_product_s"]-rows[0]["t_product_s"],part["painting_time_s"])

    def test_no_schedule_retains_preview_of_all_reachable_anchors(self):
        c=copy.deepcopy(self.cat)
        c["stations"]=[s for s in c["stations"] if s["index"]%2==0]
        result=select_sampled_groups(c)
        self.assertFalse(result["groups"])
        preview=result["failed_groups"][0]["preview_route"]
        self.assertTrue(preview["preview_only"])
        self.assertEqual(set(preview["uncovered_reachable_pose_ids"]),set(range(1,10)))

    def test_vertical_direction_rejects_horizontal_diagonal_and_reversal(self):
        from core.atx_side_surface import vertical_guide_ok
        self.assertTrue(vertical_guide_ok([[0,0,0],[2,0,10],[4,1,20]]))
        for path in ([[0,0,0],[10,0,0]],[[0,0,0],[10,0,10]],
                     [[0,0,0],[0,0,10],[0,0,5]]):
            self.assertFalse(vertical_guide_ok(path))

    def test_main_preview_does_not_mutate_rows(self):
        from core.atx_side_surface import compensated_record_strokes
        c=copy.deepcopy(self.cat);c["_side_schedule"]["corridor_mm"]=20.
        route=select_sampled_groups(c)["groups"][0]
        rows=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*self.mesh,self.profile,5.,45.))
        dense=finish_sparse_groups(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        local=np.array([r["nozzle_point_product"] for r in dense])
        product=np.eye(4);product[0,3]=route["start_x_m"]
        preview=compensated_record_strokes(dense,product,np.eye(4),1.,.03)
        self.assertEqual(len(preview),len(route["side_partials"]))
        np.testing.assert_array_equal(local,[r["nozzle_point_product"] for r in dense])
        span=np.ptp(np.vstack([p["world_points_mm"] for p in preview])[:,0])
        self.assertAlmostEqual(span,route["side_baseline"]["span_mm"])
        virtual=compensated_record_strokes(dense,product,np.eye(4),1.,.03,virtual=True)
        centers=[np.mean([s["display_world_points_mm"][:,0].min(),s["display_world_points_mm"][:,0].max()]) for s in virtual]
        np.testing.assert_allclose(centers,route["side_baseline"]["world_x_m"]*1000.)
        for a,b in zip(preview,virtual):
            np.testing.assert_allclose(a["world_points_mm"],b["world_points_mm"])

    def test_automatic_mixed_group_separation(self):
        from core.atx_side_surface import separate_side_assignments
        original={1:1,2:1,3:1,4:2,5:2,6:3,7:3,8:4}
        methods={1:"circular",2:"side_surface",3:"side_surface",4:"contour",
                 5:"side_surface",6:"side_surface",7:"side_surface",8:"internal_circular"}
        assigned=separate_side_assignments(original,methods)
        self.assertEqual(assigned,{1:1,2:5,3:5,4:2,5:6,6:3,7:3,8:4})
        self.assertEqual(original[2],1)
        self.assertEqual(separate_side_assignments(assigned,methods),assigned)
        self.assertEqual(separate_side_assignments({1:2147483647,2:2147483647},
            {1:"circular",2:"side_surface"}),{1:2147483647,2:1})

    def test_scan_separates_before_generating_cad_controls(self):
        import threading
        from core.trajectory_x_pose import generate_and_scan
        class GenerationReached(Exception): pass
        messages=[]
        with patch("core.trajectory_x_pose.generate_sparse_controls",side_effect=GenerationReached) as generate:
            with self.assertRaises(GenerationReached):
                generate_and_scan(*self.mesh,[1,2],self.profile,5.,np.eye(4),np.eye(4),
                    {"workspace_conveyor_speed_mm_s":30.},threading.Event(),directory="unused",
                    surface_groups={1:1,2:1},methods={1:"contour",2:"side_surface"},
                    tilt_deg=45.,progress_callback=messages.append,side_speed_bounds=(30.,150.,300.))
        self.assertEqual(generate.call_args.kwargs["surface_groups"],{1:1,2:2})
        self.assertTrue(any("automatically reassigned" in s for s in messages))

    def test_selected_window_restricts_and_unknown_breaks(self):
        route=select_sampled_groups(self.cat,selected_windows={1:(6,11)})["groups"][0]
        self.assertEqual(route["covered_pose_ids"],[4,5,6])
        self.assertEqual(len(route["side_partials"]),1)
        part=route["side_partials"][0]
        self.assertAlmostEqual(part["speed_mm_s"],part["length_mm"]/route["available_time_s"])
        c=copy.deepcopy(self.cat)
        c["stations"]=[s for s in c["stations"] if s["index"]%2==0]
        self.assertFalse(select_sampled_groups(c)["groups"])

    def test_selected_area_first_spray_is_exact_or_unavailable(self):
        c=copy.deepcopy(self.cat)
        route=select_sampled_groups(c,selected_windows={1:(6,11)})["groups"][0]
        self.assertTrue(route["explicit_window"])
        self.assertAlmostEqual(route["side_partials"][0]["start_x_m"],c["world_x_m"][6])
        # No checked stroke at the chosen initial station: do not silently
        # move the first stroke to a later optimized X.
        c["stations"][6]["solutions"]=[]
        result=select_sampled_groups(c,selected_windows={1:(6,11)})
        self.assertFalse(result["groups"])
        self.assertIn("First stroke must start",result["failed_groups"][0]["reason"])

    def test_existing_automatic_and_contour_not_changed(self):
        for method in ("auto","contour","circular","internal_circular"):
            c=copy.deepcopy(self.cat);c["surface_methods"]={"1":method}
            with patch("core.atx_side_surface.select_side_groups",side_effect=AssertionError("legacy method changed")):
                result=select_sampled_groups(c)
            self.assertTrue(result["groups"])
            self.assertNotIn("side_partials",result["groups"][0])

    def test_split_track_keeps_boundary_anchor_but_never_repeats_an_edge(self):
        c=copy.deepcopy(self.cat)
        # First track edge 1->2 then edge 2->3, separated by an unknown band.
        for st in c["stations"]:
            i=st["index"]
            ids=[0,1] if i<=2 else [1,2] if 4<=i<=6 else []
            st.update(checked_ids=ids,reach_bound_count=len(ids),solutions=[dict(pose_index=j) for j in ids])
            c["reach_bound_counts"][i]=len(ids)
        r=select_sampled_groups(c)["groups"][0]
        self.assertEqual(r["covered_pose_ids"],[1,2,3])
        self.assertEqual(r["side_partials"][0]["pose_ids"],[1,2])
        self.assertEqual(r["side_partials"][1]["pose_ids"],[3,2])
        self.assertGreater(r["uncovered_guide_edges"],0)  # other tracks remain unplanned

    def test_reload_rebuilds_private_guides_and_current_speed_policy(self):
        import json,tempfile,threading
        from pathlib import Path
        from core.atx_catalogue import load_catalogue,JOINT_NAMES
        c=copy.deepcopy(self.cat)
        geometry=c.pop("_standard_geometry");c["_standard_geometry"]={"untrusted":True}
        c["_side_schedule"]={"untrusted":True}
        c.update(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            robot_world_transform=np.eye(4).tolist(),complete=True,elapsed_s=2.,
            reuse_context=context_signature(*self.mesh,self.profile,5.,45.))
        for st in c["stations"]:
            st["unresolved_ids"]=[]
            for sol in st["solutions"]:sol.update(joints_rad=[0.]*7,tcp_robot_m=[0.]*3,quaternion_robot_xyzw=[0.,0.,0.,1.])
        def regenerate(*args,**kwargs):
            kwargs["geometry_callback"](geometry)
            return copy.deepcopy(self.cat["poses"]),{}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"side.json";path.write_text(json.dumps(c))
            with patch("core.trajectory_x_pose.generate_sparse_controls",side_effect=regenerate):
                loaded=load_catalogue(path,*self.mesh,self.profile,5.,np.eye(4),np.eye(4),
                    dict(workspace_x_min_m=.5,workspace_x_max_m=.68,workspace_x_resolution_mm=10.,
                        workspace_conveyor_speed_mm_s=30.),threading.Event(),tilt_deg=45.,
                    progress_callback=lambda _:None,side_speed_bounds=(30.,100.,250.))
        self.assertEqual(loaded["_side_schedule"]["preferred"],100.)
        from core.ui_analysis_preparation import prepare_atx_report,prepare_side_optimization
        _,initial,availability,_=prepare_atx_report(lambda **kw:loaded,
            (*self.mesh,self.profile,5.,45.),progress_callback=lambda _:None)
        self.assertEqual(initial["groups"],[])
        optimized=prepare_side_optimization(loaded,availability,{},threading.Event(),progress_callback=lambda _:None)
        self.assertEqual(optimized["groups"][0]["covered_pose_ids"],list(range(1,10)))
        self.assertFalse(optimized["groups"][0]["uncovered_reachable_pose_ids"])

    def test_vertical_generation_uses_world_axis(self):
        class Clear:
            def visible(self,origin,targets):return [True]*len(targets)
            def collides(self,*_):return False
            def closest_point(self,point):return point,0,50.
        class Gap:
            def too_close(self,*_):return False
        g=generate(*self.mesh,[1],self.profile,5.,methods={1:"side_surface"},
                   surface=Clear(),clearance=Gap(),side_vertical=[0,0,1])
        self.assertGreater(len(g["strokes"]),1)
        for stroke in g["strokes"]:
            p=np.array([p["surface"] for p in stroke["points"]])
            self.assertLess(np.ptp(p[:,0]),1e-6)
            self.assertGreater(np.ptp(p[:,2]),90.)

if __name__=="__main__":unittest.main()
