"""Manual ATX reuses saved controls without automatic generation."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from core.trajectory_x_pose import manual_controls,manual_group_records
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups,hole_plane_path
from core.atx_catalogue import context_signature
from test_atx_anchor_recovery import fixture

class ManualTests(unittest.TestCase):
    def setUp(self):
        self.catalogue,self.mesh=fixture()
        self.profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        self.rows=[dict(group_id=1,face_index=p["face"],
            nozzle_point_product=p["nozzle_mm"],surface_point_product=p["surface_mm"],
            quaternion_product_xyzw=p["quat_xyzw"],_is_control_point=True)
            for p in self.catalogue["poses"]]
    def controls(self,rows):
        return manual_controls(rows,1.,*self.mesh,self.profile,5.,45.,lambda:None)
    def test_group_save_raw_controls_before_finish(self):
        raw=[dict(cell_id=r["face_index"],local=r) for r in self.rows]
        raw.insert(1,dict(_stroke_break=True))
        def local(p):
            r=p["local"]
            return dict(nozzle_point=r["nozzle_point_product"],surface_point=r["surface_point_product"],
                        quaternion_xyzw=r["quaternion_product_xyzw"])
        records=manual_group_records(raw,1,local)
        self.assertEqual(len(records),len(self.rows))
        self.assertEqual(self.controls(records),self.controls(self.rows))
        self.assertTrue(raw[1]["_stroke_break"])
    def test_exact_controls_preserved_and_no_auto_generation(self):
        dense=dict(self.rows[0],_is_control_point=False,nozzle_point_product=[999.,999.,999.])
        poses=self.controls([self.rows[0],dense,*self.rows[1:]])
        self.assertEqual(len(poses),4)
        for actual,original in zip(poses,self.catalogue["poses"]):
            self.assertEqual(actual["nozzle_mm"],original["nozzle_mm"])
            self.assertEqual(actual["quat_xyzw"],original["quat_xyzw"])
        c=dict(self.catalogue,manual_controls=True,poses=poses,
               surface_methods={str(p["surface_id"]):"auto" for p in poses})
        route=select_sampled_groups(c)["groups"][0]
        self.assertTrue(route["manual_controls"])
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        with patch("core.standard_waypoints.generate_standard_geometry",side_effect=AssertionError("manual must not generate")):
            out=finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        length=np.linalg.norm(np.diff([r["nozzle_point_product"] for r in out],axis=0),axis=1).sum()
        self.assertTrue(all(np.isclose(r["_atx_target_speed_mm_s"],length/r["_atx_window_s"]) for r in out))
        self.assertGreater(len(out),len(poses))
        # Method provenance survives all guide expansion and all source rows.
        self.assertTrue(all(r.get("_atx_curvature_surface") is True for r in out))
        for p in poses:
            self.assertTrue(any(np.allclose(r["nozzle_point_product"],p["nozzle_mm"]) for r in out))
    def test_explicit_external_window_uses_dense_length_and_not_default(self):
        from core.atx_route_draft import group_speed_bounds
        from core.confirmed_world_x import FIELD
        c=dict(self.catalogue,manual_controls=True,poses=self.controls(self.rows),
               selected_x_windows={"1":[1,2]})
        chosen=select_sampled_groups(c)["groups"][0]
        self.assertTrue(chosen["explicit_window"])
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        sparse=sparse_group_records(chosen,1.,np.eye(4),150.,sig)
        dense=finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.,preferred_speed=150.)
        length=np.linalg.norm(np.diff([r["nozzle_point_product"] for r in dense],axis=0),axis=1).sum()
        window=(.5-.45)/.03
        expected=max(30.,length/window)
        self.assertLess(expected,150.)
        for r in dense:
            self.assertAlmostEqual(r[FIELD],.45)
            self.assertAlmostEqual(r["_atx_end_x_m"],.5)
            self.assertAlmostEqual(r["_atx_target_speed_mm_s"],expected)
        np.testing.assert_allclose(group_speed_bounds(dense,30.,300.,start_x=.45,conveyor_mm_s=30.,source_mm_factor=1.),[expected,expected])
        with self.assertRaises(ValueError):
            group_speed_bounds(dense,30.,300.,start_x=.405,conveyor_mm_s=30.,source_mm_factor=1.)
        recommended=select_sampled_groups(c,selected_windows={})["groups"][0]
        self.assertFalse(recommended["explicit_window"])

    def test_tilted_mouse_pick_is_recast_on_same_patch(self):
        from scipy.spatial.transform import Rotation
        rows=copy.deepcopy(self.rows)
        for row in rows:
            row["quaternion_product_xyzw"]=(Rotation.from_euler("y",-10,degrees=True)*
                Rotation.from_quat(row["quaternion_product_xyzw"])).as_quat().tolist()
        poses=self.controls(rows)
        for pose,row in zip(poses,rows):
            self.assertEqual(pose["manual_pick_mm"],row["surface_point_product"])
            np.testing.assert_array_equal(pose["nozzle_mm"],row["nozzle_point_product"])
            axis=Rotation.from_quat(pose["quat_xyzw"]).as_matrix()[:,2]
            delta=np.array(pose["surface_mm"])-pose["nozzle_mm"]
            np.testing.assert_allclose(delta,np.linalg.norm(delta)*axis,atol=1e-6)
        from core.trajectory_x_pose import validate_manual_controls
        validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        # The old normal-offset mouse position must not excuse insufficient
        # physical clearance.
        rows[0]["nozzle_point_product"]=[10.,20.,49.]
        with self.assertRaisesRegex(ValueError,"clearance"):
            self.controls(rows)
    def test_manual_tilt_above_configured_limit_preserves_pose_and_route(self):
        from scipy.spatial.transform import Rotation
        from core.trajectory_x_pose import validate_manual_controls
        from core.atx_group_connection import ConnectionSearch
        rows=copy.deepcopy(self.rows)
        # 60 degrees from the normal, above the fixture's 45-degree setting.
        # Keep each real impact point and move the manually specified nozzle
        # to the corresponding 100 mm ray distance.
        for row in rows:
            q=(Rotation.from_euler("y",-60,degrees=True)*
                Rotation.from_quat(row["quaternion_product_xyzw"])).as_quat()
            axis=Rotation.from_quat(q).as_matrix()[:,2]
            row["quaternion_product_xyzw"]=q.tolist()
            row["nozzle_point_product"]=(np.asarray(row["surface_point_product"])-100.*axis).tolist()
        before=copy.deepcopy(rows)
        poses=self.controls(rows)
        self.assertEqual(rows,before)
        for p,r in zip(poses,rows):
            self.assertEqual(p["nozzle_mm"],r["nozzle_point_product"])
            self.assertEqual(p["quat_xyzw"],r["quaternion_product_xyzw"])
            np.testing.assert_allclose(p["surface_mm"],r["surface_point_product"],atol=1e-6)
        # Other methods still use the configured angle, even with the same
        # long ray distance. The manual replay gets only its local override.
        automatic=ConnectionSearch(*self.mesh,{1,2},self.profile,5.,45.,lambda:None)
        automatic.maximum=110.
        self.assertIsNone(automatic.witness(poses[0]["nozzle_mm"],poses[0]["quat_xyzw"]))
        validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        route=select_sampled_groups(c)["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        out=finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.)
        for p in poses:
            matching=[r for r in out if np.allclose(r["nozzle_point_product"],p["nozzle_mm"])]
            self.assertTrue(matching)
            self.assertTrue(any(abs(np.dot(r["quaternion_product_xyzw"],p["quat_xyzw"]))>1-1e-9 for r in matching))
        # The manual angle override does not permit a real clearance violation.
        rows[-1]["nozzle_point_product"][2]=49.
        with self.assertRaisesRegex(ValueError,"clearance"):
            self.controls(rows)

    def test_opt_in_manual_side_recovers_disconnected_drawing(self):
        import threading
        from core.atx_group_connection import ConnectionSearch
        from core.atx_side_surface import manual_side_catalogue,manual_side_group_ids
        from core.atx_group_availability import group_availability
        from core.ui_analysis_preparation import prepare_side_optimization
        # Two separate CAD islands; a direct painting connection cannot
        # cross the air gap, but the side optimiser can propose a checked
        # spray-on connector and conveyor-aligned trajectory.
        v=np.array([[0.,0.,0.],[170.,0.,0.],[170.,0.,200.],[0.,0.,200.],
                    [180.,0.,0.],[400.,0.,0.],[400.,0.,200.],[180.,0.,200.]])
        f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        mesh=(v,f,np.ones(4,int),np.ones(4,bool))
        context=(*mesh,self.profile,5.,45.)
        search=ConnectionSearch(*mesh,{1},self.profile,5.,45.,lambda:None)
        q=[-.7071067811865476,0.,0.,.7071067811865476]
        raw=[]
        for x,z in [(195.,20.),(195.,70.),(150.,20.),(150.,70.)]:
            p=search.witness([x,-50.,z],q)
            raw.append(dict(group_id=1,face_index=p["face"],nozzle_point_product=p["nozzle_mm"],
                            surface_point_product=p["surface_mm"],quaternion_product_xyzw=q))
        poses=manual_controls(raw,1.,*context,lambda:None)
        grid=np.linspace(.5,.56,7).tolist()
        stations=[dict(index=i,x_m=x,checked_ids=list(range(4)),reach_bound_count=4,
                       solutions=[dict(pose_index=j,joints_rad=[0.]*7) for j in range(4)])
                  for i,x in enumerate(grid)]
        original=dict(manual_controls=True,poses=poses,world_x_m=grid,stations=stations,
                      reach_bound_counts=[4]*7,surface_methods={"1":"auto"},surface_groups={"1":1},
                      selected_surface_ids=[1],selected_group_ids=[1],product_world_transform=np.eye(4).tolist())
        snapshot=copy.deepcopy(original);window={1:(0,6)};sig=context_signature(*context)
        direct=select_sampled_groups(original,selected_windows=window)["groups"][0]
        direct_rows=sparse_group_records(direct,1.,np.eye(4),150.,sig)
        with self.assertRaisesRegex(ValueError,"no checked continuous connection"):
            finish_sparse_groups(direct_rows,*context,1.,np.eye(4),.03,20.,350.)
        self.assertEqual(manual_side_group_ids(original),{1})
        converted=manual_side_catalogue(original,{"workspace_conveyor_speed_mm_s":30.},(20.,150.,350.))
        with patch("core.standard_waypoints.generate_standard_geometry",side_effect=AssertionError("do not regenerate manual points")):
            selected=prepare_side_optimization(converted,group_availability(original),window,threading.Event(),
                progress_callback=lambda _:None,side_context=context)
            self.assertEqual(selected["failed_groups"],[])
            route=selected["groups"][0]
            self.assertTrue(route["manual_side_optimization"])
            self.assertTrue(route["manual_controls"])
            self.assertEqual(route["covered_pose_ids"],[1,2,3,4])
            self.assertEqual(len(route["side_partials"]),1)
            self.assertAlmostEqual(route["spray_off_time_s"],0.)
            part=route["side_partials"][0]
            self.assertAlmostEqual(part["start_x_m"],.5)
            self.assertAlmostEqual(part["end_x_m"],.56)
            self.assertAlmostEqual(part["painting_time_s"],2.)
            self.assertAlmostEqual(part["speed_mm_s"],part["length_mm"]/2.)
            rows=sparse_group_records(route,1.,np.eye(4),150.,sig)
            dense=finish_sparse_groups(rows,*context,1.,np.eye(4),.03,20.,350.)
        self.assertEqual(original,snapshot)
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertEqual(len({r["group_id"] for r in dense}),1)
        self.assertEqual({i for r in dense for i in r.get("_atx_side_original_anchor_ids",[])},{1,2,3,4})
        # Neither an automatic group nor a hole insertion path is eligible.
        self.assertEqual(manual_side_group_ids(dict(original,manual_controls=False)),set())
        self.assertEqual(manual_side_group_ids(self.hole_catalogue()),set())

    def test_edited_side_rechecks_and_recalculates_window(self):
        from core.atx_route_draft import recheck_edited_side,group_speed_bounds
        from core.confirmed_world_x import FIELD
        rows=[]
        for i,p in enumerate(self.catalogue["poses"]):
            rows.append(dict(group_id=1,stroke_id=0,face_index=p["face"],
                nozzle_point_product=p["nozzle_mm"],surface_point_product=p["surface_mm"],
                quaternion_product_xyzw=p["quat_xyzw"],_atx_side_source_group=1,
                _atx_side_edited=True,_atx_target_speed_mm_s=150.,
                _atx_end_x_m=.5,_atx_window_s=1.,_atx_painting_time_s=1.,
                t_product_s=i*.1,timestamp=i*.1,**{FIELD:.405}))
        with self.assertRaisesRegex(ValueError,"Finish Spray Path"):
            group_speed_bounds(rows,20.,350.,start_x=.405,conveyor_mm_s=30.)
        out=recheck_edited_side(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,350.)
        expected=100./((.5-.405)/.03)
        self.assertEqual(len(out),len(rows))
        self.assertTrue(all(r["spray_on"] and "_atx_side_edited" not in r for r in out))
        self.assertAlmostEqual(out[0]["_atx_target_speed_mm_s"],expected)
        self.assertAlmostEqual(out[-1]["t_product_s"]-out[0]["t_product_s"],(.5-.405)/.03)
        rows[1]["nozzle_point_product"]=[30.,20.,45.]
        with self.assertRaisesRegex(ValueError,"clearance"):
            recheck_edited_side(rows,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,350.)
    def test_raw_pick_mismatch_has_no_distance_limit(self):
        from core.trajectory_x_pose import validate_manual_controls
        for offset in ([2.978,0.,0.],[0.,0.,2.978],[999.,0.,0.]):
            with self.subTest(offset=offset):
                rows=copy.deepcopy(self.rows)
                original=self.catalogue["poses"][1]
                rows[1]["surface_point_product"]=(np.array(original["surface_mm"])+offset).tolist()
                before=copy.deepcopy(rows)
                poses=self.controls(rows)
                self.assertEqual(rows,before)
                actual=poses[1]
                self.assertEqual(actual["manual_pick_mm"],rows[1]["surface_point_product"])
                np.testing.assert_allclose(actual["surface_mm"],original["surface_mm"],atol=1e-6)
                self.assertEqual(actual["nozzle_mm"],original["nozzle_mm"])
                self.assertEqual(actual["quat_xyzw"],original["quat_xyzw"])
                validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
                poses[1]["surface_mm"]=rows[1]["surface_point_product"]
                with self.assertRaisesRegex(ValueError,"recorded target differs"):
                    validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)

    def test_raw_pick_does_not_bypass_face_validity_or_clearance(self):
        rows=copy.deepcopy(self.rows)
        rows[0]["face_index"]=-1
        with self.assertRaisesRegex(ValueError,"paintable CAD"):
            self.controls(rows)
        rows=copy.deepcopy(self.rows)
        rows[0]["nozzle_point_product"]=[10.,20.,49.]
        rows[0]["surface_point_product"]=[999.,0.,0.]
        with self.assertRaisesRegex(ValueError,"clearance"):
            self.controls(rows)

    def test_manual_cross_patch_hit_reassigned_and_finished(self):
        from core.trajectory_x_pose import validate_manual_controls
        rows=copy.deepcopy(self.rows)
        # The recorded picks all refer to patch 1, but the last two
        # unchanged nozzle poses actually point to patch 2.
        for row in rows[2:]:
            row["face_index"]=rows[0]["face_index"]
            row["surface_point_product"]=rows[0]["surface_point_product"]
        original=copy.deepcopy(rows)
        poses=self.controls(rows)
        self.assertEqual(rows,original)
        self.assertEqual([p["surface_id"] for p in poses],[1,1,2,2])
        for p,r in zip(poses,rows):
            self.assertEqual(p["nozzle_mm"],r["nozzle_point_product"])
            self.assertEqual(p["quat_xyzw"],r["quaternion_product_xyzw"])
        for p in poses[2:]:
            self.assertEqual(p["manual_pick_surface_id"],1)
            self.assertEqual(p["manual_pick_mm"],rows[0]["surface_point_product"])
        validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        route=select_sampled_groups(c)["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        out=finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.)
        for p in poses:
            self.assertTrue(any(np.allclose(r["nozzle_point_product"],p["nozzle_mm"]) for r in out))
        # A tampered saved face or patch is not silently reassigned.
        poses[2].update(face=rows[0]["face_index"],surface_id=1)
        with self.assertRaisesRegex(ValueError,"outside the recorded paintable patch"):
            validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)

    def test_manual_nonpaintable_ray_hit_is_reachability_only(self):
        from core.trajectory_x_pose import validate_manual_controls
        from test_atx_group_connection import grid
        self.mesh=grid(excluded=True)
        rows=copy.deepcopy(self.rows)
        rows[1]["nozzle_point_product"]=[60.,20.,50.]
        poses=self.controls(rows)
        p=poses[1]
        self.assertTrue(p["manual_pose_only"])
        self.assertEqual(p["manual_pose_only_reason"],"NONPAINTABLE_CAD_HIT")
        self.assertEqual(p["surface_id"],1)
        validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        selected=select_sampled_groups(c)
        self.assertFalse(selected["groups"])
        self.assertIn("no approved paintable CAD",selected["failed_groups"][0]["reason"])
        p["manual_pose_only_reason"]="NO_CAD_HIT"
        with self.assertRaisesRegex(ValueError,"pose-only reason"):
            validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)

    def test_manual_long_standoff_reaches_real_cad(self):
        from core.trajectory_x_pose import validate_manual_controls
        rows=copy.deepcopy(self.rows)
        for row in rows:
            row["nozzle_point_product"][2]=200.
        poses=self.controls(rows)
        for pose,row in zip(poses,rows):
            self.assertEqual(pose["nozzle_mm"],row["nozzle_point_product"])
            self.assertFalse(pose.get("manual_pose_only",False))
            self.assertAlmostEqual(np.linalg.norm(np.array(pose["surface_mm"])-pose["nozzle_mm"]),200.)
        search=validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        self.assertGreaterEqual(search.maximum,200.)
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        route=select_sampled_groups(c)["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        out=finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.)
        self.assertTrue(all(abs(r["nozzle_point_product"][2]-200.)<1e-6 for r in out))

    def test_manual_ray_miss_is_pose_only_and_not_painting(self):
        from core.trajectory_x_pose import validate_manual_controls
        rows=copy.deepcopy(self.rows)
        rows[1]["nozzle_point_product"]=[30.,20.,90.]
        rows[1]["quaternion_product_xyzw"]=[0.,2**-.5,0.,2**-.5]
        poses=self.controls(rows)
        self.assertTrue(poses[1]["manual_pose_only"])
        self.assertEqual(poses[1]["nozzle_mm"],rows[1]["nozzle_point_product"])
        self.assertEqual(poses[1]["quat_xyzw"],rows[1]["quaternion_product_xyzw"])
        validate_manual_controls(poses,*self.mesh,self.profile,5.,45.,lambda:None)
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        selected=select_sampled_groups(c)
        self.assertFalse(selected["groups"])
        self.assertIn("control(s) 2",selected["failed_groups"][0]["reason"])
        # No actual hit does not waive physical clearance.
        rows[1]["nozzle_point_product"][2]=49.
        with self.assertRaisesRegex(ValueError,"clearance"):
            self.controls(rows)
        bad=copy.deepcopy(poses)
        bad[1]["quat_xyzw"]=self.rows[1]["quaternion_product_xyzw"]
        with self.assertRaisesRegex(ValueError,"marker"):
            validate_manual_controls(bad,*self.mesh,self.profile,5.,45.,lambda:None)

    def hole_rows(self):
        return [dict(group_id=1,face_index=-1,_hole_route=True,
            nozzle_point_product=[float(i)*4,0.,0.],surface_point_product=[float(i)*4,0.,0.],
            quaternion_product_xyzw=[0.,0.,0.,1.]) for i in range(4)]
    def hole_catalogue(self):
        poses=self.controls(self.hole_rows())
        return dict(self.catalogue,poses=poses,manual_controls=True,
                    selected_surface_ids=[-1],surface_groups={"-1":1},surface_methods={"-1":"auto"})
    def test_hole_without_cad_hit_and_finish(self):
        c=self.hole_catalogue()
        c.update(status="ATX_HOLE_IK_PROVISIONAL",collision_validation="DEFERRED_TO_AT2")
        route=select_sampled_groups(c)["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        self.assertTrue(all(r["_hole_route"] for r in records))
        calls=[]
        def finish(validator):
            return finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),
                .03,30.,300.,hole_sample_validator=validator)
        with self.assertRaisesRegex(ValueError,"gun/plume"):finish(None)
        with self.assertRaisesRegex(ValueError,"collides"):finish(lambda p,q:False)
        dense=finish(lambda p,q:calls.append(p) or True)
        self.assertEqual(len(dense),4)
        self.assertGreaterEqual(len(calls),13)
        with self.assertRaisesRegex(ValueError,"collides"):
            finish(lambda p,q:abs(p[0]-2.)>.01)
        self.assertTrue(all(r["_atx_collision_deferred"] for r in dense))
        self.assertFalse(any(r.get("_atx_curvature_surface") for r in dense))
        self.assertTrue(all(r["_hole_route"] and r["face_index"]==-1 and
            r["surface_point_source"]=="HOLE_INSERTION_PLANE" for r in dense))
    def test_hole_smooth_controls_and_independent_dense_checks(self):
        xyz=np.array([[0.,0.,0.],[20.,0.,0.],[30.,15.,0.],[45.,20.,0.]])
        poses=[dict(pose_id=i,nozzle_mm=p,surface_mm=p,quat_xyzw=[0.,0.,0.,1.],
                    face=-1,surface_id=-1) for i,p in enumerate(xyz)]
        calls=[]
        path=hole_plane_path(poses,5.,lambda p,q:calls.append(p) or True)
        knots=np.array([p["nozzle_mm"] for p in path])
        self.assertGreater(len(calls),len(path))
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(knots,axis=0),axis=1)),5.+1e-9)
        self.assertEqual([p["atx_pose_ids"][0] for p in path if p["atx_pose_ids"]],list(range(4)))
        np.testing.assert_array_equal(knots[[i for i,p in enumerate(path) if p["atx_pose_ids"]]],xyz)
        np.testing.assert_allclose(knots[:,2],0.)
        self.assertTrue(np.any(knots[:,1]<0.))  # smooth drawing, not just chords
        # Prevent overshoot below the first segment; use the checked polyline.
        fallback=hole_plane_path(poses,5.,lambda p,q:p[1]>=-1e-9)
        self.assertTrue(all(p["nozzle_mm"][1]>=-1e-9 for p in fallback))
    def test_manual_hole_finish_clock_uses_finalized_nozzle_arc(self):
        rows=self.hole_rows()
        for row,xyz in zip(rows,([0.,0.,0.],[40.,0.,0.],[80.,20.,0.],[110.,40.,0.])):
            row.update(nozzle_point_product=xyz,surface_point_product=xyz)
        c=dict(self.hole_catalogue(),poses=self.controls(rows))
        route=select_sampled_groups(c)["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        sparse=sparse_group_records(route,1.,np.eye(4),150.,sig)
        for minimum in (30.,80.):
            dense=finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),
                .03,minimum,300.,hole_sample_validator=lambda p,q:True)
            length=np.linalg.norm(np.diff([r["nozzle_point_product"] for r in dense],axis=0),axis=1).sum()
            window=(route["end_x_m"]-route["start_x_m"])/.03
            speed=length/window
            self.assertTrue(all(np.isclose(r["_atx_target_speed_mm_s"],speed) for r in dense))
            self.assertTrue(all(np.isclose(r["_atx_window_s"],window) for r in dense))
            self.assertTrue(all(np.isclose(r["_atx_painting_time_s"],length/speed) for r in dense))
            self.assertAlmostEqual(dense[-1]["t_product_s"]-dense[0]["t_product_s"],length/speed)
            self.assertLessEqual(length/speed,window+1e-9)

    def test_selected_x_area_and_hole_minimum_survive_finish(self):
        c=self.hole_catalogue()
        # Recommendation covers the full three-station window.
        recommended=select_sampled_groups(c)["groups"][0]
        self.assertEqual((recommended["start_x_m"],recommended["end_x_m"]),(.405,.5))
        chosen=select_sampled_groups(c,selected_windows={1:(1,2)})["groups"][0]
        self.assertEqual((chosen["start_x_m"],chosen["end_x_m"]),(.45,.5))
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        sparse=sparse_group_records(chosen,1.,np.eye(4),150.,sig)
        for preferred in (150.,400.,1.):
            dense=finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),
                .03,30.,300.,hole_sample_validator=lambda p,q:True,preferred_speed=preferred)
            length=np.linalg.norm(np.diff([r["nozzle_point_product"] for r in dense],axis=0),axis=1).sum()
            expected=length/((.5-.45)/.03)
            for r in dense:
                self.assertAlmostEqual(r["_standard_confirmed_world_x_m"],.45)
                self.assertAlmostEqual(r["_atx_end_x_m"],.5)
                self.assertAlmostEqual(r["_atx_window_s"],(.5-.45)/.03)
                self.assertAlmostEqual(r["_atx_target_speed_mm_s"],expected)
                self.assertAlmostEqual(r["_atx_painting_time_s"],length/expected)
                self.assertLessEqual(.45+.03*r["_atx_painting_time_s"],.5)

    def test_selected_x_area_intersects_all_stations_without_fallback(self):
        c=self.hole_catalogue()
        c["stations"][1]["solutions"]=[dict(pose_index=i) for i in (0,2,3)]
        result=select_sampled_groups(c,selected_windows={1:(0,2)})
        route=result["groups"][0]
        self.assertEqual(route["covered_pose_ids"],[3,4])
        c["stations"][1]["solutions"]=[dict(pose_index=0)]
        result=select_sampled_groups(c,selected_windows={1:(0,2)})
        self.assertFalse(result["groups"])
        self.assertIn("Selected X area",result["failed_groups"][0]["reason"])
        for area in ((2,0),(1,1),(-1,2),(0,3)):
            self.assertFalse(select_sampled_groups(c,selected_windows={1:area})["groups"])

    def test_required_speed_above_preferred_and_maximum(self):
        c=self.hole_catalogue()
        c["world_x_m"]=[.405,.407,.408]
        route=select_sampled_groups(c,selected_windows={1:(0,1)})["groups"][0]
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        sparse=sparse_group_records(route,1.,np.eye(4),150.,sig)
        dense=finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),
            .03,30.,300.,hole_sample_validator=lambda p,q:True,preferred_speed=100.)
        self.assertAlmostEqual(dense[0]["_atx_target_speed_mm_s"],180.)
        with self.assertRaisesRegex(ValueError,"required speed"):
            finish_sparse_groups(sparse,*self.mesh,self.profile,5.,45.,1.,np.eye(4),
                .03,30.,150.,hole_sample_validator=lambda p,q:True,preferred_speed=100.)

    def test_hole_cannot_bridge_failed_controls(self):
        c=self.hole_catalogue()
        for st in c["stations"]:st["solutions"]=[dict(pose_index=i) for i in [0,2,3]]
        route=select_sampled_groups(c)["groups"][0]
        self.assertEqual(route["covered_pose_ids"],[3,4])
    def test_hole_requires_valid_explicit_provenance(self):
        for changes in (dict(_hole_route=False),dict(surface_point_product=[1.,2.,3.]),
                        dict(quaternion_product_xyzw=[0.,0.,0.,0.])):
            rows=self.hole_rows();rows[0].update(changes)
            with self.assertRaises(ValueError):self.controls(rows)
        with self.assertRaises(ValueError):self.controls([self.rows[0],*self.hole_rows()])
    def test_hole_catalogue_reload(self):
        from test_atx_catalogue import CatalogueTests
        case=CatalogueTests();case.setUp()
        r=case.result
        p=r["poses"][0]
        p.update(hole_route=True,face=-1,surface_id=-1,surface_mm=p["nozzle_mm"])
        r["poses"].append(dict(p,pose_id=2,nozzle_mm=[4.,0.,-50.],surface_mm=[4.,0.,-50.]))
        r.update(manual_controls=True,selected_surface_ids=[-1],surface_groups={"-1":1},
                 surface_methods={"-1":"auto"},reach_bound_counts=[2,2],
                 reach_bound_x_m=[[.4,.6],[.4,.6]])
        for st in r["stations"]:
            st.update(reach_bound_count=2,checked_ids=[0,1])
            st["solutions"].append(dict(st["solutions"][0],pose_index=1))
        loaded=case.load()
        self.assertTrue(loaded["poses"][0]["hole_route"])
        r.update(status="ATX_HOLE_IK_PROVISIONAL",collision_validation="DEFERRED_TO_AT2")
        loaded=case.load()
        route=select_sampled_groups(loaded)["groups"][0]
        self.assertEqual(route["collision_validation"],"DEFERRED_TO_AT2")
        self.assertFalse(loaded["executable"])
        r.pop("collision_validation")
        with self.assertRaises(ValueError):case.load()
        r["collision_validation"]="DEFERRED_TO_AT2"
        self.assertFalse(loaded["executable"])
        r["poses"][0].pop("hole_route")
        with self.assertRaises(ValueError):case.load()
if __name__=="__main__":unittest.main()

