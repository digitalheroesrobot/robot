"""Offline geometry, record provenance and fixed-world numerical screening."""
import sys
import os
from pathlib import Path
import unittest
import json
import tempfile
import threading
import time
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.standard_waypoints import (generate, route_records, patch_neighbors, connected_patches,
    preview_world_points, preview_world_camera, generate_and_screen, PROGRESS_PREFIX,
    visible_patch_ids, surface_list_state, prune_geometric_rejections)
from core.trajectory_csv_import import append_route_records
from core.standard_drafts import control_indices,draft_route_records,expand_standard_drafts,has_standard_drafts
from core.standard_coverage import optimize_coverage,refine_tcp_spacing
from Standard_Workspace import screen,standard_geometry_diagnostics


PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
V=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float)
F=np.array([[0,1,2],[0,2,3]])
class Clear:
    def visible(self,origin,targets): return [True]*len(targets)
    def collides(self,origin,axis): return False


class StandardTests(unittest.TestCase):
    def test_adjacent_excluded_wall_gap_and_full_gun_collision(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        from core.standard_clearance import AdjacentStandoff
        # Concave 90-degree corner. The wall is NOT selected or approved.
        v=np.r_[V,[[0,0,0],[0,60,0],[0,60,150],[0,0,150]]]
        f=np.r_[F,F+4]; labels=[1,1,2,2]; allowed=[1,1,0,0]
        surface=VTKSurface(v,f,PROFILE,1.)
        gap=AdjacentStandoff(v,f,labels)
        self.assertTrue(surface.collides(np.array([10.,30.,50.]),np.array([0.,0.,-1.])))
        self.assertFalse(surface.collides(np.array([35.,30.,50.]),np.array([0.,0.,-1.])))
        self.assertTrue(gap.too_close(np.array([35.,30.,50.]),1,50.))
        self.assertFalse(gap.too_close(np.array([50.,30.,50.]),1,50.))
        result=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface,clearance=gap)
        self.assertGreater(result["rejected"]["adjacent_face_standoff"],0)
        self.assertGreater(result["rejected"]["gun_collision"],0)
        self.assertTrue(result["strokes"])
        for stroke in result["strokes"]:
            for p in stroke["points"]:
                self.assertGreaterEqual(p["nozzle"][0],50.-1e-6)
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertFalse(surface.collides(p["nozzle"],-p["normal"]))
        repairs,coverage=optimize_coverage(v,f,labels,allowed,[1],result["strokes"],
            PROFILE,5.,result["pitch_mm"],surface,lambda:None,lambda _:None,
            clearance=gap,max_attempts=10)
        self.assertLess(coverage["after_percent"],100.)
        for stroke in repairs:
            for p in stroke["points"]:
                self.assertFalse(gap.too_close(p["nozzle"],1,50.))

    def test_enclosed_product_feature_inside_gun_body(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        from core.standard_clearance import AdjacentStandoff
        # A tiny triangle entirely inside the gun, behind the nozzle.
        # Its distance to the tip is 70 mm, so standoff alone cannot detect it.
        v=np.r_[V,[[-2,28,120],[2,28,120],[0,32,120]]]+[50,0,0]
        v[4:,0]+=50
        f=np.r_[F,[[4,5,6]]]
        origin=np.array([100.,30.,50.]); axis=np.array([0.,0.,-1.])
        gap=AdjacentStandoff(v,f,[1,1,2])
        self.assertFalse(gap.too_close(origin,1,50.))
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        self.assertTrue(surface.collides(origin,axis))
        self.assertFalse(surface.collides(origin+[50,0,0],axis))

    def test_intermediate_neighbor_gap_rejects_whole_stroke(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.standard_clearance import AdjacentStandoff
        v=np.r_[V,[[49,29,30],[51,29,30],[51,31,30],[49,31,30]]]
        f=np.r_[F,F+4]; labels=[1,1,2,2]
        gap=AdjacentStandoff(v,f,labels)
        points=[dict(nozzle=np.array([x,30.,50.]),normal=np.array([0.,0.,1.]),
                     surface=np.array([x,30.,0.])) for x in (0.,100.)]
        self.assertTrue(all(not gap.too_close(p["nozzle"],1,50.) for p in points))
        strokes=[dict(patch_id=1,points=points)]
        repairs,coverage=optimize_coverage(v,f,labels,[1,1,0,0],[1],strokes,
            PROFILE,5.,23.3,Clear(),lambda:None,lambda _:None,max_repairs=0,clearance=gap)
        self.assertEqual(repairs,[])
        self.assertEqual(coverage["blocked_standoff_strokes"],1)
        self.assertEqual(coverage["blocked_gun_strokes"],0)
        self.assertEqual(coverage["after_percent"],0.)

    def test_footprint_reduces_control_count_without_changing_dense_guide(self):
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())
        strokes=result["strokes"]
        original=sum(len(control_indices(s["points"],5.)) for s in strokes)
        for s in strokes:
            s["control_indices"]=control_indices(s["points"],5.,result["footprint_mm"])
        draft=draft_route_records(strokes,1.,np.eye(4),150.,5.)
        self.assertLess(len(draft),original)
        finished=expand_standard_drafts(draft,1.,np.eye(4),5.)
        dense=route_records(strokes,1.,np.eye(4),150.)
        np.testing.assert_array_equal([r["nozzle_point_product"] for r in finished],
                                      [r["nozzle_point_product"] for r in dense])
        self.assertAlmostEqual(result["footprint_mm"],100*np.tan(np.deg2rad(25)))
        self.assertAlmostEqual(result["pitch_mm"],result["footprint_mm"]*.5)

    def test_coverage_repair_real_vtk_selected_area_and_gain(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        v=np.r_[V,V+[200,0,0]]; f=np.r_[F,F+4]
        labels=[1,1,2,2]; allowed=[1,1,1,1]
        surface=VTKSurface(v,f,PROFILE,1.)
        initial=generate(v,f,labels,allowed,[1],PROFILE,5.,surface=surface)
        extra,complete=optimize_coverage(v,f,labels,allowed,[1],initial["strokes"],
            PROFILE,5.,initial["pitch_mm"],surface,lambda:None,lambda _:None)
        self.assertTrue(complete["all_samples_covered"])
        self.assertEqual(extra,[])  # no unnecessary waypoints
        repairs,coverage=optimize_coverage(v,f,labels,allowed,[1],initial["strokes"][:1],
            PROFILE,5.,initial["pitch_mm"],surface,lambda:None,lambda _:None)
        self.assertGreater(len(repairs),0)
        self.assertGreater(coverage["after_percent"],coverage["before_percent"])
        self.assertTrue(coverage["all_samples_covered"])
        self.assertAlmostEqual(coverage["target_area_mm2"],6000.)
        self.assertEqual(coverage["uncovered_area_mm2"],0.)
        self.assertFalse(coverage["target_mask"][2:].any())
        for stroke in repairs:
            self.assertEqual(stroke["patch_id"],1)
            for p in stroke["points"]:
                self.assertLess(p["face"],2)
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertFalse(surface.collides(p["nozzle"],-p["normal"]))

    def test_coverage_repair_no_gain_or_collision_never_admitted(self):
        class Block(Clear):
            def collides(self,origin,axis): return True
        baseline=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())["strokes"][:1]
        repairs,coverage=optimize_coverage(V,F,[1,1],[1,1],[1],baseline,PROFILE,5.,23.3,
            Block(),lambda:None,lambda _:None,max_attempts=5)
        self.assertEqual(repairs,[])
        self.assertEqual(coverage["after_percent"],0.)
        self.assertFalse(coverage["all_samples_covered"])
        self.assertEqual(coverage["blocked_stroke_indices"],[0])
        self.assertLessEqual(coverage["attempts"],5)

    def test_surface_group_defaults_and_shared_ids_remain_labels(self):
        from core.standard_waypoints import default_surface_groups,validate_surface_groups
        self.assertEqual(default_surface_groups([20,4,11,4]),{4:1,11:1,20:1})
        self.assertEqual(validate_surface_groups([4,11,20],{4:7,11:7,20:9}),{4:7,11:7,20:9})
        for bad in ({4:1},{4:0,11:2},{4:True,11:2},{4:1.2,11:2},{4:1,11:2,20:3}):
            with self.assertRaises(ValueError):
                validate_surface_groups([4,11],bad)
        stroke=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())["strokes"][0]
        strokes=[dict(stroke,patch_id=4,surface_group_id=7),
                 dict(stroke,patch_id=11,surface_group_id=7),
                 dict(stroke,patch_id=20,surface_group_id=9)]
        drafts=draft_route_records(strokes,1.,np.eye(4),150.,5.)
        self.assertEqual({r["surface_group_id"] for r in drafts},{7,9})
        self.assertEqual({r["group_id"] for r in drafts},{1,2,3})
        self.assertEqual({r["stroke_id"] for r in drafts},{0,1,2})
        finished=expand_standard_drafts(drafts,1.,np.eye(4),5.)
        self.assertEqual({(r["surface_id"],r["surface_group_id"],r["group_id"]) for r in finished},
                         {(4,7,1),(11,7,2),(20,9,3)})
        merged=append_route_records(finished,drafts,gap_s=.01)
        expanded=expand_standard_drafts(merged,1.,np.eye(4),5.)
        self.assertEqual({r["group_id"] for r in expanded},set(range(1,7)))
        self.assertEqual({r["surface_group_id"] for r in expanded},{7,9})

    def test_checked_surface_groups_increment_reuse_merge_and_clear(self):
        from core.standard_waypoints import sync_surface_groups,validate_surface_groups
        assignments=sync_surface_groups([], {})
        self.assertEqual(assignments,{})
        # Selection order, not numerical surface ID, determines interactive IDs.
        assignments=sync_surface_groups([11],assignments)
        self.assertEqual(assignments,{11:1})
        assignments=sync_surface_groups([4,11],assignments)
        self.assertEqual(assignments,{11:1,4:2})
        assignments[4]=1
        assignments=sync_surface_groups([4,11,20],assignments)
        self.assertEqual(assignments,{4:1,11:1,20:2})
        assignments=sync_surface_groups([4,11,20,5],assignments)
        self.assertEqual(assignments,{4:1,11:1,20:2,5:3})
        assignments=sync_surface_groups([4,11,5],assignments)
        self.assertEqual(sync_surface_groups([4,11,5,20],assignments),{4:1,11:1,5:3,20:2})
        self.assertEqual(sync_surface_groups([],assignments),{})
        # Non-UI callers without explicit assignments keep existing default.
        self.assertEqual(validate_surface_groups([4,11]),{4:1,11:1})

    def test_group_id_enter_commits_without_accepting_dialog(self):
        try:
            from PySide6.QtWidgets import QApplication,QDialog,QVBoxLayout,QPushButton
            from PySide6.QtCore import Qt
            from PySide6.QtTest import QTest
        except ImportError:
            self.skipTest("PySide6 unavailable")
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from ui.standard_selection_layout import SurfaceGroupSpinBox
        app=QApplication.instance() or QApplication([])
        dialog=QDialog()
        layout=QVBoxLayout(dialog)
        spin=SurfaceGroupSpinBox(); spin.setRange(1,9999); spin.setKeyboardTracking(False)
        layout.addWidget(spin)
        accept=QPushButton("Generate and screen"); accept.setDefault(True)
        accept.clicked.connect(dialog.accept); layout.addWidget(accept)
        dialog.show(); spin.setFocus(); app.processEvents()
        spin.lineEdit().selectAll()
        QTest.keyClicks(spin.lineEdit(),"24")
        QTest.keyClick(spin,Qt.Key_Return); app.processEvents()
        self.assertEqual(spin.value(),24)
        self.assertTrue(dialog.isVisible())
        dialog.close()

    def test_standard_worker_carries_surface_groups_without_moving_workflow(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            child.write_text("import sys,json\n"
                "r=json.load(open(sys.argv[1]))\n"
                "assert 'automatic_conveyor' not in r\n"
                "assert {s['surface_group_id'] for s in r['strokes']}=={3}\n"
                "g=[['IK_CANDIDATE']*len(s['points']) for s in r['strokes']]\n"
                "json.dump({'robot1':g},open(sys.argv[2],'w'))\n")
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4)},tmp,threading.Event(),surface_groups={1:3})
        self.assertIsNotNone(result["screen"],result.get("screen_error"))
        self.assertEqual(result["surface_groups"],{1:3})
        self.assertEqual(result["patch_summary"][1]["surface_group_id"],3)
        self.assertTrue(result["strokes"])
        self.assertTrue(all(s["surface_group_id"]==3 for s in result["strokes"]))
        self.assertNotIn("automatic_conveyor",result)
        drafts=draft_route_records(result["strokes"],1.,np.eye(4),150.,20.)
        self.assertTrue(all(r["surface_group_id"]==3 for r in drafts))
        self.assertEqual(len({r["group_id"] for r in drafts}),len(result["strokes"]))

    def test_sparse_preview_and_finish_exact_dense_guides_independent_groups(self):
        v,f=self.annulus()
        generated=generate(v,f,[1]*len(f),[1]*len(f),[1],PROFILE,5.,surface=Clear(),methods={1:"circular"})
        strokes=generated["strokes"]
        dense=route_records(strokes,1.,np.eye(4),150.)
        draft=draft_route_records(strokes,1.,np.eye(4),150.,5.)
        self.assertTrue(has_standard_drafts(draft))
        self.assertLess(len(draft),len(dense)/2)
        self.assertTrue(all(r["_is_control_point"] for r in draft))
        old=route_records(generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())["strokes"][:1],1.,np.eye(4),150.)
        merged=append_route_records(old,draft,gap_s=.01)
        finished=expand_standard_drafts(merged,1.,np.eye(4),5.)
        self.assertFalse(has_standard_drafts(finished))
        self.assertEqual(len(finished),len(old)+len(dense))
        self.assertTrue(all(a is b for a,b in zip(old,finished)))
        np.testing.assert_array_equal([r["nozzle_point_product"] for r in finished[len(old):]],
                                      [r["nozzle_point_product"] for r in dense])
        self.assertEqual(len({r["group_id"] for r in finished}),len(strokes)+1)
        self.assertEqual(sum(r["_is_control_point"] for r in finished[len(old):]),len(draft))
        with self.assertRaisesRegex(ValueError,"spacing changed"):
            expand_standard_drafts(draft,1.,np.eye(4),4.)
        with self.assertRaisesRegex(ValueError,"deleted or reordered"):
            expand_standard_drafts(draft[:1]+draft[2:],1.,np.eye(4),5.)
        draft[1]["nozzle_point_product"]+=1.
        with self.assertRaisesRegex(ValueError,"edited"):
            expand_standard_drafts(draft,1.,np.eye(4),5.)

    def test_curved_tcp_guide_respects_configured_spacing(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        n=48; theta=np.arange(n)*2*np.pi/n
        ring=np.column_stack((30*np.cos(theta),30*np.sin(theta),np.zeros(n)))
        v=np.r_[ring,ring+[0,0,30]]
        f=np.array([t for i in range(n) for t in ((i,(i+1)%n,(i+1)%n+n),(i,(i+1)%n+n,i+n))])
        surface=VTKSurface(v,f,PROFILE,1.)
        original=generate(v,f,[1]*len(f),[1]*len(f),[1],PROFILE,5.,surface=surface,methods={1:"circular"})
        refined,split=refine_tcp_spacing(original["strokes"],v,f,[1]*len(f),[1]*len(f),surface,5.,50.,lambda:None)
        self.assertTrue(refined)
        self.assertEqual(split,0)
        for stroke in refined:
            points=np.asarray([p["nozzle"] for p in stroke["points"]])
            self.assertLessEqual(np.linalg.norm(np.diff(points,axis=0),axis=1).max(),5.+1e-8)
            for p in stroke["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)

    @staticmethod
    def annulus(inner=20.,outer=80.,count=64):
        theta=np.arange(count)*2*np.pi/count
        ring=np.column_stack((np.cos(theta),np.sin(theta),np.zeros(count)))
        vertices=np.r_[ring*inner,ring*outer]
        faces=[]
        for i in range(count):
            j=(i+1)%count
            faces.extend(((i,count+i,count+j),(i,count+j,j)))
        return vertices,np.asarray(faces)

    def test_continuous_circle_across_real_offset_bolt_hole(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        v,f=self.annulus(inner=12.,outer=60.)
        n=len(v)//2
        v[:n,0]+=35.
        # Physical bore wall extends below the plane; it must be checked,
        # but is not a selected painting surface.
        original_faces=len(f)
        v=np.r_[v,v[:n]-[0,0,30]]
        f=np.r_[f,[(i,2*n+i,2*n+(i+1)%n) for i in range(n)],
                  [(i,2*n+(i+1)%n,(i+1)%n) for i in range(n)]]
        labels=[1]*original_faces+[2]*(2*n)
        allowed=[True]*original_faces+[False]*(2*n)
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        result=generate(v,f,labels,allowed,[1],PROFILE,5.,
                        surface=surface,methods={1:"circular"})
        self.assertEqual(len(result["strokes"]),2)
        void=[]
        for stroke in result["strokes"]:
            nozzle=np.array([p["nozzle"] for p in stroke["points"]])
            np.testing.assert_allclose(nozzle[0],nozzle[-1],atol=1e-6)
            self.assertLessEqual(np.linalg.norm(np.diff(nozzle,axis=0),axis=1).max(),5.+1e-8)
            void.extend(p for p in stroke["points"] if p["face"]<0)
        self.assertTrue(void)
        self.assertTrue(all(np.linalg.norm(p["surface"]-[35,0,0])<=12. for p in void))
        records=route_records(result["strokes"],1.,np.eye(4),150.)
        cross=[r for r in records if r["face_index"]==-1]
        self.assertTrue(all(r["spray_on"] and not r["_hole_route"] and
                            r["surface_point_source"]=="CIRCULAR_VOID_PLANE" for r in cross))
        _,coverage=optimize_coverage(v,f,labels,allowed,[1],result["strokes"],
            PROFILE,5.,result["pitch_mm"],surface,lambda:None,lambda _:None,max_repairs=0)
        self.assertEqual(coverage["blocked_baseline_strokes"],0)
        self.assertGreater(coverage["after_percent"],99.)

    def test_circle_repair_preserves_whole_rings(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        from core.fast_paint_coverage import VTKSurface
        v,f=self.annulus()
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        result=generate(v,f,[1]*len(f),[1]*len(f),[1],PROFILE,5.,
                        surface=surface,methods={1:"circular"})
        repairs,cov=optimize_coverage(v,f,[1]*len(f),[1]*len(f),[1],result["strokes"][:1],
            PROFILE,5.,result["pitch_mm"],surface,lambda:None,lambda _:None)
        self.assertTrue(repairs)
        self.assertGreater(cov["after_percent"],cov["before_percent"])
        for stroke in repairs:
            self.assertEqual(stroke["pattern"],"planar_circle")
            np.testing.assert_allclose(stroke["points"][0]["nozzle"],
                                      stroke["points"][-1]["nozzle"],atol=1e-6)

    def test_virtual_hole_plane_is_not_a_hole_insertion_exception(self):
        from Waypoint_Alternatives import constraints_from_rows
        # Explicit virtual-plane provenance still retains the normal offset.
        rows=[dict(surface_tool_x_m="0",surface_tool_y_m="0",surface_tool_z_m=".05",
                   surface_point_source="CIRCULAR_VOID_PLANE",route_method="SURFACE")]
        result=constraints_from_rows(rows, {})
        self.assertEqual(result[1].minimum_m,.05)
        self.assertEqual(result[1].maximum_m,.05)

    def test_circular_footprint_recomputes_ring_count(self):
        v,f=self.annulus(inner=20.,outer=80.)
        counts=[]
        for angle in (35.,50.,80.):
            result=generate(v,f,[1]*len(f),[1]*len(f),[1],dict(PROFILE,spray_cone_angle_deg=angle),
                            5.,surface=Clear(),methods={1:"circular"})
            counts.append(result["patch_summary"][1]["nominal_passes"])
        self.assertGreater(counts[0],counts[1])
        self.assertEqual(counts[1:], [2,1])

    def test_circular_annulus_preserves_hole_standoff_and_spacing(self):
        v,f=self.annulus()
        result=generate(v,f,[7]*len(f),[1]*len(f),[7],PROFILE,5.,
                        methods={7:"circular"},surface=Clear())
        self.assertEqual(result["patch_summary"][7]["method"],"planar_circle")
        self.assertEqual(len(result["strokes"]),2)
        radii=[]
        for stroke in result["strokes"]:
            pts=np.array([p["surface"] for p in stroke["points"]])
            r=np.linalg.norm(pts[:,:2],axis=1)
            self.assertLess(np.ptp(r),.05)
            self.assertGreater(r.min(),20)
            self.assertLess(r.max(),80)
            self.assertLessEqual(np.linalg.norm(np.diff(pts,axis=0),axis=1).max(),5.+1e-7)
            np.testing.assert_allclose(pts[0],pts[-1],atol=1e-7)
            for p in stroke["points"]:
                np.testing.assert_allclose(p["nozzle"]-p["surface"],[0,0,50],atol=1e-9)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],[0,0,-1],atol=1e-9)
            radii.append(r.mean())
        self.assertLessEqual(max(np.diff(radii)),result["pitch_mm"])

    def test_circular_annulus_real_vtk_clearance_and_visibility(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        v,f=self.annulus()
        result=generate(v,f,[1]*len(f),[1]*len(f),[1],PROFILE,5.,methods={1:"circular"})
        self.assertEqual(len(result["strokes"]),2)
        self.assertEqual(result["rejected"],{})
        self.assertGreater(sum(len(s["points"]) for s in result["strokes"]),100)

    def test_circular_disk_and_mixed_automatic_methods(self):
        count=48
        theta=np.arange(count)*2*np.pi/count
        ring=np.column_stack((60*np.cos(theta),60*np.sin(theta),np.zeros(count)))
        v=np.r_[ring,[[0,0,0]],V+[200,0,0]]
        f=np.r_[np.array([(count,i,(i+1)%count) for i in range(count)]),F+count+1]
        labels=[1]*count+[2,2]
        result=generate(v,f,labels,[1]*len(f),[1,2],PROFILE,5.,surface=Clear(),
                        methods={1:"auto",2:"auto"})
        self.assertEqual(result["patch_summary"][1]["method"],"planar_circle")
        self.assertEqual(result["patch_summary"][2]["method"],"contour")
        circle=[s for s in result["strokes"] if s["patch_id"]==1]
        self.assertEqual(len(circle),2)
        self.assertLess(np.linalg.norm(circle[0]["points"][0]["surface"]),result["footprint_mm"]/2)
        with self.assertRaisesRegex(ValueError,"Surface 2: Circular requires"):
            generate(v,f,labels,[1]*len(f),[2],PROFILE,5.,surface=Clear(),methods={2:"circular"})

    def test_circular_arc_clips_excluded_interior_and_collision(self):
        v,f=self.annulus()
        # Keep the outer circular rim, but remove one interior triangle;
        # the other triangle at each angular sector retains its rim edge.
        allowed=np.ones(len(f),bool); allowed[1]=False
        class Block(Clear):
            def collides(self,origin,axis): return origin[0]<-45 and origin[1]>0
        result=generate(v,f,[1]*len(f),allowed,[1],PROFILE,4.,surface=Block(),methods={1:"circular"})
        self.assertTrue(result["strokes"])
        self.assertGreater(result["rejected"]["gun_collision"],0)
        for s in result["strokes"]:
            for p in s["points"]:
                self.assertTrue(allowed[p["face"]])
                self.assertFalse(Block().collides(p["nozzle"],-p["normal"]))

    def test_circular_cylinder_uses_axis_even_when_short_and_rotated(self):
        n=48; theta=np.arange(n)*2*np.pi/n
        ring=np.column_stack((80*np.cos(theta),80*np.sin(theta),np.zeros(n)))
        v=np.r_[ring,ring+[0,0,30]]
        f=[]
        for i in range(n):
            j=(i+1)%n
            f.extend(((i,j,j+n),(i,j+n,i+n)))
        f=np.asarray(f)
        rot=Rotation.from_euler("xyz",[32.,15.,78.],degrees=True).as_matrix()
        shift=np.array([200,30,800])
        result=generate(v@rot.T+shift,f,[1]*len(f),[1]*len(f),[1],PROFILE,5.,
                        surface=Clear(),methods={1:"auto"})
        self.assertEqual(result["patch_summary"][1]["method"],"cylindrical_circle")
        self.assertEqual(len(result["strokes"]),2)
        for s in result["strokes"]:
            local=(np.array([p["surface"] for p in s["points"]])-shift)@rot
            self.assertLess(np.ptp(local[:,2]),1e-8)
            np.testing.assert_allclose(local[0],local[-1],atol=1e-7)
            for p in s["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)

    def test_contour_remains_default_and_auto_rejects_invalid_pattern(self):
        args=(V,F,[1,1],[1,1],[1],PROFILE,5.)
        default=generate(*args,surface=Clear())
        explicit=generate(*args,surface=Clear(),methods={1:"contour"})
        for a,b in zip(default["strokes"],explicit["strokes"]):
            np.testing.assert_array_equal([p["nozzle"] for p in a["points"]],[p["nozzle"] for p in b["points"]])
        with self.assertRaisesRegex(ValueError,"Unknown standard spray method"):
            generate(*args,surface=Clear(),methods={1:"unknown"})

    def test_camera_visible_cells_map_to_approved_patches_only(self):
        try:
            from vtkmodules.vtkCommonDataModel import vtkSelection,vtkSelectionNode
            from vtkmodules.vtkRenderingCore import vtkActor
            from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
        except ImportError:
            self.skipTest("VTK unavailable")
        actor,other=vtkActor(),vtkActor()
        def selection(*groups):
            result=vtkSelection()
            for prop,ids in groups:
                node=vtkSelectionNode()
                node.SetContentType(vtkSelectionNode.INDICES)
                node.SetFieldType(vtkSelectionNode.CELL)
                node.GetProperties().Set(vtkSelectionNode.PROP(),prop)
                node.SetSelectionList(numpy_to_vtkIdTypeArray(np.asarray(ids,dtype=np.int64),deep=True))
                result.AddNode(node)
            return result
        labels=[1,1,2,3,4,5]
        allowed=[1,1,1,0,1,1]
        front=selection((actor,[0,1,3,4,99,-1]),(other,[2,5]))
        back=selection((actor,[2,5]))
        self.assertEqual(visible_patch_ids(front,actor,labels,allowed),{1,4})
        self.assertEqual(visible_patch_ids(back,actor,labels,allowed),{2,5})
        self.assertEqual(visible_patch_ids(vtkSelection(),actor,labels,allowed),set())
        self.assertIsNone(visible_patch_ids(None,actor,labels,allowed))

    def test_view_filter_keeps_prior_checks_and_never_selects_other_faces(self):
        approved={1,2,3,4,5}
        checked={2,5}
        self.assertEqual(surface_list_state(approved,checked,{1,4,99}),[
            (1,"visible",True),(4,"visible",True),(2,"hidden",True),(5,"hidden",True),(3,"hidden",False)])
        self.assertEqual(surface_list_state(approved,checked,{3}),[
            (3,"visible",True),(2,"hidden",True),(5,"hidden",True),(1,"hidden",False),(4,"hidden",False)])
        self.assertEqual(checked,{2,5})
        self.assertTrue(all(shown for _,_,shown in surface_list_state(approved,checked,{3},True)))
        self.assertTrue(all(state=="unknown" and shown for _,state,shown in surface_list_state(approved,checked,None)))
        self.assertEqual({p for p,_,shown in surface_list_state(approved,checked,set()) if shown},checked)

    @unittest.skipUnless(os.environ.get("DISPLAY"),"Live OpenGL visibility test needs an X display")
    def test_live_camera_visibility_front_back_and_occlusion(self):
        # Run on the Ubuntu GUI host (or Xvfb with working OpenGL).
        import vtkmodules.vtkRenderingOpenGL2
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray,vtkPolyData,vtkDataObject
        from vtkmodules.vtkRenderingCore import (vtkActor,vtkPolyDataMapper,vtkRenderer,
            vtkRenderWindow,vtkHardwareSelector)
        points=vtkPoints(); cells=vtkCellArray()
        # Two overlapping triangles at different depths and one off-screen.
        for z,x in [(0.,0.),(1.,0.),(0.,20.)]:
            cells.InsertNextCell(3)
            for px,py in [(-1.,-1.),(1.,-1.),(0.,1.)]:
                cells.InsertCellPoint(points.InsertNextPoint(px+x,py,z))
        mesh=vtkPolyData(); mesh.SetPoints(points); mesh.SetPolys(cells)
        mapper=vtkPolyDataMapper(); mapper.SetInputData(mesh)
        actor=vtkActor(); actor.SetMapper(mapper)
        renderer=vtkRenderer(); renderer.AddActor(actor)
        window=vtkRenderWindow(); window.SetOffScreenRendering(True)
        window.SetSize(240,240); window.AddRenderer(renderer)
        camera=renderer.GetActiveCamera(); camera.ParallelProjectionOn()
        camera.SetParallelScale(1.5); camera.SetFocalPoint(0,0,.5); camera.SetViewUp(0,1,0)
        def detect(z,allowed):
            camera.SetPosition(0,0,z); renderer.ResetCameraClippingRange(); window.Render()
            selector=vtkHardwareSelector(); selector.SetRenderer(renderer)
            selector.SetFieldAssociation(vtkDataObject.FIELD_ASSOCIATION_CELLS)
            selector.SetArea(0,0,239,239)
            return visible_patch_ids(selector.Select(),actor,[10,20,30],allowed)
        try:
            self.assertEqual(detect(5,[1,1,1]),{20})
            self.assertEqual(detect(-5,[1,1,1]),{10})
            self.assertEqual(detect(5,[1,0,1]),set())  # excluded front still occludes
        finally:
            window.Finalize()

    def test_planar_geometry_and_native_record(self):
        result=generate(V,F,[4,4],[1,1],[4],PROFILE,5.,surface=Clear())
        self.assertEqual(len(result["strokes"]),3)
        self.assertAlmostEqual(result["pitch_mm"],23.3153829,places=5)
        for s in result["strokes"]:
            for p in s["points"]:
                np.testing.assert_allclose(p["nozzle"]-p["surface"],[0,0,50],atol=1e-9)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],[0,0,-1],atol=1e-9)
        transform=np.eye(4);transform[:3,3]=[1,2,3]
        records=route_records(result["strokes"],1000,transform,150)
        np.testing.assert_allclose(records[0]["nozzle_point_world"]-records[0]["nozzle_point_product"],[1,2,3])
        self.assertEqual(records[0]["surface_point_source"],"PICKED_SURFACE")
        self.assertFalse(records[0]["_hole_route"])
        combined=append_route_records(records,records,gap_s=.01)
        self.assertEqual(len(set(x["group_id"] for x in combined)),6)

    def test_exclusion_and_disconnected_patches(self):
        v=np.r_[V,V+[150,0,0]];f=np.r_[F,F+4]
        result=generate(v,f,[1,1,1,1],[1,1,0,0],[1],PROFILE,5.,surface=Clear())
        self.assertTrue(result["strokes"])
        self.assertTrue(all(p["surface"][0]<=100+1e-8 for s in result["strokes"] for p in s["points"]))
        result=generate(v,f,[1,1,1,1],[1,1,1,1],[1],PROFILE,5.,surface=Clear())
        for s in result["strokes"]:
            xs=[p["surface"][0] for p in s["points"]]
            self.assertTrue(max(xs)<=100+1e-8 or min(xs)>=150-1e-8)

    def test_connected_selection_never_includes_excluded_patch(self):
        self.assertEqual(connected_patches(1,patch_neighbors(F,[1,2],[1,1])),{1,2})
        self.assertEqual(connected_patches(1,patch_neighbors(F,[1,2],[1,0])),{1})

    def test_occlusion_splits_not_bridges(self):
        class Block(Clear):
            def visible(self,origin,targets): return [not 35<targets[0][0]<65]
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Block())
        self.assertGreater(result["rejected"]["occluded"],0)
        for s in result["strokes"]:
            xs=[p["surface"][0] for p in s["points"]]
            self.assertTrue(max(xs)<=35 or min(xs)>=65)

    def test_cylinder_surface_normals_and_exact_standoff(self):
        theta=np.linspace(0,2*np.pi,24,endpoint=False)
        ring=np.column_stack((30*np.cos(theta),30*np.sin(theta),np.zeros(24)))
        vertices=np.r_[ring,ring+[0,0,100]]
        faces=[]
        for i in range(24):
            j=(i+1)%24
            faces.extend(((i,j,j+24),(i,j+24,i+24)))
        faces=np.asarray(faces)
        result=generate(vertices,faces,np.ones(len(faces)),np.ones(len(faces),bool),
                        [1],PROFILE,5.,surface=Clear())
        self.assertTrue(result["strokes"])
        for stroke in result["strokes"]:
            for p in stroke["points"]:
                self.assertAlmostEqual(np.linalg.norm(p["nozzle"]-p["surface"]),50.)
                self.assertGreater(np.dot(p["normal"],p["surface"]*[1,1,0]),28.)
                np.testing.assert_allclose(Rotation.from_quat(p["quat"]).as_matrix()[:,2],-p["normal"],atol=1e-10)

    def test_standoff_minimum_unchanged(self):
        with self.assertRaisesRegex(ValueError,"50 mm"):
            generate(V,F,[1,1],[1,1],[1],dict(PROFILE,standoff_mm=49.),5.,surface=Clear())

    def test_fixed_world_x_per_robot_and_unresolved(self):
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,30.,surface=Clear())
        class Model:
            center=np.zeros(7)
            def solve(self,*args): return None
        product=np.eye(4);product[0,3]=.59
        robot2=np.eye(4);robot2[0,3]=1.
        observed=[]
        def solve(model,pos,orientation,seed,stop):
            observed.append(pos[0])
            return (seed,0.,0.,0.) if pos[0]>0 else None
        with patch("Standard_Workspace.fast_axial_solve",side_effect=solve):
            output=screen(Model(),result["strokes"],product,{"robot1":np.eye(4),"robot2":robot2,"robot3":np.eye(4)})
        self.assertTrue(all(s=="IK_CANDIDATE" for g in output["robot1"] for s in g))
        self.assertTrue(all(s=="UNRESOLVED" for g in output["robot2"] for s in g))
        self.assertTrue(any(x<0 for x in observed))

    def test_world_preview_preserves_pose_and_camera_in_mm(self):
        world=np.eye(4)
        world[:3,:3]=Rotation.from_euler("xyz",[126.2,17.,107.],degrees=True).as_matrix()
        world[:3,3]=[.59,.005,1.2]
        actor=world.copy()
        actor[:3,3]=[.1,.2,.3]  # scene translation differs from configured World
        local=np.array([[0.,0.,0.],[100.,20.,30.]])
        expected=local@world[:3,:3].T+world[:3,3]*1000.
        np.testing.assert_allclose(preview_world_points(local,world),expected)
        camera=dict(position=[.3,.7,.8],focal=[.1,.2,.3],up=[0,0,1],
                    parallel=True,parallel_scale=.4,angle=30.)
        mapped=preview_world_camera(camera,actor,1000.,world)
        np.testing.assert_allclose(mapped["position"],np.asarray(camera["position"])*1000+1000*(world[:3,3]-actor[:3,3]))
        np.testing.assert_allclose(mapped["focal"],world[:3,3]*1000)
        np.testing.assert_allclose(mapped["up"],[0,0,1],atol=1e-12)
        self.assertEqual(mapped["parallel_scale"],400.)
        self.assertTrue(mapped["parallel"])
        # The same source in millimetres produces the same preview.
        actor[:3,3]*=1000
        camera["position"]=np.asarray(camera["position"])*1000
        camera["focal"]=np.asarray(camera["focal"])*1000
        camera["parallel_scale"]=400.
        mapped_mm=preview_world_camera(camera,actor,1.,world)
        np.testing.assert_allclose(mapped_mm["position"],mapped["position"])

    def test_geometry_progress_does_not_change_route(self):
        messages=[]
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear(),progress=messages.append)
        expected=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())
        events=[json.loads(m[len(PROGRESS_PREFIX):]) for m in messages]
        self.assertEqual(events[0]["stage"],"geometry")
        self.assertIsNone(events[0]["done"])
        self.assertTrue(any(e["total"]==3 for e in events))
        self.assertEqual(events[-1]["done"],events[-1]["total"])
        for actual,original in zip(result["strokes"],expected["strokes"]):
            np.testing.assert_array_equal([p["nozzle"] for p in actual["points"]],
                                          [p["nozzle"] for p in original["points"]])

    def test_ik_progress_counts_including_untested(self):
        strokes=generate(V,F,[1,1],[1,1],[1],PROFILE,30.,surface=Clear())["strokes"]
        class Model:
            center=np.zeros(7)
            def solve(self,*args): return None
        messages=[]
        with patch("Standard_Workspace.fast_axial_solve",return_value=(np.zeros(7),0.,0.,0.)):
            output=screen(Model(),strokes,np.eye(4),{"robot1":np.eye(4),"robot2":np.eye(4)},progress=messages.append)
        events=[json.loads(m[len(PROGRESS_PREFIX):]) for m in messages]
        self.assertTrue(any("ROBOT1 (1/2)" in x["message"] for x in events))
        self.assertEqual(events[-1]["done"],events[-1]["total"])
        self.assertTrue(all(s=="IK_CANDIDATE" for g in output["robot2"] for s in g))
        messages.clear()
        output=screen(Model(),strokes,np.eye(4),{"robot1":np.eye(4)},budget_s=0.,progress=messages.append)
        self.assertTrue(all(s=="UNTESTED" for g in output["robot1"] for s in g))
        final=json.loads(messages[-1][len(PROGRESS_PREFIX):])
        self.assertIn("0/"+str(final["total"])+" tested",final["message"])

    def test_child_log_is_forwarded_while_process_runs(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            marker=Path(tmp)/"observed"
            # Wait for the parent's live progress callback before writing output.
            child.write_text("import sys,time,json,pathlib\n"
                "print('live model response',flush=True)\n"
                "marker=pathlib.Path("+repr(str(marker))+")\n"
                "deadline=time.monotonic()+3\n"
                "while not marker.exists() and time.monotonic()<deadline: time.sleep(.05)\n"
                "if not marker.exists(): sys.exit(2)\n"
                "request=json.load(open(sys.argv[1]))\n"
                "assert list(request['world_robots'])==['robot1'],request['world_robots']\n"
                "groups=[['IK_CANDIDATE']*len(s['points']) for s in request['strokes']]\n"
                "json.dump({'robot1':groups},open(sys.argv[2],'w'))\n")
            def callback(line):
                if line=="live model response": marker.touch()
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4),"robot2":np.eye(4),"robot3":np.eye(4)},
                    tmp,threading.Event(),progress_callback=callback)
            self.assertEqual(list(result["screen"]),["robot1"])
            self.assertEqual(result["geometry_filter"]["rejected"],0)
            self.assertTrue(marker.exists())

    def test_geometric_rejection_includes_tilt_and_legal_standoff(self):
        # Positive tool Z points toward target; no hard-coded robot dimensions.
        point=dict(nozzle=[550.,0.,0.],surface=[600.,0.,0.],
                   quat=Rotation.from_euler("y",90.,degrees=True).as_quat())
        reach=(np.zeros(3),.6,.0)
        self.assertFalse(standard_geometry_diagnostics(point,np.eye(4),reach,45.)["outside"])
        point["nozzle"]=[900.,0.,0.]; point["surface"]=[950.,0.,0.]
        self.assertTrue(standard_geometry_diagnostics(point,np.eye(4),reach,45.)["outside"])
        # A nominal pose may lie outside but a tilt can still rescue it.
        point=dict(nozzle=[610.,0.,0.],surface=[610.,0.,50.],quat=[0.,0.,0.,1.])
        self.assertTrue(standard_geometry_diagnostics(point,np.eye(4),reach,0.)["outside"])
        self.assertFalse(standard_geometry_diagnostics(point,np.eye(4),reach,45.)["outside"])
        base=np.eye(4); base[0,3]=-.3
        self.assertFalse(standard_geometry_diagnostics(point,base,reach,0.)["outside"])

    def test_geometry_rejects_even_when_ik_budget_expired(self):
        class Model:
            center=np.zeros(7)
            def solve(self,*args): raise AssertionError("expired IK must not run")
        points=[dict(nozzle=[10.,0.,0.],surface=[10.,0.,50.],quat=[0.,0.,0.,1.]),
                dict(nozzle=[900.,0.,0.],surface=[900.,0.,50.],quat=[0.,0.,0.,1.])]
        with patch("Standard_Workspace.hand_reach_bound",return_value=(np.zeros(3),.6,0.)):
            out=screen(Model(),[dict(patch_id=3,points=points)],np.eye(4),{"robot1":np.eye(4)},
                       budget_s=-1,geometry_filter=True)
        self.assertEqual(out["robot1"],[["UNTESTED","GEOMETRY_REJECTED"]])

    def test_pruning_splits_at_geometric_rejects_and_preserves_uncertainty(self):
        stroke=generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear())["strokes"][0]
        points=stroke["points"][:8]
        self.assertGreaterEqual(len(points),8)
        stroke=dict(stroke,points=points)
        groups=[["IK_CANDIDATE","UNRESOLVED","GEOMETRY_REJECTED","UNTESTED",
                 "UNRESOLVED","GEOMETRY_REJECTED","IK_CANDIDATE","GEOMETRY_REJECTED"]]
        kept,states,info=prune_geometric_rejections([stroke],groups,5.)
        self.assertEqual(states,[["IK_CANDIDATE","UNRESOLVED"],["UNTESTED","UNRESOLVED"]])
        self.assertIs(kept[0]["points"][1],points[1])
        self.assertIs(kept[1]["points"][0],points[3])
        self.assertEqual(info["rejected"],3)
        self.assertEqual(info["isolated"],1)
        self.assertEqual(info["by_patch"],{stroke["patch_id"]:3})
        self.assertEqual([s["control_indices"] for s in kept],[[0,1],[0,1]])

    def test_worker_recalculates_coverage_after_geometry_filter(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            child.write_text("import sys,json\n"
                "r=json.load(open(sys.argv[1]))\n"
                "g=[['GEOMETRY_REJECTED']*len(s['points']) for s in r['strokes']]\n"
                "json.dump({'robot1':g},open(sys.argv[2],'w'))\n")
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4)},tmp,threading.Event())
        self.assertGreater(result["geometry_filter"]["rejected"],0)
        self.assertGreater(result["geometry_filter"]["coverage_before_percent"],0.)
        self.assertEqual(result["coverage"]["after_percent"],0.)
        self.assertEqual(result["strokes"],[])
        self.assertEqual(result["screen"]["robot1"],[])
        self.assertEqual(result["patch_summary"][1]["groups"],0)

    def test_standard_worker_requires_selected_robot_pose(self):
        with self.assertRaisesRegex(ValueError,"selected supported robot pose"):
            generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                np.eye(4),{"robot2":np.eye(4)},Path("."),threading.Event())

    def test_robot2_screen_uses_only_the_selected_model(self):
        import sys
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            # Simulate the isolated launcher without launching ROS.
            (root/"Robot2_Analysis.py").write_text(
                "import sys,runpy\nscript=sys.argv.pop(1)\nrunpy.run_path(script,run_name='__main__')\n")
            (root/"Standard_Workspace.py").write_text(
                "import sys,json\n"
                "r=json.load(open(sys.argv[1]))\n"
                "assert list(r['world_robots'])==['robot2']\n"
                "assert r['world_robots']['robot2'][0][3]==0.25\n"
                "g=[['IK_CANDIDATE']*len(s['points']) for s in r['strokes']]\n"
                "json.dump({'robot2':g},open(sys.argv[2],'w'))\n")
            robot2=np.eye(4);robot2[0,3]=.25
            def command(_self,args):
                self.assertIn("Robot2_Analysis.py",args[2])
                return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4),"robot2":robot2,"robot3":np.eye(4)},
                    root,threading.Event(),robot_name="robot2")
            self.assertEqual(list(result["screen"]),["robot2"])

    def test_budget_cancel_and_vtk_visibility(self):
        with self.assertRaisesRegex(ValueError,"budget"):
            generate(V,F,[1,1],[1,1],[1],PROFILE,1.,surface=Clear(),max_points=2)
        def cancel(): raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            generate(V,F,[1,1],[1,1],[1],PROFILE,5.,surface=Clear(),cancel=cancel)
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        result=generate(V,F,[1,1],[1,1],[1],PROFILE,10.)
        self.assertTrue(result["strokes"])
