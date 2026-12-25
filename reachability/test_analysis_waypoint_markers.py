"""Test the real viewer's marker rendering calls without Qt/VTK installed."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from test_unconditional_csv_export import load_methods
from core.waypoint_display import UNANALYZED_COLOR,PASSED_COLOR,CORRECTED_COLOR,FAILED_COLOR,ROUTE_LINE_COLOR,ENDPOINT_COLOR,DYNAMIC_BLOCKED_COLOR

VIEWER = Path(__file__).resolve().parents[1] / "openarmx-painting-robot/ui/viewer_3d.py"


class PolyData:
    def __init__(self, points):
        self.points = np.asarray(points)
        self.arrays = {}

    def __setitem__(self, key, value):
        self.arrays[key] = value

    def glyph(self, **kwargs):
        return SimpleNamespace(data=self, orient=kwargs["orient"])


class Plotter:
    def __init__(self):
        self.meshes = []
        self.texts = []
        self.removed = []
        self.render = Mock()

    def add_mesh(self, mesh, **kwargs):
        actor = object()
        self.meshes.append((mesh, kwargs, actor))
        return actor

    def add_points(self, points, **kwargs):
        return self.add_mesh(PolyData(points),**kwargs)

    def add_text(self, text, **kwargs):
        actor = object()
        self.texts.append((text, kwargs, actor))
        return actor

    def remove_actor(self, actor, **kwargs):
        self.removed.append(actor)


def record(x, status="", stroke=1, control=True):
    return dict(stroke_id=stroke, nozzle_point_world=[x, 0., 0.],
                spray_direction_world=[0., 3., 4.], _reachability_status=status,
                _is_control_point=control,
                _reachability_original_nozzle_point_world=[x, 1., 0.],
                _reachability_original_quaternion_product_xyzw=[0., 0., 0., 1.])


class AnalysisMarkersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the actual production method with a recording plotter.
        pv = SimpleNamespace(PolyData=PolyData, Arrow=lambda **kw: kw,
                             Sphere=lambda **kw: kw)
        cls.viewer_type = type("Viewer", (), load_methods(
            VIEWER, {"_refresh_interactive_recorded_path_actor"}, dict(np=np, pv=pv)))

    def draw(self, records):
        viewer = self.viewer_type()
        viewer.plotter = Plotter()
        viewer._interactive_spray_records = records
        viewer._interactive_spray_sampling_spacing = 5.
        viewer._draw_transfer_previews = Mock()
        viewer._schedule_automatic_transfers = Mock()
        viewer.clear_transfer_previews = Mock()
        viewer._refresh_interactive_recorded_path_actor()
        return viewer

    def spray_glyphs(self, viewer):
        return [(mesh, props) for mesh, props, _ in viewer.plotter.meshes
                if getattr(mesh, "orient", None) == "spray_direction"]

    def test_mixed_route_has_one_corrected_spray_arrow_and_point_per_sample(self):
        records = [record(0, "ORIGINAL_REACHABLE"),
                   record(5, "CORRECTED_REACHABLE"),
                   record(10, "CORRECTED_REACHABLE", control=False),
                   record(15, "UNRESOLVED"),
                   record(20, "UNREACHABLE"),
                   record(25, "NOT_ANALYZED")]
        before = copy.deepcopy(records)
        viewer = self.draw(records)
        glyphs = self.spray_glyphs(viewer)
        expected={UNANALYZED_COLOR:[25.],PASSED_COLOR:[0.],CORRECTED_COLOR:[5.,10.],FAILED_COLOR:[15.,20.]}
        self.assertEqual(len(glyphs),4)
        for mesh,props in glyphs:
            np.testing.assert_array_equal(mesh.data.points[:,0],expected[props["color"]])
            np.testing.assert_allclose(mesh.data.arrays["spray_direction"],
                np.tile([0.,.6,.8],(len(mesh.data.points),1)))
        self.assertFalse(any(getattr(mesh,"orient",None)=="pose_axis" for mesh,_,_ in viewer.plotter.meshes))
        markers=[(mesh,props) for mesh,props,_ in viewer.plotter.meshes
                 if props.get("pickable") and "point_size" in props]
        positions=[x for mesh,_ in markers for x in mesh.points[:,0]]
        self.assertCountEqual(positions,[0.,5.,10.,15.,20.,25.])
        for color,points in expected.items():
            self.assertCountEqual([x for mesh,props in markers if props.get("color")==color
                for x in mesh.points[:,0]],points)
        self.assertEqual([props["point_size"] for _,props in markers
                          if props.get("color")==CORRECTED_COLOR],[15.,9.])
        # No extra non-pickable status overlays obscuring TCP points.
        self.assertFalse(any("point_size" in props and not props.get("pickable")
                             for _,props,_ in viewer.plotter.meshes))
        self.assertEqual(records, before)
        self.assertEqual(len(viewer.plotter.texts), 1)
        legend = viewer.plotter.texts[0][0]
        for text in ("BLUE · Passed (modified): 2", "GREEN · Passed (unchanged): 1",
                     "RED · Failed: 1", "RED · Unsolved (retained): 1",
                     "LIGHT YELLOW · Not analyzed: 1"):
            self.assertIn(text, legend)
        viewer._draw_transfer_previews.assert_called_once()

    def test_dynamic_failed_sections_have_orange_tcp_but_keep_geometric_arrows(self):
        records=[record(0,"ORIGINAL_REACHABLE"),record(5,"CORRECTED_REACHABLE"),
                 record(10,"ORIGINAL_REACHABLE"),record(15,"UNRESOLVED")]
        for r in records[:2]:
            r["_fixed_x_dynamic_status"]="GEOMETRY_ONLY"
        records[2]["_fixed_x_dynamic_status"]="PREFLIGHT_PASSED"
        viewer=self.draw(records)
        points=[(m,p) for m,p,_ in viewer.plotter.meshes if p.get("pickable") and "point_size" in p]
        self.assertCountEqual([x for m,p in points if p["color"]==DYNAMIC_BLOCKED_COLOR for x in m.points[:,0]],[0.,5.])
        self.assertCountEqual([x for m,p in points for x in m.points[:,0]],[0.,5.,10.,15.])
        self.assertCountEqual([x for m,p in self.spray_glyphs(viewer) if p["color"]==CORRECTED_COLOR for x in m.data.points[:,0]],[5.])
        self.assertIn("ORANGE TCP · Last dynamic preflight blocked (section): 2",viewer.plotter.texts[0][0])

    def test_analysis_maps_dynamic_source_rows_and_clears_stale_results(self):
        recs=[dict(record(x),quaternion_product_xyzw=[0.,0.,0.,1.],
                   _fixed_x_dynamic_status="GEOMETRY_ONLY") for x in (0.,5.,10.)]
        v=SimpleNamespace(_interactive_spray_records=recs,_actor_matrix_array=lambda:np.eye(4),
            _interactive_product_rotation_matrix=lambda m:m,_refresh_interactive_recorded_path_actor=Mock())
        apply=load_methods(VIEWER,{"apply_reachability_analysis"},dict(np=np))["apply_reachability_analysis"]
        result=dict(product_transform=np.eye(4),fixed_x_filter=True,
            results=[dict(index=i,status="PASS",corrected=False) for i in range(3)],
            fixed_x_dynamics=dict(sections=[dict(source_rows=[1,2],status="GEOMETRY_ONLY"),
                                            dict(source_rows=[3],status="PREFLIGHT_PASSED")]))
        apply(v,result)
        self.assertEqual([r["_fixed_x_dynamic_status"] for r in recs],
                         ["GEOMETRY_ONLY","GEOMETRY_ONLY","PREFLIGHT_PASSED"])
        self.assertTrue(all(r["_reachability_status"]=="ORIGINAL_REACHABLE" for r in recs))
        apply(v,{**result,"fixed_x_filter":False})
        self.assertTrue(all("_fixed_x_dynamic_status" not in r for r in recs))

    def test_all_corrected_singleton_remains_selectable_and_arrow_visible(self):
        viewer = self.draw([record(5, "CORRECTED_REACHABLE")])
        self.assertIsNotNone(viewer._interactive_spray_points_actor)
        glyphs = self.spray_glyphs(viewer)
        self.assertEqual(len(glyphs), 1)
        self.assertEqual(glyphs[0][1]["color"], CORRECTED_COLOR)
        np.testing.assert_array_equal(glyphs[0][0].data.points, [[5., 0., 0.]])

    def test_unanalysed_route_is_yellow_with_legend(self):
        viewer = self.draw([record(0), record(5)])
        self.assertIn("LIGHT YELLOW · Not analyzed: 2",viewer.plotter.texts[0][0])
        glyphs = self.spray_glyphs(viewer)
        self.assertEqual(len(glyphs), 1)
        self.assertEqual(glyphs[0][1]["color"], UNANALYZED_COLOR)
        self.assertEqual(len(glyphs[0][0].data.points), 2)

    def test_refresh_removes_previous_analysis_actors_and_legend(self):
        viewer = self.draw([record(0, "CORRECTED_REACHABLE"), record(5, "ORIGINAL_REACHABLE")])
        previous = list(viewer._interactive_spray_route_actors)
        viewer._interactive_spray_records = [record(0), record(5)]
        viewer._refresh_interactive_recorded_path_actor()
        self.assertCountEqual(viewer.plotter.removed, previous)
        self.assertTrue(set(previous).isdisjoint(viewer._interactive_spray_route_actors))

    def test_transfer_only_refresh_preserves_coverage_but_route_edit_invalidates(self):
        viewer = self.draw([record(0), record(5)])
        viewer._fast_coverage_actor = object()
        viewer._clear_fast_coverage = Mock()
        viewer._refresh_interactive_recorded_path_actor(invalidate_coverage=False)
        viewer._clear_fast_coverage.assert_not_called()
        viewer._refresh_interactive_recorded_path_actor()
        viewer._clear_fast_coverage.assert_called_once()

    def test_large_route_render_batches_without_dropping_waypoints_or_joining_groups(self):
        records=[record(float(i),stroke=i//100,control=(i%10==0)) for i in range(30000)]
        viewer=self.draw(records)
        paths=[mesh for mesh,props,_ in viewer.plotter.meshes if props.get("color")==ROUTE_LINE_COLOR and hasattr(mesh,"lines")]
        self.assertEqual(len(paths),1)
        np.testing.assert_array_equal(paths[0].points[:,0],np.arange(30000))
        cells=paths[0].lines.reshape(300,101)
        np.testing.assert_array_equal(cells[:,0],np.full(300,100))
        np.testing.assert_array_equal(cells[:,1:].ravel(),np.arange(30000))
        markers=[mesh for mesh,props,_ in viewer.plotter.meshes if props.get("pickable") and "point_size" in props]
        self.assertEqual(sum(len(mesh.points) for mesh in markers),30000)
        self.assertLessEqual(sum(len(mesh.data.points) for mesh,_ in self.spray_glyphs(viewer)),1000)
        self.assertLessEqual(len(viewer.plotter.meshes),8)
        self.assertTrue(all(props.get("render") is False for _,props,_ in viewer.plotter.meshes))
        viewer.plotter.render.assert_called_once()

    def test_large_mixed_route_preserves_global_arrow_budget(self):
        states=["","ORIGINAL_REACHABLE","CORRECTED_REACHABLE","UNRESOLVED"]
        records=[record(float(i),states[i%4],stroke=i//100) for i in range(12000)]
        viewer=self.draw(records)
        glyphs=self.spray_glyphs(viewer)
        self.assertEqual({props["color"] for _,props in glyphs},
            {UNANALYZED_COLOR,PASSED_COLOR,CORRECTED_COLOR,FAILED_COLOR})
        self.assertLessEqual(sum(len(mesh.data.points) for mesh,_ in glyphs),1000)
        self.assertEqual(sum(len(mesh.points) for mesh,props,_ in viewer.plotter.meshes
                            if props.get("pickable") and "point_size" in props),12000)

    def test_manual_drawing_preview_is_yellow(self):
        pv=SimpleNamespace(PolyData=PolyData,Arrow=lambda **kw:kw)
        fn=load_methods(VIEWER,{"_interactive_refresh_stroke_preview"},dict(np=np,pv=pv,math=math))
        viewer=type("Viewer",(),fn)()
        viewer.plotter=Plotter()
        viewer._interactive_remove_stroke_preview=Mock()
        viewer._interactive_route_generation_only=True
        viewer._interactive_spray_sampling_spacing=5.
        viewer._interactive_spray_stroke_preview_extra_actors=[]
        viewer._interactive_catmull_rom_point=lambda p0,p1,p2,p3,t:(1-t)*p1+t*p2
        viewer._interactive_spray_stroke_input_poses=[
            dict(surface_point_world=[x,0.,0.],nozzle_point_world=[x,0.,50.],spray_direction_world=[0.,0.,-1.])
            for x in (0.,10.)]
        viewer._interactive_refresh_stroke_preview()
        markers=[props for mesh,props,_ in viewer.plotter.meshes
                 if "point_size" in props or getattr(mesh,"orient",None)=="spray_direction"]
        self.assertGreaterEqual(len(markers),3)
        self.assertTrue(all(props.get("color")==UNANALYZED_COLOR for props in markers))

    def test_standard_generation_preview_is_yellow_before_trajectory_analysis(self):
        from core.standard_waypoints import preview_world_points
        path=VIEWER.with_name("standard_waypoints_dialog.py")
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="StandardWaypointReport")
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="refresh")
        namespace=dict(np=np,pv=SimpleNamespace(PolyData=PolyData),preview_world_points=preview_world_points)
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),namespace)
        viewer=type("Preview",(),{"refresh":namespace["refresh"]})()
        viewer.actors=[]; viewer.plot=Plotter(); viewer.world_product=np.eye(4)
        viewer.result={"strokes":[{"points":[{"surface":[0.,0.,0.]},{"surface":[5.,0.,0.]},
            {"surface":[10.,0.,0.]}],"control_indices":[0,1,2]}],
            "screen":{"robot1":[["IK_CANDIDATE","UNRESOLVED","UNTESTED"]]}}
        before=copy.deepcopy(viewer.result)
        viewer.refresh("robot1")
        points=[(mesh,props) for mesh,props,_ in viewer.plot.meshes if "point_size" in props]
        self.assertEqual(len(points),1)
        self.assertEqual(points[0][1]["color"],UNANALYZED_COLOR)
        self.assertEqual(len(points[0][0].points),3)
        self.assertEqual(viewer.result,before)

    def test_unchanged_analysis_always_has_legend(self):
        viewer = self.draw([record(0, "ORIGINAL_REACHABLE"), record(5, "ORIGINAL_REACHABLE")])
        self.assertIn("GREEN · Passed (unchanged): 2", viewer.plotter.texts[0][0])
        self.assertNotIn("BLUE", viewer.plotter.texts[0][0])


if __name__ == "__main__":
    unittest.main()
