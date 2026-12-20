"""Test the real viewer's marker rendering calls without Qt/VTK installed."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from test_unconditional_csv_export import load_methods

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
        cyan = [mesh for mesh, props in glyphs if props["color"] == "#00E5FF"]
        white = [mesh for mesh, props in glyphs if props["color"] == "#F5F5F5"]
        self.assertEqual(len(cyan), 1)
        np.testing.assert_array_equal(cyan[0].data.points[:, 0], [5., 10.])
        np.testing.assert_allclose(cyan[0].data.arrays["spray_direction"],
                                   [[0., .6, .8], [0., .6, .8]])
        np.testing.assert_array_equal(white[0].data.points[:, 0], [0., 15., 20., 25.])
        self.assertFalse(any(getattr(mesh, "orient", None) == "pose_axis"
                             or props.get("color") == "#FFB000"
                             for mesh, props, _ in viewer.plotter.meshes))
        markers = [(mesh, props) for mesh, props, _ in viewer.plotter.meshes
                   if props.get("pickable") and "point_size" in props]
        positions = [x for mesh, _ in markers for x in mesh.points[:, 0]]
        self.assertCountEqual(positions, [0., 5., 10., 15., 20., 25.])
        self.assertEqual([props["point_size"] for _, props in markers
                          if props.get("color") == "#00E5FF"], [15., 9.])
        self.assertEqual(records, before)
        self.assertEqual(len(viewer.plotter.texts), 1)
        legend = viewer.plotter.texts[0][0]
        for text in ("CYAN · Updated by analysis: 2", "GREEN · Unchanged: 1",
                     "BLACK · Failed: 1", "PURPLE · Unsolved (retained): 1",
                     "ROUTE COLOR · Not analysed: 1"):
            self.assertIn(text, legend)
        viewer._draw_transfer_previews.assert_called_once()

    def test_all_corrected_singleton_remains_selectable_and_arrow_visible(self):
        viewer = self.draw([record(5, "CORRECTED_REACHABLE")])
        self.assertIsNotNone(viewer._interactive_spray_points_actor)
        glyphs = self.spray_glyphs(viewer)
        self.assertEqual(len(glyphs), 1)
        self.assertEqual(glyphs[0][1]["color"], "#00E5FF")
        np.testing.assert_array_equal(glyphs[0][0].data.points, [[5., 0., 0.]])

    def test_unanalysed_route_retains_normal_arrows_and_no_legend(self):
        viewer = self.draw([record(0), record(5)])
        self.assertEqual(len(viewer.plotter.texts), 0)
        glyphs = self.spray_glyphs(viewer)
        self.assertEqual(len(glyphs), 1)
        self.assertEqual(glyphs[0][1]["color"], "#F5F5F5")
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
        paths=[mesh for mesh,props,_ in viewer.plotter.meshes if "scalars" in props and hasattr(mesh,"lines")]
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

    def test_unchanged_analysis_always_has_legend(self):
        viewer = self.draw([record(0, "ORIGINAL_REACHABLE"), record(5, "ORIGINAL_REACHABLE")])
        self.assertIn("GREEN · Unchanged: 2", viewer.plotter.texts[0][0])
        self.assertNotIn("CYAN", viewer.plotter.texts[0][0])


if __name__ == "__main__":
    unittest.main()
