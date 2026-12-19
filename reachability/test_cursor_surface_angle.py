"""Live surface-angle math and a mouse-transparent overlay, without Qt/VTK."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from test_unconditional_csv_export import APP, load_methods


class Label:
    def __init__(self, parent=None):
        self.parent = parent
        self._text = ""
        self._x = self._y = 0
        self.visible = False
        self.setObjectName = Mock()
        self.setAttribute = Mock()
        self.setFocusPolicy = Mock()
        self.setStyleSheet = Mock()
        self.adjustSize = Mock()
        self.raise_ = Mock()

    def text(self):
        return self._text

    def setText(self, value):
        self._text = value

    def width(self):
        return 56

    def height(self):
        return 22

    def x(self):
        return self._x

    def y(self):
        return self._y

    def move(self, x, y):
        self._x, self._y = x, y

    def isVisible(self):
        return self.visible

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False


def point(x, y):
    return SimpleNamespace(x=lambda: x, y=lambda: y)


def pose(angle, **extra):
    a = math.radians(angle)
    return dict(spray_direction_world=[math.cos(a), 0., -math.sin(a)],
                surface_normal_world=[0., 0., 2.], **extra)


class CursorAngleTests(unittest.TestCase):
    def setUp(self):
        self.cursor = Mock()
        self.cursor.pos.return_value = point(20, 40)
        self.factory = Mock(side_effect=Label)
        self.qt = SimpleNamespace(WidgetAttribute=SimpleNamespace(WA_TransparentForMouseEvents=51),
                                  FocusPolicy=SimpleNamespace(NoFocus=0))
        methods = load_methods(APP / "ui/viewer_3d.py", {
            "_interactive_surface_incidence_angle", "_interactive_hide_cursor_angle",
            "_interactive_show_cursor_angle", "_interactive_update_surface_angle_indicator",
            "_update_interaction_mode_indicators", "_on_interactive_spray_leave",
        }, dict(np=np, math=math, QCursor=self.cursor, Qt=self.qt, QLabel=self.factory))
        v = self.viewer = type("Viewer", (), methods)()
        viewport = Mock()
        viewport.width.return_value = 200
        viewport.height.return_value = 140
        viewport.mapFromGlobal.side_effect = lambda pos: pos
        viewport.rect.return_value.contains.side_effect = lambda pos: (
            0 <= pos.x() < 200 and 0 <= pos.y() < 140)
        viewport.isVisible.return_value = True
        v.plotter = SimpleNamespace(interactor=viewport)
        v.spray_perpendicular_status = Label()
        v.spray_perpendicular_status.setText("SURFACE ANGLE: --")
        v._interactive_spray_active = True
        v._interactive_spray_mode = "spray"
        v._interactive_hole_circle_mode = False
        v._interactive_hole_circle_drawing = False
        v.camera_mode_status = Mock()
        v.paint_mode_status = Mock()

    def test_plane_angle_normal_grazing_oblique_and_backwards(self):
        calculate = self.viewer._interactive_surface_incidence_angle
        for desired in (90., 60., 30., 0., -30., -90.):
            with self.subTest(desired=desired):
                self.assertAlmostEqual(calculate(pose(desired)), desired, places=7)

    def test_normal_and_axis_scale_do_not_change_angle(self):
        p = pose(60.)
        p["surface_normal_world"] = [0.,0.,100.]
        p["spray_direction_world"] = np.asarray(p["spray_direction_world"])*17.
        self.assertAlmostEqual(self.viewer._interactive_surface_incidence_angle(p),60.)

    def test_label_reused_follows_mouse_and_switches_color(self):
        v = self.viewer
        v._interactive_update_surface_angle_indicator(pose(90.))
        indicator = v._interactive_cursor_angle_label
        self.assertEqual(indicator.text(),"90.0°")
        self.assertEqual((indicator.x(),indicator.y()),(35,58))
        self.assertIn("#65D68A",indicator.setStyleSheet.call_args.args[0])
        indicator.setAttribute.assert_called_once_with(51, True)
        indicator.setFocusPolicy.assert_called_once_with(0)
        self.assertIn("90.0°",v.spray_perpendicular_status.text())
        self.cursor.pos.return_value = point(40,60)
        v._interactive_update_surface_angle_indicator(pose(80.))
        self.assertEqual(indicator.text(),"80.0°")
        self.assertEqual((indicator.x(),indicator.y()),(55,78))
        self.assertIn("#E7C66A",indicator.setStyleSheet.call_args.args[0])
        v._interactive_update_surface_angle_indicator(pose(60.))
        self.assertIn("#FF8A75",indicator.setStyleSheet.call_args.args[0])
        self.factory.assert_called_once_with(v.plotter.interactor)
        self.assertTrue(indicator.isVisible())

    def test_viewport_edges_and_motion_without_restyle(self):
        v = self.viewer
        v._interactive_update_surface_angle_indicator(pose(90.))
        indicator = v._interactive_cursor_angle_label
        self.cursor.pos.return_value = point(195,135)
        v._interactive_update_surface_angle_indicator(pose(90.))
        self.assertEqual((indicator.x(),indicator.y()),(127,101))
        self.assertEqual(indicator.setStyleSheet.call_count,1)
        self.assertEqual(indicator.adjustSize.call_count,1)

    def test_invalid_and_nonphysical_surface_never_show_fabricated_angle(self):
        v = self.viewer
        for invalid in (None, pose(90.,_hole_route=True),
                        pose(90.,reference_surface="product_bounding_box"),
                        pose(90.,paintable=False),
                        dict(spray_direction_world=[0.,0.,0.],surface_normal_world=[0.,0.,1.]),
                        dict(spray_direction_world=[0.,0.,-1.],surface_normal_world=[0.,0.,float("nan")])):
            v._interactive_update_surface_angle_indicator(pose(90.))
            self.assertTrue(v._interactive_cursor_angle_label.isVisible())
            v._interactive_update_surface_angle_indicator(invalid)
            self.assertFalse(v._interactive_cursor_angle_label.isVisible())
            self.assertEqual(v.spray_perpendicular_status.text(),"SURFACE ANGLE: --")
        v._interactive_hole_circle_mode = True
        v._interactive_update_surface_angle_indicator(pose(90.))
        self.assertFalse(v._interactive_cursor_angle_label.isVisible())

    def test_leave_camera_and_inactive_hide_cursor(self):
        v = self.viewer
        v._interactive_update_surface_angle_indicator(pose(90.))
        self.cursor.pos.return_value = point(-1,0)
        v._interactive_update_surface_angle_indicator(pose(90.))
        self.assertFalse(v._interactive_cursor_angle_label.isVisible())
        self.cursor.pos.return_value = point(20,40)
        v._interactive_update_surface_angle_indicator(pose(90.))
        v._update_interaction_mode_indicators("camera")
        self.assertFalse(v._interactive_cursor_angle_label.isVisible())
        v._interactive_spray_active = False
        v._interactive_update_surface_angle_indicator(pose(90.))
        self.assertFalse(v._interactive_cursor_angle_label.isVisible())

    def test_pointer_leave_during_hole_gesture_does_not_leave_stale_label(self):
        v = self.viewer
        v._interactive_update_surface_angle_indicator(pose(90.))
        v._interactive_hole_circle_drawing = True
        v._on_interactive_spray_leave(None,None)
        self.assertFalse(v._interactive_cursor_angle_label.isVisible())
        self.assertTrue(v._interactive_hole_circle_drawing)


if __name__ == "__main__":
    unittest.main()
