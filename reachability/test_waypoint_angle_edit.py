"""Exercise production angle edit callbacks without requiring Qt/VTK/ROS."""
import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
from test_unconditional_csv_export import APP, load_methods


def record(x=0., gap=50., hole=False):
    return dict(nozzle_point_world=np.array([x, 0., 30.]),
                surface_point_world=np.array([x, 0., 30.-gap]),
                surface_normal_world=np.array([0., 0., 1.]),
                spray_direction_world=np.array([0., 0., -1.]),
                stroke_id=0, group_id=1, face_index=-1 if hole else 0,
                _hole_route=hole, spray_on=True)


class AngleEditTests(unittest.TestCase):
    def setUp(self):
        self.mouse = SimpleNamespace(MiddleButton=2, LeftButton=1)
        self.events = SimpleNamespace(MouseButtonPress=1, MouseMove=2,
            MouseButtonRelease=3, FocusOut=4, UngrabMouse=5, WindowDeactivate=6,
            KeyPress=7, MouseButtonDblClick=8, Leave=9)
        self.app = Mock()
        self.app.mouseButtons.return_value = 0  # reproduce unreliable global state
        methods = load_methods(APP/"ui/viewer_3d.py", {
            "_interactive_can_step_waypoint_angle", "_sync_waypoint_angle_controls",
            "_interactive_step_waypoint_angle", "_interactive_begin_waypoint_angle_drag",
            "_interactive_finish_waypoint_angle_drag", "_on_interactive_spray_middle_press",
            "_on_interactive_spray_middle_release", "_interactive_rotate_from_pointer",
            "_rotate_spray_axis_from_middle_drag", "_interactive_rotate_spray_direction",
            "_interactive_spray_group_rotation_matrix", "_interactive_record_pose_for_edit",
            "_interactive_update_selected_record", "_interactive_pose_to_product_frame",
            "_interactive_product_rotation_matrix", "_interactive_pose_quaternion_from_direction",
            "_interactive_is_postfinish_point_editing", "_on_interactive_spray_mouse_move",
            "eventFilter",
        }, dict(np=np, math=math, time=time, Rotation=Rotation, QApplication=self.app,
                QEvent=SimpleNamespace(Type=self.events), Qt=SimpleNamespace(MouseButton=self.mouse)))
        v = self.viewer = type("Viewer", (), methods)()
        v._interactive_spray_active = False
        v._interactive_hole_circle_mode = False
        v._interactive_spray_records = [record(), record(100.)]
        v._interactive_selected_spray_point_index = 0
        v._interactive_selected_spray_point_indices = {0}
        v._interactive_spray_angle_dragging = False
        v._interactive_spray_point_drag_state = None
        v._interactive_recorded_replay_timer = Mock()
        v._interactive_recorded_replay_timer.isActive.return_value = False
        v._interactive_spray_transform = np.eye(4)
        v._interactive_route_control_groups = {}
        v._get_source_mm_factor = lambda: 1.
        v.working_distance_spin = Mock()
        v.interactive_waypoint_angle_step = Mock()
        v.interactive_waypoint_angle_step.value.return_value = 5.
        v._interactive_waypoint_angle_controls = Mock()
        v._interactive_begin_point_edit_mode = Mock()
        v._interactive_commit_pending_control_groups = Mock()
        v._optimize_interactive_recorded_path = Mock()
        v._refresh_interactive_recorded_path_actor = Mock()
        v._interactive_show_selected_point = Mock()
        v.spray_samples_changed = Mock()
        v.plotter = SimpleNamespace(interactor=object())

    def check_pose(self, waypoint, nozzle, gap, angle):
        r = waypoint
        np.testing.assert_allclose(r["nozzle_point_world"], nozzle)
        np.testing.assert_allclose(r["nozzle_point_product"], nozzle)
        np.testing.assert_allclose(np.linalg.norm(r["surface_point_world"]-nozzle), gap)
        d = r["spray_direction_world"]
        self.assertAlmostEqual(np.linalg.norm(d), 1.)
        self.assertAlmostEqual(math.degrees(math.acos(np.clip(d @ [0.,0.,-1.],-1.,1.))), angle)
        np.testing.assert_allclose(Rotation.from_quat(r["quaternion_product_xyzw"]).apply([0,0,1]),
                                   d, atol=1e-12)

    def test_precise_button_keeps_nozzle_fixed_and_updates_quaternion(self):
        v = self.viewer
        original = v._interactive_spray_records[0]["nozzle_point_world"].copy()
        other = v._interactive_spray_records[1]["spray_direction_world"].copy()
        self.assertTrue(v._interactive_step_waypoint_angle(1, 0))
        self.check_pose(v._interactive_spray_records[0], original, 50., 5.)
        np.testing.assert_equal(v._interactive_spray_records[1]["spray_direction_world"], other)
        v._interactive_commit_pending_control_groups.assert_called_once()
        v._optimize_interactive_recorded_path.assert_called_once_with(refresh_actor=False)
        v.spray_samples_changed.emit.assert_called_once()
        v._refresh_interactive_recorded_path_actor.assert_called_once()

    def test_precise_pitch_step_on_zero_gap_hole_keeps_reference_plane(self):
        v = self.viewer
        r = v._interactive_spray_records[0] = record(gap=0., hole=True)
        v.interactive_waypoint_angle_step.value.return_value = 0.5
        self.assertTrue(v._interactive_step_waypoint_angle(0,-1))
        self.check_pose(r, np.array([0.,0.,30.]), 0., 0.5)
        self.assertTrue(r["_hole_route"])

    def test_zero_gap_hole_rotate_vtk_without_global_button_state(self):
        v = self.viewer
        r = v._interactive_spray_records[0] = record(gap=0., hole=True)
        interactor = Mock()
        interactor.GetEventPosition.side_effect = [(50, 50), (100, 50)]
        self.assertEqual(v._on_interactive_spray_middle_press(interactor,None),1)
        v._on_interactive_spray_mouse_move(interactor,None)
        self.check_pose(r, np.array([0.,0.,30.]), 0., 10.)
        self.assertTrue(r["_hole_route"])
        self.assertTrue(v._interactive_spray_angle_dragging)
        self.app.mouseButtons.assert_not_called()
        self.assertEqual(v._on_interactive_spray_middle_release(interactor,None),1)
        self.assertFalse(v._interactive_spray_angle_dragging)
        v._interactive_commit_pending_control_groups.assert_called_once()

    def test_qt_press_move_release_bypasses_vtk_mouse_state(self):
        v = self.viewer
        def event(kind, x, y):
            return SimpleNamespace(type=lambda:kind,
                    button=lambda:self.mouse.MiddleButton,
                    position=lambda:SimpleNamespace(x=lambda:x,y=lambda:y))
        widget = v.plotter.interactor
        self.assertTrue(v.eventFilter(widget,event(self.events.MouseButtonPress,10,10)))
        self.assertTrue(v.eventFilter(widget,event(self.events.MouseMove,10,35)))
        self.assertTrue(v.eventFilter(widget,event(self.events.MouseButtonRelease,10,35)))
        self.check_pose(v._interactive_spray_records[0],np.array([0.,0.,30.]),50.,5.)
        self.assertFalse(v._interactive_spray_angle_dragging)
        v._interactive_commit_pending_control_groups.assert_called_once()

    def test_finish_is_idempotent(self):
        v = self.viewer
        self.assertTrue(v._interactive_begin_waypoint_angle_drag((0,0)))
        self.assertTrue(v._interactive_finish_waypoint_angle_drag())
        self.assertFalse(v._interactive_finish_waypoint_angle_drag())
        v._interactive_commit_pending_control_groups.assert_called_once()

    def test_buttons_disabled_for_multi_selection_off_markers_or_simulation(self):
        v = self.viewer
        v._interactive_selected_spray_point_indices = {0,1}
        v._sync_waypoint_angle_controls()
        v._interactive_waypoint_angle_controls.setEnabled.assert_called_with(False)
        self.assertFalse(v._interactive_step_waypoint_angle(1,0))
        v._interactive_selected_spray_point_indices = {0}
        v._interactive_spray_records[0]["spray_on"] = False
        self.assertFalse(v._interactive_step_waypoint_angle(1,0))
        v._interactive_spray_records[0]["spray_on"] = True
        v._interactive_recorded_replay_timer.isActive.return_value = True
        self.assertFalse(v._interactive_step_waypoint_angle(1,0))
        v._interactive_recorded_replay_timer.isActive.return_value = False
        v._sync_waypoint_angle_controls()
        v._interactive_waypoint_angle_controls.setEnabled.assert_called_with(True)
        v._interactive_commit_pending_control_groups.assert_not_called()

    def test_middle_button_retains_existing_multi_selection_pivot(self):
        v = self.viewer
        v._interactive_selected_spray_point_indices = {0,1}
        v._interactive_update_selected_records = Mock(return_value=True)
        self.assertTrue(v._interactive_begin_waypoint_angle_drag((0,0)))
        v._interactive_rotate_from_pointer((50,0))
        updates = v._interactive_update_selected_records.call_args.args[0]
        self.assertEqual(set(updates), {0,1})
        a,b = (updates[i]["nozzle_point_world"] for i in (0,1))
        np.testing.assert_allclose((a+b)/2,[50,0,30],atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(a-b),100.)


if __name__ == "__main__":
    unittest.main()
