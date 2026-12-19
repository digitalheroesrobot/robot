"""Exercise the actual viewer callbacks with a fake plotter/job (no Qt needed)."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from test_unconditional_csv_export import load_methods
from test_fast_paint_coverage import APP
from core.fast_paint_coverage import CoverageResult


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.job = Mock()
        self.job.thread.is_alive.return_value = False
        self.job.cancel.is_set.return_value = False
        self.factory = Mock(return_value=self.job)
        methods = load_methods(APP/"ui/viewer_3d.py",{
            "_clear_fast_coverage","_start_interactive_recorded_replay","_show_fast_coverage",
            "_advance_interactive_recorded_replay","_stop_interactive_recorded_replay",
            "_select_interactive_waypoint_from_input"},
            dict(np=np,CoverageJob=self.factory))
        viewer = type("Viewer",(),methods)()
        self.v=viewer
        viewer._interactive_recorded_replay_timer=Mock()
        viewer._fast_coverage_job=None
        viewer._fast_coverage_actor=None
        viewer._fast_coverage_base=None
        viewer._fast_coverage_result=None
        viewer._interactive_recorded_replay_timing={"safety_status":"SAFE"}
        viewer._interactive_spray_records=[dict(nozzle_point_product=[0.,0.,50.],
            spray_direction_product=[0.,0.,-1.],stroke_id=1,group_id=1,
            face_index=-1,_hole_route=True)]
        viewer.current_mesh=SimpleNamespace(vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
        viewer._interactive_spray_excluded_face_mask=np.array([False])
        viewer._get_source_mm_factor=lambda:1.
        viewer._interactive_spray_standoff=50.
        viewer._interactive_spray_cone_angle_deg=50.
        viewer._interactive_sprayer_profile={}
        viewer._robot_motion_settings={"waypoint_spacing_mm":5., "painting_speed_mm_s":150.}
        viewer._interactive_remove_selected_point_visuals=Mock()
        viewer._interactive_end_point_edit_mode=Mock()
        viewer._interactive_remove_live_actors=Mock()
        viewer.recorded_path_replay_button=Mock()
        viewer.recorded_path_stop_button=Mock()
        viewer.recorded_path_status_label=Mock()
        viewer.plotter=Mock()
        viewer._pose_actor=Mock()
        viewer._to_polydata=Mock(return_value=SimpleNamespace(cell_data={},Modified=Mock()))
        viewer._vtk_matrix_from_numpy=Mock()
        viewer._actor_matrix_array=lambda:np.eye(4)

    def test_hole_waypoint_starts_worker_and_copies_geometry(self):
        self.v._start_interactive_recorded_replay()
        snapshot=self.factory.call_args.kwargs
        self.assertTrue(snapshot["records"][0]["spray_on"])
        np.testing.assert_array_equal(snapshot["records"][0]["position_mm"],[0,0,50])
        self.v.current_mesh.vertices[:]=10.
        self.assertEqual(snapshot["vertices"].sum(),0.)
        self.v._interactive_recorded_replay_timer.start.assert_called_once()
        self.v.recorded_path_stop_button.setEnabled.assert_called_with(True)
        self.v.plotter.add_mesh.assert_not_called()

    def test_selecting_zero_gap_hole_uses_nominal_sprayer_geometry(self):
        v = self.v
        v._get_source_mm_factor = lambda: 1000.
        v._interactive_sprayer_profile = dict(standoff_mm=50., spray_cone_angle_deg=50.)
        v._transfer_sprayer_profile = dict(standoff_mm=75., spray_cone_angle_deg=40.)
        record = v._interactive_spray_records[0]
        record["nozzle_point_world"] = record["surface_point_world"] = [0., 0., .05]
        v.interactive_waypoint_index_spin = Mock()
        v.interactive_waypoint_index_spin.value.return_value = 1
        v._interactive_is_postfinish_point_editing = Mock(return_value=True)
        v._interactive_begin_point_edit_mode = Mock()
        v._sync_interactive_waypoint_index_input = Mock()
        v._interactive_show_selected_point = Mock()
        v._select_interactive_waypoint_from_input()
        self.assertEqual(v._interactive_spray_standoff, 0.)
        v._start_interactive_recorded_replay()
        snapshot = self.factory.call_args.kwargs
        self.assertEqual(snapshot["standoff_mm"], 75.)
        self.assertEqual(snapshot["cone_deg"], 40.)
        self.assertEqual(v._interactive_spray_standoff, 0.)

    def test_nonzero_edit_does_not_change_nominal_range_for_all_waypoints(self):
        self.v._interactive_sprayer_profile = {"standoff_mm": 50.}
        self.v._interactive_spray_standoff = 12.
        self.v._start_interactive_recorded_replay()
        self.assertEqual(self.factory.call_args.kwargs["standoff_mm"], 50.)

    def test_restart_after_edit_waits_for_old_worker_then_uses_latest_poses(self):
        v = self.v
        v._start_interactive_recorded_replay()
        self.job.thread.is_alive.return_value = True
        v._clear_fast_coverage()
        self.job.cancel.is_set.return_value = True
        v._interactive_spray_records[0]["nozzle_point_product"] = [12., 0., 50.]
        v._start_interactive_recorded_replay()
        self.assertTrue(v._fast_coverage_restart_pending)
        self.assertEqual(self.factory.call_count, 1)
        v._advance_interactive_recorded_replay()
        self.job.poll.assert_not_called()
        self.assertEqual(self.factory.call_count, 1)
        self.job.thread.is_alive.return_value = False
        new_job = Mock()
        self.factory.return_value = new_job
        v._advance_interactive_recorded_replay()
        self.assertFalse(v._fast_coverage_restart_pending)
        self.assertIs(v._fast_coverage_job, new_job)
        self.assertEqual(self.factory.call_count, 2)
        np.testing.assert_equal(self.factory.call_args.kwargs["records"][0]["position_mm"],
                                [12., 0., 50.])
        self.job.thread.join.assert_not_called()
        self.job.poll.assert_not_called()

    def test_stop_during_queued_restart_does_not_launch(self):
        v = self.v
        v._start_interactive_recorded_replay()
        self.job.thread.is_alive.return_value = True
        self.job.cancel.is_set.return_value = True
        v._start_interactive_recorded_replay()
        self.assertTrue(v._fast_coverage_restart_pending)
        v._stop_interactive_recorded_replay()
        self.assertFalse(v._fast_coverage_restart_pending)
        self.job.thread.is_alive.return_value = False
        v._advance_interactive_recorded_replay()
        self.assertEqual(self.factory.call_count, 1)
        self.job.poll.assert_not_called()

    def test_invalidation_while_restart_queued_discards_request_and_stale_messages(self):
        v = self.v
        v._start_interactive_recorded_replay()
        self.job.thread.is_alive.return_value = True
        self.job.cancel.is_set.return_value = True
        v._start_interactive_recorded_replay()
        v._clear_fast_coverage()
        self.assertFalse(v._fast_coverage_restart_pending)
        v._advance_interactive_recorded_replay()
        self.assertEqual(self.factory.call_count, 1)
        self.job.poll.assert_not_called()
        v.plotter.add_mesh.assert_not_called()

    def test_invalid_nominal_distance_has_explicit_message(self):
        self.v._interactive_sprayer_profile = {"standoff_mm": 0.}
        self.v._start_interactive_recorded_replay()
        self.factory.assert_not_called()
        self.assertIn("positive sprayer working distance",
                      self.v.recorded_path_status_label.setText.call_args.args[0])
        self.v.recorded_path_replay_button.setEnabled.assert_called_with(True)

    def test_missing_or_excluded_ordinary_face_is_not_simulated(self):
        self.v._interactive_spray_records[0]["_hole_route"]=False
        self.v._start_interactive_recorded_replay()
        self.factory.assert_not_called()
        self.assertIn("excluded face",self.v.recorded_path_status_label.setText.call_args.args[0])

    def test_progress_updates_one_actor_and_done_label_is_theoretical(self):
        self.v._start_interactive_recorded_replay()
        partial=CoverageResult(np.array([.5]),100.,50.,10,1,2,.1)
        final=CoverageResult(np.array([1.]),100.,100.,10,2,2,.2,False,True,5.)
        self.job.poll.side_effect=[("progress",partial),("done",final)]
        self.v._advance_interactive_recorded_replay()
        self.v._advance_interactive_recorded_replay()
        self.v.plotter.add_mesh.assert_called_once()
        self.v._pose_actor.SetVisibility.assert_called_with(False)
        label=self.v.recorded_path_status_label.setText.call_args.args[0]
        self.assertIn("100.00%",label)
        self.assertIn("geometric",label.lower())
        self.assertIn("not validated",label)
        self.v.recorded_path_stop_button.setEnabled.assert_called_with(False)
        self.v._clear_fast_coverage()
        self.v.plotter.remove_actor.assert_called_once()
        self.v._pose_actor.SetVisibility.assert_called_with(True)

    def test_stop_cancels_without_waiting_and_preserves_partial_report(self):
        self.v._start_interactive_recorded_replay()
        self.v._fast_coverage_result=CoverageResult(np.array([.5]),100.,50.,10,1,2,.1)
        self.v._stop_interactive_recorded_replay()
        self.job.cancel.set.assert_called_once()
        self.job.thread.join.assert_not_called()
        self.assertIn("50.00% partial",self.v.recorded_path_status_label.setText.call_args.args[0])

    def test_blocked_result_must_not_be_labeled_complete(self):
        self.v._start_interactive_recorded_replay()
        self.job.poll.return_value=("done",CoverageResult(np.array([0.]),100.,0.,10,0,2,.1,True))
        self.v._advance_interactive_recorded_replay()
        self.assertIn("COLLISION · PARTIAL",self.v.recorded_path_status_label.setText.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
