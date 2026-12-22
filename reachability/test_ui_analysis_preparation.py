"""Headless checks of responsiveness changes; no robot or Qt render required."""
import copy
import unittest
from types import SimpleNamespace, MethodType
from unittest.mock import Mock
import numpy as np

from test_waypoint_ui_workflow import handler
from test_atx_anchor_recovery import fixture
from core.ui_analysis_preparation import prepare_atx_report, prepare_fixed_x_records
from core.atx_route_draft import select_sampled_groups
from core.atx_group_availability import group_availability
from core.atx_catalogue import context_signature
from core.conveyor_group_report import route_signature


class PreparationTests(unittest.TestCase):
    def test_preparation_keeps_exact_group_result_and_digest(self):
        catalogue, mesh = fixture()
        context = (*mesh, dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.),5.,45.)
        progress = Mock()
        result, selection, availability, signature = prepare_atx_report(
            lambda **_: catalogue, context, progress_callback=progress)
        self.assertIs(result, catalogue)
        self.assertEqual(selection, select_sampled_groups(catalogue))
        self.assertEqual(availability, group_availability(catalogue))
        self.assertEqual(signature, context_signature(*context))
        progress.assert_called_once()

    def test_fixed_x_preparation_retains_repeat_and_off_checks(self):
        records = [dict(group_id=1,stroke_id=0,nozzle_point_product=np.array([0.,0.,i]),
                        quaternion_product_xyzw=np.array([0.,0.,0.,1.]),_repeat_count=1)
                   for i in (0.,5.)]
        result, review, repeat, digest = prepare_fixed_x_records(copy.deepcopy(records),"mm")
        self.assertFalse(repeat)
        self.assertEqual(review,{})
        self.assertEqual(digest,route_signature(records))
        self.assertIsNot(result,records)
        for rec in records: rec["_repeat_count"]=2
        self.assertTrue(prepare_fixed_x_records(copy.deepcopy(records),"mm")[2])
        records[0]["spray_on"]=False
        with self.assertRaisesRegex(ValueError,"OFF"):
            prepare_fixed_x_records(records,"mm")

    def test_stale_preparation_does_not_dispatch(self):
        box = Mock(); resume = handler("app/main_window.py","_resume_fixed_x_preparation",QMessageBox=box)
        worker = SimpleNamespace(result=([],{},False,"digest"))
        mesh = object()
        window = SimpleNamespace(sender=lambda:worker,_worker=worker,current_mesh=mesh,coordinate_unit="mm",
            selected_robot="robot1",_at2_preparation_context=(mesh,"mm",("", "settings"),False),
            _finish_operation_ui=Mock(),_confirmed_x_snapshot=lambda:("changed","settings"),
            _analyse_interactive_trajectory=Mock())
        resume(window)
        window._analyse_interactive_trajectory.assert_not_called()
        box.warning.assert_called_once()
        window._worker=worker
        window._confirmed_x_snapshot=lambda:("digest","settings")
        resume(window)
        window._analyse_interactive_trajectory.assert_called_once_with(
            fixed_x=True,export_after=False,_prepared=worker.result)

    def test_logging_preserves_order_with_one_ui_update(self):
        timer=Mock()
        append=handler("app/main_window.py","_append_reachability_log",QTimer=timer)
        flush=handler("app/main_window.py","_flush_reachability_log")
        view=Mock()
        window=SimpleNamespace(_reachability_log_view=view)
        window._flush_reachability_log=MethodType(flush,window)
        append(window,"first")
        append(window,"second")
        view.appendPlainText.assert_not_called()
        timer.singleShot.assert_called_once()
        flush(window)
        view.appendPlainText.assert_called_once_with("first\nsecond")
        flush(window)
        self.assertEqual(view.appendPlainText.call_count,1)

    def test_old_thread_cannot_clear_new_worker(self):
        finished=handler("app/main_window.py","_on_worker_thread_finished")
        old,new=object(),object()
        window=SimpleNamespace(sender=lambda:old,_worker=new)
        finished(window)
        self.assertIs(window._worker,new)
        window.sender=lambda:new
        finished(window)
        self.assertIsNone(window._worker)

if __name__=="__main__":
    unittest.main()
