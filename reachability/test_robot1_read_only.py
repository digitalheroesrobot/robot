"""Regression tests for the shared read-only IK and ROS helpers and conveyor settings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock
import importlib.util
import tempfile
import types
import numpy as np
from Robot1_Read_Only import fast_axial_solve, read_ros_service

class ReadOnlyIKTests(unittest.TestCase):
    def test_fast_predictor_preserves_original_fk_tolerances(self):
        from test_axial_ik import make_model
        model=make_model()
        q=np.array([-.2,-.5,.2,.7,.1,.1,.2])
        position,rotation,_,_=model.fk(q)
        result=fast_axial_solve(model,position,rotation,q+.002,lambda:None)
        self.assertIsNotNone(result)
        actual,actual_rotation,_,_=model.fk(result[0])
        self.assertLessEqual(np.linalg.norm(actual-position),1e-5)
        self.assertLessEqual(np.linalg.norm(actual_rotation[:,2]-rotation[:,2]),1e-4)
        self.assertTrue(np.all(result[0]>=model.lower) and np.all(result[0]<=model.upper))


    def test_fast_predictor_does_not_accept_unreachable_pose(self):
        from test_axial_ik import make_model
        model=make_model()
        result=fast_axial_solve(model,np.array([10.,10.,10.]),np.eye(3),model.center,lambda:None)
        self.assertIsNone(result)


class ReadOnlyServiceTests(unittest.TestCase):
    @staticmethod
    def future(done=True,response=None,error=None):
        f=Mock()
        f.done.return_value=done
        f.exception.return_value=error
        f.result.return_value=response
        return f

    def test_timeout_then_success_cleans_pending_request(self):
        client=Mock()
        client.wait_for_service.return_value=True
        pending=self.future(False)
        response=object()
        client.call_async.side_effect=[pending,self.future(response=response)]
        spin=Mock()
        lines=[]
        result=read_ros_service(client,object(),spin,name="/move_group/get_parameters",
                                 stage="Robot description",timeouts=(10.,20.),log=lines.append)
        self.assertIs(result,response)
        client.remove_pending_request.assert_called_once_with(pending)
        pending.cancel.assert_called_once()
        self.assertEqual([c.kwargs["timeout_sec"] for c in spin.call_args_list],[10.,20.])
        self.assertIn("received",lines[-1])

    def test_persistent_timeout_fails_closed(self):
        client=Mock()
        client.wait_for_service.return_value=True
        client.call_async.side_effect=[self.future(False),self.future(False)]
        with self.assertRaisesRegex(RuntimeError,"Joint acceleration limits failed.*after 2 attempts"):
            read_ros_service(client,object(),Mock(),name="/move_group/get_parameters",
                             stage="Joint acceleration limits",timeouts=(1.,2.),log=lambda _:None)
        self.assertEqual(client.remove_pending_request.call_count,2)

    def test_unavailable_service_does_not_send_request(self):
        client=Mock()
        client.wait_for_service.return_value=False
        with self.assertRaisesRegex(RuntimeError,"service unavailable"):
            read_ros_service(client,object(),Mock(),name="/get_planning_scene",
                             stage="Current state",timeouts=(1.,2.),log=lambda _:None)
        client.call_async.assert_not_called()

    def test_service_exception_retries(self):
        client=Mock()
        client.wait_for_service.return_value=True
        response=object()
        client.call_async.side_effect=[self.future(error=RuntimeError("DDS error")),
                                      self.future(response=response)]
        self.assertIs(read_ros_service(client,object(),Mock(),name="/service",
                      stage="Read",timeouts=(1.,2.),log=lambda _:None),response)

class ConveyorSettingsTests(unittest.TestCase):
    def load_module(self):
        # The CI environment has no Qt; the settings parser/writer itself is pure.
        qt=types.ModuleType("PySide6.QtCore"); qt.Qt=object()
        gui=types.ModuleType("PySide6.QtGui"); gui.QKeyEvent=object
        widgets=types.ModuleType("PySide6.QtWidgets")
        for name in ("QDialog","QDoubleSpinBox","QFormLayout","QGridLayout","QGroupBox",
                     "QHBoxLayout","QLabel","QLineEdit","QMessageBox","QPushButton",
                     "QScrollArea","QStyle","QVBoxLayout","QWidget"):
            setattr(widgets,name,type(name,(),{}))
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/world_robot_settings.py"
        spec=importlib.util.spec_from_file_location("workspace_test_settings",path)
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"PySide6":types.ModuleType("PySide6"),
                        "PySide6.QtCore":qt,"PySide6.QtGui":gui,"PySide6.QtWidgets":widgets}):
            spec.loader.exec_module(module)
        return module

    def test_settings_legacy_defaults_and_roundtrip(self):
        m=self.load_module()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"settings.json"
            path.write_text('{"selected_robot":"robot1"}')
            cfg=m.load_world_robot_settings(path)
            self.assertEqual(m.workspace_motion_settings(cfg),dict(
                workspace_conveyor_speed_mm_s=30.,workspace_x_resolution_mm=5.,
                workspace_x_min_m=0.,workspace_x_max_m=5.1))
            cfg.update(workspace_conveyor_speed_mm_s=0.,workspace_x_resolution_mm=2.)
            m.save_world_robot_settings(path,cfg)
            self.assertEqual(m.load_world_robot_settings(path),cfg)

    def test_reject_inverted_bounds_and_nonfinite_speed(self):
        m=self.load_module()
        for settings in (dict(workspace_x_min_m=5.1,workspace_x_max_m=0),
                         dict(workspace_conveyor_speed_mm_s=float("nan")),
                         dict(workspace_conveyor_speed_mm_s=-1.)):
            with self.assertRaises(ValueError):
                m.workspace_motion_settings(settings)


if __name__=="__main__":
    unittest.main()

