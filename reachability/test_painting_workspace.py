"""Regression tests for the independent workspace scanner."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import importlib.util
import tempfile
import types
import numpy as np

from Painting_Workspace import Target, scan_group, grid, intervals, geometry_envelope
from test_conveyor_search import Model

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_workspace import workspace_request


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.model=Model()
        self.targets=[Target(1,.2,0,0,0,0,0,1,"1"),Target(2,.215,0,0,0,0,0,1,"1")]
        self.kw=dict(reference_x=.59,direction=[1.,0.,0.],speed=.03,paint_speed=.15,
                     spacing=.005,step=.005,x_limits=(.59,.615),budget_s=2.,candidate_budget_s=.1)
    def test_complete_group_speed_and_end_bound(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw)
        self.assertAlmostEqual(r["painting_time_s"],.1)
        self.assertAlmostEqual(r["conveyor_travel_m"],.003)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_min"],.59)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_max"],.61)
        self.assertAlmostEqual(r["numerical_intervals"][0]["finish_x_max"],.613)
        self.assertEqual(r["scene_validated_intervals"],[])
        self.assertEqual(r["kinematic_intervals"],r["dynamic_intervals"])
    def test_conveyor_speed_parameter_changes_end(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**{**self.kw,"speed":.06})
        self.assertAlmostEqual(r["conveyor_travel_m"],.006)
        self.assertAlmostEqual(r["numerical_intervals"][0]["start_x_max"],.605)
    def test_disjoint_intervals_do_not_bridge_failure(self):
        samples=[dict(x=.1,status="KINEMATIC_ONLY",margin=.1),
                 dict(x=.105,status="TIMEOUT"),
                 dict(x=.11,status="KINEMATIC_ONLY",margin=.1)]
        self.assertEqual([r["sample_count"] for r in intervals(samples,"KINEMATIC_ONLY",.03)],[1,1])
    def test_timeout_does_not_pass(self):
        def timeout(*a): raise TimeoutError()
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw,candidate_solver=timeout)
        self.assertEqual(r["status"],"SAMPLED_SCAN_INCOMPLETE")
        self.assertFalse(r["numerical_intervals"])
        self.assertFalse(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
    def test_scene_rejection_is_not_a_validated_interval(self):
        r=scan_group(self.model,self.targets,[.2],[1.],[1.],**self.kw,
                     validate_scene=lambda *a:False)
        self.assertFalse(r["scene_validated_intervals"])
        self.assertFalse(r["numerical_intervals"])
    def test_acceleration_screen(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def solve(*a):return [(np.array([v]),0.,0.,0.) for v in (.1,.11,.15)]
        r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw,candidate_solver=solve)
        self.assertTrue(all(s["status"]=="ACCELERATION_SCREEN_REJECTED" for s in r["samples"]))
        self.assertFalse(r["numerical_intervals"])
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(all(s["kinematic_status"]=="KINEMATIC_PASS" for s in r["samples"]))
    def test_velocity_does_not_hide_ik_interval(self):
        def solve(*a): return [(np.array([v]),0.,0.,0.) for v in (.1,.3)]
        r=scan_group(self.model,self.targets,[.2],[.1],[1.],**self.kw,candidate_solver=solve)
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(all(s["dynamic_status"]=="VELOCITY_SCREEN_REJECTED" for s in r["samples"]))
    def test_dynamic_retry_timeout_preserves_kinematic_interval(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def candidate(*a,dynamic_only=False):
            if dynamic_only: raise TimeoutError()
            return [(np.array([v]),0.,0.,0.) for v in (.1,.11,.15)], "KINEMATIC_ONLY"
        with patch("Painting_Workspace.workspace_candidate",side_effect=candidate):
            r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw)
        self.assertTrue(r["kinematic_intervals"])
        self.assertFalse(r["dynamic_intervals"])
        self.assertTrue(r["dynamic_search_incomplete"])
        self.assertTrue(all(s["dynamic_search_status"]=="ALTERNATIVES_TIMEOUT" for s in r["samples"]))
    def test_alternative_dynamic_branch_can_recover_pass(self):
        targets=self.targets+[Target(3,.230,0,0,0,0,0,1,"1")]
        def candidate(*a,dynamic_only=False):
            vals=(.1,.11,.12) if dynamic_only else (.1,.11,.15)
            return [(np.array([v]),0.,0.,0.) for v in vals], "KINEMATIC_ONLY"
        with patch("Painting_Workspace.workspace_candidate",side_effect=candidate):
            r=scan_group(self.model,targets,[.2],[1.],[.1],**self.kw)
        self.assertEqual(r["kinematic_intervals"][0]["sample_count"],r["dynamic_intervals"][0]["sample_count"])
        self.assertFalse(r["dynamic_search_incomplete"])
        self.assertTrue(all(s["dynamic_search_status"]=="ALTERNATIVE_FOUND" for s in r["samples"]))
    def test_level_specific_breaks_in_intervals(self):
        samples=[dict(x=.1,kinematic_status="KINEMATIC_PASS",dynamic_status="DYNAMIC_PASS",margin=.1),
                 dict(x=.105,kinematic_status="KINEMATIC_PASS",dynamic_status="ACCELERATION_SCREEN_REJECTED",margin=.1),
                 dict(x=.11,kinematic_status="KINEMATIC_PASS",dynamic_status="DYNAMIC_PASS",margin=.1)]
        self.assertEqual(len(intervals(samples,"KINEMATIC_PASS",.03,key="kinematic_status")),1)
        self.assertEqual(len(intervals(samples,"DYNAMIC_PASS",.03,key="dynamic_status")),2)
    def test_grid_aligned_to_current_product_pose(self):
        np.testing.assert_allclose(grid(.58,.60,.005,.59),[.58,.585,.59,.595,.60])
    def test_geometry_envelope_with_speed(self):
        a=geometry_envelope(self.model,self.targets,[0.,.1],np.array([1.,0.,0.]),.03,.59)
        b=geometry_envelope(self.model,self.targets,[0.,.1],np.array([1.,0.,0.]),.06,.59)
        self.assertAlmostEqual(a[1]-b[1],.003)
    def test_bridge_uses_only_drawn_points_and_world_pose(self):
        wr=np.diag([-1.,-1.,1.,1.]); wr[0,3]=.94
        wp=np.eye(4); wp[:3,3]=[.59,.2,.3]
        def rec(i,g): return dict(nozzle_point_product=[i,0,0],quaternion_product_xyzw=[0,0,0,1],
              surface_point_product=[i,0,50],group_id=g)
        records=[rec(0,1),rec(5,1),rec(10,2),rec(15,2)]
        request=workspace_request(records,"mm",wr,wp,dict(workspace_conveyor_speed_mm_s=30,
                 workspace_x_resolution_mm=5),150,5,x_limits=[0,5.1])
        self.assertEqual(request["direction"],[-1.,0.,0.])
        self.assertEqual([len(g) for g in request["groups"]],[2,2])
        self.assertAlmostEqual(request["groups"][0][0]["x"],.35)
        self.assertAlmostEqual(request["groups"][0][1]["x"],.345)
        self.assertEqual(request["x_limits"],[0,5.1])
        self.assertAlmostEqual(request["groups"][0][0]["y"],-.2)
        self.assertAlmostEqual(request["groups"][0][0]["z"],.3)
        self.assertEqual(records[1]["nozzle_point_product"],[5,0,0])
    def test_hole_insertion_plane_accepted_without_standoff_adjustment(self):
        rec=dict(nozzle_point_product=[0,0,0],quaternion_product_xyzw=[0,0,0,1],
                 surface_point_product=[0,0,0],group_id=1,_hole_route=True)
        motion=dict(workspace_conveyor_speed_mm_s=30,workspace_x_resolution_mm=5)
        request=workspace_request([rec,rec],"mm",np.eye(4),np.eye(4),motion,150,5)
        self.assertEqual(len(request["groups"][0]),2)
        with self.assertRaises(ValueError):
            workspace_request([{**rec,"_hole_route":False},rec],"mm",np.eye(4),np.eye(4),motion,150,5)

class WorkspaceSettingsTests(unittest.TestCase):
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
            cfg.update(workspace_conveyor_speed_mm_s=42.5,workspace_x_resolution_mm=2.)
            m.save_world_robot_settings(path,cfg)
            self.assertEqual(m.load_world_robot_settings(path),cfg)

    def test_reject_inverted_bounds_and_nonfinite_speed(self):
        m=self.load_module()
        for settings in (dict(workspace_x_min_m=5.1,workspace_x_max_m=0),
                         dict(workspace_conveyor_speed_mm_s=float("nan"))):
            with self.assertRaises(ValueError):
                m.workspace_motion_settings(settings)


if __name__=="__main__":
    unittest.main()
