"""Persisted, bounded tilt setting; Qt is stubbed for offline tests."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import numpy as np
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class RobotTiltSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        widgets = types.ModuleType("PySide6.QtWidgets")
        for name in ("QDialog", "QDoubleSpinBox", "QFormLayout", "QHBoxLayout",
                     "QLabel", "QMessageBox", "QPushButton", "QVBoxLayout"):
            setattr(widgets, name, type(name, (), {}))
        spec = importlib.util.spec_from_file_location(
            "test_robot_arm_settings", ROOT / "openarmx-painting-robot/ui/robot_settings.py")
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"PySide6": types.ModuleType("PySide6"),
                                      "PySide6.QtWidgets": widgets}):
            spec.loader.exec_module(cls.module)

    def test_legacy_settings_default_to_existing_optional_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_settings.json"
            path.write_text('{"painting_speed_mm_s": 180, "waypoint_spacing_mm": 7}')
            settings = self.module.load_robot_settings(path)
            self.assertEqual(settings, dict(painting_speed_mm_s=180.,
                                            waypoint_spacing_mm=7.,
                                            fixed_x_max_tilt_deg=45.))

    def test_saved_tilt_roundtrips_without_changing_other_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_settings.json"
            for tilt in (10., 17.5, 30., 40., 45.):
                settings = dict(painting_speed_mm_s=180.,
                                waypoint_spacing_mm=7.,
                                fixed_x_max_tilt_deg=tilt)
                self.module.save_robot_settings(path, settings)
                self.assertEqual(self.module.load_robot_settings(path), settings)
                self.assertEqual(json.loads(path.read_text()), settings)

    def test_invalid_values_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_settings.json"
            for tilt in (9.99, 45.01, float("nan"), float("inf"), -1., None):
                settings = dict(painting_speed_mm_s=150.,
                                waypoint_spacing_mm=5.,
                                fixed_x_max_tilt_deg=tilt)
                with self.assertRaises((ValueError, TypeError)):
                    self.module.save_robot_settings(path, settings)
                path.write_text(json.dumps(settings))
                with self.assertRaises(RuntimeError):
                    self.module.load_robot_settings(path)

    def test_saved_setting_reaches_backend_without_changing_csv_or_conveyor(self):
        spec = importlib.util.spec_from_file_location(
            "test_tilt_bridge", ROOT / "openarmx-painting-robot/core/trajectory_reachability.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        records = [dict(nozzle_point_product=[0,0,0], surface_point_product=[0,0,50],
                        quaternion_product_xyzw=[0,0,0,1], group_id=1) for _ in range(2)]
        class Captured(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Main.py", "Config.py", "Cartesian_Analysis.py"):
                (root / name).touch()
            settings = dict(painting_speed_mm_s=150., waypoint_spacing_mm=5.,
                            fixed_x_max_tilt_deg=27.5)
            settings_path = root / "robot_settings.json"
            self.module.save_robot_settings(settings_path, settings)
            saved = self.module.fixed_x_tilt_limit(self.module.load_robot_settings(settings_path))
            def capture(command, **kwargs):
                self.assertIn("--fixed-x-filter", command)
                self.assertEqual(float(command[command.index("--fixed-x-max-tilt-deg")+1]), saved)
                raise Captured
            with patch.object(bridge.subprocess, "Popen", side_effect=capture):
                with self.assertRaises(Captured):
                    bridge.analyze_interactive_trajectory(records, np.eye(4), "mm", directory,
                        robot_product_transform=np.eye(4), working_distance_mm=50.,
                        product_world_x_m=.59, world_x_robot_direction=[1.,0.,0.],
                        fixed_x_filter=True, fixed_x_max_tilt_deg=saved)
                with self.assertRaises(ValueError):
                    bridge.analyze_interactive_trajectory(records, np.eye(4), "mm", directory,
                        fixed_x_filter=False, fixed_x_max_tilt_deg=saved)

    def test_fresh_settings_persist_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_settings.json"
            settings = self.module.load_robot_settings(path)
            self.assertTrue(path.exists())
            self.assertEqual(settings["fixed_x_max_tilt_deg"], 45.)
            self.assertEqual(json.loads(path.read_text()), settings)


if __name__ == "__main__":
    unittest.main()
