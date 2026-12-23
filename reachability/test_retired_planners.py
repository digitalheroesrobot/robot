"""Headless checks for the retired planner cleanup and retained workflow."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "openarmx-painting-robot"


class PlannerCleanupTests(unittest.TestCase):
    def test_retired_actions_and_handlers_are_gone(self):
        main = ast.parse((APP / "app/main_window.py").read_text())
        attributes = {n.attr for n in ast.walk(main) if isinstance(n, ast.Attribute)}
        methods = {n.name for n in ast.walk(main) if isinstance(n, ast.FunctionDef)}
        for attr in ("open_conveyor_preview_button", "analyse_workspace_button",
                     "stop_workspace_button", "conveyor_assisted_button",
                     "conveyor_native_button", "hybrid_waypoints_button",
                     "dynamic_waypoints_button", "zone_waypoints_button",
                     "conveyor_overlay_button"):
            self.assertNotIn(attr, attributes)
        for method in ("_open_conveyor_preview", "_analyse_painting_workspace",
                       "_generate_conveyor_assisted_waypoints",
                       "_generate_conveyor_native_waypoints", "_remember_zone_feedback"):
            self.assertNotIn(method, methods)
        for method in ("_choose_atx_method", "_analyse_trajectory_x", "_load_atx_result",
                       "_optimize_side_surface", "_generate_standard_waypoints",
                       "_analyse_interactive_trajectory", "_analyse_fixed_x_trajectory",
                       "_analyse_trajectory_3", "_analyse_trajectory_4",
                       "_merge_at4_trajectories", "_finish_interactive_spray_path"):
            self.assertIn(method, methods)
        for attr in ("atx_button", "atx_load_button", "optimize_side_surface_button",
                     "standard_waypoints_button", "analyse_trajectory_2_button",
                     "analyse_trajectory_3_button", "analyse_trajectory_4_button",
                     "merge_at4_button"):
            self.assertIn(attr, attributes)

    def test_retired_modules_not_present(self):
        for name in ("conveyor_assisted", "conveyor_native", "conveyor_native_annular",
                     "conveyor_native_coverage", "conveyor_native_inverse_map",
                     "conveyor_native_model", "conveyor_native_workspace",
                     "conveyor_overlay", "conveyor_preview", "dynamic_waypoints",
                     "hybrid_waypoints", "painting_workspace", "painting_zone"):
            self.assertFalse((APP / "core" / (name + ".py")).exists(), name)
        for name in ("conveyor_assisted_dialog", "conveyor_native_dialog",
                     "conveyor_preview_dialog"):
            self.assertFalse((APP / "ui" / (name + ".py")).exists(), name)
        for name in ("Painting_Workspace", "Native_Model"):
            self.assertFalse((ROOT / "reachability" / (name + ".py")).exists(), name)

    def test_atx_worker_only_uses_atx_generator(self):
        main = ast.parse((APP / "app/main_window.py").read_text())
        method = next(n for n in ast.walk(main) if isinstance(n, ast.FunctionDef)
                      and n.name == "_analyse_trajectory_x")
        args = {arg.arg for arg in method.args.kwonlyargs}
        self.assertEqual(args, {"manual_records"})
        imports = {n.module for n in ast.walk(method) if isinstance(n, ast.ImportFrom)}
        self.assertIn("core.trajectory_x_pose", imports)
        self.assertNotIn("core.conveyor_native", imports)
        self.assertNotIn("core.conveyor_native_model", imports)
        literals = {n.value for n in ast.walk(method) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str)}
        self.assertIn("pose_x", literals)
        self.assertNotIn("dynamic_waypoints", literals)
