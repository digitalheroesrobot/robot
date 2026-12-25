
from __future__ import annotations

import copy
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import pyvista as pv

from core.spray_coverage import (
    build_paintable_face_mask,
    calculate_area_weighted_coverage,
    is_line_of_sight_occluded,
    mark_sample_hits,
)
from core.coating_deposition import (
    calculate_cone_deposition_step,
    calculate_film_thickness_statistics,
)
from core.coating_process import coating_model_readiness
from core.coating_process import DEFAULT_COATING_PROCESS
from core.world_pose import build_cad_to_world_transform
from core.trajectory_csv_transform import transform_csv_rows, inverse_transform_pose
from core.fast_paint_coverage import CoverageJob
from core.spray_coverage_optimizer import (
    append_correction_strokes_to_trajectory,
    build_coverage_correction_plan,
)
from stages.trajectory_safety import aggregate_sample_safety_by_face

from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkFiltersGeneral import vtkOBBTree
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter

from PySide6.QtCore import QEvent, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QLabel,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QProgressBar,
    QColorDialog,
    QFileDialog,
    QInputDialog,
    QMessageBox,
)
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkPointPicker
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser


def _build_spray_footprint_overlay(
    mesh,
    nozzle_points,
    spray_directions,
    cone_angle_deg,
    rays_per_ring=72,
    radial_rings=(
        0.10, 0.20, 0.30, 0.40, 0.50,
        0.60, 0.70, 0.80, 0.90, 1.0,
    ),
    surface=None,
    locator=None,
):
    """Intersect each spray cone with the actual product mesh.

    The cone interior is sampled with dense concentric angular rings. Only
    first-hit mesh triangles are returned, so each overlay is a filled
    footprint on the product surface, not a free-space cone projection.
    The orange outline follows the boundary of the intersected mesh cells.
    """
    nozzles = np.asarray(nozzle_points, dtype=np.float64)
    directions = np.asarray(spray_directions, dtype=np.float64)
    if (
        nozzles.ndim != 2 or nozzles.shape[1] != 3
        or directions.shape != nozzles.shape or len(nozzles) == 0
    ):
        raise ValueError("Nozzle points and spray directions must be matching (N, 3) arrays.")
    if not np.all(np.isfinite(nozzles)) or not np.all(np.isfinite(directions)):
        raise ValueError("Spray footprint inputs must be finite.")
    if not np.isfinite(cone_angle_deg) or not 0.0 < cone_angle_deg < 179.0:
        raise ValueError("cone_angle_deg must be in (0, 179).")
    if int(rays_per_ring) < 8:
        raise ValueError("rays_per_ring must be at least 8.")

    # Reuse a prepared PyVista surface and VTK locator for interactive
    # cursor updates; building the spatial index on every mouse event is costly.
    if surface is None:
        if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
            raise TypeError("Product mesh must expose trimesh-style vertices and faces.")
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        mesh_faces = np.asarray(mesh.faces, dtype=np.int64)
        if (
            mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3
            or mesh_faces.ndim != 2 or mesh_faces.shape[1] != 3
            or len(mesh_vertices) == 0 or len(mesh_faces) == 0
        ):
            return []
        if (
            not np.all(np.isfinite(mesh_vertices))
            or np.any(mesh_faces < 0)
            or np.any(mesh_faces >= len(mesh_vertices))
        ):
            raise ValueError("Product mesh contains invalid vertices or triangle indices.")
        packed_faces = np.column_stack((
            np.full(len(mesh_faces), 3, dtype=np.int64),
            mesh_faces,
        )).ravel()
        surface = pv.PolyData(mesh_vertices, packed_faces).clean()
    if surface.n_cells == 0:
        return []
    bounds = np.asarray(surface.bounds, dtype=np.float64).reshape(3, 2)
    diagonal = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0]))
    if not np.isfinite(diagonal) or diagonal <= 1e-9:
        return []

    if locator is None:
        locator = vtkOBBTree()
        locator.SetDataSet(surface)
        locator.BuildLocator()
    half_angle = math.radians(float(cone_angle_deg)) * 0.5
    ray_length = diagonal * 4.0
    ray_count = int(rays_per_ring)
    ring_values = tuple(float(v) for v in radial_rings)
    if any(not 0.0 < value <= 1.0 for value in ring_values):
        raise ValueError("radial_rings values must be in (0, 1].")

    footprints = []
    for nozzle, axis in zip(nozzles, directions):
        axis_length = float(np.linalg.norm(axis))
        if axis_length <= 1e-12:
            footprints.append((pv.PolyData(), pv.PolyData()))
            continue
        axis = axis / axis_length

        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(reference, axis))) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])
        tangent_u = np.cross(axis, reference)
        tangent_u /= max(float(np.linalg.norm(tangent_u)), 1e-12)
        tangent_v = np.cross(axis, tangent_u)
        tangent_v /= max(float(np.linalg.norm(tangent_v)), 1e-12)

        hit_cell_ids = set()
        ray_directions = [axis]
        for radial_fraction in ring_values:
            theta = half_angle * radial_fraction
            for ray_index in range(ray_count):
                phi = 2.0 * math.pi * ray_index / ray_count
                radial = math.cos(phi) * tangent_u + math.sin(phi) * tangent_v
                ray = math.cos(theta) * axis + math.sin(theta) * radial
                ray_directions.append(ray / np.linalg.norm(ray))

        for ray in ray_directions:
            endpoint = nozzle + ray * ray_length
            intersections = vtkPoints()
            intersected_cells = vtkIdList()
            hit = locator.IntersectWithLine(
                nozzle.tolist(), endpoint.tolist(), intersections, intersected_cells
            )
            if not hit or intersected_cells.GetNumberOfIds() == 0:
                continue
            # Use only the first surface encountered by this cone ray.
            nearest_index = 0
            nearest_distance = float("inf")
            for hit_index in range(intersected_cells.GetNumberOfIds()):
                hit_point = np.asarray(intersections.GetPoint(hit_index), dtype=np.float64)
                distance = float(np.dot(hit_point - nozzle, hit_point - nozzle))
                if distance < nearest_distance:
                    nearest_distance = distance
                    nearest_index = hit_index
            cell_id = int(intersected_cells.GetId(nearest_index))
            if 0 <= cell_id < surface.n_cells:
                hit_cell_ids.add(cell_id)

        if not hit_cell_ids:
            footprints.append((pv.PolyData(), pv.PolyData()))
            continue

        hit_ids = np.asarray(sorted(hit_cell_ids), dtype=np.int64)
        # Preserve the exact source triangle IDs for the persistent coating field.
        patch = surface.extract_cells(hit_ids)
        patch.cell_data["InteractiveOriginalCellId"] = hit_ids
        boundary = patch.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False,
        )
        footprints.append((patch, boundary))

    return footprints

# ============================================================
# UNIT CONFIGURATION
# ============================================================

MM_PER_UNIT = {
    "mm": 1.0,
    "millimeter": 1.0,
    "millimeters": 1.0,
    "cm": 10.0,
    "centimeter": 10.0,
    "centimeters": 10.0,
    "m": 1000.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
}

DISPLAY_UNITS = ("mm", "cm", "m", "in", "ft")

# Interactive spray working-distance limits controlled by the mouse wheel.
# The distance is always represented in millimetres in the UI.
INTERACTIVE_SPRAY_MIN_STANDOFF_MM = 10.0
INTERACTIVE_SPRAY_MAX_STANDOFF_MM = 500.0
INTERACTIVE_SPRAY_WHEEL_STEP_MM = 5.0

FACE_EXCLUDED = 0
FACE_PAINTABLE_CANDIDATE = 1
FACE_REQUIRES_INSPECTION = 2
FACE_INVALID = 3

CLASSIFICATION_COLORS = [
    "#59636B",
    "#00E676",
    "#FFD740",
    "#FF5252",
]

# ============================================================
# BRIGHT PATCH PALETTE
# ============================================================

# High-luminance colors remain distinguishable against the dark viewport.
PATCH_COLORS = [
    "#00E5FF",  # bright cyan
    "#FF4DFF",  # vivid magenta
    "#A8FF00",  # electric lime
    "#FFB000",  # amber
    "#40A9FF",  # bright blue
    "#FF5C8A",  # pink
    "#00F5A0",  # mint green
    "#B388FF",  # violet
    "#FFF04A",  # luminous yellow
    "#FF784F",  # coral
    "#4DFFE1",  # turquoise
    "#E6FF4D",  # chartreuse
]

MAX_DIRECTION_ARROWS = 300

# Continuous film-thickness palette used by the viewport legend.
FILM_THICKNESS_COLOR_HEX = (
    "#A8A8A8", "#2D69DC", "#00BEE6", "#00BE6E", "#FFCD2D", "#EB372D"
)


def map_film_thickness_to_rgb(thickness_um, target_um):
    """Map film thickness continuously so even the first spray pass is visible.

    The previous 25%-wide discrete bands made every deposit below 12.5 um
    look exactly like an unpainted surface for a 50 um target. A continuous
    ramp now exposes early wetting and gradual coat build-up without changing
    the underlying physical thickness field.
    """
    values = np.asarray(thickness_um, dtype=np.float64)
    target = float(target_um)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_um must be finite and positive.")
    if not np.all(np.isfinite(values)):
        raise ValueError("thickness_um must contain only finite values.")

    ratio = np.maximum(values / target, 0.0)
    # Dense low-thickness knots are intentional: the first few micrometres
    # must be visible rather than hidden in a large unpainted color band.
    knots = np.asarray(
        [0.0, 0.005, 0.02, 0.05, 0.25, 0.50, 0.75, 1.0, 1.5],
        dtype=np.float64,
    )
    palette = np.asarray(
        [
            [168, 168, 168],  # untouched CAD surface
            [145, 155, 170],  # trace wetting
            [105, 130, 175],  # thin initial coat
            [45, 105, 220],   # visible blue coat
            [0, 190, 230],
            [0, 190, 110],
            [125, 205, 55],
            [255, 205, 45],
            [235, 55, 45],
        ],
        dtype=np.float64,
    )
    flat = np.clip(ratio.reshape(-1), knots[0], knots[-1])
    channels = [
        np.interp(flat, knots, palette[:, channel])
        for channel in range(3)
    ]
    rgb = np.stack(channels, axis=1).reshape(values.shape + (3,))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


class ProductViewer(QWidget):

    robot_selection_changed = Signal(str)
    pose_confirmed = Signal(dict)
    product_transform_changed = Signal(object)
    patch_selected = Signal(int)
    route_readiness_changed = Signal(bool)
    spray_samples_changed = Signal()
    hole_insertion_depth_changed = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_mesh = None
        self.patch_labels = None
        self.face_status_labels = None
        self.trajectory_face_patch_labels = None
        self.trajectory_data = None
        self.trajectory_path_statistics = {}
        self.trajectory_validation = {}
        self._playback_spray_actor = None
        self._playback_spray_polydata = None
        self._playback_spray_sheet_actor = None
        self.face_surface_types = None

        # Currently selected Stage 2 surface patch.
        self.selected_patch_id = None
        self.hole_candidates = []
        self.hole_candidates = []
        self.hook_diameter_mm = 4.5
        self.hole_clearance_mm = 1.0
        self.hole_info_visible = False
        self._hole_overlay_actors = []

        self.display_mode = "product"

        self.source_unit = "unknown"
        self.display_unit = "mm"

        self.source_origin = np.zeros(3, dtype=float)
        self.rotation_pivot = np.zeros(3, dtype=float)
        self.product_center_pivot = np.zeros(3, dtype=float)
        self.hook_length_source_units = 0.0
        self.selected_hook_point_cad = None
        self.hook_world_position = None
        self._hook_pick_active = False

        # Product orientation is applied in the fixed Control Station World frame.
        # The STEP CAD origin is the rotation pivot; source CAD geometry is immutable.
        self._pose_actor = None
        self._world_orientation_widget = None
        self._world_orientation_axes = None
        self._cad_axes_actor = None
        self._attitude_text_actor = None
        # Display-only bounds; operator must set actual work-cell extents.
        self.workspace_dimensions = np.array([1000.0, 1000.0, 1000.0], dtype=float)

        self.source_to_view_transform = np.eye(4, dtype=float)
        self.view_to_source_transform = np.eye(4, dtype=float)

        # Compatibility field: source-coordinate spacing, not always mm.
        self.grid_spacing_mm = 10.0
        self.grid_spacing_coordinate_units = 10.0

        # Stage 3 starts with the product surface only.
        # Surface filters stay enabled so the complete product remains visible;
        # all trajectory overlays are opt-in and can be enabled one at a time.
        self.trajectory_visibility = {
            # Show both surface classes by default; users can toggle either one.
            "planar": True,
            "curved": True,
            "nozzle": False,
            "arrows": False,
            "paths": True,
            "samples": True,
            "footprints": True,
            "frames": False,
            "safety": False,
        }
        self.trajectory_product_transform = np.eye(4, dtype=float)
        self._last_product_transform = np.eye(4, dtype=float)
        self._selected_robot_name = "robot1"
        self._robot_product_transform = None

        # Stage 3 sequential trajectory playback state.
        self._playback_index = 0
        self._playback_elapsed_s = 0.0
        self._playback_wall_elapsed_s = 0.0
        self._playback_wall_started_at = None
        self._playback_finished = False
        self._playback_last_path_render_index = -1
        self._playback_path_actor = None
        self._playback_nozzle_actor = None
        self._playback_gun_actors = []
        self._playback_cache = None
        self._correction_preview_appended = False
        self._trajectory_paint_color_hex = None
        self._trajectory_surface_polydata = None
        self._trajectory_surface_face_mask = None
        self._trajectory_surface_base_rgb = None
        self._trajectory_surface_base_alpha = None
        self.trajectory_safety = {}
        self._trajectory_safety_actor = None
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(100)
        self._playback_timer.timeout.connect(self._advance_trajectory_playback)

        self.plotter = QtInteractor(self)
        # Catch Qt's native double-click event before VTK's active spray
        # interactor style can consume it.
        self.plotter.interactor.installEventFilter(self)

        # Direct single-click picking of the original mesh triangles.
        # This avoids PyVista's area-selection interaction, which can
        # conflict with the viewer's normal camera mouse controls.
        self._patch_cell_picker = vtkCellPicker()
        self._patch_cell_picker.SetTolerance(0.0005)
        self._patch_mouse_press_position = None
        interactor = self.plotter.iren.interactor
        self._patch_press_observer_id = interactor.AddObserver(
            "LeftButtonPressEvent",
            self._on_patch_mouse_press,
            1.0,
        )
        self._patch_release_observer_id = interactor.AddObserver(
            "LeftButtonReleaseEvent",
            self._on_patch_mouse_release,
            1.0,
        )

        # Interactive spray-path input. Spray input owns the viewport
        # throughout the session; there is no camera/spray mode switch.
        self._interactive_spray_active = False
        # True while editing/creating a route: keep spray geometry previews,
        # but defer all coating deposition and surface-color rendering.
        self._interactive_route_generation_only = False
        self._interactive_spray_mode = "camera"
        self._interactive_spray_recording = False
        self._interactive_spray_standoff = 0.0
        self._interactive_spray_cone_angle_deg = 0.0
        self._interactive_spray_transform = np.eye(4, dtype=float)
        self._interactive_spray_transform_inverse = np.eye(4, dtype=float)
        self._interactive_mesh_vertices = None
        self._interactive_mesh_faces = None
        self._interactive_mesh_face_normals = None
        self._interactive_mesh_face_areas = None
        self._interactive_mesh_face_centroids = None
        self._interactive_mesh_diagonal = 0.0
        # Stable plane normals are cached only for the active spray session.
        # STEP planes are keyed by their source B-Rep face; mesh-only planes
        # are cached by normal and plane offset.
        self._interactive_planar_normal_cache = []
        self._interactive_step_planar_normal_cache = {}
        self._interactive_spray_latest_pose = None
        self._interactive_spray_records = []
        self._transfer_previews = {}
        self._transfer_preview_actors = []
        self._transfer_preview_context = None
        self._transfer_job = None
        self._automatic_transfer_timer = QTimer(self)
        self._automatic_transfer_timer.setSingleShot(True)
        self._automatic_transfer_timer.timeout.connect(self._generate_automatic_transfer_previews)
        # Route control poses are collected one surface click at a time.
        # Final route poses are generated only after an explicit GROUP SAVE.
        self._interactive_spray_stroke_input_poses = []
        self._interactive_spray_stroke_preview_actor = None
        self._interactive_spray_stroke_control_actor = None
        self._interactive_spray_stroke_preview_extra_actors = []
        self._interactive_completed_stroke_preview_actors = []
        # Undo history contains only newly drawn raw route strokes.
        # Existing strokes loaded with ADD EXISTING are never added here.
        self._interactive_route_undo_stack = []
        self._interactive_spray_display_mode = "thickness"
        self._interactive_recorded_replay_index = 0
        self._interactive_recorded_replay_actor = None
        self._interactive_recorded_replay_timeline = []
        self._interactive_recorded_replay_end_times = np.empty(0, dtype=np.float64)
        self._interactive_recorded_replay_started_at = None
        self._interactive_recorded_replay_timing = None
        self._robot_motion_settings = {
            "painting_speed_mm_s": 150.0,
            "at2_min_paint_speed_mm_s": 20.0,
            "waypoint_spacing_mm": 5.0,
        }
        self._interactive_spray_path_actor = None
        self._interactive_spray_route_actors = []
        self._recorded_group_highlight_id = None
        self._recorded_group_highlight_actor = None
        self._interactive_spray_points_actor = None
        self._interactive_spray_point_picker = vtkPointPicker()
        # VTK tolerance is a fraction of the viewport diagonal; keep the
        # broad-phase search small and apply a strict pixel-distance check below.
        self._interactive_spray_point_picker.SetTolerance(0.005)
        self._interactive_selected_spray_point_index = None
        self._interactive_selected_spray_point_indices = set()
        self._interactive_spray_selection_anchor_index = None
        self._interactive_spray_multi_selection_actor = None
        self._interactive_deleted_point_undo_stack = []
        self._interactive_spray_edit_gun_actors = []
        self._interactive_spray_edit_marker_actor = None
        self._interactive_spray_point_drag_state = None
        # H mode places one spray point inside a bore; wheel adjusts insertion
        # depth and a double-click commits the current nozzle pose.
        self._interactive_hole_circle_mode = False
        self._interactive_hole_circle_drawing = False
        self._interactive_hole_circle_auto_generated = False
        self._interactive_hole_circle_center_world = None
        self._interactive_hole_circle_axis_world = None
        self._interactive_hole_circle_basis_u = None
        self._interactive_hole_circle_basis_v = None
        self._interactive_hole_circle_radius = None
        self._interactive_hole_circle_start_angle = None
        self._interactive_hole_circle_last_angle = None
        self._interactive_hole_circle_total_angle = 0.0
        self._interactive_hole_circle_raw_angles = []
        self._interactive_hole_circle_preview_actor = None
        self._interactive_hole_circle_invalid_actor = None
        self._interactive_point_edit_saved_style = None
        self._interactive_point_edit_saved_style_enabled = False
        self._interactive_point_edit_input_style = None
        self._interactive_recorded_replay_timer = QTimer(self)
        self._interactive_recorded_replay_timer.setInterval(150)
        self._fast_coverage_job = None
        self._fast_coverage_restart_pending = False
        self._fast_coverage_actor = None
        self._fast_coverage_base = None
        self._fast_coverage_result = None
        self._interactive_recorded_replay_timer.timeout.connect(
            self._advance_interactive_recorded_replay
        )
        self._interactive_spray_stroke_id = -1
        self._interactive_spray_surface = None
        self._interactive_spray_locator = None
        # Persistent coating state: one per-face field, never one coincident
        # transparent VTK actor per mouse sample.
        self._interactive_spray_painted_actors = []
        self._interactive_spray_face_thickness_um = None
        self._interactive_spray_surface_field = None
        # Preserve the saved route coating separately from verification replay.
        # Simulation starts from bare metal, but returning to route editing must
        # restore the coating state that belongs to the recorded route.
        self._interactive_saved_route_face_thickness_um = None
        self._interactive_saved_route_surface_field = None
        self._interactive_spray_texture_actors = {}
        self._interactive_spray_texture_layout = {}
        self._interactive_spray_texture_objects = {}
        self._interactive_spray_excluded_overlay_actor = None
        self._interactive_spray_dirty_face_ids = set()
        self._interactive_spray_base_opacity = None
        self._interactive_spray_face_area_mm2 = None
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_start_timestamp = None
        self._interactive_spray_paint_footprint_angle_deg = 0.0
        self._interactive_spray_gun_actors = []
        self._interactive_spray_gun_collision = False
        self._interactive_spray_collision_filter = None
        self._interactive_spray_paint_target_um = 50.0
        self._interactive_spray_paint_state_dirty = False
        self._interactive_spray_live_actors = []
        # The recorded route is also rendered live while the operator holds
        # the left mouse button. This is visualization only; recording and
        # deposition remain full-rate and use the existing trajectory schema.
        self._interactive_spray_live_route_refresh_at = 0.0
        # Route drawing captures raw mouse poses at full input rate, but the
        # expensive footprint/collision preview is evaluated at most 30 Hz.
        self._interactive_spray_last_expensive_preview_time = 0.0
        self._interactive_saved_style_enabled = True
        self._interactive_saved_style = None
        self._interactive_spray_input_style = None

        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_x_deg = 0.0
        self._interactive_spray_angle_y_deg = 0.0
        self._interactive_spray_angle_anchor_pose = None
        self._interactive_spray_locked_direction_world = None
        self._interactive_hud_actor = None
        self._interactive_cursor_angle_label = None
        self._interactive_cursor_angle_color = None
        self._interactive_last_record_time = 0.0
        self._interactive_mouse_move_observer_id = interactor.AddObserver(
            "MouseMoveEvent", self._on_interactive_spray_mouse_move, 2.0
        )
        self._interactive_spray_press_observer_id = interactor.AddObserver(
            "LeftButtonPressEvent", self._on_interactive_spray_left_press, 3.0
        )
        self._interactive_spray_release_observer_id = interactor.AddObserver(
            "LeftButtonReleaseEvent", self._on_interactive_spray_left_release, 3.0
        )
        self._interactive_spray_double_click_observer_id = interactor.AddObserver(
            "LeftButtonDoubleClickEvent",
            self._on_interactive_spray_left_double_click,
            4.0,
        )
        # Qt shortcut is more reliable than VTK KeyPressEvent when the
        # camera interactor style has taken keyboard focus.
        self._interactive_spray_space_shortcut = QShortcut(
            QKeySequence(Qt.Key_Space), self
        )
        self._interactive_spray_space_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self._interactive_spray_space_shortcut.activated.connect(
            self._return_to_interactive_spray_mode
        )

        # Ctrl+Z / Ctrl+Y are route-editing commands. Qt shortcuts are
        # used so they still work while the PyVista/VTK viewport has focus.
        self._interactive_route_undo_shortcut = QShortcut(
            QKeySequence.StandardKey.Undo, self
        )
        self._interactive_route_undo_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self._interactive_route_undo_shortcut.setAutoRepeat(False)
        self._interactive_route_undo_shortcut.activated.connect(
            self._interactive_route_undo
        )
        self._interactive_delete_point_shortcut = QShortcut(
            QKeySequence(Qt.Key_Delete), self
        )
        self._interactive_delete_point_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self._interactive_delete_point_shortcut.setAutoRepeat(False)
        self._interactive_delete_point_shortcut.activated.connect(
            self._interactive_delete_selected_point
        )
        # Discrete quarter-turn camera controls in the product-local frame.
        # Each key press rotates exactly 90 degrees; auto-repeat is disabled.
        self._camera_rotation_shortcuts = {}
        camera_steps = {
            Qt.Key_A: (2, -1.0),
            Qt.Key_D: (2, 1.0),
            Qt.Key_W: (0, 1.0),
            Qt.Key_S: (0, -1.0),
            Qt.Key_Q: (1, -1.0),
            Qt.Key_E: (1, 1.0),
        }
        for key, (axis_index, sign) in camera_steps.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(
                lambda axis=axis_index, direction=sign:
                    self._rotate_camera_quarter_turn(axis, direction)
            )
            self._camera_rotation_shortcuts[key] = shortcut
        self._interactive_spray_middle_press_observer_id = interactor.AddObserver(
            "MiddleButtonPressEvent", self._on_interactive_spray_middle_press, 3.0
        )
        self._interactive_spray_middle_release_observer_id = interactor.AddObserver(
            "MiddleButtonReleaseEvent", self._on_interactive_spray_middle_release, 3.0
        )
        # After FINISH, individual generated spray samples can be selected
        # without entering the route-recording interaction again.
        self._interactive_spray_edit_press_observer_id = interactor.AddObserver(
            "LeftButtonPressEvent", self._on_interactive_spray_edit_left_press, 4.5
        )
        self._interactive_spray_edit_release_observer_id = interactor.AddObserver(
            "LeftButtonReleaseEvent", self._on_interactive_spray_edit_left_release, 4.5
        )
        self._interactive_spray_wheel_forward_observer_id = interactor.AddObserver(
            "MouseWheelForwardEvent", self._on_interactive_spray_wheel, 3.0
        )
        self._interactive_spray_wheel_backward_observer_id = interactor.AddObserver(
            "MouseWheelBackwardEvent", self._on_interactive_spray_wheel, 3.0
        )
        self._interactive_spray_leave_observer_id = interactor.AddObserver(
            "LeaveEvent", self._on_interactive_spray_leave, 3.0
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.interaction_mode_panel = self._build_interaction_mode_controls()
        layout.addWidget(self.interaction_mode_panel)
        self.interactive_recorded_path_panel = self._build_interactive_recorded_path_controls()
        layout.addWidget(self.interactive_recorded_path_panel)

        # Keep Hook Control at the very top of the 3D viewer whenever it is visible.
        self.hole_control_panel = self._build_hole_controls()
        layout.addWidget(self.hole_control_panel)
        self.waypoint_selector_panel = self._build_waypoint_selector_panel()
        self.display_control_panel = self._build_trajectory_controls()
        layout.addWidget(self.display_control_panel)
        self.pose_control_panel = self._build_pose_controls()
        self.pose_control_panel.setMinimumHeight(42)
        self.pose_control_panel.setMaximumHeight(48)
        layout.addWidget(self.pose_control_panel)
        layout.addWidget(self.plotter.interactor, 1)

        self.plotter.set_background("#07111D", top="#142B40")

        self.interaction_mode_panel.hide()
        self.display_control_panel.hide()
        self.hole_control_panel.hide()
        self.pose_control_panel.setVisible(True)
        self._draw_empty_scene()

    # =========================================================
    # UNIT MANAGEMENT
    # =========================================================

    @staticmethod
    def _normalize_unit(unit):
        if unit is None:
            return "unknown"

        value = str(unit).strip().lower()

        aliases = {
            "millimeter": "mm",
            "millimeters": "mm",
            "centimeter": "cm",
            "centimeters": "cm",
            "meter": "m",
            "meters": "m",
            "inch": "in",
            "inches": "in",
            "foot": "ft",
            "feet": "ft",
        }

        value = aliases.get(value, value)

        if value == "unknown":
            return "unknown"

        if value not in ("mm", "cm", "m", "in", "ft"):
            raise ValueError(
                f"Unsupported STL coordinate unit: {unit}"
            )

        return value

    def _build_hole_controls(self):
        """Build editable hook-diameter and total-clearance inputs."""
        panel = QFrame()
        panel.setObjectName("HookDiameterControls")
        panel.setStyleSheet("""
            QFrame#HookDiameterControls {
                background-color: #0D1822;
                border: 1px solid #36566A;
                border-radius: 5px;
            }
            QFrame#HookDiameterControls QLabel { color: #D8E5ED; }
            QFrame#HookDiameterControls QDoubleSpinBox {
                background: #172A35;
                color: #F3EAF5;
                border: 1px solid #527184;
                border-radius: 3px;
                padding: 3px 5px;
                min-height: 20px;
            }
            QFrame#HookDiameterControls QCheckBox {
                color: #F3EAF5;
                spacing: 8px;
                font-weight: 600;
                padding: 3px 5px;
            }
            QFrame#HookDiameterControls QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #B8CBD6;
                border-radius: 3px;
                background-color: #172A35;
            }
            QFrame#HookDiameterControls QCheckBox::indicator:unchecked {
                background-color: #172A35;
                border: 2px solid #B8CBD6;
            }
            QFrame#HookDiameterControls QCheckBox::indicator:checked {
                background-color: #00A878;
                border: 2px solid #62E6B5;
            }
            QFrame#HookDiameterControls QCheckBox::indicator:hover {
                border: 2px solid #FFFFFF;
            }
        """)
        row = QHBoxLayout(panel)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(8)

        row.addWidget(QLabel("HOOK DIAMETER (mm):"))
        self.hook_diameter_input = QDoubleSpinBox()
        self.hook_diameter_input.setRange(0.1, 1000.0)
        self.hook_diameter_input.setDecimals(2)
        self.hook_diameter_input.setSingleStep(0.5)
        self.hook_diameter_input.setValue(self.hook_diameter_mm)
        self.hook_diameter_input.setFixedWidth(95)
        self.hook_diameter_input.setToolTip(
            "Minimum hole diameter = hook diameter + total clearance."
        )
        self.hook_diameter_input.valueChanged.connect(
            self._on_hook_diameter_changed
        )
        row.addWidget(self.hook_diameter_input)

        row.addWidget(QLabel("TOTAL CLEARANCE (mm):"))
        self.hole_clearance_input = QDoubleSpinBox()
        self.hole_clearance_input.setRange(0.0, 100.0)
        self.hole_clearance_input.setDecimals(2)
        self.hole_clearance_input.setSingleStep(0.1)
        self.hole_clearance_input.setValue(self.hole_clearance_mm)
        self.hole_clearance_input.setFixedWidth(95)
        self.hole_clearance_input.setToolTip(
            "Total diametral clearance added to the hook diameter."
        )
        self.hole_clearance_input.valueChanged.connect(
            self._on_hole_clearance_changed
        )
        row.addWidget(self.hole_clearance_input)

        self.hole_info_checkbox = QCheckBox("SHOW HOLE")
        self.hole_info_checkbox.setChecked(False)
        self.hole_info_checkbox.setToolTip(
            "Show or hide detected hole centers and their D/L/C annotations."
        )
        self.hole_info_checkbox.toggled.connect(
            self._on_hole_info_visibility_changed
        )
        row.addWidget(self.hole_info_checkbox)

        row.addStretch(1)
        self.hook_compatible_count_label = QLabel("0 compatible holes")
        row.addWidget(self.hook_compatible_count_label)
        return panel

    def _rotate_camera_quarter_turn(self, local_axis_index, sign):
        """Snap to a product face, then rotate exactly 90 degrees locally."""
        if self.current_mesh is None:
            return

        transform = np.asarray(self._actor_matrix_array(), dtype=np.float64)
        raw_basis = transform[:3, :3]
        if not np.all(np.isfinite(raw_basis)):
            return

        # Extract the rigid product orientation, removing any actor scale.
        u, _, vh = np.linalg.svd(raw_basis)
        basis = u @ vh
        if np.linalg.det(basis) < 0.0:
            u[:, -1] *= -1.0
            basis = u @ vh

        camera = self.plotter.camera
        focal = np.asarray(camera.focal_point, dtype=np.float64)
        offset = np.asarray(camera.position, dtype=np.float64) - focal
        distance = float(np.linalg.norm(offset))
        if not np.isfinite(distance) or distance <= 1e-9:
            return

        # First remove any initial isometric/oblique view: align the camera
        # normal to the nearest product-local axis and camera-up to one of
        # the two remaining axes. This makes the visible coordinate plane
        # exactly XY, XZ, or YZ before applying the requested quarter-turn.
        view_direction = offset / distance
        local_view = basis.T @ view_direction
        normal_index = int(np.argmax(np.abs(local_view)))
        normal_sign = 1.0 if local_view[normal_index] >= 0.0 else -1.0
        normal = basis[:, normal_index] * normal_sign

        current_up = np.asarray(camera.up, dtype=np.float64)
        up_candidates = [
            i for i in range(3) if i != normal_index
        ]
        up_index = max(
            up_candidates,
            key=lambda i: abs(float(np.dot(current_up, basis[:, i])))
        )
        up_sign = (
            1.0
            if float(np.dot(current_up, basis[:, up_index])) >= 0.0
            else -1.0
        )
        snapped_up = basis[:, up_index] * up_sign

        # Set an exact face-on starting orientation, preserving focal point
        # and camera distance. Subsequent 90-degree turns remain face-on.
        offset = normal * distance
        up = snapped_up

        axis = basis[:, int(local_axis_index)]
        angle = math.radians(90.0 * float(sign))
        c = math.cos(angle)
        sn = math.sin(angle)
        cross = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ], dtype=np.float64)
        rotation = (
            np.eye(3, dtype=np.float64) * c
            + (1.0 - c) * np.outer(axis, axis)
            + sn * cross
        )

        rotated_offset = rotation @ offset
        rotated_up = rotation @ up
        camera.position = tuple((focal + rotated_offset).tolist())
        camera.focal_point = tuple(focal.tolist())
        up_norm = float(np.linalg.norm(rotated_up))
        if np.isfinite(up_norm) and up_norm > 1e-12:
            camera.up = tuple((rotated_up / up_norm).tolist())

        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def set_box_face_camera_view(self, key):
        """Aim the camera square-on at one principal face of the product box.

        W/S select the top/bottom faces (+Z/-Z); A/D select the left/right
        faces (-X/+X). The camera target stays at the visible scene centre.
        """
        if self.current_mesh is None:
            return

        local_view_directions = {
            Qt.Key_W: np.array([0.0, 0.0, 1.0], dtype=np.float64),
            Qt.Key_S: np.array([0.0, 0.0, -1.0], dtype=np.float64),
            Qt.Key_A: np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            Qt.Key_D: np.array([1.0, 0.0, 0.0], dtype=np.float64),
        }
        local_direction = local_view_directions.get(key)
        if local_direction is None:
            return

        # Transform the selected local face normal into World coordinates.
        # This makes the camera follow the product's current Roll/Pitch/Yaw
        # instead of incorrectly aligning to the fixed World axes.
        product_transform = self._actor_matrix_array()
        rotation = np.asarray(product_transform[:3, :3], dtype=np.float64)
        axis_scales = np.linalg.norm(rotation, axis=0)
        if (
            not np.all(np.isfinite(axis_scales))
            or np.any(axis_scales <= 1e-12)
        ):
            return
        rotation = rotation / axis_scales[np.newaxis, :]
        direction = rotation @ local_direction
        direction_length = float(np.linalg.norm(direction))
        if not np.isfinite(direction_length) or direction_length <= 1e-12:
            return
        direction /= direction_length

        # Use the product actor bounds, not all visible props: HUD labels,
        # axes and spray overlays must not shift the camera's target.
        # Actor bounds include the applied reference-pose transform.
        if self._pose_actor is not None:
            bounds = np.asarray(self._pose_actor.GetBounds(), dtype=np.float64)
        else:
            bounds = np.asarray(self.current_mesh.bounds, dtype=np.float64).reshape(6)
        if bounds.shape != (6,) or not np.all(np.isfinite(bounds)):
            return
        minimum = bounds[[0, 2, 4]]
        maximum = bounds[[1, 3, 5]]
        center = 0.5 * (minimum + maximum)
        diagonal = float(np.linalg.norm(maximum - minimum))
        if not np.isfinite(diagonal) or diagonal <= 1e-9:
            return

        camera = self.plotter.camera
        current_distance = float(np.linalg.norm(
            np.asarray(camera.position, dtype=np.float64)
            - np.asarray(camera.focal_point, dtype=np.float64)
        ))
        # Keep the current zoom level where possible, but guarantee enough
        # clearance for a complete view of the product bounding box.
        distance = max(current_distance, diagonal * 1.8, 1e-3)
        camera.position = center + direction * distance
        camera.focal_point = center

        # Keep the camera's up vector aligned with the product frame too.
        # For top/bottom views use local +Y as up; for side views use local
        # +Z. This avoids roll changes when the product itself is rotated.
        if abs(float(local_direction[2])) > 0.9:
            local_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            local_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        world_up = rotation @ local_up
        up_length = float(np.linalg.norm(world_up))
        if not np.isfinite(up_length) or up_length <= 1e-12:
            return
        camera.up = tuple((world_up / up_length).tolist())

        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _on_hook_diameter_changed(self, value):
        self.hook_diameter_mm = float(value)
        if self.current_mesh is not None:
            self._render_product(reset_camera=False)

    def _on_hole_clearance_changed(self, value):
        self.hole_clearance_mm = float(value)
        if self.current_mesh is not None:
            self._render_product(reset_camera=False)

    def _on_hole_info_visibility_changed(self, checked):
        """Toggle hole annotations without rebuilding the scene or stopping playback."""
        self.hole_info_visible = bool(checked)
        if self.current_mesh is not None:
            self._refresh_hole_candidate_overlay()

    def _filtered_hole_candidates(self):
        """
        Keep hook-compatible bore candidates whose centers lie inside
        the product's original source-coordinate bounding box.
        The bounding box is derived from the unposed source mesh, so
        display RPY rotations do not change this geometric test.
        """
        if self.current_mesh is None or not self.hole_candidates:
            return []

        bounds = np.asarray(self.current_mesh.bounds, dtype=np.float64)
        if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
            return []

        minimum = bounds[0]
        maximum = bounds[1]
        extent = maximum - minimum
        tolerance = max(float(np.linalg.norm(extent)) * 1e-8, 1e-9)

        minimum_diameter = self.hook_diameter_mm + self.hole_clearance_mm
        result = []
        for item in self.hole_candidates:
            try:
                diameter = float(item["diameter_coordinate_units"])
                length = float(item["hole_length_coordinate_units"])
                center = np.asarray(item["opening_center_coordinate_units"], dtype=np.float64)
            except (KeyError, TypeError, ValueError):
                continue

            if (not np.isfinite(diameter) or diameter < minimum_diameter
                    or not np.isfinite(length) or length <= 0.0
                    or center.shape != (3,) or not np.all(np.isfinite(center))):
                continue

            # Reject candidate centers outside the product dimensions.
            # Coordinates are checked before the viewer's RPY transform.
            if np.any(center < minimum - tolerance) or np.any(center > maximum + tolerance):
                continue

            result.append(item)
        return result

    def set_hole_candidates(self, candidates):
        """Set exact STEP bore candidates in the original STEP coordinate frame."""
        normalized = []
        for item in candidates or []:
            try:
                center = np.asarray(item["opening_center_coordinate_units"], dtype=float)
                axis = np.asarray(item["axis_direction"], dtype=float)
                diameter = float(item["diameter_coordinate_units"])
                length = float(item["hole_length_coordinate_units"])
                if (center.shape != (3,) or axis.shape != (3,)
                        or not np.all(np.isfinite(center))
                        or not np.all(np.isfinite(axis))
                        or not np.isfinite(diameter) or not np.isfinite(length)):
                    continue
                if np.linalg.norm(axis) <= 1e-12 or diameter <= 0.0 or length <= 0.0:
                    continue
                normalized.append({**dict(item), "_display_center": center.tolist()})
            except (KeyError, TypeError, ValueError):
                continue
        self.hole_candidates = normalized
        self.hole_control_panel.setVisible(bool(normalized))
        if self.current_mesh is not None:
            self._render_product(reset_camera=False)

    def _add_hole_candidate_overlay(self):
        """Display hook-compatible holes with diameter, length and STEP-frame center."""
        if not self.hole_candidates or self._pose_actor is None:
            return
        candidates = self._filtered_hole_candidates()
        self.hook_compatible_count_label.setText(
            f"{len(candidates)} compatible holes"
        )

        # Hole markers and D/L/C annotations are opt-in. The checkbox
        # starts unchecked so the product opens without hole overlays.
        if not self.hole_info_visible or not candidates:
            return
        matrix = self._actor_matrix_array()
        centers_view, labels = [], []
        unit_label = self._display_unit_label()
        for item in candidates:
            center_source = np.asarray(item["_display_center"], dtype=float)
            homogeneous = matrix @ np.append(center_source, 1.0)
            centers_view.append(homogeneous[:3] / homogeneous[3])
            diameter = self._convert_source_length_to_display(float(item["diameter_coordinate_units"]))
            length = self._convert_source_length_to_display(float(item["hole_length_coordinate_units"]))
            xyz = [self._convert_source_length_to_display(float(value)) for value in center_source]
            labels.append(
                f"D={diameter:.2f} {unit_label} | L={length:.2f} {unit_label}\n"
                f"C=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) {unit_label}"
            )
        points = pv.PolyData(np.asarray(centers_view, dtype=float))
        marker_actor = self.plotter.add_mesh(
            points, color="#FF3DCE", style="points", point_size=17,
            render_points_as_spheres=True, lighting=False, pickable=False,
        )
        label_actor = self.plotter.add_point_labels(
            np.asarray(centers_view, dtype=float), labels,
            font_size=10, text_color="#FFFFFF", shape="rounded_rect",
            shape_color="#35152F", shape_opacity=0.94,
            always_visible=True, show_points=False, margin=4, pickable=False,
        )
        self._hole_overlay_actors.extend(
            actor for actor in (marker_actor, label_actor) if actor is not None
        )

    def _refresh_hole_candidate_overlay(self):
        """Replace only hole marker actors; leave all playback actors and timers intact."""
        for actor in self._hole_overlay_actors:
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._hole_overlay_actors = []
        self._add_hole_candidate_overlay()
        self.plotter.render()

    def set_source_unit(self, unit):
        normalized = self._normalize_unit(unit)
        self.source_unit = normalized

        if self.current_mesh is not None:
            self._render_product(reset_camera=False)

    def set_display_unit(self, unit):
        normalized = self._normalize_unit(unit)

        if normalized == "unknown":
            raise ValueError(
                "Display unit cannot be 'unknown'."
            )

        self.display_unit = normalized

        if self.current_mesh is not None:
            self._render_product(reset_camera=False)

    def _get_source_mm_factor(self):
        if self.source_unit == "unknown":
            return None
        return MM_PER_UNIT[self.source_unit]

    def _get_display_mm_factor(self):
        return MM_PER_UNIT[self.display_unit]

    def _get_display_conversion_factor(self):
        source_factor = self._get_source_mm_factor()

        if source_factor is None:
            return None

        return source_factor / self._get_display_mm_factor()

    def _display_unit_label(self):
        if self.source_unit == "unknown":
            return "coordinate units"
        return self.display_unit

    def _source_unit_label(self):
        if self.source_unit == "unknown":
            return "UNKNOWN"
        return self.source_unit

    def _convert_source_length_to_display(self, value):
        value = float(value)
        factor = self._get_display_conversion_factor()

        if factor is None:
            return value

        return value * factor

    def _convert_source_area_to_display(self, value):
        factor = self._get_display_conversion_factor()

        if factor is None:
            return float(value)

        return float(value) * factor ** 2

    def _convert_source_volume_to_display(self, value):
        factor = self._get_display_conversion_factor()

        if factor is None:
            return float(value)

        return float(value) * factor ** 3

    # =========================================================
    # STAGE 3 DISPLAY CHECKBOXES
    # =========================================================

    def _build_interaction_mode_controls(self):
        """Build spray controls; camera input mode is intentionally removed."""
        panel = QFrame()
        panel.setObjectName("ViewerInteractionModeControls")
        panel.setStyleSheet("""
            QFrame#ViewerInteractionModeControls {
                background-color: #0D1822;
                border: 1px solid #36566A;
                border-radius: 5px;
            }
            QFrame#ViewerInteractionModeControls QLabel {
                color: #C9D8E2;
                font-weight: 700;
            }
            QFrame#ViewerInteractionModeControls QPushButton {
                background-color: #183244;
                color: #E2EDF4;
                border: 1px solid #36566A;
                border-radius: 4px;
                padding: 5px 14px;
                font-weight: 700;
            }
        """)
        row = QVBoxLayout(panel)
        row.setContentsMargins(10, 10, 10, 10)
        row.setSpacing(8)
        self.working_distance_label = QLabel("WORK DIST")
        self.working_distance_spin = QDoubleSpinBox()
        self.working_distance_spin.setRange(
            INTERACTIVE_SPRAY_MIN_STANDOFF_MM,
            INTERACTIVE_SPRAY_MAX_STANDOFF_MM,
        )
        self.working_distance_spin.setSingleStep(
            INTERACTIVE_SPRAY_WHEEL_STEP_MM
        )
        self.working_distance_spin.setValue(120.0)
        self.working_distance_spin.setSuffix(" mm")
        self.working_distance_spin.setEnabled(False)
        self.working_distance_spin.setToolTip(
            "Spray tip-to-surface working distance. The spray pattern and "
            "deposition are recomputed from this distance."
        )
        self.working_distance_spin.valueChanged.connect(
            self._on_interactive_working_distance_changed
        )
        self.working_distance_label.setText("WORKING DISTANCE (mm)")
        row.addWidget(self.working_distance_label)
        self.working_distance_spin.setMinimumWidth(120)
        self.working_distance_spin.setMaximumWidth(180)
        row.addWidget(self.working_distance_spin)

        mode_status_row = QHBoxLayout()
        mode_status_row.setSpacing(8)

        self.camera_mode_status = QLabel("●  CAMERA MODE")
        self.paint_mode_status = QLabel("●  PAINT MODE")
        for status_label in (
            self.camera_mode_status,
            self.paint_mode_status,
        ):
            status_label.setAlignment(Qt.AlignCenter)
            status_label.setMinimumHeight(32)
            status_label.setStyleSheet(
                "background-color: #182632; color: #718391; "
                "border: 1px solid #344957; border-radius: 5px; "
                "padding: 5px 8px; font-size: 9px; font-weight: 800;"
            )
            mode_status_row.addWidget(status_label, 1)

        row.addLayout(mode_status_row)
        self._update_interaction_mode_indicators("camera")

        mode_help_panel = QFrame()
        mode_help_panel.setObjectName("InteractionModeHelp")
        mode_help_panel.setStyleSheet("""
            QFrame#InteractionModeHelp {
                background: #10212C;
                border: 1px solid #36566A;
                border-radius: 5px;
            }
            QFrame#InteractionModeHelp QLabel {
                border: none;
                padding: 3px 7px;
                font-size: 9px;
                font-weight: 800;
            }
        """)
        mode_help_layout = QVBoxLayout(mode_help_panel)
        mode_help_layout.setContentsMargins(5, 4, 5, 4)
        mode_help_layout.setSpacing(3)

        paint_mode_hint = QLabel(
            '<span style="color:#FFD166;">SPACE BAR</span>'
            '<span style="color:#DCE8EF;">  →  </span>'
            '<span style="color:#65F0C1;">PAINT MODE</span>'
            '<span style="color:#9AAAB5;">  ·  Hold LEFT mouse to paint</span>'
        )
        camera_mode_hint = QLabel(
            '<span style="color:#FFD166;">DOUBLE-CLICK LEFT</span>'
            '<span style="color:#DCE8EF;">  →  </span>'
            '<span style="color:#73C9FF;">CAMERA VIEW</span>'
            '<span style="color:#9AAAB5;">  ·  Navigate the model</span>'
        )
        mode_help_layout.addWidget(paint_mode_hint)
        mode_help_layout.addWidget(camera_mode_hint)
        row.addWidget(mode_help_panel)

        self.spray_perpendicular_status = QLabel("SURFACE ANGLE: --")
        self.spray_perpendicular_status.setMinimumWidth(0)
        self.spray_perpendicular_status.setWordWrap(True)
        self.spray_perpendicular_status.setToolTip(
            "Angle between the spray centerline and the picked surface plane. "
            "90 degrees means perpendicular spraying toward the surface; "
            "0 degrees is grazing, and negative angles point away. "
            "This indicates angle only, not collision clearance or painting quality."
        )
        self.spray_perpendicular_status.setStyleSheet(
            "color: #9AAAB5; font-size: 9px; padding-left: 6px;"
        )
        row.addWidget(self.spray_perpendicular_status)

        self.interactive_paint_color_view_button = QPushButton("ACTUAL PAINT COLOR")
        self.interactive_paint_color_view_button.setCheckable(True)
        self.interactive_paint_color_view_button.setToolTip(
            "Toggle between the predicted film-thickness color map and the selected real paint color."
        )
        self.interactive_paint_color_view_button.toggled.connect(
            self._on_interactive_paint_display_mode_changed
        )
        self.interactive_paint_color_view_button.setMinimumHeight(36)
        row.addWidget(self.interactive_paint_color_view_button)
        row.addStretch(1)
        return panel

    def _update_interaction_mode_indicators(self, active_mode):
        """Show camera and paint input modes as mutually exclusive status indicators."""
        if active_mode != "paint":
            self._interactive_update_surface_angle_indicator(None)
        inactive_style = (
            "background-color: #182632; color: #718391; "
            "border: 1px solid #344957; border-radius: 5px; "
            "padding: 5px 8px; font-size: 9px; font-weight: 800;"
        )
        active_style = (
            "background-color: #123D36; color: #65F0C1; "
            "border: 1px solid #20B88A; border-radius: 5px; "
            "padding: 5px 8px; font-size: 9px; font-weight: 900;"
        )
        self.camera_mode_status.setStyleSheet(
            active_style if active_mode == "camera" else inactive_style
        )
        self.paint_mode_status.setStyleSheet(
            active_style if active_mode == "paint" else inactive_style
        )

    def _build_interactive_recorded_path_controls(self):
        """Build persistent controls for optimizing and replaying recorded spray paths."""
        panel = QFrame()
        panel.setObjectName("InteractiveRecordedPathControls")
        panel.setStyleSheet("""
            QFrame#InteractiveRecordedPathControls {
                background: #10212C; border: 1px solid #36566A; border-radius: 5px;
            }
            QFrame#InteractiveRecordedPathControls QLabel {
                color: #C9D8E2; font-weight: 700;
            }
            QFrame#InteractiveRecordedPathControls QPushButton {
                background: #183244; color: #E2EDF4; border: 1px solid #36566A;
                border-radius: 4px; padding: 5px 10px; font-weight: 700;
            }
            QFrame#InteractiveRecordedPathControls QPushButton:disabled {
                color: #71818C; background: #15232D;
            }
        """)
        row = QVBoxLayout(panel)
        row.setContentsMargins(10, 10, 10, 10)
        row.setSpacing(7)
        heading = QLabel("RECORDED SPRAY PATH")
        heading.setStyleSheet("color: #00E5FF; font-weight: 800;")
        row.addWidget(heading)
        self.recorded_path_replay_button = QPushButton("▶ START SIMULATION")
        self.recorded_path_replay_button.clicked.connect(
            self._start_interactive_recorded_replay
        )
        self.recorded_path_replay_button.setToolTip("Fast geometric surface coverage prediction; no robot execution or film-thickness certification.")
        self.recorded_path_replay_button.setMinimumHeight(36)
        row.addWidget(self.recorded_path_replay_button)
        self.recorded_path_stop_button = QPushButton("■ STOP SIMULATION")
        self.recorded_path_stop_button.setEnabled(False)
        self.recorded_path_stop_button.clicked.connect(
            self._stop_interactive_recorded_replay
        )
        self.recorded_path_stop_button.setMinimumHeight(36)
        row.addWidget(self.recorded_path_stop_button)
        self.recorded_path_export_button = QPushButton("EXPORT CSV")
        self.recorded_path_export_button.setToolTip(
            "Export current spray poses and the matching joint-plan JSON after successful Analyse Trajectory 2. "
            "Edited routes can be revalidated before export. CSV-only unvalidated exports are not approved for execution."
        )
        self.recorded_path_export_button.clicked.connect(
            self._export_interactive_trajectory_csv
        )
        self.recorded_path_export_button.setMinimumHeight(36)
        row.addWidget(self.recorded_path_export_button)
        self.recorded_path_import_button = QPushButton("IMPORT CSV")
        self.recorded_path_import_button.setToolTip(
            "Load a timed robot trajectory CSV for simulation playback."
        )
        self.recorded_path_import_button.clicked.connect(
            self._import_interactive_trajectory_csv
        )
        self.recorded_path_import_button.setMinimumHeight(36)
        row.addWidget(self.recorded_path_import_button)
        self.recorded_path_status_label = QLabel("No recorded path")
        self.recorded_path_status_label.setWordWrap(True)
        row.addWidget(self.recorded_path_status_label)
        self.recorded_path_time_label = QLabel("ROUTE DISTANCE: --")
        self.recorded_path_time_label.setMinimumWidth(0)
        self.recorded_path_time_label.setWordWrap(True)
        self.recorded_path_time_label.setStyleSheet(
            "color: #79D7A5; font-weight: 800;"
        )
        row.addWidget(self.recorded_path_time_label)
        self.recorded_path_color_view_button = QPushButton("VIEW: FILM")
        self.recorded_path_color_view_button.setCheckable(True)
        self.recorded_path_color_view_button.toggled.connect(
            self._on_interactive_paint_display_mode_changed
        )
        self.recorded_path_color_view_button.setToolTip(
            "Switch the product surface between film-thickness visualization and actual paint color."
        )
        self.recorded_path_color_view_button.setMinimumHeight(36)
        row.addWidget(self.recorded_path_color_view_button)
        panel.hide()
        return panel

    def set_robot_motion_settings(self, settings):
        """Apply robot speed and spatial waypoint spacing to interactive routes."""
        if (getattr(self, "_fast_coverage_actor", None) is not None
                or getattr(self, "_fast_coverage_job", None) is not None):
            self._clear_fast_coverage()
        values = dict(settings or {})
        speed = float(values.get("painting_speed_mm_s", 150.0))
        spacing_mm = float(values.get("waypoint_spacing_mm", 5.0))
        hole_speed = float(values.get("at2_min_paint_speed_mm_s", 20.0))
        if not np.isfinite(hole_speed) or not 20. <= hole_speed <= 350.:
            raise ValueError("Hole painting speed must be within the approved AT2 range.")
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("Robot painting speed must be a positive finite value.")
        if not np.isfinite(spacing_mm) or spacing_mm <= 0.0:
            raise ValueError("Trajectory point spacing must be a positive finite value.")
        if getattr(self, "_transfer_preview_context", None) is not None and spacing_mm != self._robot_motion_settings.get("waypoint_spacing_mm"):
            self.clear_transfer_previews()
        self._robot_motion_settings = {
            "painting_speed_mm_s": speed,
            "at2_min_paint_speed_mm_s": hole_speed,
            "waypoint_spacing_mm": spacing_mm,
        }

        # Convert millimetres to the active CAD source unit before sampling.
        source_mm_factor = self._get_source_mm_factor()
        if source_mm_factor is not None and source_mm_factor > 0.0:
            self._interactive_spray_sampling_spacing = spacing_mm / source_mm_factor
            self._interactive_spray_sampling_previous_pose = None
            self._interactive_spray_sampling_distance_accumulator = 0.0

        # Changing robot speed invalidates only timing; spacing affects newly
        # recorded strokes and never silently rewrites existing route points.
        self._interactive_recorded_replay_timing = None
        self._schedule_automatic_transfers()

    def set_robot_coordinate_context(self, robot_name, product_transform):
        """Set the selected robot and the Product-CAD -> robot-base transform."""
        name = str(robot_name).strip().lower()
        if name not in ("robot1", "robot2", "robot3"):
            raise ValueError("Selected robot must be Robot1, Robot2 or Robot3.")
        matrix = np.asarray(product_transform, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Robot-frame product transform must be a finite 4x4 matrix.")
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
            raise ValueError("Robot-frame product transform has an invalid homogeneous row.")
        self._selected_robot_name = name
        self._robot_product_transform = matrix.copy()
        self._update_robot_pose_display()

    def set_selected_robot(self, robot_name):
        """Select the robot whose base frame is used by all coordinate conversions."""
        name = str(robot_name).strip().lower()
        if name not in ("robot1", "robot2", "robot3"):
            raise ValueError("Selected robot must be Robot1, Robot2 or Robot3.")
        index = self.robot_selector.findData(name)
        if index >= 0 and index != self.robot_selector.currentIndex():
            self.robot_selector.setCurrentIndex(index)
        elif index >= 0:
            self._selected_robot_name = name
            self._update_robot_pose_display()

    def _on_robot_selector_changed(self, index):
        name = str(self.robot_selector.itemData(index) or "robot1")
        self._selected_robot_name = name
        self.robot_selection_changed.emit(name)

    def _update_robot_pose_display(self):
        matrix = self._robot_product_transform
        if matrix is None:
            values = [None] * 6
        else:
            values = list(matrix[:3, 3]) + list(
                self._rotation_to_rpy(matrix[:3, :3])
            )
        for field, value in zip(self.position_readouts + self.rpy_inputs, values):
            field.blockSignals(True)
            if value is None:
                field.setSpecialValueText("--")
                field.setValue(field.minimum())
            else:
                field.setSpecialValueText("")
                field.setValue(float(value))
            field.blockSignals(False)

    def get_robot_product_transform(self):
        """Return the selected Product-CAD -> robot-base transform in meters."""
        if self._robot_product_transform is None:
            raise RuntimeError(
                "The selected robot coordinate transform is unavailable. "
                "Check Robot Settings and the product coordinate unit."
            )
        return self._robot_product_transform.copy()

    def set_recorded_path_page(self, page, *, refresh_route=True):
        """Show route-editing or simulation controls for the active workflow page."""
        page = str(page).lower()
        if page == "simulation":
            self._interactive_hide_cursor_angle()
        if page not in ("route", "simulation"):
            raise ValueError("Recorded path page must be 'route' or 'simulation'.")
        route_page = page == "route"
        self._interactive_route_generation_only = route_page
        if route_page:
            self._clear_fast_coverage()
        # Verification replay intentionally uses a temporary bare-product
        # coating field. When the operator returns to route generation, restore
        # the saved route coating so ADD / EDIT starts from the actual recorded
        # state rather than from the replay result or an interrupted replay.
        if route_page and self._interactive_saved_route_face_thickness_um is not None:
            self._interactive_spray_face_thickness_um = (
                self._interactive_saved_route_face_thickness_um.copy()
            )
            self._interactive_spray_surface_field = copy.deepcopy(
                self._interactive_saved_route_surface_field
            )
            self._interactive_spray_dirty_face_ids = set()
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            self._interactive_saved_route_face_thickness_um = None
            self._interactive_saved_route_surface_field = None

        if route_page and self._interactive_spray_texture_actors:
            # Remove simulation-only coating textures when returning to route
            # editing. Rebuild the neutral product plus Stage 2 exclusion mask.
            self._render_product(reset_camera=False)
            self._interactive_spray_texture_actors = {}
            self._interactive_spray_texture_layout = {}
            self._interactive_spray_texture_objects = {}
            self._interactive_build_excluded_face_overlay()
        # Fast Analysis uses a single mesh color buffer, never B-Rep textures.

        self.recorded_path_replay_button.setVisible(not route_page)
        self.recorded_path_stop_button.setVisible(not route_page)
        self.recorded_path_export_button.setVisible(not route_page)
        self.recorded_path_import_button.setVisible(not route_page)
        self.recorded_path_color_view_button.setVisible(False)
        self.interactive_paint_color_view_button.setVisible(False)
        self.recorded_path_time_label.setVisible(True)
        has_route = len(getattr(self, "_interactive_spray_records", [])) >= 2
        self.recorded_path_replay_button.setEnabled(
            has_route and not self._interactive_recorded_replay_timer.isActive()
        )
        if not self._interactive_recorded_replay_timer.isActive():
            self.recorded_path_stop_button.setEnabled(False)
        self.interactive_recorded_path_panel.setVisible(has_route and not route_page)
        if route_page and has_route and refresh_route:
            self._refresh_interactive_recorded_path_actor()
        elif refresh_route:
            self.plotter.render()


    @staticmethod
    def _interactive_product_rotation_matrix(linear_transform):
        """Extract the closest proper rotation from the product actor transform."""
        matrix = np.asarray(linear_transform, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("Product transform must contain a finite 3x3 matrix.")
        u, _, vt = np.linalg.svd(matrix)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0.0:
            u[:, -1] *= -1.0
            rotation = u @ vt
        return rotation

    @staticmethod
    def _csv_quaternion_rotation_xyzw(quaternion):
        """Convert a normalized XYZW quaternion to a 3x3 rotation matrix."""
        q = np.asarray(quaternion, dtype=np.float64)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise ValueError("Quaternion must contain four finite values.")
        norm = float(np.linalg.norm(q))
        if norm < 1e-8:
            raise ValueError("Quaternion magnitude is zero.")
        x, y, z, w = q / norm
        return np.asarray([
            [1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y - z*w), 2.0 * (x*z + y*w)],
            [2.0 * (x*y + z*w), 1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z - x*w)],
            [2.0 * (x*z - y*w), 2.0 * (y*z + x*w), 1.0 - 2.0 * (x*x + y*y)],
        ], dtype=np.float64)

    def _export_interactive_trajectory_csv(self, *, unvalidated_reason=None, painting_plan=None):
        """Export recorded spray poses with a fixed 0.01-second time step.

        Every exported row receives an evenly spaced timestamp. The time
        column is retained for compatibility; simulation playback derives
        its own timing from spatial distance and configured painting speed.
        """
        # CAD connector actors are display-only. Also exclude any imported
        # legacy spray-off marker: the nine-column CSV has only paint poses.
        records = [r for r in getattr(self, "_interactive_spray_records", [])
                   if bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0))]
        from core.standard_drafts import has_standard_drafts
        if any(r.get("_atx_side_edited") for r in records):
            painting_plan=None
            unvalidated_reason="Edited side waypoints. Finish Spray Path and repeat AT2/AT4."
        if has_standard_drafts(records):
            painting_plan=None
            unvalidated_reason="Standard control-point preview only. Finish Spray Path to materialize the full trajectory."
        if not records:
            QMessageBox.warning(
                self, "Export trajectory", "There are no recorded spray points to export."
            )
            return False

        mm_factor = self._get_source_mm_factor()
        if mm_factor is None or not np.isfinite(mm_factor) or mm_factor <= 0.0:
            QMessageBox.warning(
                self,
                "Export trajectory",
                "The CAD source unit is unknown; positions cannot be converted to millimetres.",
            )
            return False

        # Fixed-X repeats stay within the original group. All analysis
        # metadata stays in the mandatory plan sidecar, not in Cartesian CSV
        # columns. The raw CSV-only workflow keeps its legacy behavior.
        analysed_sections=(painting_plan or {}).get("sections",[])
        if painting_plan is not None and not unvalidated_reason:
            from core.painting_plan_export import expand_fixed_x_repeats
            try:
                export_sequence,expanded=expand_fixed_x_repeats(painting_plan,records)
                analysed_sections=expanded["sections"]
            except (ValueError,TypeError,KeyError) as exc:
                QMessageBox.critical(self,"Export trajectory",str(exc))
                return False
        else:
            # Repeat each source group continuously. Closed paths keep their
            # original direction; open paths alternate forward and reverse passes.
            # A source group keeps one CSV group_id across all passes so no
            # artificial SPRAY-OFF transfer is inserted at a reversal point.
            grouped_records = {}
            for record in records:
                source_group_id = int(
                    record.get("group_id", int(record.get("stroke_id", 0)) + 1)
                )
                grouped_records.setdefault(source_group_id, []).append(record)

            export_sequence = []
            output_group_id = 0
            for source_group_id, group_records in grouped_records.items():
                repeat_count = max(
                    1, min(99, int(group_records[0].get("_repeat_count", 1)))
                )
                positions = np.asarray([
                    record["nozzle_point_product"] for record in group_records
                ], dtype=np.float64)
                closed_path = False
                if len(positions) >= 4 and np.all(np.isfinite(positions)):
                    segment_lengths = np.linalg.norm(
                        np.diff(positions, axis=0), axis=1
                    )
                    positive_segments = segment_lengths[segment_lengths > 1e-12]
                    if positive_segments.size:
                        median_spacing = float(np.median(positive_segments))
                        path_length = float(np.sum(segment_lengths))
                        endpoint_gap = float(np.linalg.norm(
                            positions[-1] - positions[0]
                        ))
                        closed_path = (
                            endpoint_gap <= max(median_spacing * 1.5, 1e-9)
                            and endpoint_gap <= max(path_length * 0.10, 1e-9)
                        )

                output_group_id += 1
                previous_pass_endpoint = None
                for repeat_index in range(repeat_count):
                    if closed_path or repeat_index % 2 == 0:
                        pass_records = group_records
                    else:
                        pass_records = list(reversed(group_records))

                    # Do not write the same reversal/closure endpoint twice.
                    if previous_pass_endpoint is not None and pass_records:
                        first_position = np.asarray(
                            pass_records[0]["nozzle_point_product"],
                            dtype=np.float64,
                        )
                        scale = max(
                            float(np.linalg.norm(previous_pass_endpoint)),
                            float(np.linalg.norm(first_position)),
                            1.0,
                        )
                        endpoint_tolerance = max(1e-9, scale * 1e-10)
                        if float(np.linalg.norm(
                            first_position - previous_pass_endpoint
                        )) <= endpoint_tolerance:
                            pass_records = pass_records[1:]

                    for record in pass_records:
                        export_sequence.append((record, output_group_id))

                    if pass_records:
                        previous_pass_endpoint = np.asarray(
                            pass_records[-1]["nozzle_point_product"],
                            dtype=np.float64,
                        ).copy()

        output_rows = []
        has_reset=bool(painting_plan is not None and not unvalidated_reason
                       and any("repeat_reset" in section for section in analysed_sections))
        for record_index, (record, output_group_id) in enumerate(export_sequence):

            # XYZ is the actual nozzle/spray-exit point in the original CAD frame,
            # already offset from the picked surface by the working distance.
            spray_point_product = np.asarray(
                record["nozzle_point_product"], dtype=np.float64
            )
            if spray_point_product.shape != (3,) or not np.all(np.isfinite(spray_point_product)):
                raise ValueError("Recorded CAD-frame spray point is invalid.")

            # Convert only at CSV export: source CAD units -> mm -> meters.
            # All internal CAD coordinates and trajectory calculations remain unchanged.
            position_m = spray_point_product * (mm_factor * 0.001)

            direction_product = np.asarray(
                record["spray_direction_product"], dtype=np.float64
            )
            direction_length = float(np.linalg.norm(direction_product))
            if direction_product.shape != (3,) or not np.all(np.isfinite(direction_product)):
                raise ValueError("Recorded spray direction is invalid.")
            direction_product /= max(direction_length, 1e-12)

            quaternion = record.get("quaternion_product_xyzw")
            if quaternion is None:
                quaternion = self._interactive_pose_quaternion_from_direction(
                    direction_product
                )
            quaternion = np.asarray(quaternion, dtype=np.float64)
            quaternion_length = float(np.linalg.norm(quaternion))
            if (
                quaternion.shape != (4,)
                or not np.all(np.isfinite(quaternion))
                or quaternion_length <= 1e-12
            ):
                raise ValueError("Recorded spray quaternion is invalid.")
            quaternion /= quaternion_length

            # Assign exactly 10 ms between every consecutive exported sample,
            # including samples on opposite sides of a group boundary.
            output_rows.append({
                "t": f"{record_index * 0.01:.2f}",
                "x": f"{position_m[0]:.9f}",
                "y": f"{position_m[1]:.9f}",
                "z": f"{position_m[2]:.9f}",
                "qx": f"{quaternion[0]:.9f}",
                "qy": f"{quaternion[1]:.9f}",
                "qz": f"{quaternion[2]:.9f}",
                "qw": f"{quaternion[3]:.9f}",
                "group_id": str(output_group_id),
            })

        if not output_rows:
            QMessageBox.warning(
                self, "Export trajectory", "There are no exportable spray points."
            )
            return False

        # Snapshot the frame before opening the modal file dialog; a worker
        # may finish while the dialog is open. Rows and transform must match.
        try:
            robot_product_transform = self.get_robot_product_transform().copy()
            robot_name = self._selected_robot_name
        except (ValueError, TypeError, RuntimeError) as exc:
            QMessageBox.critical(self, "Export trajectory", str(exc))
            return False

        default_filename = ("spray_trajectory_unvalidated.csv" if unvalidated_reason
                            else "spray_trajectory.csv")
        title = ("Export unvalidated static waypoint CSV" if unvalidated_reason
                 else "Export robot trajectory CSV")
        filename, _ = QFileDialog.getSaveFileName(
            self, title, default_filename, "CSV files (*.csv)"
        )
        if not filename:
            return False
        if not filename.lower().endswith(".csv"):
            filename += ".csv"

        try:
            # Convert in-app, using the snapshotted Robot Settings frame.
            # No ROS workspace, sibling script, or intermediate CSV is needed.
            output_rows = list(transform_csv_rows(output_rows, robot_product_transform))

            # Sidecars have no meaning once the source CSV is overwritten.
            # In particular, the simple joints JSON has no CSV hash of its own.
            from core.painting_plan_export import invalidate_companions
            invalidate_companions(filename)
            with open(filename, "w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id"],
                )
                writer.writeheader()
                writer.writerows(output_rows)
        except (OSError, csv.Error, ValueError, ImportError, RuntimeError) as exc:
            QMessageBox.critical(
                self, "Export trajectory", f"Could not write CSV file:\n{exc}"
            )
            return False

        plan_message = ""
        # The CSV remains available even without a current analysed joint path.
        try:
            if painting_plan is not None and not unvalidated_reason:
                from core.painting_plan_export import write_plan
                plan_path = write_plan(filename, output_rows, painting_plan, records,
                    robot_product_transform,
                    float(self._robot_motion_settings["painting_speed_mm_s"]), plain_csv=True)
                plan_message = (f"\n\nJoint candidate: {plan_path} (requires live simulation preflight)."
                                f"\nSpray-on joint positions: {filename}.joints.json (radians; nominal TCP speed in m/s)."
                                "\nThe simplified joints JSON excludes spray-off transfer and approach paths; it is not an execution certificate."
                                "\nInter-group transfers are planned by the controller, not exported.\nLoad the corresponding product STL in Control Station for collision validation.")
                if has_reset:
                    plan_message += ("\nRepeated circles with unmatched seams retain all original passes in one group. "
                                     "The updated validated controller attempts one continuous trajectory and checks every closing seam; "
                                     "an infeasible seam blocks the job rather than introducing a stop or return move.")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            plan_message = f"\n\nJoint candidate not exported: {exc}. CSV remains available."
            if painting_plan is not None:
                unvalidated_reason = "Joint-plan export failed; review the error and run Analyse Trajectory 2 again."
        recorded_duration = max(
            float(output_rows[-1]["t"]) if output_rows else 0.0,
            0.0,
        )
        self.recorded_path_status_label.setText(
            f"{'UNVALIDATED ' if unvalidated_reason else ''}CSV EXPORTED · "
            f"{len(output_rows):,} spray points · {recorded_duration:.2f} s"
        )
        QMessageBox.information(
            self,
            "Export trajectory",
            f"Exported {len(output_rows):,} spray points in "
            f"{len({row['group_id'] for row in output_rows})} execution groups.\\n"
            f"Recorded duration: {recorded_duration:.3f} s\\n"
            f"CSV coordinates: {robot_name.upper()} base frame (local OpenArmX base), XYZ in meters, XYZW quaternion.\\n"
            "Every consecutive row is timestamped 0.01 s apart; visualization connections are excluded."
            + plan_message
            + (f"\n\nUNVALIDATED STATIC WAYPOINTS: {unvalidated_reason} "
               "Not approved for robot execution. Analyze and validate before painting."
               if unvalidated_reason else ""),
        )
        return True

    def _import_interactive_trajectory_csv(self, _checked=False, *, append=False):
        """Validate robot-base CSVs, replacing or appending route groups."""
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Import spray route CSVs", "", "CSV files (*.csv)"
        )
        if not filenames:
            return False
        from core.trajectory_csv_import import append_route_records, read_route_files
        mm_factor = self._get_source_mm_factor()
        if mm_factor is None or not np.isfinite(mm_factor) or mm_factor <= 0.0:
            QMessageBox.warning(self, "Import trajectory", "Load a CAD product with a known source unit before importing a trajectory.")
            return False
        hole_files = set()
        recorded_mm = {}
        for filename in filenames:
            if Path(str(filename)+".analysis.json").exists():
                QMessageBox.warning(self, "Import trajectory",
                    "A moving-conveyor analysis preview cannot be imported as a static product route.")
                return False
            if QMessageBox.question(self, "Trajectory method",
                f"Is {Path(filename).name} a hole-method insertion trajectory?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                hole_files.add(filename)
            else:
                # A pose-only CSV does not encode its original standoff.
                # Ask explicitly rather than assuming the current sprayer setting.
                distance, accepted = QInputDialog.getDouble(self, "Recorded working distance",
                    f"Original nozzle-to-surface distance for {Path(filename).name} (mm):",
                    max(50., float(self._interactive_spray_standoff)*mm_factor), 50., 10000., 3)
                if not accepted:
                    return False
                recorded_mm[filename] = distance
        required = ["t","x","y","z","qx","qy","qz","qw","group_id"]
        legacy_format = True  # helper normalizes both CSV formats
        try:
            rows = read_route_files(filenames, hole_files, recorded_mm)
        except (OSError, csv.Error, UnicodeError, ValueError) as exc:
            QMessageBox.critical(self, "Import trajectory", f"Could not read CSV files:\n{exc}")
            return False

        if len(rows) < 2:
            QMessageBox.warning(self, "Import trajectory", "CSV must contain at least two trajectory samples.")
            return False

        # This actor transform places recovered CAD-frame poses in the viewport.
        transform = np.asarray(self._interactive_spray_transform, dtype=np.float64)
        product_rotation = self._interactive_product_rotation_matrix(
            transform[:3, :3]
        )
        scale_to_m = mm_factor * 0.001

        # Imported CSV poses use the currently selected robot base frame.
        # Reverse the same Robot Settings transform used by analysis and export.
        try:
            T_BT = self.get_robot_product_transform()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(
                self, "Import trajectory",
                f"Could not load the selected robot coordinate transform:\n{exc}"
            )
            return False

        parsed = []
        try:
            for row_number, row in enumerate(rows, start=2):
                # CSV timestamps are intentionally ignored. Route geometry and
                # group order define the imported path; playback timing is
                # reconstructed from spatial distance and the configured speed.
                # In the current 9-column format every row is a spray
                # pose. Group-ID changes alone mark SPRAY-OFF transfer
                # boundaries. Read on/off only for legacy 10-column files.
                state_text = str(row.get("on/off", "1") if legacy_format else "1").strip()
                if state_text not in ("0", "1"):
                    raise ValueError(f"Line {row_number}: on/off must be 0 or 1.")
                group_text = str(row["group_id"]).strip()
                try:
                    group_id = int(group_text)
                except (TypeError, ValueError):
                    raise ValueError(f"Line {row_number}: group_id must be a positive integer.")
                if group_id < 1:
                    raise ValueError(f"Line {row_number}: group_id must be a positive integer.")
                pose_fields = [str(row.get(key, "") or "").strip() for key in required[1:8]]
                if state_text == "0":
                    if any(pose_fields):
                        raise ValueError(
                            f"Line {row_number}: spray-OFF rows must leave x,y,z,qx,qy,qz,qw empty."
                        )
                    parsed.append({"spray_on": False, "pose": None, "group_id": group_id})
                else:
                    if not all(pose_fields):
                        raise ValueError(
                            f"Line {row_number}: spray-ON rows require x,y,z and qx,qy,qz,qw."
                        )
                    pose_values = np.asarray([float(value) for value in pose_fields], dtype=np.float64)
                    if not np.all(np.isfinite(pose_values)):
                        raise ValueError(f"Line {row_number}: pose values must be finite.")
                    quaternion_robot = pose_values[3:7]
                    # CSV positions are meters; the inverse selected-robot
                    # transform returns the pose in product CAD coordinates.
                    nozzle_product_m, quaternion_product = (
                        inverse_transform_pose(
                            T_BT, pose_values[:3], quaternion_robot
                        )
                    )
                    nozzle_product = nozzle_product_m / scale_to_m
                    rotation_product = Rotation.from_quat(
                        quaternion_product
                    ).as_matrix()
                    # The nozzle tool's local +Z axis IS the spray direction.
                    direction_product = (
                        rotation_product @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    )
                    direction_product /= max(float(np.linalg.norm(direction_product)), 1e-12)
                    # The spray ray starts at the nozzle and travels along
                    # +Z-tool/spray_direction until it reaches the surface.
                    hole_route = bool(row.get("_hole_route"))
                    surface_product = (nozzle_product.copy() if hole_route else
                        nozzle_product + direction_product * (float(row["_recorded_mm"])/mm_factor))
                    nozzle_world = (transform @ np.append(nozzle_product, 1.0))[:3]
                    surface_world = (transform @ np.append(surface_product, 1.0))[:3]
                    direction_world = product_rotation @ direction_product
                    direction_world /= max(float(np.linalg.norm(direction_world)), 1e-12)
                    normal_world = -direction_world
                    normal_product = -direction_product
                    cell_id = -1 if hole_route else int(
                        self._interactive_spray_surface.find_closest_cell(surface_product)
                    )
                    if cell_id < 0 and not hole_route:
                        raise ValueError(
                            f"Line {row_number}: pose could not be associated with the loaded CAD surface."
                        )
                    pose = {
                        "nozzle_point_world": nozzle_world,
                        "surface_point_world": surface_world,
                        "surface_normal_world": normal_world,
                        "spray_direction_world": direction_world,
                        "nozzle_point_product": nozzle_product,
                        "surface_point_product": surface_product,
                        "surface_point_source": "HOLE_INSERTION_PLANE" if hole_route else "INFERRED_FROM_IMPORTED_POSE",
                        "_hole_route": hole_route,
                        "surface_normal_product": normal_product,
                        "spray_direction_product": direction_product,
                        "nozzle_quaternion_product_xyzw": (
                            quaternion_product / max(float(np.linalg.norm(quaternion_product)), 1e-12)
                        ),
                        "face_index": cell_id,
                        "cell_id": cell_id,
                    }
                    parsed.append({"spray_on": True, "pose": pose, "group_id": group_id})
        except (
            ValueError, TypeError, KeyError, IndexError, ImportError,
            OSError, RuntimeError, np.linalg.LinAlgError
        ) as exc:
            QMessageBox.critical(self, "Import trajectory", f"Invalid trajectory data:\n{exc}")
            return False

        # Build a fresh playback timeline from geometry. The CSV 't' column
        # is metadata only and may be negative, repeated, blank, or non-numeric.
        motion_settings = getattr(self, "_robot_motion_settings", {})
        speed_mm_s = max(
            float(motion_settings.get("painting_speed_mm_s", 150.0)), 1e-6
        )
        spacing_mm = max(
            float(motion_settings.get("waypoint_spacing_mm", 5.0)), 1e-6
        )
        minimum_interval_s = spacing_mm / speed_mm_s
        parsed[0]["t"] = 0.0
        previous_pose = parsed[0]["pose"]
        for index in range(1, len(parsed)):
            previous = parsed[index - 1]
            current = parsed[index]
            interval_s = minimum_interval_s
            if (
                previous["spray_on"] and current["spray_on"]
                and int(previous["group_id"]) == int(current["group_id"])
                and previous["pose"] is not None
                and current["pose"] is not None
            ):
                distance_mm = float(np.linalg.norm(
                    np.asarray(current["pose"]["nozzle_point_world"], dtype=np.float64)
                    - np.asarray(previous["pose"]["nozzle_point_world"], dtype=np.float64)
                )) * mm_factor
                interval_s = max(distance_mm / speed_mm_s, minimum_interval_s)
            current["t"] = float(previous["t"]) + interval_s

        # Validate operator-drawn order, then compact sparse IDs. Older
        # exports can retain gaps after undo (for example groups 1 and 3).
        on_group_ids = [
            int(item["group_id"]) for item in parsed if item["spray_on"]
        ]
        if not on_group_ids:
            QMessageBox.warning(self, "Import trajectory", "CSV contains no spray-ON pose samples.")
            return False

        ordered_source_groups = []
        closed_source_groups = set()
        previous_source_group = None
        for group_id in on_group_ids:
            if group_id != previous_source_group:
                if group_id in closed_source_groups:
                    QMessageBox.critical(
                        self, "Import trajectory",
                        "group_id order is invalid: a spray group appears again after a later group.",
                    )
                    return False
                if previous_source_group is not None:
                    closed_source_groups.add(previous_source_group)
                ordered_source_groups.append(group_id)
                previous_source_group = group_id

        if any(
            later <= earlier
            for earlier, later in zip(ordered_source_groups, ordered_source_groups[1:])
        ):
            QMessageBox.critical(
                self, "Import trajectory",
                "group_id must increase in the operator-drawn order.",
            )
            return False

        source_to_compact_group = {
            source_id: index + 1
            for index, source_id in enumerate(ordered_source_groups)
        }
        # Each OFF marker must identify the next ON group using the original
        # CSV IDs. Then apply the same compaction to ON and OFF rows.
        for index, item in enumerate(parsed):
            if not item["spray_on"]:
                next_on_group = next(
                    (
                        int(next_item["group_id"])
                        for next_item in parsed[index + 1:]
                        if next_item["spray_on"]
                    ),
                    None,
                )
                if next_on_group is not None and int(item["group_id"]) != next_on_group:
                    QMessageBox.critical(
                        self, "Import trajectory",
                        f"Line {index + 2}: OFF group_id must identify the following spray group ({next_on_group}).",
                    )
                    return False

        for item in parsed:
            item["group_id"] = source_to_compact_group[int(item["group_id"])]

        # Spray-OFF rows intentionally contain no pose: MoveIt2 will generate
        # the collision-free transfer. For this application's visualization,
        # hold the most recent valid nozzle pose during those intervals. If
        # the file starts with OFF rows, use the first subsequent ON pose.
        first_pose = next((item["pose"] for item in parsed if item["pose"] is not None), None)
        if first_pose is None:
            QMessageBox.warning(self, "Import trajectory", "CSV contains no spray-ON pose samples.")
            return False
        records = []
        held_pose = first_pose
        for item in parsed:
            if item["pose"] is not None:
                held_pose = item["pose"]
            group_id = int(item["group_id"])
            record = dict(held_pose)
            # ON rows retain the explicit 1-based group ID. OFF rows get a
            # negative internal segment ID so the visualization never draws a
            # transfer line between two human-drawn spray groups.
            record["stroke_id"] = group_id - 1 if item["spray_on"] else -group_id
            record["group_id"] = group_id
            record["spray_on"] = bool(item["spray_on"])
            record["timestamp"] = item["t"]
            record["t_product_s"] = float(item["t"])
            # Match the native route-record schema so imported samples can
            # enter the same additive Stage 3 editing/finalization pipeline.
            record["quaternion_product_xyzw"] = np.asarray(
                record["nozzle_quaternion_product_xyzw"], dtype=np.float64
            ).copy()
            records.append(record)

        timeline = []
        for index in range(1, len(parsed)):
            start = parsed[index - 1]
            end = parsed[index]
            if end["t"] <= start["t"]:
                continue
            same_spray_group = (
                bool(start["spray_on"]) and bool(end["spray_on"])
                and int(start["group_id"]) == int(end["group_id"])
            )
            if same_spray_group:
                timeline.append({
                    "start_s": float(start["t"]), "end_s": float(end["t"]),
                    "start_record": records[index - 1], "end_record": records[index],
                    "spray_on": True, "kind": "IMPORTED_CSV_SPRAY_ON",
                })
            else:
                # Group changes are implicit transfer boundaries. Hold the
                # previous pose; never interpolate a connector between groups.
                timeline.append({
                    "start_s": float(start["t"]), "end_s": float(end["t"]),
                    "start_record": records[index - 1], "end_record": records[index - 1],
                    "spray_on": False, "kind": "IMPORTED_GROUP_TRANSFER_BOUNDARY",
                })

        if not timeline:
            QMessageBox.warning(self, "Import trajectory", "CSV contains no playable time intervals.")
            return False

        imported_count = len(records)
        timing = {
            "safety_status": "SAFE",
            "timeline": timeline,
            "estimated_duration_s": float(parsed[-1]["t"] - parsed[0]["t"]),
            "recorded_replay_duration_s": float(parsed[-1]["t"] - parsed[0]["t"]),
            "total_route_distance_mm": float(np.sum([
                np.linalg.norm(
                    np.asarray(records[i]["nozzle_point_world"])
                    - np.asarray(records[i - 1]["nozzle_point_world"])
                ) * mm_factor
                for i in range(1, len(records))
                if parsed[i - 1]["spray_on"] and parsed[i]["spray_on"]
                and int(parsed[i - 1]["group_id"]) == int(parsed[i]["group_id"])
            ])),
            "spray_distance_mm": 0.0,
        }
        if append and self._interactive_spray_records:
            try:
                records = append_route_records(
                    self._interactive_spray_records, records, gap_s=minimum_interval_s
                )
                timing = self._build_interactive_route_metrics(records)
            except (ValueError, TypeError, KeyError) as exc:
                QMessageBox.critical(self, "Import trajectory", f"Could not append CSV route:\n{exc}")
                return False
            timeline = timing["timeline"]

        self._clear_fast_coverage()
        if append:
            self.clear_transfer_previews(render=False)
        self._interactive_recorded_replay_timer.stop()
        self._interactive_deleted_point_undo_stack = []
        self._interactive_spray_records = records
        self._interactive_recorded_replay_timing = timing
        if append:
            self._interactive_spray_stroke_id = max(int(r["stroke_id"]) for r in records)
            self._interactive_spray_start_timestamp = time.monotonic() - max(
                float(r.get("t_product_s", 0.0)) for r in records
            )
        self._interactive_spray_route_optimization = {
            "algorithm": "IMPORTED_SPATIAL_ROUTE_WITH_DERIVED_TIMING",
            "stroke_count": len({
                int(r["group_id"]) for r in records
                if r.get("spray_on", int(r["stroke_id"]) >= 0)
            }),
            "optimality": "EXTERNAL_SEQUENCE_PRESERVED",
        }
        self._interactive_spray_replay_button_state = None
        self._refresh_interactive_recorded_path_actor()
        self.recorded_path_replay_button.setEnabled(True)
        self.recorded_path_status_label.setText(
            f"CSV LOADED · {len(records):,} samples · {timeline[-1]['end_s']:.2f} s"
        )
        self.recorded_path_time_label.setText(
            f"IMPORTED ROUTE  |  {timeline[-1]['end_s'] - timeline[0]['start_s']:.2f} s"
        )
        QMessageBox.information(
            self, "Import trajectory",
            f"Loaded {len(records):,} samples from {len(filenames)} CSV files for simulation.\\n"
            "CSV timestamps are ignored; playback timing is derived from spatial distance and configured painting speed.\\n"
            "Rows contain selected-robot-base XYZ in meters, XYZW quaternion, and group_id; all rows are spray poses.\\n"
            "A group_id change marks an implicit SPRAY-OFF transfer boundary; no connector is interpolated.\\n"
            "Legacy CSV files containing the on/off column are also accepted."
        )
        self.plotter.render()
        return True

    def _on_interactive_paint_display_mode_changed(self, show_paint_color):
        self._interactive_spray_display_mode = (
            "paint_color" if show_paint_color else "thickness"
        )
        for button in (
            getattr(self, "interactive_paint_color_view_button", None),
            getattr(self, "recorded_path_color_view_button", None),
        ):
            if button is not None:
                button.blockSignals(True)
                button.setChecked(bool(show_paint_color))
                button.setText(
                    "VIEW: PAINT COLOR" if button is self.recorded_path_color_view_button
                    else "ACTUAL PAINT COLOR"
                )
                button.blockSignals(False)
        self._interactive_refresh_paint_visual(render=True)

    def _interactive_selected_paint_rgb(self):
        color = str(getattr(self, "_trajectory_paint_color_hex", None) or "#D95B43")
        color = color.lstrip("#")
        try:
            return np.asarray([int(color[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
        except (ValueError, TypeError):
            return np.asarray([217.0, 91.0, 67.0], dtype=np.float64)

    @staticmethod
    def _format_route_time(seconds):
        value = max(float(seconds), 0.0)
        hours = int(value // 3600.0)
        minutes = int((value % 3600.0) // 60.0)
        whole_seconds = int(round(value % 60.0))
        if whole_seconds >= 60:
            whole_seconds = 0
            minutes += 1
        if minutes >= 60:
            minutes = 0
            hours += 1
        return (
            f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}"
            if hours else f"{minutes:02d}:{whole_seconds:02d}"
        )

    def _build_interactive_route_metrics(self, records):
        """Time spray strokes only; MoveIt2 owns inter-stroke transfer planning."""
        if not records:
            return {"spray_distance_mm": 0.0, 
                    "total_route_distance_mm": 0.0, "estimated_duration_s": 0.0,
                    "recorded_replay_duration_s": 0.0, "timeline": [],
                    "safety_status": "NO_ROUTE"}
        mm_factor = self._get_source_mm_factor()
        if mm_factor is None or not np.isfinite(mm_factor) or mm_factor <= 0.0:
            raise ValueError("A known source coordinate unit is required for route distances.")
        settings = getattr(self, "_robot_motion_settings", {})
        speed = float(settings.get("painting_speed_mm_s", 150.0))
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("Robot painting speed must be greater than zero.")
        points = np.asarray([r["nozzle_point_product"] for r in records], dtype=np.float64)
        stroke_ids = np.asarray([r["stroke_id"] for r in records], dtype=np.int64)
        same_stroke=stroke_ids[1:]==stroke_ids[:-1]
        distances=np.linalg.norm(np.diff(points,axis=0),axis=1)*mm_factor
        # Normal finalized strokes are contiguous. Avoid a complete scan for
        # each group; retain the historical noncontiguous metric fallback.
        if len(np.unique(stroke_ids))==1+np.count_nonzero(~same_stroke):
            spray_distance=float(np.sum(distances[same_stroke]))
        else:
            spray_distance=0.0
            for stroke_id in dict.fromkeys(stroke_ids.tolist()):
                ids=np.flatnonzero(stroke_ids==stroke_id)
                if len(ids)>1:
                    spray_distance+=float(np.sum(np.linalg.norm(np.diff(points[ids],axis=0),axis=1))*mm_factor)
        timeline, elapsed = [], 0.0
        atx_speeds = set()
        # Transfer motion is planned separately by MoveIt2; this is only a
        # short spray-off timeline marker, not a robot controller frequency.
        off_tick = 0.01
        for i in range(1, len(records)):
            first, second = records[i - 1], records[i]
            if int(first["stroke_id"]) != int(second["stroke_id"]):
                # OFF is a controller-state marker only. MoveIt2 plans the transfer.
                timeline.append({"start_s": elapsed, "end_s": elapsed + off_tick,
                                 "start_record": first, "end_record": first,
                                 "spray_on": False, "kind": "SPRAY_OFF_MOVEIT2_TRANSFER_MARKER"})
                elapsed += off_tick
                continue
            distance=float(distances[i-1])
            if distance <= 1e-12:
                continue
            default_speed=(float(settings.get("at2_min_paint_speed_mm_s",20.))
                if all(r.get("_hole_route") or r.get("surface_point_source")=="HOLE_INSERTION_PLANE"
                       for r in (first,second)) else speed)
            selected=min([default_speed]+[float(r["_analysed_bore_speed_mm_s"]) for r in (first,second)
                       if r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
                       and r.get("_analysed_bore_configured_mm_s")==speed])
            first_atx = first.get("_atx_target_speed_mm_s")
            second_atx = second.get("_atx_target_speed_mm_s")
            if (first_atx is not None and first_atx == second_atx
                    and np.isfinite(first_atx) and 0. < first_atx <= 350.):
                selected = float(first_atx)
                atx_speeds.add(selected)
                # Explicit internal bore ATX uses wall-impact arc length.
                # Manual Hole and other groups use the finalized nozzle arc.
                if all(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
                       for r in (first,second)):
                    distance = float(np.linalg.norm(
                        np.asarray(second["surface_point_product"]) -
                        np.asarray(first["surface_point_product"]))) * mm_factor
            duration = distance / selected
            timeline.append({"start_s": elapsed, "end_s": elapsed + duration,
                             "start_record": first, "end_record": second,
                             "spray_on": True, "kind": "SPRAY_ON_ROBOT_SPEED"})
            elapsed += duration
        return {"spray_distance_mm": float(spray_distance), 
                "total_route_distance_mm": float(spray_distance),
                "estimated_duration_s": float(elapsed), "recorded_replay_duration_s": float(elapsed),
                "painting_speed_mm_s": speed, "timeline": timeline,
                "atx_speeds_mm_s": sorted(atx_speeds),
                "safety_status": "SAFE",
                "transfer_planning": "DELEGATED_TO_MOVEIT2"}

    def _optimize_interactive_recorded_path(self, refresh_actor=True):
        """Finalize spray strokes; schedule separate, non-executable CAD previews."""
        records = list(self._interactive_spray_records)
        from core.standard_drafts import has_standard_drafts
        if any(r.get("_atx_side_edited") for r in records):
            self.clear_transfer_previews(render=False)
            self._interactive_recorded_replay_timing=None
            self.recorded_path_status_label.setText("SIDE WAYPOINTS EDITED · FINISH SPRAY PATH TO RECHECK")
            self.recorded_path_replay_button.setEnabled(False)
            self.route_readiness_changed.emit(False)
            return False
        if has_standard_drafts(records):
            self.clear_transfer_previews(render=False)
            self._interactive_recorded_replay_timing = None
            self.recorded_path_status_label.setText("STANDARD CONTROL WAYPOINTS · FINISH SPRAY PATH FIRST")
            self.recorded_path_replay_button.setEnabled(False)
            self.recorded_path_export_button.setEnabled(bool(records))
            self.route_readiness_changed.emit(False)
            return False
        if len(records) < 2:
            self.clear_transfer_previews(render=False)
            self.recorded_path_status_label.setText("DRAW AT LEAST TWO SPRAY POINTS")
            self.recorded_path_replay_button.setEnabled(False)
            self.recorded_path_export_button.setEnabled(bool(records))
            self.route_readiness_changed.emit(False)
            return False
        seen, previous = set(), None
        for record in records:
            sid = int(record["stroke_id"])
            if sid != previous:
                if sid in seen:
                    self.clear_transfer_previews(render=False)
                    self.recorded_path_status_label.setText("ROUTE BLOCKED · NON-CONTIGUOUS STROKE DATA")
                    self.recorded_path_replay_button.setEnabled(False)
                    self.recorded_path_export_button.setEnabled(bool(records))
                    self.route_readiness_changed.emit(False)
                    return False
                seen.add(sid)
                previous = sid
        # Negative IDs are spray-OFF transition markers, not spray groups.
        stroke_count = len({
            int(record["group_id"])
            for record in records
            if bool(record.get("spray_on", int(record["stroke_id"]) >= 0))
        })
        self._interactive_spray_records = records
        metrics = self._build_interactive_route_metrics(records)
        self._interactive_recorded_replay_timing = metrics
        self._interactive_spray_route_optimization = {
            "algorithm": "USER_DRAWN_SPRAY_STROKES_ONLY",
            "stroke_count": stroke_count, "stroke_order": "PRESERVED",
            "stroke_directions": "PRESERVED", "transfer_planning": "DELEGATED_TO_MOVEIT2",
        }
        ready = metrics["safety_status"] == "SAFE" and any(e["spray_on"] for e in metrics["timeline"])
        self.recorded_path_replay_button.setEnabled(ready)
        self.recorded_path_export_button.setEnabled(bool(records))
        speed = float(self._robot_motion_settings.get("painting_speed_mm_s", 150.0))
        atx_speeds = metrics.get("atx_speeds_mm_s", [])
        speed_label = ("ATX GROUP SPEEDS: " + ", ".join(f"{s:.2f}" for s in atx_speeds) + " mm/s"
                       if atx_speeds else f"{speed:.1f} mm/s configured"
                       + (f"; Hole {self._robot_motion_settings.get('at2_min_paint_speed_mm_s',20.):.1f} mm/s"
                          if any(r.get("_hole_route") for r in records) else "")
                       + ("; bore fallback to 50 mm/s if required" if any(
                           r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in records) else ""))
        self.recorded_path_time_label.setText(
            f"SPRAY {metrics['spray_distance_mm']:.1f} mm  |  "
            f"SPRAY TIME {self._format_route_time(metrics['estimated_duration_s'])}  |  {speed_label}"
        )
        self.recorded_path_status_label.setText(
            f"{stroke_count} SPRAY STROKES · ORDER PRESERVED · MOVEIT2 GENERATES TRANSFERS"
        )
        self._interactive_route_optimization_metrics = {"stroke_count": stroke_count}
        if refresh_actor:
            self._refresh_interactive_recorded_path_actor()
        self.route_readiness_changed.emit(bool(ready))
        self._schedule_automatic_transfers()
        return bool(ready)

    def _interactive_stroke_ranges(self):
        """Return contiguous stroke ranges in the exact recorded drawing order."""
        records = self._interactive_spray_records
        ranges = []
        if not records:
            return ranges
        start = 0
        stroke_id = int(records[0]["stroke_id"])
        for index in range(1, len(records)):
            current_id = int(records[index]["stroke_id"])
            if current_id != stroke_id:
                ranges.append({
                    "stroke_id": stroke_id,
                    "start": start,
                    "end": index - 1,
                    "records": records[start:index],
                })
                start = index
                stroke_id = current_id
        ranges.append({
            "stroke_id": stroke_id,
            "start": start,
            "end": len(records) - 1,
            "records": records[start:],
        })
        return ranges

    def set_recorded_group_highlight(self,group_id):
        """Display-only group selection; never changes the editable point selection."""
        self._recorded_group_highlight_id=None if group_id is None else int(group_id)
        self._draw_recorded_group_highlight()

    def _draw_recorded_group_highlight(self,*,render=True):
        actor=getattr(self,"_recorded_group_highlight_actor",None)
        if actor is not None:
            self.plotter.remove_actor(actor,render=False)
        self._recorded_group_highlight_actor=None
        gid=getattr(self,"_recorded_group_highlight_id",None)
        if gid is not None:
            from core.recorded_painting_areas import area_member_ids
            member_ids=area_member_ids(self._interactive_spray_records,gid)
            points=np.asarray([record["nozzle_point_world"]
                for record in self._interactive_spray_records
                if bool(record.get("spray_on",True))
                and int(record.get("group_id",int(record.get("stroke_id",0))+1)) in member_ids
                and not (getattr(self,"_side_compensated_preview",None) and record.get("_atx_side_source_group") is not None)],dtype=float).reshape(-1,3)
            if len(points):
                # One non-pickable point cloud; no per-waypoint actors,
                # no editing indices, no geometry or analysis changes.
                self._recorded_group_highlight_actor=self.plotter.add_mesh(
                    pv.PolyData(points),color="#00E5FF",point_size=24.,
                    style="points",render_points_as_spheres=True,opacity=.55,
                    lighting=False,pickable=False,reset_camera=False,render=False,
                    name="recorded_group_highlight")
            else:
                self._recorded_group_highlight_id=None
        if render:
            self.plotter.render()

    def set_side_compensated_preview(self,enabled,product,conveyor,*,refresh=True,virtual=False):
        self._side_compensated_preview=(np.asarray(product,float).copy(),float(conveyor),bool(virtual)) if enabled else None
        if refresh:self._refresh_interactive_recorded_path_actor(invalidate_coverage=False)

    def _draw_side_compensated_preview(self,records,config):
        from core.atx_side_surface import compensated_record_strokes
        product,conveyor=config[:2]
        virtual=len(config)>2 and config[2]
        factor=self._get_source_mm_factor()
        if factor is None or factor<=0:return
        strokes=compensated_record_strokes(records,product,self._actor_matrix_array(),factor,conveyor,virtual=virtual)
        if not strokes:return
        lines=[];cells=[];offset=0
        for stroke in strokes:
            points=stroke["points"]
            lines.append(points);cells.append(np.r_[len(points),np.arange(offset,offset+len(points))]);offset+=len(points)
        cloud=pv.PolyData(np.concatenate(lines));cloud.lines=np.concatenate(cells)
        self._interactive_spray_route_actors.append(self.plotter.add_mesh(cloud,color="#38d9e6",
            line_width=4.,lighting=False,pickable=False,render=False,reset_camera=False))
        self._interactive_spray_route_actors.append(self.plotter.add_points(cloud.points,color="#38d9e6",
            point_size=6.,render_points_as_spheres=True,pickable=False,render=False,reset_camera=False))
        self._interactive_spray_route_actors.append(self.plotter.add_text(
            ("SIDE BASELINE · VIRTUAL ALIGNMENT ONLY" if virtual else "SIDE BASELINE · COMPENSATED TCP PREVIEW")+
            "\nOrange = unscheduled original anchors; not motion",
            position="upper_left",font_size=9,color="#38d9e6",render=False,name="side_baseline_preview"))

    def _refresh_interactive_recorded_path_actor(self, *, invalidate_coverage=True):
        if invalidate_coverage and (
            getattr(self, "_fast_coverage_actor", None) is not None
            or getattr(self, "_fast_coverage_job", None) is not None
        ):
            self._clear_fast_coverage()
        # Remove the legacy consolidated route actor explicitly. Older route
        # renderers stored this red line outside _interactive_spray_route_actors,
        # so rebuilding the newer per-stroke actors could leave it visible.
        legacy_path_actor = getattr(self, "_interactive_spray_path_actor", None)
        if legacy_path_actor is not None:
            try:
                self.plotter.remove_actor(legacy_path_actor, render=False)
            except Exception:
                pass
        self._interactive_spray_path_actor = None

        for actor in getattr(self, "_interactive_spray_route_actors", []):
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._interactive_spray_route_actors = []
        self._transfer_preview_actors = []
        self._interactive_spray_path_actor = None
        self._interactive_spray_points_actor = None
        records = self._interactive_spray_records
        config=getattr(self,"_side_compensated_preview",None)
        side_preview=bool(config and any(r.get("_atx_side_source_group") is not None for r in records))
        if side_preview:
            self._draw_side_compensated_preview(records,config)
            # Compensated points are display-only, never editable raw points.
            records=[r for r in records if r.get("_atx_side_source_group") is None]
        if any(r.get("_atx_side_unscheduled_anchors") for r in self._interactive_spray_records):
            from core.atx_side_surface import recorded_unscheduled_points
            factor=self._get_source_mm_factor()
            if factor and factor>0:
                missed=recorded_unscheduled_points(self._interactive_spray_records,self._actor_matrix_array(),factor)
                if len(missed):
                    self._interactive_spray_route_actors.append(self.plotter.add_points(missed,color="#ff8c42",
                        point_size=10.,render_points_as_spheres=True,pickable=False,render=False,reset_camera=False))
        if not records:
            self.clear_transfer_previews(render=False)
            self._draw_recorded_group_highlight(render=False)
            if side_preview:self.plotter.render()
            return

        segment_ids = np.asarray(
            [item["stroke_id"] for item in records], dtype=np.int64
        )
        starts = np.r_[0, np.flatnonzero(np.diff(segment_ids) != 0) + 1]
        ends = np.r_[starts[1:], len(records)]
        from core.waypoint_display import (UNANALYZED_COLOR,PASSED_COLOR,CORRECTED_COLOR,
            FAILED_COLOR,ROUTE_LINE_COLOR,ENDPOINT_COLOR,DYNAMIC_BLOCKED_COLOR)
        statuses=np.asarray([item.get("_reachability_status","") for item in records])
        corrected_mask=statuses=="CORRECTED_REACHABLE"
        passed_mask=statuses=="ORIGINAL_REACHABLE"
        failed_mask=np.isin(statuses,("UNREACHABLE","UNRESOLVED"))
        pending_mask=~(corrected_mask|passed_mask|failed_mask)
        categories=((pending_mask,UNANALYZED_COLOR),(passed_mask,PASSED_COLOR),
                    (failed_mask,FAILED_COLOR),(corrected_mask,CORRECTED_COLOR))
        dynamic_blocked=(passed_mask|corrected_mask)&np.asarray([
            item.get("_fixed_x_dynamic_status")=="GEOMETRY_ONLY" for item in records])
        # Retain the geometric arrow colors, but make TCP markers orange
        # for a section that failed the most recent dynamic preflight.
        point_categories=tuple((mask&~dynamic_blocked,color) for mask,color in categories)+(
            (dynamic_blocked,DYNAMIC_BLOCKED_COLOR),)

        # Batch all independent stroke lines and glyphs. A dense generated
        # route can contain thousands of poses and hundreds of groups; creating
        # or rendering a separate actor for every group overwhelms older GPUs.
        route_positions = np.asarray([r["nozzle_point_world"] for r in records], dtype=np.float64)
        directions = np.asarray([r["spray_direction_world"] for r in records], dtype=np.float64)
        line_chunks, line_cells = [], []
        endpoint_positions, endpoint_directions, endpoint_radii = [], [], []
        offset = 0
        marker_spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        start_radius = max(marker_spacing * 0.90, 1.2)
        end_radius = max(marker_spacing * 0.55, 0.8)

        def add_spray_arrows(points, directions, color, limit):
            direction_lengths = np.linalg.norm(directions, axis=1)
            valid = np.isfinite(direction_lengths) & (direction_lengths > 1e-12)
            if not np.any(valid):
                return
            points,directions,lengths=points[valid],directions[valid],direction_lengths[valid]
            # Display-only cap: never resample, drop or modify a painting
            # waypoint. All TCP markers remain independently pickable.
            if len(points)>limit:
                take=np.linspace(0,len(points)-1,limit,dtype=np.int64)
                points,directions,lengths=points[take],directions[take],lengths[take]
            arrow_data = pv.PolyData(points)
            arrow_data["spray_direction"] = directions / lengths[:,None]
            arrow_source = pv.Arrow(
                scale=max(marker_spacing * 1.25, 1.5),
                tip_length=0.35, tip_radius=0.14, shaft_radius=0.045,
                shaft_resolution=6, tip_resolution=8,
            )
            arrow_mesh = arrow_data.glyph(orient="spray_direction",scale=False,geom=arrow_source)
            actor = self.plotter.add_mesh(arrow_mesh,color=color,lighting=False,pickable=False,
                                         render=False,reset_camera=False)
            self._interactive_spray_route_actors.append(actor)

        for start_index, end_index in zip(starts, ends):
            points = route_positions[start_index:end_index]
            if len(points) < 2:
                continue
            guide=records[int(start_index)].get("_standard_guide")
            if guide:
                transform=self._actor_matrix_array()
                line_points=np.asarray([item["nozzle_point_product"] for item in guide])@transform[:3,:3].T+transform[:3,3]
            else:
                line_points=points
            line_chunks.append(line_points)
            line_cells.append(np.r_[len(line_points),np.arange(offset,offset+len(line_points),dtype=np.int64)])
            offset+=len(line_points)
            endpoint_positions.extend((points[0],points[-1]))
            endpoint_directions.extend((points[1]-points[0],points[-1]-points[-2]))
            endpoint_radii.extend((start_radius,end_radius))

        if line_chunks:
            path=pv.PolyData(np.concatenate(line_chunks))
            path.lines=np.concatenate(line_cells)
            actor=self.plotter.add_mesh(path,color=ROUTE_LINE_COLOR,opacity=.65,
                line_width=3.,lighting=False,pickable=False,render=False,reset_camera=False)
            self._interactive_spray_route_actors.append(actor)

        # Arrow colors show geometry; orange TCP markers identify sections
        # blocked by the last dynamic preflight. Bound the display workload.
        eligible=np.ones(len(records),dtype=bool)
        for start_index,end_index in zip(starts,ends):
            if end_index-start_index<2 and not corrected_mask[start_index]:
                eligible[start_index:end_index]=False
        count=int(np.count_nonzero(eligible))
        for mask,color in categories:
            arrow_mask=mask&eligible
            size=int(np.count_nonzero(arrow_mask))
            if size:
                limit=size if count<=1000 else 1+int(996*size/count)
                add_spray_arrows(route_positions[arrow_mask],directions[arrow_mask],color,limit)

        if endpoint_positions:
            ep=np.asarray(endpoint_positions); ed=np.asarray(endpoint_directions); radii=np.asarray(endpoint_radii)
            # Every actual endpoint remains pickable in the TCP point actor.
            # Bound decorative endpoint glyphs even for thousands of tiny groups.
            if len(ep)>800:
                groups=np.linspace(0,len(ep)//2-1,400,dtype=np.int64)
                take=np.column_stack((2*groups,2*groups+1)).ravel()
                ep,ed,radii=ep[take],ed[take],radii[take]
            for points,color,radius in ((ep[::2],ENDPOINT_COLOR,start_radius),(ep[1::2],ENDPOINT_COLOR,end_radius)):
                sphere_data=pv.PolyData(points)
                sphere_mesh=sphere_data.glyph(orient=False,scale=False,geom=pv.Sphere(radius=radius,theta_resolution=8,phi_resolution=8))
                actor=self.plotter.add_mesh(sphere_mesh,color=color,opacity=.18,lighting=False,pickable=False,
                                            render=False,reset_camera=False)
                self._interactive_spray_route_actors.append(actor)
            length=np.linalg.norm(ed,axis=1)
            valid=np.isfinite(length)&(length>1e-12)
            if np.any(valid):
                axis=ed[valid]/length[valid,None]
                arrow_data=pv.PolyData(ep[valid]-axis*radii[valid,None]*.55)
                arrow_data["route_direction"]=axis
                arrow_data["marker_radius"]=radii[valid]
                glyph=arrow_data.glyph(orient="route_direction",scale="marker_radius",factor=1.,
                    geom=pv.Arrow(scale=1.10,tip_length=.38,tip_radius=.20,shaft_radius=.075,
                                  shaft_resolution=6,tip_resolution=8))
                actor=self.plotter.add_mesh(glyph,color="#FFFFFF",lighting=False,pickable=False,
                                            render=False,reset_camera=False)
                self._interactive_spray_route_actors.append(actor)

        # A TCP has exactly one pickable status marker. No differently
        # colored overlay, original-pose ghost, or competing route gradient.
        control_mask=np.asarray([bool(item.get("_is_control_point",True)) for item in records])
        point_actors=[]
        for status_mask,color in point_categories:
            for mask,point_size in ((status_mask&control_mask,15.),
                                    (status_mask&~control_mask,6. if color==UNANALYZED_COLOR else 9.)):
                if not np.any(mask):
                    continue
                data=pv.PolyData(route_positions[mask])
                n=int(np.count_nonzero(mask))
                data.verts=np.column_stack((np.ones(n,dtype=np.int64),np.arange(n,dtype=np.int64))).ravel()
                actor=self.plotter.add_mesh(data,color=color,point_size=point_size,opacity=1.,
                    render_points_as_spheres=True,lighting=False,pickable=True,render=False,reset_camera=False)
                point_actors.append(actor)
                self._interactive_spray_route_actors.append(actor)
        self._interactive_spray_points_actor=point_actors[0] if point_actors else None

        labels=((pending_mask,"LIGHT YELLOW · Not analyzed"),
                (passed_mask,"GREEN · Passed (unchanged)"),
                (corrected_mask,"BLUE · Passed (modified)"),
                (dynamic_blocked,"ORANGE TCP · Last dynamic preflight blocked (section)"),
                (statuses=="UNREACHABLE","RED · Failed"),
                (statuses=="UNRESOLVED","RED · Unsolved (retained)"))
        legend_lines=[f"{label}: {int(np.count_nonzero(mask))}" for mask,label in labels if np.any(mask)]
        if legend_lines:
            legend = self.plotter.add_text(
                "TRAJECTORY ANALYSIS\n" + "\n".join(legend_lines),
                position="upper_right", font_size=9, color="#FFFFFF",
                name="reachability_status_legend", render=False,
            )
            self._interactive_spray_route_actors.append(legend)

        if not side_preview:
            self._draw_transfer_previews()
            self._schedule_automatic_transfers()
        self._draw_recorded_group_highlight(render=False)
        self.plotter.render()

    def set_transfer_sprayer_profile(self, profile):
        profile = dict(profile or {})
        if profile != getattr(self, "_transfer_sprayer_profile", None):
            self.clear_transfer_previews()
            self._transfer_sprayer_profile = profile
            self._schedule_automatic_transfers()

    def clear_transfer_previews(self, _checked=False, *, render=True):
        job=getattr(self,"_transfer_job",None)
        if job is not None:
            job.cancel.set()
        for actor in getattr(self, "_transfer_preview_actors", []):
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
            actors = getattr(self, "_interactive_spray_route_actors", [])
            if actor in actors:
                actors.remove(actor)
        self._transfer_preview_actors = []
        self._transfer_previews = {}
        self._transfer_preview_context = None
        timer = getattr(self, "_automatic_transfer_timer", None)
        if timer is not None:
            timer.stop()
        if hasattr(self, "transfer_preview_status_label"):
            self.transfer_preview_status_label.setText(
                "SPRAY-OFF TRANSFERS: generated automatically after FINISH SPRAY PATH.")
            self.transfer_preview_status_label.setToolTip("")
        if render and hasattr(self, "plotter"):
            self.plotter.render()

    def _transfer_context(self):
        from core.conveyor_group_report import route_signature
        product = self.current_mesh
        return (route_signature(self._interactive_spray_records),
                id(product),
                self._get_source_mm_factor(),
                tuple(self._actor_matrix_array().ravel()),
                float(self._robot_motion_settings["waypoint_spacing_mm"]))

    def _draw_transfer_previews(self):
        if self._transfer_preview_context is None:
            return
        try:
            if self._transfer_context() != self._transfer_preview_context:
                self.clear_transfer_previews(render=False)
                return
        except (ValueError, TypeError, RuntimeError):
            self.clear_transfer_previews(render=False)
            return
        if not self._transfer_previews:
            return
        from core.transfer_preview import transfer_arrow_markers
        matrix=self._actor_matrix_array()
        factor=self._get_source_mm_factor()
        chunks,cells,origins,directions,lengths=[],[],[],[],[]
        offset=0
        for preview in self._transfer_previews.values():
            points=(preview.positions_mm/factor)@matrix[:3,:3].T+matrix[:3,3]
            if len(points)<2:
                continue
            chunks.append(points)
            cells.append(np.r_[len(points),np.arange(offset,offset+len(points),dtype=np.int64)])
            offset+=len(points)
            o,d,l=transfer_arrow_markers(points)
            if len(o):
                origins.append(o); directions.append(d); lengths.append(l)
        if chunks:
            poly=pv.PolyData(np.concatenate(chunks)); poly.lines=np.concatenate(cells)
            line=self.plotter.add_mesh(poly,color="#FFFFFF",line_width=3,opacity=.45,
                lighting=False,pickable=False,render=False,reset_camera=False)
            self._transfer_preview_actors.append(line)
            self._interactive_spray_route_actors.append(line)
        if origins:
            o,d,l=np.concatenate(origins),np.concatenate(directions),np.concatenate(lengths)
            if len(o)>1000:
                take=np.linspace(0,len(o)-1,1000,dtype=np.int64)
                o,d,l=o[take],d[take],l[take]
            data=pv.PolyData(o); data["transfer_direction"]=d; data["transfer_arrow_length"]=l
            glyph=data.glyph(orient="transfer_direction",scale="transfer_arrow_length",factor=1.,
                geom=pv.Arrow(scale=1.,tip_length=.4,tip_radius=.20,shaft_radius=.06,
                              shaft_resolution=6,tip_resolution=8))
            actor=self.plotter.add_mesh(glyph,color="#FFFFFF",opacity=.45,lighting=False,
                pickable=False,render=False,reset_camera=False)
            self._transfer_preview_actors.append(actor)
            self._interactive_spray_route_actors.append(actor)
        solid_count=sum(p.collision_mode!="SURFACE_ONLY" for p in self._transfer_previews.values())
        surface_count=len(self._transfer_previews)-solid_count
        lines=["WHITE PATHS / ARROWS: SPRAY-OFF CAD PREVIEW"]
        if solid_count: lines.append(f"{solid_count} SOLID CAD PREVIEW(S)")
        if surface_count: lines.append(f"{surface_count} OPEN MESH PREVIEW(S) · SURFACE ONLY · INTERIOR NOT CHECKED")
        lines.append("ROBOT MOTION NOT VALIDATED")
        legend=self.plotter.add_text("\n".join(lines),position="lower_left",font_size=9,
            color="#FFFFFF",name="spray_off_transfer_legend",render=False)
        self._transfer_preview_actors.append(legend)
        self._interactive_spray_route_actors.append(legend)

    def _schedule_automatic_transfers(self):
        """Debounce edits; never plan during active drawing or replay."""
        timer = getattr(self, "_automatic_transfer_timer", None)
        replay = getattr(self, "_interactive_recorded_replay_timer", None)
        if (timer is None or self._interactive_spray_active
                or (replay is not None and replay.isActive())
                or len(self._interactive_spray_records) < 2
                or getattr(self, "current_mesh", None) is None
                or not getattr(self, "_transfer_sprayer_profile", None)):
            return
        try:
            context=self._transfer_context()
            job=getattr(self,"_transfer_job",None)
            if job is not None and context!=job.context:
                job.cancel.set()
            if context != self._transfer_preview_context:
                timer.start(150)
                self.transfer_preview_status_label.setText("SPRAY-OFF TRANSFERS: calculating…")
                self.transfer_preview_status_label.setToolTip("")
        except (ValueError, TypeError, RuntimeError, AttributeError, KeyError):
            pass

    def _generate_automatic_transfer_previews(self):
        """Start/poll a single private worker; never block the Qt event loop."""
        job=getattr(self,"_transfer_job",None)
        replay=getattr(self,"_interactive_recorded_replay_timer",None)
        if self._interactive_spray_active or (replay is not None and replay.isActive()):
            if job is not None:
                job.cancel.set()
            return
        records=self._interactive_spray_records
        if len(records)<2 or self.current_mesh is None:
            if job is not None:
                job.cancel.set()
            return
        try:
            if job is not None:
                # Cancelled work is never allowed to overlap a replacement.
                if job.thread.is_alive():
                    self._automatic_transfer_timer.start(150)
                    return
                self._transfer_job=None
                message=job.poll()
                context=self._transfer_context()
                if not job.cancel.is_set() and job.context==context and message is not None:
                    kind,value=message
                    if kind=="error":
                        self._transfer_preview_context=context
                        self.transfer_preview_status_label.setText(f"SPRAY-OFF TRANSFERS FAILED: {value}")
                        return
                    previews,failures,pairs,details=value
                    self._transfer_preview_context=context
                    self._transfer_previews=previews
                    # Append transfer actors only, not a second copy of every
                    # painting marker; keep the coverage overlay untouched.
                    for actor in self._transfer_preview_actors:
                        self.plotter.remove_actor(actor,render=False)
                        if actor in self._interactive_spray_route_actors:
                            self._interactive_spray_route_actors.remove(actor)
                    self._transfer_preview_actors=[]
                    self._draw_transfer_previews()
                    self.plotter.render()
                    for line in details:
                        print(f"[AUTO TRANSFER] {line}",flush=True)
                    open_count=sum(p.collision_mode=="SURFACE_ONLY" for p in previews.values())
                    hole_count=sum(p.method=="HOLE_AXIS_TRANSFER" for p in previews.values())
                    self.transfer_preview_status_label.setText(
                        f"SPRAY-OFF CAD PREVIEWS: {len(previews)}/{len(pairs)} · "
                        f"{hole_count} hole-axis · {len(failures)} unplanned"
                        +(f" · {open_count} surface-only (interior unchecked)" if open_count else "")
                        +" · Robot motion not validated")
                    self.transfer_preview_status_label.setToolTip("\n".join(details))
                    return
            context=self._transfer_context()
            if context==self._transfer_preview_context:
                return
            self.clear_transfer_previews(render=False)
            from core.transfer_preview import TransferPreviewJob,ordered_group_connections
            if not ordered_group_connections(records):
                self._transfer_preview_context=context
                self.transfer_preview_status_label.setText("SPRAY-OFF CAD PREVIEWS: no group boundaries")
                return
            profile=getattr(self,"_transfer_sprayer_profile",None)
            if not profile:
                raise ValueError("Configure the active sprayer first.")
            snapshot=[dict(stroke_id=int(r["stroke_id"]),group_id=int(r.get("group_id",int(r["stroke_id"])+1)),
                spray_on=bool(r.get("spray_on",int(r["stroke_id"])>=0)),_repeat_count=int(r.get("_repeat_count",1)),
                _hole_route=bool(r.get("_hole_route",False)),surface_point_source=r.get("surface_point_source"),
                nozzle_point_product=np.asarray(r["nozzle_point_product"],dtype=float).copy(),
                quaternion_product_xyzw=np.asarray(r["quaternion_product_xyzw"],dtype=float).copy()) for r in records]
            self._transfer_job=TransferPreviewJob(
                vertices=np.array(self.current_mesh.vertices,dtype=float,copy=True),
                faces=np.array(self.current_mesh.faces,copy=True),records=snapshot,
                profile=dict(profile),mm_per_unit=float(self._get_source_mm_factor()),
                spacing_mm=float(self._robot_motion_settings["waypoint_spacing_mm"]),context=context)
            self.transfer_preview_status_label.setText("SPRAY-OFF TRANSFERS: calculating in background…")
            self._automatic_transfer_timer.start(150)
        except (ValueError,TypeError,RuntimeError,TimeoutError,KeyError,AttributeError,ImportError) as exc:
            self.transfer_preview_status_label.setText(f"SPRAY-OFF TRANSFERS FAILED: {exc}")
            print(f"[AUTO TRANSFER] {exc}",flush=True)

    def apply_reachability_analysis(self, analysis):
        """Apply corrected selected-robot poses and retain original/corrected/failed markers."""
        results = list(analysis.get("results", []))
        records = self._interactive_spray_records
        if len(results) > len(records):
            raise ValueError(
                "Reachability result count exceeds the current recorded route."
            )
        if len(results) < len(records) and not bool(analysis.get("stopped", False)):
            raise ValueError(
                "An incomplete reachability result was received without a stop request."
            )

        transform = np.asarray(
            analysis.get("product_transform"), dtype=np.float64
        )
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("Reachability result contains an invalid product transform.")
        if not np.allclose(
            self._actor_matrix_array(), transform, atol=1e-9
        ):
            raise ValueError(
                "The product pose changed during reachability analysis. "
                "Run the analysis again with the current product pose."
            )
        rotation = self._interactive_product_rotation_matrix(transform[:3, :3])

        dynamics_by_row={}
        if analysis.get("fixed_x_filter"):
            for section in (analysis.get("fixed_x_dynamics") or {}).get("sections",[]):
                for row in section.get("source_rows",[]):
                    dynamics_by_row[int(row)]=section.get("status")
        for index, (record, result) in enumerate(zip(records, results)):
            record.pop("_fixed_x_dynamic_status",None)
            if index+1 in dynamics_by_row:
                record["_fixed_x_dynamic_status"]=dynamics_by_row[index+1]
            if int(result.get("index", index)) != index:
                raise ValueError("Reachability result order does not match the recorded route.")

            # Preserve the input pose before applying any selected correction.
            record["_reachability_original_nozzle_point_world"] = np.asarray(
                record["nozzle_point_world"], dtype=np.float64
            ).copy()
            record["_reachability_original_quaternion_product_xyzw"] = np.asarray(
                record["quaternion_product_xyzw"], dtype=np.float64
            ).copy()

            status = str(result.get("status", "")).upper()
            if status == "FAIL":
                record["_reachability_status"] = (
                    "UNRESOLVED" if analysis.get("fixed_x_filter")
                    and result.get("path_status") != "FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE"
                    else "UNREACHABLE")
                continue
            if status != "PASS":
                raise ValueError(f"Unknown reachability status at point {index + 1}.")

            corrected = bool(result.get("corrected", False))
            record["_reachability_status"] = (
                "CORRECTED_REACHABLE" if corrected else "ORIGINAL_REACHABLE"
            )
            if not corrected:
                continue

            product_position = np.asarray(
                result["product_position_source_units"], dtype=np.float64
            )
            product_quaternion = np.asarray(
                result["product_quaternion_xyzw"], dtype=np.float64
            )
            if (
                product_position.shape != (3,)
                or product_quaternion.shape != (4,)
                or not np.all(np.isfinite(product_position))
                or not np.all(np.isfinite(product_quaternion))
            ):
                raise ValueError(f"Corrected pose for point {index + 1} is invalid.")
            product_quaternion /= max(float(np.linalg.norm(product_quaternion)), 1e-12)
            product_direction = self._csv_quaternion_rotation_xyzw(
                product_quaternion
            )[:, 2]
            product_direction /= max(float(np.linalg.norm(product_direction)), 1e-12)

            nozzle_world = (
                transform[:3, :3] @ product_position + transform[:3, 3]
            )
            direction_world = rotation @ product_direction
            direction_world /= max(float(np.linalg.norm(direction_world)), 1e-12)

            record["nozzle_point_product"] = product_position.copy()
            record["quaternion_product_xyzw"] = product_quaternion.copy()
            record["nozzle_quaternion_product_xyzw"] = product_quaternion.copy()
            record["spray_direction_product"] = product_direction.copy()
            record["nozzle_point_world"] = nozzle_world.copy()
            record["spray_direction_world"] = direction_world.copy()

        # Keep all remaining route points visible but explicitly unclassified.
        # They must never be colored as unreachable merely because analysis stopped.
        for record in records[len(results):]:
            record.pop("_fixed_x_dynamic_status",None)
            record["_reachability_status"] = "NOT_ANALYZED"

        self._reachability_analysis_summary = {
            "input_count": int(analysis.get("input_count", len(records))),
            "processed_count": int(analysis.get("processed_count", len(results))),
            "unprocessed_count": int(analysis.get("unprocessed_count", len(records) - len(results))),
            "stopped": bool(analysis.get("stopped", False)),
            "pass_count": int(analysis.get("pass_count", 0)),
            "fail_count": int(analysis.get("fail_count", 0)),
            "corrected_count": int(analysis.get("corrected_count", 0)),
        }
        self._refresh_interactive_recorded_path_actor()
        return dict(self._reachability_analysis_summary)

    @staticmethod
    def _interpolate_replay_record(first, second, fraction):
        fraction = float(np.clip(fraction, 0.0, 1.0))

        def vector(key):
            a = np.asarray(first[key], dtype=np.float64)
            b = np.asarray(second[key], dtype=np.float64)
            value = a + (b - a) * fraction
            if key in ("spray_direction_world", "surface_normal_world"):
                value /= max(float(np.linalg.norm(value)), 1e-12)
            return value

        result = {
            "nozzle_point_world": vector("nozzle_point_world"),
            "surface_point_world": vector("surface_point_world"),
            "surface_normal_world": vector("surface_normal_world"),
            "spray_direction_world": vector("spray_direction_world"),
            "cell_id": int(
                first["face_index"] if fraction < 0.5 else second["face_index"]
            ),
        }
        if (
            "nozzle_quaternion_product_xyzw" in first
            and "nozzle_quaternion_product_xyzw" in second
        ):
            q0 = np.asarray(first["nozzle_quaternion_product_xyzw"], dtype=np.float64)
            q1 = np.asarray(second["nozzle_quaternion_product_xyzw"], dtype=np.float64)
            q0 /= max(float(np.linalg.norm(q0)), 1e-12)
            q1 /= max(float(np.linalg.norm(q1)), 1e-12)
            if float(np.dot(q0, q1)) < 0.0:
                q1 = -q1
            q = q0 + (q1 - q0) * fraction
            q /= max(float(np.linalg.norm(q)), 1e-12)
            result["nozzle_quaternion_product_xyzw"] = q
        return result

    def _interactive_reset_coating_for_replay(self):
        """Start the verification replay from an uncoated, neutral-gray product."""
        if self._interactive_spray_face_thickness_um is not None:
            self._interactive_spray_face_thickness_um.fill(0.0)
        field = self._interactive_spray_surface_field
        if isinstance(field, dict):
            for face_record in field.get("faces", {}).values():
                grid = face_record.get("thickness_grid_um")
                if grid is not None:
                    np.asarray(grid)[...] = 0.0
            self._interactive_spray_dirty_face_ids = {
                int(face_id) for face_id in field.get("faces", {})
            }
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_gun_collision = False
        self._interactive_spray_surface_excluded = False
        self._interactive_refresh_paint_visual(render=False)
        self.plotter.render()

    def _interactive_add_replay_cone_visual(self, pose):
        """Draw a spray cone with its apex at the nozzle and rim toward the product."""
        nozzle = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
        axis = np.asarray(pose["spray_direction_world"], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        half_angle = math.radians(self._interactive_spray_cone_angle_deg) * 0.5
        height = max(float(self._interactive_spray_standoff), 1e-6)
        radius = height * math.tan(half_angle)

        reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference, axis))) > 0.92:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        radial_u = np.cross(axis, reference)
        radial_u /= max(float(np.linalg.norm(radial_u)), 1e-12)
        radial_v = np.cross(axis, radial_u)
        radial_v /= max(float(np.linalg.norm(radial_v)), 1e-12)

        angles = np.linspace(0.0, 2.0 * math.pi, 33)[:-1]
        rim = (
            nozzle[None, :]
            + axis[None, :] * height
            + radius * (
                np.cos(angles)[:, None] * radial_u[None, :]
                + np.sin(angles)[:, None] * radial_v[None, :]
            )
        )
        points = np.vstack((nozzle, rim))
        faces = []
        for index in range(len(rim)):
            next_index = (index + 1) % len(rim)
            faces.extend((3, 0, index + 1, next_index + 1))
        cone = pv.PolyData(
            points, faces=np.asarray(faces, dtype=np.int64)
        )
        cone_color = self._interactive_spray_cone_color(pose)
        actor = self.plotter.add_mesh(
            cone,
            color=cone_color,
            opacity=0.24,
            style="surface",
            show_edges=True,
            edge_color=cone_color,
            line_width=1.0,
            lighting=False,
            pickable=False,
        )
        self._interactive_set_cursor_overlay_depth(actor)
        self._interactive_spray_live_actors.append(actor)

        particle_fractions = np.asarray([0.18, 0.36, 0.54, 0.72, 0.90])
        particle_points = (
            nozzle[None, :]
            + particle_fractions[:, None] * height * axis[None, :]
        )
        cloud = pv.PolyData(particle_points)
        particle_actor = self.plotter.add_mesh(
            cloud,
            color="#FFF0C7",
            opacity=0.48,
            point_size=5.0,
            render_points_as_spheres=True,
            lighting=False,
            pickable=False,
        )
        self._interactive_spray_live_actors.append(particle_actor)

    def _interactive_replay_deposition_step(self, pose, dt):
        """Apply the existing spray deposition kernel to the current replay pose."""
        cell_id = int(pose["cell_id"])
        excluded = self._interactive_spray_excluded_face_mask
        if (
            excluded is None
            or cell_id < 0
            or cell_id >= len(excluded)
            or bool(excluded[cell_id])
        ):
            self._interactive_spray_surface_excluded = True
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            return False

        self._interactive_spray_surface_excluded = False
        transform = self._interactive_spray_transform
        inverse = np.linalg.inv(transform)
        nozzle_local = (inverse @ np.append(
            pose["nozzle_point_world"], 1.0
        ))[:3]
        direction_local = inverse[:3, :3] @ np.asarray(
            pose["spray_direction_world"], dtype=np.float64
        )
        direction_local /= max(float(np.linalg.norm(direction_local)), 1e-12)
        footprints = _build_spray_footprint_overlay(
            self.current_mesh,
            nozzle_local.reshape(1, 3),
            direction_local.reshape(1, 3),
            self._interactive_spray_paint_footprint_angle_deg,
            rays_per_ring=8,
            radial_rings=(0.40, 0.75, 1.0),
            surface=self._interactive_spray_surface,
            locator=self._interactive_spray_locator,
        )
        if not footprints or footprints[0][0].n_cells == 0:
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            return False

        patch, _ = footprints[0]
        patch.points = (
            np.asarray(patch.points) @ transform[:3, :3].T
            + transform[:3, 3]
        )
        now = time.monotonic()
        replay_pose = {
            "nozzle_point_world": np.asarray(
                pose["nozzle_point_world"], dtype=np.float64
            ),
            "surface_point_world": np.asarray(
                pose["surface_point_world"], dtype=np.float64
            ),
            "surface_normal_world": np.asarray(
                pose["surface_normal_world"], dtype=np.float64
            ),
            "spray_direction_world": np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            ),
            "cell_id": cell_id,
            "paintable": True,
            "timestamp": now,
        }
        if self._interactive_spray_gun_collision:
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            return False
        self._interactive_apply_paint_deposition(
            patch, replay_pose, duration_s=float(dt)
        )
        self._interactive_refresh_paint_visual(render=False)
        return True

    def _clear_fast_coverage(self):
        """Cancel stale work and remove only the simulation overlay."""
        self._fast_coverage_restart_pending = False
        job = getattr(self, "_fast_coverage_job", None)
        if job is not None:
            job.cancel.set()
        timer = getattr(self, "_interactive_recorded_replay_timer", None)
        if timer is not None:
            timer.stop()
        actor = getattr(self, "_fast_coverage_actor", None)
        if actor is not None:
            try:
                self.plotter.remove_actor(actor, render=False)
            except (RuntimeError, AttributeError):
                pass
        base = getattr(self, "_fast_coverage_base", None)
        if base is not None:
            try:
                base.SetVisibility(True)
            except (RuntimeError, AttributeError):
                pass
        had_result = getattr(self, "_fast_coverage_result", None) is not None
        self._fast_coverage_actor = None
        self._fast_coverage_base = None
        self._fast_coverage_polydata = None
        self._fast_coverage_result = None
        if (had_result or job is not None) and hasattr(self, "recorded_path_status_label"):
            self.recorded_path_status_label.setText("Coverage cleared · start simulation for a new estimate")
        if job is not None and not job.thread.is_alive():
            self._fast_coverage_job = None
        if hasattr(self, "recorded_path_stop_button"):
            self.recorded_path_stop_button.setEnabled(False)
        if hasattr(self, "recorded_path_replay_button"):
            self.recorded_path_replay_button.setEnabled(bool(self._interactive_spray_records))

    def _start_interactive_recorded_replay(self):
        """Fast, product-relative geometric prediction; no real-time deposition."""
        from core.standard_drafts import has_standard_drafts
        if has_standard_drafts(self._interactive_spray_records):
            self.recorded_path_status_label.setText("FINISH SPRAY PATH BEFORE SIMULATION")
            return
        old_job = getattr(self, "_fast_coverage_job", None)
        if old_job is not None and old_job.thread.is_alive():
            if (old_job.cancel.is_set()
                    or not self._interactive_recorded_replay_timer.isActive()):
                # An edit or Stop can cancel a worker before its private VTK
                # query returns. Retain this Start request without blocking the
                # GUI or running two coverage workers simultaneously.
                old_job.cancel.set()
                self._fast_coverage_restart_pending = True
                self.recorded_path_replay_button.setEnabled(False)
                self.recorded_path_stop_button.setEnabled(True)
                self.recorded_path_status_label.setText(
                    "SIMULATION RESTART QUEUED · waiting for previous analysis to stop")
                self._interactive_recorded_replay_timer.start()
            elif not getattr(self, "_fast_coverage_restart_pending", False):
                self.recorded_path_status_label.setText("Coverage analysis is already running.")
            return
        self._clear_fast_coverage()
        records = self._interactive_spray_records
        if not records or self.current_mesh is None:
            self.recorded_path_status_label.setText("No recorded spray path.")
            return
        timing = self._interactive_recorded_replay_timing
        if timing and timing.get("safety_status") not in (None,"SAFE"):
            self.recorded_path_status_label.setText(
                "SIMULATION BLOCKED · " + str(timing.get("safety_reason","Route not ready")))
            return
        try:
            factor = self._get_source_mm_factor()
            if factor is None or not np.isfinite(factor) or factor <= 0.0:
                raise ValueError("Set the CAD source unit.")
            excluded = getattr(self,"_interactive_spray_excluded_face_mask",None)
            if excluded is None or len(excluded) != len(self.current_mesh.faces):
                raise ValueError("Classify the complete paintable surface first.")
            if np.all(excluded):
                raise ValueError("No classified paintable surface.")
            # The editor's working-distance field reflects the selected
            # waypoint (zero for an insertion-plane hole pose). It is not the
            # sprayer's nominal spray range. Read the current saved profile.
            profile = dict(getattr(self, "_transfer_sprayer_profile", None)
                           or self._interactive_sprayer_profile or {})
            standoff_mm = float(profile.get(
                "standoff_mm", self._interactive_spray_standoff * factor))
            cone_deg = float(profile.get(
                "spray_cone_angle_deg", self._interactive_spray_cone_angle_deg))
            if not np.isfinite(standoff_mm) or standoff_mm <= 0.0:
                raise ValueError("Configure a positive sprayer working distance.")
            if not np.isfinite(cone_deg) or not 0.0 < cone_deg < 150.0:
                raise ValueError("Fast Analysis requires a spray cone angle between 0 and 150 degrees.")
            snapshot = []
            for number, record in enumerate(records, 1):
                active = bool(record.get("spray_on",int(record["stroke_id"])>=0))
                face = int(record.get("face_index",-1))
                # An imported hole route deliberately has no selected CAD face;
                # the ray intersection determines its target instead.
                virtual_side_connector=(face==-1 and
                    record.get("surface_point_source")=="SIDE_SPRAY_ON_CONNECTOR" and
                    record.get("_atx_side_gap_connector") is True and
                    record.get("_atx_side_source_group") is not None)
                if active and not record.get("_hole_route",False) and not (
                        face==-1 and record.get("surface_point_source")=="CIRCULAR_VOID_PLANE"
                        or virtual_side_connector):
                    if face < 0 or face >= len(excluded) or excluded[face]:
                        raise ValueError(
                            f"Group {record['group_id']}, waypoint {number}: "
                            "targets an unclassified or excluded face.")
                snapshot.append(dict(
                    position_mm=np.asarray(record["nozzle_point_product"],dtype=float)*factor,
                    direction=np.asarray(record["spray_direction_product"],dtype=float).copy(),
                    stroke_id=int(record["stroke_id"]),group_id=int(record["group_id"]),
                    spray_on=active))
                if active and "_exterior_standoff_mm" in record:
                    if record.get("surface_point_source")!="PICKED_SURFACE" or record.get("_hole_route",False):
                        raise ValueError("Exterior repair distance requires an exterior CAD target.")
                    snapshot[-1]["_exterior_standoff_mm"]=float(record["_exterior_standoff_mm"])
            self._interactive_selected_spray_point_index = None
            self._interactive_selected_spray_point_indices = set()
            self._interactive_spray_selection_anchor_index = None
            self._interactive_spray_point_drag_state = None
            self._interactive_spray_angle_dragging = False
            self._interactive_spray_angle_last_position = None
            self._interactive_spray_angle_anchor_pose = None
            self._interactive_remove_selected_point_visuals()
            self._interactive_end_point_edit_mode()
            self._interactive_remove_live_actors()
            self._fast_coverage_job = CoverageJob(
                vertices=np.asarray(self.current_mesh.vertices,dtype=float)*factor,
                faces=np.asarray(self.current_mesh.faces,dtype=np.int64).copy(),
                excluded=np.asarray(excluded,dtype=bool).copy(), records=snapshot,
                profile=profile,
                source_mm_factor=float(factor),
                spacing_mm=float(self._robot_motion_settings.get("waypoint_spacing_mm",5.)),
                cone_deg=cone_deg, standoff_mm=standoff_mm)
            self._fast_coverage_excluded = np.asarray(excluded,dtype=bool).copy()
            self._fast_coverage_mesh = self.current_mesh
            self.recorded_path_replay_button.setEnabled(False)
            self.recorded_path_stop_button.setEnabled(True)
            self.recorded_path_status_label.setText(
                "FAST ANALYSIS · preparing surface samples and collision geometry…")
            self._interactive_recorded_replay_timer.start()
        except (ValueError,TypeError,KeyError,RuntimeError) as exc:
            self.recorded_path_status_label.setText("SIMULATION BLOCKED · " + str(exc))

    def _show_fast_coverage(self, result):
        """Update one persistent triangle color array on the GUI thread."""
        if (self.current_mesh is None or self.current_mesh is not self._fast_coverage_mesh
                or len(result.face_fraction) != len(self.current_mesh.faces)):
            raise ValueError("Product changed during coverage analysis.")
        coverage = np.clip(result.face_fraction,0.,1.)
        red = np.array([225.,72.,72.])
        green = np.array([32.,185.,112.])
        rgb = np.rint(red + coverage[:,None]*(green-red)).astype(np.uint8)
        rgb[self._fast_coverage_excluded] = [110,125,140]
        if self._fast_coverage_actor is None:
            data = self._to_polydata(self.current_mesh)
            data.cell_data["Theoretical Coverage RGB"] = rgb
            actor = self.plotter.add_mesh(
                data,scalars="Theoretical Coverage RGB",rgb=True,
                lighting=False,show_edges=False,pickable=False,render=False)
            actor.SetUserMatrix(self._vtk_matrix_from_numpy(self._actor_matrix_array()))
            self._fast_coverage_polydata = data
            self._fast_coverage_actor = actor
            self._fast_coverage_base = self._pose_actor
            if self._pose_actor is not None:
                self._pose_actor.SetVisibility(False)
        else:
            data = self._fast_coverage_polydata
            data.cell_data["Theoretical Coverage RGB"] = rgb
            data.Modified()
            self._fast_coverage_actor.GetMapper().Modified()
        self._fast_coverage_result = result
        prefix = ("COLLISION · PARTIAL" if result.blocked else
                  "FAST ANALYSIS" if result.processed < result.total else "COMPLETE")
        self.recorded_path_status_label.setText(
            f"{prefix} · THEORETICAL COVERAGE {result.percent_text}\n"
            f"{result.covered_area_mm2:,.1f} / {result.target_area_mm2:,.1f} mm² · "
            f"{result.processed}/{result.total} spray poses · {result.samples:,} surface samples · {result.elapsed_s:.2f}s\n"
            f"Sampling resolution ≤ {result.resolution_mm:.2f} mm\n"
            "Green: reached · Red: not reached · Grey: excluded\n"
            "Product-relative geometric estimate · Robot motion, conveyor timing, transfers and film thickness not validated")
        self.plotter.render()

    def _advance_interactive_recorded_replay(self):
        """Poll latest result only; never calculate deposition in a GUI tick."""
        job = getattr(self,"_fast_coverage_job",None)
        if getattr(self, "_fast_coverage_restart_pending", False):
            if job is not None and job.thread.is_alive():
                return
            self._fast_coverage_restart_pending = False
            self._fast_coverage_job = None
            self._interactive_recorded_replay_timer.stop()
            self._start_interactive_recorded_replay()
            return
        if job is None or job.cancel.is_set():
            # Ignore a late Qt timer callback or stale mailbox after an edit.
            self._interactive_recorded_replay_timer.stop()
            return
        message = job.poll()
        if message is None:
            return
        kind, result = message
        try:
            if kind in ("progress","done"):
                self._show_fast_coverage(result)
            elif kind == "error":
                self.recorded_path_status_label.setText("SIMULATION FAILED · incomplete · " + result)
            else:
                self.recorded_path_status_label.setText("SIMULATION CANCELLED · incomplete coverage")
        except (ValueError,RuntimeError,AttributeError) as exc:
            job.cancel.set()
            kind = "error"
            self.recorded_path_status_label.setText("SIMULATION FAILED · " + str(exc))
        if kind != "progress":
            self._interactive_recorded_replay_timer.stop()
            # The terminal message may arrive just before thread teardown.
            # Mark it retired so an immediate Start can queue a new run.
            job.cancel.set()
            self.recorded_path_replay_button.setEnabled(bool(self._interactive_spray_records))
            self.recorded_path_stop_button.setEnabled(False)

    def _stop_interactive_recorded_replay(self, completed=False):
        self._fast_coverage_restart_pending = False
        job = getattr(self,"_fast_coverage_job",None)
        if job is not None:
            job.cancel.set()
        self._interactive_recorded_replay_timer.stop()
        self.recorded_path_replay_button.setEnabled(bool(self._interactive_spray_records))
        self.recorded_path_stop_button.setEnabled(False)
        result = getattr(self,"_fast_coverage_result",None)
        partial = f" · {result.percent_text} partial" if result is not None else ""
        self.recorded_path_status_label.setText("SIMULATION STOPPED · incomplete"+partial)

    def _build_trajectory_controls(self):
        panel = QFrame()
        panel.setObjectName("TrajectoryDisplayControls")
        panel.setStyleSheet("""
            QFrame#TrajectoryDisplayControls {
                background-color: #0D1822;
                border: 1px solid #294858;
                border-radius: 5px;
            }
            QFrame#TrajectoryDisplayControls QLabel {
                color: #C9D8E2;
            }
            QFrame#TrajectoryDisplayControls QPushButton {
                background-color: #183244;
                color: #E2EDF4;
                border: 1px solid #36566A;
                border-radius: 4px;
                padding: 4px 10px;
            }
            QFrame#TrajectoryDisplayControls QPushButton:hover {
                background-color: #24485E;
            }
            QFrame#TrajectoryDisplayControls QSlider::groove:horizontal {
                height: 5px;
                background: #294454;
                border-radius: 2px;
            }
            QFrame#TrajectoryDisplayControls QSlider::handle:horizontal {
                width: 13px;
                margin: -5px 0;
                background: #79B7C8;
                border: 1px solid #B7DCE5;
                border-radius: 6px;
            }
        """)

        root = QVBoxLayout(panel)
        root.setContentsMargins(8, 5, 8, 5)
        root.setSpacing(5)

        display_row = QVBoxLayout()
        display_row.setSpacing(6)
        display_heading = QLabel("3D DISPLAY LAYERS")
        display_heading.setStyleSheet("color: #00E5FF; font-weight: 800;")
        display_row.addWidget(display_heading)
        self.trajectory_checkboxes = {}

        # Show only the three primary spray-trajectory layers.
        checkbox_items = [
            ("planar", "Planar surface"),
            ("curved", "Curved surface"),
            ("samples", "Spray points"),
            ("footprints", "Circular spray footprints"),
            ("paths", "Trajectory path"),
        ]

        for key, label_text in checkbox_items:
            checkbox = QCheckBox(label_text)
            checkbox.setAutoFillBackground(False)
            if key == "planar":
                checkbox.setObjectName("TrajectoryPlanarSurfaceCheckbox")
                checkbox.setStyleSheet("""
                    QCheckBox {
                        color: #EAF4FA;
                        spacing: 7px;
                        background-color: transparent;
                        border: none;
                    }
                    QCheckBox:disabled { color: #DCE8EF; }
                    QCheckBox::indicator {
                        width: 17px; height: 17px;
                        border: 2px solid #8FA7B5;
                        border-radius: 3px;
                        background-color: #263945;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #2388D1;
                        border: 2px solid #72C4FF;
                    }
                    QCheckBox::indicator:disabled {
                        border: 2px solid #A9BBC5;
                        background-color: #344B59;
                    }
                    QCheckBox::indicator:checked:disabled {
                        background-color: #2388D1;
                        border: 2px solid #72C4FF;
                    }
                """)
            elif key == "curved":
                checkbox.setObjectName("TrajectoryCurvedSurfaceCheckbox")
                checkbox.setStyleSheet("""
                    QCheckBox { color: #EAF4FA; spacing: 7px; }
                    QCheckBox:disabled { color: #DCE8EF; }
                    QCheckBox::indicator {
                        width: 17px; height: 17px;
                        border: 2px solid #8FA7B5;
                        border-radius: 3px;
                        background-color: #263945;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #D97732;
                        border: 2px solid #FFC18D;
                    }
                    QCheckBox::indicator:disabled {
                        border: 2px solid #A9BBC5;
                        background-color: #344B59;
                    }
                    QCheckBox::indicator:checked:disabled {
                        background-color: #D97732;
                        border: 2px solid #FFC18D;
                    }
                """)
            else:
                checkbox.setStyleSheet("""
                    QCheckBox {
                        color: #EAF4FA;
                        spacing: 7px;
                        background-color: transparent;
                        border: none;
                    }
                    QCheckBox:disabled { color: #DCE8EF; }
                    QCheckBox::indicator {
                        width: 17px; height: 17px;
                        border: 2px solid #8FA7B5;
                        border-radius: 3px;
                        background-color: #263945;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #00A878;
                        border: 2px solid #62E6B5;
                    }
                    QCheckBox::indicator:disabled {
                        border: 2px solid #A9BBC5;
                        background-color: #344B59;
                    }
                    QCheckBox::indicator:checked:disabled {
                        background-color: #00A878;
                        border: 2px solid #62E6B5;
                    }
                """)
            checkbox.setChecked(self.trajectory_visibility[key])
            checkbox.toggled.connect(
                lambda checked, item=key:
                self._on_trajectory_visibility_changed(item, checked)
            )
            display_row.addWidget(checkbox)
            self.trajectory_checkboxes[key] = checkbox

        root.addLayout(display_row)

        self.trajectory_safety_label = QLabel(
            "SAFETY CHECK | No Stage 3 safety data"
        )
        self.trajectory_safety_label.setWordWrap(True)
        self.trajectory_safety_label.setStyleSheet(
            "color: #E6C36A; font-size: 9px; font-weight: 700; padding-left: 4px;"
        )
        self.trajectory_safety_label.setToolTip(
            "RED = configured gun-body clearance violation. YELLOW = incomplete "
            "geometry checks. GREEN = all configured tool geometry checks complete. "
            "This is not a robot-cell safety certification."
        )
        root.addWidget(self.trajectory_safety_label)

        # Spray playback controls are hosted in the right sidebar.
        # Keep only 3D layer visibility controls above the viewport.
        playback_panel = QFrame()
        playback_panel.setObjectName("TrajectoryPlaybackPanel")
        playback_panel.setStyleSheet("""
            QFrame#TrajectoryPlaybackPanel {
                background: #14232D;
                border: 1px solid #344B58;
                border-radius: 6px;
            }
            QFrame#TrajectoryPlaybackPanel QLabel {
                background: transparent;
                border: none;
                color: #D8E4EA;
            }
            QFrame#TrajectoryPlaybackPanel QPushButton {
                background: #203642;
                color: #EAF4F8;
                border: 1px solid #405B69;
                border-radius: 4px;
                padding: 4px 9px;
                min-height: 23px;
                font-weight: 600;
            }
            QFrame#TrajectoryPlaybackPanel QPushButton:hover {
                background: #2A4858;
                border-color: #6D9CB1;
            }
            QFrame#TrajectoryPlaybackPanel QSlider::groove:horizontal {
                height: 4px; background: #3A515D; border-radius: 2px;
            }
            QFrame#TrajectoryPlaybackPanel QSlider::sub-page:horizontal {
                background: #37A6D5; border-radius: 2px;
            }
            QFrame#TrajectoryPlaybackPanel QSlider::handle:horizontal {
                background: #EAF4F8; border: 2px solid #37A6D5;
                width: 12px; margin: -5px 0; border-radius: 7px;
            }
            QFrame#TrajectoryPlaybackPanel QDoubleSpinBox {
                background: #1C303B; color: #EAF4F8;
                border: 1px solid #405B69; border-radius: 4px;
                padding: 2px 4px; min-height: 22px;
            }
            QFrame#TrajectoryPlaybackPanel QProgressBar {
                background: #0E1A22; color: #EAF4F8;
                border: 1px solid #405B69; border-radius: 3px;
                text-align: center; min-width: 76px; max-width: 100%;
                min-height: 15px; max-height: 15px;
            }
            QFrame#TrajectoryPlaybackPanel QProgressBar::chunk {
                background: #37A6D5; border-radius: 2px;
            }
        """)
        self.trajectory_playback_panel = playback_panel
        playback_layout = QVBoxLayout(playback_panel)
        playback_layout.setContentsMargins(8, 7, 8, 7)
        playback_layout.setSpacing(6)

        status_row = QHBoxLayout()
        playback_title = QLabel("PLAYBACK")
        playback_title.setStyleSheet(
            "color: #8EADBC; font-size: 9px; font-weight: 800; letter-spacing: 1px;"
        )
        status_row.addWidget(playback_title)
        status_row.addStretch(1)

        self.trajectory_spray_state_label = QLabel("● SPRAY OFF")
        self.trajectory_spray_state_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.trajectory_spray_state_label.setStyleSheet(
            "color: #91A4AE; font-size: 9px; font-weight: 800; padding: 2px 5px;"
        )
        self.trajectory_spray_state_label.setToolTip(
            "SPRAY ON means the nozzle is applying the selected paint color. "
            "SPRAY OFF indicates a repositioning segment."
        )
        status_row.addWidget(self.trajectory_spray_state_label)
        playback_layout.addLayout(status_row)

        transport_row = QHBoxLayout()
        transport_row.setSpacing(5)

        self.trajectory_play_button = QPushButton("▶")
        self.trajectory_play_button.setFixedWidth(38)
        self.trajectory_play_button.setToolTip("Play or pause trajectory playback")
        self.trajectory_play_button.clicked.connect(self._toggle_trajectory_playback)
        transport_row.addWidget(self.trajectory_play_button)

        self.trajectory_step_button = QPushButton("›")
        self.trajectory_step_button.setFixedWidth(32)
        self.trajectory_step_button.setToolTip("Advance one trajectory sample")
        self.trajectory_step_button.clicked.connect(self._step_trajectory_playback)
        transport_row.addWidget(self.trajectory_step_button)

        self.trajectory_reset_button = QPushButton("↺")
        self.trajectory_reset_button.setFixedWidth(32)
        self.trajectory_reset_button.setToolTip("Reset playback to the beginning")
        self.trajectory_reset_button.clicked.connect(self._reset_trajectory_playback)
        transport_row.addWidget(self.trajectory_reset_button)

        self.trajectory_playback_label = QLabel("0 / 0")
        self.trajectory_playback_label.setMinimumWidth(70)
        self.trajectory_playback_label.setAlignment(Qt.AlignCenter)
        self.trajectory_playback_label.setStyleSheet(
            "color: #B9CCD5; font-size: 10px; font-weight: 700;"
        )
        transport_row.addWidget(self.trajectory_playback_label, 1)
        playback_layout.addLayout(transport_row)

        settings_row = QHBoxLayout()
        settings_row.setSpacing(6)

        color_label = QLabel("PAINT COLOR")
        color_label.setStyleSheet(
            "color: #8EADBC; font-size: 9px; font-weight: 700;"
        )
        settings_row.addWidget(color_label)

        self.trajectory_paint_color_button = QPushButton("●")
        self.trajectory_paint_color_button.setFixedSize(32, 28)
        self.trajectory_paint_color_button.setToolTip(
            "Choose the paint color used by the spray and painted-surface preview"
        )
        self.trajectory_paint_color_button.setStyleSheet(
            "QPushButton { color: #D95B43; font-size: 17px; padding: 0px; "
            "background: #1C303B; border: 1px solid #607986; border-radius: 4px; }"
        )
        self.trajectory_paint_color_button.clicked.connect(
            self._choose_trajectory_paint_color
        )
        settings_row.addWidget(self.trajectory_paint_color_button)
        settings_row.addStretch(1)

        speed_label = QLabel("PLAYBACK RATE")
        speed_label.setStyleSheet(
            "color: #8EADBC; font-size: 9px; font-weight: 700;"
        )
        settings_row.addWidget(speed_label)

        self.trajectory_playback_speed = QDoubleSpinBox()
        self.trajectory_playback_speed.setRange(0.25, 10.0)
        self.trajectory_playback_speed.setSingleStep(0.25)
        self.trajectory_playback_speed.setValue(1.0)
        self.trajectory_playback_speed.setSuffix("x")
        self.trajectory_playback_speed.setFixedWidth(70)
        settings_row.addWidget(self.trajectory_playback_speed)
        playback_layout.addLayout(settings_row)

        self.trajectory_playback_slider = QSlider(Qt.Horizontal)
        self.trajectory_playback_slider.setRange(0, 0)
        self.trajectory_playback_slider.setSingleStep(1)
        self.trajectory_playback_slider.setPageStep(10)
        self.trajectory_playback_slider.setMinimumWidth(80)
        self.trajectory_playback_slider.valueChanged.connect(
            self._on_trajectory_playback_slider_changed
        )
        playback_layout.addWidget(self.trajectory_playback_slider)

        self.trajectory_time_label = QLabel("VISUAL POINT -- / --")
        self.trajectory_time_label.setMinimumWidth(0)
        self.trajectory_time_label.setStyleSheet(
            "color: #B9CCD5; font-size: 9px; font-weight: 700; padding-left: 4px;"
        )
        self.trajectory_time_label.setToolTip(
            "Visual playback follows the generated trajectory point sequence."
        )
        playback_layout.addWidget(self.trajectory_time_label)

        coverage_row = QHBoxLayout()
        coverage_title = QLabel("COVERAGE")
        coverage_title.setStyleSheet(
            "color: #8EADBC; font-size: 9px; font-weight: 700;"
        )
        coverage_row.addWidget(coverage_title)

        self.trajectory_coverage_bar = QProgressBar()
        self.trajectory_coverage_bar.setRange(0, 1000)
        self.trajectory_coverage_bar.setValue(0)
        self.trajectory_coverage_bar.setFormat("%p%")
        self.trajectory_coverage_bar.setFixedHeight(16)
        coverage_row.addWidget(self.trajectory_coverage_bar, 1)

        self.trajectory_coverage_label = QLabel("0.0% | 0.000 / 0.000 area")
        self.trajectory_coverage_label.setMinimumWidth(0)
        self.trajectory_coverage_label.setStyleSheet(
            "color: #AFC2CB; font-size: 9px;"
        )
        self.trajectory_coverage_label.setToolTip(
            "Estimated geometric area reached by the spray envelope; "
            "not a measured coating-thickness or paint-mass result."
        )
        coverage_row.addWidget(self.trajectory_coverage_label)

        self.trajectory_thickness_checkbox = QCheckBox("SHOW FILM THICKNESS")
        self.trajectory_thickness_checkbox.setChecked(False)
        self.trajectory_thickness_checkbox.setToolTip(
            "Display the predicted dry-film thickness accumulated from the "
            "time-based spray model. Results remain uncalibrated predictions."
        )
        self.trajectory_thickness_checkbox.toggled.connect(
            self._on_film_thickness_visibility_changed
        )
        coverage_row.addWidget(self.trajectory_thickness_checkbox)
        playback_layout.addLayout(coverage_row)

        self.trajectory_thickness_legend_label = QLabel()
        self.trajectory_thickness_legend_label.setWordWrap(True)
        self.trajectory_thickness_legend_label.setMinimumHeight(34)
        self.trajectory_thickness_legend_label.setStyleSheet(
            "color: #D7E3EA; font-size: 9px; padding-left: 4px;"
        )
        self.trajectory_thickness_legend_label.setToolTip(
            "The 3D surface uses discrete bands at 25%, 50%, 75%, and 100% "
            "of the configured target dry-film thickness; red indicates over-target."
        )
        self._update_film_thickness_legend(
            DEFAULT_COATING_PROCESS["target_dry_film_thickness_um"]
        )
        playback_layout.addWidget(self.trajectory_thickness_legend_label)

        self.trajectory_thickness_label = QLabel(
            "PREDICTED DRY FILM THICKNESS | N/A"
        )
        self.trajectory_thickness_label.setMinimumHeight(18)
        self.trajectory_thickness_label.setWordWrap(True)
        self.trajectory_thickness_label.setStyleSheet(
            "color: #E8C98A; font-size: 9px; font-weight: 700;"
        )
        self.trajectory_thickness_label.setToolTip(
            "Uncalibrated Double-Beta dry-film estimate. Spray-valve delays, "
            "fluid atomization losses, evaporation dynamics and measured coupon "
            "calibration are not yet included."
        )
        playback_layout.addWidget(self.trajectory_thickness_label)

        self.trajectory_correction_label = QLabel(
            "COVERAGE CORRECTION | RUN PLAYBACK TO ANALYZE THE COMPLETE TARGET"
        )
        self.trajectory_correction_label.setMinimumHeight(30)
        self.trajectory_correction_label.setWordWrap(True)
        self.trajectory_correction_label.setStyleSheet(
            "color: #AFC2CB; font-size: 9px; font-weight: 700;"
        )
        self.trajectory_correction_label.setToolTip(
            "After full playback, this reports predicted surface deficits and "
            "candidate correction strokes. Candidates are not robot executable: "
            "visibility, IK, collision, nozzle calibration and measured coating "
            "validation are still required."
        )
        playback_layout.addWidget(self.trajectory_correction_label)

        self.trajectory_correction_apply_button = QPushButton(
            "APPEND CORRECTION STROKES TO PREVIEW"
        )
        self.trajectory_correction_apply_button.setEnabled(False)
        self.trajectory_correction_apply_button.setToolTip(
            "Append CAD-space deficit candidates to the preview trajectory and "
            "reset playback. Preview only: visibility, IK, collision and calibrated "
            "deposition are not validated."
        )
        self.trajectory_correction_apply_button.clicked.connect(
            self._apply_coverage_correction_preview
        )
        playback_layout.addWidget(self.trajectory_correction_apply_button)

        self.trajectory_path_stats_label = QLabel(
            "PATH SAMPLES | Planar: —  Curved: —  Fallback: —  Total: —"
        )
        self.trajectory_path_stats_label.setMinimumHeight(18)
        self.trajectory_path_stats_label.setWordWrap(True)
        self.trajectory_path_stats_label.setStyleSheet(
            "color: #AFC2CB; font-size: 9px;"
        )
        self.trajectory_path_stats_label.setToolTip(
            "Counts are based on the final generated playback samples and "
            "the path generator assigned to each surface patch."
        )

        self.trajectory_validation_label = QLabel(
            "PATH CHECKS | Coverage: —  Continuity: —  Orientation: —  Spray: —"
        )
        self.trajectory_validation_label.setMinimumHeight(18)
        self.trajectory_validation_label.setWordWrap(True)
        self.trajectory_validation_label.setStyleSheet(
            "color: #AFC2CB; font-size: 9px;"
        )
        self.trajectory_validation_label.setToolTip(
            "Geometric inspection results. These checks do not certify paint deposition or robot reachability."
        )
        self.trajectory_safety_label.hide()
        playback_panel.hide()
        return panel

    def _update_trajectory_safety_label(self):
        safety = self.trajectory_safety if isinstance(self.trajectory_safety, dict) else {}
        statuses = np.asarray(safety.get("sample_status", []), dtype=str)
        if statuses.ndim != 1 or len(statuses) == 0:
            self.trajectory_safety_label.setText(
                "SAFETY CHECK | NOT AVAILABLE — regenerate Stage 3"
            )
            return
        normalized = np.char.upper(np.char.strip(statuses))
        red = int(np.count_nonzero(normalized == "RED"))
        yellow = int(np.count_nonzero(normalized == "YELLOW"))
        green = int(np.count_nonzero(normalized == "GREEN"))
        status = str(safety.get("status", "UNKNOWN")).upper()
        self.trajectory_safety_label.setText(
            f"SAFETY CHECK | {status} | RED {red:,} · YELLOW {yellow:,} · GREEN {green:,}"
        )
        limitations = safety.get("limitations", [])
        self.trajectory_safety_label.setToolTip(
            "RED = configured gun-body clearance violation. YELLOW = incomplete "
            "geometry checks. GREEN = all configured tool geometry checks complete.\n"
            + "\n".join(str(item) for item in limitations)
        )

    def _update_trajectory_validation_label(self):
        validation = self.trajectory_validation
        if not hasattr(self, "trajectory_validation_label"):
            return
        if not validation:
            self.trajectory_validation_label.setText(
                "PATH CHECKS | Diagnostics unavailable"
            )
            return
        continuity = validation.get("continuity", {})
        orientation = validation.get("orientation", {})
        spray = validation.get("spray_control", {})
        coverage_status = validation.get("coverage_status", "UNKNOWN")
        self.trajectory_validation_label.setText(
            f"PATH CHECKS | Coverage: {coverage_status} "
            f"{float(validation.get('surface_face_representation_percent', 0.0)):.1f}%  "
            f"Continuity: {continuity.get('status', 'UNKNOWN')} "
            f"({int(continuity.get('jump_outlier_count', 0))} jumps)  "
            f"Orientation: {orientation.get('status', 'UNKNOWN')} "
            f"(max {float(orientation.get('maximum_change_deg', 0.0)):.1f}°)  "
            f"Spray: {int(spray.get('stroke_segment_count', 0))} strokes"
        )
        self.trajectory_validation_label.setToolTip(
            "\n".join([
                str(validation.get("note", "")),
                f"Continuity max/P95: {float(continuity.get('maximum_step_mm', 0.0)):.2f} / "
                f"{float(continuity.get('p95_step_mm', 0.0)):.2f} mm; "
                f"limit {float(continuity.get('jump_limit_mm', 0.0)):.2f} mm",
                f"Nozzle orientation max/P95: "
                f"{float(orientation.get('maximum_change_deg', 0.0)):.2f} / "
                f"{float(orientation.get('p95_change_deg', 0.0)):.2f} deg",
                f"Spray ON samples: {int(spray.get('spray_on_sample_count', 0))}; "
                f"OFF boundaries: {int(spray.get('spray_off_transition_count', 0))}",
                str(spray.get("policy", "")),
            ])
        )

    def _on_trajectory_visibility_changed(self, key, checked):
        self.trajectory_visibility[key] = bool(checked)

        if self.display_mode != "trajectory" or self.current_mesh is None:
            return

        if key in ("planar", "curved"):
            self._update_trajectory_surface_visibility()
        elif key == "paths":
            if self._playback_path_actor is not None:
                self._playback_path_actor.SetVisibility(bool(checked))
            self.plotter.render()
        elif key == "safety":
            if self._trajectory_safety_actor is not None:
                self._trajectory_safety_actor.SetVisibility(bool(checked))
            self.plotter.render()

    def _set_trajectory_controls_visible(self, visible):
        self.display_control_panel.setVisible(bool(visible))

    def _update_trajectory_path_statistics_label(self):
        stats = self.trajectory_path_statistics
        if not hasattr(self, "trajectory_path_stats_label"):
            return
        if not stats:
            self.trajectory_path_stats_label.setText(
                "PATH SAMPLES | Breakdown unavailable"
            )
            self.trajectory_path_stats_label.setToolTip(
                "Regenerate Stage 3 with the updated trajectory diagnostics."
            )
            return

        planar = int(stats.get("planar_sample_count", 0))
        curved = int(stats.get("curved_sample_count", 0))
        fallback = int(stats.get("fallback_sample_count", 0))
        total = int(stats.get("playback_sample_count", 0))
        source = int(stats.get("source_candidate_sample_count", 0))
        planar_segments = int(stats.get("planar_segment_count", 0))
        curved_segments = int(stats.get("curved_segment_count", 0))
        fallback_segments = int(stats.get("fallback_segment_count", 0))

        self.trajectory_path_stats_label.setText(
            f"PATH SAMPLES | Planar: {planar:,}  Curved: {curved:,}  "
            f"Fallback: {fallback:,}  Total: {total:,}"
        )
        per_patch = stats.get("per_patch", [])
        patch_lines = [
            f"Patch {int(item.get('patch_id', -1))}: "
            f"{item.get('path_type', 'unknown')} | "
            f"{int(item.get('sample_count', 0)):,} samples | "
            f"{int(item.get('segment_count', 0))} segments"
            for item in per_patch
        ]
        tooltip_lines = [
            f"Pre-raster candidate samples: {source:,}",
            f"Final playback samples: {total:,}",
            f"Segments — planar: {planar_segments}, curved: {curved_segments}, "
            f"fallback: {fallback_segments}",
            "Per-patch breakdown:",
            *patch_lines,
            str(stats.get("note", "")),
        ]
        travel_plan = getattr(self, "trajectory_data", {}).get(
            "inter_segment_travel_plan", {}
        ) if isinstance(getattr(self, "trajectory_data", None), dict) else {}
        if travel_plan:
            tooltip_lines.extend([
                "",
                "SPRAY-OFF INTER-STROKE TRAVEL (straight-line estimate only):",
                f"Transitions: {int(travel_plan.get('transition_count', 0))}",
                f"Total travel distance: {float(travel_plan.get('total_distance_mm', 0.0)):.1f} mm",
                f"Safety: {travel_plan.get('safety_status', 'NOT_CHECKED')}",
                str(travel_plan.get("note", "")),
            ])
        self.trajectory_path_stats_label.setToolTip("\n".join(tooltip_lines))

    # =========================================================
    # MANUAL REFERENCE POSE CONTROLS
    # =========================================================

    def _build_pose_controls(self):
        """Build a read-only product pose display in the selected robot frame."""
        panel = QFrame()
        panel.setObjectName("PoseReferenceControls")
        panel.setStyleSheet("""
            QFrame#PoseReferenceControls {
                background-color: #0D1822;
                border: 1px solid #294858;
                border-radius: 5px;
            }
            QLabel { color: #D8E5ED; padding: 2px; }
            QDoubleSpinBox {
                background: #101F2A; color: #9FE8F2;
                border: 1px solid #29495B; border-radius: 4px;
                padding: 2px 5px; font-family: monospace; font-weight: 700;
            }
        """)
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(3)

        position_label = QLabel("XYZ (m):")
        position_label.setStyleSheet("QLabel { color: #70C8A7; font-weight: 800; }")
        layout.addWidget(position_label)
        self.position_readouts = []
        for axis in ("X", "Y", "Z"):
            field = QDoubleSpinBox()
            field.setRange(-100000.0, 100000.0)
            field.setDecimals(4)
            field.setSuffix(f" {axis}")
            field.setFixedWidth(74)
            field.setReadOnly(True)
            field.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            field.setFocusPolicy(Qt.NoFocus)
            field.setToolTip(f"Product CAD origin position in the selected robot base frame ({axis}, meters).")
            layout.addWidget(field)
            self.position_readouts.append(field)

        frame_label = QLabel("ROBOT:")
        frame_label.setStyleSheet("QLabel { color: #19DDF2; font-weight: 800; }")
        layout.addWidget(frame_label)

        self.robot_selector = QComboBox()
        for index in range(1, 4):
            self.robot_selector.addItem(f"ROBOT {index}", f"robot{index}")
        self.robot_selector.setCurrentIndex(0)
        self.robot_selector.setFixedWidth(92)
        self.robot_selector.setToolTip(
            "Select the robot base frame used for product pose display and coordinate transforms."
        )
        self.robot_selector.currentIndexChanged.connect(
            self._on_robot_selector_changed
        )
        layout.addWidget(self.robot_selector)

        attitude_label = QLabel("RPY (°):")
        attitude_label.setStyleSheet("QLabel { color: #19DDF2; font-weight: 800; }")
        layout.addWidget(attitude_label)
        self.rpy_inputs = []
        for label in ("ROLL", "PITCH", "YAW"):
            field = QDoubleSpinBox()
            field.setRange(-3600.0, 3600.0)
            field.setDecimals(2)
            field.setSuffix(f"° {label[0]}")
            field.setFixedWidth(84)
            field.setReadOnly(True)
            field.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            field.setFocusPolicy(Qt.NoFocus)
            field.setToolTip(f"Product orientation in the selected robot base frame: {label}.")
            layout.addWidget(field)
            self.rpy_inputs.append(field)

        layout.addStretch(1)

        # Hidden compatibility controls used by the existing pose workflow.
        self.world_position_inputs = [QDoubleSpinBox(panel) for _ in range(3)]
        self.workspace_size_inputs = [QDoubleSpinBox(panel) for _ in range(3)]
        self.apply_position_button = QPushButton(panel)
        self.apply_workspace_button = QPushButton(panel)
        self.hook_length_input = QDoubleSpinBox(panel)
        self.pick_hook_point_button = QPushButton(panel)
        self.pose_status_label = QLabel(panel)
        self.confirm_pose_button = QPushButton(panel)
        self.apply_rpy_button = QPushButton(panel)
        self.reset_pose_button = QPushButton(panel)
        self.apply_position_button.clicked.connect(self._apply_world_position)
        self.apply_workspace_button.clicked.connect(self._apply_workspace_bounds)
        self.hook_length_input.setRange(0.0, 10000000.0)
        self.hook_length_input.setValue(self.hook_length_source_units)
        self.hook_length_input.valueChanged.connect(self._on_hook_length_changed)
        self.pick_hook_point_button.clicked.connect(self._start_hook_point_picking)
        self.confirm_pose_button.clicked.connect(self._confirm_reference_pose)
        self.apply_rpy_button.clicked.connect(self._apply_rpy_inputs)
        self.reset_pose_button.clicked.connect(self._reset_reference_pose)
        for widget in (
            *self.world_position_inputs, *self.workspace_size_inputs,
            self.apply_position_button, self.apply_workspace_button,
            self.hook_length_input, self.pick_hook_point_button,
            self.pose_status_label, self.confirm_pose_button,
            self.apply_rpy_button, self.reset_pose_button,
        ):
            widget.hide()
        self._update_robot_pose_display()
        return panel

    def _on_rpy_step_changed(self, value):
        """Apply the selected angular increment to all three RPY selectors."""
        increment = max(float(value), 0.01)
        for field in self.rpy_inputs:
            field.setSingleStep(increment)

    def _reset_rpy_angles(self):
        """Reset orientation only; preserve product position and scale."""
        if self._pose_actor is None:
            return
        for field in self.rpy_inputs:
            field.blockSignals(True)
            field.setValue(0.0)
            field.blockSignals(False)
        self._apply_rpy_inputs()
        self.pose_status_label.setText(
            "ATTITUDE RESET  |  Roll, Pitch and Yaw set to 0.00°."
        )

    def _cad_axes_display_matrix(self, product_matrix=None):
        """Apply the product pose to the original CAD axes without robot-frame alignment."""
        matrix = (
            self._actor_matrix_array()
            if product_matrix is None
            else np.asarray(product_matrix, dtype=np.float64)
        )
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Product transform must be a finite 4x4 matrix.")
        # The CAD axes are attached to the product: preserve their source
        # orientation at the neutral pose, then follow every user RPY rotation.
        # Product translation is intentionally excluded from the viewport.
        return matrix.copy()

    def _apply_product_transform_to_display_actors(self, matrix):
        """Apply World orientation at the viewport origin to the product and CAD axes."""
        if (getattr(self, "_fast_coverage_actor", None) is not None
                or getattr(self, "_fast_coverage_job", None) is not None):
            self._clear_fast_coverage()
        matrix = np.asarray(matrix, dtype=np.float64).copy()
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Product transform must be a finite 4x4 matrix.")
        # The 3D viewport is an orientation reference only; never translate
        # the displayed product away from the viewport World origin.
        matrix[:3, 3] = 0.0

        if getattr(self, "_transfer_preview_context", None) is not None:
            self.clear_transfer_previews()
        self._last_product_transform = matrix.copy()
        vtk_matrix = self._vtk_matrix_from_numpy(matrix)

        # Use the full matrix as the single source of truth. Reset the
        # vtkProp3D component transforms first to avoid composing the same
        # rotation twice with an existing UserMatrix.
        actors = []
        if self._pose_actor is not None:
            actors.append(self._pose_actor)
        actors.extend(
            actor for actor in getattr(self, "_interactive_spray_texture_actors", {}).values()
            if actor is not None
        )

        seen = set()
        for actor in actors:
            if id(actor) in seen:
                continue
            seen.add(id(actor))
            actor.SetOrigin(0.0, 0.0, 0.0)
            actor.SetPosition(0.0, 0.0, 0.0)
            actor.SetOrientation(0.0, 0.0, 0.0)
            actor.SetScale(1.0, 1.0, 1.0)
            actor.SetUserMatrix(vtk_matrix)

        if self._cad_axes_actor is not None:
            self._cad_axes_actor.SetUserMatrix(
                self._vtk_matrix_from_numpy(self._cad_axes_display_matrix(matrix))
            )
        self.product_transform_changed.emit(matrix.copy())
        self._schedule_automatic_transfers()

    def restore_product_transform(self, transform):
        """Restore the saved CAD-to-World pose and synchronize the RPY controls."""
        matrix = np.asarray(transform, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Saved product transform must be a finite 4x4 matrix.")
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
            raise ValueError("Saved product transform has an invalid homogeneous row.")
        rotation = self._interactive_product_rotation_matrix(matrix[:3, :3])
        normalized = np.eye(4, dtype=np.float64)
        normalized[:3, :3] = rotation
        # The 3D viewport displays orientation only. World translation remains
        # part of Robot Settings and is used by coordinate transformations.
        normalized[:3, 3] = 0.0
        for field, value in zip(self.world_position_inputs, normalized[:3, 3]):
            field.blockSignals(True)
            field.setValue(float(value))
            field.blockSignals(False)
        self._apply_product_transform_to_display_actors(normalized)
        self._update_pose_readout()
        self.plotter.render()

    def _apply_rpy_inputs(self):
        """Apply absolute Control Station World-frame RPY at the viewport origin."""
        if self._pose_actor is None:
            return

        rpy_deg = [float(field.value()) for field in self.rpy_inputs]
        current_transform = self._actor_matrix_array()
        cad_origin_world = current_transform[:3, 3].copy()

        # The CAD origin remains fixed in World. Only its orientation changes.
        # The shared helper uses the same ZYX convention as Control Station:
        # R_world = Rz(yaw) @ Ry(pitch) @ Rx(roll).
        transform = build_cad_to_world_transform(rpy_deg, cad_origin_world)
        self._apply_product_transform_to_display_actors(transform)
        self._update_pose_readout()
        self.pose_status_label.setText(
            "ATTITUDE UPDATED  |  STEP origin fixed; rotation applied in Control Station World XYZ."
        )
        self.plotter.render()

    def _apply_world_position(self):
        if self._pose_actor is None:
            return
        position = np.asarray([field.value() for field in self.world_position_inputs], dtype=float)
        if not np.all(np.isfinite(position)):
            self.pose_status_label.setText("Invalid World XYZ position.")
            return
        self._set_cad_origin_world_position(position)
        self.plotter.render()
        self._update_pose_readout()

    def _set_cad_origin_world_position(self, desired_world_position):
        """Keep the displayed CAD origin at World (0, 0, 0)."""
        desired = np.asarray(desired_world_position, dtype=float)
        if desired.shape != (3,) or not np.all(np.isfinite(desired)):
            raise ValueError("CAD origin World position must be a finite XYZ vector.")
        self._pose_actor.SetPosition(0.0, 0.0, 0.0)
        self._last_product_transform = self._actor_matrix_array().copy()
        self.product_transform_changed.emit(self._last_product_transform.copy())

    def _on_hook_length_changed(self, value):
        self.hook_length_source_units = float(value)
        if self._pose_actor is None or self.selected_hook_point_cad is None:
            return
        matrix = self._actor_matrix_array()
        point_world = (matrix @ np.append(self.selected_hook_point_cad, 1.0))[:3]
        target = np.array([0.0, 0.0, self.hook_length_source_units], dtype=float)
        delta = target - point_world
        self._pose_actor.SetPosition(0.0, 0.0, 0.0)
        self._last_product_transform = self._actor_matrix_array().copy()
        self.product_transform_changed.emit(self._last_product_transform.copy())
        self.hook_world_position = target
        self._sync_world_position_inputs()
        self._render_product(reset_camera=False)

    def _start_hook_point_picking(self):
        if self._pose_actor is None:
            self.pose_status_label.setText("Load a STEP/STL product before selecting its hook point.")
            return
        self.hook_length_source_units = float(self.hook_length_input.value())
        if self.hook_length_source_units <= 0.0:
            self.pose_status_label.setText("Enter a positive Hook Length before selecting the product hook point.")
            return
        self._hook_pick_active = True
        self.pose_status_label.setText("Click the product surface at the exact point where the hook will engage.")
        try:
            self.plotter.enable_surface_point_picking(
                callback=self._on_hook_point_picked,
                show_message=True,
                left_clicking=True,
                use_picker=True,
            )
        except Exception:
            try:
                self.plotter.enable_point_picking(
                    callback=self._on_hook_point_picked,
                    show_message=True,
                    left_clicking=True,
                    use_picker=True,
                )
            except Exception as exc:
                self._hook_pick_active = False
                self.pose_status_label.setText(f"Point picking could not be enabled: {exc}")

    def _on_hook_point_picked(self, picked_point, picker=None):
        if not self._hook_pick_active or self._pose_actor is None:
            return
        point = np.asarray(picked_point, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            self.pose_status_label.setText("Invalid picked point. Click directly on the product surface.")
            return
        if picker is not None and hasattr(picker, "GetActor"):
            picked_actor = picker.GetActor()
            if picked_actor is not None and picked_actor != self._pose_actor:
                self.pose_status_label.setText("The selected point is not on the product. Please click the product surface.")
                return

        matrix = self._actor_matrix_array()
        try:
            cad_point = np.linalg.inv(matrix) @ np.append(point, 1.0)
        except np.linalg.LinAlgError:
            self.pose_status_label.setText("Product transform is singular; hook point cannot be calculated.")
            return
        cad_point = cad_point[:3] / cad_point[3]

        # Conveyor start point is World origin. The hook engagement point is
        # directly below it by the user-entered hook suspension length (+Z).
        target = np.array([0.0, 0.0, self.hook_length_source_units], dtype=float)
        delta = target - point
        actor_position = np.asarray(self._pose_actor.GetPosition(), dtype=float)
        self._pose_actor.SetPosition(*(actor_position + delta).tolist())

        self.selected_hook_point_cad = cad_point.copy()
        self.hook_world_position = target.copy()
        # Preserve the CAD origin's World position; product rotation
        # remains centered on the STEP coordinate origin.
        cad_origin_world = self._actor_matrix_array()[:3, 3].copy()
        # Keep the STEP CAD origin as the rotation pivot even when a
        # separate hook engagement point has been selected.
        self.rotation_pivot = np.zeros(3, dtype=float)
        self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
        self._set_cad_origin_world_position(cad_origin_world)
        self._hook_pick_active = False
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        self._sync_world_position_inputs()
        self._render_product(reset_camera=False)
        self.pose_status_label.setText(
            f"Hook point aligned at World (0, 0, {target[2]:.2f}) {self._source_unit_label()}. "
            "Choose product orientation, then confirm."
        )

    def _apply_workspace_bounds(self):
        dimensions = np.asarray([field.value() for field in self.workspace_size_inputs], dtype=float)
        if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0.0):
            self.pose_status_label.setText("Box dimensions must be positive.")
            return
        self.workspace_dimensions = dimensions
        self._render_product(reset_camera=False)
        self.pose_status_label.setText("World display box updated; extents are configurable visualization bounds.")

    @staticmethod
    def _same_vtk_object(left, right):
        """Compare VTK objects by their underlying C++ address, not wrapper identity."""
        if left is None or right is None:
            return False
        try:
            left_address = left.GetAddressAsString("")
            right_address = right.GetAddressAsString("")
            if left_address and right_address:
                return left_address == right_address
        except Exception:
            pass
        try:
            return bool(left == right)
        except Exception:
            return False

    def _sync_world_position_inputs(self):
        if self._pose_actor is None:
            return
        position = self._actor_matrix_array()[:3, 3]
        for field, value in zip(self.world_position_inputs, position):
            field.blockSignals(True)
            field.setValue(float(value))
            field.blockSignals(False)

    def _actor_matrix_array(self):
        if self._pose_actor is None:
            return self._last_product_transform.copy()
        matrix = self._pose_actor.GetMatrix()
        values = np.array(
            [[matrix.GetElement(row, col) for col in range(4)] for row in range(4)],
            dtype=float,
        )
        self._last_product_transform = values.copy()
        return values

    def get_product_transform(self):
        """Return the current CAD-to-World actor transform as a detached 4x4 array."""
        return self._actor_matrix_array().copy()

    @staticmethod
    def _rotation_to_rpy(rotation):
        # World-axis ZYX convention: R = Rz(yaw) * Ry(pitch) * Rx(roll).
        sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
        if sy >= 1e-8:
            roll = math.atan2(rotation[2, 1], rotation[2, 2])
            pitch = math.atan2(-rotation[2, 0], sy)
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        else:
            roll = math.atan2(-rotation[1, 2], rotation[1, 1])
            pitch = math.atan2(-rotation[2, 0], sy)
            yaw = 0.0
        return np.degrees([roll, pitch, yaw])

    def _current_pose_record(self):
        matrix = self._actor_matrix_array()
        u, _, vt = np.linalg.svd(matrix[:3, :3])
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        return {
            "world_frame": "WORLD_XYZ",
            "world_axis_definition": {
                "origin": "CONTROL_STATION_WORLD_ORIGIN",
                "X": "CONVEYOR_TRAVEL_DIRECTION",
                "Y": "LATERAL_AXIS",
                "Z": "VERTICALLY_DOWN",
            },
            "hook_length_source_units": self.hook_length_source_units,
            "selected_hook_point_cad": None if self.selected_hook_point_cad is None else self.selected_hook_point_cad.tolist(),
            "hook_engagement_point_world_xyz": None if self.hook_world_position is None else self.hook_world_position.tolist(),
            "product_frame": "PRODUCT_CAD",
            "rotation_pivot": "STEP_CAD_ORIGIN",
            "rotation_pivot_cad": [0.0, 0.0, 0.0],
            "position_world_xyz_source_units": [0.0, 0.0, 0.0],
            "roll_pitch_yaw_world_xyz_deg": self._rotation_to_rpy(rotation).tolist(),
            "rotation_matrix_3x3": rotation.tolist(),
            "transform_matrix_4x4": matrix.tolist(),
            "workspace_display_dimensions_source_units": self.workspace_dimensions.tolist(),
            "workspace_dimensions_are_measured": False,
        }

    def _update_pose_readout(self):
        if self._pose_actor is None:
            return
        # Preserve the source CAD axis directions at the fixed viewport origin.
        # The robot/World frame is untouched.
        if self._cad_axes_actor is not None:
            self._cad_axes_actor.SetUserMatrix(
                self._vtk_matrix_from_numpy(self._cad_axes_display_matrix())
            )

    @staticmethod
    def _vtk_matrix_from_numpy(values):
        from vtkmodules.vtkCommonMath import vtkMatrix4x4
        matrix = vtkMatrix4x4()
        for row in range(4):
            for col in range(4):
                matrix.SetElement(row, col, float(values[row, col]))
        return matrix

    def _confirm_reference_pose(self):
        if self._pose_actor is None:
            return
        record = self._current_pose_record()
        record["coordinate_unit"] = self.source_unit
        record["display_unit"] = self.display_unit
        self.pose_confirmed.emit(record)
        self.pose_status_label.setText("Reference pose sent for local result storage.")

    def _reset_reference_pose(self):
        if self._pose_actor is not None:
            self._pose_actor.SetPosition(0.0, 0.0, 0.0)
            self._pose_actor.SetOrientation(0.0, 0.0, 0.0)
            self._pose_actor.SetScale(1.0, 1.0, 1.0)
            for field in getattr(self, "rpy_inputs", []):
                field.setValue(0.0)
            self.rotation_pivot = np.zeros(3, dtype=float)
            self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
            self._set_cad_origin_world_position(np.zeros(3, dtype=float))
            self.selected_hook_point_cad = None
            self.hook_world_position = None
            self._sync_world_position_inputs()
            self.plotter.render()
        self._update_pose_readout()

    # =========================================================
    # PRODUCT COORDINATE SYSTEM
    # =========================================================

    @staticmethod
    def _calculate_cad_origin(mesh):
        bounds = np.asarray(mesh.bounds, dtype=float)

        if bounds.shape != (2, 3):
            raise ValueError(
                f"Unexpected mesh bounds shape: {bounds.shape}"
            )

        if not np.all(np.isfinite(bounds)):
            raise ValueError("Mesh contains invalid bounds.")

        return np.zeros(3, dtype=float)

    def _prepare_product_mesh(self, mesh):
        # The viewer treats the source mesh as read-only. Copying a finely
        # tessellated STEP mesh duplicates vertices, triangles and large
        # STEP metadata arrays without changing the displayed geometry.
        # Keep one shared mesh object; transforms are applied to VTK actors.
        self.source_origin = self._calculate_cad_origin(mesh)
        bounds = np.asarray(mesh.bounds, dtype=float)
        self.product_center_pivot = (bounds[0] + bounds[1]) * 0.5
        # Rotation pivot is the STEP CAD coordinate origin, not the mesh center.
        self.rotation_pivot = np.zeros(3, dtype=float)

        self.source_to_view_transform = np.eye(4, dtype=float)
        self.view_to_source_transform = np.eye(4, dtype=float)

        return mesh

    def source_to_view(self, point):
        point = np.asarray(point, dtype=float)

        if point.shape != (3,):
            raise ValueError("Point must contain 3 coordinates.")

        point_h = np.append(point, 1.0)
        return (self.source_to_view_transform @ point_h)[:3]

    def view_to_source(self, point):
        point = np.asarray(point, dtype=float)

        if point.shape != (3,):
            raise ValueError("Point must contain 3 coordinates.")

        point_h = np.append(point, 1.0)
        return (self.view_to_source_transform @ point_h)[:3]

    # =========================================================
    # MESH CONVERSION
    # =========================================================

    @staticmethod
    def _to_polydata(mesh, face_mask=None):
        vertices = np.asarray(mesh.vertices)
        source_faces = np.asarray(mesh.faces)
        if len(vertices) <= np.iinfo(np.int32).max:
            faces = np.asarray(source_faces, dtype=np.int32)
            index_dtype = np.int32
        else:
            faces = np.asarray(source_faces, dtype=np.int64)
            index_dtype = np.int64

        if face_mask is not None:
            face_mask = np.asarray(face_mask, dtype=bool)
            if len(face_mask) != len(faces):
                raise ValueError(
                    "Face visibility mask does not match mesh faces."
                )
            faces = faces[face_mask]

        if len(faces) == 0:
            return pv.PolyData()

        # Build the VTK packed-cell array in one allocation. The previous
        # hstack path temporarily allocated a second full-size faces block.
        packed_faces = np.empty(
            (len(faces), 4), dtype=index_dtype
        )
        packed_faces[:, 0] = 3
        packed_faces[:, 1:] = faces

        return pv.PolyData(
            vertices,
            packed_faces.reshape(-1),
        )

    def _build_offset_patch_shell(self, mesh, face_mask, offset_distance):
        """
        Build exactly one offset copy of the selected patch.

        Normals are accumulated only from triangles belonging to this patch.
        This prevents neighboring faces elsewhere on the product from bending
        the membrane inward and creating unwanted circular/ring-like layers.
        """
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        face_mask = np.asarray(face_mask, dtype=bool)

        if len(face_mask) != len(faces):
            raise ValueError("Face mask does not match mesh faces.")

        selected_faces = faces[face_mask]
        if len(selected_faces) == 0:
            return pv.PolyData()

        selected_triangles = vertices[selected_faces]
        edge_a = selected_triangles[:, 1] - selected_triangles[:, 0]
        edge_b = selected_triangles[:, 2] - selected_triangles[:, 0]
        weighted_normals = np.cross(edge_a, edge_b)

        vertex_normals = np.zeros_like(vertices, dtype=float)
        for corner in range(3):
            np.add.at(
                vertex_normals,
                selected_faces[:, corner],
                weighted_normals,
            )

        lengths = np.linalg.norm(vertex_normals, axis=1)
        used_vertices = np.unique(selected_faces)
        if np.any(lengths[used_vertices] <= 1e-12):
            raise ValueError(
                "Selected patch contains vertices with undefined local normals."
            )

        normalized = np.zeros_like(vertex_normals)
        valid = lengths > 1e-12
        normalized[valid] = (
            vertex_normals[valid] / lengths[valid, None]
        )

        shell = self._to_polydata(mesh, face_mask=face_mask)
        shell.points = vertices + normalized * float(offset_distance)
        return shell

    @staticmethod
    def _build_patch_light_beams(
        mesh, face_mask, max_beams=48, radius_scale=0.055
    ):
        """
        Build a small white visual halo around the selected patch.

        Ordinary patches use a thin, nearly surface-following white shell.
        Cylindrical/hole patches keep a short one-way axial light column so
        the opening direction remains easy to identify.
        """
        face_mask = np.asarray(face_mask, dtype=bool)
        if len(face_mask) != len(mesh.faces):
            raise ValueError("Selected patch mask does not match mesh triangles.")

        face_indices = np.flatnonzero(face_mask)
        if face_indices.size == 0:
            return pv.PolyData()

        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int64)[face_indices]
        vertex_ids = np.unique(faces)
        points = vertices[vertex_ids]
        normals = np.asarray(mesh.face_normals, dtype=float)[face_indices]
        normals = normals[
            np.all(np.isfinite(normals), axis=1)
            & (np.linalg.norm(normals, axis=1) > 1e-12)
        ]
        if len(points) < 3 or len(normals) == 0:
            return pv.PolyData()

        dimensions = np.ptp(vertices, axis=0)
        model_diagonal = float(np.linalg.norm(dimensions))
        if not np.isfinite(model_diagonal) or model_diagonal <= 0.0:
            return pv.PolyData()

        bounds = np.asarray(mesh.bounds, dtype=float)
        model_center = (bounds[0] + bounds[1]) * 0.5
        center = points.mean(axis=0)
        centered = points - center
        point_covariance = centered.T @ centered / max(len(centered), 1)
        point_eigenvalues, point_eigenvectors = np.linalg.eigh(point_covariance)

        unit_normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        normal_mean = unit_normals.mean(axis=0)
        normal_coherence = float(np.linalg.norm(normal_mean))
        normal_covariance = unit_normals.T @ unit_normals / len(unit_normals)
        normal_eigenvalues, normal_eigenvectors = np.linalg.eigh(normal_covariance)

        cylindrical = (
            float(normal_eigenvalues[1]) > 0.12
            and float(normal_eigenvalues[0]) < 0.18
            and normal_coherence < 0.80
        )

        if cylindrical:
            # Hole/cylindrical patch: retain a short one-way axial indicator.
            axis = normal_eigenvectors[:, 0]
            axis /= max(float(np.linalg.norm(axis)), 1e-12)

            axial_offset = float(np.dot(center - model_center, axis))
            if axial_offset < -1e-9:
                axis = -axis
            elif abs(axial_offset) <= 1e-9:
                dominant = int(np.argmax(np.abs(axis)))
                if axis[dominant] < 0.0:
                    axis = -axis

            axial = centered @ axis
            radial_vectors = centered - axial[:, None] * axis[None, :]
            radial_distances = np.linalg.norm(radial_vectors, axis=1)
            radial_radius = float(np.median(radial_distances))

            beam_length = model_diagonal * 0.18
            radius = max(
                radial_radius * 0.62,
                model_diagonal * float(radius_scale) * 0.35,
            )
            beam_center = center + axis * (beam_length * 0.5)

            # Exactly one cylinder: no concentric inner cylinder/ring.
            return pv.Cylinder(
                center=beam_center,
                direction=axis,
                radius=radius,
                height=beam_length,
                resolution=48,
                capping=False,
            )

        # Ordinary planar/curved patches use the parallel white membrane
        # rendered by _build_offset_patch_shell; do not add a beam here.
        return pv.PolyData()

    # =========================================================
    # EMPTY SCENE
    # =========================================================

    def _draw_empty_scene(self):
        if self._world_orientation_widget is not None:
            try:
                self._world_orientation_widget.SetEnabled(0)
            except Exception:
                pass
        self._world_orientation_widget = None
        self._world_orientation_axes = None
        if getattr(self, "_transfer_preview_context", None) is not None:
            self.clear_transfer_previews(render=False)
        self.plotter.clear()
        self._pose_actor = None
        self._cad_axes_actor = None
        self.plotter.set_background("#07111D", top="#142B40")

        self.plotter.render()

    # =========================================================
    # PRODUCT DISPLAY MODES
    # =========================================================

    def show_product(self, mesh):
        self._last_product_transform = np.eye(4, dtype=float)
        self.trajectory_product_transform = np.eye(4, dtype=float)
        self.current_mesh = self._prepare_product_mesh(mesh)

        self.patch_labels = None
        self.face_status_labels = None
        self.trajectory_data = None
        self.face_surface_types = None
        self.selected_patch_id = None

        self.display_mode = "product"
        self._set_trajectory_controls_visible(False)

        # Show the CAD product together with the fixed World frame.
        # Product pose manipulation is enabled; World reference geometry
        # remains locked and cannot be selected or dragged.
        self.pose_control_panel.show()
        self.confirm_pose_button.setEnabled(True)
        self.workspace_dimensions = np.maximum(
            np.asarray(self.current_mesh.extents, dtype=float) * 4.0,
            100.0,
        )
        for field, value in zip(self.workspace_size_inputs, self.workspace_dimensions):
            field.setValue(float(value))
        # World origin is the conveyor travel start point. The CAD origin
        # initially remains at World origin until the product hook point is
        # selected and aligned with (0, 0, hook_length) along +Z.
        self.selected_hook_point_cad = None
        self.hook_world_position = None
        self.hook_length_source_units = float(self.hook_length_input.value())
        initial_world_position = np.zeros(3, dtype=float)
        for field, value in zip(self.world_position_inputs, initial_world_position):
            field.setValue(float(value))

        self._render_product(reset_camera=True)

    def show_surface_patches(self, mesh, labels, *, painting_catalogue=None):
        labels = np.asarray(labels)

        if labels.ndim != 1:
            raise ValueError(
                "Surface patch labels must be one-dimensional."
            )

        if len(labels) != len(mesh.faces):
            raise ValueError(
                "Surface patch label count does not match "
                "the mesh triangle count."
            )

        if not np.all(np.isfinite(labels)):
            raise ValueError("Surface patch labels contain invalid values.")

        if not np.all(labels == np.floor(labels)):
            raise ValueError("Surface patch labels must be integers.")

        self.current_mesh = self._prepare_product_mesh(mesh)

        self.patch_labels = labels.astype(np.int32, copy=True)
        self._painting_catalogue = painting_catalogue
        self._painting_patch_rgb = None
        if painting_catalogue is not None:
            from core.painting_geometry import face_type_colors
            self._painting_patch_rgb = face_type_colors(self.patch_labels, painting_catalogue)
        
        self.face_status_labels = None
        self.trajectory_data = None
        self.face_surface_types = None

        # Reset selection when a new patch dataset is loaded.
        self.selected_patch_id = None

        self.display_mode = "patches"
        self._set_trajectory_controls_visible(False)

        # Keep the reference-pose controls available after Stage 1.
        # The current CAD actor matrix and camera are preserved by the
        # non-resetting render path; Stage 1 must not reset the user's RPY.
        self._render_product(reset_camera=False)

    def update_painting_catalogue(self,catalogue):
        """Refresh editable painting-method colors without losing patch selection."""
        if self.display_mode!="patches" or self.patch_labels is None:
            return
        from core.painting_geometry import face_type_colors
        self._painting_catalogue=catalogue
        self._painting_patch_rgb=face_type_colors(self.patch_labels,catalogue)
        self._render_product(reset_camera=False)

    def set_selected_patch(self, patch_id):
        """
        Select and highlight one surface patch.

        Args:
            patch_id:
                Integer Patch ID, or None to clear the selection.

        The original patch colors are retained.
        The current camera position is preserved.
        """
        if self.display_mode != "patches" or self.patch_labels is None:
            raise RuntimeError(
                "Surface patches have not been loaded."
            )

        if patch_id is None:
            self.selected_patch_id = None

        else:
            try:
                patch_id = int(patch_id)
            except (TypeError, ValueError):
                raise ValueError(
                    "Patch ID must be an integer or None."
                )

            if not np.any(self.patch_labels == patch_id):
                raise ValueError(
                    f"Surface patch ID {patch_id} does not exist."
                )

            self.selected_patch_id = patch_id
            mask = self.patch_labels == patch_id

            print("\n========== SELECTED PATCH ==========")
            print("Patch ID:", patch_id)
            print("Face count:", int(np.sum(mask)))

            patch_faces = self.current_mesh.faces[mask]

            patch_vertices = np.unique(patch_faces)

            patch_points = self.current_mesh.vertices[patch_vertices]

            print("Bounding box minimum:", patch_points.min(axis=0))
            print("Bounding box maximum:", patch_points.max(axis=0))
            print("Center:", patch_points.mean(axis=0))
            print("===================================\n")

        self._render_product(reset_camera=False)

    def start_interactive_spray_path(
        self, standoff, cone_angle_deg, sampling_spacing=None,
        sprayer_profile=None, coating_process=None,
        excluded_face_mask=None,
        resume_existing=False,
    ):
        """Start a spray session, optionally continuing the existing coated route.

        When resume_existing is true, the previously recorded route and
        accumulated coating field are preserved. The operator can inspect the
        already-painted surface and add new strokes without starting over.
        """
        if self.current_mesh is None:
            raise RuntimeError("Load a product before starting an interactive spray path.")
        if not np.isfinite(standoff) or standoff <= 0.0:
            raise ValueError("Spray standoff must be a positive finite value.")
        if not np.isfinite(cone_angle_deg) or not 0.0 < cone_angle_deg < 179.0:
            raise ValueError("Spray cone angle must be in (0, 179) degrees.")
        if sampling_spacing is None:
            sampling_spacing = max(float(standoff) * 0.025, 1e-3)
        if not np.isfinite(sampling_spacing) or sampling_spacing <= 0.0:
            raise ValueError("Spray sampling spacing must be a positive finite value.")
        sampling_spacing = float(sampling_spacing)
        if self._interactive_spray_active:
            return

        # Entering route recording ends any post-FINISH single-point edit.
        self._interactive_selected_spray_point_index = None
        self._interactive_selected_spray_point_indices = set()
        self._interactive_spray_selection_anchor_index = None
        self._interactive_spray_point_drag_state = None
        self._interactive_deleted_point_undo_stack = []
        self._interactive_remove_selected_point_visuals()
        self._interactive_end_point_edit_mode()

        # Route editing is additive. Preserve the optimized route and the
        # accumulated wet-film state so the operator can see what has already
        # been sprayed and add only the missing coverage.
        self._atx_edit_applied_side=False
        preserve_existing = bool(resume_existing)
        existing_records = list(self._interactive_spray_records) if preserve_existing else []
        self._interactive_route_undo_stack = []
        self._interactive_pending_spray_strokes = []
        # Always initialize this local before the conditional. "ADD EXISTING"
        # enters this method with resume_existing=True, so the previous code
        # could reference connect_button before assignment.
        connect_button = getattr(self, "recorded_path_connect_button", None)
        if connect_button is not None:
            connect_button.blockSignals(True)
            connect_button.setChecked(False)
            connect_button.blockSignals(False)
        existing_thickness = (
            self._interactive_spray_face_thickness_um.copy()
            if preserve_existing
            and self._interactive_spray_face_thickness_um is not None
            and len(self._interactive_spray_face_thickness_um) == len(self.current_mesh.faces)
            else None
        )
        existing_surface_field = (
            copy.deepcopy(self._interactive_spray_surface_field)
            if preserve_existing
            and isinstance(self._interactive_spray_surface_field, dict)
            else None
        )

        self.display_mode = "spray_point_preview"
        self.trajectory_data = None
        self.patch_labels = None
        self.face_status_labels = None
        self.face_surface_types = None
        if excluded_face_mask is None:
            # Fail closed: Stage 3 must never silently treat an unclassified
            # product as fully paintable.
            self._interactive_spray_excluded_face_mask = np.ones(
                len(self.current_mesh.faces), dtype=bool
            )
        else:
            excluded_mask = np.asarray(excluded_face_mask, dtype=bool).reshape(-1)
            if excluded_mask.size != len(self.current_mesh.faces):
                raise ValueError(
                    "Stage 2 excluded-face mask must match the product triangle count."
                )
            self._interactive_spray_excluded_face_mask = excluded_mask.copy()

        self._interactive_spray_face_thickness_um = (
            existing_thickness
            if existing_thickness is not None
            else np.zeros(len(self.current_mesh.faces), dtype=np.float64)
        )
        self._interactive_spray_surface_field = (
            existing_surface_field
            if existing_surface_field is not None
            else {
            "schema": "STEP_BREP_UV_FILM_THICKNESS_FIELD_V3",
            "coordinate_frame": "ORIGINAL_STEP_FACE_UV",
            "field_representation": "CONTINUOUS_UV_TEXTURE_GRID",
            "interpolation_method": "CAD_SURFACE_METRIC_AWARE_GAUSSIAN",
            "texture_resolution": 256,
            "faces": {},
            }
        )
        self._interactive_spray_texture_actors = {}
        self._interactive_spray_texture_layout = {}
        self._interactive_spray_texture_objects = {}
        self._interactive_spray_dirty_face_ids = set()
        self._interactive_spray_base_opacity = None
        self._interactive_spray_face_area_mm2 = None
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_start_timestamp = None
        self._interactive_spray_paint_footprint_angle_deg = float(cone_angle_deg)
        self._interactive_spray_gun_collision = False
        self._interactive_spray_surface_excluded = False
        self._interactive_spray_collision_filter = None
        self._interactive_spray_paint_state_dirty = False
        self._interactive_coating_process = dict(coating_process or {})
        try:
            self._interactive_spray_paint_target_um = max(
                float(self._interactive_coating_process.get(
                    "target_dry_film_thickness_um",
                    DEFAULT_COATING_PROCESS["target_dry_film_thickness_um"],
                )),
                1e-9,
            )
        except (TypeError, ValueError):
            self._interactive_spray_paint_target_um = DEFAULT_COATING_PROCESS[
                "target_dry_film_thickness_um"
            ]
        self._render_product(reset_camera=False)
        # Route generation must show the neutral CAD surface. STEP UV coating
        # textures are created later, only when the simulation page is opened.
        self._interactive_build_excluded_face_overlay()

        self._interactive_spray_standoff = float(standoff)
        self._interactive_spray_cone_angle_deg = float(cone_angle_deg)
        self._interactive_spray_sampling_spacing = float(sampling_spacing)
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_sprayer_profile = dict(sprayer_profile or {})
        self.set_transfer_sprayer_profile(sprayer_profile)
        try:
            tail_sigma_fraction = max(
                float(self._interactive_sprayer_profile.get(
                    "overspray_tail_sigma_fraction", 0.35
                )),
                0.05,
            )
        except (TypeError, ValueError):
            tail_sigma_fraction = 0.35
        overspray_extent_factor = 1.0 + 3.0 * tail_sigma_fraction
        self._interactive_spray_paint_footprint_angle_deg = math.degrees(
            2.0 * math.atan(
                math.tan(math.radians(self._interactive_spray_cone_angle_deg * 0.5))
                * overspray_extent_factor
            )
        )
        self._interactive_recorded_replay_timer.stop()
        if self._interactive_recorded_replay_actor is not None:
            try:
                self.plotter.remove_actor(self._interactive_recorded_replay_actor, render=False)
            except Exception:
                pass
            self._interactive_recorded_replay_actor = None
        if not preserve_existing:
            self.interactive_recorded_path_panel.hide()
        else:
            self.interactive_recorded_path_panel.show()
            self.recorded_path_replay_button.setEnabled(len(existing_records) >= 2)
        self._interactive_spray_transform = self._actor_matrix_array().copy()
        self._interactive_spray_transform_inverse = np.linalg.inv(
            self._interactive_spray_transform
        )
        self._interactive_mesh_vertices = np.asarray(self.current_mesh.vertices, dtype=np.float64)
        self._interactive_mesh_faces = np.asarray(self.current_mesh.faces, dtype=np.int64)
        self._interactive_mesh_face_normals = np.asarray(self.current_mesh.face_normals, dtype=np.float64)
        self._interactive_mesh_face_areas = np.asarray(self.current_mesh.area_faces, dtype=np.float64)
        face_vertices = self._interactive_mesh_vertices[self._interactive_mesh_faces]
        self._interactive_mesh_face_centroids = np.mean(face_vertices, axis=1)
        mesh_extent = np.ptp(self._interactive_mesh_vertices, axis=0)
        self._interactive_mesh_diagonal = float(np.linalg.norm(mesh_extent))
        self._interactive_planar_normal_cache = []
        self._interactive_step_planar_normal_cache = {}
        self._interactive_spray_surface = self._to_polydata(self.current_mesh).clean()
        self._interactive_spray_locator = vtkOBBTree()
        self._interactive_spray_locator.SetDataSet(self._interactive_spray_surface)
        self._interactive_spray_locator.BuildLocator()
        self._interactive_spray_latest_pose = None
        for preview_group in getattr(
            self, "_interactive_completed_stroke_preview_actors", []
        ):
            self._interactive_remove_preview_actor_group(preview_group)
        self._interactive_completed_stroke_preview_actors = []
        self._interactive_deleted_point_undo_stack = []
        self._interactive_spray_records = list(existing_records)
        self._interactive_pending_spray_strokes = []
        self._interactive_spray_stroke_input_poses = []
        if existing_records:
            # Continue stroke IDs after the existing route.
            existing_stroke_ids = [
                int(item.get("stroke_id", -1)) for item in existing_records
            ]
            self._interactive_spray_stroke_id = max(existing_stroke_ids)

            # Exclude the idle time between editing sessions from the
            # recording elapsed-time metric.
            latest_timestamp = max(
                float(item.get("timestamp", 0.0))
                for item in existing_records
            )
            timestamp_shift = time.monotonic() - latest_timestamp
            if np.isfinite(timestamp_shift):
                for item in existing_records:
                    item["timestamp"] = (
                        float(item.get("timestamp", 0.0)) + timestamp_shift
                    )
            latest_product_time = max(
                float(item.get("t_product_s", 0.0))
                for item in existing_records
            )
            # Keep the product-relative time column monotonic when imported
            # or previously recorded groups are followed by new hand-drawn
            # groups in this editing session.
            self._interactive_spray_start_timestamp = (
                time.monotonic() - latest_product_time
            )
        else:
            self._interactive_spray_stroke_id = -1
            self._interactive_spray_start_timestamp = None
        self._interactive_spray_painted_actors = []
        self._interactive_spray_live_actors = []
        self._interactive_spray_active = True
        self.clear_transfer_previews(render=False)

        # Route editing preserves the recorded path but never renders or
        # updates a coating field. The simulation page owns that state.
        if preserve_existing:
            self._refresh_interactive_recorded_path_actor()

        # Cursor motion only previews the nozzle. Paint deposition and pose
        # recording are gated by the left mouse button.
        self._interactive_spray_recording = False
        # Preserve the existing stroke counter in additive edit mode so every
        # new stroke gets a unique ID after the existing route.
        if not existing_records:
            self._interactive_spray_stroke_id = -1
        self._interactive_last_record_time = 0.0

        interactor = self.plotter.iren.interactor
        style = interactor.GetInteractorStyle()
        self._interactive_saved_style = style
        if style is not None:
            self._interactive_saved_style_enabled = bool(style.GetEnabled())
        self._interactive_spray_input_style = vtkInteractorStyleUser()
        self.interaction_mode_panel.show()
        self.working_distance_spin.setEnabled(True)
        factor = self._get_source_mm_factor()
        if factor is not None:
            self.working_distance_spin.blockSignals(True)
            self.working_distance_spin.setValue(float(standoff) * float(factor))
            self.working_distance_spin.blockSignals(False)
        # Stage entry starts in normal camera navigation. Space explicitly
        # switches the viewport to operator-controlled spray input.
        self._interactive_spray_mode = "camera"
        self._update_interaction_mode_indicators("camera")

        # Viewport HUD text is intentionally disabled; keep the handle None
        # so legacy status-update paths remain harmless no-ops.
        self._interactive_hud_actor = None
        self.plotter.render()

    def _interactive_build_excluded_face_overlay(self):
        """Show Stage 2 non-paintable triangles as a persistent red overlay."""
        mask = self._interactive_spray_excluded_face_mask
        if mask is None or not np.any(mask) or self.current_mesh is None:
            return False
        excluded_ids = np.flatnonzero(mask)
        if not len(excluded_ids):
            return False
        try:
            source = self._to_polydata(self.current_mesh)
            excluded_surface = source.extract_cells(excluded_ids).extract_surface().triangulate()
            if excluded_surface.n_cells == 0:
                return False
            excluded_surface = excluded_surface.compute_normals(
                point_normals=True,
                cell_normals=False,
                auto_orient_normals=False,
                inplace=False,
            )
            points = np.asarray(excluded_surface.points, dtype=np.float64)
            normals = np.asarray(
                excluded_surface.point_data.get("Normals", np.zeros_like(points)),
                dtype=np.float64,
            )
            diagonal = float(np.linalg.norm(
                np.asarray(self.current_mesh.bounds[1], dtype=np.float64)
                - np.asarray(self.current_mesh.bounds[0], dtype=np.float64)
            ))
            offset = max(diagonal * 3e-6, 1e-8)
            if normals.shape == points.shape:
                excluded_surface.points = points + normals * offset
            actor = self.plotter.add_mesh(
                excluded_surface,
                color="#FF3030",
                opacity=0.42,
                lighting=False,
                show_edges=False,
                pickable=False,
                name="stage2_excluded_face_overlay",
            )
            actor.SetOrigin(0.0, 0.0, 0.0)
            actor.SetUserMatrix(
                self._vtk_matrix_from_numpy(self._actor_matrix_array())
            )
            self._interactive_spray_excluded_overlay_actor = actor
            return True
        except Exception:
            self._interactive_spray_excluded_overlay_actor = None
            return False

    def _interactive_build_brep_texture_actors(self):
        """Create one UV-textured render surface per original STEP B-Rep Face.

        The source mesh actor remains the authoritative picker/occlusion
        geometry. Textured actors are non-pickable display surfaces only.
        """
        if self.current_mesh is None or self._pose_actor is None:
            return False
        try:
            from core.step_loader import get_step_brep_context
            from core.uv_coating_texture import (
                DEFAULT_UV_TEXTURE_RESOLUTION,
                face_uv_layout,
                face_uv_triangles_to_texture_coordinates,
            )
            context = get_step_brep_context(self.current_mesh)
            if context is None:
                return False
            face_ids = np.asarray(context["triangle_face_ids"], dtype=np.int64)
            uv_triangles_all = np.asarray(context["triangle_uvs"], dtype=np.float64)
            uv_valid = np.asarray(context["triangle_uv_valid"], dtype=bool)
            if not np.any(uv_valid):
                return False

            resolution = int(DEFAULT_UV_TEXTURE_RESOLUTION)
            diagonal = float(np.linalg.norm(
                np.asarray(self.current_mesh.bounds[1])
                - np.asarray(self.current_mesh.bounds[0])
            ))
            offset = max(diagonal * 1e-6, 1e-8)
            built_triangle_count = 0

            for face_id in sorted(int(value) for value in np.unique(face_ids[uv_valid])):
                triangle_ids = np.flatnonzero((face_ids == face_id) & uv_valid)
                if triangle_ids.size == 0:
                    continue
                uv_triangles = uv_triangles_all[triangle_ids]
                face_record = context["face_records"][face_id - 1]
                layout = face_uv_layout(face_record, uv_triangles)
                texture_coordinates = face_uv_triangles_to_texture_coordinates(
                    uv_triangles,
                    layout["uv_bounds"],
                    periodic_u=layout["periodic_u"],
                    periodic_v=layout["periodic_v"],
                )

                source_triangles = np.asarray(
                    self.current_mesh.faces[triangle_ids], dtype=np.int64
                )
                points = np.asarray(
                    self.current_mesh.vertices[source_triangles], dtype=np.float64
                ).reshape(-1, 3)
                triangle_normals = np.asarray(
                    self.current_mesh.face_normals[triangle_ids], dtype=np.float64
                )
                points += np.repeat(triangle_normals, 3, axis=0) * offset

                packed_faces = np.empty((len(triangle_ids), 4), dtype=np.int64)
                packed_faces[:, 0] = 3
                packed_faces[:, 1:] = np.arange(
                    len(triangle_ids) * 3, dtype=np.int64
                ).reshape(-1, 3)
                textured_mesh = pv.PolyData(points, packed_faces.reshape(-1))
                textured_mesh.active_texture_coordinates = (
                    texture_coordinates.reshape(-1, 2).astype(np.float32)
                )

                # Reuse the original mesh's vertex normals on the UV render
                # surface. Vertices are duplicated per triangle for Face-local
                # UV seams, but matching point normals keep the CAD surface
                # visually smooth across tessellation boundaries.
                source_vertex_normals = np.asarray(
                    self.current_mesh.vertex_normals, dtype=np.float64
                )
                if (
                    source_vertex_normals.shape
                    == (len(self.current_mesh.vertices), 3)
                    and np.isfinite(source_vertex_normals).all()
                ):
                    point_normals = source_vertex_normals[source_triangles].reshape(-1, 3)
                    normal_lengths = np.linalg.norm(point_normals, axis=1)
                    point_normals /= np.maximum(normal_lengths[:, None], 1e-12)
                    textured_mesh.point_data["Normals"] = point_normals.astype(np.float32)

                base_image = np.full(
                    (resolution, resolution, 3), 168, dtype=np.uint8
                )
                texture = pv.Texture(
                    base_image,
                    interpolate=True,
                    repeat=bool(layout["periodic_u"] or layout["periodic_v"]),
                )
                actor = self.plotter.add_mesh(
                    textured_mesh,
                    texture=texture,
                    lighting=True,
                    smooth_shading=False,
                    ambient=0.22,
                    diffuse=0.78,
                    specular=0.28,
                    specular_power=28.0,
                    pickable=False,
                    name=f"interactive_brep_coating_face_{face_id}",
                )
                actor.GetProperty().SetInterpolationToPhong()
                actor.SetOrigin(0.0, 0.0, 0.0)
                actor.SetUserMatrix(
                    self._vtk_matrix_from_numpy(self._actor_matrix_array())
                )
                self._interactive_spray_texture_actors[face_id] = actor
                self._interactive_spray_texture_layout[face_id] = {
                    **layout,
                    "resolution": resolution,
                    "triangle_count": int(len(triangle_ids)),
                    "triangle_ids": triangle_ids,
                }
                self._interactive_spray_texture_objects[face_id] = texture
                built_triangle_count += int(len(triangle_ids))

            # When every source triangle has exact Face UVs, the texture
            # surfaces fully replace the base mesh visually. Keep that base
            # actor pickable; vtkCellPicker still uses it for global cell IDs.
            if built_triangle_count == len(self.current_mesh.faces):
                self._interactive_spray_base_opacity = float(
                    self._pose_actor.GetProperty().GetOpacity()
                )
                self._pose_actor.GetProperty().SetOpacity(0.001)
            if self._interactive_spray_texture_actors:
                self.plotter.render()
                return True
        except Exception as exc:
            print(
                "[B-REP UV TEXTURE WARNING] Falling back to mesh coating colors: "
                f"{type(exc).__name__}: {exc}"
            )
        return False

    def _interactive_refresh_brep_texture_images(self):
        """Update only the Face textures whose continuous UV fields changed."""
        if not self._interactive_spray_texture_actors:
            return
        faces = self._interactive_spray_surface_field.get("faces", {})
        target = max(float(self._interactive_spray_paint_target_um), 1e-9)
        dirty_ids = set(self._interactive_spray_dirty_face_ids)
        if not dirty_ids:
            dirty_ids = {int(value) for value in faces}
        for face_id in sorted(dirty_ids):
            face_record = faces.get(face_id, faces.get(str(face_id)))
            if face_record is None:
                continue
            face_id = int(face_id)
            actor = self._interactive_spray_texture_actors.get(face_id)
            grid = face_record.get("thickness_grid_um")
            if actor is None or grid is None:
                continue
            thickness_values = np.asarray(grid, dtype=np.float64)
            if self._interactive_spray_display_mode == "paint_color":
                paint_rgb = self._interactive_selected_paint_rgb()
                coverage = np.clip(
                    thickness_values / max(target * 0.02, 0.25), 0.0, 1.0
                )
                rgb = np.rint(
                    168.0 * (1.0 - coverage[..., None])
                    + paint_rgb[None, None, :] * coverage[..., None]
                ).astype(np.uint8)
            else:
                rgb = map_film_thickness_to_rgb(thickness_values, target)

            # A face becomes progressively glossier as its deposited film
            # builds. The UV texture carries the spatial color/thickness
            # pattern; the material response adds the wet-coating highlight.
            positive = thickness_values[thickness_values > 1e-6]
            wetness = (
                float(np.clip(np.percentile(positive, 90) / target, 0.0, 1.0))
                if positive.size else 0.0
            )
            prop = actor.GetProperty()
            prop.SetInterpolationToPhong()
            prop.SetAmbient(0.18 + 0.08 * wetness)
            prop.SetDiffuse(0.82 - 0.08 * wetness)
            prop.SetSpecular(0.18 + 0.62 * wetness)
            prop.SetSpecularPower(18.0 + 42.0 * wetness)

            # VTK texture image rows are bottom-up relative to UV v.
            image = np.ascontiguousarray(np.flipud(rgb), dtype=np.uint8)
            texture = pv.Texture(
                image,
                interpolate=True,
                repeat=bool(
                    face_record.get("periodic_u", False)
                    or face_record.get("periodic_v", False)
                ),
            )
            actor.SetTexture(texture)
            actor.GetMapper().Modified()
            self._interactive_spray_texture_objects[face_id] = texture
        self._interactive_spray_dirty_face_ids.clear()
        self._interactive_spray_paint_state_dirty = False

    def _interactive_export_surface_field(self):
        """Return a serialization-friendly copy of the per-Face UV thickness grids."""
        source = self._interactive_spray_surface_field or {}
        exported = {
            key: value
            for key, value in source.items()
            if key != "faces"
        }
        exported["faces"] = {}
        for face_id, record in source.get("faces", {}).items():
            copied = {
                key: value
                for key, value in record.items()
                if key != "thickness_grid_um"
            }
            grid = record.get("thickness_grid_um")
            if grid is not None:
                copied["thickness_grid_um"] = np.asarray(
                    grid, dtype=np.float32
                ).round(4).tolist()
            exported["faces"][int(face_id)] = copied
        return exported

    def _interactive_paint_rgb(self):
        """Build stable per-face RGB values from accumulated coating thickness."""
        if self.current_mesh is None:
            return None
        thickness = self._interactive_spray_face_thickness_um
        if thickness is None or len(thickness) != len(self.current_mesh.faces):
            return None
        target = max(float(self._interactive_spray_paint_target_um), 1e-9)
        if self._interactive_spray_display_mode == "paint_color":
            paint_rgb = self._interactive_selected_paint_rgb()
            coverage = np.clip(
                np.asarray(thickness, dtype=np.float64) / max(target * 0.02, 0.25),
                0.0, 1.0,
            )
            return np.rint(
                168.0 * (1.0 - coverage[:, None])
                + paint_rgb[None, :] * coverage[:, None]
            ).astype(np.uint8)
        return map_film_thickness_to_rgb(thickness, target)

    def _interactive_refresh_paint_visual(self, render=True):
        """Refresh the single persistent product actor after coating changes."""
        if self._pose_actor is None:
            return
        if self._interactive_spray_texture_actors:
            try:
                self._interactive_refresh_brep_texture_images()
                if render:
                    self.plotter.render()
                return
            except Exception as exc:
                print(
                    "[B-REP UV TEXTURE UPDATE WARNING] "
                    f"{type(exc).__name__}: {exc}"
                )
                self._interactive_spray_paint_state_dirty = True
                return
        rgb = self._interactive_paint_rgb()
        if rgb is None:
            return
        try:
            polydata = self._pose_actor.GetMapper().GetInput()
            if polydata is None or polydata.GetNumberOfCells() != len(rgb):
                return
            polydata.cell_data["Interactive Paint RGB"] = rgb
            polydata.Modified()
            self._pose_actor.GetMapper().Modified()
            if render:
                self.plotter.render()
        except Exception:
            self._interactive_spray_paint_state_dirty = True

    def _interactive_refresh_recorded_paint_color(self):
        """Recolor accumulated paint without replacing any geometry."""
        self._interactive_refresh_paint_visual(render=True)

    def _interactive_remove_live_actors(self):
        for actor in self._interactive_spray_live_actors:
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._interactive_spray_live_actors = []

    def update_interactive_sprayer_profile(self, sprayer_profile, sampling_spacing):
        """Apply changed sprayer geometry to the active route preview immediately."""
        if (getattr(self, "_fast_coverage_actor", None) is not None
                or getattr(self, "_fast_coverage_job", None) is not None):
            self._clear_fast_coverage()
        self.set_transfer_sprayer_profile(sprayer_profile)
        if not self._interactive_spray_active:
            return False

        profile = dict(sprayer_profile or {})
        factor = self._get_source_mm_factor()
        if factor is None:
            return False

        standoff_mm = float(profile.get("standoff_mm", 0.0))
        cone_angle_deg = float(profile.get("spray_cone_angle_deg", 0.0))
        if not np.isfinite(standoff_mm) or standoff_mm <= 0.0:
            raise ValueError("Spray working distance must be finite and positive.")
        if (
            not np.isfinite(cone_angle_deg)
            or not 0.0 < cone_angle_deg < 179.0
        ):
            raise ValueError("Spray cone angle must be between 0 and 179 degrees.")
        spacing_source = float(sampling_spacing)
        if not np.isfinite(spacing_source) or spacing_source <= 0.0:
            raise ValueError("Spray point spacing must be finite and positive.")

        distance_source = standoff_mm / float(factor)
        self._interactive_sprayer_profile = profile
        self._interactive_spray_standoff = distance_source
        self._interactive_spray_cone_angle_deg = cone_angle_deg
        self._interactive_spray_sampling_spacing = spacing_source

        # A settings change starts a new sampling interval; never interpolate
        # between points generated with two different spray geometries.
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None

        try:
            tail_sigma_fraction = max(
                float(profile.get("overspray_tail_sigma_fraction", 0.35)),
                0.05,
            )
        except (TypeError, ValueError):
            tail_sigma_fraction = 0.35
        overspray_extent_factor = 1.0 + 3.0 * tail_sigma_fraction
        self._interactive_spray_paint_footprint_angle_deg = math.degrees(
            2.0 * math.atan(
                math.tan(math.radians(cone_angle_deg * 0.5))
                * overspray_extent_factor
            )
        )

        self.working_distance_spin.blockSignals(True)
        self.working_distance_spin.setValue(standoff_mm)
        self.working_distance_spin.blockSignals(False)

        pose = self._interactive_spray_latest_pose
        if pose is not None:
            updated = dict(pose)
            surface_point = np.asarray(
                pose["surface_point_world"], dtype=np.float64
            )
            direction = np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            )
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            updated["nozzle_point_world"] = (
                surface_point - direction * distance_source
            )
            updated["timestamp"] = time.monotonic()

            # Rebuild the cone and footprint without recording an extra route
            # sample merely because the operator edited the sprayer profile.
            was_recording = self._interactive_spray_recording
            self._interactive_spray_recording = False
            try:
                self._interactive_update_cursor(updated)
            finally:
                self._interactive_spray_recording = was_recording
        else:
            self.plotter.render()
        return True

    def _on_interactive_working_distance_changed(self, value_mm):
        """Change the spray tip-to-surface working distance live."""
        if not self._interactive_spray_active:
            return
        factor = self._get_source_mm_factor()
        if factor is None or not np.isfinite(value_mm):
            return
        distance_source = float(value_mm) / float(factor)
        if distance_source <= 0.0:
            return

        self._interactive_spray_standoff = distance_source

        # Changing the working distance is a discontinuous nozzle motion.
        if self._interactive_spray_recording:
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
    
        pose = self._interactive_spray_latest_pose
        if pose is None:
            return

        surface_point = np.asarray(pose["surface_point_world"], dtype=np.float64)
        normal = np.asarray(pose["surface_normal_world"], dtype=np.float64)
        normal /= max(float(np.linalg.norm(normal)), 1e-12)

        direction = np.asarray(
            pose["spray_direction_world"], dtype=np.float64
        )
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        updated = dict(pose)
        # Working distance is measured along the current cone centerline,
        # preserving its surface intersection even when the cone is tilted.
        updated["nozzle_point_world"] = surface_point - direction * distance_source
        updated["timestamp"] = time.monotonic()
        self._interactive_update_cursor(updated)

    @staticmethod
    def _interactive_rotate_spray_direction(direction, yaw_deg, pitch_deg):
        """Rotate the spray axis without changing the nozzle or surface position."""
        axis = np.asarray(direction, dtype=np.float64).copy()
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        yaw, pitch = math.radians(float(yaw_deg)), math.radians(float(pitch_deg))
        if abs(yaw) < 1e-12 and abs(pitch) < 1e-12:
            return axis
        reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference, axis))) > 0.92:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        yaw_axis = np.cross(reference, axis)
        yaw_axis /= max(float(np.linalg.norm(yaw_axis)), 1e-12)
        pitch_axis = np.cross(axis, yaw_axis)
        pitch_axis /= max(float(np.linalg.norm(pitch_axis)), 1e-12)
        def rotate(vector, rotation_axis, angle):
            cosine, sine = math.cos(angle), math.sin(angle)
            return (vector*cosine + np.cross(rotation_axis, vector)*sine
                    + rotation_axis*float(np.dot(rotation_axis, vector))*(1.0-cosine))
        yawed = rotate(axis, yaw_axis, yaw)
        yawed_pitch = rotate(pitch_axis, yaw_axis, yaw)
        result = rotate(yawed, yawed_pitch, pitch)
        return result / max(float(np.linalg.norm(result)), 1e-12)

    def _interactive_stable_planar_normal_local(
        self, cell_id, point_local, fallback_normal, barycentric=None,
        seed_normal=None, allow_mesh_estimation=False,
    ):
        """Return a stable outward normal for a planar CAD/mesh face.

        Exact STEP planes use their analytic B-Rep normal. Mesh-only models use
        an area-weighted consensus of similarly oriented triangles lying on
        the same plane. Curved/non-planar surfaces retain their original local
        normal so this correction does not flatten curved geometry.
        """
        cell_id = int(cell_id)
        point_local = np.asarray(point_local, dtype=np.float64)
        fallback = np.asarray(fallback_normal, dtype=np.float64)
        fallback_length = float(np.linalg.norm(fallback))
        if (
            point_local.shape != (3,)
            or fallback.shape != (3,)
            or not np.all(np.isfinite(point_local))
            or not np.all(np.isfinite(fallback))
            or not np.isfinite(fallback_length)
            or fallback_length <= 1e-12
        ):
            return fallback_normal
        fallback = fallback / fallback_length
        seed = np.asarray(
            fallback if seed_normal is None else seed_normal,
            dtype=np.float64,
        )
        seed_length = float(np.linalg.norm(seed))
        if (
            seed.shape != (3,)
            or not np.all(np.isfinite(seed))
            or not np.isfinite(seed_length)
            or seed_length <= 1e-12
        ):
            seed = fallback
        else:
            seed = seed / seed_length

        # Prefer the exact geometric normal for planar STEP faces. All mesh
        # triangles belonging to one B-Rep plane then share the same normal.
        try:
            from core.step_loader import (
                evaluate_step_face_surface,
                get_step_brep_context,
                get_step_triangle_surface_coordinates,
            )
            context = get_step_brep_context(self.current_mesh)
            if context is not None:
                face_ids = context["triangle_face_ids"]
                if 0 <= cell_id < len(face_ids):
                    face_id = int(face_ids[cell_id])
                    record = context["face_records"][face_id - 1]
                    if record.get("surface_type") == "PLANE":
                        cached = self._interactive_step_planar_normal_cache.get(face_id)
                        if cached is None:
                            weights = (
                                np.asarray(barycentric, dtype=np.float64)
                                if barycentric is not None
                                else np.asarray([1.0 / 3.0] * 3, dtype=np.float64)
                            )
                            coordinates = get_step_triangle_surface_coordinates(
                                self.current_mesh, cell_id, weights
                            )
                            exact = evaluate_step_face_surface(
                                self.current_mesh,
                                face_id,
                                coordinates["uv"][0],
                                coordinates["uv"][1],
                            )
                            cached = np.asarray(exact["normal"], dtype=np.float64)
                            cached_length = float(np.linalg.norm(cached))
                            if (
                                cached.shape != (3,)
                                or not np.all(np.isfinite(cached))
                                or cached_length <= 1e-12
                            ):
                                cached = None
                            else:
                                cached = cached / cached_length
                                self._interactive_step_planar_normal_cache[face_id] = cached
                        if cached is not None:
                            return cached.copy()
        except (
            ImportError, AttributeError, IndexError, KeyError, TypeError,
            ValueError, RuntimeError,
        ):
            # Missing STEP UV data or unavailable Open CASCADE support should
            # fall through to the mesh-based estimator.
            pass

        # Reuse a previously identified mesh plane when the new hit has a
        # matching normal and lies within that plane's geometric tolerance.
        angular_cosine = math.cos(math.radians(5.0))
        diagonal = max(float(self._interactive_mesh_diagonal), 1e-9)
        plane_tolerance = max(diagonal * 1.0e-4, 1.0e-8)
        for entry in self._interactive_planar_normal_cache:
            alignment = float(np.dot(entry["normal"], seed))
            plane_distance = abs(float(np.dot(
                entry["normal"], point_local - entry["point"]
            )))
            if alignment >= angular_cosine and plane_distance <= entry["tolerance"]:
                return entry["normal"].copy()

        if not allow_mesh_estimation:
            return fallback

        normals = self._interactive_mesh_face_normals
        areas = self._interactive_mesh_face_areas
        centroids = self._interactive_mesh_face_centroids
        if (
            normals is None or areas is None or centroids is None
            or cell_id < 0 or cell_id >= len(normals)
        ):
            return fallback
        alignment = normals @ seed
        plane_distance = np.abs((centroids - point_local) @ seed)
        candidates = (
            (alignment >= angular_cosine)
            & (plane_distance <= plane_tolerance)
            & np.isfinite(areas)
            & (areas > 1e-15)
        )
        candidate_ids = np.flatnonzero(candidates)
        if candidate_ids.size < 2:
            return fallback

        weights = np.asarray(areas[candidate_ids], dtype=np.float64)
        consensus = np.sum(normals[candidate_ids] * weights[:, None], axis=0)
        consensus_length = float(np.linalg.norm(consensus))
        if not np.isfinite(consensus_length) or consensus_length <= 1e-12:
            return fallback
        consensus /= consensus_length
        if float(np.dot(consensus, seed)) < 0.0:
            consensus *= -1.0

        self._interactive_planar_normal_cache.append({
            "normal": consensus.copy(),
            "point": point_local.copy(),
            "tolerance": plane_tolerance,
        })
        return consensus

    def _interactive_pick_surface_pose(self, x, y, estimate_planar=False):
        if self._pose_actor is None or self.current_mesh is None:
            return None
        picker = self._patch_cell_picker
        picker.InitializePickList()
        picker.AddPickList(self._pose_actor)
        picker.PickFromListOn()
        if not picker.Pick(int(x), int(y), 0, self.plotter.renderer):
            return None
        if picker.GetActor() != self._pose_actor:
            return None

        cell_id = int(picker.GetCellId())
        face_normals = np.asarray(self.current_mesh.face_normals, dtype=float)
        if cell_id < 0 or cell_id >= len(face_normals):
            return None
        excluded_mask = self._interactive_spray_excluded_face_mask
        surface_excluded = (
            excluded_mask is not None
            and cell_id < len(excluded_mask)
            and bool(excluded_mask[cell_id])
        )
        normal_local = face_normals[cell_id]
        # Interpolate vertex normals at the picked triangle location so the
        # nozzle attitude does not jump at every triangle boundary.
        try:
            vertex_normals = np.asarray(self.current_mesh.vertex_normals, dtype=float)
            face_vertices = np.asarray(self.current_mesh.faces[cell_id], dtype=np.int64)
            parametric = np.asarray(picker.GetPCoords(), dtype=float)
            if (
                vertex_normals.shape == (len(self.current_mesh.vertices), 3)
                and face_vertices.shape == (3,)
                and parametric.shape == (3,)
            ):
                weights = np.asarray([
                    1.0 - parametric[0] - parametric[1],
                    parametric[0],
                    parametric[1],
                ], dtype=float)
                interpolated = weights @ vertex_normals[face_vertices]
                if np.all(np.isfinite(interpolated)) and np.linalg.norm(interpolated) > 1e-12:
                    normal_local = interpolated
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        hit_world = np.asarray(picker.GetPickPosition(), dtype=float)
        if hit_world.shape != (3,) or not np.all(np.isfinite(hit_world)):
            return None
        transform = self._actor_matrix_array()
        try:
            hit_local = (
                np.linalg.inv(transform)
                @ np.append(hit_world, 1.0)
            )[:3]
        except np.linalg.LinAlgError:
            return None
        pick_parametric = np.asarray(picker.GetPCoords(), dtype=np.float64)
        pick_barycentric = None
        if pick_parametric.shape == (3,):
            pick_barycentric = np.asarray([
                1.0 - pick_parametric[0] - pick_parametric[1],
                pick_parametric[0],
                pick_parametric[1],
            ], dtype=np.float64)
        normal_local = self._interactive_stable_planar_normal_local(
            cell_id, hit_local, normal_local,
            barycentric=pick_barycentric,
            seed_normal=face_normals[cell_id],
            allow_mesh_estimation=bool(estimate_planar),
        )
        normal_length = float(np.linalg.norm(normal_local))
        if not np.isfinite(normal_length) or normal_length <= 1e-12:
            return None
        normal_local = normal_local / normal_length

        # The spray direction is defined directly in the original CAD /
        # product frame. Apply the operator's yaw/pitch there, not in a
        # renderer/world frame. Convert it to scene coordinates only for
        # transient viewport geometry (gun, cone and collision checks).
        spray_direction_product = -normal_local.copy()
        spray_direction_product = self._interactive_rotate_spray_direction(
            spray_direction_product,
            self._interactive_spray_angle_y_deg,
            self._interactive_spray_angle_x_deg,
        )
        direction_length = float(np.linalg.norm(spray_direction_product))
        if not np.isfinite(direction_length) or direction_length <= 1e-12:
            return None
        spray_direction_product /= direction_length
        spray_direction_world = transform[:3, :3] @ spray_direction_product
        world_direction_length = float(np.linalg.norm(spray_direction_world))
        if not np.isfinite(world_direction_length) or world_direction_length <= 1e-12:
            return None
        spray_direction_world /= world_direction_length

        # Surface normals use the inverse transpose under non-uniform scale.
        try:
            normal_world = np.linalg.inv(transform[:3, :3]).T @ normal_local
        except np.linalg.LinAlgError:
            return None
        normal_world_length = float(np.linalg.norm(normal_world))
        if normal_world_length <= 1e-12:
            return None
        normal_world /= normal_world_length
        nozzle_world = hit_world + normal_world * self._interactive_spray_standoff
        return {
            "surface_point_world": hit_world,
            "surface_normal_world": normal_world,
            "nozzle_point_world": nozzle_world,
            "spray_direction_product": spray_direction_product.copy(),
            "spray_direction_world": spray_direction_world,
            "cell_id": cell_id,
            "paintable": not surface_excluded,
            "timestamp": time.monotonic(),
        }

    @staticmethod
    def _interactive_pose_quaternion_from_direction(direction_product):
        """Build a product-frame orientation with the tool's local +Z on the spray axis.

        The real spray axis is the nozzle's local +Z axis. The nozzle mounting
        convention is local +X aligned with robot/product +X, local +Y aligned
        with robot/product -Y, and local +Z aligned with robot/product -Z when
        the spray direction is robot/product -Z. For arbitrary spray directions,
        local +X is kept as close as possible to product +X to define roll.
        """
        z_axis = np.asarray(direction_product, dtype=np.float64)
        z_norm = float(np.linalg.norm(z_axis))
        if z_axis.shape != (3,) or not np.all(np.isfinite(z_axis)) or z_norm <= 1e-12:
            raise ValueError("Cannot build orientation from an invalid spray direction.")
        z_axis = z_axis / z_norm

        # Preserve the known tool roll convention: local +X follows CAD +X
        # as closely as possible, then local +Y completes a right-handed frame.
        reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(reference, z_axis))) > 0.95:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        x_axis = reference - float(np.dot(reference, z_axis)) * z_axis
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)

        rotation = np.column_stack((x_axis, y_axis, z_axis))
        trace = float(np.trace(rotation))
        if trace > 0.0:
            scale = math.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * scale
            qx = (rotation[2, 1] - rotation[1, 2]) / scale
            qy = (rotation[0, 2] - rotation[2, 0]) / scale
            qz = (rotation[1, 0] - rotation[0, 1]) / scale
        elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qw = (rotation[2, 1] - rotation[1, 2]) / scale
            qx = 0.25 * scale
            qy = (rotation[0, 1] + rotation[1, 0]) / scale
            qz = (rotation[0, 2] + rotation[2, 0]) / scale
        elif rotation[1, 1] > rotation[2, 2]:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qw = (rotation[0, 2] - rotation[2, 0]) / scale
            qx = (rotation[0, 1] + rotation[1, 0]) / scale
            qy = 0.25 * scale
            qz = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qw = (rotation[1, 0] - rotation[0, 1]) / scale
            qx = (rotation[0, 2] + rotation[2, 0]) / scale
            qy = (rotation[1, 2] + rotation[2, 1]) / scale
            qz = 0.25 * scale
        quaternion = np.asarray([qx, qy, qz, qw], dtype=np.float64)
        return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)

    def _interactive_pose_to_product_frame(self, pose):
        """Express the nozzle pose and surface point in the original CAD frame.

        The mouse hit is the surface point, while the actual recorded spray
        pose is the nozzle point offset from that surface by the configured
        working distance. Both points are preserved separately in the product
        frame. No robot-frame or TCP transformation is applied here.
        """
        inverse = np.linalg.inv(self._interactive_spray_transform)
        nozzle_h = np.append(pose["nozzle_point_world"], 1.0)
        surface_h = np.append(pose["surface_point_world"], 1.0)
        product_rotation = self._interactive_product_rotation_matrix(
            self._interactive_spray_transform[:3, :3]
        )
        # The authoritative direction is already expressed in product
        # coordinates at the picking stage. Keep a compatibility fallback
        # for poses created by older interpolation / hole-mode code.
        direction_product = np.asarray(
            pose.get("spray_direction_product"), dtype=np.float64
        ) if pose.get("spray_direction_product") is not None else (
            product_rotation.T @ np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            )
        )
        direction_product /= max(float(np.linalg.norm(direction_product)), 1e-12)

        nozzle_point_product = (inverse @ nozzle_h)[:3]
        surface_point_product = (inverse @ surface_h)[:3]

        normal_product = self._interactive_spray_transform[:3, :3].T @ np.asarray(
            pose["surface_normal_world"], dtype=np.float64
        )
        normal_product /= max(float(np.linalg.norm(normal_product)), 1e-12)
        return {
            "nozzle_point": nozzle_point_product.copy(),
            "surface_point": surface_point_product.copy(),
            "surface_normal": normal_product,
            "spray_direction": direction_product,
            "quaternion_xyzw": self._interactive_pose_quaternion_from_direction(
                direction_product
            ),
        }

    def _interactive_apply_paint_deposition(self, patch, pose, duration_s=None):
        """Accumulate geometry-aware deposition for one sampled spray interval."""
        # Defense in depth: collision must block the deposition calculation,
        # not merely suppress path recording in the cursor event handler.
        if (
            self._interactive_spray_gun_collision
            or self._interactive_spray_surface_excluded
            or not bool(pose.get("paintable", True))
        ):
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            return
        if self.current_mesh is None:
            return
        ids = patch.cell_data.get("InteractiveOriginalCellId")
        if ids is None:
            return
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return
        excluded_mask = self._interactive_spray_excluded_face_mask
        if (
            excluded_mask is None
            or np.asarray(excluded_mask).shape != (len(self.current_mesh.faces),)
        ):
            return
        ids = ids[
            (ids >= 0)
            & (ids < len(excluded_mask))
        ]
        if not ids.size:
            return
        ids = np.unique(ids[~excluded_mask[ids]])
        if not ids.size:
            return

        timestamp = float(pose["timestamp"])
        nozzle_world = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
        if self._interactive_spray_last_deposition_timestamp is None:
            self._interactive_spray_last_deposition_timestamp = timestamp
            self._interactive_spray_previous_nozzle_world = nozzle_world.copy()
            return
        raw_dt = timestamp - float(self._interactive_spray_last_deposition_timestamp)
        self._interactive_spray_last_deposition_timestamp = timestamp
        previous_nozzle = self._interactive_spray_previous_nozzle_world
        self._interactive_spray_previous_nozzle_world = nozzle_world.copy()
        if previous_nozzle is None:
            return
        if duration_s is None:
            if not np.isfinite(raw_dt) or raw_dt <= 0.0:
                return
            dt = raw_dt
        else:
            dt = float(duration_s)
            if not np.isfinite(dt) or dt <= 0.0:
                return
            # Keep the exact spatial-sample interval used by the replay clock.
        source_factor = self._get_source_mm_factor()
        if source_factor is None:
            source_factor = 1.0
        process = dict(DEFAULT_COATING_PROCESS)
        process.update(self._interactive_coating_process or {})
        try:
            flow = float(process["fluid_flow_ml_min"])
            efficiency = float(process["transfer_efficiency_percent"])
            solids = float(process["volume_solids_percent"])
            coats = int(process["number_of_coats"])
        except (KeyError, TypeError, ValueError):
            return
        if flow <= 0.0 or efficiency <= 0.0 or solids <= 0.0:
            return
        if (
            self._interactive_mesh_vertices is None
            or self._interactive_mesh_faces is None
            or self._interactive_mesh_face_normals is None
            or self._interactive_mesh_face_areas is None
        ):
            return
        areas = self._interactive_mesh_face_areas * float(source_factor) ** 2
        local_faces = self._interactive_mesh_faces[ids]
        vertices = self._interactive_mesh_vertices
        triangles_local = vertices[local_faces]
        centroids_local = np.mean(triangles_local, axis=1)
        transform = self._interactive_spray_transform
        centroids_world = centroids_local @ transform[:3, :3].T + transform[:3, 3]
        triangles_world = (
            triangles_local @ transform[:3, :3].T + transform[:3, 3]
        )
        triangles_world_mm = triangles_world * float(source_factor)
        normals_local = np.asarray(self.current_mesh.face_normals[ids], dtype=np.float64)

        # STEP deposition uses original B-Rep centroids, normals and surface
        # area Jacobians. Triangle vertices remain the quadrature support so
        # the existing, validated cone kernel and per-triangle state layout
        # are preserved. STL continues to use its native triangle geometry.
        from core.step_loader import get_step_brep_context
        brep_context = get_step_brep_context(self.current_mesh)
        if brep_context is not None:
            self._interactive_apply_brep_uv_deposition(
                ids=ids, pose=pose, nozzle_world=nozzle_world,
                source_factor=float(source_factor), transform=transform,
                dt=dt,
                flow=flow, efficiency=efficiency, solids=solids,
                coats=coats, brep_context=brep_context,
            )
            self._interactive_spray_paint_state_dirty = True
            return

        normals_world = normals_local @ transform[:3, :3].T
        normals_world /= np.maximum(np.linalg.norm(normals_world, axis=1)[:, None], 1e-12)
        centroids_world = centroids_local @ transform[:3, :3].T + transform[:3, 3]
        result = calculate_cone_deposition_step(
            surface_points_mm=centroids_world * float(source_factor),
            sample_vertices_mm=triangles_world_mm,
            surface_normals=normals_world,
            sample_area_mm2=areas[ids],
            nozzle_position_mm=nozzle_world * float(source_factor),
            spray_direction=pose["spray_direction_world"],
            cone_angle_deg=self._interactive_spray_cone_angle_deg,
            duration_s=dt,
            fluid_flow_ml_min=flow,
            transfer_efficiency_percent=efficiency,
            volume_solids_percent=solids,
            number_of_coats=coats,
            radial_alpha=float(
                self._interactive_sprayer_profile.get("deposition_beta", 2.0)
            ),
            radial_beta=float(
                self._interactive_sprayer_profile.get("deposition_beta", 2.0)
            ),
            core_deposition_fraction=float(
                self._interactive_sprayer_profile.get(
                    "core_deposition_fraction", 0.88
                )
            ),
            overspray_tail_fraction=float(
                self._interactive_sprayer_profile.get(
                    "overspray_tail_fraction", 0.12
                )
            ),
            overspray_tail_sigma_fraction=float(
                self._interactive_sprayer_profile.get(
                    "overspray_tail_sigma_fraction", 0.35
                )
            ),
        )
        deposited = np.asarray(result.get("deposited_volume_mm3", np.zeros(len(ids))), dtype=np.float64)
        if deposited.shape != (len(ids),):
            return
        if self._interactive_spray_face_thickness_um is None:
            self._interactive_spray_face_thickness_um = np.zeros(len(self.current_mesh.faces), dtype=np.float64)
        thickness_increment_um = (
            deposited / np.maximum(areas[ids], 1e-12) * 1000.0
        )
        self._interactive_spray_face_thickness_um[ids] += thickness_increment_um

        self._interactive_spray_paint_state_dirty = True

    def _interactive_apply_brep_uv_deposition(
        self, *, ids, pose, nozzle_world, source_factor, transform, dt,
        flow, efficiency, solids, coats, brep_context,
    ):
        """Apply sparse triangle-integrated spray physics and bake it to CAD Face UV textures.

        CAD tessellation is used only as a precomputed quadrature/support mesh.
        No OpenCascade Surface evaluation, UV rasterization, or full-face scan
        occurs in the interactive deposition loop.
        """
        from core.uv_coating_texture import (
            DEFAULT_UV_TEXTURE_RESOLUTION,
            accumulate_face_uv_thickness,
            face_uv_layout,
            face_uv_triangles_to_texture_coordinates,
            surface_metric_to_pixel_covariance,
        )

        mesh = self.current_mesh
        face_ids = np.asarray(brep_context["triangle_face_ids"], dtype=np.int64)
        triangle_uvs = np.asarray(brep_context["triangle_uvs"], dtype=np.float64)
        uv_valid = np.asarray(brep_context["triangle_uv_valid"], dtype=bool)
        excluded_mask = np.asarray(
            self._interactive_spray_excluded_face_mask,
            dtype=bool,
        )
        if excluded_mask.shape != (len(mesh.faces),):
            return
        selected = np.unique(np.asarray(ids, dtype=np.int64))
        selected = selected[(selected >= 0) & (selected < len(mesh.faces))]
        # The ray footprint can intersect multiple triangles. Never allow
        # Stage 2 non-paintable triangles into the deposition kernel.
        selected = selected[~excluded_mask[selected]]
        selected = selected[uv_valid[selected]]
        if not selected.size:
            return

        # Build inexpensive, tessellation-derived surface samples once per mesh.
        # The old path evaluated OpenCascade at hundreds/thousands of UV texels
        # during every mouse update; this cache eliminates those calls entirely.
        cache = getattr(self, "_interactive_brep_surface_sample_cache", None)
        cache_key = id(mesh)
        cache_matches = (
            isinstance(cache, dict)
            and cache.get("mesh_id") == cache_key
            and np.array_equal(cache.get("excluded_mask"), excluded_mask)
        )
        if not cache_matches:
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            triangles = np.asarray(mesh.faces, dtype=np.int64)
            triangle_points = vertices[triangles]
            sample_count = len(triangles)
            uv_centers = np.full((sample_count, 2), np.nan, dtype=np.float64)
            metrics = np.full((sample_count, 2, 2), np.nan, dtype=np.float64)
            face_layouts = {}
            from core.uv_coating_texture import rasterize_face_uv_grid
            for face_value in np.unique(face_ids[uv_valid]):
                face_id = int(face_value)
                face_tri_ids = np.flatnonzero((face_ids == face_id) & uv_valid)
                if not len(face_tri_ids):
                    continue
                layout = face_uv_layout(
                    brep_context["face_records"][face_id - 1],
                    triangle_uvs[face_tri_ids],
                )
                paintable_tri_ids = face_tri_ids[~excluded_mask[face_tri_ids]]
                if len(paintable_tri_ids):
                    paintable_uv_mask = rasterize_face_uv_grid(
                        triangle_uvs[paintable_tri_ids],
                        layout["uv_bounds"],
                        resolution=int(DEFAULT_UV_TEXTURE_RESOLUTION),
                        periodic_u=layout["periodic_u"],
                        periodic_v=layout["periodic_v"],
                    )["valid_mask"]
                else:
                    paintable_uv_mask = np.zeros(
                        (int(DEFAULT_UV_TEXTURE_RESOLUTION), int(DEFAULT_UV_TEXTURE_RESOLUTION)),
                        dtype=bool,
                    )
                bounds = np.asarray(layout["uv_bounds"], dtype=np.float64)
                normalized = face_uv_triangles_to_texture_coordinates(
                    triangle_uvs[face_tri_ids],
                    bounds,
                    periodic_u=layout["periodic_u"],
                    periodic_v=layout["periodic_v"],
                )
                unwrapped_uv = (
                    bounds[:, 0][None, None, :]
                    + normalized * (bounds[:, 1] - bounds[:, 0])[None, None, :]
                )
                uv_centers[face_tri_ids] = (
                    bounds[:, 0][None, :]
                    + np.mean(normalized, axis=1)
                    * (bounds[:, 1] - bounds[:, 0])[None, :]
                )
                xyz = triangle_points[face_tri_ids]
                delta_uv = unwrapped_uv[:, 1:, :] - unwrapped_uv[:, :1, :]
                delta_xyz = xyz[:, 1:, :] - xyz[:, :1, :]
                determinants = np.linalg.det(delta_uv)
                nonsingular = np.isfinite(determinants) & (np.abs(determinants) > 1e-12)
                if np.any(nonsingular):
                    try:
                        jacobians = np.linalg.solve(
                            delta_uv[nonsingular], delta_xyz[nonsingular]
                        )
                        metric_batch = jacobians @ np.swapaxes(jacobians, 1, 2)
                        metric_valid = (
                            np.isfinite(metric_batch).all(axis=(1, 2))
                            & (np.linalg.det(metric_batch) > 1e-14)
                        )
                        valid_triangle_ids = face_tri_ids[nonsingular][metric_valid]
                        metrics[valid_triangle_ids] = 0.5 * (
                            metric_batch[metric_valid]
                            + np.swapaxes(metric_batch[metric_valid], 1, 2)
                        )
                    except np.linalg.LinAlgError:
                        pass
                face_layouts[face_id] = {
                    **layout,
                    "resolution": int(DEFAULT_UV_TEXTURE_RESOLUTION),
                    "triangle_count": int(len(face_tri_ids)),
                    "triangle_ids": face_tri_ids,
                    "paintable_uv_mask": paintable_uv_mask,
                }
            cache = {
                "mesh_id": cache_key,
                "excluded_mask": excluded_mask.copy(),
                "points_local": np.mean(triangle_points, axis=1),
                "vertices_local": triangle_points,
                "normals_local": np.asarray(mesh.face_normals, dtype=np.float64).copy(),
                "areas_source": np.asarray(mesh.area_faces, dtype=np.float64).copy(),
                "face_ids": face_ids.copy(),
                "uv_valid": uv_valid.copy(),
                "uv_centers": uv_centers,
                "surface_metrics": metrics,
                "face_layouts": face_layouts,
            }
            self._interactive_brep_surface_sample_cache = cache
            self._interactive_spray_texture_layout.update(face_layouts)

        if not isinstance(self._interactive_spray_surface_field, dict):
            self._interactive_spray_surface_field = {
                "schema": "STEP_BREP_UV_FILM_THICKNESS_FIELD_V4",
                "coordinate_frame": "ORIGINAL_STEP_FACE_UV",
                "field_representation": "SPARSE_TRIANGLE_INTEGRATION_BAKED_TO_FACE_UV",
                "interpolation_method": "PRECOMPUTED_SURFACE_SAMPLE_GAUSSIAN_BAKE",
                "texture_resolution": int(DEFAULT_UV_TEXTURE_RESOLUTION),
                "faces": {},
            }
        fields = self._interactive_spray_surface_field["faces"]

        source_to_mm = float(source_factor)
        rotation = np.asarray(transform[:3, :3], dtype=np.float64)
        translation = np.asarray(transform[:3, 3], dtype=np.float64)
        points_world_mm = (
            cache["points_local"][selected] @ rotation.T + translation
        ) * source_to_mm
        vertices_world_mm = (
            cache["vertices_local"][selected] @ rotation.T + translation
        ) * source_to_mm
        normals_world = cache["normals_local"][selected] @ rotation.T
        normals_world /= np.maximum(
            np.linalg.norm(normals_world, axis=1)[:, None], 1e-12
        )
        areas_mm2 = cache["areas_source"][selected] * source_to_mm ** 2
        valid_area = np.isfinite(areas_mm2) & (areas_mm2 > 1e-12)
        if not np.all(valid_area):
            selected = selected[valid_area]
            points_world_mm = points_world_mm[valid_area]
            vertices_world_mm = vertices_world_mm[valid_area]
            normals_world = normals_world[valid_area]
            areas_mm2 = areas_mm2[valid_area]
        if not len(selected):
            return

        # Expand sparse ray-hit triangles to the complete front-facing cone
        # portion of every CAD Face actually touched by the footprint. This is critical
        # for narrow faces: a handful of preview rays must not create isolated
        # painted dots on otherwise uncoated Face regions.
        hit_face_ids = np.unique(cache["face_ids"][selected])
        candidate_ids = np.flatnonzero(
            np.isin(cache["face_ids"], hit_face_ids)
            & cache["uv_valid"]
            & ~excluded_mask
        )
        if len(candidate_ids):
            candidate_points_mm = (
                cache["points_local"][candidate_ids] @ rotation.T + translation
            ) * source_to_mm
            candidate_normals = cache["normals_local"][candidate_ids] @ rotation.T
            candidate_normals /= np.maximum(
                np.linalg.norm(candidate_normals, axis=1)[:, None], 1e-12
            )
            nozzle_mm = np.asarray(nozzle_world, dtype=np.float64) * source_to_mm
            spray_direction = np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            ).copy()
            spray_direction /= max(float(np.linalg.norm(spray_direction)), 1e-12)
            delta = candidate_points_mm - nozzle_mm[None, :]
            axial = delta @ spray_direction
            radial_squared = np.maximum(
                np.einsum("ij,ij->i", delta, delta) - axial * axial, 0.0
            )
            cone_radius = np.maximum(axial, 0.0) * math.tan(
                math.radians(self._interactive_spray_cone_angle_deg * 0.5)
            )
            facing = candidate_normals @ (-spray_direction)
            inside = (
                (axial > 1e-6)
                & (radial_squared <= (cone_radius * 1.08) ** 2)
                & (facing > 0.02)
            )
            expanded = candidate_ids[inside]
            if len(expanded):
                selected = np.unique(np.concatenate((selected, expanded)))

                # Rebuild every deposition input after expanding the selected
                # triangle set. The previous implementation expanded only
                # "selected" while leaving the point/normal/area arrays at
                # their original ray-hit length. The cone kernel then returned
                # a mismatched result which was discarded, so no paint was
                # accumulated on STEP faces.
                points_world_mm = (
                    cache["points_local"][selected] @ rotation.T + translation
                ) * source_to_mm
                vertices_world_mm = (
                    cache["vertices_local"][selected] @ rotation.T + translation
                ) * source_to_mm
                normals_world = cache["normals_local"][selected] @ rotation.T
                normals_world /= np.maximum(
                    np.linalg.norm(normals_world, axis=1)[:, None], 1e-12
                )
                areas_mm2 = cache["areas_source"][selected] * source_to_mm ** 2
                valid_expanded = (
                    np.isfinite(areas_mm2)
                    & (areas_mm2 > 1e-12)
                    & np.isfinite(points_world_mm).all(axis=1)
                    & np.isfinite(vertices_world_mm).all(axis=(1, 2))
                    & np.isfinite(normals_world).all(axis=1)
                )
                selected = selected[valid_expanded]
                points_world_mm = points_world_mm[valid_expanded]
                vertices_world_mm = vertices_world_mm[valid_expanded]
                normals_world = normals_world[valid_expanded]
                areas_mm2 = areas_mm2[valid_expanded]
                if not len(selected):
                    return

        result = calculate_cone_deposition_step(
            surface_points_mm=points_world_mm,
            sample_vertices_mm=vertices_world_mm,
            surface_normals=normals_world,
            sample_area_mm2=areas_mm2,
            nozzle_position_mm=np.asarray(nozzle_world, dtype=np.float64) * source_to_mm,
            spray_direction=pose["spray_direction_world"],
            cone_angle_deg=self._interactive_spray_cone_angle_deg,
            duration_s=dt,
            fluid_flow_ml_min=flow,
            transfer_efficiency_percent=efficiency,
            volume_solids_percent=solids,
            number_of_coats=coats,
            radial_alpha=float(self._interactive_sprayer_profile.get("deposition_beta", 2.0)),
            radial_beta=float(self._interactive_sprayer_profile.get("deposition_beta", 2.0)),
            core_deposition_fraction=float(self._interactive_sprayer_profile.get("core_deposition_fraction", 0.88)),
            overspray_tail_fraction=float(self._interactive_sprayer_profile.get("overspray_tail_fraction", 0.12)),
            overspray_tail_sigma_fraction=float(self._interactive_sprayer_profile.get("overspray_tail_sigma_fraction", 0.35)),
        )
        deposited = np.asarray(
            result.get("deposited_volume_mm3", np.zeros(len(selected))),
            dtype=np.float64,
        )
        if deposited.shape != (len(selected),):
            return
        thickness_increment = deposited / np.maximum(areas_mm2, 1e-12) * 1000.0
        if self._interactive_spray_face_thickness_um is None:
            self._interactive_spray_face_thickness_um = np.zeros(
                len(mesh.faces), dtype=np.float64
            )
        self._interactive_spray_face_thickness_um[selected] += thickness_increment

        # Bake only the affected samples into their owning original CAD Face.
        for face_value in np.unique(cache["face_ids"][selected]):
            face_id = int(face_value)
            local_mask = cache["face_ids"][selected] == face_id
            triangle_ids = selected[local_mask]
            face_layout = cache["face_layouts"].get(face_id)
            if face_layout is None:
                continue
            face_record = fields.setdefault(face_id, {
                "uv_bounds": [
                    list(map(float, interval))
                    for interval in face_layout["uv_bounds"]
                ],
                "surface_type": face_layout["surface_type"],
                "periodic_u": bool(face_layout["periodic_u"]),
                "periodic_v": bool(face_layout["periodic_v"]),
                "texture_resolution": int(face_layout["resolution"]),
                "interpolation_method": "PRECOMPUTED_SURFACE_SAMPLE_GAUSSIAN_BAKE",
                "thickness_grid_um": np.zeros(
                    (int(face_layout["resolution"]), int(face_layout["resolution"])),
                    dtype=np.float32,
                ),
                "samples_by_triangle": {},
            })
            uv_samples = cache["uv_centers"][triangle_ids]
            increments = thickness_increment[local_mask]
            sample_areas = areas_mm2[local_mask]
            metrics = cache["surface_metrics"][triangle_ids]
            covariances = []
            bounds = np.asarray(face_layout["uv_bounds"], dtype=np.float64)
            sigma_fallback = max(
                1.5,
                min(
                    8.0,
                    0.65 * int(face_layout["resolution"])
                    / math.sqrt(max(float(face_layout["triangle_count"]), 1.0)),
                ),
            )

            # The paint footprint is a property of the spray plume, not of
            # the CAD tessellation density. Using triangle area here creates
            # one small Gaussian spot per triangle (the visible "droplet"
            # artifact). Derive the physical Gaussian width from the local
            # nozzle-to-surface cone radius instead, then map it through the
            # exact local CAD surface metric into anisotropic UV pixels.
            face_points_mm = points_world_mm[local_mask]
            nozzle_mm = np.asarray(nozzle_world, dtype=np.float64) * source_to_mm
            spray_axis = np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            )
            spray_axis /= max(float(np.linalg.norm(spray_axis)), 1e-12)
            axial_mm = np.maximum(
                (face_points_mm - nozzle_mm[None, :]) @ spray_axis, 0.0
            )
            cone_radius_mm = axial_mm * math.tan(
                math.radians(self._interactive_spray_cone_angle_deg * 0.5)
            )
            # A broad, overlapping footprint gives a continuous wet film;
            # the 32 px covariance cap prevents a single sample washing out
            # an entire small CAD Face.
            plume_sigma_mm = np.maximum(0.45, cone_radius_mm * 0.18)
            equivalent_sample_areas = (plume_sigma_mm / 0.60) ** 2

            for metric, effective_area in zip(metrics, equivalent_sample_areas):
                try:
                    if not np.isfinite(metric).all():
                        raise ValueError("Degenerate tessellation UV metric.")
                    covariance = surface_metric_to_pixel_covariance(
                        metric * (source_to_mm ** 2),
                        bounds,
                        int(face_layout["resolution"]),
                        float(effective_area),
                        smoothing_factor=0.60,
                        max_sigma_px=32.0,
                    )
                except ValueError:
                    covariance = np.eye(2, dtype=np.float64) * sigma_fallback ** 2
                covariances.append(covariance)

            accumulate_face_uv_thickness(
                face_record["thickness_grid_um"],
                uv_samples,
                increments,
                bounds,
                sigma_px=sigma_fallback,
                periodic_u=bool(face_layout["periodic_u"]),
                periodic_v=bool(face_layout["periodic_v"]),
                sample_covariance_px=np.asarray(covariances, dtype=np.float64),
            )
            # Gaussian splats may cross a Stage 2 boundary on the same CAD
            # B-Rep Face. Clip the texture back to the exact paintable UV
            # domain so excluded triangles cannot receive visible coating.
            paintable_uv_mask = face_layout.get("paintable_uv_mask")
            if paintable_uv_mask is not None:
                face_record["thickness_grid_um"][~paintable_uv_mask] = 0.0
            face_record["direct_deposition_sample_count"] = int(len(triangle_ids))
            face_record["direct_deposition_volume_mm3"] = float(
                np.sum(deposited[local_mask])
            )
            for triangle_id, uv, increment, area in zip(
                triangle_ids, uv_samples, increments, sample_areas
            ):
                face_record["samples_by_triangle"][int(triangle_id)] = {
                    "triangle_id": int(triangle_id),
                    "uv": np.asarray(uv, dtype=np.float64).tolist(),
                    "thickness_um": float(
                        self._interactive_spray_face_thickness_um[int(triangle_id)]
                    ),
                    "area_mm2": float(area),
                    "patch_id": (
                        int(self.patch_labels[int(triangle_id)])
                        if self.patch_labels is not None
                        and len(self.patch_labels) == len(mesh.faces)
                        else None
                    ),
                    "stage2_status": (
                        int(self.face_status_labels[int(triangle_id)])
                        if self.face_status_labels is not None
                        and len(self.face_status_labels) == len(mesh.faces)
                        else None
                    ),
                }
            self._interactive_spray_dirty_face_ids.add(face_id)

        self._interactive_spray_surface_field["field_representation"] = (
            "SPARSE_TRIANGLE_INTEGRATION_BAKED_TO_FACE_UV"
        )
        self._interactive_spray_surface_field["interpolation_method"] = (
            "PRECOMPUTED_SURFACE_SAMPLE_GAUSSIAN_BAKE"
        )

    @staticmethod
    def _interactive_set_cursor_overlay_depth(actor):
        """Keep interactive sprayer overlays visible through the product mesh.

        The nozzle and spray cone are cursor guides, not product geometry. When
        the nozzle is inserted into a real mesh opening, normal depth testing
        lets the front wall hide these guides even though they are still being
        rendered. Disable depth testing/writes for these overlay actors only.
        """
        if actor is None:
            return actor
        try:
            prop = actor.GetProperty()
            if hasattr(prop, "SetDepthTest"):
                prop.SetDepthTest(False)
            if hasattr(prop, "SetDepthWrite"):
                prop.SetDepthWrite(False)
        except Exception:
            pass
        return actor

    def _interactive_build_gun_visual(self, nozzle, spray_direction, render=True, collision=False):
        """Build a lightweight sprayer envelope from the active profile."""
        profile = self._interactive_sprayer_profile or {}
        mm_factor = self._get_source_mm_factor() or 1.0

        def positive(key, default):
            try:
                value = float(profile.get(key, default))
            except (TypeError, ValueError):
                value = float(default)
            return max(value, 0.0)

        body_length = positive("gun_body_length_mm", 220.0) / mm_factor
        body_diameter = positive("gun_body_diameter_mm", 45.0) / mm_factor
        nozzle_length = positive("nozzle_length_mm", 25.0) / mm_factor

        nozzle_diameter = max(
            positive("nozzle_orifice_mm", 1.4) * 2.0 / mm_factor,
            body_diameter * 0.18,
        )

        axis = -np.asarray(spray_direction, dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        body_center = nozzle + axis * (nozzle_length + 0.5 * body_length)
        nozzle_center = nozzle + axis * (0.5 * nozzle_length)

        parts = []
        if nozzle_length > 1e-6:
            parts.append(
                pv.Cylinder(
                    center=nozzle_center,
                    direction=axis,
                    height=nozzle_length,
                    radius=max(nozzle_diameter * 0.5, 0.2),
                    resolution=16,
                )
            )
        if body_length > 1e-6 and body_diameter > 1e-6:
            parts.append(
                pv.Cylinder(
                    center=body_center,
                    direction=axis,
                    height=body_length,
                    radius=max(body_diameter * 0.5, 0.5),
                    resolution=24,
                )
            )
        if not parts:
            return [], pv.PolyData()

        gun_polydata = pv.merge(parts, merge_points=True)
        actors = []
        if render and not getattr(self, "_interactive_hole_circle_mode", False):
            for part in parts:
                actor = self.plotter.add_mesh(
                    part,
                    color="#FF3030" if collision else "#B9C4CC",
                    # Keep the sprayer envelope visible but translucent while
                    # selecting route control points so it cannot hide the picked
                    # product surface. This changes rendering only; the full
                    # gun geometry is still used by the existing collision checks.
                    opacity=(
                        0.12
                        if getattr(self, "_interactive_route_generation_only", False)
                        else 0.88
                    ),
                    smooth_shading=True,
                    lighting=True,
                    pickable=False,
                )
                self._interactive_set_cursor_overlay_depth(actor)
                actors.append(actor)
        return actors, gun_polydata

    @staticmethod
    def _interactive_matrix4x4(matrix):
        values = np.asarray(matrix, dtype=np.float64)
        vtk_matrix = vtkMatrix4x4()
        for row in range(4):
            for col in range(4):
                vtk_matrix.SetElement(row, col, float(values[row, col]))
        return vtk_matrix

    def _interactive_check_gun_collision(self, gun_polydata):
        """Check the configured sprayer envelope against the product surface."""
        if gun_polydata is None or gun_polydata.n_cells == 0:
            return False
        if self._interactive_spray_surface is None:
            return False
        try:
            profile = self._interactive_sprayer_profile or {}
            try:
                clearance_mm = max(
                    float(profile.get("gun_collision_clearance_mm", 2.0)),
                    0.0,
                )
            except (TypeError, ValueError):
                clearance_mm = 2.0
            clearance_source_units = clearance_mm / max(
                float(self._get_source_mm_factor() or 1.0), 1e-12
            )

            # Reuse VTK's product OBB tree, but submit the current gun
            # geometry and perform the full collision query at every pose.
            surface = self._interactive_spray_surface
            transform = self._interactive_spray_transform
            tolerance = max(clearance_source_units, 1e-4)
            context = (id(surface), surface.GetMTime(), transform.tobytes(), tolerance)
            collision = getattr(self, "_interactive_spray_collision_filter", None)
            if (collision is None or context != getattr(
                    self, "_interactive_spray_collision_context", None)):
                collision = vtkCollisionDetectionFilter()
                collision.SetInputData(0, surface)
                collision.SetMatrix(0, self._interactive_matrix4x4(transform))
                collision.SetMatrix(1, self._interactive_matrix4x4(np.eye(4)))
                collision.SetCollisionModeToFirstContact()
                collision.SetBoxTolerance(tolerance)
                collision.SetCellTolerance(tolerance)
            collision.SetInputData(1, gun_polydata)
            collision.Update()
            self._interactive_spray_collision_context = context
            self._interactive_spray_collision_filter = collision
            return bool(collision.GetNumberOfContacts() > 0)
        except Exception as exc:
            # Fail safe: if the collision query itself is unavailable, do not
            # allow the interactive spray to paint.
            print(
                "[SPRAYER COLLISION WARNING] "
                f"{type(exc).__name__}: {exc}"
            )
            self._interactive_spray_collision_filter = None
            self._interactive_spray_collision_context = None
            return True

    def _interactive_hole_spray_plume_touches_wall(
        self, nozzle_world, spray_direction_world, inverse_transform=None
    ):
        """Return True when the spray cone intersects a bore sidewall."""
        surface = self._interactive_spray_surface
        locator = self._interactive_spray_locator
        if surface is None or locator is None or surface.n_cells == 0:
            return True
        try:
            mm_factor = max(float(self._get_source_mm_factor() or 1.0), 1e-12)
            try:
                plume_length_mm = float(self.working_distance_spin.value())
            except (AttributeError, TypeError, ValueError):
                plume_length_mm = float(self._interactive_spray_standoff) * mm_factor
            plume_length = max(plume_length_mm / mm_factor, 1e-6)
            half_angle = math.radians(
                max(float(self._interactive_spray_cone_angle_deg), 1.0) * 0.5
            )
            inverse = (
                np.linalg.inv(self._interactive_spray_transform)
                if inverse_transform is None else inverse_transform
            )
            nozzle_local = (
                inverse @ np.append(np.asarray(nozzle_world, dtype=np.float64), 1.0)
            )[:3]
            axis_local = (
                inverse[:3, :3] @ np.asarray(spray_direction_world, dtype=np.float64)
            )
            axis_length = float(np.linalg.norm(axis_local))
            if not np.isfinite(axis_length) or axis_length <= 1e-12:
                return True
            axis_local /= axis_length
            reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(reference, axis_local))) > 0.9:
                reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            tangent_u = np.cross(axis_local, reference)
            tangent_u /= max(float(np.linalg.norm(tangent_u)), 1e-12)
            tangent_v = np.cross(axis_local, tangent_u)
            tangent_v /= max(float(np.linalg.norm(tangent_v)), 1e-12)

            # Test the complete cone cross-section at several radial fractions.
            # Axial end faces remain valid targets; transverse bore walls do not.
            for radial_fraction in (0.35, 0.70, 1.0):
                theta = half_angle * radial_fraction
                for ray_index in range(24):
                    phi = 2.0 * math.pi * ray_index / 24.0
                    radial = math.cos(phi) * tangent_u + math.sin(phi) * tangent_v
                    ray = math.cos(theta) * axis_local + math.sin(theta) * radial
                    endpoint = nozzle_local + ray * plume_length
                    intersections = vtkPoints()
                    intersected_cells = vtkIdList()
                    hit = locator.IntersectWithLine(
                        nozzle_local.tolist(), endpoint.tolist(),
                        intersections, intersected_cells,
                    )
                    if not hit or intersected_cells.GetNumberOfIds() == 0:
                        continue
                    nearest_index = min(
                        range(intersected_cells.GetNumberOfIds()),
                        key=lambda index: float(np.linalg.norm(
                            np.asarray(intersections.GetPoint(index), dtype=np.float64)
                            - nozzle_local
                        )),
                    )
                    hit_point = np.asarray(
                        intersections.GetPoint(nearest_index), dtype=np.float64
                    )
                    if float(np.linalg.norm(hit_point - nozzle_local)) > plume_length + 1e-8:
                        continue
                    cell_id = int(intersected_cells.GetId(nearest_index))
                    cell = surface.GetCell(cell_id)
                    if cell is None or cell.GetNumberOfPoints() < 3:
                        return True
                    vertices = np.asarray([
                        cell.GetPoints().GetPoint(index) for index in range(3)
                    ], dtype=np.float64)
                    normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
                    normal_length = float(np.linalg.norm(normal))
                    if normal_length <= 1e-12:
                        return True
                    normal /= normal_length
                    if abs(float(np.dot(normal, axis_local))) < 0.65:
                        return True
            return False
        except Exception as exc:
            print(
                "[HOLE SPRAY COLLISION WARNING] "
                f"{type(exc).__name__}: {exc}"
            )
            return True

    def _interactive_spray_footprint_touches_excluded_face(
        self, nozzle_world, spray_direction_world, inverse_transform=None
    ):
        """Return True when any sampled cone ray lands on an excluded face."""
        if (
            self.current_mesh is None
            or self._interactive_spray_excluded_face_mask is None
            or self._interactive_spray_surface is None
            or self._interactive_spray_locator is None
        ):
            return False

        inverse = (
            np.linalg.inv(self._interactive_spray_transform)
            if inverse_transform is None else inverse_transform
        )
        nozzle_local = (
            inverse @ np.append(
                np.asarray(nozzle_world, dtype=np.float64), 1.0
            )
        )[:3]
        direction_local = (
            inverse[:3, :3]
            @ np.asarray(spray_direction_world, dtype=np.float64)
        )
        direction_length = float(np.linalg.norm(direction_local))
        if not np.isfinite(direction_length) or direction_length <= 1e-12:
            return True
        direction_local /= direction_length

        # No excluded triangle can be hit when the mask is entirely clear.
        if not np.any(self._interactive_spray_excluded_face_mask):
            return False
        footprints = _build_spray_footprint_overlay(
            self.current_mesh,
            nozzle_local.reshape(1, 3),
            direction_local.reshape(1, 3),
            self._interactive_spray_paint_footprint_angle_deg,
            rays_per_ring=16,
            radial_rings=(0.25, 0.50, 0.75, 1.0),
            surface=self._interactive_spray_surface,
            locator=self._interactive_spray_locator,
        )
        if not footprints or footprints[0][0].n_cells == 0:
            return False

        ids = footprints[0][0].cell_data.get("InteractiveOriginalCellId")
        if ids is None:
            return False
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        excluded = np.asarray(
            self._interactive_spray_excluded_face_mask, dtype=bool
        )
        ids = ids[(ids >= 0) & (ids < len(excluded))]
        return bool(ids.size and np.any(excluded[ids]))

    def _interactive_add_distribution_tail_visual(self, pose):
        """Draw one nominal cone plus a faint, distance-decaying overspray tail."""
        if self._interactive_spray_surface is None or self._interactive_spray_locator is None:
            return

        nozzle_world = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
        direction_world = np.asarray(pose["spray_direction_world"], dtype=np.float64)
        direction_world /= max(float(np.linalg.norm(direction_world)), 1e-12)

        inverse = np.linalg.inv(self._interactive_spray_transform)
        nozzle_local = (inverse @ np.append(nozzle_world, 1.0))[:3]
        direction_local = inverse[:3, :3] @ direction_world
        direction_local /= max(float(np.linalg.norm(direction_local)), 1e-12)

        half_angle = math.radians(self._interactive_spray_cone_angle_deg) * 0.5
        nominal_standoff = float(self._interactive_spray_standoff)
        nominal_radius = nominal_standoff * math.tan(half_angle)

        try:
            sigma_fraction = max(
                float(self._interactive_sprayer_profile.get(
                    "overspray_tail_sigma_fraction", 0.35
                )),
                0.05,
            )
        except (TypeError, ValueError):
            sigma_fraction = 0.35

        # Three-sigma is the visual cutoff for the weak infinite-range tail.
        tail_sigma_mm = max(nominal_radius * sigma_fraction, 1e-6)
        tail_extension = max(3.0 * tail_sigma_mm, nominal_standoff * 0.25)
        maximum_axial_distance = nominal_standoff + tail_extension

        # Render the atomized plume as a deterministic volumetric point cloud,
        # not only as a handful of thin cone-generator lines. The low-cost
        # golden-angle distribution avoids per-frame random-number generation
        # and makes the spray visibly occupy the nozzle-to-surface volume.
        reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference, direction_world))) > 0.92:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        plume_u = np.cross(direction_world, reference)
        plume_u /= max(float(np.linalg.norm(plume_u)), 1e-12)
        plume_v = np.cross(direction_world, plume_u)
        plume_v /= max(float(np.linalg.norm(plume_v)), 1e-12)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        axial_layers = np.linspace(0.12, 1.0, 4)
        particles_per_layer = 8
        particle_groups = [[], [], []]
        for layer_index, axial_fraction in enumerate(axial_layers):
            axial_distance = nominal_standoff * float(axial_fraction)
            cone_radius = axial_distance * math.tan(half_angle)
            tail_radius = tail_sigma_mm * min(
                max((axial_distance - nominal_standoff) / max(tail_extension, 1e-9), 0.0),
                1.0,
            )
            for particle_index in range(particles_per_layer):
                radial_fraction = math.sqrt(
                    (particle_index + 0.5) / particles_per_layer
                )
                phi = particle_index * golden_angle + layer_index * 0.37
                radial = (
                    math.cos(phi) * plume_u + math.sin(phi) * plume_v
                )
                radius = cone_radius * radial_fraction + tail_radius * radial_fraction
                point = nozzle_world + (
                    direction_world * axial_distance + radial * radius
                )
                group_index = min(2, int(3 * axial_fraction))
                particle_groups[group_index].append(point)
        for group, opacity, point_size in zip(
            particle_groups, (0.15, 0.095, 0.055), (4.0, 3.5, 3.0)
        ):
            if not group:
                continue
            cloud = pv.PolyData(np.asarray(group, dtype=np.float64))
            cloud_actor = self.plotter.add_mesh(
                cloud,
                color="#FFE8B8",
                opacity=opacity,
                point_size=point_size,
                render_points_as_spheres=True,
                lighting=False,
                pickable=False,
            )
            self._interactive_spray_live_actors.append(cloud_actor)

        reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference, direction_local))) > 0.9:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        basis_u = np.cross(direction_local, reference)
        basis_u /= max(float(np.linalg.norm(basis_u)), 1e-12)
        basis_v = np.cross(direction_local, basis_u)
        basis_v /= max(float(np.linalg.norm(basis_v)), 1e-12)

        core_hit_segments = []
        segments_by_band = [[], [], []]
        ray_count = 8
        radial_fractions = (0.50, 1.0)
        band_boundaries = (
            nominal_standoff,
            nominal_standoff + tail_extension / 3.0,
            nominal_standoff + 2.0 * tail_extension / 3.0,
            maximum_axial_distance,
        )

        for radial_fraction in radial_fractions:
            theta = half_angle * radial_fraction
            for ray_index in range(ray_count):
                phi = 2.0 * math.pi * ray_index / ray_count
                radial = math.cos(phi) * basis_u + math.sin(phi) * basis_v
                ray_local = (
                    math.cos(theta) * direction_local
                    + math.sin(theta) * radial
                )
                ray_local /= max(float(np.linalg.norm(ray_local)), 1e-12)

                ray_max_length = maximum_axial_distance / max(
                    abs(float(np.dot(ray_local, direction_local))), 0.25
                )
                endpoint_local = nozzle_local + ray_local * ray_max_length
                intersections = vtkPoints()
                intersected_cells = vtkIdList()
                hit = self._interactive_spray_locator.IntersectWithLine(
                    nozzle_local.tolist(),
                    endpoint_local.tolist(),
                    intersections,
                    intersected_cells,
                )

                end_local = endpoint_local
                hit_distance = None
                if hit and intersections.GetNumberOfPoints() > 0:
                    nearest_distance = float("inf")
                    nearest_point = None
                    for hit_index in range(intersections.GetNumberOfPoints()):
                        point = np.asarray(
                            intersections.GetPoint(hit_index),
                            dtype=np.float64,
                        )
                        distance = float(np.linalg.norm(point - nozzle_local))
                        if distance < nearest_distance:
                            nearest_distance = distance
                            nearest_point = point
                    if nearest_point is not None:
                        end_local = nearest_point
                        hit_distance = nearest_distance

                end_distance = float(np.linalg.norm(end_local - nozzle_local))
                if hit_distance is not None and hit_distance <= nominal_standoff:
                    start_point_world = (
                        self._interactive_spray_transform
                        @ np.append(nozzle_local, 1.0)
                    )[:3]
                    end_point_world = (
                        self._interactive_spray_transform
                        @ np.append(end_local, 1.0)
                    )[:3]
                    core_hit_segments.append(
                        (start_point_world, end_point_world)
                    )
                if end_distance <= 1e-6:
                    continue

                for band_index in range(3):
                    band_start = band_boundaries[band_index]
                    band_end = band_boundaries[band_index + 1]
                    start_fraction = min(
                        max(band_start / max(end_distance, 1e-9), 0.0),
                        1.0,
                    )
                    end_fraction = min(
                        max(band_end / max(end_distance, 1e-9), 0.0),
                        1.0,
                    )
                    if end_fraction <= start_fraction + 1e-6:
                        continue

                    start_point_local = nozzle_local + (
                        end_local - nozzle_local
                    ) * start_fraction
                    end_point_local = nozzle_local + (
                        end_local - nozzle_local
                    ) * end_fraction
                    start_point_world = (
                        self._interactive_spray_transform
                        @ np.append(start_point_local, 1.0)
                    )[:3]
                    end_point_world = (
                        self._interactive_spray_transform
                        @ np.append(end_point_local, 1.0)
                    )[:3]
                    segments_by_band[band_index].append(
                        (start_point_world, end_point_world)
                    )

        if core_hit_segments:
            core_polydata = self._build_line_polydata(core_hit_segments)
            if core_polydata is not None:
                actor = self.plotter.add_mesh(
                    core_polydata,
                    color="#FFE8A6",
                    opacity=0.10,
                    line_width=1.0,
                    lighting=False,
                    pickable=False,
                )
                self._interactive_spray_live_actors.append(actor)

        opacities = (0.075, 0.045, 0.020)
        for band_segments, opacity in zip(segments_by_band, opacities):
            if not band_segments:
                continue
            polydata = self._build_line_polydata(band_segments)
            if polydata is None:
                continue
            actor = self.plotter.add_mesh(
                polydata,
                color="#FFD180",
                opacity=float(opacity),
                line_width=1.0,
                lighting=False,
                pickable=False,
            )
            self._interactive_spray_live_actors.append(actor)

    @staticmethod
    def _interactive_spray_cone_color(pose):
        """Return green/yellow/red from spray-axis error against the surface normal."""
        direction = np.asarray(
            pose.get("spray_direction_world"), dtype=np.float64
        )
        normal = np.asarray(
            pose.get("surface_normal_world"), dtype=np.float64
        )
        if direction.shape != (3,) or normal.shape != (3,):
            return "#FFD740"
        direction_length = float(np.linalg.norm(direction))
        normal_length = float(np.linalg.norm(normal))
        if (
            not np.isfinite(direction_length)
            or not np.isfinite(normal_length)
            or direction_length <= 1e-12
            or normal_length <= 1e-12
        ):
            return "#FFD740"

        # The spray vector points toward the surface, opposite to its
        # outward normal. Zero angular error therefore means perpendicular.
        alignment = float(np.clip(
            np.dot(
                -direction / direction_length,
                normal / normal_length,
            ),
            -1.0,
            1.0,
        ))
        error_deg = math.degrees(math.acos(alignment))
        if error_deg <= 5.0:
            return "#00E676"  # green: perpendicular (within 5 degrees)
        if error_deg <= 15.0:
            return "#FFD740"  # yellow: moderate angular deviation
        return "#FF3B30"      # red: large angular deviation

    @staticmethod
    def _interactive_surface_incidence_angle(pose):
        """Signed angle to a physical picked surface plane, in degrees."""
        if (not pose or not pose.get("paintable", True)
                or pose.get("_hole_route") or pose.get("reference_surface")):
            return None
        direction = np.asarray(pose.get("spray_direction_world"), dtype=np.float64)
        normal = np.asarray(pose.get("surface_normal_world"), dtype=np.float64)
        if direction.shape != (3,) or normal.shape != (3,):
            return None
        direction_length = float(np.linalg.norm(direction))
        normal_length = float(np.linalg.norm(normal))
        if (not np.isfinite(direction_length) or not np.isfinite(normal_length)
                or direction_length <= 1e-12 or normal_length <= 1e-12):
            return None
        # -direction aligns with the outward surface normal at perpendicular
        # incidence. asin expresses this as 90°, not 0° normal deviation.
        alignment = float(np.clip(
            np.dot(-direction / direction_length, normal / normal_length),
            -1.0, 1.0,
        ))
        return math.degrees(math.asin(alignment))

    def _interactive_hide_cursor_angle(self):
        indicator = getattr(self, "_interactive_cursor_angle_label", None)
        if indicator is not None:
            indicator.hide()

    def _interactive_show_cursor_angle(self, angle_deg, color):
        """A single mouse-transparent Qt overlay, not a new VTK actor per sample."""
        if (not getattr(self, "_interactive_spray_active", False)
                or getattr(self, "_interactive_spray_mode", None) != "spray"):
            self._interactive_hide_cursor_angle()
            return
        viewport = self.plotter.interactor
        position = viewport.mapFromGlobal(QCursor.pos())
        if not viewport.isVisible() or not viewport.rect().contains(position):
            self._interactive_hide_cursor_angle()
            return
        indicator = getattr(self, "_interactive_cursor_angle_label", None)
        if indicator is None:
            indicator = QLabel(viewport)
            indicator.setObjectName("CursorSurfaceAngle")
            indicator.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            indicator.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._interactive_cursor_angle_label = indicator
        text = f"{angle_deg:.1f}°"
        resized = False
        if getattr(self, "_interactive_cursor_angle_color", None) != color:
            indicator.setStyleSheet(
                "QLabel#CursorSurfaceAngle {"
                f"color: {color}; background-color: rgba(12, 24, 34, 225); "
                "font-size: 12px; font-weight: 700; padding: 3px 6px; "
                "border: 1px solid #46616D; border-radius: 4px;}"
            )
            self._interactive_cursor_angle_color = color
            resized = True
        if indicator.text() != text:
            indicator.setText(text)
            resized = True
        if resized:
            indicator.adjustSize()
        # Follow the mouse in Qt logical pixels; flip at viewport edges.
        x, y = position.x() + 15, position.y() + 18
        if x + indicator.width() > viewport.width():
            x = position.x() - indicator.width() - 12
        if y + indicator.height() > viewport.height():
            y = position.y() - indicator.height() - 12
        x = max(0, min(x, viewport.width() - indicator.width()))
        y = max(0, min(y, viewport.height() - indicator.height()))
        if indicator.x() != x or indicator.y() != y:
            indicator.move(x, y)
        if not indicator.isVisible():
            indicator.show()
            indicator.raise_()

    def _interactive_update_surface_angle_indicator(self, pose):
        """Show the current incidence angle without steering or validating the nozzle."""
        label = getattr(self, "spray_perpendicular_status", None)
        # Hole placement uses a virtual insertion plane, not the actual bore
        # wall. Do not present a synthetic 90° as measured surface incidence.
        angle_deg = (None if getattr(self, "_interactive_hole_circle_mode", False)
                     else self._interactive_surface_incidence_angle(pose))
        if angle_deg is None:
            self._interactive_hide_cursor_angle()
            if label is not None:
                if label.text() != "SURFACE ANGLE: --":
                    label.setText("SURFACE ANGLE: --")
                    label.setStyleSheet("color: #9AAAB5; font-size: 9px; padding-left: 6px;")
            return
        if angle_deg >= 85.0:
            state, color = "PERPENDICULAR", "#65D68A"
        elif angle_deg >= 75.0:
            state, color = "SLIGHT ANGLE", "#E7C66A"
        else:
            state, color = "OFF-ANGLE", "#FF8A75"
        if label is not None:
            text = f"SURFACE ANGLE: {angle_deg:.1f}° | {state}"
            if label.text() != text:
                label.setText(text)
                label.setStyleSheet(
                    f"color: {color}; font-size: 9px; padding-left: 6px; font-weight: 700;"
                )
        self._interactive_show_cursor_angle(angle_deg, color)

    def _interactive_update_cursor(self, pose, force_record=False):
        # Record and deposit from every valid mouse sample. Only the expensive
        # 3D cursor visualization is throttled; applying the old 30 Hz limit to
        # this entire method silently discarded intermediate spray positions.
        self._interactive_update_surface_angle_indicator(pose)
        self._interactive_spray_latest_pose = pose
        nozzle = pose["nozzle_point_world"]
        direction = pose["spray_direction_world"]

        route_only = bool(
            getattr(self, "_interactive_route_generation_only", False)
        )
        hole_route = bool(
            getattr(self, "_interactive_hole_circle_mode", False)
            or pose.get("_hole_route", False)
        )
        # An excluded center hit is already a definitive spray block. Do
        # not run the expensive VTK collision filter or footprint ray casting
        # for that sample: doing both synchronously on every mouse-move event
        # made the cursor appear to freeze while crossing keep-out regions.
        surface_excluded = not bool(pose.get("paintable", True))
        hole_plume_collision = bool(
            hole_route and self._interactive_hole_spray_plume_touches_wall(
                nozzle, direction
            )
        )
        surface_excluded = surface_excluded or hole_plume_collision
        gun_actors, gun_polydata = self._interactive_build_gun_visual(
            nozzle, direction, render=not hole_route
        )
        self._interactive_spray_gun_actors = gun_actors
        gun_collision = False
        if (self._interactive_spray_recording or getattr(self, "_interactive_hole_circle_mode", False)) and not surface_excluded:
            gun_collision = self._interactive_check_gun_collision(gun_polydata)
        collision = bool(gun_collision or hole_plume_collision)
        self._interactive_spray_gun_collision = collision
        if collision:
            for actor in gun_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            gun_actors, _ = self._interactive_build_gun_visual(
                nozzle, direction, render=not hole_route, collision=True
            )
            self._interactive_spray_gun_actors = gun_actors
        self._interactive_spray_surface_excluded = surface_excluded
        spray_blocked = collision or surface_excluded
        if spray_blocked:
            # A blocked interval breaks both deposition continuity and the
            # fixed-distance sampler. Never interpolate a route across it.
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            self._interactive_spray_sampling_previous_pose = None
            self._interactive_spray_sampling_distance_accumulator = 0.0
    
        local_pose = self._interactive_pose_to_product_frame(pose)
        footprints = []
        if not surface_excluded and not hole_route:
            footprints = _build_spray_footprint_overlay(
                self.current_mesh,
                local_pose["nozzle_point"].reshape(1, 3),
                local_pose["spray_direction"].reshape(1, 3),
                self._interactive_spray_paint_footprint_angle_deg,
                rays_per_ring=16,
                radial_rings=(0.25, 0.50, 0.75, 1.0),
                surface=self._interactive_spray_surface,
                locator=self._interactive_spray_locator,
            )

        # Block the complete spray footprint when even one cone ray touches an
        # explicitly excluded source face. The picked center point alone is
        # not sufficient: the cone rim can overlap a neighboring keep-out face.
        footprint_excluded = False
        if not hole_route and footprints and footprints[0][0].n_cells:
            footprint_ids = footprints[0][0].cell_data.get(
                "InteractiveOriginalCellId"
            )
            excluded_mask = self._interactive_spray_excluded_face_mask
            if footprint_ids is not None and excluded_mask is not None:
                footprint_ids = np.asarray(
                    footprint_ids, dtype=np.int64
                ).reshape(-1)
                excluded_mask = np.asarray(excluded_mask, dtype=bool)
                valid_ids = footprint_ids[
                    (footprint_ids >= 0) & (footprint_ids < len(excluded_mask))
                ]
                footprint_excluded = bool(
                    valid_ids.size and np.any(excluded_mask[valid_ids])
                )
        if footprint_excluded:
            surface_excluded = True
            self._interactive_spray_surface_excluded = True
            spray_blocked = True
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            self._interactive_spray_sampling_previous_pose = None
            self._interactive_spray_sampling_distance_accumulator = 0.0

        # Route-generation mode stores raw mouse control poses for FINISH.
        # Insert a stroke break instead of a point whenever the cone footprint
        # overlaps an excluded face, so the smoothed route cannot bridge it.
        if route_only and (
            self._interactive_spray_recording or force_record
        ):
            raw_poses = self._interactive_spray_stroke_input_poses
            if surface_excluded or (hole_route and collision):
                if not raw_poses or not raw_poses[-1].get("_stroke_break", False):
                    raw_poses.append({"_stroke_break": True})
            else:
                raw_poses.append(self._interactive_copy_input_pose(pose))

            now = time.monotonic()
            previous = getattr(
                self, "_interactive_spray_last_expensive_preview_time", 0.0
            )
            if previous > 0.0 and now - previous < (1.0 / 30.0):
                # These actors are not yet in the live actor list.
                for actor in gun_actors:
                    try:
                        self.plotter.remove_actor(actor, render=False)
                    except Exception:
                        pass
                self._interactive_spray_gun_actors = []
                return
            self._interactive_spray_last_expensive_preview_time = now

        recorded_samples = []
        if footprints and footprints[0][0].n_cells:
            patch, boundary = footprints[0]
            patch.points = (
                np.asarray(patch.points) @ self._interactive_spray_transform[:3, :3].T
                + self._interactive_spray_transform[:3, 3]
            )
            # Generate and coat every fixed-distance sample. The cursor event
            # rate is deliberately not used as the trajectory spacing.
            if self._interactive_spray_recording and not spray_blocked:
                if not route_only:
                    recorded_samples = self._interactive_append_record(
                        pose, local_pose, force=bool(force_record)
                    )
                    for sample_pose, sample_local in recorded_samples:
                        sample_footprints = _build_spray_footprint_overlay(
                            self.current_mesh,
                            sample_local["nozzle_point"].reshape(1, 3),
                            sample_local["spray_direction"].reshape(1, 3),
                            self._interactive_spray_paint_footprint_angle_deg,
                            rays_per_ring=8,
                            radial_rings=(0.40, 0.75, 1.0),
                            surface=self._interactive_spray_surface,
                            locator=self._interactive_spray_locator,
                        )
                        if not sample_footprints or not sample_footprints[0][0].n_cells:
                            self._interactive_spray_last_deposition_timestamp = None
                            self._interactive_spray_previous_nozzle_world = None
                            continue

                        sample_patch = sample_footprints[0][0]
                        sample_patch.points = (
                            np.asarray(sample_patch.points)
                            @ self._interactive_spray_transform[:3, :3].T
                            + self._interactive_spray_transform[:3, 3]
                        )
                        sample_gun_actors, sample_gun_polydata = self._interactive_build_gun_visual(
                            sample_pose["nozzle_point_world"],
                            sample_pose["spray_direction_world"],
                        )
                        self._interactive_spray_gun_collision = (
                            self._interactive_check_gun_collision(sample_gun_polydata)
                        )
                        self._interactive_spray_surface_excluded = not bool(
                            sample_pose.get("paintable", True)
                        )
                        self._interactive_apply_paint_deposition(
                            sample_patch, sample_pose
                        )
                        for sample_actor in sample_gun_actors:
                            try:
                                self.plotter.remove_actor(sample_actor, render=False)
                            except Exception:
                                pass
            recorded_new_pose = bool(recorded_samples)
        else:
            recorded_new_pose = False
            if self._interactive_spray_recording:
                # A missing footprint is a real discontinuity; do not bridge
                # the invalid area with a later interpolated spray segment.
                self._interactive_spray_sampling_previous_pose = None
                self._interactive_spray_sampling_distance_accumulator = 0.0
                self._interactive_spray_last_deposition_timestamp = None
                self._interactive_spray_previous_nozzle_world = None

        # Keep full-rate trajectory/deposition sampling above, but cap only
        # actor rebuilding and rendering to 30 Hz for interactive responsiveness.
        now = time.monotonic()
        previous = getattr(
            self, "_interactive_spray_last_cursor_update_time", None
        )
        if previous is not None and now - previous < (1.0 / 30.0):
            # These actors are not yet in the live actor list.
            for actor in gun_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            self._interactive_spray_gun_actors = []
            return
        self._interactive_spray_last_cursor_update_time = now
        self._interactive_remove_live_actors()
        self._interactive_spray_live_actors.extend(gun_actors)
        if getattr(self, "_interactive_route_generation_only", False) and self._interactive_spray_recording:
            self._interactive_refresh_stroke_preview()
        if recorded_new_pose:
            if not getattr(self, "_interactive_route_generation_only", False):
                self._interactive_refresh_paint_visual(render=False)
            # Show the exact recorded trajectory during the stroke. The route
            # renderer already draws the green path and the yellow arrows that
            # follow each sample's actual spray direction. Refreshing only at
            # the existing 30 Hz visual cadence keeps the cursor responsive
            # without dropping any trajectory samples.
            self._interactive_spray_live_route_refresh_at = now
            self._refresh_interactive_recorded_path_actor()

        if footprints and footprints[0][0].n_cells:
            boundary = footprints[0][1]
            if boundary.n_cells:
                boundary.points = (
                    np.asarray(boundary.points) @ self._interactive_spray_transform[:3, :3].T
                    + self._interactive_spray_transform[:3, 3]
                )
                actor = self.plotter.add_mesh(
                    boundary, color="#FF9F1C", line_width=2.0,
                    lighting=False, pickable=False,
                )
                self._interactive_set_cursor_overlay_depth(actor)
                self._interactive_spray_live_actors.append(actor)

        nozzle = pose["nozzle_point_world"]
        hit = pose["surface_point_world"]
        direction = pose["spray_direction_world"]

        # Keep exactly one nominal cone. Construct its topology explicitly:
        # point 0 is the nozzle apex; the circular rim is downstream toward
        # the product. This avoids vtk/PyVista cone-axis sign ambiguity.
        half_angle = math.radians(self._interactive_spray_cone_angle_deg) * 0.5
        nominal_radius = self._interactive_spray_standoff * math.tan(half_angle)
        spray_axis = np.asarray(direction, dtype=np.float64)
        spray_axis /= max(float(np.linalg.norm(spray_axis)), 1e-12)
        reference_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference_axis, spray_axis))) > 0.92:
            reference_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        radial_u = np.cross(spray_axis, reference_axis)
        radial_u /= max(float(np.linalg.norm(radial_u)), 1e-12)
        radial_v = np.cross(spray_axis, radial_u)
        radial_v /= max(float(np.linalg.norm(radial_v)), 1e-12)
        ring_angles = np.linspace(0.0, 2.0 * math.pi, 49)[:-1]
        base_center = nozzle + spray_axis * self._interactive_spray_standoff
        rim = (
            base_center[None, :]
            + nominal_radius
            * (
                np.cos(ring_angles)[:, None] * radial_u[None, :]
                + np.sin(ring_angles)[:, None] * radial_v[None, :]
            )
        )
        cone_points = np.vstack((nozzle, rim))
        cone_faces = []
        for i in range(len(rim)):
            j = (i + 1) % len(rim)
            cone_faces.extend((3, 0, i + 1, j + 1))
        cone = pv.PolyData(
            cone_points,
            faces=np.asarray(cone_faces, dtype=np.int64),
        )
        cone_color = self._interactive_spray_cone_color(pose)
        actor = self.plotter.add_mesh(
            cone,
            color=cone_color,
            opacity=0.24,
            style="surface",
            show_edges=True,
            edge_color=cone_color,
            line_width=1.0,
            lighting=False,
            pickable=False,
        )
        self._interactive_set_cursor_overlay_depth(actor)
        self._interactive_spray_live_actors.append(actor)

        # Trace the nominal cone's outer generators against the product.
        # Their first-hit points form the visible contact boundary on the
        # actual surface (rather than a flat circle floating at standoff).
        contact_boundary_segments = []
        if (
            self._interactive_spray_locator is not None
            and self._interactive_spray_surface is not None
        ):
            inverse = np.linalg.inv(self._interactive_spray_transform)
            nozzle_local = (
                inverse @ np.append(nozzle, 1.0)
            )[:3]
            axis_local = inverse[:3, :3] @ spray_axis
            axis_local /= max(float(np.linalg.norm(axis_local)), 1e-12)
            ref_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(ref_local, axis_local))) > 0.92:
                ref_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            edge_u = np.cross(axis_local, ref_local)
            edge_u /= max(float(np.linalg.norm(edge_u)), 1e-12)
            edge_v = np.cross(axis_local, edge_u)
            edge_v /= max(float(np.linalg.norm(edge_v)), 1e-12)

            contact_points_world = []
            contact_hit = []
            edge_ray_count = 12
            edge_ray_length = (
                self._interactive_spray_standoff
                / max(math.cos(half_angle), 1e-6)
            ) * 1.02
            for ray_index in range(edge_ray_count):
                phi = 2.0 * math.pi * ray_index / edge_ray_count
                radial = math.cos(phi) * edge_u + math.sin(phi) * edge_v
                edge_direction = (
                    math.cos(half_angle) * axis_local
                    + math.sin(half_angle) * radial
                )
                edge_direction /= max(
                    float(np.linalg.norm(edge_direction)), 1e-12
                )
                endpoint = nozzle_local + edge_direction * edge_ray_length
                intersections = vtkPoints()
                intersected_cells = vtkIdList()
                hit = self._interactive_spray_locator.IntersectWithLine(
                    nozzle_local.tolist(),
                    endpoint.tolist(),
                    intersections,
                    intersected_cells,
                )
                nearest_point = None
                if hit and intersections.GetNumberOfPoints() > 0:
                    nearest_distance = float("inf")
                    for hit_index in range(intersections.GetNumberOfPoints()):
                        candidate = np.asarray(
                            intersections.GetPoint(hit_index),
                            dtype=np.float64,
                        )
                        candidate_distance = float(
                            np.linalg.norm(candidate - nozzle_local)
                        )
                        if candidate_distance < nearest_distance:
                            nearest_distance = candidate_distance
                            nearest_point = candidate
                contact_hit.append(nearest_point is not None)
                if nearest_point is None:
                    contact_points_world.append(None)
                else:
                    contact_points_world.append(
                        (
                            self._interactive_spray_transform
                            @ np.append(nearest_point, 1.0)
                        )[:3]
                    )

            # Draw only adjacent hit pairs. Missing rays remain gaps instead
            # of creating misleading chords across openings or silhouette gaps.
            for ray_index in range(edge_ray_count):
                next_index = (ray_index + 1) % edge_ray_count
                if contact_hit[ray_index] and contact_hit[next_index]:
                    contact_boundary_segments.append(
                        (
                            contact_points_world[ray_index],
                            contact_points_world[next_index],
                        )
                    )

        if contact_boundary_segments:
            contact_boundary = self._build_line_polydata(
                contact_boundary_segments
            )
            if contact_boundary is not None:
                contact_actor = self.plotter.add_mesh(
                    contact_boundary,
                    color="#FFF4CC",
                    opacity=0.62,
                    line_width=2.0,
                    lighting=False,
                    pickable=False,
                )
                self._interactive_spray_live_actors.append(contact_actor)

        # Extend the spray visually with a weak, distance-decaying distribution.
        # Each ray stops at the first product surface; a ray with no hit fades
        # out at the configured distribution cutoff.
        self._interactive_add_distribution_tail_visual(pose)

        # Faint centerline direction vector: always points from the nozzle
        # toward the painted surface / spray direction.
        centerline_end = nozzle + direction * self._interactive_spray_standoff
        centerline = pv.Arrow(
            start=nozzle,
            direction=direction,
            scale=self._interactive_spray_standoff,
            tip_length=0.10,
            tip_radius=0.018,
            shaft_radius=0.006,
        )
        centerline_actor = self.plotter.add_mesh(
            centerline,
            color="#FFF3C4",
            opacity=0.32,
            lighting=False,
            pickable=False,
        )
        self._interactive_spray_live_actors.append(centerline_actor)

        # Faint nozzle-to-surface direction vector.
        arrow_length = max(self._interactive_spray_standoff * 0.92, 1e-6)
        hit_vector = hit - nozzle
        arrow = pv.Arrow(
            start=nozzle,
            direction=hit_vector,
            tip_length=0.10,
            tip_radius=max(arrow_length * 0.012, 0.1),
            shaft_radius=max(arrow_length * 0.004, 0.04),
            scale=arrow_length / max(float(np.linalg.norm(hit_vector)), 1e-12),
        )
        actor = self.plotter.add_mesh(
            arrow, color="#B8D7E3", opacity=0.30,
            lighting=False, pickable=False,
        )
        self._interactive_spray_live_actors.append(actor)

        if surface_excluded:
            status_text = "STAGE 2 EXCLUDED - SPRAY DISABLED"
        elif collision:
            status_text = "COLLISION - SPRAY BLOCKED"
        else:
            status_text = (
                "SPRAYER CLEAR | READY"
            )

        if self._interactive_hud_actor is not None:
            hud_text = (
                "SPRAY CURSOR | "
                + ("HOLD LEFT MOUSE TO PAINT | " if not spray_blocked else "")
                + status_text
            )
            try:
                # PyVista's CornerAnnotation exposes SetText(), while the
                # underlying vtkCornerAnnotation uses SetText(index, text).
                if hasattr(self._interactive_hud_actor, "SetText"):
                    self._interactive_hud_actor.SetText(2, hud_text)
                elif hasattr(self._interactive_hud_actor, "SetInput"):
                    self._interactive_hud_actor.SetInput(hud_text)
            except (AttributeError, TypeError):
                pass

        marker = pv.Sphere(
            radius=max(self._interactive_spray_standoff * 0.018, 0.5),
            center=nozzle, theta_resolution=16, phi_resolution=16,
        )
        actor = self.plotter.add_mesh(
            marker,
            color="#FF3B30" if spray_blocked else "#00E676",
            smooth_shading=True,
            pickable=False,
        )
        self._interactive_spray_live_actors.append(actor)

        gun_color = "#FF3B30" if spray_blocked else "#B9C4CC"
        for gun_actor in gun_actors:
            try:
                color = QColor(gun_color)
                gun_actor.GetProperty().SetColor(
                    color.redF(), color.greenF(), color.blueF()
                )
            except Exception:
                pass

        self.plotter.render()

    @staticmethod
    def _interactive_interpolate_input_pose(first, second, fraction):
        """Interpolate a picked pose along one cursor-motion segment."""
        fraction = float(np.clip(fraction, 0.0, 1.0))
        result = {}
        vector_keys = (
            "nozzle_point_world", "surface_point_world",
            "surface_normal_world", "spray_direction_world",
        )
        for key in vector_keys:
            a = np.asarray(first[key], dtype=np.float64)
            b = np.asarray(second[key], dtype=np.float64)
            value = a + (b - a) * fraction
            if key in ("surface_normal_world", "spray_direction_world"):
                value /= max(float(np.linalg.norm(value)), 1e-12)
            result[key] = value
        # Interpolate the authoritative direction in product coordinates too;
        # sampled trajectory points must not reconstruct it from scene vectors.
        if (
            first.get("spray_direction_product") is not None
            and second.get("spray_direction_product") is not None
        ):
            a = np.asarray(first["spray_direction_product"], dtype=np.float64)
            b = np.asarray(second["spray_direction_product"], dtype=np.float64)
            direction = a + (b - a) * fraction
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            result["spray_direction_product"] = direction
        result["timestamp"] = (
            float(first["timestamp"])
            + (float(second["timestamp"]) - float(first["timestamp"])) * fraction
        )
        result["cell_id"] = int(
            first["cell_id"] if fraction < 0.5 else second["cell_id"]
        )
        result["paintable"] = bool(
            first.get("paintable", True) and second.get("paintable", True)
        )
        return result

    @staticmethod
    def _interactive_copy_input_pose(pose):
        return {
            key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in pose.items()
        }

    def _interactive_store_record_sample(self, pose, local_pose):
        if self._interactive_spray_start_timestamp is None:
            self._interactive_spray_start_timestamp = float(pose["timestamp"])
        relative_time = max(
            0.0,
            float(pose["timestamp"]) - float(self._interactive_spray_start_timestamp),
        )
        # Product-local position stores the actual nozzle/spray-exit point.
        # The separately stored surface point remains the mouse-hit point.
        record = {
            "nozzle_point_world": np.asarray(pose["nozzle_point_world"], dtype=float).copy(),
            "surface_point_world": np.asarray(pose["surface_point_world"], dtype=float).copy(),
            "surface_normal_world": np.asarray(pose["surface_normal_world"], dtype=float).copy(),
            "spray_direction_world": np.asarray(pose["spray_direction_world"], dtype=float).copy(),
            "nozzle_point_product": local_pose["nozzle_point"].copy(),
            "surface_point_product": local_pose["surface_point"].copy(),
            "surface_point_source": "HOLE_INSERTION_PLANE" if pose.get("_hole_route") else "PICKED_SURFACE",
            "_hole_route": bool(pose.get("_hole_route", False)),
            "surface_normal_product": local_pose["surface_normal"].copy(),
            "spray_direction_product": local_pose["spray_direction"].copy(),
            "quaternion_product_xyzw": local_pose["quaternion_xyzw"].copy(),
            "timestamp": float(pose["timestamp"]),
            "t_product_s": relative_time,
            "face_index": int(pose["cell_id"]),
            "stroke_id": int(self._interactive_spray_stroke_id),
            # CSV exposes human-readable group IDs as 1, 2, 3, ...;
            # internal stroke IDs remain zero-based for compatibility.
            "group_id": int(pose.get("group_id", int(self._interactive_spray_stroke_id) + 1)),
            "_is_control_point": bool(pose.get("_is_control_point", True)),
            "_control_group_id": (
                int(pose["_control_group_id"])
                if pose.get("_control_group_id") is not None else None
            ),
            "_control_point_index": (
                int(pose["_control_point_index"])
                if pose.get("_control_point_index") is not None else None
            ),
        }
        self._interactive_spray_records.append(record)

    def _interactive_append_record(self, pose, local_pose=None, force=False):
        """Record trajectory samples at fixed arc-length spacing, not event spacing.

        The distance accumulator carries the unconsumed arc length between
        mouse events, so fast, slow, and irregular input event rates produce
        the same spatial sampling interval.
        """
        spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        current = self._interactive_copy_input_pose(pose)
        previous = getattr(self, "_interactive_spray_sampling_previous_pose", None)
        emitted = []

        def emit(sample):
            sample_local = self._interactive_pose_to_product_frame(sample)
            self._interactive_store_record_sample(sample, sample_local)
            emitted.append((sample, sample_local))

        if previous is None:
            emit(current)
            self._interactive_spray_sampling_distance_accumulator = 0.0
            self._interactive_spray_sampling_previous_pose = current
            return emitted

        # Sample the operator-drawn surface path itself; nozzle standoff
        # must not change the recorded path coordinates or point spacing.
        segment_length = float(np.linalg.norm(
            np.asarray(current["surface_point_world"], dtype=np.float64)
            - np.asarray(previous["surface_point_world"], dtype=np.float64)
        ))
        accumulated = float(getattr(
            self, "_interactive_spray_sampling_distance_accumulator", 0.0
        ))
        if segment_length > 1e-12:
            consumed = 0.0
            remaining = segment_length
            needed = max(spacing - accumulated, 0.0)
            while remaining + 1e-10 >= needed and needed > 1e-10:
                consumed += needed
                fraction = min(consumed / segment_length, 1.0)
                sample = self._interactive_interpolate_input_pose(
                    previous, current, fraction
                )
                emit(sample)
                remaining = max(segment_length - consumed, 0.0)
                accumulated = 0.0
                needed = spacing
            accumulated += remaining
        if force and (
            not self._interactive_spray_records
            or float(np.linalg.norm(
                np.asarray(current["nozzle_point_world"], dtype=np.float64)
                - np.asarray(self._interactive_spray_records[-1]["nozzle_point_world"], dtype=np.float64)
            )) > 1e-8
        ):
            emit(current)
            accumulated = 0.0

        self._interactive_spray_sampling_distance_accumulator = accumulated
        self._interactive_spray_sampling_previous_pose = current
        return emitted


    def _interactive_pick_hole_opening_pose(self, x, y):
        """Use the product bounding-box face as a stable reference over a hole.

        The product mesh has no triangles at the empty centre of a bore, so
        mesh picking cannot place the sprayer there. The product's six-face
        dimension box encloses the complete part; intersect the pointer ray
        with that transformed box and use the first visible box face as the
        reference plane. This keeps the sprayer visible without requiring a
        nearby mesh triangle or a detected STEP bore candidate.
        """
        if self._pose_actor is None or self.current_mesh is None:
            return None

        bounds = np.asarray(self.current_mesh.bounds, dtype=np.float64)
        if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
            return None
        minimum, maximum = bounds
        if np.any(maximum <= minimum):
            return None

        matrix = self._actor_matrix_array()
        try:
            normal_matrix = np.linalg.inv(matrix[:3, :3]).T
        except np.linalg.LinAlgError:
            return None

        camera_position = np.asarray(
            self.plotter.camera.position, dtype=np.float64
        )
        best_hit = None
        best_distance = float("inf")

        # Test all six faces of the product bounding box. The nearest valid
        # intersection is the entry face seen by the operator.
        for axis_index in range(3):
            other_axes = [index for index in range(3) if index != axis_index]
            for side, coordinate in (
                (-1.0, minimum[axis_index]),
                (1.0, maximum[axis_index]),
            ):
                point_local = np.zeros(3, dtype=np.float64)
                point_local[axis_index] = coordinate
                normal_local = np.zeros(3, dtype=np.float64)
                normal_local[axis_index] = side
                point_world = matrix[:3, :3] @ point_local + matrix[:3, 3]
                normal_world = normal_matrix @ normal_local
                normal_length = float(np.linalg.norm(normal_world))
                if normal_length <= 1e-12:
                    continue
                normal_world /= normal_length

                hit_world = self._interactive_display_ray_plane_hit(
                    int(x), int(y), point_world, normal_world
                )
                if hit_world is None:
                    continue

                hit_local_h = np.linalg.inv(matrix) @ np.append(hit_world, 1.0)
                if abs(float(hit_local_h[3])) <= 1e-12:
                    continue
                hit_local = hit_local_h[:3] / hit_local_h[3]
                tolerance = max(float(np.linalg.norm(maximum - minimum)) * 1e-7, 1e-8)
                if any(
                    hit_local[index] < minimum[index] - tolerance
                    or hit_local[index] > maximum[index] + tolerance
                    for index in other_axes
                ):
                    continue

                distance = float(np.linalg.norm(hit_world - camera_position))
                if distance < best_distance:
                    best_distance = distance
                    best_hit = (hit_world, normal_world)

        if best_hit is None:
            return None

        surface_point, normal_world = best_hit
        # Keep the nozzle on the operator side of the selected box face.
        if float(np.dot(camera_position - surface_point, normal_world)) < 0.0:
            normal_world = -normal_world

        # H mode is constrained to the detected bore axis. Do not use the
        # bounding-box face normal or freehand spray-angle offsets here.
        hole = self._interactive_nearest_hole_candidate(surface_point)
        if hole is None:
            print("[HOLE POINT] No detected hole axis at this location.")
            return None
        spray_direction = np.asarray(hole["axis_world"], dtype=np.float64).copy()
        # Project the detected bore-axis centre onto the selected entrance
        # plane. This gives the geometric centre of the opening, independent
        # of where the mouse pointer happened to hit that plane.
        hole_center = np.asarray(hole["center_world"], dtype=np.float64)
        opening_offset = float(np.dot(
            surface_point - hole_center, spray_direction
        ))
        opening_center = hole_center + spray_direction * opening_offset
        # The bore axis may be stored with either sign. The operator/camera
        # side defines the entrance: spray must point away from the camera,
        # from the opening toward the far side of the hole.
        camera_to_entrance = camera_position - surface_point
        if float(np.dot(spray_direction, camera_to_entrance)) > 0.0:
            spray_direction = -spray_direction
        spray_direction /= max(float(np.linalg.norm(spray_direction)), 1e-12)
        normal_world = -spray_direction
        return {
            "surface_point_world": surface_point.copy(),
            "opening_center_world": opening_center.copy(),
            "surface_normal_world": normal_world.copy(),
            "nozzle_point_world": (
                surface_point - spray_direction * self._interactive_spray_standoff
            ),
            "spray_direction_world": spray_direction,
            "cell_id": -1,
            "paintable": True,
            "timestamp": time.monotonic(),
            "reference_surface": "product_bounding_box",
        }

    def _interactive_pick_hole_route_pose(self, x, y):
        """Pick a nozzle waypoint on the current insertion-depth plane."""
        axis_value = getattr(self, "_interactive_hole_entry_axis_world", None)
        entry_value = getattr(self, "_interactive_hole_entry_point_world", None)
        latest = getattr(self, "_interactive_spray_latest_pose", None)
        if axis_value is None or entry_value is None or latest is None:
            return None
        axis = np.asarray(axis_value, dtype=np.float64)
        axis_length = float(np.linalg.norm(axis))
        if not np.isfinite(axis_length) or axis_length <= 1e-12:
            return None
        axis /= axis_length
        # The insertion plane is captured once when H mode is enabled.
        # Do not derive it from the live cursor: mouse movement and later
        # clicks must never change the selected insertion depth.
        plane_value = getattr(
            self, "_interactive_hole_route_plane_point_world", None
        )
        if plane_value is None:
            nozzle_anchor = np.asarray(
                latest["nozzle_point_world"], dtype=np.float64
            )
            entry = np.asarray(entry_value, dtype=np.float64)
            axial_depth = float(np.dot(nozzle_anchor - entry, axis))
            plane_center = entry + axial_depth * axis
            self._interactive_hole_route_plane_point_world = plane_center.copy()
        else:
            plane_center = np.asarray(plane_value, dtype=np.float64)
        nozzle_point = self._interactive_display_ray_plane_hit(
            int(x), int(y), plane_center, axis
        )
        if nozzle_point is None:
            return None
        return self._interactive_hole_circle_pose(
            nozzle_point, axis, center_world=plane_center
        )

    def set_hole_circle_mode(self, enabled=True):
        """Enable single spray-point placement mode inside a detected hole."""
        self._interactive_hole_circle_mode = bool(
            enabled
            and self._interactive_spray_active
            and self._interactive_spray_mode == "spray"
        )
        if not self._interactive_hole_circle_mode:
            self.hole_insertion_depth_changed.emit(-1.0, 0.0)
            self._interactive_cancel_hole_circle_gesture()
            self._interactive_hole_entry_point_world = None
            self._interactive_hole_entry_axis_world = None
            self._interactive_hole_insertion_origin_world = None
            if (
                getattr(self, "_interactive_spray_active", False)
                and getattr(self, "_interactive_spray_mode", None) == "spray"
            ):
                self._update_interaction_mode_indicators("paint")
                interactor = self.plotter.iren.interactor
                x, y = interactor.GetEventPosition()
                pose = self._interactive_pick_surface_pose(x, y)
                if pose is not None:
                    self._interactive_update_cursor(pose)
                else:
                    self._interactive_spray_latest_pose = None
                    self._interactive_update_surface_angle_indicator(None)
                    self.plotter.render()
            else:
                self._update_interaction_mode_indicators("camera")
                self.plotter.render()
            return False

        # Remove any existing cursor gun immediately, including when the
        # opening pick misses. CAD collision geometry remains in use.
        self._interactive_remove_live_actors()
        for actor in getattr(self, "_interactive_spray_gun_actors", []):
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._interactive_spray_gun_actors = []
        self.plotter.render()
        # H mode uses a reference plane, even if the opening pick fails.
        self._interactive_update_surface_angle_indicator(None)
        # H mode always resolves the detected bore axis, even when the
        # pointer happens to overlap a visible wall triangle.
        interactor = self.plotter.iren.interactor
        x, y = interactor.GetEventPosition()
        pose = self._interactive_pick_hole_opening_pose(x, y)
        if pose is not None:
            self._interactive_hole_entry_point_world = np.asarray(
                pose["opening_center_world"], dtype=np.float64
            ).copy()
            self._interactive_hole_entry_axis_world = np.asarray(
                pose["spray_direction_world"], dtype=np.float64
            ).copy()
            self._interactive_hole_insertion_origin_world = np.asarray(
                pose["nozzle_point_world"], dtype=np.float64
            ).copy()
            # Freeze the wheel-selected insertion depth for all H-mode clicks.
            axis = self._interactive_hole_entry_axis_world
            entry = self._interactive_hole_entry_point_world
            nozzle = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
            depth = float(np.dot(nozzle - entry, axis))
            self._interactive_hole_route_plane_point_world = (
                entry + depth * axis
            ).copy()
            self._emit_hole_insertion_depth()
            self._interactive_update_cursor(pose)
        else:
            self._interactive_hole_entry_point_world = None
            self._interactive_hole_entry_axis_world = None
            self._interactive_hole_insertion_origin_world = None
        return True

    def _emit_hole_insertion_depth(self):
        entry = getattr(self, "_interactive_hole_entry_point_world", None)
        origin = getattr(self, "_interactive_hole_insertion_origin_world", None)
        axis = getattr(self, "_interactive_hole_entry_axis_world", None)
        plane = getattr(self, "_interactive_hole_route_plane_point_world", None)
        if entry is None or origin is None or axis is None or plane is None:
            self.hole_insertion_depth_changed.emit(-1.0, 0.0)
            return
        axis = np.asarray(axis, dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        depth_source = float(np.dot(
            np.asarray(plane, dtype=np.float64) - np.asarray(origin, dtype=np.float64),
            axis,
        ))
        mm_factor = float(self._get_source_mm_factor() or 1.0)
        depth_mm = depth_source * mm_factor
        hole = self._interactive_nearest_hole_candidate(entry)
        max_depth_mm = 0.0
        if hole is not None:
            hole_length = abs(float(hole["item"]["hole_length_coordinate_units"]))
            start_offset = float(np.dot(
                np.asarray(origin, dtype=np.float64)
                - np.asarray(entry, dtype=np.float64), axis
            ))
            max_depth_mm = max(0.0, hole_length - start_offset) * mm_factor
        self.hole_insertion_depth_changed.emit(depth_mm, max_depth_mm)

    def is_hole_circle_mode(self):
        return bool(self._interactive_hole_circle_mode)

    def _interactive_remove_hole_circle_preview(self):
        for name in (
            "_interactive_hole_circle_preview_actor",
            "_interactive_hole_circle_invalid_actor",
        ):
            actor = getattr(self, name, None)
            if actor is not None:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
                setattr(self, name, None)

    def _interactive_cancel_hole_circle_gesture(self):
        self._interactive_hole_circle_drawing = False
        self._interactive_hole_circle_auto_generated = False
        self._interactive_hole_circle_center_world = None
        self._interactive_hole_circle_axis_world = None
        self._interactive_hole_circle_basis_u = None
        self._interactive_hole_circle_basis_v = None
        self._interactive_hole_circle_radius = None
        self._interactive_hole_circle_start_angle = None
        self._interactive_hole_circle_last_angle = None
        self._interactive_hole_circle_total_angle = 0.0
        self._interactive_hole_circle_raw_angles = []
        self._interactive_hole_route_plane_point_world = None
        self._interactive_remove_hole_circle_preview()

    def _interactive_nearest_hole_candidate(self, point_world):
        """Return the detected bore nearest to the current inserted nozzle."""
        # Circle painting targets every detected bore, not only bores large
        # enough for the hook. _filtered_hole_candidates() applies the hook
        # diameter/clearance threshold and can therefore hide valid small
        # spray holes from this interaction.
        candidates = list(getattr(self, "hole_candidates", []) or [])
        if not candidates:
            return None
        matrix = self._actor_matrix_array()
        try:
            inverse_transpose = np.linalg.inv(matrix[:3, :3]).T
        except np.linalg.LinAlgError:
            return None

        point = np.asarray(point_world, dtype=np.float64)
        best = None
        best_distance = float("inf")
        nearest = None
        nearest_score = float("inf")
        tolerance = max(float(self._interactive_mesh_diagonal) * 1e-4, 1e-3)
        for item in candidates:
            try:
                center_local = np.asarray(
                    item["opening_center_coordinate_units"], dtype=np.float64
                )
                axis_local = np.asarray(item["axis_direction"], dtype=np.float64)
                center_world = (
                    matrix[:3, :3] @ center_local + matrix[:3, 3]
                )
                axis_world = inverse_transpose @ axis_local
                axis_length = float(np.linalg.norm(axis_world))
                if axis_length <= 1e-12:
                    continue
                axis_world /= axis_length
                delta = point - center_world
                axial = float(np.dot(delta, axis_world))
                radial = delta - axial * axis_world
                distance = float(np.linalg.norm(radial))
                hole_length = abs(float(item["hole_length_coordinate_units"]))
                hole_radius = abs(float(item["diameter_coordinate_units"])) * 0.5

                candidate = {
                    "item": item,
                    "center_world": center_world,
                    "axis_world": axis_world,
                    "radial_distance": distance,
                }
                # Prefer a bore that actually contains the nozzle. If the
                # nozzle is just beyond the detected bore's measured bounds,
                # retain the nearest finite-bore candidate instead of
                # rejecting the mouse gesture without any visual feedback.
                if (
                    abs(axial) <= hole_length + tolerance
                    and distance <= hole_radius + tolerance
                ):
                    if distance < best_distance:
                        best_distance = distance
                        best = candidate

                radial_gap = max(0.0, distance - hole_radius)
                axial_gap = max(0.0, abs(axial) - hole_length)
                score = math.hypot(radial_gap, axial_gap)
                if score < nearest_score:
                    nearest_score = score
                    nearest = candidate
            except (KeyError, TypeError, ValueError):
                continue
        return best if best is not None else nearest

    @staticmethod
    def _interactive_circle_basis(axis_world):
        """Build a stable horizontal-first basis for the circle plane."""
        axis = np.asarray(axis_world, dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)

        # For the normal vertical-hole case, X/Y are the first horizontal
        # directions exactly as requested. For tilted holes, project world X
        # into the plane normal to the actual bore axis.
        reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        projected = reference - axis * float(np.dot(reference, axis))
        if np.linalg.norm(projected) <= 1e-8:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            projected = reference - axis * float(np.dot(reference, axis))
        u = projected / max(float(np.linalg.norm(projected)), 1e-12)
        v = np.cross(axis, u)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        return u, v

    def _interactive_circle_plane_hit(self, x, y):
        if self._interactive_hole_circle_center_world is None:
            return None
        return self._interactive_display_ray_plane_hit(
            x,
            y,
            self._interactive_hole_circle_center_world,
            self._interactive_hole_circle_axis_world,
        )

    def _interactive_hole_circle_pose(
        self, nozzle_world, axis_world, center_world=None
    ):
        """Create a hole-route pose on the insertion plane without surface projection."""
        nozzle = np.asarray(nozzle_world, dtype=np.float64)
        axis = np.asarray(axis_world, dtype=np.float64)
        axis_length = float(np.linalg.norm(axis))
        if not np.isfinite(axis_length) or axis_length <= 1e-12:
            return None
        axis /= axis_length

        # Hole routes are the deliberate exception to surface-normal aiming:
        # every point stays on the wheel-selected insertion plane and the gun
        # keeps the bore-entry direction, even where no CAD face is in front.
        return {
            "nozzle_point_world": nozzle.copy(),
            "surface_point_world": nozzle.copy(),
            "surface_normal_world": -axis.copy(),
            "spray_direction_world": axis.copy(),
            "cell_id": -1,
            "paintable": True,
            "_hole_route": True,
            "timestamp": time.monotonic(),
        }

    def _interactive_update_hole_circle_preview(self, invalid_points=None):
        self._interactive_remove_hole_circle_preview()
        points = getattr(self, "_interactive_hole_circle_preview_points", [])
        invalid = list(invalid_points or [])
        # Never draw a continuous green route through skipped collision samples.
        # A partial green circle is misleading because the user may interpret it
        # as a valid, recordable orbit.
        if len(points) >= 2 and not invalid:
            poly = pv.PolyData(np.asarray(points, dtype=np.float64))
            poly.lines = np.asarray(
                [len(points), *range(len(points))], dtype=np.int64
            )
            self._interactive_hole_circle_preview_actor = self.plotter.add_mesh(
                poly,
                color="#00E676",
                line_width=4.0,
                lighting=False,
                pickable=False,
            )
        if invalid:
            self._interactive_hole_circle_invalid_actor = self.plotter.add_points(
                np.asarray(invalid, dtype=np.float64),
                color="#FF3B30",
                point_size=10,
                render_points_as_spheres=True,
                lighting=False,
                pickable=False,
            )

    def _interactive_hole_circle_radius_is_clear(self, radius, center, axis, u, v, samples=36):
        """Test an entire candidate circle against the configured gun envelope."""
        for angle in np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False):
            nozzle = center + float(radius) * (
                math.cos(float(angle)) * u + math.sin(float(angle)) * v
            )
            pose = self._interactive_hole_circle_pose(nozzle, axis)
            if pose is None:
                return False
            gun_actors, gun_polydata = self._interactive_build_gun_visual(
                nozzle, pose["spray_direction_world"], render=False
            )
            collision = self._interactive_check_gun_collision(gun_polydata)
            for actor in gun_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            if collision:
                return False
        return True

    def _interactive_generate_max_hole_circle(self):
        """Show a bore-sized circle immediately, then shrink it to a safe radius."""
        if not self._interactive_hole_circle_mode or not self._interactive_spray_active:
            return 0
        anchor = self._interactive_spray_latest_pose
        if anchor is None:
            print("[HOLE CIRCLE] No current sprayer pose. Move the sprayer over the hole first.")
            return 0
        nozzle = np.asarray(anchor["nozzle_point_world"], dtype=np.float64)
        hole = self._interactive_nearest_hole_candidate(nozzle)
        if hole is None:
            print("[HOLE CIRCLE] No detected hole candidate near the sprayer.")
            return 0

        axis = np.asarray(hole["axis_world"], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        opening = np.asarray(hole["center_world"], dtype=np.float64)
        center = opening + float(np.dot(nozzle - opening, axis)) * axis
        u, v = self._interactive_circle_basis(axis)
        bore_radius = abs(float(hole["item"]["diameter_coordinate_units"])) * 0.5
        spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        minimum = max(spacing * 0.5, 0.5)
        if not np.isfinite(bore_radius) or bore_radius <= minimum:
            print(
                "[HOLE CIRCLE] Invalid bore radius:",
                bore_radius, "minimum:", minimum,
            )
            return 0

        self._interactive_cancel_hole_circle_gesture()
        self._interactive_hole_circle_center_world = center
        self._interactive_hole_circle_axis_world = axis
        self._interactive_hole_circle_basis_u = u
        self._interactive_hole_circle_basis_v = v

        # Stage 1: show a complete geometric preview before any collision test.
        preview_radius = max(minimum, bore_radius * 0.90)
        self._interactive_hole_circle_radius = preview_radius
        self._interactive_hole_circle_start_angle = 0.0
        self._interactive_hole_circle_last_angle = 2.0 * math.pi
        self._interactive_hole_circle_total_angle = 2.0 * math.pi
        self._interactive_hole_circle_drawing = True
        self._interactive_hole_circle_auto_generated = True

        def show_circle(radius):
            count = max(36, int(math.ceil(2.0 * math.pi * radius / spacing)))
            angles = np.linspace(0.0, 2.0 * math.pi, count + 1)
            self._interactive_hole_circle_preview_points = [
                center + radius * (
                    math.cos(float(a)) * u + math.sin(float(a)) * v
                )
                for a in angles
            ]
            self._interactive_hole_circle_preview_invalid = []
            self._interactive_update_hole_circle_preview()
            self.plotter.render()

        show_circle(preview_radius)
        print(
            f"[HOLE CIRCLE] Geometric preview displayed. "
            f"Bore diameter={2.0 * bore_radius:.3f}, "
            f"preview diameter={2.0 * preview_radius:.3f}"
        )

        # Stage 2: find the largest radius that lets the nozzle centre orbit
        # while the complete gun body remains clear of the product.
        # Use a dense angular sweep and a finer radius scan than the old
        # 19-step search; sparse checks could miss a collision between poses.
        safe_radius = None
        steps = 48
        for index in range(steps + 1):
            candidate = preview_radius - (
                (preview_radius - minimum) * index / steps
            )
            if self._interactive_hole_circle_radius_is_clear(
                candidate, center, axis, u, v, samples=120
            ):
                # Recheck the selected circumference at twice the angular
                # density before accepting it as the orbit radius.
                if self._interactive_hole_circle_radius_is_clear(
                    candidate, center, axis, u, v, samples=240
                ):
                    safe_radius = candidate
                    break

        if safe_radius is None:
            # The initial geometric circle is not a safe trajectory. Mark the
            # whole candidate invalid and remove its green route appearance.
            self._interactive_hole_circle_preview_invalid = list(
                self._interactive_hole_circle_preview_points
            )
            self._interactive_update_hole_circle_preview(
                self._interactive_hole_circle_preview_invalid
            )
            self._interactive_hole_circle_drawing = False
            self.plotter.render()
            print(
                "[HOLE CIRCLE] No collision-free nozzle-centre orbit was found. "
                "The candidate is marked invalid and cannot be recorded. "
                "Move the nozzle deeper into the bore or adjust its angle."
            )
            return 0

        self._interactive_hole_circle_radius = safe_radius
        show_circle(safe_radius)
        print(
            f"[HOLE CIRCLE] Collision-free nozzle-centre orbit ready. "
            f"Radius={safe_radius:.3f}, diameter={2.0 * safe_radius:.3f}; "
            f"full gun checked around 240 angular positions."
        )
        return safe_radius

    def _interactive_start_hole_circle(self, interactor):
        if not self._interactive_hole_circle_mode:
            return False
        anchor = self._interactive_spray_latest_pose
        if anchor is None:
            x, y = interactor.GetEventPosition()
            anchor = self._interactive_pick_surface_pose(x, y, estimate_planar=True)
        if anchor is None:
            return False

        nozzle = np.asarray(anchor["nozzle_point_world"], dtype=np.float64)
        hole = self._interactive_nearest_hole_candidate(nozzle)
        if hole is None:
            return False

        axis = hole["axis_world"]
        center_opening = hole["center_world"]
        axial = float(np.dot(nozzle - center_opening, axis))
        center = center_opening + axial * axis

        # The default circle plane is horizontal for a vertical bore and
        # otherwise remains perpendicular to the actual bore axis.
        u, v = self._interactive_circle_basis(axis)
        self._interactive_hole_circle_center_world = center
        self._interactive_hole_circle_axis_world = axis.copy()
        self._interactive_hole_circle_basis_u = u
        self._interactive_hole_circle_basis_v = v

        # Begin the gesture even when the operator presses at the bore
        # centre. The first drag away from the centre establishes the radius;
        # subsequent drag movement sweeps the circle circumference.
        x, y = interactor.GetEventPosition()
        hit = self._interactive_circle_plane_hit(x, y)
        self._interactive_hole_circle_radius = None
        self._interactive_hole_circle_start_angle = None
        self._interactive_hole_circle_last_angle = None
        self._interactive_hole_circle_total_angle = 0.0
        self._interactive_hole_circle_raw_angles = []
        self._interactive_hole_circle_drawing = True
        self._interactive_hole_circle_preview_points = []
        self._interactive_hole_circle_preview_invalid = []

        if hit is not None:
            radial = hit - center
            radial -= axis * float(np.dot(radial, axis))
            radius = float(np.linalg.norm(radial))
            minimum_radius = max(
                float(self._interactive_spray_sampling_spacing) * 0.5, 1.0
            )
            if radius >= minimum_radius:
                start_angle = math.atan2(
                    float(np.dot(radial, v)),
                    float(np.dot(radial, u)),
                )
                self._interactive_hole_circle_radius = radius
                self._interactive_hole_circle_start_angle = start_angle
                self._interactive_hole_circle_last_angle = start_angle
                self._interactive_hole_circle_raw_angles = [start_angle]
        return True

    def _interactive_update_hole_circle_from_mouse(self, interactor):
        if not self._interactive_hole_circle_drawing:
            return
        x, y = interactor.GetEventPosition()
        hit = self._interactive_circle_plane_hit(x, y)
        if hit is None:
            return

        center = self._interactive_hole_circle_center_world
        axis = self._interactive_hole_circle_axis_world
        u = self._interactive_hole_circle_basis_u
        v = self._interactive_hole_circle_basis_v
        radial = hit - center
        radial -= axis * float(np.dot(radial, axis))
        length = float(np.linalg.norm(radial))
        if length <= 1e-8:
            return

        # A press at the exact bore centre has no usable radius. Wait until
        # the pointer is dragged far enough away, then lock the radius and
        # angle from that first meaningful displacement.
        if self._interactive_hole_circle_radius is None:
            minimum_radius = max(
                float(self._interactive_spray_sampling_spacing) * 0.5, 1.0
            )
            if length < minimum_radius:
                return
            angle = math.atan2(float(np.dot(radial, v)), float(np.dot(radial, u)))
            self._interactive_hole_circle_radius = length
            self._interactive_hole_circle_start_angle = angle
            self._interactive_hole_circle_last_angle = angle
            self._interactive_hole_circle_total_angle = 0.0
            self._interactive_hole_circle_raw_angles = [angle]
            # Show immediate green feedback as soon as the radius is known.
            # Previously the preview was not built until a later angular
            # movement, so a valid press-and-drag could look completely inert.
            preview_angles = np.linspace(angle, angle + math.radians(8.0), 8)
            self._interactive_hole_circle_preview_points = [
                center + length * (
                    math.cos(float(sample_angle)) * u
                    + math.sin(float(sample_angle)) * v
                )
                for sample_angle in preview_angles
            ]
            self._interactive_hole_circle_preview_invalid = []
            self._interactive_update_hole_circle_preview()
            self.plotter.render()
            return

        angle = math.atan2(float(np.dot(radial, v)), float(np.dot(radial, u)))
        previous = float(self._interactive_hole_circle_last_angle)
        delta = math.atan2(math.sin(angle - previous), math.cos(angle - previous))
        self._interactive_hole_circle_total_angle += delta
        self._interactive_hole_circle_last_angle = angle
        self._interactive_hole_circle_raw_angles.append(angle)

        total = self._interactive_hole_circle_total_angle
        # Preview is deliberately sparse so the cursor never freezes while
        # the operator is drawing. FINISH performs the complete collision
        # check at the configured fixed spatial spacing.
        sample_count = int(np.clip(
            abs(total) * max(self._interactive_hole_circle_radius, 1.0)
            / max(float(self._interactive_spray_sampling_spacing), 1e-6),
            8,
            24,
        ))
        preview_angles = np.linspace(
            self._interactive_hole_circle_start_angle,
            self._interactive_hole_circle_start_angle + total,
            sample_count,
        )
        preview_points = []
        invalid_points = []
        latest_preview_pose = None
        latest_preview_collision = False
        for sample_angle in preview_angles:
            nozzle = center + self._interactive_hole_circle_radius * (
                math.cos(float(sample_angle)) * u
                + math.sin(float(sample_angle)) * v
            )
            pose = self._interactive_hole_circle_pose(nozzle, axis)
            if pose is None:
                invalid_points.append(nozzle)
                latest_preview_pose = None
                latest_preview_collision = True
                continue
            latest_preview_pose = pose
            gun_actors, gun_polydata = self._interactive_build_gun_visual(
                nozzle, pose["spray_direction_world"], render=False
            )
            collision = self._interactive_check_gun_collision(gun_polydata)
            latest_preview_collision = bool(collision)
            for actor in gun_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            if collision:
                invalid_points.append(nozzle)
                continue
            preview_points.append(nozzle)

        self._interactive_hole_circle_preview_points = preview_points
        self._interactive_hole_circle_preview_invalid = invalid_points
        self._interactive_update_hole_circle_preview(invalid_points)
        if latest_preview_pose is not None:
            self._interactive_spray_latest_pose = latest_preview_pose
            self._interactive_spray_gun_collision = latest_preview_collision
            for actor in getattr(self, "_interactive_spray_gun_actors", []):
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            visible_actors, _ = self._interactive_build_gun_visual(
                latest_preview_pose["nozzle_point_world"],
                latest_preview_pose["spray_direction_world"],
                collision=latest_preview_collision,
            )
            self._interactive_spray_gun_actors = visible_actors
        elif invalid_points:
            self._interactive_spray_gun_collision = True
        self.plotter.render()

    def _interactive_finalize_hole_spray_point(self, keep_h_mode=False):
        """Commit the current nozzle pose as exactly one spray route point."""
        pose = getattr(self, "_interactive_spray_latest_pose", None)
        if pose is None:
            print("[HOLE POINT] No sprayer pose. Move the cursor over the hole first.")
            return 0
        if not bool(pose.get("paintable", True)):
            print("[HOLE POINT] The selected point is not paintable.")
            return 0

        nozzle = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
        direction = np.asarray(
            getattr(self, "_interactive_hole_entry_axis_world", None)
            if getattr(self, "_interactive_hole_entry_axis_world", None) is not None
            else pose["spray_direction_world"],
            dtype=np.float64,
        )
        direction_length = float(np.linalg.norm(direction))
        if direction_length <= 1e-12:
            print("[HOLE POINT] Invalid spray direction.")
            return 0
        direction /= direction_length

        entry = getattr(self, "_interactive_hole_entry_point_world", None)
        if entry is None:
            print("[HOLE POINT] Hole entrance is not set. Press H over the hole opening.")
            return 0
        entry = np.asarray(entry, dtype=np.float64)
        segment = nozzle - entry
        segment_length = float(np.linalg.norm(segment))
        if segment_length <= 1e-8:
            print("[HOLE POINT] Insert the nozzle into the hole before pressing G.")
            return 0
        # The recorded trajectory is a straight centreline from the entrance
        # to the exact G-key position. Every sample keeps the same inward bore
        # direction, so its orientation is visibly consistent along the line.
        if float(np.dot(segment, direction)) < 0.0:
            print("[HOLE POINT] Current nozzle position is not inside the hole.")
            return 0

        spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        count = max(2, int(math.ceil(segment_length / spacing)) + 1)
        standoff = float(np.linalg.norm(
            np.asarray(pose["surface_point_world"], dtype=np.float64) - nozzle
        ))
        poses = []
        for index in range(count):
            fraction = float(index) / float(count - 1)
            sample_nozzle = entry + segment * fraction
            sample_pose = {
                "nozzle_point_world": sample_nozzle.copy(),
                "surface_point_world": sample_nozzle + direction * standoff,
                "surface_normal_world": -direction.copy(),
                "spray_direction_world": direction.copy(),
                "cell_id": int(pose.get("cell_id", -1)),
                "paintable": True,
                "timestamp": time.monotonic(),
                "_is_control_point": index in (0, count - 1),
                "_control_point_index": index if index in (0, count - 1) else None,
            }
            _, gun_polydata = self._interactive_build_gun_visual(
                sample_nozzle, direction, render=False
            )
            if self._interactive_check_gun_collision(gun_polydata):
                print(
                    f"[HOLE POINT] Straight path blocked at sample {index + 1}/{count}. "
                    "Move the insertion point or choose another hole."
                )
                return 0
            poses.append(sample_pose)

        group_id = max(
            [int(item.get("group_id", 0)) for item in self._interactive_spray_records],
            default=0,
        ) + 1
        stroke_id = max(
            [int(item.get("stroke_id", -1)) for item in self._interactive_spray_records],
            default=-1,
        ) + 1
        self._interactive_spray_stroke_id = stroke_id
        self._interactive_spray_start_timestamp = None
        if not hasattr(self, "_interactive_route_control_groups"):
            self._interactive_route_control_groups = {}
        control_group = []
        for control_index, sample_index in enumerate((0, len(poses) - 1)):
            control_pose = self._interactive_copy_input_pose(poses[sample_index])
            control_pose["_control_point_index"] = control_index
            control_pose["_control_group_id"] = int(group_id)
            control_pose["_hole_route"] = True
            control_group.append(control_pose)
        self._interactive_route_control_groups[int(group_id)] = control_group
        for sample_index, sample_pose in enumerate(poses):
            is_control = sample_index in (0, len(poses) - 1)
            sample_pose["_is_control_point"] = is_control
            if is_control:
                sample_pose["_control_group_id"] = int(group_id)
                sample_pose["_control_point_index"] = (
                    0 if sample_index == 0 else 1
                )
            sample_pose["_hole_route"] = True
            local_pose = self._interactive_pose_to_product_frame(sample_pose)
            self._interactive_store_record_sample(
                {**sample_pose, "group_id": group_id}, local_pose
            )

        self._interactive_cancel_hole_circle_gesture()
        if not keep_h_mode:
            self._interactive_hole_circle_mode = False
            self._interactive_hole_entry_point_world = None
            self._interactive_hole_entry_axis_world = None
        self._interactive_recorded_replay_timing = None
        self._refresh_interactive_recorded_path_actor()
        self._optimize_interactive_recorded_path()
        self.spray_samples_changed.emit()
        print(
            f"[HOLE POINT] Straight entrance-to-depth path recorded. "
            f"Samples={len(poses)}, Group={group_id}, end={nozzle.tolist()}"
        )
        return 1

    def _interactive_finalize_hole_circle(self):
        """Commit the complete prevalidated 360-degree hole circle as one group."""
        if not self._interactive_hole_circle_drawing:
            return 0
        center = self._interactive_hole_circle_center_world
        axis = self._interactive_hole_circle_axis_world
        u = self._interactive_hole_circle_basis_u
        v = self._interactive_hole_circle_basis_v
        radius = float(self._interactive_hole_circle_radius or 0.0)
        spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        if radius <= 0.0:
            self._interactive_cancel_hole_circle_gesture()
            self._interactive_hole_circle_mode = False
            return 0

        # Arc-length spacing is a hard upper bound around the complete circle.
        # Do not cap this count: a cap would silently violate the operator setting.
        count = max(36, int(math.ceil(2.0 * math.pi * radius / spacing)))
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)

        # Validate every route sample before writing any records. A single
        # collision or missing wall hit rejects the entire circle; partial arcs
        # must never be registered as if they were a complete safe route.
        poses = []
        for angle in angles:
            nozzle = center + radius * (
                math.cos(float(angle)) * u + math.sin(float(angle)) * v
            )
            pose = self._interactive_hole_circle_pose(nozzle, axis)
            if pose is None:
                self._interactive_cancel_hole_circle_gesture()
                self._interactive_hole_circle_mode = False
                self.plotter.render()
                return 0
            gun_actors, gun_polydata = self._interactive_build_gun_visual(
                nozzle, pose["spray_direction_world"], render=False
            )
            collision = self._interactive_check_gun_collision(gun_polydata)
            for actor in gun_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            if collision:
                self._interactive_cancel_hole_circle_gesture()
                self._interactive_hole_circle_mode = False
                self.plotter.render()
                return 0
            poses.append(pose)

        group_id = max(
            [int(item.get("group_id", 0)) for item in self._interactive_spray_records],
            default=0,
        ) + 1
        stroke_id = max(
            [int(item.get("stroke_id", -1)) for item in self._interactive_spray_records],
            default=-1,
        ) + 1
        self._interactive_spray_stroke_id = stroke_id
        for pose in poses:
            pose["_is_control_point"] = False
            local = self._interactive_pose_to_product_frame(pose)
            self._interactive_store_record_sample(
                {**pose, "group_id": group_id}, local
            )

        self._interactive_cancel_hole_circle_gesture()
        self._interactive_hole_circle_mode = False
        if poses:
            self._interactive_recorded_replay_timing = None
            self._refresh_interactive_recorded_path_actor()
            self._optimize_interactive_recorded_path()
            self.spray_samples_changed.emit()
        self.plotter.render()
        return len(poses)

    def _interactive_is_postfinish_point_editing(self):
        # An applied side route is already dense/CAD-checked. It can be
        # edited before Finish, provided there is no unsaved drawing.
        side_applied=(getattr(self,"_atx_edit_applied_side",False)
            and not self._interactive_spray_recording
            and not self._interactive_spray_stroke_input_poses
            and not self._interactive_pending_spray_strokes
            and any(r.get("_atx_side_source_group") is not None for r in self._interactive_spray_records))
        return bool(
            (not self._interactive_spray_active or side_applied)
            and self._interactive_spray_records
            and not getattr(self,"_side_compensated_preview",None)
            and not self._interactive_recorded_replay_timer.isActive()
        )

    def _mark_side_edit(self,record):
        if record.get("_atx_side_source_group") is None:return
        for r in self._interactive_spray_records:
            if r.get("group_id")==record.get("group_id"):
                r["_atx_side_edited"]=True
                r.pop("_reachability_status",None)
                r.pop("_fixed_x_dynamic_status",None)
        self._interactive_recorded_replay_timing=None

    def _interactive_record_pose_for_edit(self, record):
        return {
            "nozzle_point_world": np.asarray(
                record["nozzle_point_world"], dtype=np.float64
            ).copy(),
            "surface_point_world": np.asarray(
                record["surface_point_world"], dtype=np.float64
            ).copy(),
            "surface_normal_world": np.asarray(
                record["surface_normal_world"], dtype=np.float64
            ).copy(),
            "spray_direction_world": np.asarray(
                record["spray_direction_world"], dtype=np.float64
            ).copy(),
            "timestamp": float(record.get("timestamp", time.monotonic())),
            "cell_id": int(record.get("face_index", -1)),
            "paintable": True,
        }

    def _interactive_begin_point_edit_mode(self):
        if self._interactive_point_edit_saved_style is not None:
            return
        interactor = self.plotter.iren.interactor
        current_style = interactor.GetInteractorStyle()
        self._interactive_point_edit_saved_style = current_style
        self._interactive_point_edit_saved_style_enabled = bool(
            current_style.GetEnabled()
        ) if current_style is not None else False
        self._interactive_point_edit_input_style = vtkInteractorStyleUser()
        interactor.SetInteractorStyle(self._interactive_point_edit_input_style)
        self._interactive_point_edit_input_style.SetEnabled(1)

    def _interactive_end_point_edit_mode(self):
        saved_style = self._interactive_point_edit_saved_style
        if saved_style is None:
            return
        interactor = self.plotter.iren.interactor
        interactor.SetInteractorStyle(saved_style)
        saved_style.SetEnabled(1 if self._interactive_point_edit_saved_style_enabled else 0)
        self._interactive_point_edit_saved_style = None
        self._interactive_point_edit_input_style = None

    def _interactive_remove_selected_point_visuals(self):
        self._sync_waypoint_angle_controls()
        for actor in getattr(self, "_interactive_spray_edit_gun_actors", []):
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._interactive_spray_edit_gun_actors = []
        for actor in getattr(self, "_interactive_spray_edit_footprint_actors", []):
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._interactive_spray_edit_footprint_actors = []
        marker = getattr(self, "_interactive_spray_edit_marker_actor", None)
        if marker is not None:
            try:
                self.plotter.remove_actor(marker, render=False)
            except Exception:
                pass
        self._interactive_spray_edit_marker_actor = None
        multi_actor = getattr(self, "_interactive_spray_multi_selection_actor", None)
        if multi_actor is not None:
            try:
                self.plotter.remove_actor(multi_actor, render=False)
            except Exception:
                pass
        self._interactive_spray_multi_selection_actor = None

    def _interactive_delete_selected_point(self):
        """Delete the selected recorded spray point and retain an undo snapshot."""
        focus_widget = QApplication.focusWidget()
        if focus_widget is not None and any(
            focus_widget.inherits(class_name)
            for class_name in ("QLineEdit", "QTextEdit", "QPlainTextEdit", "QAbstractSpinBox")
        ):
            return False
        if not self._interactive_is_postfinish_point_editing():
            return False
        records = self._interactive_spray_records
        selected_indices = sorted({
            int(value)
            for value in getattr(
                self, "_interactive_selected_spray_point_indices", set()
            )
            if 0 <= int(value) < len(records)
        })
        if not selected_indices:
            index = self._interactive_selected_spray_point_index
            if index is not None and 0 <= index < len(records):
                selected_indices = [int(index)]
        if not selected_indices:
            return False

        # Store complete records before deleting in descending order so each
        # undo entry retains its original index.
        for index in reversed(selected_indices):
            self._interactive_deleted_point_undo_stack.append({
                "index": int(index),
                "record": copy.deepcopy(records[index]),
            })
            self._mark_side_edit(records[index])
            del records[index]

        deleted_count = len(selected_indices)
        self._interactive_selected_spray_point_index = None
        self._interactive_selected_spray_point_indices = set()
        self._interactive_spray_selection_anchor_index = None
        self._interactive_spray_point_drag_state = None
        self._interactive_remove_selected_point_visuals()

        # A deleted waypoint must disappear from every renderer, not only
        # the finalized route actor. Clear any retained red control-point and
        # smoothed-stroke preview actors before rebuilding the route.
        for preview_group in getattr(
            self, "_interactive_completed_stroke_preview_actors", []
        ):
            self._interactive_remove_preview_actor_group(preview_group)
        self._interactive_completed_stroke_preview_actors = []
        self._interactive_remove_stroke_preview()
        self._interactive_spray_stroke_input_poses = []

        self._interactive_end_point_edit_mode()
        self._interactive_recorded_replay_timing = None
        self._refresh_interactive_recorded_path_actor()
        self._optimize_interactive_recorded_path()
        self._refresh_interactive_recorded_path_actor()
        self.recorded_path_replay_button.setEnabled(len(records) >= 2 and not any(r.get("_atx_side_edited") for r in records))
        self.recorded_path_export_button.setEnabled(bool(records))
        self.recorded_path_status_label.setText(
            f"{deleted_count} POINTS DELETED · {len(records)} POINTS REMAIN"
        )
        self.plotter.render()
        return True

    def _interactive_undo_deleted_point(self):
        """Restore the most recently deleted spray point at its original index."""
        history = getattr(self, "_interactive_deleted_point_undo_stack", [])
        if not history:
            return False
        entry = history.pop()
        index = int(np.clip(entry["index"], 0, len(self._interactive_spray_records)))
        self._interactive_spray_records.insert(
            index, copy.deepcopy(entry["record"])
        )
        self._mark_side_edit(self._interactive_spray_records[index])
        self._interactive_selected_spray_point_index = index
        self._interactive_selected_spray_point_indices = {index}
        self._interactive_spray_selection_anchor_index = index
        self._interactive_spray_point_drag_state = None
        self._interactive_recorded_replay_timing = None
        self._refresh_interactive_recorded_path_actor()
        self._optimize_interactive_recorded_path()
        self._refresh_interactive_recorded_path_actor()
        self.recorded_path_replay_button.setEnabled(
            len(self._interactive_spray_records) >= 2 and not any(r.get("_atx_side_edited") for r in self._interactive_spray_records)
        )
        self.recorded_path_export_button.setEnabled(
            bool(self._interactive_spray_records)
        )
        self._interactive_show_selected_point()
        self.recorded_path_status_label.setText(
            f"POINT RESTORED · {len(self._interactive_spray_records)} POINTS"
        )
        return True

    def _interactive_show_selected_point(self):
        self._interactive_remove_selected_point_visuals()
        index = self._interactive_selected_spray_point_index
        records = self._interactive_spray_records
        selected_indices = sorted({
            int(value)
            for value in getattr(
                self, "_interactive_selected_spray_point_indices", set()
            )
            if 0 <= int(value) < len(records)
        })
        if len(selected_indices) > 1:
            selected_points = np.asarray([
                records[value]["nozzle_point_world"]
                for value in selected_indices
            ], dtype=np.float64)
            diagonal = max(
                float(getattr(self, "_interactive_mesh_diagonal", 0.0)), 1.0
            )
            marker_radius = max(diagonal * 0.004, 0.35)
            marker_cloud = pv.PolyData(selected_points)
            marker_glyph = marker_cloud.glyph(
                geom=pv.Sphere(radius=marker_radius),
                scale=False,
            )
            self._interactive_spray_multi_selection_actor = self.plotter.add_mesh(
                marker_glyph,
                color="#FFD166",
                opacity=0.95,
                lighting=False,
                pickable=False,
            )
        if index is None or index < 0 or index >= len(records):
            self.plotter.render()
            return
        record = records[index]
        nozzle = np.asarray(record["nozzle_point_world"], dtype=np.float64)
        # Point editing keeps only the selected-point marker. The spray-gun
        # body and column remain available during initial route creation, but
        # obscure nearby samples when selecting or dragging recorded points.
        self._interactive_spray_edit_gun_actors = []
        diagonal = max(float(getattr(self, "_interactive_mesh_diagonal", 0.0)), 1.0)
        marker_radius = max(diagonal * 0.006, 0.5)

        # Use three orthogonal dashed great circles as a transparent
        # selection outline. A filled marker would hide the nozzle position
        # and make small translation/angle changes difficult to inspect.
        circle_segments = 48
        dash_period = 4
        dash_segments = 2
        line_points = []
        line_cells = []
        circle_planes = (
            (0, 1),
            (0, 2),
            (1, 2),
        )
        for axis_a, axis_b in circle_planes:
            circle = []
            for segment_index in range(circle_segments):
                angle = 2.0 * math.pi * segment_index / circle_segments
                point = nozzle.copy()
                point[axis_a] += marker_radius * math.cos(angle)
                point[axis_b] += marker_radius * math.sin(angle)
                circle.append(point)
            for segment_index in range(circle_segments):
                if segment_index % dash_period >= dash_segments:
                    continue
                next_index = (segment_index + 1) % circle_segments
                first_id = len(line_points)
                line_points.extend((circle[segment_index], circle[next_index]))
                line_cells.extend((2, first_id, first_id + 1))

        outline = pv.PolyData(np.asarray(line_points, dtype=np.float64))
        outline.lines = np.asarray(line_cells, dtype=np.int64)
        self._interactive_spray_edit_marker_actor = self.plotter.add_mesh(
            outline,
            color="#00E5A8",
            line_width=2.0,
            lighting=False,
            render_lines_as_tubes=False,
            pickable=False,
        )

        # Match the initial spray preview: trace the outer cone generators
        # against the product and draw their first-hit contact boundary.
        # Do not render extracted triangle patches here; their tessellation
        # edges can look jagged or star-shaped on curved CAD surfaces.
        try:
            direction_world = np.asarray(
                record["spray_direction_world"], dtype=np.float64
            )
            direction_world /= max(float(np.linalg.norm(direction_world)), 1e-12)
            transform = self._interactive_spray_transform
            inverse = np.linalg.inv(transform)
            nozzle_local = (
                inverse @ np.append(nozzle, 1.0)
            )[:3]
            axis_local = inverse[:3, :3] @ direction_world
            axis_local /= max(float(np.linalg.norm(axis_local)), 1e-12)

            half_angle = math.radians(
                float(self._interactive_spray_cone_angle_deg)
            ) * 0.5
            standoff = float(np.linalg.norm(
                np.asarray(record["surface_point_world"], dtype=np.float64)
                - nozzle
            ))
            reference_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(reference_axis, axis_local))) > 0.92:
                reference_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            edge_u = np.cross(axis_local, reference_axis)
            edge_u /= max(float(np.linalg.norm(edge_u)), 1e-12)
            edge_v = np.cross(axis_local, edge_u)
            edge_v /= max(float(np.linalg.norm(edge_v)), 1e-12)

            contact_points = []
            contact_distances = []
            edge_ray_count = 144
            # Extend each cone generator well beyond the configured standoff.
            # Hits within the nominal spray distance are emphasized; farther
            # first-hit points visualize the cone's geometric continuation.
            edge_ray_length = (
                standoff / max(math.cos(half_angle), 1e-6)
            ) * 2.5
            for ray_index in range(edge_ray_count):
                phi = 2.0 * math.pi * ray_index / edge_ray_count
                radial = math.cos(phi) * edge_u + math.sin(phi) * edge_v
                edge_direction = (
                    math.cos(half_angle) * axis_local
                    + math.sin(half_angle) * radial
                )
                edge_direction /= max(
                    float(np.linalg.norm(edge_direction)), 1e-12
                )
                endpoint = nozzle_local + edge_direction * edge_ray_length
                intersections = vtkPoints()
                intersected_cells = vtkIdList()
                hit = self._interactive_spray_locator.IntersectWithLine(
                    nozzle_local.tolist(),
                    endpoint.tolist(),
                    intersections,
                    intersected_cells,
                )
                nearest_point = None
                nearest_distance = float("inf")
                if hit and intersections.GetNumberOfPoints() > 0:
                    for hit_index in range(intersections.GetNumberOfPoints()):
                        candidate = np.asarray(
                            intersections.GetPoint(hit_index), dtype=np.float64
                        )
                        distance = float(np.linalg.norm(candidate - nozzle_local))
                        if distance < nearest_distance:
                            nearest_distance = distance
                            nearest_point = candidate
                if nearest_point is None:
                    contact_points.append(None)
                    contact_distances.append(None)
                else:
                    contact_points.append(
                        (transform @ np.append(nearest_point, 1.0))[:3]
                    )
                    contact_distances.append(nearest_distance)

            # Use the same green/yellow/red status colors as the
            # painting-coverage visualization. Color encodes distance from
            # the configured standoff; opacity remains fully opaque.
            distance_bands = (
                (1.05, "#00E676"),  # nominal spray-distance zone
                (1.75, "#FFD740"),  # extended spray zone
                (float("inf"), "#FF5252"),  # far extension
            )
            band_segments = [[] for _ in distance_bands]
            band_triangles = [[] for _ in distance_bands]
            surface_center = np.asarray(
                record["surface_point_world"], dtype=np.float64
            )
            for ray_index in range(edge_ray_count):
                next_index = (ray_index + 1) % edge_ray_count
                first_point = contact_points[ray_index]
                second_point = contact_points[next_index]
                first_distance = contact_distances[ray_index]
                second_distance = contact_distances[next_index]
                if (
                    first_point is None or second_point is None
                    or first_distance is None or second_distance is None
                ):
                    continue
                mean_ratio = (
                    0.5 * (first_distance + second_distance)
                    / max(standoff, 1e-9)
                )
                band_index = next(
                    i for i, (limit, _color) in enumerate(distance_bands)
                    if mean_ratio <= limit
                )
                band_segments[band_index].append((first_point, second_point))
                band_triangles[band_index].append(
                    (surface_center, first_point, second_point)
                )

            # Fill the cone footprint with lightly tinted surface sectors.
            # The matching saturated outline remains visible above each zone.
            for triangles, (_limit, color) in zip(
                band_triangles, distance_bands
            ):
                if not triangles:
                    continue
                fill_points = []
                fill_faces = []
                for center_point, first_point, second_point in triangles:
                    first_id = len(fill_points)
                    fill_points.extend((
                        center_point, first_point, second_point
                    ))
                    fill_faces.extend((3, first_id, first_id + 1, first_id + 2))
                fill_mesh = pv.PolyData(
                    np.asarray(fill_points, dtype=np.float64),
                    np.asarray(fill_faces, dtype=np.int64),
                )
                fill_actor = self.plotter.add_mesh(
                    fill_mesh,
                    color=color,
                    opacity=0.20,
                    lighting=False,
                    show_edges=False,
                    pickable=False,
                )
                self._interactive_spray_edit_footprint_actors.append(
                    fill_actor
                )

            for segments, (_limit, color) in zip(
                band_segments, distance_bands
            ):
                if not segments:
                    continue
                contact_boundary = self._build_line_polydata(segments)
                if contact_boundary is None:
                    continue
                boundary_actor = self.plotter.add_mesh(
                    contact_boundary,
                    color=color,
                    opacity=1.0,
                    line_width=2.5,
                    lighting=False,
                    pickable=False,
                )
                self._interactive_spray_edit_footprint_actors.append(
                    boundary_actor
                )
        except Exception as exc:
            print(
                "[POINT EDIT FOOTPRINT WARNING] "
                f"{type(exc).__name__}: {exc}"
            )
        self.plotter.render()

    def _build_waypoint_selector_panel(self):
        panel = QFrame()
        panel.setObjectName("WaypointSelectorPanel")
        panel.setStyleSheet("""
            QFrame#WaypointSelectorPanel {
                background: #14232D;
                border: 1px solid #344B58;
                border-radius: 6px;
            }
            QFrame#WaypointSelectorPanel QLabel {
                color: #8EADBC;
                font-size: 9px;
                font-weight: 800;
            }
            QFrame#WaypointSelectorPanel QSpinBox {
                background: #1C303B;
                color: #EAF4F8;
                border: 1px solid #405B69;
                border-radius: 4px;
                padding: 3px 5px;
                min-height: 23px;
            }
        """)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(9, 7, 9, 7)
        layout.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(8)
        layout.addLayout(row)
        row.addWidget(QLabel("WAYPOINT"))
        self.interactive_waypoint_index_spin = QSpinBox()
        self.interactive_waypoint_index_spin.setRange(0, 0)
        self.interactive_waypoint_index_spin.setValue(0)
        self.interactive_waypoint_index_spin.setSpecialValueText("—")
        self.interactive_waypoint_index_spin.setPrefix("# ")
        self.interactive_waypoint_index_spin.setToolTip(
            "Shows the selected waypoint number. Enter a number and press Enter "
            "to select that waypoint in the 3D view."
        )
        self.interactive_waypoint_index_spin.setFixedWidth(110)
        self.interactive_waypoint_index_spin.editingFinished.connect(
            self._select_interactive_waypoint_from_input
        )
        row.addWidget(self.interactive_waypoint_index_spin)
        row.addStretch(1)

        # Precise angle editing is independent of mouse/VTK button delivery.
        angle_controls = QWidget(panel)
        angle_layout = QVBoxLayout(angle_controls)
        angle_layout.setContentsMargins(0, 2, 0, 0)
        angle_layout.setSpacing(5)
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("NOZZLE ANGLE STEP"))
        self.interactive_waypoint_angle_step = QDoubleSpinBox()
        self.interactive_waypoint_angle_step.setRange(0.1, 45.0)
        self.interactive_waypoint_angle_step.setDecimals(1)
        self.interactive_waypoint_angle_step.setSingleStep(0.5)
        self.interactive_waypoint_angle_step.setValue(5.0)
        self.interactive_waypoint_angle_step.setSuffix("°")
        step_row.addWidget(self.interactive_waypoint_angle_step)
        angle_layout.addLayout(step_row)
        for axis, commands in (
            ("Yaw", ((-1, 0), (1, 0))),
            ("Pitch", ((0, -1), (0, 1))),
        ):
            buttons = QHBoxLayout()
            for (yaw, pitch), sign in zip(commands, ("−", "+")):
                button = QPushButton(f"{axis} {sign}")
                button.setToolTip(
                    "Rotate only the selected waypoint nozzle about its fixed position. "
                    "Re-analyse the edited route before execution."
                )
                button.clicked.connect(
                    lambda checked=False, y=yaw, p=pitch:
                    self._interactive_step_waypoint_angle(y, p)
                )
                buttons.addWidget(button)
            angle_layout.addLayout(buttons)
        angle_controls.setToolTip(
            "Select one finalized spray waypoint to adjust its yaw or pitch."
        )
        angle_controls.setEnabled(False)
        self._interactive_waypoint_angle_controls = angle_controls
        layout.addWidget(angle_controls)

        self.transfer_preview_status_label = QLabel(
            "SPRAY-OFF TRANSFERS: generated automatically after FINISH SPRAY PATH.")
        self.transfer_preview_status_label.setWordWrap(True)
        layout.addWidget(self.transfer_preview_status_label)
        return panel

    def _sync_interactive_waypoint_index_input(self):
        widget = getattr(self, "interactive_waypoint_index_spin", None)
        if widget is None:
            return
        records = self._interactive_spray_records
        selected = self._interactive_selected_spray_point_index
        widget.blockSignals(True)
        widget.setRange(0, len(records))
        widget.setValue(
            selected + 1
            if selected is not None and 0 <= selected < len(records)
            else 0
        )
        widget.blockSignals(False)
        self._sync_waypoint_angle_controls()

    def _select_interactive_waypoint_from_input(self):
        widget = getattr(self, "interactive_waypoint_index_spin", None)
        if widget is None:
            return
        waypoint_number = int(widget.value())
        records = self._interactive_spray_records
        if (
            waypoint_number < 1
            or waypoint_number > len(records)
            or not self._interactive_is_postfinish_point_editing()
        ):
            self._sync_interactive_waypoint_index_input()
            return

        point_index = waypoint_number - 1
        self._interactive_selected_spray_point_index = point_index
        self._interactive_selected_spray_point_indices = {point_index}
        self._interactive_spray_selection_anchor_index = point_index
        self._interactive_spray_point_drag_state = None
        self._interactive_begin_point_edit_mode()
        record = records[point_index]
        self._interactive_spray_standoff = float(np.linalg.norm(
            np.asarray(record["surface_point_world"], dtype=np.float64)
            - np.asarray(record["nozzle_point_world"], dtype=np.float64)
        ))
        self._sync_interactive_waypoint_index_input()
        self._interactive_show_selected_point()

    def _interactive_update_selected_record(self, pose):
        index = self._interactive_selected_spray_point_index
        if index is None or index < 0 or index >= len(self._interactive_spray_records):
            return False
        direction = np.asarray(pose["spray_direction_world"], dtype=np.float64)
        direction_length = float(np.linalg.norm(direction))
        if not np.isfinite(direction_length) or direction_length <= 1e-12:
            return False
        direction = direction / direction_length
        nozzle = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
        surface = np.asarray(pose["surface_point_world"], dtype=np.float64)
        normal = np.asarray(pose["surface_normal_world"], dtype=np.float64)
        normal_length = float(np.linalg.norm(normal))
        if (
            nozzle.shape != (3,) or surface.shape != (3,) or normal.shape != (3,)
            or not np.all(np.isfinite(nozzle))
            or not np.all(np.isfinite(surface))
            or not np.all(np.isfinite(normal))
            or normal_length <= 1e-12
        ):
            return False
        normal /= normal_length
        updated_pose = {
            "nozzle_point_world": nozzle.copy(),
            "surface_point_world": surface.copy(),
            "surface_normal_world": normal.copy(),
            "spray_direction_world": direction.copy(),
        }
        local = self._interactive_pose_to_product_frame(updated_pose)
        record = self._interactive_spray_records[index]
        self._mark_side_edit(record)
        previous_control_pose = {
            "nozzle_point_world": np.asarray(
                record["nozzle_point_world"], dtype=np.float64
            ).copy(),
            "surface_point_world": np.asarray(
                record["surface_point_world"], dtype=np.float64
            ).copy(),
            "surface_normal_world": np.asarray(
                record["surface_normal_world"], dtype=np.float64
            ).copy(),
            "spray_direction_world": np.asarray(
                record["spray_direction_world"], dtype=np.float64
            ).copy(),
        }
        record["nozzle_point_world"] = nozzle.copy()
        record["surface_point_world"] = surface.copy()
        record["surface_normal_world"] = normal.copy()
        record["spray_direction_world"] = direction.copy()
        record["nozzle_point_product"] = local["nozzle_point"].copy()
        record["surface_point_product"] = local["surface_point"].copy()
        record["surface_normal_product"] = local["surface_normal"].copy()
        record["spray_direction_product"] = local["spray_direction"].copy()
        record["quaternion_product_xyzw"] = local["quaternion_xyzw"].copy()
        if (
            bool(record.get("_is_control_point", False))
            and record.get("_control_group_id") is not None
            and int(record["_control_group_id"]) in getattr(
                self, "_interactive_route_control_groups", {}
            )
        ):
            self._interactive_selected_control_point_index = int(
                record.get("_control_point_index", -1)
            )
            self._interactive_selected_control_group_id = int(
                record["_control_group_id"]
            )
            self._interactive_preview_control_point_deformation(
                index, previous_control_pose, record
            )
            pending = getattr(self, "_interactive_pending_control_group_ids", set())
            pending.add(int(record["_control_group_id"]))
            self._interactive_pending_control_group_ids = pending
        self._interactive_spray_latest_pose = self._interactive_record_pose_for_edit(record)
        self._interactive_spray_standoff = float(np.linalg.norm(surface - nozzle))
        mm_factor = float(self._get_source_mm_factor() or 1.0)
        self.working_distance_spin.blockSignals(True)
        self.working_distance_spin.setValue(self._interactive_spray_standoff * mm_factor)
        self.working_distance_spin.blockSignals(False)
        self._refresh_interactive_recorded_path_actor()
        self._interactive_show_selected_point()
        return True

    @staticmethod
    def _interactive_spray_group_rotation_matrix(direction, yaw_deg, pitch_deg):
        """Build the same ordered yaw/pitch rotation used by the spray editor."""
        axis = np.asarray(direction, dtype=np.float64).copy()
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        yaw = math.radians(float(yaw_deg))
        pitch = math.radians(float(pitch_deg))
        if abs(yaw) < 1e-12 and abs(pitch) < 1e-12:
            return np.eye(3, dtype=np.float64)

        reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(reference, axis))) > 0.92:
            reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        yaw_axis = np.cross(reference, axis)
        yaw_axis /= max(float(np.linalg.norm(yaw_axis)), 1e-12)
        pitch_axis = np.cross(axis, yaw_axis)
        pitch_axis /= max(float(np.linalg.norm(pitch_axis)), 1e-12)

        yaw_rotation = Rotation.from_rotvec(yaw_axis * yaw).as_matrix()
        rotated_pitch_axis = yaw_rotation @ pitch_axis
        pitch_rotation = Rotation.from_rotvec(
            rotated_pitch_axis * pitch
        ).as_matrix()
        return pitch_rotation @ yaw_rotation

    def _interactive_update_selected_records(self, pose_updates):
        """Apply world poses to all selected records and refresh the route once."""
        records = self._interactive_spray_records
        valid_updates = {}
        for raw_index, pose in pose_updates.items():
            index = int(raw_index)
            if index < 0 or index >= len(records):
                continue
            nozzle = np.asarray(pose["nozzle_point_world"], dtype=np.float64)
            surface = np.asarray(pose["surface_point_world"], dtype=np.float64)
            normal = np.asarray(pose["surface_normal_world"], dtype=np.float64)
            direction = np.asarray(pose["spray_direction_world"], dtype=np.float64)
            normal_length = float(np.linalg.norm(normal))
            direction_length = float(np.linalg.norm(direction))
            if (
                nozzle.shape != (3,) or surface.shape != (3,)
                or normal.shape != (3,) or direction.shape != (3,)
                or not np.all(np.isfinite(nozzle))
                or not np.all(np.isfinite(surface))
                or not np.all(np.isfinite(normal))
                or not np.all(np.isfinite(direction))
                or normal_length <= 1e-12 or direction_length <= 1e-12
            ):
                continue
            valid_updates[index] = {
                "nozzle_point_world": nozzle.copy(),
                "surface_point_world": surface.copy(),
                "surface_normal_world": normal / normal_length,
                "spray_direction_world": direction / direction_length,
            }

        if not valid_updates:
            return False

        for index, pose in valid_updates.items():
            local = self._interactive_pose_to_product_frame(pose)
            record = records[index]
            self._mark_side_edit(record)
            record["nozzle_point_world"] = pose["nozzle_point_world"].copy()
            record["surface_point_world"] = pose["surface_point_world"].copy()
            record["surface_normal_world"] = pose["surface_normal_world"].copy()
            record["spray_direction_world"] = pose["spray_direction_world"].copy()
            record["nozzle_point_product"] = local["nozzle_point"].copy()
            record["surface_point_product"] = local["surface_point"].copy()
            record["surface_normal_product"] = local["surface_normal"].copy()
            record["spray_direction_product"] = local["spray_direction"].copy()
            record["quaternion_product_xyzw"] = local["quaternion_xyzw"].copy()
            if (
                bool(record.get("_is_control_point", False))
                and record.get("_control_group_id") is not None
                and int(record["_control_group_id"]) in getattr(
                    self, "_interactive_route_control_groups", {}
                )
            ):
                pending = getattr(
                    self, "_interactive_pending_control_group_ids", set()
                )
                pending.add(int(record["_control_group_id"]))
                self._interactive_pending_control_group_ids = pending
        primary_index = self._interactive_selected_spray_point_index
        if primary_index not in valid_updates:
            primary_index = min(valid_updates)
        primary_record = records[primary_index]
        if (
            bool(primary_record.get("_is_control_point", False))
            and primary_record.get("_control_group_id") is not None
        ):
            self._interactive_selected_control_point_index = int(
                primary_record.get("_control_point_index", -1)
            )
            self._interactive_selected_control_group_id = int(
                primary_record["_control_group_id"]
            )
        else:
            self._interactive_selected_control_point_index = None
            self._interactive_selected_control_group_id = None
        self._interactive_spray_latest_pose = self._interactive_record_pose_for_edit(
            primary_record
        )
        self._interactive_spray_standoff = float(np.linalg.norm(
            np.asarray(primary_record["surface_point_world"], dtype=np.float64)
            - np.asarray(primary_record["nozzle_point_world"], dtype=np.float64)
        ))
        mm_factor = float(self._get_source_mm_factor() or 1.0)
        self.working_distance_spin.blockSignals(True)
        self.working_distance_spin.setValue(self._interactive_spray_standoff * mm_factor)
        self.working_distance_spin.blockSignals(False)
        self._refresh_interactive_recorded_path_actor()
        self._interactive_show_selected_point()
        return True

    def _interactive_preview_control_point_deformation(
        self, control_index, old_pose, updated_record
    ):
        """Move nearby interpolated samples smoothly while a control point is dragged."""
        group_id = updated_record.get("_control_group_id")
        if group_id is None:
            return
        records = self._interactive_spray_records
        stroke_id = int(updated_record.get("stroke_id", -1))
        group_indices = [
            index for index, item in enumerate(records)
            if (
                int(item.get("group_id", -1)) == int(group_id)
                and int(item.get("stroke_id", -1)) == stroke_id
            )
        ]
        control_indices = [
            index for index in group_indices
            if bool(records[index].get("_is_control_point", False))
        ]
        if control_index not in control_indices:
            return
        control_position = control_indices.index(control_index)
        previous_index = (
            control_indices[control_position - 1]
            if control_position > 0 else None
        )
        next_index = (
            control_indices[control_position + 1]
            if control_position + 1 < len(control_indices) else None
        )

        old_nozzle = old_pose["nozzle_point_world"]
        old_surface = old_pose["surface_point_world"]
        old_direction = old_pose["spray_direction_world"]
        new_nozzle = np.asarray(
            updated_record["nozzle_point_world"], dtype=np.float64
        )
        new_surface = np.asarray(
            updated_record["surface_point_world"], dtype=np.float64
        )
        new_direction = np.asarray(
            updated_record["spray_direction_world"], dtype=np.float64
        )
        delta_nozzle = new_nozzle - old_nozzle
        delta_surface = new_surface - old_surface

        new_normal = np.asarray(
            updated_record["surface_normal_world"], dtype=np.float64
        )
        for sample_index in group_indices:
            sample = records[sample_index]
            if bool(sample.get("_is_control_point", False)):
                continue
            weight = 0.0
            if previous_index is not None and previous_index < sample_index < control_index:
                weight = float(
                    (sample_index - previous_index)
                    / max(control_index - previous_index, 1)
                )
            elif next_index is not None and control_index < sample_index < next_index:
                weight = float(
                    (next_index - sample_index)
                    / max(next_index - control_index, 1)
                )
            if weight <= 0.0:
                continue

            sample_nozzle = (
                np.asarray(sample["nozzle_point_world"], dtype=np.float64)
                + delta_nozzle * weight
            )
            sample_surface = (
                np.asarray(sample["surface_point_world"], dtype=np.float64)
                + delta_surface * weight
            )
            sample_direction = (
                np.asarray(sample["spray_direction_world"], dtype=np.float64)
                * (1.0 - weight)
                + new_direction * weight
            )
            sample_direction /= max(float(np.linalg.norm(sample_direction)), 1e-12)
            sample_normal = (
                np.asarray(sample["surface_normal_world"], dtype=np.float64)
                * (1.0 - weight)
                + new_normal * weight
            )
            sample_normal /= max(float(np.linalg.norm(sample_normal)), 1e-12)
            local = self._interactive_pose_to_product_frame({
                "nozzle_point_world": sample_nozzle,
                "surface_point_world": sample_surface,
                "surface_normal_world": sample_normal,
                "spray_direction_world": sample_direction,
            })
            sample["nozzle_point_world"] = sample_nozzle
            sample["surface_point_world"] = sample_surface
            sample["surface_normal_world"] = sample_normal
            sample["spray_direction_world"] = sample_direction
            sample["nozzle_point_product"] = local["nozzle_point"].copy()
            sample["surface_point_product"] = local["surface_point"].copy()
            sample["surface_normal_product"] = local["surface_normal"].copy()
            sample["spray_direction_product"] = local["spray_direction"].copy()
            sample["quaternion_product_xyzw"] = local["quaternion_xyzw"].copy()

    def _interactive_commit_pending_control_groups(self):
        """Commit live control-point deformation without rebuilding the spline."""
        pending = set(getattr(
            self, "_interactive_pending_control_group_ids", set()
        ))
        self._interactive_pending_control_group_ids = set()
        if not pending:
            return False

        raw_groups = getattr(self, "_interactive_route_control_groups", {})
        records = self._interactive_spray_records
        changed = False
        for group_id in pending:
            raw_controls = raw_groups.get(int(group_id))
            if not raw_controls:
                continue
            raw_by_index = {
                int(item["_control_point_index"]): item
                for item in raw_controls
                if item.get("_control_point_index") is not None
                and not item.get("_stroke_break", False)
            }
            for record in records:
                if (
                    int(record.get("group_id", -1)) != int(group_id)
                    or not bool(record.get("_is_control_point", False))
                    or record.get("_control_point_index") is None
                ):
                    continue
                raw_pose = raw_by_index.get(int(record["_control_point_index"]))
                if raw_pose is None:
                    continue
                for key in (
                    "nozzle_point_world", "surface_point_world",
                    "surface_normal_world", "spray_direction_world",
                ):
                    raw_pose[key] = np.asarray(record[key], dtype=np.float64).copy()
                raw_pose["timestamp"] = float(record.get("timestamp", time.monotonic()))
                raw_pose["cell_id"] = int(record.get("face_index", -1))
                raw_pose["group_id"] = int(group_id)
                changed = True

        return changed

    def _interactive_rebuild_pending_control_groups(self):
        """Recompute interpolation after original control points have been edited."""
        pending = sorted(getattr(
            self, "_interactive_pending_control_group_ids", set()
        ))
        self._interactive_pending_control_group_ids = set()
        if not pending:
            return False

        changed = False
        for group_id in pending:
            raw_controls = getattr(
                self, "_interactive_route_control_groups", {}
            ).get(int(group_id))
            if not raw_controls:
                continue
            records = self._interactive_spray_records
            group_indices = [
                index for index, item in enumerate(records)
                if int(item.get("group_id", -1)) == int(group_id)
            ]
            if not group_indices:
                continue

            raw_by_index = {
                int(item["_control_point_index"]): item
                for item in raw_controls
                if item.get("_control_point_index") is not None
                and not item.get("_stroke_break", False)
            }
            for record_index in group_indices:
                record = records[record_index]
                control_index = record.get("_control_point_index")
                if (
                    not bool(record.get("_is_control_point", False))
                    or control_index is None
                    or int(control_index) not in raw_by_index
                ):
                    continue
                raw_pose = raw_by_index[int(control_index)]
                for key in (
                    "nozzle_point_world", "surface_point_world",
                    "surface_normal_world", "spray_direction_world",
                ):
                    raw_pose[key] = np.asarray(record[key], dtype=np.float64).copy()
                raw_pose["timestamp"] = float(record.get("timestamp", time.monotonic()))
                raw_pose["cell_id"] = int(record.get("face_index", -1))
                raw_pose["group_id"] = int(group_id)

            first_index = min(group_indices)
            last_index = max(group_indices)
            old_group_records = records[first_index:last_index + 1]
            if any(
                int(item.get("group_id", -1)) != int(group_id)
                for item in old_group_records
            ):
                continue
            old_stroke_ids = sorted({
                int(item["stroke_id"]) for item in old_group_records
            })
            if not old_stroke_ids:
                continue
            old_min_stroke = old_stroke_ids[0]
            old_max_stroke = old_stroke_ids[-1]
            old_stroke_count = len(old_stroke_ids)
            repeat_count = int(old_group_records[0].get("_repeat_count", 1))

            before = records[:first_index]
            after = records[last_index + 1:]
            original_records = self._interactive_spray_records
            original_timestamp = self._interactive_spray_start_timestamp
            original_stroke_id = self._interactive_spray_stroke_id
            self._interactive_spray_records = []
            self._interactive_spray_start_timestamp = original_timestamp
            self._interactive_spray_stroke_id = old_min_stroke
            try:
                self._interactive_finalize_smoothed_spray_stroke(
                    raw_poses=raw_controls,
                    refresh_actor=False,
                    group_id=int(group_id),
                )
                rebuilt_records = list(self._interactive_spray_records)
            except Exception as exc:
                print(
                    "[CONTROL POINT REBUILD WARNING] "
                    f"{type(exc).__name__}: {exc}"
                )
                rebuilt_records = []
            finally:
                self._interactive_spray_records = original_records
                self._interactive_spray_start_timestamp = original_timestamp
                self._interactive_spray_stroke_id = original_stroke_id

            if not rebuilt_records:
                continue
            for item in rebuilt_records:
                item["_repeat_count"] = repeat_count

            new_stroke_ids = sorted({
                int(item["stroke_id"]) for item in rebuilt_records
            })
            stroke_delta = len(new_stroke_ids) - old_stroke_count
            if stroke_delta:
                for item in after:
                    if int(item["stroke_id"]) > old_max_stroke:
                        item["stroke_id"] = int(item["stroke_id"]) + stroke_delta

            self._interactive_spray_records = (
                before + rebuilt_records + after
            )
            self._interactive_spray_stroke_id = max(
                [int(item["stroke_id"]) for item in self._interactive_spray_records],
                default=-1,
            )
            self._interactive_recorded_replay_timing = None

            selected_control_index = None
            selected_record = self._interactive_spray_records
            is_active_selection_group = (
                int(getattr(self, "_interactive_selected_control_group_id", -1))
                == int(group_id)
            )
            for index, item in enumerate(selected_record):
                if (
                    int(item.get("group_id", -1)) == int(group_id)
                    and bool(item.get("_is_control_point", False))
                    and item.get("_control_point_index") is not None
                    and int(item["_control_point_index"]) in raw_by_index
                ):
                    if (
                        int(item["_control_point_index"])
                        == int(getattr(self, "_interactive_selected_control_point_index", -1))
                    ):
                        selected_control_index = index
                        break
            if selected_control_index is None and is_active_selection_group:
                selected_control_index = next((
                    index for index, item in enumerate(selected_record)
                    if int(item.get("group_id", -1)) == int(group_id)
                    and bool(item.get("_is_control_point", False))
                ), None)
            if selected_control_index is not None and is_active_selection_group:
                self._interactive_selected_spray_point_index = selected_control_index
                self._interactive_selected_spray_point_indices = {
                    selected_control_index
                }
                self._interactive_spray_selection_anchor_index = selected_control_index
            changed = True

        if changed:
            self._sync_interactive_waypoint_index_input()
            self._refresh_interactive_recorded_path_actor()
            self._interactive_show_selected_point()
            self.spray_samples_changed.emit()
        return changed

    def _interactive_display_ray_plane_hit(self, x, y, plane_point, plane_normal):
        renderer = self.plotter.renderer
        world_points = []
        for depth in (0.0, 1.0):
            renderer.SetDisplayPoint(float(x), float(y), depth)
            renderer.DisplayToWorld()
            homogeneous = np.asarray(renderer.GetWorldPoint(), dtype=np.float64)
            if homogeneous.shape != (4,) or abs(float(homogeneous[3])) <= 1e-12:
                return None
            world_points.append(homogeneous[:3] / homogeneous[3])
        near, far = world_points
        ray = far - near
        denominator = float(np.dot(ray, plane_normal))
        if abs(denominator) <= 1e-10:
            return None
        fraction = float(np.dot(plane_point - near, plane_normal) / denominator)
        if not np.isfinite(fraction):
            return None
        hit = near + ray * fraction
        return hit if np.all(np.isfinite(hit)) else None

    def _on_interactive_spray_edit_left_press(self, interactor, event):
        if not self._interactive_is_postfinish_point_editing():
            return
        actor = self._interactive_spray_points_actor
        if actor is None:
            return
        x, y = interactor.GetEventPosition()

        # Select by the nearest projected recorded nozzle point, not by an
        # exact VTK point hit. The generous screen-space radius makes the
        # visible marker area easy to click without selecting nearby geometry.
        renderer = self.plotter.renderer
        pointer = np.asarray([float(x), float(y)], dtype=np.float64)
        projected_points = []
        for candidate_index, candidate in enumerate(self._interactive_spray_records):
            point = np.asarray(
                candidate["nozzle_point_world"], dtype=np.float64
            )
            renderer.SetWorldPoint(
                float(point[0]), float(point[1]), float(point[2]), 1.0
            )
            renderer.WorldToDisplay()
            display_point = np.asarray(
                renderer.GetDisplayPoint(), dtype=np.float64
            )
            pixel_distance = float(np.linalg.norm(display_point[:2] - pointer))
            # Larger original control markers receive a proportionally larger
            # hit target, while the smaller interpolated markers remain easy
            # to select when the cursor is centered on them.
            hit_priority = pixel_distance / (
                1.45 if bool(candidate.get("_is_control_point", True)) else 1.0
            )
            projected_points.append((
                hit_priority,
                pixel_distance,
                candidate_index,
                display_point[2],
            ))
        if not projected_points:
            return
        _hit_priority, pixel_distance, point_index, display_depth = min(
            projected_points, key=lambda item: item[0]
        )
        if (
            not np.isfinite(pixel_distance)
            or pixel_distance > 18.0
            or not np.isfinite(display_depth)
            or display_depth < 0.0
            or display_depth > 1.0
        ):
            if not interactor.GetShiftKey():
                self._interactive_selected_spray_point_index = None
                self._interactive_selected_spray_point_indices = set()
                self._interactive_spray_selection_anchor_index = None
                self._interactive_spray_point_drag_state = None
                self._sync_interactive_waypoint_index_input()
                self._interactive_remove_selected_point_visuals()
                self._interactive_end_point_edit_mode()
            return

        shift_pressed = bool(interactor.GetShiftKey())
        if shift_pressed:
            anchor = self._interactive_spray_selection_anchor_index
            if anchor is None or not 0 <= int(anchor) < len(self._interactive_spray_records):
                anchor = self._interactive_selected_spray_point_index
            if anchor is None:
                anchor = point_index
                self._interactive_spray_selection_anchor_index = point_index
            low, high = sorted((int(anchor), int(point_index)))
            self._interactive_selected_spray_point_indices = set(
                range(low, high + 1)
            )
            self._interactive_selected_spray_point_index = point_index
            self._interactive_spray_point_drag_state = None
            self._sync_interactive_waypoint_index_input()
            self._interactive_show_selected_point()
            self.recorded_path_status_label.setText(
                f"{len(self._interactive_selected_spray_point_indices)} WAYPOINTS SELECTED"
            )
            return 1

        existing_selection = {
            int(value)
            for value in getattr(
                self, "_interactive_selected_spray_point_indices", set()
            )
            if 0 <= int(value) < len(self._interactive_spray_records)
        }
        clicked_record = self._interactive_spray_records[point_index]
        clicked_is_control = bool(
            clicked_record.get("_is_control_point", True)
        )
        preserve_multi_selection = (
            clicked_is_control
            and len(existing_selection) > 1
            and point_index in existing_selection
        )
        if not preserve_multi_selection:
            self._interactive_spray_selection_anchor_index = point_index
            self._interactive_selected_spray_point_indices = {point_index}
        self._interactive_selected_spray_point_index = point_index
        self._sync_interactive_waypoint_index_input()
        self._interactive_begin_point_edit_mode()
        record = self._interactive_spray_records[point_index]
        if (
            clicked_is_control
            and record.get("_control_point_index") is not None
            and record.get("_control_group_id") is not None
        ):
            self._interactive_selected_control_point_index = int(
                record["_control_point_index"]
            )
            self._interactive_selected_control_group_id = int(
                record["_control_group_id"]
            )
        else:
            self._interactive_selected_control_point_index = None
            self._interactive_selected_control_group_id = None
        pose = self._interactive_record_pose_for_edit(record)
        direction = pose["spray_direction_world"]
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        plane_point = pose["nozzle_point_world"].copy()
        pointer_hit = self._interactive_display_ray_plane_hit(
            x, y, plane_point, direction
        )
        self._interactive_spray_point_drag_state = None
        if pointer_hit is not None:
            if preserve_multi_selection:
                selected_indices = sorted(existing_selection)
                start_poses = {
                    index: self._interactive_record_pose_for_edit(
                        self._interactive_spray_records[index]
                    )
                    for index in selected_indices
                }
                self._interactive_spray_point_drag_state = {
                    "plane_point": plane_point,
                    "plane_normal": direction.copy(),
                    "pointer_start": pointer_hit.copy(),
                    "selected_indices": tuple(selected_indices),
                    "start_poses": start_poses,
                }
            else:
                self._interactive_spray_point_drag_state = {
                    "plane_point": plane_point,
                    "plane_normal": direction.copy(),
                    "pointer_start": pointer_hit.copy(),
                    "nozzle_start": pose["nozzle_point_world"].copy(),
                    "surface_start": pose["surface_point_world"].copy(),
                    "normal_start": pose["surface_normal_world"].copy(),
                    "direction_start": direction.copy(),
                }
        self._interactive_spray_standoff = float(np.linalg.norm(
            pose["surface_point_world"] - pose["nozzle_point_world"]
        ))
        self._interactive_show_selected_point()
        return 1

    def _on_interactive_spray_edit_left_release(self, interactor, event):
        if self._interactive_spray_point_drag_state is None:
            return
        self._interactive_spray_point_drag_state = None
        self._interactive_commit_pending_control_groups()
        self._optimize_interactive_recorded_path(refresh_actor=False)
        self.spray_samples_changed.emit()
        self._interactive_show_selected_point()
        return 1

    def _interactive_update_selected_point_drag(self, interactor):
        state = self._interactive_spray_point_drag_state
        if state is None:
            return
        x, y = interactor.GetEventPosition()
        pointer_now = self._interactive_display_ray_plane_hit(
            x, y, state["plane_point"], state["plane_normal"]
        )
        if pointer_now is None:
            return
        delta = pointer_now - state["pointer_start"]
        selected_indices = state.get("selected_indices")
        if selected_indices:
            pose_updates = {}
            for index in selected_indices:
                start_pose = state["start_poses"][index]
                pose_updates[index] = {
                    "nozzle_point_world": start_pose["nozzle_point_world"] + delta,
                    "surface_point_world": start_pose["surface_point_world"] + delta,
                    "surface_normal_world": start_pose["surface_normal_world"].copy(),
                    "spray_direction_world": start_pose["spray_direction_world"].copy(),
                }
            self._interactive_update_selected_records(pose_updates)
            return

        pose = {
            "nozzle_point_world": state["nozzle_start"] + delta,
            "surface_point_world": state["surface_start"] + delta,
            "surface_normal_world": state["normal_start"].copy(),
            "spray_direction_world": state["direction_start"].copy(),
        }
        self._interactive_update_selected_record(pose)

    def _interactive_can_step_waypoint_angle(self):
        if not self._interactive_is_postfinish_point_editing():
            return False
        index = self._interactive_selected_spray_point_index
        records = self._interactive_spray_records
        if index is None or not 0 <= index < len(records):
            return False
        selected = getattr(self, "_interactive_selected_spray_point_indices", set())
        return len(selected) <= 1 and bool(
            records[index].get("spray_on", int(records[index]["stroke_id"]) >= 0)
        )

    def _sync_waypoint_angle_controls(self):
        controls = getattr(self, "_interactive_waypoint_angle_controls", None)
        if controls is not None:
            controls.setEnabled(self._interactive_can_step_waypoint_angle())

    def _interactive_step_waypoint_angle(self, yaw_sign, pitch_sign):
        """Apply an incremental angle to one selected, finalized spray pose."""
        if not self._interactive_can_step_waypoint_angle():
            return False
        step = float(self.interactive_waypoint_angle_step.value())
        if not np.isfinite(step) or not 0.1 <= step <= 45.0:
            return False
        index = self._interactive_selected_spray_point_index
        pose = self._interactive_record_pose_for_edit(self._interactive_spray_records[index])
        nozzle = pose["nozzle_point_world"]
        distance = float(np.linalg.norm(pose["surface_point_world"] - nozzle))
        direction = self._interactive_rotate_spray_direction(
            pose["spray_direction_world"], yaw_sign * step, pitch_sign * step
        )
        pose["spray_direction_world"] = direction
        pose["surface_point_world"] = nozzle + direction * distance
        if not self._interactive_update_selected_record(pose):
            return False
        self._interactive_commit_pending_control_groups()
        self._optimize_interactive_recorded_path(refresh_actor=False)
        self.spray_samples_changed.emit()
        return True

    def _interactive_begin_waypoint_angle_drag(self, position):
        """Anchor a finalized waypoint rotation, including zero-gap hole poses."""
        index = self._interactive_selected_spray_point_index
        records = self._interactive_spray_records
        if not self._interactive_is_postfinish_point_editing() or (
            index is None or not 0 <= index < len(records)
        ):
            return False
        if not bool(records[index].get("spray_on", int(records[index]["stroke_id"]) >= 0)):
            return False
        pose = self._interactive_record_pose_for_edit(records[index])
        distance_source = float(np.linalg.norm(
            pose["surface_point_world"] - pose["nozzle_point_world"]
        ))
        if not np.isfinite(distance_source):
            return False
        # A hole insertion waypoint uses a reference plane at its TCP. A
        # zero reference gap must not prevent rotation of its spray axis.
        self._interactive_spray_standoff = distance_source
        mm_factor = float(self._get_source_mm_factor() or 1.0)
        self.working_distance_spin.blockSignals(True)
        self.working_distance_spin.setValue(distance_source * mm_factor)
        self.working_distance_spin.blockSignals(False)
        self._interactive_spray_angle_x_deg = 0.0
        self._interactive_spray_angle_y_deg = 0.0
        selected_indices = sorted({
            int(value)
            for value in getattr(
                self, "_interactive_selected_spray_point_indices", set()
            )
            if 0 <= int(value) < len(records)
        })
        if len(selected_indices) > 1:
            group_start_poses = {
                selected_index: self._interactive_record_pose_for_edit(records[selected_index])
                for selected_index in selected_indices
            }
            group_center = np.mean(np.asarray([
                group_start_poses[i]["nozzle_point_world"] for i in selected_indices
            ], dtype=np.float64), axis=0)
            pose["angle_pivot_world"] = group_center.copy()
            pose["group_records_start"] = group_start_poses
        else:
            pose["angle_pivot_world"] = pose["nozzle_point_world"].copy()
        self._interactive_spray_angle_anchor_pose = pose
        self._interactive_spray_point_drag_state = None
        self._interactive_begin_point_edit_mode()
        self._interactive_spray_angle_dragging = True
        self._interactive_spray_angle_last_position = tuple(int(v) for v in position)
        return True

    def _interactive_finish_waypoint_angle_drag(self):
        """Commit a single middle-button gesture exactly once."""
        if not self._interactive_spray_angle_dragging:
            return False
        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_anchor_pose = None
        self._interactive_commit_pending_control_groups()
        self._optimize_interactive_recorded_path(refresh_actor=False)
        self.spray_samples_changed.emit()
        self._interactive_show_selected_point()
        return True

    def _on_interactive_spray_middle_press(self, interactor, event):
        """Begin a middle-button drag to tilt the spray axis."""
        if self._interactive_is_postfinish_point_editing():
            if self._interactive_begin_waypoint_angle_drag(interactor.GetEventPosition()):
                return 1
            return
        if (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return
        self._interactive_spray_angle_dragging = True
        self._interactive_spray_angle_last_position = tuple(
            int(value) for value in interactor.GetEventPosition()
        )
        # Capture a stable face normal once. Subsequent middle-drag events
        # must not repick or repeat the mesh-wide planar-face estimate.
        anchor = self._interactive_pick_surface_pose(
            *self._interactive_spray_angle_last_position,
            estimate_planar=True,
        )
        if anchor is None:
            anchor = self._interactive_spray_latest_pose
        self._interactive_spray_angle_anchor_pose = None
        if anchor is not None:
            anchor_pose = {
                key: (value.copy() if isinstance(value, np.ndarray) else value)
                for key, value in anchor.items()
            }
            nozzle = np.asarray(
                anchor_pose["nozzle_point_world"], dtype=np.float64
            )
            direction = np.asarray(
                anchor_pose["spray_direction_world"], dtype=np.float64
            )
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            plane_point = np.asarray(
                anchor_pose["surface_point_world"], dtype=np.float64
            )
            plane_normal = np.asarray(
                anchor_pose["surface_normal_world"], dtype=np.float64
            )
            plane_normal /= max(float(np.linalg.norm(plane_normal)), 1e-12)
            denominator = float(np.dot(direction, plane_normal))
            if abs(denominator) > 1e-8:
                ray_distance = float(
                    np.dot(plane_point - nozzle, plane_normal) / denominator
                )
                if ray_distance > 0.0 and np.isfinite(ray_distance):
                    anchor_pose["angle_pivot_world"] = (
                        nozzle + direction * ray_distance
                    )
                    self._interactive_spray_angle_anchor_pose = anchor_pose
        # Angle adjustment is a positioning gesture, never a paint stroke.
        self._interactive_spray_recording = False
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None

    def _on_interactive_spray_middle_release(self, interactor, event):
        if self._interactive_is_postfinish_point_editing() and self._interactive_spray_angle_dragging:
            self._interactive_finish_waypoint_angle_drag()
            return 1
        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_anchor_pose = None

        # Lock the adjusted direction after the gesture. Subsequent cursor
        # picks may move the surface target, but must not replace this axis
        # with the normal of whichever face happens to be under the pointer.
        latest = self._interactive_spray_latest_pose
        if latest is not None:
            direction = np.asarray(
                latest["spray_direction_world"], dtype=np.float64
            ).copy()
            length = float(np.linalg.norm(direction))
            if np.isfinite(length) and length > 1e-12:
                self._interactive_spray_locked_direction_world = direction / length

    def _interactive_lock_spray_direction_from_pose(self, pose):
        """Freeze the current nozzle axis for the duration of a paint stroke."""
        if pose is None:
            return
        # A manually adjusted direction already locked by middle-button release
        # takes precedence. Otherwise capture the current preview direction at
        # the instant the operator starts spraying.
        if self._interactive_spray_locked_direction_world is not None:
            return
        direction = np.asarray(
            pose["spray_direction_world"], dtype=np.float64
        ).copy()
        length = float(np.linalg.norm(direction))
        if np.isfinite(length) and length > 1e-12:
            self._interactive_spray_locked_direction_world = direction / length

    def _interactive_apply_locked_spray_direction(self, pose):
        """Keep the chosen spray axis while moving the target over new faces."""
        locked = self._interactive_spray_locked_direction_world
        if pose is None or locked is None:
            return pose
        direction = np.asarray(locked, dtype=np.float64).copy()
        length = float(np.linalg.norm(direction))
        if not np.isfinite(length) or length <= 1e-12:
            return pose
        direction /= length

        updated = {
            key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in pose.items()
        }
        surface_point = np.asarray(
            updated["surface_point_world"], dtype=np.float64
        )
        # Keep the picked surface point on the cone centerline at the current
        # working distance, without changing the locked spray orientation.
        updated["spray_direction_world"] = direction
        updated["nozzle_point_world"] = (
            surface_point - direction * float(self._interactive_spray_standoff)
        )
        updated["timestamp"] = time.monotonic()
        return updated

    def _rotate_spray_axis_from_middle_drag(self, interactor):
        self._interactive_rotate_from_pointer(interactor.GetEventPosition())

    def _interactive_rotate_from_pointer(self, position):
        current = tuple(int(value) for value in position)
        previous = self._interactive_spray_angle_last_position
        self._interactive_spray_angle_last_position = current
        if previous is None:
            return
        dx = current[0] - previous[0]
        dy = current[1] - previous[1]
        if dx == 0 and dy == 0:
            return

        # Match the screen drag axes to the observed tool motion:
        # horizontal drag changes the left/right tilt; vertical drag changes
        # the up/down tilt. The pose helper maps angle_x to pitch and angle_y
        # to yaw, so these accumulators are intentionally crossed here.
        sensitivity = 0.20
        self._interactive_spray_angle_x_deg = float(np.clip(
            self._interactive_spray_angle_x_deg - dx * sensitivity,
            -45.0, 45.0,
        ))
        self._interactive_spray_angle_y_deg = float(np.clip(
            self._interactive_spray_angle_y_deg - dy * sensitivity,
            -45.0, 45.0,
        ))

        anchor = self._interactive_spray_angle_anchor_pose
        if anchor is None:
            return

        rotated_direction = self._interactive_rotate_spray_direction(
            anchor["spray_direction_world"],
            self._interactive_spray_angle_y_deg,
            self._interactive_spray_angle_x_deg,
        )
        distance_source = float(self._interactive_spray_standoff)
        pose = {
            key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in anchor.items()
            if key != "angle_pivot_world"
        }
        if self._interactive_is_postfinish_point_editing():
            group_start_poses = anchor.get("group_records_start")
            if group_start_poses:
                rotation_matrix = self._interactive_spray_group_rotation_matrix(
                    anchor["spray_direction_world"],
                    self._interactive_spray_angle_y_deg,
                    self._interactive_spray_angle_x_deg,
                )
                group_center = np.asarray(
                    anchor["angle_pivot_world"], dtype=np.float64
                )
                pose_updates = {}
                for selected_index, start_pose in group_start_poses.items():
                    original_nozzle = np.asarray(
                        start_pose["nozzle_point_world"], dtype=np.float64
                    )
                    original_surface = np.asarray(
                        start_pose["surface_point_world"], dtype=np.float64
                    )
                    new_nozzle = (
                        group_center
                        + rotation_matrix @ (original_nozzle - group_center)
                    )
                    pose_updates[selected_index] = {
                        "nozzle_point_world": new_nozzle,
                        "surface_point_world": (
                            new_nozzle
                            + rotation_matrix @ (original_surface - original_nozzle)
                        ),
                        "surface_normal_world": (
                            rotation_matrix @ start_pose["surface_normal_world"]
                        ),
                        "spray_direction_world": (
                            rotation_matrix @ start_pose["spray_direction_world"]
                        ),
                    }
                self._interactive_update_selected_records(pose_updates)
                return

            # Keep a single selected nozzle/trajectory point fixed. Only its
            # surface aim point moves along the newly rotated spray axis.
            fixed_nozzle = np.asarray(
                anchor["angle_pivot_world"], dtype=np.float64
            ).copy()
            pose["nozzle_point_world"] = fixed_nozzle
            pose["surface_point_world"] = (
                fixed_nozzle + rotated_direction * distance_source
            )
        else:
            # During initial route creation, retain the original surface
            # intersection pivot behavior.
            pivot = np.asarray(
                anchor["angle_pivot_world"], dtype=np.float64
            )
            pose["surface_point_world"] = pivot.copy()
            pose["nozzle_point_world"] = (
                pivot - rotated_direction * distance_source
            )
        pose["spray_direction_world"] = rotated_direction
        pose["timestamp"] = time.monotonic()
        if self._interactive_is_postfinish_point_editing():
            self._interactive_update_selected_record(pose)
        else:
            self._interactive_update_cursor(pose)

    def _on_interactive_spray_wheel(self, interactor, event):
        """Adjust spray working distance instead of zooming during SPRAY mode.

        Wheel up increases the nozzle-to-surface distance and wheel down
        decreases it. The value is clamped to the configured minimum and
        maximum limits. The current cursor pose is recomputed immediately,
        so the nozzle moves even when the mouse cursor itself is stationary.
        """
        editing_selected_point = bool(
            self._interactive_is_postfinish_point_editing()
            and self._interactive_selected_spray_point_index is not None
            and 0 <= self._interactive_selected_spray_point_index < len(self._interactive_spray_records)
        )
        if not editing_selected_point and (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return

        event_name = str(event)
        if "Forward" in event_name:
            delta_mm = INTERACTIVE_SPRAY_WHEEL_STEP_MM
        elif "Backward" in event_name:
            delta_mm = -INTERACTIVE_SPRAY_WHEEL_STEP_MM
        else:
            return

        if editing_selected_point:
            index = self._interactive_selected_spray_point_index
            if index is None or index < 0 or index >= len(self._interactive_spray_records):
                return
            selected_pose = self._interactive_record_pose_for_edit(
                self._interactive_spray_records[index]
            )
            current_mm = float(np.linalg.norm(
                selected_pose["surface_point_world"] - selected_pose["nozzle_point_world"]
            ) * float(self._get_source_mm_factor() or 1.0))
        elif self._interactive_hole_circle_mode:
            # In H mode the wheel inserts/retracts the single spray point
            # along the detected bore axis. Translate the nozzle and target
            # equally so the spray working distance remains unchanged. Wheel-down advances into the bore.
            pose = self._interactive_spray_latest_pose
            if pose is None:
                self.plotter.render()
                return
            updated_pose = {
                key: (value.copy() if isinstance(value, np.ndarray) else value)
                for key, value in pose.items()
            }
            nozzle = np.asarray(
                updated_pose["nozzle_point_world"], dtype=np.float64
            )
            direction = np.asarray(
                updated_pose["spray_direction_world"], dtype=np.float64
            )
            direction_length = float(np.linalg.norm(direction))
            if direction_length <= 1e-12:
                return
            direction /= direction_length
            hole = self._interactive_nearest_hole_candidate(nozzle)
            travel_axis = (
                np.asarray(hole["axis_world"], dtype=np.float64)
                if hole is not None else direction.copy()
            )
            travel_axis /= max(float(np.linalg.norm(travel_axis)), 1e-12)
            if float(np.dot(travel_axis, direction)) < 0.0:
                travel_axis *= -1.0
            mm_factor = max(float(self._get_source_mm_factor() or 1.0), 1e-12)
            # Forward wheel = retract; backward wheel = advance into the hole.
            travel_source = (
                -INTERACTIVE_SPRAY_WHEEL_STEP_MM / mm_factor
                if "Forward" in event_name
                else INTERACTIVE_SPRAY_WHEEL_STEP_MM / mm_factor
            )
            translation = travel_axis * travel_source
            updated_pose["nozzle_point_world"] = nozzle + translation
            updated_pose["surface_point_world"] = (
                np.asarray(updated_pose["surface_point_world"], dtype=np.float64)
                + translation
            )
            updated_pose["timestamp"] = time.monotonic()
            # Wheel movement deliberately changes the insertion depth. Move
            # the fixed click plane with the nozzle along the bore axis.
            entry_value = getattr(
                self, "_interactive_hole_entry_point_world", None
            )
            axis_value = getattr(
                self, "_interactive_hole_entry_axis_world", None
            )
            if entry_value is not None and axis_value is not None:
                entry = np.asarray(entry_value, dtype=np.float64)
                axis = np.asarray(axis_value, dtype=np.float64)
                axis /= max(float(np.linalg.norm(axis)), 1e-12)
                depth = float(np.dot(
                    updated_pose["nozzle_point_world"] - entry, axis
                ))
                self._interactive_hole_route_plane_point_world = (
                    entry + depth * axis
                ).copy()
                self._emit_hole_insertion_depth()
            self._interactive_update_cursor(updated_pose)
            # Circle generation is explicit (G key), not timer-driven.
            return
        else:
            current_mm = float(self.working_distance_spin.value())
        target_mm = float(np.clip(
            current_mm + delta_mm,
            INTERACTIVE_SPRAY_MIN_STANDOFF_MM,
            INTERACTIVE_SPRAY_MAX_STANDOFF_MM,
        ))

        if abs(target_mm - current_mm) <= 1e-9:
            return

        self.working_distance_spin.setValue(target_mm)
        if editing_selected_point:
            distance_source = target_mm / max(float(self._get_source_mm_factor() or 1.0), 1e-12)
            selected_pose["nozzle_point_world"] = (
                selected_pose["surface_point_world"]
                - selected_pose["spray_direction_world"] * distance_source
            )
            self._interactive_update_selected_record(selected_pose)
            self._interactive_commit_pending_control_groups()
            self._optimize_interactive_recorded_path(refresh_actor=False)
            self.spray_samples_changed.emit()
            return 1

        # A distance change is a deliberate discontinuity in nozzle position.
        # Do not integrate the interval before/after the wheel movement as one
        # continuous paint-deposition step.
        if self._interactive_spray_recording:
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
    
        pose = self._interactive_spray_latest_pose
        if pose is not None:
            # Recompute the nozzle from the fixed surface hit and the newly
            # selected stand-off. This is essential in hole mode: wheel-down
            # must physically advance the nozzle along the face normal.
            updated_pose = dict(pose)
            distance_source = target_mm / max(
                float(self._get_source_mm_factor() or 1.0), 1e-12
            )
            updated_pose["nozzle_point_world"] = (
                np.asarray(updated_pose["surface_point_world"], dtype=np.float64)
                - np.asarray(updated_pose["spray_direction_world"], dtype=np.float64)
                * distance_source
            )
            self._interactive_update_cursor(updated_pose)
        else:
            self.plotter.render()

    def _on_interactive_spray_mouse_move(self, interactor, event):
        if (
            self._interactive_hole_circle_mode
            and self._interactive_hole_circle_drawing
            and not self._interactive_hole_circle_auto_generated
            and self._interactive_spray_active
            and self._interactive_spray_mode == "spray"
        ):
            # VTK MouseMoveEvent is not guaranteed to expose Qt's global
            # QApplication.mouseButtons() state. On some PyVista/Qt
            # combinations it reports no pressed button during a real drag,
            # which finalized the circle on the very first move before any
            # green preview could be drawn. The VTK LeftButtonReleaseEvent
            # observer is the authoritative end of this gesture.
            self._interactive_update_hole_circle_from_mouse(interactor)
            return
        if self._interactive_is_postfinish_point_editing():
            if self._interactive_spray_angle_dragging:
                # The press/release stream owns the gesture. Some Qt/VTK
                # combinations report a false global middle-button state.
                self._rotate_spray_axis_from_middle_drag(interactor)
                return
            if self._interactive_spray_point_drag_state is not None:
                if bool(QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
                    self._interactive_update_selected_point_drag(interactor)
                else:
                    self._interactive_spray_point_drag_state = None
                    self._interactive_commit_pending_control_groups()
                    self._optimize_interactive_recorded_path(refresh_actor=False)
                return
        if (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return

        # Middle-drag exclusively controls spray direction.
        if self._interactive_spray_angle_dragging:
            if not bool(QApplication.mouseButtons() & Qt.MouseButton.MiddleButton):
                self._interactive_spray_angle_dragging = False
                self._interactive_spray_angle_last_position = None
            else:
                self._rotate_spray_axis_from_middle_drag(interactor)
                return

        # Qt's global button state is the fallback source of truth. Some
        # PyVista/VTK integrations do not reliably deliver VTK button-press
        # observers after the interactor style is replaced. Detect the held
        # left button here as well, so the first drag sample starts a stroke.
        left_button_held = bool(
            QApplication.mouseButtons() & Qt.MouseButton.LeftButton
        )
        if self._interactive_spray_recording and not left_button_held:
            self._interactive_spray_recording = False
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
    
        x, y = interactor.GetEventPosition()
        if self._interactive_hole_circle_mode:
            # Keep the cursor on the selected bore axis at the wheel-adjusted
            # insertion depth. Mouse clicks use this same plane for waypoints.
            pose = self._interactive_pick_hole_route_pose(x, y)
            if pose is not None:
                self._interactive_update_cursor(pose)
            else:
                self._interactive_remove_live_actors()
                self._interactive_spray_latest_pose = None
                self._interactive_update_surface_angle_indicator(None)
                self.plotter.render()
            return
        pose = self._interactive_pick_surface_pose(x, y)
        if pose is None:
            self._interactive_remove_live_actors()
            self._interactive_spray_latest_pose = None
            self._interactive_update_surface_angle_indicator(None)
            # In route mode, a surface hole is not an end to the mouse stroke.
            # Keep the last valid control points so the smooth curve bridges it.
            if not (
                getattr(self, "_interactive_route_generation_only", False)
                and left_button_held
            ):
                self._interactive_spray_recording = False
            self.plotter.render()
            return
        if not bool(pose.get("paintable", True)):
            self._interactive_update_surface_angle_indicator(None)
            if (
                getattr(self, "_interactive_route_generation_only", False)
                and self._interactive_spray_recording
            ):
                # An explicitly excluded face is a real route break, unlike a
                # geometric hole. Preserve earlier points and start a new run
                # after the pointer leaves the excluded region.
                self._interactive_spray_stroke_input_poses.append(
                    {"_stroke_break": True}
                )
                self._interactive_spray_last_deposition_timestamp = None
                self._interactive_spray_previous_nozzle_world = None
                return
            self._interactive_spray_recording = False
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            return

        route_only = bool(getattr(self, "_interactive_route_generation_only", False))
        if (
            left_button_held
            and not self._interactive_spray_recording
            and not route_only
        ):
            self._interactive_begin_spray_stroke()

        if self._interactive_spray_recording:
            self._interactive_lock_spray_direction_from_pose(pose)
        pose = self._interactive_apply_locked_spray_direction(pose)
        # Once the left button is held, the spray axis is frozen from the
        # stroke-start pose and is independent of every subsequently picked
        # face normal. Only the target point translates with the cursor.
        self._interactive_update_cursor(pose)

    def _interactive_remove_preview_actor_group(self, preview_group):
        """Remove all VTK actors that make up one temporary route preview."""
        if preview_group is None:
            return
        actors = (
            preview_group
            if isinstance(preview_group, (tuple, list))
            else (preview_group,)
        )
        for actor in actors:
            if actor is None:
                continue
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass

    def _interactive_remove_stroke_preview(self):
        actors = (
            getattr(self, "_interactive_spray_stroke_preview_actor", None),
            getattr(self, "_interactive_spray_stroke_control_actor", None),
            *getattr(self, "_interactive_spray_stroke_preview_extra_actors", []),
        )
        self._interactive_remove_preview_actor_group(actors)
        self._interactive_spray_stroke_preview_actor = None
        self._interactive_spray_stroke_control_actor = None
        self._interactive_spray_stroke_preview_extra_actors = []

    def _interactive_refresh_stroke_preview(self):
        """Show clicked control points and their smoothed connecting preview."""
        from core.waypoint_display import UNANALYZED_COLOR,ROUTE_LINE_COLOR
        self._interactive_remove_stroke_preview()
        raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
        if not getattr(self, "_interactive_route_generation_only", False):
            return

        raw_segments = []
        current_raw = []
        for item in raw:
            if item.get("_stroke_break", False):
                if current_raw:
                    raw_segments.append(current_raw)
                current_raw = []
                continue
            current_raw.append(item)
        if current_raw:
            raw_segments.append(current_raw)
        if not raw_segments:
            return

        curve_segments = []
        curve_segment_raw_poses = []
        control_points = []
        for raw_segment in raw_segments:
            control = [
                np.asarray(item["surface_point_world"], dtype=np.float64)
                for item in raw_segment
            ]
            control_points.extend(control)
            if len(control) < 2:
                continue

            curve = []
            for index in range(len(control) - 1):
                p0 = control[max(index - 1, 0)]
                p1 = control[index]
                p2 = control[index + 1]
                p3 = control[min(index + 2, len(control) - 1)]
                # Keep preview computation bounded; final CAD projection and
                # exact fixed-spacing sampling happen only on FINISH.
                count = int(np.clip(
                    math.ceil(
                        np.linalg.norm(p2 - p1)
                        / max(float(self._interactive_spray_sampling_spacing), 1e-4)
                    ),
                    4,
                    12,
                ))
                for step in range(count):
                    curve.append(self._interactive_catmull_rom_point(
                        p0, p1, p2, p3, float(step) / float(count)
                    ))
            curve.append(control[-1])
            curve_segments.append(np.asarray(curve, dtype=np.float64))
            curve_segment_raw_poses.append(raw_segment)

        # Show every operator-clicked control point immediately, including
        # the first click and isolated points on either side of a stroke break.
        if control_points:
            control_array = np.asarray(control_points, dtype=np.float64)
            # Pixel-sized markers remain legible regardless of the CAD source
            # unit, zoom level, or product dimensions.
            self._interactive_spray_stroke_control_actor = self.plotter.add_points(
                control_array,
                color=UNANALYZED_COLOR,
                point_size=8.0,
                render_points_as_spheres=True,
                opacity=1.0,
                lighting=False,
                pickable=False,
            )

        # Keep arrows for manually clicked control poses; interpolated arrows
        # are appended after the preview samples have been generated.
        arrow_points = []
        arrow_directions = []
        for raw_segment in raw_segments:
            for item in raw_segment:
                direction = np.asarray(
                    item.get("spray_direction_world", []), dtype=np.float64
                )
                nozzle = np.asarray(
                    item.get("nozzle_point_world", []), dtype=np.float64
                )
                if (
                    direction.shape == (3,)
                    and nozzle.shape == (3,)
                    and np.all(np.isfinite(direction))
                    and np.all(np.isfinite(nozzle))
                    and np.linalg.norm(direction) > 1e-12
                ):
                    arrow_points.append(nozzle)
                    arrow_directions.append(
                        direction / np.linalg.norm(direction)
                    )

        # A single clicked point has a marker but correctly has no connecting line.
        if not curve_segments:
            return

        line_actors = []
        interpolated_preview_points = []
        sample_spacing = max(
            float(self._interactive_spray_sampling_spacing), 1e-4
        )
        for segment_index, segment in enumerate(curve_segments):
            raw_segment = curve_segment_raw_poses[segment_index]
            segment_lengths = np.linalg.norm(np.diff(segment, axis=0), axis=1)
            cumulative_distance = np.concatenate((
                np.asarray([0.0], dtype=np.float64),
                np.cumsum(segment_lengths),
            ))
            total_distance = float(cumulative_distance[-1])
            if total_distance > 1e-12:
                sample_distances = np.arange(
                    0.0, total_distance, sample_spacing, dtype=np.float64
                )
                if (
                    not len(sample_distances)
                    or total_distance - sample_distances[-1] > 1e-8
                ):
                    sample_distances = np.append(
                        sample_distances, total_distance
                    )
                else:
                    sample_distances[-1] = total_distance
                sample_progress = sample_distances / total_distance
                interpolated_preview_points.extend(
                    np.column_stack([
                        np.interp(
                            sample_distances, cumulative_distance, segment[:, axis]
                        )
                        for axis in range(3)
                    ])
                )

                # Interpolate nozzle positions and spray directions at every
                # generated route sample so every preview point has a matching
                # spray-direction arrow.
                control_surface = np.asarray(
                    [item["surface_point_world"] for item in raw_segment],
                    dtype=np.float64,
                )
                control_nozzles = np.asarray(
                    [item["nozzle_point_world"] for item in raw_segment],
                    dtype=np.float64,
                )
                control_directions = np.asarray(
                    [item["spray_direction_world"] for item in raw_segment],
                    dtype=np.float64,
                )
                control_lengths = np.linalg.norm(
                    np.diff(control_surface, axis=0), axis=1
                )
                control_distance = np.concatenate((
                    np.asarray([0.0], dtype=np.float64),
                    np.cumsum(control_lengths),
                ))
                if control_distance[-1] > 1e-12:
                    control_progress = control_distance / control_distance[-1]
                    interpolated_nozzles = np.column_stack([
                        np.interp(
                            sample_progress, control_progress,
                            control_nozzles[:, axis],
                        )
                        for axis in range(3)
                    ])
                    interpolated_directions = np.column_stack([
                        np.interp(
                            sample_progress, control_progress,
                            control_directions[:, axis],
                        )
                        for axis in range(3)
                    ])
                    direction_lengths = np.linalg.norm(
                        interpolated_directions, axis=1
                    )
                    valid = direction_lengths > 1e-12
                    interpolated_directions[valid] /= direction_lengths[valid, None]
                    arrow_points.extend(interpolated_nozzles[valid].tolist())
                    arrow_directions.extend(interpolated_directions[valid].tolist())
            path = pv.PolyData(segment)
            path.lines = np.asarray(
                [len(segment), *range(len(segment))], dtype=np.int64
            )
            actor = self.plotter.add_mesh(
                path,
                color=ROUTE_LINE_COLOR,
                line_width=4.5,
                lighting=False,
                pickable=False,
            )
            line_actors.append(actor)

        if arrow_points:
            arrow_data = pv.PolyData(np.asarray(arrow_points, dtype=np.float64))
            arrow_data["spray_direction"] = np.asarray(
                arrow_directions, dtype=np.float64
            )
            arrow_length = max(
                float(self._interactive_spray_sampling_spacing) * 3.0,
                2.0,
            )
            arrow_mesh = arrow_data.glyph(
                orient="spray_direction",
                scale=False,
                geom=pv.Arrow(
                    scale=arrow_length,
                    tip_length=0.35,
                    tip_radius=0.14,
                    shaft_radius=0.045,
                ),
            )
            arrow_actor = self.plotter.add_mesh(
                arrow_mesh,
                color=UNANALYZED_COLOR,
                lighting=False,
                pickable=False,
            )
            self._interactive_spray_stroke_preview_extra_actors.append(
                arrow_actor
            )

        if interpolated_preview_points:
            preview_sample_data = pv.PolyData(
                np.asarray(interpolated_preview_points, dtype=np.float64)
            )
            sample_actor = self.plotter.add_mesh(
                preview_sample_data,
                color=UNANALYZED_COLOR,
                point_size=4.0,
                render_points_as_spheres=True,
                opacity=0.95,
                lighting=False,
                pickable=False,
            )
            line_actors.append(sample_actor)

        if line_actors:
            self._interactive_spray_stroke_preview_actor = line_actors[0]
            self._interactive_spray_stroke_preview_extra_actors.extend(
                line_actors[1:]
            )

    def _interactive_project_smoothed_surface_point(
        self, point_world, inverse_transform=None, normal_inverse_transpose=None
    ):
        """Project a smoothed world-space curve point back onto the CAD surface."""
        if self._interactive_spray_surface is None or self.current_mesh is None:
            return None
        inverse = (
            np.linalg.inv(self._interactive_spray_transform)
            if inverse_transform is None else inverse_transform
        )
        point_local = (inverse @ np.append(
            np.asarray(point_world, dtype=np.float64), 1.0
        ))[:3]
        try:
            cell_id, closest_local = self._interactive_spray_surface.find_closest_cell(
                point_local, return_closest_point=True
            )
            cell_id = int(np.asarray(cell_id).reshape(-1)[0])
            closest_local = np.asarray(closest_local, dtype=np.float64).reshape(3)
        except (AttributeError, TypeError, ValueError, IndexError):
            return None
        if (
            cell_id < 0
            or cell_id >= len(self.current_mesh.faces)
            or not np.all(np.isfinite(closest_local))
        ):
            return None

        surface_world = (
            self._interactive_spray_transform[:3, :3] @ closest_local
            + self._interactive_spray_transform[:3, 3]
        )
        normal_source = (
            self._interactive_mesh_face_normals
            if self._interactive_mesh_face_normals is not None
            else np.asarray(self.current_mesh.face_normals, dtype=np.float64)
        )
        normal_local = self._interactive_stable_planar_normal_local(
            cell_id, closest_local, np.asarray(normal_source[cell_id], dtype=np.float64)
        )
        if normal_inverse_transpose is None:
            transform = self._actor_matrix_array()
            try:
                normal_inverse_transpose = np.linalg.inv(
                    transform[:3, :3]
                ).T
            except np.linalg.LinAlgError:
                return None
        normal_world = normal_inverse_transpose @ normal_local
        normal_length = float(np.linalg.norm(normal_world))
        if not np.isfinite(normal_length) or normal_length <= 1e-12:
            return None
        normal_world /= normal_length
        excluded = self._interactive_spray_excluded_face_mask
        paintable = not (
            excluded is not None
            and cell_id < len(excluded)
            and bool(excluded[cell_id])
        )
        return {
            "surface_point_world": surface_world,
            "surface_normal_world": normal_world,
            "cell_id": cell_id,
            "paintable": paintable,
        }

    @staticmethod
    def _interactive_fit_closed_circle(points, spacing):
        """Fit a 3D circle only when the drawn stroke is clearly closed and planar."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 10:
            return None
        if not np.all(np.isfinite(points)):
            return None

        centered = points - np.mean(points, axis=0)
        try:
            _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            return None
        if len(singular_values) < 2 or singular_values[1] <= 1e-10:
            return None

        normal = vt[-1]
        axis_u = vt[0]
        axis_v = np.cross(normal, axis_u)
        axis_v_length = float(np.linalg.norm(axis_v))
        if axis_v_length <= 1e-10:
            return None
        axis_v /= axis_v_length
        origin = np.mean(points, axis=0)
        local_x = centered @ axis_u
        local_y = centered @ axis_v

        # Algebraic least-squares circle fit in the best-fit plane.
        matrix = np.column_stack((local_x, local_y, np.ones(len(points))))
        target = -(local_x * local_x + local_y * local_y)
        try:
            coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if rank < 3:
            return None
        center_x = -0.5 * float(coefficients[0])
        center_y = -0.5 * float(coefficients[1])
        radius_squared = (
            center_x * center_x + center_y * center_y - float(coefficients[2])
        )
        if not np.isfinite(radius_squared) or radius_squared <= 0.0:
            return None
        radius = math.sqrt(radius_squared)
        if radius < max(float(spacing) * 2.0, 1e-6):
            return None

        radial = np.sqrt(
            (local_x - center_x) ** 2 + (local_y - center_y) ** 2
        )
        radial_error = np.abs(radial - radius)
        plane_error = np.abs(centered @ normal)
        if float(np.sqrt(np.mean(radial_error ** 2))) > radius * 0.07:
            return None
        if float(np.max(radial_error)) > radius * 0.18:
            return None
        if float(np.sqrt(np.mean(plane_error ** 2))) > max(
            radius * 0.025, float(spacing) * 0.5
        ):
            return None

        # A circle must return close to its starting point and cover almost
        # one full revolution in the actual drawing order.
        closure = float(np.linalg.norm(points[-1] - points[0]))
        if closure > max(radius * 0.25, float(spacing) * 2.5):
            return None
        angles = np.unwrap(np.arctan2(
            local_y - center_y, local_x - center_x
        ))
        angle_steps = np.diff(angles)
        meaningful = angle_steps[np.abs(angle_steps) > 1e-4]
        if len(meaningful) < 8:
            return None
        direction = 1.0 if float(np.sum(meaningful)) >= 0.0 else -1.0
        directed_steps = meaningful * direction
        consistent = float(np.count_nonzero(directed_steps > -0.08)) / len(
            directed_steps
        )
        if consistent < 0.82 or abs(float(np.sum(meaningful))) < math.radians(300.0):
            return None

        center_world = origin + center_x * axis_u + center_y * axis_v
        circumference = 2.0 * math.pi * radius
        # Dense analytic samples keep the subsequent surface projection close
        # to the fitted circle; final route samples are still spaced separately.
        sample_count = max(
            48, int(math.ceil(circumference / max(float(spacing) * 0.20, 1e-6)))
        )
        sample_angles = np.linspace(
            float(angles[0]), float(angles[0]) + direction * 2.0 * math.pi,
            sample_count + 1,
        )
        circle_points = (
            center_world[None, :]
            + radius * np.cos(sample_angles)[:, None] * axis_u[None, :]
            + radius * np.sin(sample_angles)[:, None] * axis_v[None, :]
        )
        # Use one shared endpoint coordinate, not two nearly equal values
        # from floating-point sin/cos evaluation, for a watertight loop.
        circle_points[-1] = circle_points[0]
        return {
            "points": circle_points,
            "center": center_world,
            "radius": radius,
            "normal": normal,
        }

    def _interactive_catmull_rom_point(self, p0, p1, p2, p3, t):
        """Evaluate one uniform Catmull-Rom segment for a smooth mouse path."""
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            2.0 * p1
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    def _interactive_finalize_smoothed_spray_stroke(
        self, raw_poses=None, refresh_actor=True, group_id=None
    ):
        """Finalize one queued stroke; expensive projection/collision work is deferred to FINISH."""
        if raw_poses is None:
            raw = list(getattr(self, "_interactive_spray_stroke_input_poses", []))
            self._interactive_spray_stroke_input_poses = []
        else:
            raw = list(raw_poses)
        self._interactive_remove_stroke_preview()
        if not raw:
            return 0
        for control_index, raw_pose in enumerate(raw):
            if raw_pose.get("_stroke_break", False):
                continue
            raw_pose.setdefault("_control_point_index", control_index)
            if group_id is not None:
                raw_pose["_control_group_id"] = int(group_id)

        spacing = max(float(self._interactive_spray_sampling_spacing), 1e-6)
        direction = np.asarray(
            raw[0]["spray_direction_world"], dtype=np.float64
        )
        direction_length = float(np.linalg.norm(direction))
        if not np.isfinite(direction_length) or direction_length <= 1e-12:
            return 0
        direction /= direction_length

        # Explicit Stage 2 excluded faces split a stroke. A failed/far surface
        # projection is treated as a hole and retained in the same trajectory
        # plane, so it does not split the route.
        raw_segments = []
        current_raw_segment = []
        for item in raw:
            if item.get("_stroke_break", False):
                if current_raw_segment:
                    raw_segments.append(current_raw_segment)
                    current_raw_segment = []
                continue
            current_raw_segment.append(item)
        if current_raw_segment:
            raw_segments.append(current_raw_segment)

        dense = []
        hole_tolerance = max(spacing * 0.02, 1e-5)
        projection_inverse = np.linalg.inv(self._interactive_spray_transform)
        try:
            normal_inverse_transpose = np.linalg.inv(
                self._actor_matrix_array()[:3, :3]
            ).T
        except np.linalg.LinAlgError:
            return 0
        for raw_segment_index, raw_segment in enumerate(raw_segments):
            if raw_segment_index:
                dense.append(None)  # Explicit excluded-region boundary.
            original_control = [
                np.asarray(item["surface_point_world"], dtype=np.float64)
                for item in raw_segment
            ]
            original_control_array = np.asarray(
                original_control, dtype=np.float64
            )
            circle_fit = self._interactive_fit_closed_circle(
                original_control, spacing
            )
            if circle_fit is not None:
                control = circle_fit["points"]
                # Carry nearby measured surface metadata onto the analytic
                # circle samples; the points themselves remain on the fitted
                # geometric circle before projection back onto the CAD.
                circle_metadata = []
                for circle_point in control:
                    offsets = original_control_array - circle_point
                    nearest_index = int(np.argmin(np.einsum(
                        "ij,ij->i", offsets, offsets
                    )))
                    circle_metadata.append(raw_segment[nearest_index])
                curve_kind = "FITTED_CLOSED_CIRCLE"
            else:
                control = original_control
                circle_metadata = raw_segment
                curve_kind = "CATMULL_ROM"

            def append_curve_sample(curve_point, first_raw, second_raw, t):
                timestamp = (
                    float(first_raw["timestamp"]) * (1.0 - t)
                    + float(second_raw["timestamp"]) * t
                )
                normal = (
                    np.asarray(first_raw["surface_normal_world"], dtype=np.float64)
                    * (1.0 - t)
                    + np.asarray(second_raw["surface_normal_world"], dtype=np.float64)
                    * t
                )
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-12:
                    normal = np.asarray(
                        first_raw["surface_normal_world"], dtype=np.float64
                    )
                    normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-12:
                    return
                normal /= normal_length
                spray_direction = (
                    np.asarray(first_raw["spray_direction_world"], dtype=np.float64)
                    * (1.0 - t)
                    + np.asarray(second_raw["spray_direction_world"], dtype=np.float64)
                    * t
                )
                direction_length = float(np.linalg.norm(spray_direction))
                if direction_length <= 1e-12:
                    spray_direction = np.asarray(
                        first_raw["spray_direction_world"], dtype=np.float64
                    )
                    direction_length = float(np.linalg.norm(spray_direction))
                if direction_length <= 1e-12:
                    return
                spray_direction /= direction_length
                first_standoff = float(np.linalg.norm(
                    np.asarray(first_raw["surface_point_world"], dtype=np.float64)
                    - np.asarray(first_raw["nozzle_point_world"], dtype=np.float64)
                ))
                second_standoff = float(np.linalg.norm(
                    np.asarray(second_raw["surface_point_world"], dtype=np.float64)
                    - np.asarray(second_raw["nozzle_point_world"], dtype=np.float64)
                ))
                standoff = (
                    first_standoff * (1.0 - t) + second_standoff * t
                )

                hole_route = bool(
                    first_raw.get("_hole_route", False)
                    and second_raw.get("_hole_route", False)
                )
                projected = (
                    None if hole_route
                    else self._interactive_project_smoothed_surface_point(
                        curve_point,
                        inverse_transform=projection_inverse,
                        normal_inverse_transpose=normal_inverse_transpose,
                    )
                )

                # A geometric hole is classified by distance before checking
                # the nearest triangle's exclusion flag. The nearest rim may
                # be excluded, but that does not make the hole an exclusion.
                is_hole = projected is None
                if projected is not None:
                    projection_distance = float(np.linalg.norm(
                        np.asarray(projected["surface_point_world"], dtype=np.float64)
                        - np.asarray(curve_point, dtype=np.float64)
                    ))
                    is_hole = projection_distance > hole_tolerance

                if is_hole:
                    cell_id = (
                        -1 if hole_route else int(
                            first_raw.get("cell_id", -1)
                            if t < 0.5 else second_raw.get("cell_id", -1)
                        )
                    )
                    if cell_id < 0 and not hole_route:
                        return
                    dense.append({
                        "surface_point_world": np.asarray(
                            curve_point, dtype=np.float64
                        ),
                        "surface_normal_world": normal.copy(),
                        "spray_direction_world": spray_direction.copy(),
                        "standoff": standoff,
                        "cell_id": cell_id,
                        "paintable": True,
                        "_hole_route": hole_route,
                        "timestamp": timestamp,
                        "is_hole_bridge": True,
                        "_control_point_index": (
                            int(first_raw["_control_point_index"])
                            if t <= 1e-8
                            and first_raw.get("_control_point_index") is not None
                            else None
                        ),
                        "_control_group_id": first_raw.get("_control_group_id"),
                    })
                    return

                # Only a geometrically nearby CAD face can activate an
                # explicit exclusion boundary.
                if not projected["paintable"]:
                    dense.append(None)
                    return

                dense.append({
                    **projected,
                    "spray_direction_world": spray_direction.copy(),
                    "standoff": standoff,
                    "_hole_route": hole_route,
                    "timestamp": timestamp,
                    "is_hole_bridge": False,
                    "_control_point_index": (
                        int(first_raw["_control_point_index"])
                        if t <= 1e-8
                        and first_raw.get("_control_point_index") is not None
                        else None
                    ),
                    "_control_group_id": first_raw.get("_control_group_id"),
                })

            if len(raw_segment) == 1:
                append_curve_sample(
                    control[0], raw_segment[0], raw_segment[0], 0.0
                )
                continue

            for segment_index in range(len(control) - 1):
                p1 = control[segment_index]
                p2 = control[segment_index + 1]
                if curve_kind == "FITTED_CLOSED_CIRCLE":
                    # The analytic circle is already densely sampled. Linear
                    # interpolation avoids adding spline curvature error.
                    subdivisions = 1
                else:
                    p0 = control[max(segment_index - 1, 0)]
                    p3 = control[min(segment_index + 2, len(control) - 1)]
                    chord = float(np.linalg.norm(p2 - p1))
                    subdivisions = int(np.clip(
                        math.ceil(chord / max(spacing * 0.12, 1e-4)),
                        8, 256,
                    ))
                for step in range(subdivisions):
                    t = float(step) / float(subdivisions)
                    if curve_kind == "FITTED_CLOSED_CIRCLE":
                        curve_point = p1 * (1.0 - t) + p2 * t
                    else:
                        curve_point = self._interactive_catmull_rom_point(
                            p0, p1, p2, p3, t
                        )
                    append_curve_sample(
                        curve_point,
                        circle_metadata[segment_index],
                        circle_metadata[segment_index + 1],
                        t,
                    )
                    if step % 64 == 0:
                        QApplication.processEvents()
            append_curve_sample(
                control[-1], circle_metadata[-1], circle_metadata[-1], 0.0
            )

        # Only explicit excluded-face boundaries split the trajectory.
        # Hole-bridge samples remain part of the same arc-length curve.
        runs = []
        current_run = []
        for item in dense:
            if item is None or not item["paintable"]:
                if current_run:
                    runs.append(current_run)
                    current_run = []
                continue
            point = np.asarray(item["surface_point_world"], dtype=np.float64)
            if current_run and np.linalg.norm(
                point - current_run[-1]["surface_point_world"]
            ) <= 1e-10:
                current_run[-1] = item
            else:
                current_run.append(item)
        if current_run:
            runs.append(current_run)

        stored_count = 0
        next_stroke_id = int(self._interactive_spray_stroke_id)
        for run in runs:
            if not run:
                continue
            points = np.asarray(
                [item["surface_point_world"] for item in run],
                dtype=np.float64,
            )
            if len(points) == 1:
                total_length = 0.0
                distances = np.asarray([0.0], dtype=np.float64)
            else:
                segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
                cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
                total_length = float(cumulative[-1])
                if total_length <= 1e-10:
                    continue
                sample_distances = list(np.arange(
                    0.0, total_length, spacing, dtype=np.float64
                ))
                if not sample_distances or total_length - sample_distances[-1] > 1e-8:
                    sample_distances.append(total_length)

                # Insert every original control point into the final route,
                # even when it does not fall on the regular sampling interval.
                control_distances = {}
                for raw_pose in raw:
                    if raw_pose.get("_stroke_break", False):
                        continue
                    control_index = raw_pose.get("_control_point_index")
                    if control_index is None:
                        continue
                    raw_point = np.asarray(
                        raw_pose["surface_point_world"], dtype=np.float64
                    )
                    offsets = points - raw_point[None, :]
                    squared_distances = np.einsum(
                        "ij,ij->i", offsets, offsets
                    )
                    nearest_index = int(np.argmin(squared_distances))
                    nearest_error = math.sqrt(float(
                        squared_distances[nearest_index]
                    ))
                    if nearest_error <= max(spacing * 0.35, 1e-5):
                        control_distances[int(control_index)] = float(
                            cumulative[nearest_index]
                        )
                sample_distances.extend(control_distances.values())
                distances = np.asarray(sorted({
                    round(float(value), 10) for value in sample_distances
                }), dtype=np.float64)
                control_index_by_distance = {
                    round(float(distance), 7): int(index)
                    for index, distance in control_distances.items()
                }

            if len(run) == 1:
                pairs = [(run[0], run[0], 0.0, 0.0)]
            else:
                pairs = []
                for distance in distances:
                    index = int(np.searchsorted(cumulative, distance, side="right") - 1)
                    index = min(max(index, 0), len(run) - 2)
                    length = float(cumulative[index + 1] - cumulative[index])
                    fraction = (
                        0.0 if length <= 1e-12
                        else float((distance - cumulative[index]) / length)
                    )
                    pairs.append((run[index], run[index + 1], fraction, float(distance)))

            # A valid mouse stroke must produce at least two real spray
            # samples separated by the configured spatial sampling interval.
            # This rejects clicks and tiny accidental drags.
            if len(pairs) < 2 or total_length < spacing * (1.0 - 1e-8):
                continue

            run_has_record = False
            for first, second, fraction, sample_distance in pairs:
                surface_point = (
                    np.asarray(first["surface_point_world"], dtype=np.float64)
                    * (1.0 - fraction)
                    + np.asarray(second["surface_point_world"], dtype=np.float64)
                    * fraction
                )
                normal = (
                    np.asarray(first["surface_normal_world"], dtype=np.float64)
                    * (1.0 - fraction)
                    + np.asarray(second["surface_normal_world"], dtype=np.float64)
                    * fraction
                )
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-12:
                    continue
                normal /= normal_length
                sample_direction = (
                    np.asarray(first["spray_direction_world"], dtype=np.float64)
                    * (1.0 - fraction)
                    + np.asarray(second["spray_direction_world"], dtype=np.float64)
                    * fraction
                )
                sample_direction_length = float(np.linalg.norm(sample_direction))
                if sample_direction_length <= 1e-12:
                    continue
                sample_direction /= sample_direction_length
                sample_standoff = (
                    float(first.get("standoff", self._interactive_spray_standoff))
                    * (1.0 - fraction)
                    + float(second.get("standoff", self._interactive_spray_standoff))
                    * fraction
                )
                nozzle = surface_point - sample_direction * sample_standoff
                timestamp = (
                    float(first["timestamp"]) * (1.0 - fraction)
                    + float(second["timestamp"]) * fraction
                )
                cell_id = int(
                    first["cell_id"] if fraction < 0.5 else second["cell_id"]
                )
                control_point_index = control_index_by_distance.get(
                    round(float(sample_distance), 7)
                )
                sample_pose = {
                    "surface_point_world": surface_point,
                    "surface_normal_world": normal,
                    "nozzle_point_world": nozzle,
                    "spray_direction_world": sample_direction.copy(),
                    "cell_id": cell_id,
                    "paintable": True,
                    "timestamp": timestamp,
                    "group_id": (
                        int(group_id) if group_id is not None
                        else int(self._interactive_spray_stroke_id) + 1
                    ),
                    "_hole_route": bool(
                        first.get("_hole_route", False)
                        and second.get("_hole_route", False)
                    ),
                    "_is_control_point": control_point_index is not None,
                    "_control_point_index": control_point_index,
                    "_control_group_id": (
                        int(group_id) if control_point_index is not None
                        and group_id is not None else None
                    ),
                }

                # Recheck the complete sprayer envelope at the final, smoothed
                # sample locations. A collision breaks the stroke continuity.
                # Collision validation needs geometry only; do not create
                # temporary viewport actors for every 1 mm route sample.
                gun_actors, gun_polydata = self._interactive_build_gun_visual(
                    nozzle, direction, render=False
                )
                collision = self._interactive_check_gun_collision(gun_polydata)
                for actor in gun_actors:
                    try:
                        self.plotter.remove_actor(actor, render=False)
                    except Exception:
                        pass
                self._interactive_spray_gun_collision = bool(collision)
                footprint_excluded = (
                    False if sample_pose["_hole_route"]
                    else self._interactive_spray_footprint_touches_excluded_face(
                        nozzle, direction, inverse_transform=projection_inverse
                    )
                )
                hole_plume_collision = bool(
                    sample_pose["_hole_route"]
                    and self._interactive_hole_spray_plume_touches_wall(
                        nozzle, direction, inverse_transform=projection_inverse
                    )
                )
                self._interactive_spray_surface_excluded = bool(
                    footprint_excluded or hole_plume_collision
                )
                if collision or footprint_excluded or hole_plume_collision:
                    if run_has_record:
                        next_stroke_id += 1
                        run_has_record = False
                    continue

                self._interactive_spray_stroke_id = next_stroke_id
                local_pose = self._interactive_pose_to_product_frame(sample_pose)
                self._interactive_store_record_sample(sample_pose, local_pose)
                stored_count += 1
                run_has_record = True
            if run_has_record:
                next_stroke_id += 1

        self._interactive_spray_stroke_id = max(
            int(self._interactive_spray_stroke_id), next_stroke_id - 1
        )
        if stored_count:
            self._interactive_recorded_replay_timing = None
            self.recorded_path_replay_button.setEnabled(
                len(self._interactive_spray_records) >= 2
            )
            if refresh_actor:
                self._refresh_interactive_recorded_path_actor()
        return stored_count

    def _interactive_refresh_stroke_previews_from_history(self):
        """Rebuild lightweight previews for the current route-edit history."""
        for preview_group in getattr(
            self, "_interactive_completed_stroke_preview_actors", []
        ):
            self._interactive_remove_preview_actor_group(preview_group)
        self._interactive_completed_stroke_preview_actors = []

        for raw_stroke in getattr(self, "_interactive_route_undo_stack", []):
            self._interactive_spray_stroke_input_poses = list(raw_stroke)
            self._interactive_refresh_stroke_preview()
            preview_group = (
                self._interactive_spray_stroke_preview_actor,
                self._interactive_spray_stroke_control_actor,
                *self._interactive_spray_stroke_preview_extra_actors,
            )
            if any(actor is not None for actor in preview_group):
                self._interactive_completed_stroke_preview_actors.append(
                    preview_group
                )
                self._interactive_spray_stroke_preview_actor = None
                self._interactive_spray_stroke_control_actor = None
                self._interactive_spray_stroke_preview_extra_actors = []

        self._interactive_spray_stroke_input_poses = []

    def _interactive_route_undo(self):
        """Undo the latest uncommitted control point, then a saved route group."""
        if (
            not self._interactive_spray_active
            and getattr(self, "_interactive_deleted_point_undo_stack", [])
        ):
            if self._interactive_undo_deleted_point():
                return True
        if not (
            self._interactive_spray_active
            and getattr(self, "_interactive_route_generation_only", False)
        ):
            return False

        raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
        if raw:
            raw.pop()
            self._interactive_refresh_stroke_preview()
            if not raw:
                self._interactive_spray_locked_direction_world = None
                self._interactive_remove_stroke_preview()
            self.plotter.render()
            return True

        history = getattr(self, "_interactive_route_undo_stack", [])
        if not history:
            return False
        history.pop()
        self._interactive_pending_spray_strokes = list(history)
        self._interactive_refresh_stroke_previews_from_history()
        self.plotter.render()
        return True

    def _interactive_begin_spray_stroke(self):
        """Start a fresh route group when its first surface point is clicked."""
        if self._interactive_spray_recording:
            return
        self._interactive_spray_stroke_id += 1
        self._interactive_spray_recording = True
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_start_timestamp = None
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_spray_stroke_input_poses = []
        self._interactive_remove_stroke_preview()

    def eventFilter(self, watched, event):
        """Handle viewport gestures, H-mode bore selection and double-click exit."""
        interactor_widget = getattr(getattr(self, "plotter", None), "interactor", None)
        if watched is interactor_widget and event.type() == QEvent.Type.Leave:
            self._interactive_hide_cursor_angle()
        if (watched is interactor_widget
                and hasattr(self, "_interactive_recorded_replay_timer")
                and self._interactive_is_postfinish_point_editing()):
            event_type = event.type()
            if (event_type == QEvent.Type.MouseButtonPress
                    and event.button() == Qt.MouseButton.MiddleButton):
                pos = event.position()
                if self._interactive_begin_waypoint_angle_drag((pos.x(), -pos.y())):
                    return True
            if self._interactive_spray_angle_dragging:
                if event_type == QEvent.Type.MouseMove:
                    pos = event.position()
                    self._interactive_rotate_from_pointer((pos.x(), -pos.y()))
                    return True
                if (event_type == QEvent.Type.MouseButtonRelease
                        and event.button() == Qt.MouseButton.MiddleButton):
                    self._interactive_finish_waypoint_angle_drag()
                    return True
                if (event_type in (QEvent.Type.FocusOut, QEvent.Type.UngrabMouse,
                                   QEvent.Type.WindowDeactivate, QEvent.Type.Leave)
                        or event_type == QEvent.Type.MouseButtonPress):
                    # Recover from a release outside the viewport, or a
                    # different mouse gesture that starts before release.
                    self._interactive_finish_waypoint_angle_drag()
        if watched is interactor_widget and event.type() == QEvent.Type.KeyPress:
            if (
                event.key() == Qt.Key.Key_H
                and not event.isAutoRepeat()
                and (
                    self._interactive_hole_circle_mode
                    or (
                        self._interactive_spray_active
                        and self._interactive_spray_mode == "spray"
                    )
                )
            ):
                # H always exits an already active hole mode, even after
                # route drawing has stopped or the spray session has ended.
                self.set_hole_circle_mode(not self._interactive_hole_circle_mode)
                return True
        if (
            watched is interactor_widget
            and event.type() == QEvent.Type.MouseButtonDblClick
            and event.button() == Qt.MouseButton.LeftButton
            and self._interactive_spray_active
            and self._interactive_spray_mode == "spray"
        ):
            if self._interactive_hole_circle_mode:
                # Double-click exits H mode after the control points are entered.
                self._interactive_cancel_hole_circle_gesture()
                self._interactive_hole_circle_mode = False
                self.hole_insertion_depth_changed.emit(-1.0, 0.0)
                self._interactive_hole_entry_point_world = None
                self._interactive_hole_entry_axis_world = None
                self._interactive_hole_insertion_origin_world = None
                self._update_interaction_mode_indicators("paint")
                self.plotter.render()
                return True
            self._on_interactive_spray_left_double_click(
                self.plotter.iren.interactor, event
            )
            # Prevent the spray interactor style from interpreting the
            # second click as the beginning of another paint stroke.
            return True
        return super().eventFilter(watched, event)

    def _on_interactive_spray_left_press(self, interactor, event):
        if (
            self._interactive_hole_circle_mode
            and self._interactive_spray_active
            and self._interactive_spray_mode == "spray"
        ):
            x, y = interactor.GetEventPosition()
            pose = self._interactive_pick_hole_route_pose(x, y)
            if pose is None or not bool(pose.get("paintable", True)):
                return
            if getattr(self, "_interactive_route_generation_only", False):
                raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
                if not raw:
                    self._interactive_begin_spray_stroke()
                    raw = self._interactive_spray_stroke_input_poses
                previous_count = len(raw)
                # H-mode waypoints are discrete clicks, not a held-mouse
                # stroke. Force each click to register even after the mouse
                # release has ended the temporary recording state.
                self._interactive_update_cursor(pose, force_record=True)
                if (
                    self._interactive_spray_surface_excluded
                    or self._interactive_spray_gun_collision
                ):
                    self.plotter.render()
                    return
                if len(raw) > previous_count:
                    self._interactive_refresh_stroke_preview()
            else:
                self._interactive_update_cursor(pose, force_record=True)
                if (
                    self._interactive_spray_surface_excluded
                    or self._interactive_spray_gun_collision
                ):
                    self.plotter.render()
                    return
            self.plotter.render()
            return
        if (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return
        x, y = interactor.GetEventPosition()
        pose = self._interactive_pick_surface_pose(
            x, y, estimate_planar=True
        )
        if pose is None:
            return
        if not bool(pose.get("paintable", True)):
            self._interactive_update_cursor(pose)
            return
        if getattr(self, "_interactive_route_generation_only", False):
            raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
            if not raw:
                self._interactive_begin_spray_stroke()
                self._interactive_spray_recording = False
                self._interactive_lock_spray_direction_from_pose(pose)
                raw = self._interactive_spray_stroke_input_poses
            pose = self._interactive_apply_locked_spray_direction(pose)
            point = np.asarray(pose["surface_point_world"], dtype=np.float64)
            if not raw or raw[-1].get("_stroke_break", False) or (
                np.linalg.norm(
                    np.asarray(raw[-1]["surface_point_world"], dtype=np.float64)
                    - point
                ) > 1e-8
            ):
                raw.append(self._interactive_copy_input_pose(pose))
                self._interactive_refresh_stroke_preview()
            self._interactive_update_cursor(pose)
            return

        self._interactive_lock_spray_direction_from_pose(pose)
        pose = self._interactive_apply_locked_spray_direction(pose)
        self._interactive_begin_spray_stroke()
        self._interactive_update_cursor(pose)

    def _return_to_interactive_spray_mode(self):
        """Restore spray input after VTK has switched to camera navigation."""
        if not self._interactive_spray_active:
            return False

        interactor = self.plotter.iren.interactor
        if self._interactive_spray_input_style is None:
            self._interactive_spray_input_style = vtkInteractorStyleUser()

        # Reinstall the dedicated input style without ending the spray session.
        interactor.SetInteractorStyle(self._interactive_spray_input_style)
        self._interactive_spray_input_style.SetEnabled(1)
        self._interactive_spray_mode = "spray"

        # Return to the standard spray orientation. Keep coating and records.
        self._interactive_spray_recording = False
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_x_deg = 0.0
        self._interactive_spray_angle_y_deg = 0.0
        self._interactive_spray_angle_anchor_pose = None
        pending_raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
        if (
            getattr(self, "_interactive_route_generation_only", False)
            and pending_raw
        ):
            self._interactive_spray_locked_direction_world = np.asarray(
                pending_raw[0]["spray_direction_world"], dtype=np.float64
            ).copy()
        else:
            self._interactive_spray_locked_direction_world = None

        self._update_interaction_mode_indicators("paint")
        if self._interactive_hud_actor is not None:
            hud_text = (
                f"SPRAY MODE  |  WORK DIST "
                f"{self._interactive_spray_standoff * (self._get_source_mm_factor() or 1.0):.1f} mm "
                f"| CONE {self._interactive_spray_cone_angle_deg:.1f} DEG  |  "
                "MOVE: PREVIEW  |  LEFT: PAINT  |  MIDDLE: ANGLE"
            )
            try:
                self._interactive_hud_actor.SetText(2, hud_text)
            except (AttributeError, TypeError):
                pass
        x, y = interactor.GetEventPosition()
        pose = self._interactive_pick_surface_pose(x, y)
        if pose is not None:
            self._interactive_update_cursor(pose)
        else:
            self._interactive_spray_latest_pose = None
            self._interactive_update_surface_angle_indicator(None)
            self.plotter.render()
        return True

    def _on_interactive_spray_left_double_click(self, interactor, event):
        """Switch from spray input to normal camera navigation on double-click."""
        if (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return

        # End any in-progress paint gesture before handing input back to the
        # normal camera interactor style. Do not discard its route control poses.
        self._interactive_spray_recording = False
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_anchor_pose = None
        pending_raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
        if (
            getattr(self, "_interactive_route_generation_only", False)
            and pending_raw
        ):
            self._interactive_spray_locked_direction_world = np.asarray(
                pending_raw[0]["spray_direction_world"], dtype=np.float64
            ).copy()
        else:
            self._interactive_spray_locked_direction_world = None

        if self._interactive_saved_style is not None:
            interactor.SetInteractorStyle(self._interactive_saved_style)
            self._interactive_saved_style.SetEnabled(1)

        self._interactive_spray_mode = "camera"
        self._update_interaction_mode_indicators("camera")
        self._interactive_spray_latest_pose = None
        self._interactive_update_surface_angle_indicator(None)
        self.plotter.render()

    def _interactive_queue_route_stroke_input(self):
        """Preserve the current raw route stroke before input is interrupted."""
        raw_stroke = list(
            getattr(self, "_interactive_spray_stroke_input_poses", [])
        )
        valid_points = [
            item for item in raw_stroke
            if isinstance(item, dict) and not item.get("_stroke_break", False)
        ]
        if len(valid_points) < 2:
            return 0
        if raw_stroke:
            pending = getattr(self, "_interactive_pending_spray_strokes", None)
            if pending is None:
                pending = []
                self._interactive_pending_spray_strokes = pending
            pending.append(raw_stroke)
            self._interactive_route_undo_stack.append(copy.deepcopy(raw_stroke))

        self._interactive_spray_stroke_input_poses = []
        self.spray_samples_changed.emit()

        # Keep the preview visible as a completed stroke until FINISH builds
        # the exact fixed-spacing route samples.
        preview_actor = getattr(
            self, "_interactive_spray_stroke_preview_actor", None
        )
        if preview_actor is not None:
            completed = getattr(
                self, "_interactive_completed_stroke_preview_actors", None
            )
            if completed is None:
                completed = []
                self._interactive_completed_stroke_preview_actors = completed
            preview_group = (
                preview_actor,
                self._interactive_spray_stroke_control_actor,
                *self._interactive_spray_stroke_preview_extra_actors,
            )
            completed.append(preview_group)
            self._interactive_spray_stroke_preview_actor = None
            self._interactive_spray_stroke_control_actor = None
            self._interactive_spray_stroke_preview_extra_actors = []

        return len(raw_stroke)

    def commit_interactive_spray_group(self):
        """Commit the currently clicked control points as one explicit route group."""
        if not (
            self._interactive_spray_active
            and getattr(self, "_interactive_route_generation_only", False)
        ):
            return 0
        self._interactive_spray_recording = False
        committed_count = self._interactive_queue_route_stroke_input()
        if committed_count:
            self._interactive_spray_locked_direction_world = None
            self._interactive_spray_last_deposition_timestamp = None
            self._interactive_spray_previous_nozzle_world = None
            self._interactive_spray_sampling_previous_pose = None
            self._interactive_spray_sampling_distance_accumulator = 0.0
            self._interactive_spray_latest_pose = None
            self._interactive_remove_live_actors()
            self._interactive_update_surface_angle_indicator(None)
            self.plotter.render()
        return committed_count

    def _on_interactive_spray_left_release(self, interactor, event):
        if (
            self._interactive_hole_circle_mode
            and self._interactive_hole_circle_drawing
            and not self._interactive_hole_circle_auto_generated
            and self._interactive_spray_active
            and self._interactive_spray_mode == "spray"
        ):
            self._interactive_finalize_hole_circle()
            return
        if (
            not self._interactive_spray_active
            or self._interactive_spray_mode != "spray"
        ):
            return
        x, y = interactor.GetEventPosition()
        route_only = bool(getattr(self, "_interactive_route_generation_only", False))
        if route_only:
            self._interactive_spray_recording = False
            return

        if self._interactive_spray_recording:
            final_pose = self._interactive_pick_surface_pose(x, y)
            if final_pose is not None and bool(final_pose.get("paintable", True)):
                final_pose = self._interactive_apply_locked_spray_direction(
                    final_pose
                )
                if route_only:
                    # Store the final raw control pose directly. Calling
                    # _interactive_update_cursor here would rebuild the whole
                    # gun, collision envelope, spray footprint and cone on
                    # mouse-up, causing a visible UI stall.
                    raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
                    final_point = np.asarray(
                        final_pose["surface_point_world"], dtype=np.float64
                    )
                    if not raw or raw[-1].get("_stroke_break", False) or (
                        np.linalg.norm(
                            np.asarray(raw[-1]["surface_point_world"], dtype=np.float64)
                            - final_point
                        ) > 1e-8
                    ):
                        raw.append(self._interactive_copy_input_pose(final_pose))
                else:
                    self._interactive_update_cursor(final_pose, force_record=True)

        self._interactive_spray_recording = False
        if route_only:
            self._interactive_queue_route_stroke_input()

        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_sampling_previous_pose = None
        self._interactive_spray_sampling_distance_accumulator = 0.0
        self._interactive_spray_angle_x_deg = 0.0
        self._interactive_spray_angle_y_deg = 0.0
        self._interactive_spray_angle_anchor_pose = None
        self._interactive_spray_locked_direction_world = None
        self._interactive_spray_latest_pose = None

        if route_only:
            # Avoid the second expensive cursor/cone rebuild on mouse-up.
            self._interactive_remove_live_actors()
            self._interactive_update_surface_angle_indicator(None)
            self.plotter.render()
        else:
            standard_pose = self._interactive_pick_surface_pose(x, y)
            if standard_pose is not None:
                self._interactive_update_cursor(standard_pose)
            else:
                self.plotter.render()

    def _on_interactive_spray_leave(self, interactor, event):
        self._interactive_update_surface_angle_indicator(None)
        if self._interactive_hole_circle_drawing:
            # Keep the current circle gesture alive until mouse release; the
            # generated circle is only finalized by the explicit left-button up.
            return
        # Never keep spraying after the pointer leaves the 3D viewport.
        if not self._interactive_spray_active:
            return
        if getattr(self, "_interactive_route_generation_only", False):
            # Keep the uncommitted click group and its preview when the cursor
            # leaves the viewport. Only GROUP SAVE may commit this group.
            self._interactive_spray_recording = False
        self._interactive_spray_recording = False

        self._interactive_spray_angle_dragging = False
        self._interactive_spray_angle_last_position = None
        self._interactive_spray_angle_x_deg = 0.0
        self._interactive_spray_angle_y_deg = 0.0
        self._interactive_spray_angle_anchor_pose = None
        pending_raw = getattr(self, "_interactive_spray_stroke_input_poses", [])
        if (
            not getattr(self, "_interactive_route_generation_only", False)
            or not pending_raw
        ):
            self._interactive_spray_locked_direction_world = None
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_spray_latest_pose = None

    def finish_interactive_spray_path(self):
        """Finalize spray strokes and schedule automatic CAD transfer previews."""
        if not self._interactive_spray_active:
            return None
        self._interactive_spray_recording = False
        self._interactive_end_point_edit_mode()
        self._atx_edit_applied_side=False

        # Uncommitted control points must never be silently assigned to a group.
        current_raw = list(
            getattr(self, "_interactive_spray_stroke_input_poses", [])
        )
        if current_raw:
            raise ValueError(
                "Save the current control points with GROUP SAVE before finishing the route."
            )
        # Standard proposals have already been sampled privately for coverage
        # and IK. Materialize only now, before the original manual-group logic.
        from core.standard_drafts import has_standard_drafts,expand_standard_drafts
        if has_standard_drafts(self._interactive_spray_records):
            factor=float(self._get_source_mm_factor() or 1.)
            self._interactive_spray_records=expand_standard_drafts(
                self._interactive_spray_records,factor,self._actor_matrix_array(),
                float(self._interactive_spray_sampling_spacing)*factor)
        pending_strokes = list(
            getattr(self, "_interactive_pending_spray_strokes", [])
        )
        self._interactive_pending_spray_strokes = []

        # Each explicitly saved control-point set is one recorder group.
        # Internal excluded-face/collision splits retain distinct stroke IDs
        # for safe playback, but share the saved group's recorder group ID.
        existing_group_ids = [
            int(item.get("group_id", int(item.get("stroke_id", -1)) + 1))
            for item in self._interactive_spray_records
        ]
        next_group_id = max(existing_group_ids, default=0) + 1
        if not hasattr(self, "_interactive_route_control_groups"):
            self._interactive_route_control_groups = {}
        for stroke_index, raw_stroke in enumerate(pending_strokes):
            if stroke_index:
                # Preserve a distinct internal stroke sequence for each
                # press-release gesture, independent of recorder group IDs.
                self._interactive_spray_stroke_id += 1
            control_group = []
            control_index = 0
            for raw_pose in raw_stroke:
                copied_pose = self._interactive_copy_input_pose(raw_pose)
                if not copied_pose.get("_stroke_break", False):
                    copied_pose["_control_point_index"] = control_index
                    copied_pose["_control_group_id"] = int(next_group_id)
                    control_index += 1
                control_group.append(copied_pose)
            self._interactive_route_control_groups[next_group_id] = control_group
            stroke_sample_count = self._interactive_finalize_smoothed_spray_stroke(
                raw_poses=control_group,
                refresh_actor=False,
                group_id=next_group_id,
            )
            if stroke_sample_count:
                next_group_id += 1
            else:
                self._interactive_route_control_groups.pop(next_group_id, None)

        # Temporary per-stroke previews are replaced by the exact finalized
        # spray-point route once FINISH has completed its projection step.
        for preview_group in getattr(
            self, "_interactive_completed_stroke_preview_actors", []
        ):
            self._interactive_remove_preview_actor_group(preview_group)
        self._interactive_completed_stroke_preview_actors = []
        self._interactive_remove_stroke_preview()

        self._interactive_spray_active = False
        self._interactive_route_undo_stack = []
        self._interactive_spray_last_deposition_timestamp = None
        self._interactive_spray_previous_nozzle_world = None
        self._interactive_remove_live_actors()
        if self._interactive_spray_excluded_overlay_actor is not None:
            try:
                self.plotter.remove_actor(
                    self._interactive_spray_excluded_overlay_actor,
                    render=False,
                )
            except Exception:
                pass
            self._interactive_spray_excluded_overlay_actor = None

        interactor = self.plotter.iren.interactor
        if self._interactive_saved_style is not None:
            interactor.SetInteractorStyle(self._interactive_saved_style)
            self._interactive_saved_style.SetEnabled(
                1 if self._interactive_saved_style_enabled else 0
            )
        self._interactive_spray_input_style = None
        self._interactive_saved_style = None
        # Keep SPRAY SETTING visible after finalization so the operator can
        # review working distance and interaction guidance on the route page.
        self.interaction_mode_panel.show()
        self._update_interaction_mode_indicators("camera")

        if self._interactive_hud_actor is not None:
            try:
                self.plotter.remove_actor(self._interactive_hud_actor, render=False)
            except Exception:
                pass
            self._interactive_hud_actor = None

        records = list(self._interactive_spray_records)
        route_length = 0.0
        route_optimization = None
        route_timing = None
        if records:
            self._interactive_spray_records = list(records)
            if len(records) >= 2:
                self.interactive_recorded_path_panel.show()
                self.recorded_path_replay_button.setEnabled(True)
                self._optimize_interactive_recorded_path(refresh_actor=False)
                records = list(self._interactive_spray_records)
                route_optimization = getattr(
                    self, "_interactive_spray_route_optimization", None
                )
                route_timing = getattr(
                    self, "_interactive_recorded_replay_timing", None
                )
                if route_timing:
                    mm_factor = float(self._get_source_mm_factor() or 1.0)
                    route_length = float(route_timing["spray_distance_mm"]) / mm_factor

        result = {
            "schema": "INTERACTIVE_SURFACE_FOLLOWING_SPRAY_PATH_V2",
            "coordinate_frame": "PRODUCT_CAD_AND_WORLD",
            "standoff_source_units": self._interactive_spray_standoff,
            "cone_angle_deg": self._interactive_spray_cone_angle_deg,
            "sampling_spacing_source_units": self._interactive_spray_sampling_spacing,
            "sprayer_profile": dict(self._interactive_sprayer_profile),
            "coating_process": dict(self._interactive_coating_process),
            "nozzle_points_product": np.asarray(
                [item["nozzle_point_product"] for item in records], dtype=float
            ).reshape(-1, 3),
            "surface_points_product": np.asarray(
                [item["surface_point_product"] for item in records], dtype=float
            ).reshape(-1, 3),
            "spray_directions_product": np.asarray(
                [item["spray_direction_product"] for item in records], dtype=float
            ).reshape(-1, 3),
            "nozzle_points_world": np.asarray(
                [item["nozzle_point_world"] for item in records], dtype=float
            ).reshape(-1, 3),
            "surface_points_world": np.asarray(
                [item["surface_point_world"] for item in records], dtype=float
            ).reshape(-1, 3),
            "spray_directions_world": np.asarray(
                [item["spray_direction_world"] for item in records], dtype=float
            ).reshape(-1, 3),
            "timestamps_monotonic_s": np.asarray(
                [item["timestamp"] for item in records], dtype=float
            ),
            "spray_poses_product": np.asarray(
                [
                    [
                        item["t_product_s"],
                        *item["nozzle_point_product"].tolist(),
                        *item["quaternion_product_xyzw"].tolist(),
                    ]
                    for item in records
                ],
                dtype=float,
            ).reshape(-1, 8),
            "face_indices": np.asarray(
                [item["face_index"] for item in records], dtype=np.int64
            ),
            "stroke_ids": np.asarray(
                [item["stroke_id"] for item in records], dtype=np.int64
            ),
            "group_ids": np.asarray(
                [int(item.get("group_id", int(item["stroke_id"]) + 1)) for item in records],
                dtype=np.int64,
            ),
            "route_length_product_units": route_length,
            "spray_length_mm": (
                float(route_timing["spray_distance_mm"]) if route_timing else 0.0
            ),
            "total_route_distance_mm": (
                float(route_timing["total_route_distance_mm"]) if route_timing else 0.0
            ),
            "estimated_duration_s": (
                float(route_timing["estimated_duration_s"]) if route_timing else 0.0
            ),
            "robot_motion_settings": dict(self._robot_motion_settings),
            "route_timing": (
                {key: value for key, value in route_timing.items() if key != "timeline"}
                if route_timing else None
            ),
            "route_optimization": route_optimization,
            "route_optimization_metrics": dict(
                getattr(self, "_interactive_route_optimization_metrics", {})
            ),
            "recording_elapsed_s": (
                float(np.max([item["timestamp"] for item in records])
                      - np.min([item["timestamp"] for item in records]))
                if len(records) >= 2 else 0.0
            ),
            "surface_film_thickness_field": (
                None if getattr(self, "_interactive_route_generation_only", False)
                else self._interactive_export_surface_field()
            ),
            "face_thickness_um": (
                None if getattr(self, "_interactive_route_generation_only", False)
                else (
                    self._interactive_spray_face_thickness_um.copy()
                    if self._interactive_spray_face_thickness_um is not None
                    else None
                )
            ),
            "product_transform_4x4": self._interactive_spray_transform.copy(),
        }
        if len(records) >= 2:
            self.interactive_recorded_path_panel.show()
            self.recorded_path_replay_button.setEnabled(True)
            self.recorded_path_status_label.setText(
                f"{len(records)} poses · {len({int(r.get('group_id', int(r['stroke_id']) + 1)) for r in records if bool(r.get('spray_on', int(r['stroke_id']) >= 0))})} spray groups"
            )
            if route_timing:
                self.recorded_path_time_label.setText(
                    f"SPRAY {route_timing['spray_distance_mm']:.1f} mm  |  "
                    f"SPRAY TIME {self._format_route_time(route_timing['estimated_duration_s'])}  |  "
                    "MOVEIT2 TRANSFERS"
                )
        self.plotter.add_text(
            f"INTERACTIVE SPRAY PATH COMPLETE  |  {len(records)} RECORDED POSES",
            position="upper_left", font_size=10, color="#00E676",
            name="interactive_spray_complete_hud", render=False,
        )
        self._refresh_interactive_recorded_path_actor()
        return result

    def _on_patch_mouse_press(self, interactor, event):
        if self._interactive_spray_active:
            return
        """Remember the mouse-down point; camera drags are not selections."""
        self._patch_mouse_press_position = tuple(
            interactor.GetEventPosition()
        )

    def _on_patch_mouse_release(self, interactor, event):
        if self._interactive_spray_active:
            self._patch_mouse_press_position = None
            return
        """
        Select the exact original triangle under a single left click.

        The picker is restricted to the patch-map actor, and its cell ID
        maps directly to the Stage 1 patch_labels array.
        """
        if (
            self.display_mode != "patches"
            or self.patch_labels is None
            or self._pose_actor is None
            or self._patch_mouse_press_position is None
        ):
            self._patch_mouse_press_position = None
            return

        press_x, press_y = self._patch_mouse_press_position
        self._patch_mouse_press_position = None
        release_x, release_y = interactor.GetEventPosition()

        # Ignore orbit/pan gestures; only a click (within 5 pixels) selects.
        if max(abs(release_x - press_x), abs(release_y - press_y)) > 5:
            return

        try:
            picker = self._patch_cell_picker
            picker.InitializePickList()
            picker.AddPickList(self._pose_actor)
            picker.PickFromListOn()

            renderer = self.plotter.renderer
            picked = picker.Pick(
                release_x,
                release_y,
                0,
                renderer,
            )
            if not picked:
                return

            picked_actor = picker.GetActor()
            if picked_actor != self._pose_actor:
                return

            cell_id = int(picker.GetCellId())
            if cell_id < 0 or cell_id >= len(self.patch_labels):
                return

            patch_id = int(self.patch_labels[cell_id])
            self.set_selected_patch(patch_id)
            self.patch_selected.emit(patch_id)

        except Exception as exc:
            print(
                "[PATCH PICKING WARNING] Direct cell pick failed: "
                f"{type(exc).__name__}: {exc}"
            )

    def select_surface_patch(self, patch_id):
        """
        Compatibility interface for MainWindow.

        Select and highlight a surface patch while
        preserving the current 3D camera position.
        """
        self.set_selected_patch(patch_id)

    def get_surface_patch_ids(self):
        """Return all available surface patch IDs."""
        if self.patch_labels is None:
            return []

        return sorted(
            int(patch_id)
            for patch_id in np.unique(self.patch_labels)
        )

    def show_surface_classification(self, mesh, labels):
        labels = np.asarray(labels)

        if labels.ndim != 1:
            raise ValueError(
                "Surface classification labels must be one-dimensional."
            )

        if len(labels) != len(mesh.faces):
            raise ValueError(
                "Surface classification label count does not "
                "match the mesh triangle count."
            )

        if not np.all(np.isin(labels, [0, 1, 2, 3])):
            raise ValueError(
                "Surface classification contains unknown values."
            )

        self.current_mesh = self._prepare_product_mesh(mesh)

        self.face_status_labels = labels.astype(
            np.uint8, copy=True
        )

        self.patch_labels = None
        self.trajectory_face_patch_labels = None
        self.trajectory_data = None
        self.face_surface_types = None
        self.selected_patch_id = None

        self.display_mode = "classification"
        self._set_trajectory_controls_visible(False)
        self.pose_control_panel.hide()

        self._render_product(reset_camera=True)

    def show_spray_point_preview(
        self,
        mesh,
        nozzle_points,
        surface_points=None,
        surface_normals=None,
        spray_directions=None,
        standoff=None,
        cone_angle_deg=None,
        product_transform=None,
    ):
        """Show nozzle locations and mesh-intersected spray footprints."""
        points = np.asarray(nozzle_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("nozzle_points must be a non-empty (N, 3) array.")
        if not np.all(np.isfinite(points)):
            raise ValueError("nozzle_points contains NaN or infinite values.")

        transform = np.eye(4, dtype=np.float64) if product_transform is None else np.asarray(
            product_transform, dtype=np.float64
        )
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("Product transform must be a finite 4x4 matrix.")
        rotation = transform[:3, :3]
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
            or not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)
        ):
            raise ValueError("Product transform must be a rigid homogeneous transform.")

        self.current_mesh = self._prepare_product_mesh(mesh)
        self.trajectory_data = None
        self.patch_labels = None
        self.face_status_labels = None
        self.face_surface_types = None
        self.trajectory_safety = {}
        self.display_mode = "spray_point_preview"
        self.trajectory_product_transform = transform.copy()
        self._last_product_transform = transform.copy()
        self._set_trajectory_controls_visible(False)
        self.pose_control_panel.hide()
        self._render_product(reset_camera=False)

        if all(value is not None for value in (
            surface_points, surface_normals, spray_directions, standoff, cone_angle_deg
        )):
            footprints = _build_spray_footprint_overlay(
                self.current_mesh,
                points,
                spray_directions,
                float(cone_angle_deg),
            )
            for footprint_mesh, boundary_mesh in footprints:
                if footprint_mesh.n_cells:
                    footprint_mesh.points = (
                        np.asarray(footprint_mesh.points) @ rotation.T + transform[:3, 3]
                    )
                    self.plotter.add_mesh(
                        footprint_mesh,
                        color="#FFC857",
                        opacity=0.13,
                        smooth_shading=False,
                        lighting=False,
                        show_edges=False,
                        pickable=False,
                    )
                if boundary_mesh.n_cells:
                    boundary_mesh.points = (
                        np.asarray(boundary_mesh.points) @ rotation.T + transform[:3, 3]
                    )
                    self.plotter.add_mesh(
                        boundary_mesh,
                        color="#FF9F1C",
                        opacity=0.95,
                        line_width=2.0,
                        lighting=False,
                        render_lines_as_tubes=False,
                        pickable=False,
                    )

        world_points = points @ rotation.T + transform[:3, 3]
        self.plotter.add_points(
            world_points,
            color="#00E676",
            point_size=8,
            render_points_as_spheres=True,
            pickable=False,
        )
        self.plotter.add_text(
            f"OPTIMIZED SPRAY POINTS | {len(points)} NOZZLE LOCATIONS",
            position="upper_left",
            font_size=10,
            color="#00E676",
            shadow=True,
        )
        self.plotter.render()

    def show_spray_trajectory(
        self,
        mesh,
        trajectory_data,
        face_surface_types=None,
        face_status_labels=None,
        patch_labels=None,
    ):
        if not isinstance(trajectory_data, dict):
            raise TypeError(
                "trajectory_data must be a dictionary."
            )

        required = [
            "surface_points",
            "surface_normals",
            "nozzle_points",
            "spray_directions",
            "face_indices",
            "patch_ids",
            "segment_ids",
        ]

        data = {}

        for key in required:
            if key not in trajectory_data:
                raise ValueError(
                    f"Trajectory data is missing '{key}'."
                )
            data[key] = np.asarray(trajectory_data[key])

        vector_keys = [
            "surface_points",
            "surface_normals",
            "nozzle_points",
            "spray_directions",
        ]

        count = None

        for key in vector_keys:
            array = np.asarray(data[key], dtype=float)

            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(
                    f"{key} must have shape (N, 3)."
                )

            if count is None:
                count = len(array)

            if len(array) != count:
                raise ValueError(
                    "Trajectory vector arrays have different lengths."
                )

            if not np.all(np.isfinite(array)):
                raise ValueError(
                    f"{key} contains NaN or infinite values."
                )

            data[key] = array.copy()

        if count is None or count == 0:
            raise ValueError(
                "Trajectory contains no valid sample points."
            )

        for key in ["face_indices", "patch_ids", "segment_ids"]:
            array = np.asarray(data[key])

            if array.ndim != 1 or len(array) != count:
                raise ValueError(
                    f"{key} must contain exactly {count} values."
                )

            if not np.all(np.isfinite(array)):
                raise ValueError(
                    f"{key} contains invalid values."
                )

            data[key] = array.copy()

        face_indices = data["face_indices"].astype(np.int64)

        if np.any(face_indices < 0) or np.any(
            face_indices >= len(mesh.faces)
        ):
            raise ValueError(
                "Trajectory contains invalid mesh face indices."
            )

        data["face_indices"] = face_indices

        if "nozzle_frames" in trajectory_data:
            frames = np.asarray(trajectory_data["nozzle_frames"], dtype=float)
            if frames.shape != (count, 3, 3) or not np.all(np.isfinite(frames)):
                raise ValueError("nozzle_frames must have finite shape (N, 3, 3).")
            frame_gram = np.einsum("nji,njk->nik", frames, frames)
            if not np.allclose(
                frame_gram,
                np.repeat(np.eye(3)[None, :, :], count, axis=0),
                atol=1e-5,
            ):
                raise ValueError("nozzle_frames must contain orthonormal frames.")
            if not np.allclose(np.linalg.det(frames), 1.0, atol=1e-5):
                raise ValueError("nozzle_frames must be right-handed.")
            data["nozzle_frames"] = frames.copy()

        parameters = trajectory_data.get("parameters", {})
        if not isinstance(parameters, dict):
            parameters = {}
        transform = np.asarray(
            parameters.get("product_transform_4x4", np.eye(4)),
            dtype=float,
        )
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("Trajectory product transform must be finite and 4x4.")
        if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
            raise ValueError("Trajectory product transform is not homogeneous.")
        rotation = transform[:3, :3]
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
        ):
            raise ValueError("Trajectory product transform must contain a rigid rotation.")
        data["parameters"] = parameters
        safety_data = trajectory_data.get("trajectory_safety", {})
        if not isinstance(safety_data, dict):
            safety_data = {}
        sample_status = safety_data.get("sample_status")
        if sample_status is not None:
            sample_status = np.asarray(sample_status, dtype=str)
            if sample_status.shape != (count,):
                raise ValueError(
                    "trajectory_safety.sample_status must contain one status per trajectory sample."
                )
            safety_data = dict(safety_data)
            safety_data["sample_status"] = sample_status.tolist()
        self.trajectory_safety = dict(safety_data)
        data["trajectory_safety"] = self.trajectory_safety
        self._update_trajectory_safety_label()
        self._trajectory_timing_stale = False
        travel_plan = trajectory_data.get("inter_segment_travel_plan", {})
        data["inter_segment_travel_plan"] = (
            travel_plan if isinstance(travel_plan, dict) else {}
        )
        self.trajectory_path_statistics = trajectory_data.get(
            "path_statistics", {}
        )
        self.trajectory_validation = trajectory_data.get(
            "trajectory_validation", {}
        )
        self._update_trajectory_path_statistics_label()
        self._update_trajectory_validation_label()
        self.trajectory_product_transform = transform.copy()
        self._last_product_transform = transform.copy()

        if "sample_indices" in trajectory_data:
            sample_indices = np.asarray(
                trajectory_data["sample_indices"]
            )

            if (
                sample_indices.ndim != 1
                or len(sample_indices) != count
            ):
                raise ValueError(
                    "sample_indices must contain N values."
                )

            data["sample_indices"] = sample_indices.copy()
        else:
            data["sample_indices"] = np.arange(
                count, dtype=np.int64
            )

        self.current_mesh = self._prepare_product_mesh(mesh)

        self.patch_labels = None
        if patch_labels is None:
            self.trajectory_face_patch_labels = None
        else:
            stage1_patch_labels = np.asarray(patch_labels)
            if (
                stage1_patch_labels.ndim != 1
                or len(stage1_patch_labels) != len(mesh.faces)
                or not np.all(np.isfinite(stage1_patch_labels))
            ):
                raise ValueError(
                    "patch_labels must contain one finite Stage 1 patch ID per mesh face."
                )
            self.trajectory_face_patch_labels = stage1_patch_labels.astype(
                np.int64, copy=True
            )
        if face_status_labels is None:
            self.face_status_labels = None
        else:
            status_labels = np.asarray(face_status_labels)
            if (
                status_labels.ndim != 1
                or len(status_labels) != len(mesh.faces)
                or not np.all(np.isin(status_labels, [0, 1, 2, 3]))
            ):
                raise ValueError(
                    "face_status_labels must contain one valid Stage 2 status per mesh face."
                )
            self.face_status_labels = status_labels.astype(np.uint8, copy=True)
        self.selected_patch_id = None
        self.trajectory_data = data
        self._correction_preview_appended = False
        self.trajectory_correction_apply_button.setEnabled(False)
        self._update_trajectory_path_statistics_label()
        self._stop_trajectory_playback(reset=True)
        self.trajectory_playback_slider.blockSignals(True)
        self.trajectory_playback_slider.setRange(0, max(0, count - 1))
        self.trajectory_playback_slider.setValue(0)
        self.trajectory_playback_slider.blockSignals(False)
        self.trajectory_playback_label.setText(f"0 / {count}")

        if face_surface_types is not None:
            surface_types = np.asarray(
                face_surface_types, dtype=str
            )

            if (
                surface_types.ndim != 1
                or len(surface_types) != len(mesh.faces)
            ):
                raise ValueError(
                    "face_surface_types must contain one value "
                    "for every mesh face."
                )

            self.face_surface_types = np.char.lower(
                surface_types.copy()
            )
        else:
            self.face_surface_types = None

        self.display_mode = "trajectory"
        # Keep the interface at the trajectory-generation endpoint. The 3D
        # trajectory remains visible, but post-generation controls are hidden.
        self._set_trajectory_controls_visible(False)
        self.pose_control_panel.hide()

        self._render_product(reset_camera=True)

    # =========================================================
    # STAGE 3 SURFACE VISIBILITY
    # =========================================================

    def _get_trajectory_surface_mask(self):
        face_count = len(self.current_mesh.faces)

        planar_visible = self.trajectory_visibility["planar"]
        curved_visible = self.trajectory_visibility["curved"]

        if planar_visible and curved_visible:
            return np.ones(face_count, dtype=bool)

        if not planar_visible and not curved_visible:
            return np.zeros(face_count, dtype=bool)

        if self.face_surface_types is None:
            return np.ones(face_count, dtype=bool)

        if planar_visible:
            return self.face_surface_types == "planar"

        return self.face_surface_types == "curved"

    def _update_trajectory_surface_visibility(self):
        """Update planar/curved styling in-place without restarting playback."""
        polydata = self._trajectory_surface_polydata
        if polydata is None:
            self.plotter.render()
            return

        face_count = len(self.current_mesh.faces)
        if self.face_surface_types is None:
            surface_types = np.full(face_count, "unknown", dtype="<U16")
        else:
            surface_types = np.char.lower(
                np.asarray(self.face_surface_types).astype(str)
            )
            if len(surface_types) != face_count:
                return

        base_rgb = np.tile(
            np.asarray([178, 188, 195], dtype=np.uint8),
            (face_count, 1),
        )
        face_opacity = np.ones(face_count, dtype=np.float32)
        planar_mask = surface_types == "planar"
        curved_mask = surface_types == "curved"
        classified_mask = planar_mask | curved_mask
        planar_selected = bool(self.trajectory_visibility["planar"])
        curved_selected = bool(self.trajectory_visibility["curved"])

        # Match the normal Stage 3 appearance rules, changing only face styling.
        if planar_selected and curved_selected:
            pass
        elif planar_selected:
            base_rgb[planar_mask] = [75, 155, 220]
            face_opacity[classified_mask & ~planar_mask] = 0.20
        elif curved_selected:
            base_rgb[curved_mask] = [230, 150, 75]
            face_opacity[classified_mask & ~curved_mask] = 0.20

        if self.face_status_labels is not None:
            status = np.asarray(self.face_status_labels, dtype=np.uint8)
            base_rgb[status == FACE_EXCLUDED] = [89, 99, 107]
            # A paintable candidate remains unpainted until spray samples hit it.
            base_rgb[status == FACE_PAINTABLE_CANDIDATE] = [178, 188, 195]
            base_rgb[status == FACE_REQUIRES_INSPECTION] = [255, 215, 64]
            base_rgb[status == FACE_INVALID] = [255, 82, 82]

        self._trajectory_surface_base_rgb = base_rgb
        self._trajectory_surface_base_alpha = np.clip(
            np.rint(face_opacity * 255.0), 0, 255
        ).astype(np.uint8)

        # Rebuild the current face colors from accumulated coverage so changing
        # the view does not erase paint already applied during the simulation.
        colors = base_rgb.copy()
        cache = self._playback_cache
        if cache is not None and cache.get("coverage_sample_hits") is not None:
            face_coverage = cache["coverage_sample_hits"].reshape(
                -1, cache["sample_count_per_face"]
            ).mean(axis=1)
            face_fraction = np.zeros(face_count, dtype=float)
            valid_display = cache["target_display_indices"] >= 0
            face_fraction[cache["target_display_indices"][valid_display]] = (
                face_coverage[valid_display]
            )
            painted = (
                base_rgb.astype(float) * (1.0 - face_fraction[:, None])
                + cache["paint_rgb"][None, :] * face_fraction[:, None]
            )
            colors = np.clip(np.rint(painted), 0, 255).astype(np.uint8)

        self._set_trajectory_surface_rgb(colors)
        mapper = self._pose_actor.GetMapper() if self._pose_actor is not None else None
        if mapper is not None:
            mapper.Update()
        self.plotter.render()

    # =========================================================
    # STAGE 3 TRAJECTORY RENDERING
    # =========================================================

    def _add_trajectory_safety_overlay(self):
        """Render sample safety states on their original PRODUCT_CAD faces."""
        self._trajectory_safety_actor = None
        data = self.trajectory_data
        safety = self.trajectory_safety
        if not isinstance(data, dict) or not isinstance(safety, dict):
            return
        sample_status = safety.get("sample_status")
        if sample_status is None:
            return

        face_status = aggregate_sample_safety_by_face(
            data["face_indices"], sample_status, len(self.current_mesh.faces)
        )
        display_face_ids = np.flatnonzero(face_status > 0)
        if len(display_face_ids) == 0:
            return

        # Offset the diagnostic membrane slightly along source-face normals to
        # avoid z-fighting. CAD-to-World transform is display-only.
        triangles = np.asarray(self.current_mesh.triangles, dtype=float)[display_face_ids].copy()
        normals = np.asarray(self.current_mesh.face_normals, dtype=float)[display_face_ids]
        diagonal = float(np.linalg.norm(np.ptp(self.current_mesh.vertices, axis=0)))
        offset = max(diagonal * 1e-6, 1e-7)
        triangles += normals[:, None, :] * offset
        transform = self.trajectory_product_transform
        world_triangles = triangles @ transform[:3, :3].T + transform[:3, 3]
        points = world_triangles.reshape(-1, 3)
        cell_count = len(display_face_ids)
        faces = np.column_stack((
            np.full(cell_count, 3, dtype=np.int64),
            np.arange(cell_count, dtype=np.int64) * 3,
            np.arange(cell_count, dtype=np.int64) * 3 + 1,
            np.arange(cell_count, dtype=np.int64) * 3 + 2,
        )).reshape(-1)
        polydata = pv.PolyData(points, faces)
        rgba = np.zeros((cell_count, 4), dtype=np.uint8)
        local_status = face_status[display_face_ids]
        rgba[local_status == 1] = [40, 220, 120, 150]
        rgba[local_status == 2] = [255, 190, 35, 175]
        rgba[local_status == 3] = [255, 55, 55, 210]
        polydata.cell_data["Trajectory Safety RGBA"] = rgba
        self._trajectory_safety_actor = self.plotter.add_mesh(
            polydata,
            scalars="Trajectory Safety RGBA",
            rgba=True,
            preference="cell",
            lighting=False,
            show_edges=False,
            pickable=False,
        )
        self._trajectory_safety_actor.SetVisibility(
            bool(self.trajectory_visibility.get("safety", True))
        )

    def update_spray_standoff_preview(self, standoff_mm):
        """
        Move the displayed nozzle samples to the newly configured stand-off.

        This updates only the viewer's preview data. The generated Stage 3
        result remains unchanged and is correctly marked outdated by the
        owning workflow when its parameters no longer match.
        """
        if self.trajectory_data is None or self.display_mode != "trajectory":
            return False

        distance_mm = float(standoff_mm)
        if not math.isfinite(distance_mm) or distance_mm <= 0.0:
            raise ValueError("Spray working distance must be finite and positive.")

        mm_per_unit = MM_PER_UNIT.get(self.source_unit, 1.0)
        distance_coordinate_units = distance_mm / mm_per_unit
        surface_points = np.asarray(
            self.trajectory_data["surface_points"], dtype=np.float64
        )
        surface_normals = np.asarray(
            self.trajectory_data["surface_normals"], dtype=np.float64
        )
        normal_lengths = np.linalg.norm(surface_normals, axis=1)
        if (
            surface_points.ndim != 2
            or surface_points.shape[1] != 3
            or surface_normals.shape != surface_points.shape
            or not np.all(np.isfinite(surface_points))
            or not np.all(np.isfinite(surface_normals))
            or np.any(normal_lengths <= 1e-12)
        ):
            raise ValueError("Cannot update spray points: invalid surface geometry.")

        unit_normals = surface_normals / normal_lengths[:, None]
        self.trajectory_data["nozzle_points"] = (
            surface_points + distance_coordinate_units * unit_normals
        )

        parameters = dict(self.trajectory_data.get("parameters", {}))
        parameters["standoff_mm"] = distance_mm
        parameters["standoff_coordinate_units"] = distance_coordinate_units
        profile = dict(parameters.get("sprayer_profile", {}))
        profile["standoff_mm"] = distance_mm
        parameters["sprayer_profile"] = profile
        self.trajectory_data["parameters"] = parameters

        # Cached playback geometry is based on the previous nozzle locations.
        self._playback_cache = None
        self._stop_trajectory_playback(reset=True)
        self._render_product(reset_camera=False)
        return True

    def _add_trajectory_visualization(self):
        """Display independent nozzle spray points at the configured stand-off."""
        data = self.trajectory_data
        if data is None:
            return

        transform = self.trajectory_product_transform
        rotation = transform[:3, :3]
        translation = transform[:3, 3]

        # Stage 3 already calculates nozzle_points as
        # surface_points + standoff * surface_normals in source CAD units.
        # Display those nozzle locations, not the target surface samples.
        # Keep each point independent: no paths, connectors, footprints,
        # arrows, orientation frames, or gun geometry in this simple preview.
        spray_points = (
            np.asarray(data["nozzle_points"], dtype=float) @ rotation.T
            + translation
        )
        if len(spray_points) == 0:
            return

        self.plotter.add_points(
            spray_points,
            color="#00E676",
            point_size=7,
            render_points_as_spheres=True,
            pickable=False,
        )

    @staticmethod
    def _format_playback_duration(seconds):
        """Format a non-negative duration as MM:SS or HH:MM:SS."""
        value = max(0, int(round(float(seconds))))
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _pause_playback_wall_clock(self):
        started_at = self._playback_wall_started_at
        if started_at is not None:
            self._playback_wall_elapsed_s += max(
                0.0, time.monotonic() - started_at
            )
            self._playback_wall_started_at = None

    def _update_trajectory_time_label(self, index=None):
        """Show point progress only; robot timing is intentionally unconfigured."""
        label = getattr(self, "trajectory_time_label", None)
        if label is None:
            return
        total = 0
        if isinstance(self.trajectory_data, dict):
            total = len(self.trajectory_data.get("nozzle_points", []))
        current = self._playback_index if index is None else int(index)
        label.setText(
            f"VISUAL POINT {max(0, current) + 1:,} / {total:,}"
        )

    def is_trajectory_playing(self):
        """Return True only while the trajectory playback timer is running."""
        return bool(
            hasattr(self, "_playback_timer")
            and self._playback_timer.isActive()
        )

    def _notify_playback_state_changed(self):
        """Notify the owning workflow window when playback starts or stops."""
        callback = getattr(self, "playback_state_changed_callback", None)
        if callable(callback):
            callback(self.is_trajectory_playing())

    def _stop_trajectory_playback(self, reset=False):
        if hasattr(self, "_playback_timer"):
            self._playback_timer.stop()
        self._pause_playback_wall_clock()
        self._notify_playback_state_changed()
        if hasattr(self, "trajectory_play_button"):
            self.trajectory_play_button.setText("▶")
        self._notify_playback_state_changed()
        if reset:
            actors = list(self._playback_gun_actors)
            actors.extend((
                self._playback_path_actor,
                self._playback_nozzle_actor,
                self._playback_spray_actor,
                self._playback_spray_sheet_actor,
            ))
            seen = set()
            for actor in actors:
                if actor is None or id(actor) in seen:
                    continue
                seen.add(id(actor))
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
            self._playback_path_actor = None
            self._playback_nozzle_actor = None
            self._playback_gun_actors = []
            self._playback_spray_actor = None
            self._playback_spray_polydata = None
            self._playback_spray_sheet_actor = None
            self._playback_index = 0
            self._playback_elapsed_s = 0.0
            self._playback_wall_elapsed_s = 0.0
            self._playback_wall_started_at = None
            self._playback_finished = False
            self._playback_last_path_render_index = -1
            self._playback_cache = None
            if hasattr(self, "trajectory_coverage_bar"):
                self.trajectory_coverage_bar.setValue(0)
            if hasattr(self, "trajectory_coverage_label"):
                self.trajectory_coverage_label.setText("0.0% | 0.000 / 0.000 area")
            if hasattr(self, "trajectory_thickness_label"):
                self.trajectory_thickness_label.setText(
                    "PREDICTED DRY FILM THICKNESS | 0.00 µm — RESET"
                )
            if hasattr(self, "trajectory_correction_label"):
                self.trajectory_correction_label.setText(
                    "COVERAGE CORRECTION | RESET — RUN PLAYBACK TO ANALYZE"
                )
            if hasattr(self, "trajectory_spray_state_label"):
                self.trajectory_spray_state_label.setText("● SPRAY OFF")
            self._restore_trajectory_surface_base_colors()
            if hasattr(self, "trajectory_playback_slider"):
                self.trajectory_playback_slider.blockSignals(True)
                self.trajectory_playback_slider.setValue(0)
                self.trajectory_playback_slider.blockSignals(False)
            if hasattr(self, "trajectory_playback_label"):
                total = len(self.trajectory_data["nozzle_points"]) if self.trajectory_data is not None else 0
                self.trajectory_playback_label.setText(f"0 / {total}")

    def update_coating_process_preview(self, coating_process):
        """Apply saved process settings to the loaded trajectory without restarting the app."""
        if not isinstance(coating_process, dict):
            raise TypeError("coating_process must be a dictionary.")
        if self.trajectory_data is None:
            self._update_film_thickness_legend(
                coating_process.get("target_dry_film_thickness_um", 0.0)
            )
            return
        parameters = dict(self.trajectory_data.get("parameters", {}))
        parameters["coating_process"] = dict(coating_process)
        self.trajectory_data["parameters"] = parameters
        self._stop_trajectory_playback(reset=True)
        self._update_film_thickness_legend(
            coating_process.get("target_dry_film_thickness_um", 0.0)
        )
        self._update_trajectory_playback_visuals(0, update_coverage=False)
        if (
            hasattr(self, "trajectory_thickness_checkbox")
            and self.trajectory_thickness_checkbox.isChecked()
        ):
            self._update_film_thickness_visualization()
        self._update_trajectory_time_label(0)

    def _prepare_trajectory_playback_cache(self):
        if self.trajectory_data is None:
            return None
        if self._playback_cache is not None:
            return self._playback_cache

        data = self.trajectory_data
        transform = self.trajectory_product_transform
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        parameters = data.get("parameters", {})
        profile = parameters.get("sprayer_profile", {})
        if not isinstance(profile, dict):
            profile = {}

        nozzle_points = data["nozzle_points"] @ rotation.T + translation
        spray_directions = data["spray_directions"] @ rotation.T
        direction_lengths = np.linalg.norm(spray_directions, axis=1)
        valid_directions = direction_lengths > 1e-12
        spray_directions[valid_directions] /= direction_lengths[valid_directions, None]

        if "nozzle_frames" in data:
            nozzle_frames = np.einsum(
                "ij,njk->nik", rotation, data["nozzle_frames"]
            )
        else:
            nozzle_frames = np.repeat(np.eye(3)[None, :, :], len(nozzle_points), axis=0)
            for index, direction in enumerate(spray_directions):
                z_axis = direction / max(float(np.linalg.norm(direction)), 1e-12)
                reference = np.array([1.0, 0.0, 0.0])
                x_axis = reference - np.dot(reference, z_axis) * z_axis
                if np.linalg.norm(x_axis) < 1e-8:
                    reference = np.array([0.0, 1.0, 0.0])
                    x_axis = reference - np.dot(reference, z_axis) * z_axis
                x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
                y_axis = np.cross(z_axis, x_axis)
                y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
                nozzle_frames[index] = np.column_stack((x_axis, y_axis, z_axis))

        face_count = len(self.current_mesh.faces)
        if self.face_status_labels is None:
            # Fail closed: trajectory-referenced faces are NOT a valid substitute
            # for the complete Stage 2-approved target surface.
            target_face_mask = np.zeros(face_count, dtype=bool)
            target_mask_status = "MISSING_STAGE2_FACE_STATUS"
        else:
            target_face_mask = build_paintable_face_mask(
                self.face_status_labels, face_count
            )
            target_mask_status = "READY"
        target_face_ids = np.flatnonzero(target_face_mask)
        coating_process = parameters.get("coating_process", {})
        try:
            deposition_readiness, deposition_missing_inputs = coating_model_readiness(
                coating_process
            )
        except (TypeError, ValueError):
            deposition_readiness, deposition_missing_inputs = (
                "INPUTS_INCOMPLETE", ["valid coating process parameters"]
            )
        deposition_readiness = "INPUTS_INCOMPLETE"
        deposition_missing_inputs = list(deposition_missing_inputs)
        deposition_missing_inputs.append("robot motion timing (not configured)")
        faces = np.asarray(self.current_mesh.faces, dtype=np.int64)
        vertices = np.asarray(self.current_mesh.vertices, dtype=float)
        triangles = vertices[faces[target_face_ids]]
        # Four deterministic samples per triangle (three edge midpoints
        # and centroid) replace the former seven-point sampling grid.
        barycentric = np.asarray([
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ], dtype=float)
        triangles_world = triangles @ rotation.T + translation
        face_samples = np.einsum("sv,fvc->fsc", barycentric, triangles).reshape(-1, 3)
        face_samples = face_samples @ rotation.T + translation

        face_normals = np.asarray(self.current_mesh.face_normals, dtype=float)[target_face_ids]
        face_normals = face_normals @ rotation.T
        face_normals /= np.maximum(
            np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12
        )
        sample_normals = np.repeat(face_normals, len(barycentric), axis=0)
        face_areas = np.asarray(self.current_mesh.area_faces, dtype=float)[target_face_ids]
        sample_count_per_face = len(barycentric)
        target_area = float(np.sum(face_areas))

        try:
            from scipy.spatial import cKDTree
            surface_tree = cKDTree(face_samples)
        except Exception:
            surface_tree = None

        # Build a spatially accelerated locator over the COMPLETE product
        # mesh. Non-target faces still physically occlude the spray.
        mesh_faces = np.asarray(self.current_mesh.faces, dtype=np.int64)
        mesh_cell_array = np.column_stack((
            np.full(len(mesh_faces), 3, dtype=np.int64),
            mesh_faces,
        )).reshape(-1)
        mesh_vertices_world = vertices @ rotation.T + translation
        occlusion_polydata = pv.PolyData(
            mesh_vertices_world, mesh_cell_array
        )
        occlusion_locator = vtkOBBTree()
        occlusion_locator.SetDataSet(occlusion_polydata)
        occlusion_locator.BuildLocator()
        mesh_bounds = np.asarray(self.current_mesh.bounds, dtype=np.float64)
        mesh_diagonal = float(np.linalg.norm(mesh_bounds[1] - mesh_bounds[0]))
        ray_tolerance = max(mesh_diagonal * 1e-7, 1e-8)

        source_unit = self.source_unit
        mm_per_unit = MM_PER_UNIT.get(source_unit, 1.0)
        standoff_units = float(parameters.get(
            "standoff_coordinate_units",
            float(profile.get("standoff_mm", parameters.get("standoff_mm", 180.0))) / mm_per_unit,
        ))
        cone_angle = float(profile.get("spray_cone_angle_deg", 0.0) or 0.0)
        cone_angle = float(np.clip(cone_angle, 0.0, 150.0))
        half_angle = math.radians(cone_angle * 0.5)
        cone_tangent = math.tan(half_angle)
        cone_cosine = max(math.cos(half_angle), 0.2)
        pattern_type = "round_cone"
        standoff_mm = standoff_units * mm_per_unit
        footprint_width_units = 2.0 * standoff_units * cone_tangent
        footprint_thickness_units = footprint_width_units

        paint_color_text = str(
            self._trajectory_paint_color_hex or profile.get("paint_color", "#D95B43")
        ).strip()
        if not paint_color_text.startswith("#"):
            paint_color_text = "#" + paint_color_text
        try:
            paint_rgb = np.asarray([
                int(paint_color_text.lstrip("#")[offset:offset + 2], 16)
                for offset in (0, 2, 4)
            ], dtype=float)
        except (ValueError, IndexError):
            paint_rgb = np.asarray([217.0, 91.0, 67.0], dtype=float)
            paint_color_text = "#D95B43"
        self._trajectory_paint_color_hex = paint_color_text

        display_face_ids = (
            np.flatnonzero(self._trajectory_surface_face_mask)
            if self._trajectory_surface_face_mask is not None
            else np.empty(0, dtype=np.int64)
        )
        face_to_display_index = np.full(len(self.current_mesh.faces), -1, dtype=np.int64)
        face_to_display_index[display_face_ids] = np.arange(len(display_face_ids), dtype=np.int64)
        target_display_indices = face_to_display_index[target_face_ids]

        segment_ids = np.asarray(data["segment_ids"], dtype=np.int64)
        spray_on_mask = np.ones(len(segment_ids), dtype=bool)
        if len(segment_ids) > 1:
            spray_on_mask[1:] = segment_ids[1:] == segment_ids[:-1]
        # Precompute spray-OFF boundaries once; playback ticks must not scan
        # the complete trajectory to rediscover the same indices.
        spray_off_boundary_indices = np.flatnonzero(~spray_on_mask)

        self._playback_cache = {
            "nozzle_points": nozzle_points,
            "spray_directions": spray_directions,
            "nozzle_frames": nozzle_frames,
            "segment_ids": segment_ids,
            "spray_on_mask": spray_on_mask,
            "spray_off_boundary_indices": spray_off_boundary_indices,
            "face_samples": face_samples,
            "sample_normals": sample_normals,
            "face_areas": face_areas,
            "sample_area_mm2": np.repeat(face_areas / sample_count_per_face, sample_count_per_face) * (mm_per_unit ** 2),
            "target_face_ids": target_face_ids,
            "target_display_indices": target_display_indices,
            "sample_patch_ids": (
                np.repeat(
                    self.trajectory_face_patch_labels[target_face_ids],
                    sample_count_per_face,
                )
                if self.trajectory_face_patch_labels is not None
                else np.full(len(face_samples), -1, dtype=np.int64)
            ),
            "coverage_correction_plan": None,
            "target_area": target_area,
            "target_mask_status": target_mask_status,
            "coating_process": dict(coating_process) if isinstance(coating_process, dict) else {},
            "deposition_readiness": deposition_readiness,
            "deposition_missing_inputs": list(deposition_missing_inputs),
            "deposition_sample_thickness_um": np.zeros(len(face_samples), dtype=np.float64),
            "deposition_sample_volume_mm3": np.zeros(len(face_samples), dtype=np.float64),
            "deposition_face_thickness_um": np.zeros(face_count, dtype=np.float64),
            "deposition_processed_index": -1,
            "deposition_input_volume_mm3": 0.0,
            "deposition_total_volume_mm3": 0.0,
            "area_display_scale": (
                mm_per_unit ** 2 / 1_000_000.0
                if source_unit in MM_PER_UNIT else 1.0
            ),
            "area_display_unit": (
                "m²" if source_unit in MM_PER_UNIT else "coordinate units²"
            ),
            "surface_tree": surface_tree,
            "occlusion_polydata": occlusion_polydata,
            "occlusion_locator": occlusion_locator,
            "ray_intersection_points": vtkPoints(),
            "ray_intersection_cell_ids": vtkIdList(),
            "ray_tolerance": ray_tolerance,
            "last_hit_path_index": -1,
            "last_hit_sample_indices": np.empty(0, dtype=np.int64),
            "target_triangles_world": triangles_world,
            "coverage_sample_hits": np.zeros(len(face_samples), dtype=bool),
            "coverage_processed_index": -1,
            "coverage_render_stride": 4,
            "coverage_last_render_index": -1,
            "path_render_stride": max(1, int(np.ceil(len(nozzle_points) / 500.0))),
            "sample_count_per_face": sample_count_per_face,
            "cone_tangent": cone_tangent,
            "cone_cosine": cone_cosine,
            "standoff_units": max(standoff_units, 1e-9),
            "pattern_type": pattern_type,
            "footprint_width_units": footprint_width_units,
            "footprint_thickness_units": footprint_thickness_units,
            "footprint_width_mm": footprint_width_units * mm_per_unit,
            "footprint_thickness_mm": footprint_thickness_units * mm_per_unit,
            "paint_rgb": paint_rgb,
            "profile": dict(profile),
            "mm_per_unit": mm_per_unit,
        }
        if (
            hasattr(self, "trajectory_thickness_legend_label")
            and deposition_readiness == "INPUTS_READY_UNCALIBRATED"
        ):
            self._update_film_thickness_legend(
                coating_process.get(
                    "target_dry_film_thickness_um",
                    DEFAULT_COATING_PROCESS["target_dry_film_thickness_um"],
                )
            )
        return self._playback_cache

    def _set_trajectory_surface_rgb(self, rgb):
        """Update paint-preview RGB while preserving each face's alpha."""
        polydata = self._trajectory_surface_polydata
        alpha = self._trajectory_surface_base_alpha
        if polydata is None or alpha is None:
            return
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.shape != (len(alpha), 3):
            return
        rgba = np.column_stack((rgb, alpha)).astype(np.uint8, copy=False)
        polydata.cell_data["Paint Preview RGBA"] = rgba
        array = polydata.GetCellData().GetArray("Paint Preview RGBA")
        if array is not None:
            array.Modified()
        polydata.Modified()

    def _restore_trajectory_surface_base_colors(self):
        base_rgb = self._trajectory_surface_base_rgb
        if base_rgb is None:
            return
        try:
            self._set_trajectory_surface_rgb(base_rgb)
            if self._pose_actor is not None:
                self._pose_actor.GetMapper().Update()
        except Exception:
            pass

    def _get_surface_sample_hits_from_spray(self, path_index):
        """Return visible mesh samples inside the spray footprint.

        The footprint test is only the geometric envelope. A VTK OBB-tree
        ray query then rejects samples whose nozzle-to-surface segment
        intersects any nearer product triangle, including non-paintable faces.
        """
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return np.empty(0, dtype=np.int64)
        if cache["last_hit_path_index"] == int(path_index):
            return cache["last_hit_sample_indices"].copy()
        if cache["cone_tangent"] <= 0.0:
            return np.empty(0, dtype=np.int64)
        nozzle = cache["nozzle_points"][path_index]
        direction = cache["spray_directions"][path_index]
        if not np.all(np.isfinite(nozzle)) or np.linalg.norm(direction) <= 1e-12:
            return np.empty(0, dtype=np.int64)

        max_axial = cache["standoff_units"] / cache["cone_cosine"] * 1.15
        search_radius = max_axial / cache["cone_cosine"] * 1.02
        tree = cache["surface_tree"]
        if tree is not None:
            candidates = np.asarray(tree.query_ball_point(nozzle, search_radius), dtype=np.int64)
        else:
            delta_all = cache["face_samples"] - nozzle
            candidates = np.flatnonzero(
                np.einsum("ij,ij->i", delta_all, delta_all) <= search_radius * search_radius
            )
        if len(candidates) == 0:
            cache["last_hit_path_index"] = int(path_index)
            cache["last_hit_sample_indices"] = np.empty(0, dtype=np.int64)
            return np.empty(0, dtype=np.int64)

        delta = cache["face_samples"][candidates] - nozzle
        axial = delta @ direction
        frame = cache["nozzle_frames"][path_index]
        local_x = delta @ frame[:, 0]
        local_y = delta @ frame[:, 1]
        radial = np.sqrt(local_x * local_x + local_y * local_y)
        inside_pattern = radial <= axial * cache["cone_tangent"]

        facing = np.einsum(
            "ij,j->i", cache["sample_normals"][candidates], -direction
        ) > 0.02
        inside = (
            (axial > 0.0) & (axial <= max_axial)
            & inside_pattern & facing
        )
        footprint_candidates = candidates[inside]
        if len(footprint_candidates) == 0:
            visible = np.empty(0, dtype=np.int64)
        else:
            locator = cache["occlusion_locator"]
            tolerance = cache["ray_tolerance"]
            visible_indices = []
            # These values are invariant for every candidate ray in this
            # playback frame. Resolve them once rather than once per sample.
            ray_origin = tuple(float(v) for v in nozzle)
            intersection_points = cache["ray_intersection_points"]
            intersection_cell_ids = cache["ray_intersection_cell_ids"]
            for sample_index in footprint_candidates:
                target = cache["face_samples"][sample_index]
                intersection_points.SetNumberOfPoints(0)
                intersection_cell_ids.SetNumberOfIds(0)
                locator.IntersectWithLine(
                    ray_origin,
                    tuple(float(v) for v in target),
                    intersection_points,
                    intersection_cell_ids,
                )
                intersection_count = intersection_points.GetNumberOfPoints()
                if intersection_count:
                    # Read the reusable VTK buffer as a NumPy view. This avoids
                    # allocating one Python tuple per intersection on every ray.
                    intersections = vtk_to_numpy(
                        intersection_points.GetData()
                    )[:intersection_count]
                else:
                    intersections = np.empty((0, 3), dtype=np.float64)
                if not is_line_of_sight_occluded(
                    intersections, nozzle, target, tolerance
                ):
                    visible_indices.append(int(sample_index))
            visible = np.asarray(visible_indices, dtype=np.int64)

        cache["last_hit_path_index"] = int(path_index)
        cache["last_hit_sample_indices"] = visible.copy()
        return visible


    def _mark_surface_samples_from_spray(self, path_index):
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return
        hit_samples = self._get_surface_sample_hits_from_spray(path_index)
        if len(hit_samples):
            mark_sample_hits(
                cache["coverage_sample_hits"], hit_samples, spray_on=True
            )

    def _update_current_spray_footprint(self, path_index):
        """Illuminate only target mesh triangles reached by the current spray sample."""
        cache = self._prepare_trajectory_playback_cache()
        actor = self._playback_spray_actor
        polydata = self._playback_spray_polydata
        if cache is None or actor is None or polydata is None:
            return
        # Keep one RGBA array attached to the VTK polydata. Only clear the
        # cells highlighted by the previous frame and write the new footprint;
        # avoid allocating and copying an entire target-face array per frame.
        rgba = cache["current_footprint_rgba"]
        previous_faces = cache["current_footprint_face_positions"]
        if len(previous_faces):
            rgba[previous_faces] = 0

        current_faces = np.empty(0, dtype=np.int64)
        known = True
        if cache["spray_on_mask"][path_index] and known:
            hits = self._get_surface_sample_hits_from_spray(path_index)
            if len(hits):
                current_faces = np.unique(
                    hits // cache["sample_count_per_face"]
                )
                rgba[current_faces] = [
                    *np.clip(np.rint(cache["paint_rgb"]), 0, 255).astype(np.uint8),
                    190,
                ]

        cache["current_footprint_face_positions"] = current_faces
        vtk_array = polydata.GetCellData().GetArray("Spray Footprint RGBA")
        if vtk_array is not None:
            vtk_array.Modified()
        polydata.Modified()
        actor.SetVisibility(bool(len(current_faces)))



    def _accumulate_film_thickness_for_path(self, path_index):
        """Do not infer film thickness without an explicitly configured motion timeline."""
        cache = self._prepare_trajectory_playback_cache()
        if cache is not None:
            cache["deposition_processed_index"] = int(path_index)
            if hasattr(self, "trajectory_thickness_label"):
                self.trajectory_thickness_label.setText(
                    "PREDICTED DRY FILM THICKNESS | N/A — MOTION TIMING NOT PROVIDED"
                )
        return

    def _update_film_thickness_legend(self, target_um):
        """Show the exact reference colors and target-relative values used by the renderer."""
        target = float(target_um)
        if not math.isfinite(target) or target <= 0.0:
            self.trajectory_thickness_legend_label.setText(
                "FILM COLOR SCALE | unavailable — set a positive target thickness"
            )
            return

        labels = (
            ("<25%", 0.0, "UNPAINTED / TRACE"),
            ("25%", 0.25, "25–<50%"),
            ("50%", 0.50, "50–<75%"),
            ("75%", 0.75, "75–<100%"),
            ("100%", 1.00, "TARGET REACHED"),
            (">100%", 1.01, "OVER TARGET"),
        )
        entries = []
        for color_hex, (threshold_label, ratio, meaning) in zip(
            FILM_THICKNESS_COLOR_HEX,
            labels,
        ):
            thickness = target * ratio
            value = f"{thickness:.1f} µm" if ratio > 0.0 else "0 µm"
            swatch = (
                f'<span style="color:{color_hex}; font-size:15px;">■</span> '
                f'<span style="color:#E5EDF2;">{threshold_label} ({value})</span> '
                f'<span style="color:#AFC2CB;">{meaning}</span>'
            )
            entries.append(swatch)

        self.trajectory_thickness_legend_label.setText(
            "FILM THICKNESS COLOR KEY  |  " + " &nbsp; ".join(entries)
        )

    def _update_film_thickness_visualization(self):
        """Render target-face predicted dry-film thickness relative to target."""
        cache = self._prepare_trajectory_playback_cache()
        if cache is None or cache["deposition_readiness"] != "INPUTS_READY_UNCALIBRATED":
            if hasattr(self, "trajectory_thickness_label"):
                self.trajectory_thickness_label.setText(
                    "PREDICTED DRY FILM THICKNESS | N/A — INPUTS INCOMPLETE"
                )
            return
        if (
            self._trajectory_surface_polydata is None
            or self._trajectory_surface_base_rgb is None
        ):
            return
        target = float(cache["coating_process"]["target_dry_film_thickness_um"])
        if target <= 0.0:
            return
        base = self._trajectory_surface_base_rgb.copy()
        display_ids = cache["target_display_indices"]
        valid = display_ids >= 0
        face_values = cache["deposition_face_thickness_um"][cache["target_face_ids"]]
        self._update_film_thickness_legend(target)
        mapped = map_film_thickness_to_rgb(face_values, target)
        base[display_ids[valid]] = mapped[valid]
        self._set_trajectory_surface_rgb(base)
        # Include every Stage 2 target face, including zero-film faces.
        # Statistics are weighted by physical triangle area, not face count.
        target_areas = cache["face_areas"]
        if len(face_values) == 0:
            self.trajectory_thickness_label.setText(
                "PREDICTED DRY FILM [µm] | N/A — NO STAGE 2 TARGET FACES"
            )
            return
        stats = calculate_film_thickness_statistics(face_values, target_areas, target)
        self.trajectory_thickness_label.setText(
            "PREDICTED DRY FILM [µm] | "
            f"MIN {stats['min_um']:.1f}  MEAN {stats['mean_um']:.1f}  "
            f"P95 {stats['p95_um']:.1f}  MAX {stats['max_um']:.1f}  "
            f"IN BAND 90–110% {stats['area_in_target_band_percent']:.1f}%  "
            f"UNDER {stats['area_below_target_band_percent']:.1f}%  "
            f"OVER {stats['area_above_target_band_percent']:.1f}% "
            f"(TARGET {target:.1f} µm) | UNCALIBRATED"
        )
        self.trajectory_thickness_label.setToolTip(
            "Predicted dry-film thickness from the time-integrated Double-Beta "
            "spray model. The 90–110% in-band percentage is area-weighted; "
            "under-band and over-band areas are reported separately. Color scale: "
            "grey=<25%, blue=25%, cyan=50%, green=75%, yellow=100%, "
            "red=>100%. Colors are discrete target-relative bands. Only visible samples "
            "inside the spray footprint receive deposition. The model is not "
            "calibrated; valve ON/OFF delays, evaporation, atomization and "
            "measured coupon validation are not included. "
            f"Dry paint supplied: {cache['deposition_input_volume_mm3']:.3f} mm³; "
            f"deposited on modeled surface: {cache['deposition_total_volume_mm3']:.3f} mm³."
        )

    def _update_coverage_correction_plan(self):
        """Analyze the complete Stage-2 target after playback and propose deficits."""
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return None
        if cache["target_mask_status"] != "READY" or len(cache["face_samples"]) == 0:
            self.trajectory_correction_label.setText(
                "COVERAGE CORRECTION | N/A — COMPLETE STAGE 2 TARGET MASK REQUIRED"
            )
            cache["coverage_correction_plan"] = None
            return None
        if cache["deposition_readiness"] != "INPUTS_READY_UNCALIBRATED":
            missing = ", ".join(cache["deposition_missing_inputs"])
            self.trajectory_correction_label.setText(
                "COVERAGE CORRECTION | N/A — PROCESS INPUTS REQUIRED: "
                + missing.upper()
            )
            cache["coverage_correction_plan"] = None
            return None
        process = cache["coating_process"]
        parameters = self.trajectory_data.get("parameters", {})
        sampling_spacing_mm = float(parameters.get("sampling_spacing_mm", 10.0))
        footprint_width_mm = float(cache["footprint_width_mm"])
        # A conservative spatial grouping limit: correction waypoints remain
        # separated at patch boundaries and abrupt normal changes.
        max_gap_mm = max(
            3.0 * sampling_spacing_mm,
            0.75 * footprint_width_mm,
            1.0,
        )
        # Deficit samples are cached in Viewer WORLD coordinates. Convert
        # them back to PRODUCT_CAD before generating correction waypoints.
        from core.spray_coverage_optimizer import world_samples_to_product_cad_mm
        points_cad_mm, normals_cad = world_samples_to_product_cad_mm(
            points_world=cache["face_samples"],
            normals_world=cache["sample_normals"],
            product_transform_4x4=self.trajectory_product_transform,
            mm_per_unit=cache["mm_per_unit"],
        )
        target_mask = np.ones(len(points_cad_mm), dtype=bool)
        plan = build_coverage_correction_plan(
            sample_points_mm=points_cad_mm,
            sample_normals=normals_cad,
            sample_area_mm2=cache["sample_area_mm2"],
            target_mask=target_mask,
            reached_mask=cache["coverage_sample_hits"],
            thickness_um=cache["deposition_sample_thickness_um"],
            target_thickness_um=float(
                process["target_dry_film_thickness_um"]
            ),
            patch_ids=cache["sample_patch_ids"],
            standoff_mm=float(cache["standoff_units"] * cache["mm_per_unit"]),
            max_gap_mm=max_gap_mm,
            lower_ratio=0.90,
            upper_ratio=1.10,
            max_normal_change_deg=30.0,
        )
        cache["coverage_correction_plan"] = plan
        analysis = plan["analysis"]
        strokes = plan["correction_strokes"]
        stroke_count = len(strokes["stroke_ranges"])
        waypoint_count = len(strokes["source_sample_indices"])
        if hasattr(self, "trajectory_correction_apply_button"):
            self.trajectory_correction_apply_button.setEnabled(
                stroke_count > 0
                and not self._correction_preview_appended
                and self._playback_finished
            )
        unreached_area = float(np.sum(
            cache["sample_area_mm2"][analysis["unreached_sample_indices"]]
        ))
        unreached_percent = (
            100.0 * unreached_area / analysis["target_area_mm2"]
            if analysis["target_area_mm2"] > 0.0 else 0.0
        )
        self.trajectory_correction_label.setText(
            "SURFACE DEFICIT | "
            f"REACH {analysis['geometric_reach_percent']:.1f}%  "
            f"BELOW 90% DFT {analysis['below_target_area_percent']:.1f}%  "
            f"IN BAND {analysis['in_target_band_area_percent']:.1f}%  "
            f"OVER {analysis['over_target_area_percent']:.1f}%  "
            f"UNREACHED {unreached_percent:.1f}%\n"
            "CORRECTION CANDIDATES | "
            f"{stroke_count} STROKES / {waypoint_count} WAYPOINTS "
            "| PRODUCT_CAD mm | PREDICTED ONLY — NOT EXECUTION READY"
        )
        self.trajectory_correction_label.setToolTip(
            "Area-weighted analysis of every Stage-2 paintable sample; excluded "
            "faces are omitted. Deficits are samples below 90% of target dry-film "
            "thickness. Candidate paths are grouped by Stage-1 patch, spatial gap "
            "and surface-normal change. They are not collision checked, visibility "
            "rechecked from their new nozzle poses, robot-IK checked, or validated "
            "against calibrated spray deposition. Current process inputs are "
            "uncalibrated. Do not execute these candidates on a robot."
        )
        return plan

    def _apply_coverage_correction_preview(self):
        """Keep correction strokes disabled until robot motion planning is added."""
        self.trajectory_correction_label.setText(
            "CORRECTION APPEND | DISABLED — ROBOT MOTION PLANNING NOT CONFIGURED"
        )
        self.trajectory_correction_apply_button.setEnabled(False)
        return

    def _on_film_thickness_visibility_changed(self, checked):
        cache = self._prepare_trajectory_playback_cache()
        if checked and (
            cache is None
            or cache["deposition_readiness"] != "INPUTS_READY_UNCALIBRATED"
        ):
            self.trajectory_thickness_checkbox.blockSignals(True)
            self.trajectory_thickness_checkbox.setChecked(False)
            self.trajectory_thickness_checkbox.blockSignals(False)
            if hasattr(self, "trajectory_thickness_label"):
                self.trajectory_thickness_label.setText(
                    "PREDICTED DRY FILM THICKNESS | N/A — PROCESS INPUTS INCOMPLETE"
                )
            return
        if checked:
            self._update_film_thickness_visualization()
        else:
            self._restore_trajectory_surface_base_colors()
            if cache is not None and cache["coverage_processed_index"] >= 0:
                old_stride = cache["coverage_render_stride"]
                cache["coverage_render_stride"] = 1
                try:
                    self._update_paint_coverage_visualization(
                        cache["coverage_processed_index"]
                    )
                finally:
                    cache["coverage_render_stride"] = old_stride
        self.plotter.render()

    def _update_paint_coverage_visualization(self, index):
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return

        rewound = index < cache["coverage_processed_index"]
        if rewound:
            cache["coverage_correction_plan"] = None
            if hasattr(self, "trajectory_correction_apply_button"):
                self.trajectory_correction_apply_button.setEnabled(False)
            if hasattr(self, "trajectory_correction_label"):
                self.trajectory_correction_label.setText(
                    "COVERAGE CORRECTION | PLAYBACK REWOUND — ANALYSIS INVALIDATED"
                )
            cache["coverage_sample_hits"].fill(False)
            cache["coverage_processed_index"] = -1
            cache["coverage_last_render_index"] = -1
            cache["deposition_sample_thickness_um"].fill(0.0)
            cache["deposition_sample_volume_mm3"].fill(0.0)
            cache["deposition_face_thickness_um"].fill(0.0)
            cache["deposition_processed_index"] = -1
            cache["deposition_input_volume_mm3"] = 0.0
            cache["deposition_total_volume_mm3"] = 0.0

        final_index = len(cache["nozzle_points"]) - 1
        stride = cache["coverage_render_stride"]
        if (
            not rewound
            and index > 0
            and index < final_index
            and index % stride != 0
        ):
            return

        for path_index in range(
            cache["coverage_processed_index"] + 1, index + 1
        ):
            if cache["spray_on_mask"][path_index]:
                self._mark_surface_samples_from_spray(path_index)
            self._accumulate_film_thickness_for_path(path_index)
        cache["coverage_processed_index"] = max(
            cache["coverage_processed_index"], index
        )

        # Samples are stored face-contiguously; reshape avoids a full-mesh
        # bincount allocation on every coverage refresh.
        (
            face_coverage,
            painted_area,
            target_area,
            coverage_percent,
        ) = calculate_area_weighted_coverage(
            cache["face_areas"],
            cache["coverage_sample_hits"],
            cache["sample_count_per_face"],
        )
        # Keep the denominator immutable and explicit: every Stage 2 paintable
        # candidate face, including faces never referenced by the trajectory.
        if not np.isclose(target_area, cache["target_area"], rtol=1e-10, atol=1e-12):
            raise RuntimeError("Spray coverage target area changed during playback.")

        if (
            self._trajectory_surface_polydata is not None
            and self._trajectory_surface_face_mask is not None
            and self._trajectory_surface_base_rgb is not None
            and not (
                hasattr(self, "trajectory_thickness_checkbox")
                and self.trajectory_thickness_checkbox.isChecked()
            )
        ):
            base = self._trajectory_surface_base_rgb.astype(float)
            face_fraction = np.zeros(len(base), dtype=float)
            valid_display = cache["target_display_indices"] >= 0
            face_fraction[cache["target_display_indices"][valid_display]] = (
                face_coverage[valid_display]
            )
            painted = (
                base * (1.0 - face_fraction[:, None])
                + cache["paint_rgb"][None, :] * face_fraction[:, None]
            )
            colors = np.clip(np.rint(painted), 0, 255).astype(np.uint8)
            self._set_trajectory_surface_rgb(colors)
            # The mapper already references this polydata. Marking the changed
            # VTK array is sufficient; avoid rebuilding/updating the mapper.
            cache["coverage_last_render_index"] = index

        if hasattr(self, "trajectory_coverage_bar"):
            self.trajectory_coverage_bar.setValue(
                int(round(np.clip(coverage_percent, 0.0, 100.0) * 10.0))
            )
        if hasattr(self, "trajectory_thickness_checkbox"):
            ready = cache["deposition_readiness"] == "INPUTS_READY_UNCALIBRATED"
            self.trajectory_thickness_checkbox.setEnabled(ready)
            if not ready and self.trajectory_thickness_checkbox.isChecked():
                self.trajectory_thickness_checkbox.blockSignals(True)
                self.trajectory_thickness_checkbox.setChecked(False)
                self.trajectory_thickness_checkbox.blockSignals(False)
            if hasattr(self, "trajectory_thickness_label"):
                if ready:
                    target = float(cache["coating_process"]["target_dry_film_thickness_um"])
                    face_values = cache["deposition_face_thickness_um"][cache["target_face_ids"]]
                    target_areas = cache["face_areas"]
                    if len(face_values) == 0:
                        self.trajectory_thickness_label.setText(
                            "PREDICTED DRY FILM [µm] | N/A — NO STAGE 2 TARGET FACES"
                        )
                    else:
                        stats = calculate_film_thickness_statistics(face_values, target_areas, target)
                        self.trajectory_thickness_label.setText(
                            "PREDICTED DRY FILM [µm] | "
                            f"MIN {stats['min_um']:.1f}  MEAN {stats['mean_um']:.1f}  "
                            f"P95 {stats['p95_um']:.1f}  MAX {stats['max_um']:.1f}  "
                            f"IN BAND 90–110% {stats['area_in_target_band_percent']:.1f}%  "
            f"UNDER {stats['area_below_target_band_percent']:.1f}%  "
            f"OVER {stats['area_above_target_band_percent']:.1f}% "
            f"(TARGET {target:.1f} µm) | UNCALIBRATED"
                        )
                else:
                    missing = ", ".join(cache["deposition_missing_inputs"])
                    self.trajectory_thickness_label.setText(
                        "PREDICTED DRY FILM THICKNESS | N/A — " + missing.upper()
                    )
        if (
            hasattr(self, "trajectory_thickness_checkbox")
            and self.trajectory_thickness_checkbox.isChecked()
        ):
            self._update_film_thickness_visualization()
        if hasattr(self, "trajectory_coverage_label"):
            model_label = "ROUND CONE"
            if cache["target_mask_status"] != "READY":
                self.trajectory_coverage_label.setText(
                    "N/A — STAGE 2 TARGET MASK REQUIRED"
                )
            elif cache["target_area"] <= 1e-12:
                self.trajectory_coverage_label.setText(
                    "N/A — NO STAGE 2 PAINTABLE TARGET AREA"
                )
            else:
                self.trajectory_coverage_label.setText(
                    f"{coverage_percent:.1f}% SAMPLED REACH | "
                    f"{painted_area * cache['area_display_scale']:.3f} / "
                    f"{cache['target_area'] * cache['area_display_scale']:.3f} "
                    f"{cache['area_display_unit']}"
                )
            if True:
                self.trajectory_coverage_label.setToolTip(
                    "Sampled geometric reach estimate over the complete Stage 2 paintable "
                    "candidate area. Four test points per mesh triangle are used, and "
                    "nozzle-to-sample rays are checked against the complete product mesh. "
                    "This is not deposited paint mass or coating thickness."
                )

    def _create_spray_gun_actors(self):
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return None

        profile = cache["profile"]
        mm_per_unit = cache["mm_per_unit"]
        nozzle_length = max(
            float(profile.get("nozzle_length_mm", 25.0) or 25.0) / mm_per_unit,
            2.0,
        )
        body_length_value = float(profile.get("gun_body_length_mm", 0.0) or 0.0)
        body_diameter_value = float(profile.get("gun_body_diameter_mm", 0.0) or 0.0)
        standoff = cache["standoff_units"]
        body_length = (
            body_length_value / mm_per_unit
            if body_length_value > 0.0 else max(nozzle_length * 2.8, standoff * 0.34)
        )
        body_diameter = (
            body_diameter_value / mm_per_unit
            if body_diameter_value > 0.0 else max(nozzle_length * 0.55, standoff * 0.065)
        )
        orifice = max(
            float(profile.get("nozzle_orifice_mm", 1.4) or 1.4) / mm_per_unit,
            body_diameter * 0.06,
        )

        nozzle_mesh = pv.Cylinder(
            center=(0.0, 0.0, -nozzle_length * 0.5),
            direction=(0.0, 0.0, 1.0),
            radius=max(orifice * 0.9, 0.5),
            height=nozzle_length,
            resolution=20,
        )
        body_mesh = pv.Cylinder(
            center=(0.0, 0.0, -(nozzle_length + body_length * 0.5)),
            direction=(0.0, 0.0, 1.0),
            radius=body_diameter * 0.5,
            height=body_length,
            resolution=24,
        )
        grip_mesh = pv.Cylinder(
            center=(0.0, -body_diameter * 0.62, -(nozzle_length + body_length * 0.48)),
            direction=(0.0, 1.0, 0.0),
            radius=body_diameter * 0.25,
            height=body_diameter * 1.35,
            resolution=20,
        )
        trigger_mesh = pv.Cylinder(
            center=(0.0, body_diameter * 0.48, -(nozzle_length + body_length * 0.28)),
            direction=(0.0, 1.0, 0.0),
            radius=max(body_diameter * 0.045, 0.5),
            height=body_diameter * 0.72,
            resolution=12,
        )

        self._playback_gun_actors = [
            self.plotter.add_mesh(
                body_mesh, color="#C9D4DC", smooth_shading=True,
                specular=0.55, specular_power=30, pickable=False,
            ),
            self.plotter.add_mesh(
                grip_mesh, color="#25333D", smooth_shading=True,
                pickable=False,
            ),
            self.plotter.add_mesh(
                nozzle_mesh, color="#E8EEF2", smooth_shading=True,
                pickable=False,
            ),
            self.plotter.add_mesh(
                trigger_mesh, color="#D9A441", smooth_shading=True,
                pickable=False,
            ),
        ]
        # Surface-conforming overlay: each target triangle can be illuminated
        # only when its samples fall inside the configured spray footprint.
        target_triangles = cache["target_triangles_world"]
        target_points = target_triangles.reshape(-1, 3)
        face_count = len(target_triangles)
        target_faces = np.column_stack([
            np.full(face_count, 3, dtype=np.int64),
            np.arange(face_count, dtype=np.int64) * 3,
            np.arange(face_count, dtype=np.int64) * 3 + 1,
            np.arange(face_count, dtype=np.int64) * 3 + 2,
        ]).reshape(-1)
        self._playback_spray_polydata = pv.PolyData(target_points, target_faces)
        footprint_rgba = np.zeros((face_count, 4), dtype=np.uint8)
        cache["current_footprint_rgba"] = footprint_rgba
        cache["current_footprint_face_positions"] = np.empty(0, dtype=np.int64)
        self._playback_spray_polydata.cell_data["Spray Footprint RGBA"] = (
            footprint_rgba
        )
        self._playback_spray_actor = self.plotter.add_mesh(
            self._playback_spray_polydata,
            scalars="Spray Footprint RGBA",
            rgba=True,
            preference="cell",
            lighting=False,
            pickable=False,
            show_edges=False,
        )
        self._playback_spray_actor.SetVisibility(0)

        # Visible circular-cone spray-state cue.
        sheet_length = cache["standoff_units"]
        sheet_half_width = max(cache["footprint_width_units"] * 0.5, 1e-6)
        # Circular spray volume: nozzle apex to the circular target footprint.
        cone_resolution = 64
        cone_angles = np.linspace(
            0.0, 2.0 * math.pi, cone_resolution, endpoint=False
        )
        cone_ring = np.column_stack((
            sheet_half_width * np.cos(cone_angles),
            sheet_half_width * np.sin(cone_angles),
            np.full(cone_resolution, sheet_length, dtype=float),
        ))
        cone_points = np.vstack((np.zeros((1, 3), dtype=float), cone_ring))
        cone_faces = []
        for cone_index in range(cone_resolution):
            next_index = (cone_index + 1) % cone_resolution
            cone_faces.extend((3, 0, 1 + cone_index, 1 + next_index))
        sheet_mesh = pv.PolyData(
            cone_points, np.asarray(cone_faces, dtype=np.int64)
        )
        self._playback_spray_sheet_actor = self.plotter.add_mesh(
            sheet_mesh,
            color=self._trajectory_paint_color_hex or "#D95B43",
            opacity=0.34,
            show_edges=False,
            edge_color="#FFD08A",
            line_width=2,
            lighting=False,
            pickable=False,
            render=False,
        )
        self._playback_spray_sheet_actor.SetVisibility(0)
        self._playback_nozzle_actor = self._playback_gun_actors[0]
        return self._playback_gun_actors

    def _position_spray_gun(self, index):
        cache = self._prepare_trajectory_playback_cache()
        if cache is None:
            return
        if not self._playback_gun_actors:
            self._create_spray_gun_actors()
        frame = cache["nozzle_frames"][index]
        position = cache["nozzle_points"][index]
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = frame
        matrix[:3, 3] = position
        vtk_matrix = self._vtk_matrix_from_numpy(matrix)
        for actor in self._playback_gun_actors:
            actor.SetOrigin(0.0, 0.0, 0.0)
            actor.SetUserMatrix(vtk_matrix)
        if self._playback_spray_sheet_actor is not None:
            self._playback_spray_sheet_actor.SetOrigin(0.0, 0.0, 0.0)
            self._playback_spray_sheet_actor.SetUserMatrix(vtk_matrix)
            self._playback_spray_sheet_actor.SetVisibility(
                1 if cache["spray_on_mask"][index] else 0
            )

    def _make_playback_path_polydata(self, last_index):
        cache = self._prepare_trajectory_playback_cache()
        points = cache["nozzle_points"][:last_index + 1]
        segments = cache["segment_ids"][:last_index + 1]
        if len(points) == 0:
            return pv.PolyData()

        line_cells = []
        point_offset = 0
        for segment_id in np.unique(segments):
            local = np.flatnonzero(segments == segment_id)
            if len(local) < 2:
                continue
            line_cells.extend([len(local), *local.tolist()])
        polydata = pv.PolyData(points)
        if line_cells:
            polydata.lines = np.asarray(line_cells, dtype=np.int64)
        return polydata

    def _update_trajectory_playback_visuals(self, index, update_coverage=True):
        if self.trajectory_data is None or self.display_mode != "trajectory":
            return
        cache = self._prepare_trajectory_playback_cache()
        nozzle_points = cache["nozzle_points"]
        if len(nozzle_points) == 0:
            return

        index = int(np.clip(index, 0, len(nozzle_points) - 1))
        self._playback_index = index

        path_stride = cache["path_render_stride"]
        path_rewound = index < self._playback_last_path_render_index
        path_due = (
            self._playback_path_actor is None
            or path_rewound
            or index == 0
            or index == len(nozzle_points) - 1
            or index - self._playback_last_path_render_index >= path_stride
        )
        if path_due:
            path = self._make_playback_path_polydata(index)
            if self._playback_path_actor is None:
                if path.n_lines > 0:
                    self._playback_path_actor = self.plotter.add_mesh(
                        path,
                        color="#A9BAC5",
                        line_width=3,
                        opacity=0.28,
                        render_lines_as_tubes=True,
                        lighting=False,
                        pickable=False,
                    )
            else:
                mapper = self._playback_path_actor.GetMapper()
                mapper.SetInputData(path)
                mapper.Update()
            self._playback_last_path_render_index = index

        self._position_spray_gun(index)
        spray_on = bool(cache["spray_on_mask"][index])
        if self._playback_spray_sheet_actor is not None:
            self._playback_spray_sheet_actor.SetVisibility(1 if spray_on else 0)
        self._update_current_spray_footprint(index)
        if hasattr(self, "trajectory_spray_state_label"):
            if spray_on:
                diameter_mm = cache["footprint_width_mm"]
                self.trajectory_spray_state_label.setText(
                    f"SPRAY: ON · ROUND CONE Ø {diameter_mm:.1f} mm"
                )
                self.trajectory_spray_state_label.setStyleSheet(
                    "color: #68D391; font-size: 9px; font-weight: 800; padding: 2px 5px;"
                )
            else:
                self.trajectory_spray_state_label.setText("● SPRAY OFF · MOVE")
                self.trajectory_spray_state_label.setStyleSheet(
                    "color: #91A4AE; font-size: 9px; font-weight: 800; padding: 2px 5px;"
                )
        if update_coverage:
            self._update_paint_coverage_visualization(index)

        total = len(nozzle_points)
        spray_text = "SPRAY ON" if spray_on else "SPRAY OFF"
        self.trajectory_playback_label.setText(
            f"{index + 1:,} / {total:,}  ·  {spray_text}"
        )
        self._update_trajectory_time_label(index)
        self.trajectory_playback_slider.blockSignals(True)
        self.trajectory_playback_slider.setValue(index)
        self.trajectory_playback_slider.blockSignals(False)
        self.plotter.render()

    def _choose_trajectory_paint_color(self):
        """Choose the paint color used by the spray and coverage previews."""
        current = self._trajectory_paint_color_hex or "#D95B43"
        selected = QColorDialog.getColor(
            QColor(current), self, "Select spray paint color"
        )
        if not selected.isValid():
            return

        self._trajectory_paint_color_hex = selected.name().upper()
        if hasattr(self, "trajectory_paint_color_button"):
            self.trajectory_paint_color_button.setStyleSheet(
                "QPushButton { color: %s; font-size: 17px; padding: 0px; "
                "background: #1C303B; border: 1px solid #607986; border-radius: 4px; }"
                % self._trajectory_paint_color_hex
            )
            self.trajectory_paint_color_button.setToolTip(
                "Selected spray paint: %s" % self._trajectory_paint_color_hex
            )

        cache = self._playback_cache
        if cache is not None:
            hex_value = self._trajectory_paint_color_hex.lstrip("#")
            cache["paint_rgb"] = np.asarray(
                [int(hex_value[i:i + 2], 16) for i in (0, 2, 4)],
                dtype=float,
            )
            cache["coverage_sample_hits"].fill(False)
            cache["coverage_processed_index"] = -1
            cache["coverage_last_render_index"] = -1
            if self._playback_spray_sheet_actor is not None:
                self._playback_spray_sheet_actor.GetProperty().SetColor(
                    selected.redF(), selected.greenF(), selected.blueF()
                )
            if self.trajectory_data is not None and self.display_mode == "trajectory":
                self._update_trajectory_playback_visuals(self._playback_index)
                self.plotter.render()

        if getattr(self, "_interactive_spray_display_mode", "thickness") == "paint_color":
            self._interactive_refresh_paint_visual(render=True)

    def _on_trajectory_playback_slider_changed(self, value):
        if self.display_mode != "trajectory" or self.trajectory_data is None:
            return
        self._playback_timer.stop()
        self._pause_playback_wall_clock()
        self._playback_finished = False
        self.trajectory_play_button.setText("▶")
        self._notify_playback_state_changed()
        self._update_trajectory_playback_visuals(value)
        total = len(self.trajectory_data["nozzle_points"])
        if value >= total - 1:
            self._update_coverage_correction_plan()

    def _toggle_trajectory_playback(self):
        if self.trajectory_data is None or self.display_mode != "trajectory":
            return
        total = len(self.trajectory_data["nozzle_points"])
        if total == 0:
            return
        if self._playback_timer.isActive():
            self._playback_timer.stop()
            self._pause_playback_wall_clock()
            self.trajectory_play_button.setText("▶")
            self._notify_playback_state_changed()
            self._update_trajectory_time_label()
            return
        if self._playback_finished or self._playback_index >= total - 1:
            self._playback_finished = False
            self._playback_elapsed_s = 0.0
            self._playback_wall_elapsed_s = 0.0
            self._playback_wall_started_at = None
            self._update_trajectory_playback_visuals(0)
        else:
            if self._playback_path_actor is None and self._playback_nozzle_actor is None:
                self._update_trajectory_playback_visuals(self._playback_index)
        self._playback_wall_started_at = time.monotonic()
        self.trajectory_play_button.setText("Ⅱ")
        self._playback_timer.start()
        self._notify_playback_state_changed()
        self._update_trajectory_time_label()

    def _complete_trajectory_playback(self):
        """Freeze the gun at the final pose and force all spray visuals OFF."""
        self._playback_timer.stop()
        self._pause_playback_wall_clock()
        self._playback_finished = True
        self.trajectory_play_button.setText("▶")
        self._notify_playback_state_changed()

        cache = self._prepare_trajectory_playback_cache()
        if cache is not None and len(cache["nozzle_points"]):
            final_index = len(cache["nozzle_points"]) - 1
            self._playback_index = final_index
            if self._playback_spray_sheet_actor is not None:
                self._playback_spray_sheet_actor.SetVisibility(0)
            if self._playback_spray_actor is not None:
                self._playback_spray_actor.SetVisibility(0)
            if self._playback_spray_polydata is not None:
                rgba = cache["current_footprint_rgba"]
                rgba.fill(0)
                cache["current_footprint_face_positions"] = np.empty(
                    0, dtype=np.int64
                )
                vtk_array = self._playback_spray_polydata.GetCellData().GetArray(
                    "Spray Footprint RGBA"
                )
                if vtk_array is not None:
                    vtk_array.Modified()
                self._playback_spray_polydata.Modified()
            self.trajectory_spray_state_label.setText(
                "SPRAY: OFF · PLAYBACK COMPLETE"
            )
            self.trajectory_spray_state_label.setStyleSheet(
                "color: #8FA3B2; font-weight: 700; padding: 2px 6px;"
            )
            self.trajectory_playback_label.setText(
                f"{final_index + 1} / {len(cache['nozzle_points'])} "
                "| COMPLETE · SPRAY OFF"
            )
            self._update_trajectory_time_label(final_index)
        self.plotter.render()
        if cache is not None and len(cache["nozzle_points"]):
            if cache["coverage_processed_index"] < len(cache["nozzle_points"]) - 1:
                self._update_paint_coverage_visualization(
                    len(cache["nozzle_points"]) - 1
                )
            self._update_coverage_correction_plan()

    def _advance_trajectory_playback(self):
        if self._playback_finished:
            self._playback_timer.stop()
            return
        if self.trajectory_data is None:
            self._stop_trajectory_playback()
            return
        total = len(self.trajectory_data["nozzle_points"])
        if self._playback_index >= total - 1:
            self._complete_trajectory_playback()
            return
        cache = self._prepare_trajectory_playback_cache()
        base_step = max(1, int(np.ceil(total / 600.0)))
        step = max(1, int(round(base_step * self.trajectory_playback_speed.value())))
        next_index = min(total - 1, self._playback_index + step)

        # Never skip a spray-OFF boundary, even at high visual playback speed.
        off_boundaries = cache["spray_off_boundary_indices"]
        boundary_position = int(np.searchsorted(
            off_boundaries, self._playback_index, side="right"
        ))
        if boundary_position < len(off_boundaries):
            next_off_boundary = int(off_boundaries[boundary_position])
            if next_index >= next_off_boundary:
                next_index = next_off_boundary

        self._update_trajectory_playback_visuals(next_index)
        if next_index >= total - 1:
            self._complete_trajectory_playback()

    def _step_trajectory_playback(self):
        if self.trajectory_data is None or self.display_mode != "trajectory":
            return
        self._playback_timer.stop()
        self._pause_playback_wall_clock()
        self._playback_finished = False
        self.trajectory_play_button.setText("▶")
        self._notify_playback_state_changed()
        total = len(self.trajectory_data["nozzle_points"])
        next_index = min(self._playback_index + 1, total - 1)
        self._update_trajectory_playback_visuals(next_index)
        if next_index >= total - 1:
            self._complete_trajectory_playback()

    def _reset_trajectory_playback(self):
        if self.trajectory_data is None or self.display_mode != "trajectory":
            return
        self._stop_trajectory_playback(reset=True)
        self._playback_finished = False
        # Show the initial nozzle pose and footprint without counting the first
        # spray sample as already-painted surface coverage. Coverage advances
        # only when playback actually moves forward from this reset state.
        self._update_trajectory_playback_visuals(0, update_coverage=False)

    def _trajectory_arrow_length(self):
        if self.trajectory_data is None:
            return 20.0

        nozzle = self.trajectory_data["nozzle_points"]
        surface = self.trajectory_data["surface_points"]

        distances = np.linalg.norm(
            nozzle - surface, axis=1
        )

        valid = distances[
            np.isfinite(distances) & (distances > 0)
        ]

        if len(valid) == 0:
            return 20.0

        return float(np.median(valid) * 0.25)

    # =========================================================
    # FIXED WORLD XYZ WORKSPACE AND MOVING PRODUCT CAD FRAME
    # =========================================================

    def _add_world_workspace(self):
        """Render a polished control-room style World frame and work-cell volume."""
        lx, ly, lz = np.asarray(self.workspace_dimensions, dtype=float)
        hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5

        # Box corners are centered on the World origin.
        # Control Station axes: +X follows conveyor travel; +Y is lateral.
        # The positive vertical direction is kept identical to Control Station.
        corners = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz],
            [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz],
            [hx, hy, hz], [-hx, hy, hz],
        ], dtype=float)

        def add_segments(segments, color, width, opacity=1.0):
            if not segments:
                return
            points = []
            cells = []
            for p1, p2 in segments:
                index = len(points)
                points.extend([p1, p2])
                cells.extend([2, index, index + 1])
            lines = pv.PolyData(np.asarray(points, dtype=float))
            lines.lines = np.asarray(cells, dtype=np.int64)
            self.plotter.add_mesh(
                lines, color=color, line_width=width,
                opacity=opacity, lighting=False, render_lines_as_tubes=True,
                pickable=False,
            )

        # World reference volume: thin, pale geometry stays in the background.
        x_edges = [(corners[a], corners[b]) for a, b in
                   [(0, 1), (3, 2), (4, 5), (7, 6)]]
        y_edges = [(corners[a], corners[b]) for a, b in
                   [(0, 3), (1, 2), (4, 7), (5, 6)]]
        z_edges = [(corners[a], corners[b]) for a, b in
                   [(0, 4), (1, 5), (2, 6), (3, 7)]]
        add_segments(x_edges, "#426273", 1.1, 0.34)
        add_segments(y_edges, "#385D68", 1.0, 0.30)
        add_segments(z_edges, "#40566D", 1.0, 0.30)

        # Fine World reference grid on the central XY plane.
        grid_segments = []
        grid_count = 10
        for i in range(-grid_count, grid_count + 1):
            x = hx * i / grid_count
            y = hy * i / grid_count
            grid_segments.append((np.array([x, -hy, 0.0]), np.array([x, hy, 0.0])))
            grid_segments.append((np.array([-hx, y, 0.0]), np.array([hx, y, 0.0])))
        add_segments(grid_segments, "#29404D", 0.7, 0.20)

        # World XYZ axes are intentionally much longer than the Product
        # axes so the fixed reference direction remains easy to compare while
        # the product rotates around the CAD origin.
        product_bounds = np.asarray(self._pose_actor.GetBounds(), dtype=float).reshape(3, 2)
        product_size = max(float(np.max(product_bounds[:, 1] - product_bounds[:, 0])), 1.0)
        world_axis_length = max(product_size * 2.0, 20.0)
        world_axes = [
            (np.array([1.0, 0.0, 0.0]), "#E2A0AC", "X"),
            (np.array([0.0, 1.0, 0.0]), "#A1D7B7", "Y"),
            (np.array([0.0, 0.0, 1.0]), "#A9C9EA", "Z"),
        ]
        for direction, color, label in world_axes:
            dash_segments = []
            dash_count = 12
            for dash in range(dash_count):
                start_t = (dash / dash_count) * world_axis_length
                end_t = ((dash + 0.72) / dash_count) * world_axis_length
                dash_segments.append((
                    direction * start_t,
                    direction * end_t,
                ))
            add_segments(dash_segments, color, 2.2, 0.84)
            self.plotter.add_point_labels(
                np.asarray([direction * world_axis_length * 1.04]),
                [label],
                font_size=11,
                text_color=color,
                shape=None,
                margin=1,
                point_size=0,
                always_visible=True,
                bold=True,
            )

        # Small, understated World origin marker.
        self.plotter.add_mesh(
            pv.Sphere(
                radius=max(min(lx, ly, lz) * 0.004, 1.5),
                center=(0.0, 0.0, 0.0),
                theta_resolution=12,
                phi_resolution=12,
            ),
            color="#AABBC5",
            opacity=0.45,
            lighting=False,
            pickable=False,
        )

        # Compact telemetry-style overlays; avoid long labels around the axes.

    def _add_product_coordinate_frame(self):
        if self._pose_actor is None:
            return
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor

        axes = vtkAxesActor()
        product_bounds = np.asarray(self._pose_actor.GetBounds(), dtype=float).reshape(3, 2)
        product_size = max(float(np.max(product_bounds[:, 1] - product_bounds[:, 0])), 1.0)
        # The Product frame is intentionally larger and brighter than
        # the short, dashed World reference axes.
        axis_length = product_size * 0.68
        axes.SetTotalLength(axis_length, axis_length, axis_length)

        axes.SetShaftTypeToLine()
        axes.SetConeRadius(0.060)
        axes.SetSphereRadius(0.035)
        axes.SetXAxisLabelText("X")
        axes.SetYAxisLabelText("Y")
        axes.SetZAxisLabelText("Z")
        axes.SetAxisLabels(True)

        axis_styles = (
            (axes.GetXAxisShaftProperty(), axes.GetXAxisTipProperty(), (1.00, 0.43, 0.52)),
            (axes.GetYAxisShaftProperty(), axes.GetYAxisTipProperty(), (0.28, 0.92, 0.62)),
            (axes.GetZAxisShaftProperty(), axes.GetZAxisTipProperty(), (0.30, 0.70, 1.00)),
        )
        for shaft, tip, color in axis_styles:
            shaft.SetColor(*color)
            tip.SetColor(*color)
            shaft.SetOpacity(0.92)
            tip.SetOpacity(1.0)
            shaft.SetLineWidth(3.2)

        # Small, crisp XYZ glyphs, color-matched to their respective axes.
        caption_styles = (
            (axes.GetXAxisCaptionActor2D(), (1.00, 0.64, 0.69)),
            (axes.GetYAxisCaptionActor2D(), (0.55, 1.00, 0.76)),
            (axes.GetZAxisCaptionActor2D(), (0.58, 0.82, 1.00)),
        )
        for caption, color in caption_styles:
            text_property = caption.GetCaptionTextProperty()
            text_property.SetFontFamilyToArial()
            text_property.SetFontSize(11)
            text_property.SetBold(True)
            text_property.SetItalic(False)
            text_property.SetShadow(False)
            text_property.SetColor(*color)
            text_property.SetOpacity(1.0)

        axes.SetUserMatrix(
            self._vtk_matrix_from_numpy(self._cad_axes_display_matrix())
        )
        self._cad_axes_actor = axes
        self.plotter.add_actor(axes, reset_camera=False)

    def _add_world_orientation_indicator(self):
        """Show the fixed World XYZ orientation triad in the lower-left viewport."""
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget

        axes = vtkAxesActor()
        axes.SetTotalLength(1.0, 1.0, 1.0)
        axes.SetShaftTypeToCylinder()
        axes.SetCylinderRadius(0.035)
        axes.SetConeRadius(0.12)
        axes.SetSphereRadius(0.08)
        axes.SetXAxisLabelText("X")
        axes.SetYAxisLabelText("Y")
        axes.SetZAxisLabelText("Z")
        axes.SetAxisLabels(True)
        axes.GetXAxisShaftProperty().SetColor(1.0, 0.40, 0.48)
        axes.GetXAxisTipProperty().SetColor(1.0, 0.40, 0.48)
        axes.GetYAxisShaftProperty().SetColor(0.30, 0.86, 0.65)
        axes.GetYAxisTipProperty().SetColor(0.30, 0.86, 0.65)
        axes.GetZAxisShaftProperty().SetColor(0.28, 0.75, 1.0)
        axes.GetZAxisTipProperty().SetColor(0.28, 0.75, 1.0)

        widget = vtkOrientationMarkerWidget()
        widget.SetOrientationMarker(axes)
        widget.SetInteractor(self.plotter.iren.interactor)
        widget.SetViewport(0.015, 0.015, 0.17, 0.17)
        widget.SetEnabled(1)
        widget.InteractiveOff()
        self._world_orientation_widget = widget
        self._world_orientation_axes = axes

    def _add_pose_coordinate_frames(self):
        # Keep the fixed World reference and CAD-origin Product frame
        # visible during both the initial product view and Stage 1/2
        # surface-patch inspection. Patch mode uses the same posed CAD
        # actor, so these references remain spatially registered.
        if self.display_mode not in ("product", "patches", "trajectory", "spray_point_preview"):
            return

        if self._pose_actor is None:
            return

        # The World frame remains fixed in the work cell.
        self._add_world_workspace()

        # The Product/CAD frame is attached to the product actor and
        # follows its complete 4x4 pose transform during RPY changes.
        self._add_product_coordinate_frame()

        # Viewport orientation widget represents the camera-relative
        # appearance of the fixed World frame, not the product frame.
        self._add_world_orientation_indicator()

    # =========================================================
    # MAIN RENDERING
    # =========================================================

    
    def _render_product(self, reset_camera=False):
        self._interactive_hide_cursor_angle()
        if (getattr(self, "_fast_coverage_actor", None) is not None
                or getattr(self, "_fast_coverage_job", None) is not None):
            self._clear_fast_coverage()
        self._stop_trajectory_playback(reset=True)
        if self.current_mesh is None:
            self._draw_empty_scene()
            return

        previous_camera = None
        previous_product_pose = None
        if not reset_camera and self._pose_actor is not None:
            previous_product_pose = self._actor_matrix_array().copy()

        if not reset_camera:
            try:
                previous_camera = self.plotter.camera_position
            except Exception:
                previous_camera = None
        self._attitude_text_actor = None
        if self._world_orientation_widget is not None:
            try:
                self._world_orientation_widget.SetEnabled(0)
            except Exception:
                pass
        self._world_orientation_widget = None
        self._world_orientation_axes = None
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        if getattr(self, "_transfer_preview_context", None) is not None:
            self.clear_transfer_previews(render=False)
        self.plotter.clear()
        self._trajectory_safety_actor = None
        # Actors from the previous scene are no longer in the renderer.
        self._hole_overlay_actors = []
        self.plotter.set_background("#07111D", top="#142B40")

        # -------------------------------------------------
        # CLASSIFICATION MODE
        # -------------------------------------------------
        if (
            self.display_mode == "classification"
            and self.face_status_labels is not None
        ):
            polydata = self._to_polydata(self.current_mesh)

            if len(self.face_status_labels) != len(
                self.current_mesh.faces
            ):
                raise ValueError(
                    "Classification labels do not match mesh faces."
                )

            polydata.cell_data["Surface Status"] = (
                self.face_status_labels.astype(np.int32)
            )

            self._pose_actor = self.plotter.add_mesh(
                polydata,
                scalars="Surface Status",
                cmap=CLASSIFICATION_COLORS,
                clim=(-0.5, 3.5),
                categories=True,
                show_edges=False,
                smooth_shading=True,
                ambient=0.28,
                diffuse=0.72,
                specular=0.32,
                specular_power=32,
                show_scalar_bar=True,
                scalar_bar_args={
                    "title": "Surface Status",
                    "color": "#D8E5ED",
                    "title_font_size": 11,
                    "label_font_size": 9,
                    "n_labels": 4,
                    "fmt": "%.0f",
                },
            )
            self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
            self._pose_actor.SetUserMatrix(
                self._vtk_matrix_from_numpy(self._last_product_transform)
            )

            self._add_classification_legend()

        # -------------------------------------------------
        # PATCH MODE
        # -------------------------------------------------
        elif (
            self.display_mode == "patches"
            and self.patch_labels is not None
            and len(self.patch_labels)
            == self.current_mesh.faces.shape[0]
        ):
            polydata = self._to_polydata(self.current_mesh)

            type_rgb=getattr(self,"_painting_patch_rgb",None)
            if type_rgb is not None and len(type_rgb)==len(self.patch_labels):
                polydata.cell_data["Painting Method RGB"]=type_rgb
                patch_style=dict(scalars="Painting Method RGB",rgb=True,preference="cell",show_scalar_bar=False)
            else:
                type_rgb=None
                polydata.cell_data["Surface Patch"]=self.patch_labels.astype(float)
                patch_style=dict(scalars="Surface Patch",cmap=PATCH_COLORS,categories=True,show_scalar_bar=True,
                                 scalar_bar_args={"title":"Surface Patches","color":"#D8E5ED",
                                                  "title_font_size":11,"label_font_size":9})

            # Keep every original triangle in this actor so direct picking
            # still maps its cell ID to the original patch_labels array.
            # Use a uniform actor opacity for the faded background: VTK's
            # per-cell opacity mapping can be backend-dependent when combined
            # with categorical patch scalars. The selected patch is rendered
            # separately at full opacity immediately below.
            background_opacity = (
                0.16 if self.selected_patch_id is not None else 1.0
            )

            self._pose_actor = self.plotter.add_mesh(
                polydata,
                **patch_style,
                opacity=background_opacity,
                show_edges=False,
                smooth_shading=True,
                ambient=0.28,
                diffuse=0.72,
                specular=0.32,
                specular_power=32,
            )
            if type_rgb is not None:
                from core.painting_geometry import TYPES
                counts=self._painting_catalogue["counts"]
                self.plotter.add_legend([(f"{label} ({counts.get(kind,0)})",color)
                                         for kind,(label,color) in TYPES.items()],
                                        loc="upper right",bcolor="#101C28",size=(.27,.26))

            # Reapply the exact STEP CAD actor pose captured before
            # clearing the renderer. This keeps the displayed patch map
            # aligned with the user's confirmed Roll/Pitch/Yaw pose.
            if previous_product_pose is not None:
                from vtkmodules.vtkCommonTransforms import vtkTransform
                patch_transform = vtkTransform()
                patch_transform.SetMatrix(
                    self._vtk_matrix_from_numpy(previous_product_pose)
                )
                self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
                self._pose_actor.SetOrientation(
                    *patch_transform.GetOrientation()
                )
                self._pose_actor.SetPosition(
                    *previous_product_pose[:3, 3].tolist()
                )

            # -------------------------------------------------
            # SELECTED PATCH - HIGH-VISIBILITY GLOW HIGHLIGHT
            # -------------------------------------------------
            if self.selected_patch_id is not None:
                selected_mask = (
                    self.patch_labels == self.selected_patch_id
                )

                selected_polydata = self._to_polydata(
                    self.current_mesh,
                    face_mask=selected_mask,
                )

                if selected_polydata.n_cells > 0:
                    # Read the exact color assigned to this Patch ID by
                    # the same Turbo lookup table used for the product.
                    if type_rgb is not None:
                        patch_rgb=type_rgb[np.flatnonzero(selected_mask)[0]].astype(float)/255.
                    else:
                        patch_rgb = [0.0, 0.0, 0.0]
                        lookup_table = self._pose_actor.GetMapper().GetLookupTable()
                        lookup_table.GetColor(float(self.selected_patch_id),patch_rgb)
                    patch_color = "#{:02X}{:02X}{:02X}".format(
                        *[
                            int(round(max(0.0, min(1.0, channel)) * 255))
                            for channel in patch_rgb
                        ]
                    )

                    # Draw the selected triangles directly on the original
                    # CAD surface. No offset membrane, cylinder, beam, or
                    # secondary inner ring is generated.
                    selected_actor = self.plotter.add_mesh(
                        selected_polydata,
                        color=patch_color,
                        opacity=1.0,
                        show_edges=False,
                        smooth_shading=False,
                        lighting=False,
                        ambient=1.0,
                        diffuse=0.0,
                        specular=0.0,
                        pickable=False,
                    )

                    # The outer contour uses the patch's own color, not a
                    # universal cyan/white highlight.
                    edge_actor = self.plotter.add_mesh(
                        selected_polydata,
                        style="wireframe",
                        color=patch_color,
                        opacity=1.0,
                        line_width=4.5,
                        render_lines_as_tubes=True,
                        lighting=False,
                        pickable=False,
                    )

                    if previous_product_pose is not None:
                        for selected_actor in (
                            selected_actor,
                            edge_actor,
                        ):
                            selected_actor.SetOrigin(0.0, 0.0, 0.0)
                            selected_actor.SetOrientation(
                                *patch_transform.GetOrientation()
                            )
                            selected_actor.SetPosition(
                                *previous_product_pose[:3, 3].tolist()
                            )

        # -------------------------------------------------
        # TRAJECTORY MODE
        # -------------------------------------------------
        elif (
            self.display_mode == "trajectory"
            and self.trajectory_data is not None
        ):
            # Keep every CAD face in ONE actor. This prevents gaps where
            # face classification is unknown or where separate overlay meshes
            # would otherwise fail to cover the original product.
            polydata = self._to_polydata(self.current_mesh)
            face_count = len(self.current_mesh.faces)
            base_rgb = np.tile(
                np.asarray([178, 188, 195], dtype=np.uint8),
                (face_count, 1),
            )

            face_opacity = np.ones(face_count, dtype=np.float32)
            if self.face_surface_types is not None:
                surface_types = np.char.lower(
                    np.asarray(self.face_surface_types).astype(str)
                )
                planar_mask = surface_types == "planar"
                curved_mask = surface_types == "curved"
                classified_mask = planar_mask | curved_mask
                planar_selected = bool(self.trajectory_visibility["planar"])
                curved_selected = bool(self.trajectory_visibility["curved"])

                # Color only the selected surface class. Unselected
                # classified faces remain in the mesh but become translucent.
                # When both classes are selected, show the original neutral CAD
                # appearance without any classification colors.
                if planar_selected and curved_selected:
                    pass
                elif planar_selected:
                    base_rgb[planar_mask] = [75, 155, 220]  # soft blue
                    face_opacity[classified_mask & ~planar_mask] = 0.20
                elif curved_selected:
                    base_rgb[curved_mask] = [230, 150, 75]  # soft orange
                    face_opacity[classified_mask & ~curved_mask] = 0.20

            # VTK/PyVista handles per-cell alpha reliably when it is part
            # of the direct RGBA color array. Do not also pass an opacity
            # scalar to add_mesh: that multiplies the RGBA alpha a second
            # time and causes a shape-broadcasting error in some versions.
            face_alpha = np.clip(
                np.rint(face_opacity * 255.0), 0, 255
            ).astype(np.uint8)

            if self.face_status_labels is not None:
                status = np.asarray(self.face_status_labels, dtype=np.uint8)
                base_rgb[status == FACE_EXCLUDED] = [89, 99, 107]
                # A paintable candidate remains unpainted until spray samples hit it.
                base_rgb[status == FACE_PAINTABLE_CANDIDATE] = [178, 188, 195]
                base_rgb[status == FACE_REQUIRES_INSPECTION] = [255, 215, 64]
                base_rgb[status == FACE_INVALID] = [255, 82, 82]

            self._trajectory_surface_face_mask = np.ones(face_count, dtype=bool)
            self._trajectory_surface_base_rgb = base_rgb.copy()
            self._trajectory_surface_base_alpha = face_alpha.copy()
            self._trajectory_surface_polydata = polydata
            polydata.cell_data["Paint Preview RGBA"] = np.column_stack(
                (base_rgb, face_alpha)
            ).astype(np.uint8)

            self._pose_actor = self.plotter.add_mesh(
                polydata,
                scalars="Paint Preview RGBA",
                rgb=True,
                preference="cell",
                show_edges=False,
                edge_color="#35434B",
                line_width=0.7,
                smooth_shading=True,
                pickable=False,
            )
            self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
            self._pose_actor.SetUserMatrix(
                self._vtk_matrix_from_numpy(self.trajectory_product_transform)
            )

            self._add_trajectory_visualization()
            if self.face_status_labels is not None:
                self._add_spray_coverage_legend()

        # DEFAULT PRODUCT MODE
        # -------------------------------------------------
        else:
            # Product mode displays the CAD mesh as the single movable
            # actor. The World box, axes, and reference grid are static.
            # The product is the only movable 3D actor. World reference
            # geometry is rendered separately and remains fixed.
            if (
                self.display_mode == "spray_point_preview"
                and self._interactive_spray_face_thickness_um is not None
            ):
                polydata = self._to_polydata(self.current_mesh)
                paint_rgb = self._interactive_paint_rgb()
                if paint_rgb is not None and len(paint_rgb) == polydata.n_cells:
                    polydata.cell_data["Interactive Paint RGB"] = paint_rgb
                    self._pose_actor = self.plotter.add_mesh(
                        polydata,
                        scalars="Interactive Paint RGB",
                        rgb=True,
                        opacity=1.0,
                        show_edges=False,
                        edge_color="#555555",
                        line_width=1.0,
                        smooth_shading=False,
                        specular=0.35,
                        specular_power=25,
                        pickable=True,
                    )
                else:
                    self._pose_actor = self.plotter.add_mesh(
                        self.current_mesh,
                        color="#AFC2D0",
                        opacity=1.0,
                        show_edges=False,
                        smooth_shading=True,
                        ambient=0.24,
                        diffuse=0.76,
                        specular=0.42,
                        specular_power=38,
                        pickable=True,
                    )
            else:
                self._pose_actor = self.plotter.add_mesh(
                    self.current_mesh,
                    color="#AFC2D0",
                    opacity=1.0,
                    show_edges=False,
                    smooth_shading=True,
                    ambient=0.24,
                    diffuse=0.76,
                    specular=0.42,
                    specular_power=38,
                    pickable=True,
                )
            # CAD (0,0,0) is the rotation pivot and is aligned exactly
            # with World (0,0,0) at initial load.
            self.rotation_pivot = np.zeros(3, dtype=float)
            self._pose_actor.SetOrigin(0.0, 0.0, 0.0)
            self._pose_actor.SetPosition(0.0, 0.0, 0.0)
            self._pose_actor.SetOrientation(0.0, 0.0, 0.0)
            if previous_product_pose is not None:
                from vtkmodules.vtkCommonTransforms import vtkTransform
                pose_transform = vtkTransform()
                pose_transform.SetMatrix(self._vtk_matrix_from_numpy(previous_product_pose))
                self._pose_actor.SetOrientation(*pose_transform.GetOrientation())
                self._pose_actor.SetPosition(*previous_product_pose[:3, 3].tolist())

        # -------------------------------------------------
        # PRODUCT CAD CONTOURS
        # -------------------------------------------------
        # Show real geometric boundaries and sharp CAD edges without drawing
        # every tessellation triangle. This keeps the painted surface legible
        # in product, route, and simulation views.
        self._product_edge_actor = None
        if (
            self._pose_actor is not None
            and self.display_mode in (
                "product",
                "classification",
                "patches",
                "spray_point_preview",
                "trajectory",
            )
        ):
            try:
                # current_mesh is a Trimesh object. Convert it to
                # PyVista PolyData before asking VTK to extract CAD-like
                # boundary and sharp-feature edges.
                product_polydata = self._to_polydata(self.current_mesh)
                edge_mesh = product_polydata.extract_feature_edges(
                    feature_angle=38.0,
                    boundary_edges=True,
                    non_manifold_edges=True,
                    feature_edges=True,
                    manifold_edges=False,
                )
                if edge_mesh.n_cells > 0:
                    self._product_edge_actor = self.plotter.add_mesh(
                        edge_mesh,
                        color="#263640",
                        opacity=0.92,
                        style="wireframe",
                        line_width=1.35,
                        lighting=False,
                        render_lines_as_tubes=False,
                        pickable=False,
                        name="product_cad_contour_edges",
                    )
                    self._product_edge_actor.SetOrigin(0.0, 0.0, 0.0)
                    self._product_edge_actor.SetUserMatrix(
                        self._pose_actor.GetMatrix()
                    )
            except Exception as exc:
                print(
                    "[PRODUCT EDGE WARNING] Could not create CAD contours: "
                    f"{type(exc).__name__}: {exc}"
                )

        # -------------------------------------------------
        # COMMON VIEWER ELEMENTS
        # -------------------------------------------------
        # Fixed World XYZ box and moving Product CAD frame.
        self._add_pose_coordinate_frames()

        self._add_hole_candidate_overlay()

        # -------------------------------------------------
        # CAMERA RESTORATION
        # -------------------------------------------------
        if previous_camera is not None:
            try:
                self.plotter.camera_position = previous_camera
                self.plotter.reset_camera_clipping_range()
            except Exception:
                self._set_standard_camera()
        elif (
            self.display_mode in ("product", "classification", "trajectory", "spray_point_preview")
            and self._pose_actor is not None
        ):
            self._set_product_camera()
        else:
            self._set_standard_camera()

        self.plotter.render()

        # Direct VTK cell picking is installed once on the interactor.
        # It is active only while Stage 1 patch mode is displayed.

        if self._pose_actor is not None:
            self._update_pose_readout()

    def _add_spray_coverage_legend(self):
        """Explain target eligibility and sampled spray hits separately."""
        legend = (
            "SPRAY PREVIEW STATUS\n"
            "LIGHT GREY - APPROVED TARGET, NOT REACHED\n"
            "PAINT COLOR - SPRAY-ENVELOPE HIT\n"
            "DARK GREY - EXCLUDED FROM TARGET AREA\n"
            "YELLOW - REQUIRES INSPECTION\n"
            "RED - INVALID SURFACE\n\n"
            "WHEN FILM THICKNESS IS OFF: COVERAGE COLORS SHOW GEOMETRIC REACH"
        )
        self.plotter.add_text(
            legend,
            position="upper_right",
            font_size=9,
            color="#E1EAF0",
            shadow=True,
        )

    def _add_classification_legend(self):
        legend = (
            "SURFACE CLASSIFICATION\n"
            "GREEN   - PAINTABLE CANDIDATE\n"
            "GREY    - EXCLUDED\n"
            "YELLOW  - REQUIRES INSPECTION\n"
            "RED     - INVALID\n\n"
            "ROBOT ACCESSIBILITY: NOT CHECKED"
        )

        self.plotter.add_text(
            legend,
            position="upper_right",
            font_size=9,
            color="#E1EAF0",
            shadow=True,
        )

    # =========================================================
    # GRID SPACING
    # =========================================================

    @staticmethod
    def _nice_grid_spacing(value):
        if not np.isfinite(value) or value <= 0:
            return 1.0

        raw = value / 8.0
        magnitude = 10 ** np.floor(np.log10(raw))
        normalized = raw / magnitude

        if normalized <= 1:
            step = 1
        elif normalized <= 2:
            step = 2
        elif normalized <= 5:
            step = 5
        else:
            step = 10

        return float(step * magnitude)

    @staticmethod
    def _grid_values(start, stop, spacing):
        first = np.ceil(start / spacing) * spacing

        return np.arange(
            first,
            stop + spacing * 0.5,
            spacing,
        )

    # =========================================================
    # LINE GEOMETRY
    # =========================================================

    @staticmethod
    def _build_line_polydata(segments):
        if not segments:
            return None

        points = []
        lines = []

        for p1, p2 in segments:
            index = len(points)

            points.append(p1)
            points.append(p2)

            lines.extend([2, index, index + 1])

        polydata = pv.PolyData(
            np.asarray(points, dtype=float)
        )

        polydata.lines = np.asarray(
            lines, dtype=np.int64
        )

        return polydata

    # =========================================================
    # GRID LABEL FORMATTING
    # =========================================================

    def _format_coordinate(self, value_source):
        value = self._convert_source_length_to_display(
            value_source
        )

        if self.source_unit == "unknown":
            precision = 3
        elif self.display_unit in ("mm", "cm"):
            precision = 2
        else:
            precision = 4

        if abs(value) < 10 ** (-precision) / 2:
            value = 0.0

        return f"{value:.{precision}f}"

    def _make_grid_labels(self, values, axis_name):
        unit_label = self._display_unit_label()

        return [
            f"{axis_name} {self._format_coordinate(value)} {unit_label}"
            for value in values
        ]

    def _add_grid_coordinate_labels(
        self,
        x_values,
        y_values,
        z_values,
        xmin,
        ymin,
        zmin,
    ):
        x_points = np.array([
            [x, ymin, zmin] for x in x_values
        ], dtype=float)

        if len(x_points):
            self.plotter.add_point_labels(
                x_points,
                self._make_grid_labels(x_values, "X"),
                font_size=9,
                text_color="#00E5FF",
                shape="rounded_rect",
                shape_color="#071018",
                shape_opacity=0.8,
                always_visible=True,
                show_points=False,
                margin=2,
            )

        y_points = np.array([
            [xmin, y, zmin] for y in y_values
        ], dtype=float)

        if len(y_points):
            self.plotter.add_point_labels(
                y_points,
                self._make_grid_labels(y_values, "Y"),
                font_size=9,
                text_color="#FFD740",
                shape="rounded_rect",
                shape_color="#071018",
                shape_opacity=0.8,
                always_visible=True,
                show_points=False,
                margin=2,
            )

        z_points = np.array([
            [xmin, ymin, z] for z in z_values
        ], dtype=float)

        if len(z_points):
            self.plotter.add_point_labels(
                z_points,
                self._make_grid_labels(z_values, "Z"),
                font_size=9,
                text_color="#00E676",
                shape="rounded_rect",
                shape_color="#071018",
                shape_opacity=0.8,
                always_visible=True,
                show_points=False,
                margin=2,
            )

    # =========================================================
    # SIX-FACE 3D ENGINEERING GRID
    # =========================================================

    def _add_3d_box_grid(self):
        bounds = np.asarray(
            self.current_mesh.bounds,
            dtype=float,
        )

        minimum = bounds[0]
        maximum = bounds[1]

        dimensions = maximum - minimum

        size = max(float(np.max(dimensions)), 1e-9)
        margin = size * 0.18

        grid_min = minimum - margin
        grid_max = maximum + margin

        xmin, ymin, zmin = grid_min
        xmax, ymax, zmax = grid_max

        spacing = self._nice_grid_spacing(size)

        while True:
            x_values = self._grid_values(
                xmin, xmax, spacing
            )
            y_values = self._grid_values(
                ymin, ymax, spacing
            )
            z_values = self._grid_values(
                zmin, zmax, spacing
            )

            if max(
                len(x_values),
                len(y_values),
                len(z_values),
            ) <= 30:
                break

            spacing *= 2.0

        self.grid_spacing_coordinate_units = spacing
        self.grid_spacing_mm = spacing

        minor_segments = []

        for x in (xmin, xmax):
            for y in y_values:
                minor_segments.append(((x, y, zmin), (x, y, zmax)))
            for z in z_values:
                minor_segments.append(((x, ymin, z), (x, ymax, z)))

        for y in (ymin, ymax):
            for x in x_values:
                minor_segments.append(((x, y, zmin), (x, y, zmax)))
            for z in z_values:
                minor_segments.append(((xmin, y, z), (xmax, y, z)))

        for z in (zmin, zmax):
            for x in x_values:
                minor_segments.append(((x, ymin, z), (x, ymax, z)))
            for y in y_values:
                minor_segments.append(((xmin, y, z), (xmax, y, z)))

        minor_grid = self._build_line_polydata(minor_segments)

        if minor_grid is not None:
            self.plotter.add_mesh(
                minor_grid,
                color="#29404D",
                line_width=1,
                opacity=0.22,
                lighting=False,
            )

        major_spacing = spacing * 5.0

        major_x = self._grid_values(xmin, xmax, major_spacing)
        major_y = self._grid_values(ymin, ymax, major_spacing)
        major_z = self._grid_values(zmin, zmax, major_spacing)

        major_segments = []

        for x in (xmin, xmax):
            for y in major_y:
                major_segments.append(((x, y, zmin), (x, y, zmax)))
            for z in major_z:
                major_segments.append(((x, ymin, z), (x, ymax, z)))

        for y in (ymin, ymax):
            for x in major_x:
                major_segments.append(((x, y, zmin), (x, y, zmax)))
            for z in major_z:
                major_segments.append(((xmin, y, z), (xmax, y, z)))

        for z in (zmin, zmax):
            for x in major_x:
                major_segments.append(((x, ymin, z), (x, ymax, z)))
            for y in major_y:
                major_segments.append(((xmin, y, z), (xmax, y, z)))

        major_grid = self._build_line_polydata(major_segments)

        if major_grid is not None:
            self.plotter.add_mesh(
                major_grid,
                color="#456273",
                line_width=1.5,
                opacity=0.38,
                lighting=False,
            )

        grid_box = pv.Box(
            bounds=(xmin, xmax, ymin, ymax, zmin, zmax)
        )

        self.plotter.add_mesh(
            grid_box,
            style="wireframe",
            color="#557887",
            line_width=1.5,
            opacity=0.55,
            lighting=False,
        )

        label_x = self._grid_values(xmin, xmax, major_spacing)
        label_y = self._grid_values(ymin, ymax, major_spacing)
        label_z = self._grid_values(zmin, zmax, major_spacing)

        if len(label_x) > 12:
            label_x = label_x[::2]
        if len(label_y) > 12:
            label_y = label_y[::2]
        if len(label_z) > 12:
            label_z = label_z[::2]

        self._add_grid_coordinate_labels(
            label_x,
            label_y,
            label_z,
            xmin,
            ymin,
            zmin,
        )

    # =========================================================
    # GLOBAL COORDINATE AXES
    # =========================================================

    def _add_coordinate_axes(self):
        bounds = np.asarray(
            self.current_mesh.bounds,
            dtype=float,
        )

        minimum = bounds[0]
        maximum = bounds[1]

        dimensions = maximum - minimum
        size = max(float(np.max(dimensions)), 1e-9)
        axis_length = size * 0.35

        x_positive = max(
            axis_length,
            maximum[0] * 1.05 if maximum[0] > 0 else axis_length,
        )
        x_negative = max(
            axis_length,
            abs(minimum[0]) * 1.05 if minimum[0] < 0 else axis_length,
        )
        y_positive = max(
            axis_length,
            maximum[1] * 1.05 if maximum[1] > 0 else axis_length,
        )
        y_negative = max(
            axis_length,
            abs(minimum[1]) * 1.05 if minimum[1] < 0 else axis_length,
        )
        z_positive = max(
            axis_length,
            maximum[2] * 1.05 if maximum[2] > 0 else axis_length,
        )
        z_negative = max(
            axis_length,
            abs(minimum[2]) * 1.05 if minimum[2] < 0 else axis_length,
        )

        self.plotter.add_lines(
            np.array([
                [-x_negative, 0.0, 0.0],
                [x_positive, 0.0, 0.0],
            ]),
            color="#00E5FF",
            width=4,
        )

        self.plotter.add_lines(
            np.array([
                [0.0, -y_negative, 0.0],
                [0.0, y_positive, 0.0],
            ]),
            color="#FFD740",
            width=4,
        )

        self.plotter.add_lines(
            np.array([
                [0.0, 0.0, -z_negative],
                [0.0, 0.0, z_positive],
            ]),
            color="#00E676",
            width=4,
        )

        label_points = np.array([
            [x_positive, 0.0, 0.0],
            [0.0, y_positive, 0.0],
            [0.0, 0.0, z_positive],
        ])

        self.plotter.add_point_labels(
            label_points,
            ["+X", "+Y", "+Z"],
            font_size=15,
            text_color="#FFFFFF",
            shape="rounded_rect",
            shape_color="#071018",
            shape_opacity=0.9,
            always_visible=True,
            show_points=False,
            margin=4,
        )

    # =========================================================
    # GLOBAL ORIGIN MARKER
    # =========================================================

    def _add_origin_marker(self):
        origin = np.zeros(3, dtype=float)

        bounds = np.asarray(
            self.current_mesh.bounds,
            dtype=float,
        )

        dimensions = bounds[1] - bounds[0]
        size = max(float(np.max(dimensions)), 1e-9)

        marker = pv.Sphere(
            radius=size * 0.012,
            center=origin,
            theta_resolution=16,
            phi_resolution=16,
        )

        self.plotter.add_mesh(
            marker,
            color="#FFFFFF",
            smooth_shading=True,
        )

        self.plotter.add_point_labels(
            np.array([origin]),
            ["CAD ORIGIN (0, 0, 0)"],
            font_size=12,
            text_color="#FFFFFF",
            shape="rounded_rect",
            shape_color="#071018",
            shape_opacity=0.95,
            always_visible=True,
            show_points=False,
            margin=4,
        )

        self.plotter.add_text(
            (
                "COORDINATE FRAME: ORIGINAL CAD/STL  |  "
                f"STL UNIT: {self._source_unit_label()}  |  "
                f"DISPLAY UNIT: {self._display_unit_label()}"
            ),
            position="lower_left",
            font_size=9,
            color="#A7BAC5",
        )

    # =========================================================
    # STANDARD CAMERA
    # =========================================================

    def _set_product_camera(self):
        """Fit the loaded product tightly while keeping the oblique CAD view."""
        if self._pose_actor is None:
            self._set_standard_camera()
            return
        bounds = np.asarray(self._pose_actor.GetBounds(), dtype=float).reshape(3, 2)
        minimum, maximum = bounds[:, 0], bounds[:, 1]
        center = (minimum + maximum) * 0.5
        half_diagonal = max(float(np.linalg.norm(maximum - minimum) * 0.5), 1.0)
        camera = self.plotter.camera
        view_angle = max(float(camera.GetViewAngle()), 10.0)
        distance = half_diagonal / max(math.sin(math.radians(view_angle * 0.5)), 0.1) * 1.08
        # World-frame front view: camera is on +X, looking toward -X.
        # +Y appears on screen-right and +Z appears upward.
        direction = np.array([1.0, 0.0, 0.0], dtype=float)
        position = center + direction * distance
        camera.SetPosition(*position.tolist())
        camera.SetFocalPoint(*center.tolist())
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        self.plotter.reset_camera_clipping_range()

    def _set_standard_camera(self):
        # World-frame front view: camera is on +X and looks toward -X.
        # World +Y is screen-right; World +Z is screen-up.
        center = np.zeros(3, dtype=float)
        distance = max(float(np.linalg.norm(self.workspace_dimensions)), 100.0)
        camera_position = center + np.array(
            [distance, 0.0, 0.0],
            dtype=float,
        )

        self.plotter.camera_position = (
            tuple(camera_position.tolist()),
            tuple(center.tolist()),
            (0.0, 0.0, 1.0),
        )
        self.plotter.camera.zoom(1.12)
        self.plotter.reset_camera_clipping_range()

    def reset_camera(self):
        if self.current_mesh is None:
            return

        # RESET CAMERA always frames the product actor, including
        # Stage 1 patch and Stage 2 classification display modes.
        # The product pose and world position are not modified.
        if self._pose_actor is not None:
            self._set_product_camera()
        else:
            self._set_standard_camera()
        self.plotter.render()

    # =========================================================
    # SCREENSHOT
    # =========================================================

    def save_screenshot(self, path):
        self.plotter.screenshot(str(path))

    # =========================================================
    # SHUTDOWN
    # =========================================================

    def closeEvent(self, event):
        self.clear_transfer_previews(render=False)
        self._clear_fast_coverage()
        try:
            self.plotter.close()
        except (RuntimeError, AttributeError):
            pass

        super().closeEvent(event)
