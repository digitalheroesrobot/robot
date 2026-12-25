
from pathlib import Path
import copy
import json
import traceback
import threading

import numpy as np

from PySide6.QtGui import QColor, QPainter, QPen, QWheelEvent
from PySide6.QtCore import QThread, Signal, Qt, QSize, QSettings, QTimer, QEvent, QPointF
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QDialog,
    QWidget,
    QFrame,
    QLabel,
    QPushButton,
    QToolButton,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QStatusBar,
    QProgressBar,
    QCheckBox,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QColorDialog,
    QAbstractItemView,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from core.step_loader import load_step, convert_step_report_units
from core.result_manager import ResultManager
from core.geometry_analyzer import detect_hole_candidates
from core.coating_process import load_coating_process

from stages.stage1_geometry import execute_stage1
from stages.stage2_surface_identification import execute_stage2
from stages.stage3_spray_trajectory import (
    execute_stage3,
    _calculate_spray_footprint,
)

from ui.viewer_3d import ProductViewer
from core.trajectory_reachability import analyze_interactive_trajectory, write_conveyor_preview_csv
from ui.coating_process_settings import CoatingProcessSettingsDialog
from ui.robot_settings import RobotSettingsDialog, load_robot_settings, save_robot_settings, fixed_x_tilt_limit
from ui.world_robot_settings import (
    WorldRobotSettingsDialog,
    load_world_robot_settings,
    save_world_robot_settings,
)
from ui.sprayer_settings import (
    SprayerSettingsDialog,
    load_active_sprayer_profile_name,
    load_sprayer_profiles,
    save_sprayer_profiles,
)


class ReorderableSprayGroupList(QListWidget):
    """Internal drag-and-drop list that reports completed row reordering."""

    orderChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAlternatingRowColors(False)
        self.setSpacing(7)
        self.setMinimumHeight(90)
        self.setMaximumHeight(320)
        self.setFrameShape(QFrame.NoFrame)
        self.setContentsMargins(2, 2, 2, 2)
        self.setStyleSheet(
            "QListWidget {"
            " background: transparent;"
            " border: none;"
            " outline: none;"
            "}"
            "QListWidget::item {"
            " background: transparent;"
            " border: none;"
            " padding: 0px;"
            "}"
            "QListWidget::item:selected {"
            " background: transparent;"
            "}"
            "QListWidget::item:focus {"
            " outline: none;"
            "}"
        )

    def watch_group_row(self,row,group_id):
        # Clicks on a custom item widget/its labels can otherwise bypass
        # QListWidget selection; don't consume events needed for dragging.
        row.setProperty("sprayGroupId",int(group_id))
        row.installEventFilter(self)
        for label in row.findChildren(QLabel):
            label.setAttribute(Qt.WA_TransparentForMouseEvents,True)

    def eventFilter(self,watched,event):
        if event.type()==QEvent.MouseButtonPress and event.button()==Qt.LeftButton:
            gid=watched.property("sprayGroupId")
            if gid is not None:
                for i in range(self.count()):
                    item=self.item(i)
                    if item.data(Qt.UserRole)==gid:
                        self.setCurrentItem(item)
                        break
        return super().eventFilter(watched,event)

    def dropEvent(self, event):
        super().dropEvent(event)
        if event.isAccepted():
            self.orderChanged.emit()


def _scroll_surface_list(editor, event):
    """Deliver the original wheel deltas to the enclosing list, not the editor."""
    parent = editor.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    if parent is None:
        event.ignore()
        return
    viewport = parent.viewport()
    # Preserve pixel/angle deltas, touchpad phases and natural scrolling.
    global_pos = event.globalPosition() if hasattr(event, "globalPosition") else event.globalPosF()
    local_pos = QPointF(viewport.mapFromGlobal(global_pos.toPoint()))
    forwarded = QWheelEvent(local_pos, global_pos, event.pixelDelta(), event.angleDelta(),
                            event.buttons(), event.modifiers(), event.phase(), event.inverted())
    QApplication.sendEvent(viewport, forwarded)
    event.accept()


class SurfaceListComboBox(QComboBox):
    """HUD dropdown with a consistent arrow and non-editing wheel behavior."""
    def wheelEvent(self, event):
        _scroll_surface_list(self, event)

    def paintEvent(self, event):
        super().paintEvent(event)
        # The HUD stylesheet reserves the arrow area; draw a visible chevron
        # even when the platform theme supplies no native dropdown icon.
        painter=QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen=QPen(QColor("#39D9ED" if self.isEnabled() else "#7496A5"),1.8)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        x,y=self.width()-11,self.height()//2
        painter.drawLine(x-4,y-2,x,y+2)
        painter.drawLine(x,y+2,x+4,y-2)
        painter.end()


def _surface_group_choices(catalogue):
    """Offer every assigned ID and one new ID, without expanding sparse IDs."""
    ids = sorted({int(r["group_id"]) for r in catalogue.get("patches", [])})
    new_id = (ids[-1]+1) if ids else 1
    if new_id > 2147483647:
        used = set(ids)
        new_id = next(i for i in range(1,len(ids)+2) if i not in used)
    return [(str(gid),gid) for gid in ids]+[(f"New: {new_id}",new_id)]


def _fill_surface_group_selector(combo, choices, selected_id):
    """Refresh available groups without persisting implicit selection changes."""
    blocked = combo.blockSignals(True)
    try:
        combo.clear()
        for label,group_id in choices:
            combo.addItem(label,group_id)
        combo.setCurrentIndex(combo.findData(int(selected_id)))
    finally:
        combo.blockSignals(blocked)


class SurfaceReviewCheckBox(QCheckBox):
    """A label-free, high-contrast checkbox, independent of global HUD QSS."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(26, 26)
        self.setAccessibleName("Surface inspected")
        self.setToolTip("Mark this surface as visually inspected.")
        self.toggled.connect(self.update)

    def hitButton(self, position):
        return self.rect().contains(position)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        checked = self.isChecked()
        enabled = self.isEnabled()
        x, y = (self.width()-20)//2, (self.height()-20)//2
        border = "#B9EAF2" if enabled and (self.hasFocus() or self.underMouse()) else "#7496A5"
        fill = "#39D9ED" if checked else "#0C1822"
        if not enabled:
            border, fill = "#526873", "#527D88" if checked else "#15242C"
        painter.setPen(QPen(QColor(border), 1.6))
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(x, y, 20, 20, 4, 4)
        if checked:
            pen = QPen(QColor("#09313D"), 2.4)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(x+5, y+10, x+9, y+14)
            painter.drawLine(x+9, y+14, x+16, y+6)
        painter.end()


class SurfaceSelectionRow(QFrame):
    """Focus a surface from anywhere in its row without consuming editor clicks."""
    surfaceFocused=Signal(int)
    groupFocused=Signal(int)
    surfaceShiftFocused=Signal(int)

    def __init__(self,surface_id,parent=None):
        super().__init__(parent)
        self.surface_id=int(surface_id)
        self.installEventFilter(self)

    def watch_controls(self):
        for widget in self.findChildren(QWidget):
            widget.installEventFilter(self)

    def eventFilter(self,watched,event):
        if (event.type()==QEvent.MouseButtonPress and event.button()==Qt.LeftButton
                and (watched is self or isinstance(watched,(QLabel,QPushButton)))
                and event.modifiers() & Qt.ShiftModifier):
            self.surfaceShiftFocused.emit(self.surface_id)
            return True
        if (event.type()==QEvent.MouseButtonDblClick and event.button()==Qt.LeftButton
                and (watched is self or isinstance(watched,(QLabel,QPushButton)))):
            self.groupFocused.emit(self.surface_id)
            return True
        if event.type()==QEvent.MouseButtonPress and event.button()==Qt.LeftButton:
            self.surfaceFocused.emit(self.surface_id)
        return False


# ============================================================
# UNIT DEFINITIONS
# ============================================================

SUPPORTED_UNITS = {
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "ft": "ft",
    "foot": "ft",
    "feet": "ft",
    "unknown": "unknown",
}

MM_PER_UNIT = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
    "ft": 304.8,
}

STAGE_PRODUCT_SETUP = 0
STAGE_GEOMETRY_INSPECTION = 1
STAGE_SURFACE_IDENTIFICATION = 2
STAGE_SPRAY_TRAJECTORY = 3
STAGE_SPRAY_SIMULATION = 4

FACE_EXCLUDED = 0
FACE_PAINTABLE_CANDIDATE = 1
FACE_REQUIRES_INSPECTION = 2
FACE_INVALID = 3

DECISION_REQUIRES_INSPECTION = "requires_inspection"
DECISION_PAINT = "paint"
DECISION_NO_PAINT = "no_paint"

DECISION_TO_FACE_STATUS = {
    DECISION_REQUIRES_INSPECTION: FACE_REQUIRES_INSPECTION,
    DECISION_PAINT: FACE_PAINTABLE_CANDIDATE,
    DECISION_NO_PAINT: FACE_EXCLUDED,
}

WORKFLOW_STAGES = [
    {
        "name": "PRODUCT SETUP",
        "description": (
            "Load the STEP AP214 product model and establish "
            "the active product coordinate system."
        ),
        "action": "LOAD STEP PRODUCT",
    },
    {
        "name": "GEOMETRY INSPECTION",
        "description": (
            "Inspect CAD tessellation integrity, dimensions, connected "
            "components, and geometric surface patches."
        ),
        "action": "ANALYZE GEOMETRY",
    },
    {
        "name": "ASSIGN PAINTING AREA",
        "description": (
            "Select CAD surfaces with Shift-click and assign them to Robot 1, 2 or 3."
        ),
        "action": "ASSIGN PAINTING AREA",
    },
    {
        "name": "ROUTE GENERATION",
        "description": (
            "Record spray strokes in the exact desired order. MoveIt2 creates "
            "the collision-free transfer motion between separate spray groups."
        ),
        "action": "RECORD SPRAY ROUTE",
    },
    {
        "name": "SPRAY SIMULATION",
        "description": (
            "Replay the saved route from a bare product and visually "
            "verify progressive coating coverage."
        ),
        "action": "SIMULATE SPRAY ROUTE",
    },
]

PIPELINE_ITEMS = [
    "Product loading",
    "Geometry inspection",
    "Assign painting area",
    "Spray trajectory generation",
]


# ============================================================
# UNIT UTILITIES
# ============================================================

def normalize_unit(unit):
    if not isinstance(unit, str):
        return "unknown"

    return SUPPORTED_UNITS.get(unit.strip().lower(), "unknown")


def get_mesh_source_unit(mesh):
    metadata = getattr(mesh, "metadata", {})

    if not isinstance(metadata, dict):
        return "unknown"

    return normalize_unit(metadata.get("source_unit"))


def convert_coordinate_value(value, source_unit, display_unit):
    source_unit = normalize_unit(source_unit)
    display_unit = normalize_unit(display_unit)

    if source_unit == "unknown" or display_unit == "unknown":
        return None

    mm_value = float(value) * MM_PER_UNIT[source_unit]
    return mm_value / MM_PER_UNIT[display_unit]


def get_display_area_factor(source_unit, display_unit):
    source_unit = normalize_unit(source_unit)
    display_unit = normalize_unit(display_unit)

    if source_unit == "unknown" or display_unit == "unknown":
        return None

    factor = MM_PER_UNIT[source_unit] / MM_PER_UNIT[display_unit]
    return factor ** 2


def get_display_volume_factor(source_unit, display_unit):
    source_unit = normalize_unit(source_unit)
    display_unit = normalize_unit(display_unit)

    if source_unit == "unknown" or display_unit == "unknown":
        return None

    factor = MM_PER_UNIT[source_unit] / MM_PER_UNIT[display_unit]
    return factor ** 3


# ============================================================
# OPERATION WORKER
# ============================================================

class OperationWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(str)
    preview = Signal(object)

    def __init__(self, operation, *args, **kwargs):
        super().__init__()
        self.operation = operation
        self.args = args
        self.kwargs = kwargs
        self.capture_result = False

    def run(self):
        try:
            result = self.operation(*self.args, **self.kwargs)
            if self.capture_result:
                self.result = result
            self.succeeded.emit(result)
        except Exception as exc:
            self.error = str(exc)
            traceback.print_exc()
            self.failed.emit(self.error)


class PatchDistributionChart(QWidget):
    """Dependency-free Qt pie chart for Stage 1 patch classification."""

    COLORS = {
        "planar": "#00E676",
        "curved": "#00B8D9",
        "uncertain": "#FFD740",
        "invalid": "#FF5252",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = {
            "planar": 0,
            "curved": 0,
            "uncertain": 0,
            "invalid": 0,
        }
        self.setFixedSize(126, 126)
        self.setToolTip(
            "Stage 1 patch classification: planar, curved, uncertain, invalid"
        )

    def set_values(self, values):
        self.values = {
            key: max(0, int(values.get(key, 0)))
            for key in self.COLORS
        }
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        margin = 7
        rect = self.rect().adjusted(
            margin, margin, -margin, -margin
        )
        total = sum(self.values.values())

        if total <= 0:
            painter.setPen(QPen(QColor("#29404D"), 1))
            painter.setBrush(QColor("#132431"))
            painter.drawEllipse(rect)
            painter.end()
            return

        start_angle = 90 * 16
        remaining_angle = 360 * 16
        nonzero = [
            key for key in self.COLORS
            if self.values[key] > 0
        ]

        for index, key in enumerate(nonzero):
            if index == len(nonzero) - 1:
                span_angle = remaining_angle
            else:
                span_angle = int(
                    round(360 * 16 * self.values[key] / total)
                )
                span_angle = min(span_angle, remaining_angle)

            painter.setPen(QPen(QColor("#071018"), 1.5))
            painter.setBrush(QColor(self.COLORS[key]))
            painter.drawPie(rect, start_angle, span_angle)

            start_angle += span_angle
            remaining_angle -= span_angle

        painter.end()


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    runtime_recovery_requested = Signal(str)

    def __init__(self, project_root: Path, fonts: dict):
        super().__init__()

        # Increase the inherited application UI font modestly while keeping
        # widget-specific font families and explicit emphasis intact.
        base_font = self.font()
        base_font.setPointSize(max(base_font.pointSize() + 1, 10))
        self.setFont(base_font)

        self.project_root = Path(project_root).resolve()
        self.fonts = fonts
        self.product_file_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXPaintingRobot"
        )

        self.sprayer_config_path = (
            self.project_root / "config" / "sprayer_profiles.json"
        )
        self.sprayer_profiles = load_sprayer_profiles(
            self.sprayer_config_path
        )
        self.active_sprayer_profile_name = (
            load_active_sprayer_profile_name(self.sprayer_config_path)
        )
        self.sprayer_profile = dict(
            next(
                (
                    profile for profile in self.sprayer_profiles
                    if str(profile.get("name", "")).strip().lower()
                    == self.active_sprayer_profile_name.strip().lower()
                ),
                next(
                    (
                        profile for profile in self.sprayer_profiles
                        if str(profile.get("name", "")).strip().lower()
                        == "default sprayer"
                    ),
                    self.sprayer_profiles[0],
                ),
            )
        )

        self.robot_settings_path = self.project_root / "config" / "robot_settings.json"
        self.robot_settings = load_robot_settings(self.robot_settings_path)

        self.world_robot_settings_path = (
            self.project_root / "config" / "world_robot_settings.json"
        )
        self.world_robot_settings = load_world_robot_settings(
            self.world_robot_settings_path
        )
        self.selected_robot = self.world_robot_settings.get(
            "selected_robot", "robot1"
        )
        self._pending_world_product_transform_m = None
        if (
            self.world_robot_settings_path.is_file()
            and self.world_robot_settings.get("product_world_configured", False)
        ):
            from ui.world_robot_settings import _pose_matrix
            self._pending_world_product_transform_m = _pose_matrix(
                self.world_robot_settings["product_world"]
            )

        self.coating_process_config_path = (
            self.project_root / "config" / "coating_process.json"
        )
        self.coating_process = load_coating_process(
            self.coating_process_config_path, self.sprayer_profile
        )

        self.result_manager = ResultManager(self.project_root)

        self.current_mesh = None
        self.current_stl_path = None
        self.current_step_report = None
        self.current_step_report_path = None

        self.current_stage1_result = None
        self.current_report = None
        self.current_stage2_result = None
        self.current_stage3_result = None
        self.interactive_spray_path = None

        self.source_unit_from_stl = "unknown"
        self.coordinate_unit = "unknown"
        self.manual_unit_selected = False

        self.current_stage3_parameters = None
        self.pending_stage3_parameters = None

        self._worker = None
        self._operation_running = False
        self._trajectory_runtime_ready = False
        self._workspace_runtime_ready = False
        self._runtime_retry_busy = False
        self._standard_pending_worker = None
        self._atx_pending_worker = None
        self._at5_pending_worker = None
        self._trajectory_runtime_reason = "Waiting for MoveIt readiness check."
        self._workspace_runtime_reason = "Waiting for MoveIt readiness check."
        self._simulation_loading = False
        self._reachability_stop_event = None

        self.patch_inspection = {}
        self.painting_area_assignments = {}
        self.patch_row_widgets = {}
        self.selected_patch_id = None

        self._stage2_automatic_face_status_labels = None
        self.patch_inspection_path = None

        # Right sidebar visibility state.
        self._right_sidebar_visible = True

        # Individual right-panel section visibility state.
        self._right_section_bodies = {}
        self._right_section_buttons = {}

        self.setWindowTitle("OPENARMX PAINTING CONTROL SYSTEM")
        self.resize(1600, 950)
        self.setMinimumSize(1200, 750)

        self.active_stage = STAGE_PRODUCT_SETUP

        self.stage_completed = {
            STAGE_PRODUCT_SETUP: False,
            STAGE_GEOMETRY_INSPECTION: False,
            STAGE_SURFACE_IDENTIFICATION: False,
            STAGE_SPRAY_TRAJECTORY: False,
            STAGE_SPRAY_SIMULATION: False,
        }

        self._build_ui()

        self.viewer.robot_selection_changed.connect(
            self._on_selected_robot_changed
        )
        self.viewer.set_selected_robot(self.selected_robot)
        self._refresh_selected_robot_pose_display()

        # The workflow intentionally ends at spray trajectory generation.
        # Robot configuration and execution stages are removed from this build.
        self.viewer.display_control_panel.hide()

        self._refresh_workflow_ui()

        # Restore only the STEP product explicitly selected in the previous
        # session, together with its last saved World-frame CAD transform.
        QTimer.singleShot(0, self._restore_last_product_session)

    def _save_product_transform(self, transform):
        """Persist orientation while keeping the configured World position separate from the viewport."""
        from ui.world_robot_settings import _pose_record, save_world_robot_settings

        display_matrix = np.asarray(transform, dtype=np.float64)
        if display_matrix.shape != (4, 4) or not np.all(np.isfinite(display_matrix)):
            return
        world_matrix_m = self._product_world_transform_m(display_matrix)
        if self._source_unit_ready():
            stored_matrix = world_matrix_m.copy()
            stored_matrix[:3, 3] /= MM_PER_UNIT[self.coordinate_unit] * 0.001
        else:
            stored_matrix = display_matrix.copy()
            stored_matrix[:3, 3] = 0.0
        self.product_file_settings.setValue(
            "product/last_pose_matrix", json.dumps(stored_matrix.tolist())
        )
        if self.current_stl_path is not None:
            self.product_file_settings.setValue(
                "product/last_pose_path", str(self.current_stl_path.resolve())
            )
        self.product_file_settings.sync()

        # Keep the World-frame pose authoritative for trajectory transforms.
        self.world_robot_settings["product_world"] = _pose_record(world_matrix_m)
        try:
            save_world_robot_settings(
                self.world_robot_settings_path, self.world_robot_settings
            )
        except (OSError, ValueError, TypeError):
            pass
        self._refresh_selected_robot_pose_display(display_matrix)

    def _product_world_transform_m(self, actor_transform=None):
        """Return the full configured World pose, independent of viewport translation."""
        from ui.world_robot_settings import _pose_matrix

        settings_matrix = _pose_matrix(self.world_robot_settings["product_world"])
        actor = getattr(self.viewer, "_pose_actor", None)
        if actor is not None and self._source_unit_ready():
            display_matrix = np.asarray(
                self.viewer.get_product_transform() if actor_transform is None
                else actor_transform,
                dtype=np.float64,
            ).copy()
            if display_matrix.shape != (4, 4) or not np.all(np.isfinite(display_matrix)):
                raise ValueError("Viewport product transform is invalid.")
            settings_matrix[:3, :3] = display_matrix[:3, :3]
        return settings_matrix


    def _conveyor_motion_settings_snapshot(self):
        base = (str(self.coordinate_unit), float(self.sprayer_profile["standoff_mm"]),
                float(self.robot_settings["painting_speed_mm_s"]),
                float(self.robot_settings["waypoint_spacing_mm"]),
                float(self.robot_settings["at2_min_paint_speed_mm_s"]),float(self.robot_settings["at2_max_paint_speed_mm_s"]))
        if getattr(self, "_conveyor_export_requested", False):
            from ui.world_robot_settings import workspace_motion_settings
            return base + tuple(sorted(workspace_motion_settings(self.world_robot_settings).items()))
        return base

    def _confirmed_x_snapshot(self, *, route_digest=None):
        from core.confirmed_world_x import FIELD,BATCH
        from core.conveyor_group_report import route_signature
        records=self.viewer._interactive_spray_records
        motion=QSettings("DigitalHeroesRobot","OpenArmXControlStation")
        return (route_signature(records) if route_digest is None else route_digest,
            tuple((r.get(FIELD),r.get(BATCH),r.get("_standard_world_x_candidate_archive_id"),
                   r.get("surface_group_id"),r.get("_atx_target_speed_mm_s"),
                   r.get("_atx_end_x_m"),r.get("_atx_window_s"),r.get("_atx_painting_time_s"),
                   r.get("_atx_selected_start_x_m"),r.get("_atx_calculated_speed"),r.get("_atx_side_area_start_x_m"),r.get("_atx_side_area_end_x_m"),
                   r.get("_atx_side_baseline_world_x_m"),r.get("_atx_side_corridor_mm")) for r in records),
            (str(self.coordinate_unit),float(self.robot_settings["painting_speed_mm_s"]),float(self.robot_settings["waypoint_spacing_mm"]),float(self.robot_settings["at2_min_paint_speed_mm_s"]),float(self.robot_settings["at2_max_paint_speed_mm_s"])),fixed_x_tilt_limit(self.robot_settings),
            json.dumps(self.sprayer_profile,sort_keys=True,allow_nan=False),
            float(motion.value("painting_motion/velocity_scale",1.)),
            float(motion.value("painting_motion/acceleration_scale",.8)),
            self.selected_robot,tuple(self._get_selected_robot_product_transform().ravel()),
            tuple(self.viewer.get_product_transform().ravel()))

    def _export_confirmed_x_jobs(self, *, offer_revalidation=True):
        from core.confirmed_world_x import export_group_jobs
        if self.selected_robot in ("robot2","robot3"):
            # Scoped robots have no controller-ready export; use painting-only AT4.
            self._analyse_trajectory_4()
            return False
        state=getattr(self,"_confirmed_x_export_state",None)
        if not (state and state["mesh"] is self.current_mesh and
                state["snapshot"]==self._confirmed_x_snapshot()):
            if offer_revalidation and QMessageBox.question(self,"Confirmed World X export",
                    "A current complete per-group preflight is required. Run Analyse Trajectory 2 now?",
                    QMessageBox.Yes|QMessageBox.No,QMessageBox.Yes)==QMessageBox.Yes:
                return self._analyse_fixed_x_trajectory(export_after=True)
            return False
        if any(g.get("preflight_scope")=="MOVING_SIDE_POSE_PREFLIGHT" for g in state["report"]["groups"]):
            self._analyse_trajectory_4()
            return False
        directory=QFileDialog.getExistingDirectory(self,"Export separate stationary World X jobs")
        if not directory: return False
        try:
            path=export_group_jobs(directory,state["report"],self.coordinate_unit,
                                   float(self.robot_settings["painting_speed_mm_s"]))
            QMessageBox.information(self,"Stationary group export",
                f"Saved separate stationary CSV and joint-plan files in {path}. "
                "Live controller preflight remains required for every job. "
                "ATX-derived groups can also be independently validated and exported as a painting-only conveyor-compensated CSV and joint JSON.")
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            QMessageBox.critical(self,"Confirmed World X export",str(exc))
            return False
        try:
            records=self.viewer._interactive_spray_records
            if records and all("_atx_target_speed_mm_s" in r for r in records):
                self._analyse_trajectory_4(export_directory=path)
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            QMessageBox.warning(self,"Conveyor-compensated export",
                f"Stationary files were saved. No additional moving CSV/JSON: {exc}")
        return True

    def _export_analysis_route_csv(self, *, offer_revalidation=True):
        """Export the current route even when analysis is unavailable or incomplete."""
        from core.standard_drafts import has_standard_drafts
        if has_standard_drafts(getattr(self.viewer,"_interactive_spray_records",[])) or any(
                "_atx_sparse_control_id" in r for r in getattr(self.viewer,"_interactive_spray_records",[])):
            return self._export_current_route_csv("Standard control-point preview only. Finish Spray Path to materialize the full trajectory.")
        from core.confirmed_world_x import FIELD
        if any(FIELD in r for r in getattr(self.viewer,"_interactive_spray_records",[])):
            if self._operation_running:
                QMessageBox.warning(self,"Confirmed World X export","Wait for stationary group analysis to finish.")
                return False
            return self._export_confirmed_x_jobs(offer_revalidation=offer_revalidation)
        # During legacy analysis, export only an unvalidated snapshot.
        if self._operation_running:
            return self._export_current_route_csv("Analysis is in progress.")
        if getattr(self, "_fixed_x_export_requested", False):
            from core.conveyor_group_report import fixed_x_route_signature
            state = getattr(self, "_fixed_x_export_state", None)
            try:
                matches = bool(state
                    and state["mesh"] is self.current_mesh
                    and state["robot"] == self.selected_robot
                    and state["settings"] == self._conveyor_motion_settings_snapshot()
                    and state["tilt_setting"] == fixed_x_tilt_limit(self.robot_settings)
                    and all(r.get("_repeat_count", 1) == 1 for r in self.viewer._interactive_spray_records)
                    and fixed_x_route_signature(self.viewer._interactive_spray_records) == state["signature"]
                    and np.allclose(self._get_selected_robot_product_transform(), state["transform"], atol=1e-9, rtol=0))
            except (ValueError, TypeError, KeyError, RuntimeError, np.linalg.LinAlgError):
                matches = False
            if not (matches and state.get("complete")):
                records = self.viewer._interactive_spray_records
                reason = "No current complete fixed-X analysis; unsolved waypoints may be present."
                if state and state.get("signature"):
                    reason = ("The fixed-X route or its settings changed, or the previous analysis was incomplete. "
                              "The remaining waypoints need a fresh joint-path preflight.")
                    if matches:
                        reason = (f"{state.get('unresolved_count', 0)} unsolved waypoints remain; "
                                  "the complete retained route has not passed fixed-X preflight.")
                        if state.get("painting_plan_error"):
                            reason += " Joint candidate: " + str(state["painting_plan_error"])
                if (offer_revalidation and len(records) >= 2
                        and self.selected_robot == "robot1"
                        and self.active_stage == STAGE_SPRAY_SIMULATION):
                    if QMessageBox.question(self, "Revalidate edited painting route?",
                        "The previous Analyse Trajectory 2 result cannot certify the current route. "
                        "Deleting waypoints can create new connections that have not been checked.\n\n"
                        "Run Analyse Trajectory 2 now and automatically continue export? "
                        "CSV and .plan.json will be saved together if all retained sections pass. "
                        "Otherwise only an explicitly unvalidated CSV will be available.\n\n"
                        "Choose No to export the current CSV without validation.",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                        return self._analyse_fixed_x_trajectory(export_after=True)
                return self._export_current_route_csv(reason)
            # Only pass the candidate for the exact current fixed-X snapshot.
            plan = state.get("painting_plan")
            if plan is not None:
                return self.viewer._export_interactive_trajectory_csv(
                    painting_plan=plan)
            reason = state.get("painting_plan_error") or "No joint candidate was produced by Analyse Trajectory 2."
            return self._export_current_route_csv(
                f"Joint candidate not exported: {reason}")
        if not getattr(self, "_conveyor_export_requested", False):
            return self._export_current_route_csv("No current analysis validation is available.")
        state = getattr(self, "_conveyor_export_state", None)
        preview = state.get("preview") if isinstance(state, dict) else None
        if (not isinstance(preview, dict) or preview.get("status") != "TIMED_KINEMATIC_PREVIEW"
                or preview.get("failures")):
            return self._export_current_route_csv(
                "No complete moving schedule is available. Exporting static waypoints without conveyor compensation.")
        try:
            from core.conveyor_group_report import route_signature
            from ui.world_robot_settings import _pose_matrix
            robot_world = _pose_matrix(self.world_robot_settings["robots"][self.selected_robot])
            product_world = self._product_world_transform_m()
            context = state["preview"]["frame_context"]
            if (self.current_mesh is not state["mesh"]
                    or self.selected_robot != state["robot"]
                    or self._conveyor_motion_settings_snapshot() != state["settings"]
                    or route_signature(getattr(self.viewer,"_interactive_spray_records",[]) or []) != state["signature"]
                    or not np.allclose(robot_world,context["world_robot"],atol=1e-8,rtol=0)
                    or not np.allclose(product_world,context["world_product_reference"],atol=1e-8,rtol=0)):
                raise ValueError("The route, product pose, robot installation or motion settings changed after analysis.")
        except (ValueError, TypeError, KeyError, RuntimeError, np.linalg.LinAlgError) as exc:
            return self._export_current_route_csv(
                f"{exc} Exporting static waypoints without conveyor compensation.")
        try:
            path, _ = QFileDialog.getSaveFileName(self,
                "Export timed conveyor CSV (kinematic preview only)",
                "conveyor_painting_waypoints_preview.csv", "CSV files (*.csv)")
            if not path:
                return
            if not path.lower().endswith(".csv"):
                path += ".csv"
            fixed_path = Path(path).with_name(Path(path).stem + "_fixed.csv")
            if fixed_path.exists() or Path(str(fixed_path)+".analysis.json").exists():
                if QMessageBox.question(self, "Replace fixed CSV?",
                        f"Replace the existing fixed export?\n{fixed_path}",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
            write_conveyor_preview_csv(path,state["preview"],state["robot"],fixed_path=fixed_path)
            self._append_reachability_log("[CONVEYOR] Exported " + path)
            self._append_reachability_log("[CONVEYOR] Fixed-group CSV: " + str(fixed_path))
            self._append_reachability_log("[CONVEYOR] Preview audits: matching .analysis.json files")
            QMessageBox.information(self,"Conveyor CSVs exported",
                f"Exported {state['preview']['input_count']} waypoints in each file, in ascending group World X.\n"
                f"Moving conveyor: {path}\n"
                f"Fixed groups: {fixed_path}\n\n"
                "The fixed file holds each group at its own starting World X, listed in its .analysis.json. "
                "Reposition the product between groups. Original nine-column CSV format preserved.\n"
                "Both are kinematic previews only: fixed and moving collision checks and transfers have not been validated.")
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            QMessageBox.critical(self,"Export conveyor CSV",str(exc))

    def _export_current_route_csv(self, unvalidated_reason=None):
        """Save current robot-frame poses without relaxing any execution checks."""
        try:
            return self.viewer._export_interactive_trajectory_csv(
                unvalidated_reason=unvalidated_reason)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            QMessageBox.critical(self, "Export trajectory", str(exc))
            return False

    def _show_conveyor_group_report(self, rows, preview, reference_x_m):
        """Show both moving kinematic coverage and static collision-checked results."""
        dialog=QDialog(self)
        dialog.setWindowTitle("Analyse Trajectory — Conveyor group results")
        dialog.resize(1060,440)
        layout=QVBoxLayout(dialog)
        complete=bool(preview and preview.get("status")=="TIMED_KINEMATIC_PREVIEW"
                      and not preview.get("failures"))
        planned=sum(row["planned"] for row in rows)
        total=sum(row["total"] for row in rows)
        corrected=sum(row["corrected"] for row in rows)
        entry_text=(f"Entry World X: {float(preview['entry_world_x_m']):.6f} m | "
                    if preview and preview.get("entry_world_x_m") is not None else "")
        heading=QLabel(f"{'COMPLETE KINEMATIC PREVIEW' if complete else 'INCOMPLETE MOVING SCHEDULE'}  |  "
                       f"{entry_text}+World X {float(preview.get('conveyor_speed_mm_s', self.world_robot_settings['workspace_conveyor_speed_mm_s'])) if preview else float(self.world_robot_settings['workspace_conveyor_speed_mm_s']):g} mm/s  |  Planned: {planned}/{total}  |  Corrected: {corrected}")
        heading.setWordWrap(True)
        heading.setStyleSheet("font-weight: 800;")
        layout.addWidget(heading)
        note=QLabel(f"Static reference World X: {reference_x_m:.6f} m. Moving planned counts are numerical "
                    "kinematic results, not collision-validated PASS results. Corrections exclude ordinary conveyor translation.")
        note.setWordWrap(True)
        layout.addWidget(note)
        headers=["Group","Start World X (m)","End World X (m)","Moving planned / total",
                 "Moving corrected","Static PASS / total","Status"]
        table=QTableWidget(len(rows),len(headers),dialog)
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        for i,row in enumerate(rows):
            start="—" if row["start_x_m"] is None else f"{row['start_x_m']:.6f}"
            end="—" if row["end_x_m"] is None else f"{row['end_x_m']:.6f}"
            values=[row["group_id"],start,end,f"{row['planned']}/{row['total']}",
                str(row["corrected"]),f"{row['static_pass']}/{row['total']}",row["status"]]
            for j,value in enumerate(values):
                table.setItem(i,j,QTableWidgetItem(value))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table,1)
        footer=QLabel("Click EXPORT CSV to save this moving schedule."
                     if complete else "EXPORT CSV remains available for the current static waypoints (unvalidated; no conveyor compensation).")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        close=QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def _get_selected_robot_product_transform(self, actor_transform=None):
        """Build Product-CAD -> selected robot-base transform in meters."""
        from ui.world_robot_settings import _pose_matrix

        robot_pose = self.world_robot_settings["robots"][self.selected_robot]
        transform_world_robot = _pose_matrix(robot_pose)
        transform_world_product = self._product_world_transform_m(actor_transform)
        transform_robot_product = (
            np.linalg.inv(transform_world_robot) @ transform_world_product
        )
        if (
            transform_robot_product.shape != (4, 4)
            or not np.all(np.isfinite(transform_robot_product))
        ):
            raise ValueError("Selected robot product transform is invalid.")
        return transform_robot_product

    def _apply_pending_world_product_transform(self):
        """Apply a saved World-frame product pose after the CAD unit becomes known."""
        pending = self._pending_world_product_transform_m
        if pending is None or getattr(self.viewer, "_pose_actor", None) is None:
            return False
        if not self._source_unit_ready():
            return False
        transform = np.asarray(pending, dtype=np.float64).copy()
        transform[:3, 3] /= MM_PER_UNIT[self.coordinate_unit] * 0.001
        self.viewer.restore_product_transform(transform)
        self._pending_world_product_transform_m = None
        return True

    def _refresh_selected_robot_pose_display(self, actor_transform=None):
        """Refresh the 3D pose readout from the active Robot Settings frame."""
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        try:
            transform = self._get_selected_robot_product_transform(actor_transform)
            viewer.set_robot_coordinate_context(self.selected_robot, transform)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError, RuntimeError):
            viewer._robot_product_transform = None
            viewer._selected_robot_name = self.selected_robot
            viewer._update_robot_pose_display()

    def _on_selected_robot_changed(self, robot_name):
        """Persist the active robot selection and refresh every frame conversion."""
        name = str(robot_name).strip().lower()
        if name not in ("robot1", "robot2", "robot3"):
            return
        robot_transition=name!=self.selected_robot
        if robot_transition:
            records=getattr(self.viewer,"_interactive_spray_records",[])
            pending=getattr(self.viewer,"_interactive_pending_spray_strokes",[])
            controls=getattr(self.viewer,"_interactive_spray_stroke_input_poses",[])
            if self._operation_running or records or pending or controls:
                self.viewer.set_selected_robot(self.selected_robot)
                self.status_bar.showMessage("Finish the operation and clear the current route before changing the active robot.",15000)
                return
            self._atx_handoff=None
            self._manual_atx_mesh=None
            restart_empty_route=self.active_stage==STAGE_SPRAY_TRAJECTORY and self.viewer._interactive_spray_active
            if restart_empty_route:
                self.viewer.finish_interactive_spray_path()
        else:
            restart_empty_route=False
        self.selected_robot = name
        if hasattr(self, "analyse_trajectory_button"):
            self._refresh_analysis_buttons()
        self.world_robot_settings["selected_robot"] = name
        try:
            save_world_robot_settings(
                self.world_robot_settings_path, self.world_robot_settings
            )
            self._refresh_selected_robot_pose_display()
            if restart_empty_route:self._start_interactive_spray_path()
            if robot_transition:self._refresh_workflow_ui()
            self.status_bar.showMessage(
                f"ACTIVE ROBOT FRAME: {name.upper()} | PRODUCT POSE UPDATED",
                7000,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Robot Selection Error", str(exc))

    def _restore_product_pose_for_path(self, selected_path):
        """Restore a pose only for the exact STEP file it was saved with."""
        selected_path = Path(selected_path).expanduser().resolve()
        saved_path = str(
            self.product_file_settings.value("product/last_pose_path", "")
        ).strip()
        if saved_path != str(selected_path):
            self._save_product_transform(np.eye(4, dtype=np.float64))
            return

        raw_matrix = self.product_file_settings.value(
            "product/last_pose_matrix", ""
        )
        try:
            matrix = np.asarray(json.loads(str(raw_matrix)), dtype=np.float64)
            self.viewer.restore_product_transform(matrix)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self.status_bar.showMessage(
                f"Saved product pose could not be restored: {exc}", 10000
            )

    def _restore_last_product_session(self):
        """Reload the last selected STEP product and its saved World pose."""
        if self.current_mesh is not None:
            return
        last_path = str(
            self.product_file_settings.value("product/last_step_path", "")
        ).strip()
        if not last_path:
            return
        path = Path(last_path).expanduser()
        if not path.is_file():
            self.status_bar.showMessage(
                "The previously loaded STEP product is no longer available. "
                "Use LOAD STEP PRODUCT to select it again.",
                12000,
            )
            return
        self.load_part(path)

    # ========================================================
    # UI HELPERS
    # ========================================================

    def _panel(self):
        frame = QFrame()
        frame.setObjectName("Panel")
        return frame

    def _section(self, text):
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        return label

    def _metric(self, title, value="--"):
        name = QLabel(title)
        name.setObjectName("Muted")

        result = QLabel(value)
        result.setObjectName("MetricValue")

        return name, result

    def _make_collapsible_section(self, title, section_id, content):
        """
        Create an accordion-style right-sidebar section.

        Only one section can be expanded at a time.
        Clicking the expanded section collapses it.
        Existing content widgets are preserved.
        """

        container = QWidget()
        container.setObjectName("CollapsibleSection")

        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(3)

        # Check whether another section is already expanded.
        another_section_open = any(
            button.isChecked()
            for button in self._right_section_buttons.values()
        )

        # Keep the original, ordinary QToolButton appearance.
        header = QToolButton()
        header.setText(title)
        header.setCheckable(True)

        # Only the first section starts expanded.
        initially_expanded = not another_section_open
        header.setChecked(initially_expanded)

        header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        header.setArrowType(
            Qt.DownArrow if initially_expanded else Qt.RightArrow
        )
        header.setObjectName("CollapsibleSectionHeader")

        header.setSizePolicy(
            QSizePolicy.Maximum,
            QSizePolicy.Fixed,
        )

        content.setObjectName("CollapsibleSectionBody")
        content.setVisible(initially_expanded)

        def on_toggled(expanded, body=content, button=header):
            # If this section opens, close all other sections.
            if expanded:
                for other_id, other_button in (
                    self._right_section_buttons.items()
                ):
                    if other_button is not button:
                        other_button.setChecked(False)

            body.setVisible(expanded)

            button.setArrowType(
                Qt.DownArrow if expanded else Qt.RightArrow
            )

        header.toggled.connect(on_toggled)

        # Place each compact accordion button at the left edge.
        container_layout.addWidget(header, 0, Qt.AlignLeft)
        container_layout.addWidget(content)

        # Register this section.
        self._right_section_bodies[section_id] = content
        self._right_section_buttons[section_id] = header

        return container



    def _toggle_right_sidebar(self):
        self._right_sidebar_visible = not self._right_sidebar_visible

        self.right_panel.setVisible(
            self._right_sidebar_visible
        )

        if self._right_sidebar_visible:
            # Sidebar visible → LEFT arrow → click to collapse.
            self.right_sidebar_toggle.setIcon(
                self.style().standardIcon(
                    QStyle.StandardPixmap.SP_ArrowRight
                )
            )

            self.right_sidebar_toggle.setToolTip(
                "Collapse right sidebar"
            )

        else:
            # Sidebar hidden → RIGHT arrow → click to expand.
            self.right_sidebar_toggle.setIcon(
                self.style().standardIcon(
                    QStyle.StandardPixmap.SP_ArrowLeft
                )
            )

            self.right_sidebar_toggle.setToolTip(
                "Expand right sidebar"
            )

    # ========================================================
    # MAIN LAYOUT
    # ========================================================

    
    def _collapse_patch_inspection_section(self):
        """
        Collapse the Patch Inspection accordion section.
        Keep its header available in the sidebar.
        """

        button = self._right_section_buttons.get(
            "patch_inspection"
        )

        if button is not None:
            button.setChecked(False)

    def _expand_patch_inspection_section(self):
        button = self._right_section_buttons.get(
            "patch_inspection"
        )

        if button is not None:
            button.setChecked(True)


    def _expand_summary_section(self):
        button = self._right_section_buttons.get("stage_summary")
        if button is not None:
            button.setChecked(True)


    def _set_patch_inspection_readonly(self, readonly=True):
        # Disable the complete row container in one Qt operation. Iterating
        # over every patch widget on each workflow refresh made Stage 3 entry
        # increasingly slow on products with many patches.
        self.patch_rows_container.setEnabled(not readonly)

    def _build_ui(self):
        central = QWidget()

        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(8)

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        root.addLayout(self._build_header())

        # ----------------------------------------------------
        # MAIN WORKSPACE
        # ----------------------------------------------------

        workspace = QHBoxLayout()
        workspace.setSpacing(6)

        # 3D Viewer
        self.viewer = ProductViewer()
        self.viewer.set_transfer_sprayer_profile(self.sprayer_profile)
        self.viewer.set_robot_motion_settings(self.robot_settings)
        self.viewer.pose_confirmed.connect(self._save_reference_pose)
        self.viewer.product_transform_changed.connect(
            self._save_product_transform
        )
        self.viewer.patch_selected.connect(
            self._on_viewer_patch_selected
        )
        self.viewer.surface_reclicked.connect(self._on_viewer_surface_reclicked)
        self.viewer.surface_shift_clicked.connect(self._toggle_selected_surface)
        self.viewer.route_readiness_changed.connect(
            self._on_manual_route_readiness_changed
        )
        self.viewer.spray_samples_changed.connect(
            self._on_spray_samples_changed
        )
        self.viewer.hole_insertion_depth_changed.connect(
            self._on_hole_insertion_depth_changed
        )

        # Left sidebar
        self.left_panel = self._build_left_panel()
        self.left_panel.setFixedWidth(330)

        # Right sidebar
        self.right_panel = self._build_right_panel()
        self.right_panel.setFixedWidth(400)
        self._move_route_controls_to_sidebar()

        # ----------------------------------------------------
        # RIGHT SIDEBAR TOGGLE BUTTON
        # ----------------------------------------------------

        self._right_sidebar_visible = True

        self.right_sidebar_toggle = QToolButton()
        self.right_sidebar_toggle.setFixedSize(48, 78)

        self.right_sidebar_toggle.setIconSize(QSize(24, 24))
        self.right_sidebar_toggle.setToolButtonStyle(
            Qt.ToolButtonIconOnly
        )
        self.right_sidebar_toggle.setAutoRaise(False)

        # Initial state: sidebar visible, arrow points LEFT.
        self.right_sidebar_toggle.setIcon(
            self.style().standardIcon(
                QStyle.StandardPixmap.SP_ArrowRight
            )
        )

        self.right_sidebar_toggle.setToolTip(
            "Collapse right sidebar"
        )

        self.right_sidebar_toggle.setStyleSheet("""
            QToolButton {
                background-color: #14232E;
                border: 2px solid #203B4B;
                border-radius: 8px;
                padding: 8px;
            }

            QToolButton:hover {
                background-color: #203B4B;
                border: 2px solid #00BCD4;
            }

            QToolButton:pressed {
                background-color: #0D1822;
            }
        """)

        self.right_sidebar_toggle.clicked.connect(
            self._toggle_right_sidebar
        )

        # ----------------------------------------------------
        # WORKSPACE WIDGET ORDER
        # ----------------------------------------------------

        workspace.addWidget(self.left_panel)
        workspace.addWidget(self.viewer, 1)

        workspace.addWidget(
            self.right_sidebar_toggle,
            0,
            Qt.AlignVCenter,
        )

        workspace.addWidget(self.right_panel)

        root.addLayout(workspace, 1)

        # ----------------------------------------------------
        # CENTRAL WIDGET
        # ----------------------------------------------------

        self.setCentralWidget(central)

        # ----------------------------------------------------
        # STATUS BAR
        # ----------------------------------------------------

        self.status_bar = QStatusBar()
        self.status_bar.showMessage(
            "SYSTEM READY  |  WAITING FOR PRODUCT"
        )
        self.setStatusBar(self.status_bar)



    def _move_route_controls_to_sidebar(self):
        """Place spray setup controls and recorded-path controls in separate accordions."""
        viewer_layout = self.viewer.layout()
        interaction_controls = self.viewer.interaction_mode_panel
        viewer_layout.removeWidget(interaction_controls)
        interaction_controls.setParent(self.spray_settings_scroll.widget())
        interaction_controls.setMinimumWidth(0)
        interaction_controls.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Maximum,
        )
        self.spray_settings_layout.addWidget(interaction_controls)
        interaction_controls.show()

        waypoint_panel = self.viewer.waypoint_selector_panel
        viewer_layout.removeWidget(waypoint_panel)
        waypoint_panel.setParent(self.route_controls_scroll.widget())
        waypoint_panel.setMinimumWidth(0)
        waypoint_panel.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Maximum,
        )
        self.route_controls_layout.insertWidget(0, waypoint_panel)
        waypoint_panel.show()

        for widget in (
            self.viewer.interactive_recorded_path_panel,
            self.viewer.display_control_panel,
        ):
            viewer_layout.removeWidget(widget)
            widget.setParent(self.route_controls_scroll.widget())
            widget.setMinimumWidth(0)
            widget.setSizePolicy(
                QSizePolicy.Expanding,
                QSizePolicy.Maximum,
            )
            self.route_controls_layout.addWidget(widget)

        # Keep simulation Start/Stop controls directly visible at the top
        # of the Recorded Spray Path accordion. They are separated from the
        # recorded-path information panel so their visibility does not depend
        # on that panel's content visibility.
        recorded_panel_layout = self.viewer.interactive_recorded_path_panel.layout()
        simulation_controls = QFrame()
        simulation_controls.setObjectName("SpraySimulationControls")
        simulation_controls_layout = QHBoxLayout(simulation_controls)
        simulation_controls_layout.setContentsMargins(4, 4, 4, 4)
        simulation_controls_layout.setSpacing(8)
        for button in (
            self.viewer.recorded_path_replay_button,
            self.viewer.recorded_path_stop_button,
        ):
            recorded_panel_layout.removeWidget(button)
            button.setParent(simulation_controls)
            button.setMinimumHeight(40)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            simulation_controls_layout.addWidget(button, 1)
        self.route_controls_layout.insertWidget(0, simulation_controls)
        self.simulation_playback_controls = simulation_controls
        simulation_controls.hide()

        # CSV import/export are simulation file actions, not playback
        # controls. Keep them in a fixed footer at the bottom of the
        # entire right sidebar, outside every accordion and scroll area.
        recorded_layout = self.viewer.interactive_recorded_path_panel.layout()
        csv_footer = QFrame()
        csv_footer.setObjectName("SimulationCsvFooter")
        csv_footer.setStyleSheet("""
            QFrame#SimulationCsvFooter {
                background: #10212C;
                border: 1px solid #36566A;
                border-radius: 6px;
            }
            QFrame#SimulationCsvFooter QLabel {
                color: #00E5FF;
                font-weight: 800;
                border: none;
            }
            QFrame#SimulationCsvFooter QPushButton {
                min-height: 40px;
                background: #183244;
                color: #E2EDF4;
                border: 1px solid #3B687E;
                border-radius: 5px;
                padding: 6px 10px;
                font-weight: 800;
            }
            QFrame#SimulationCsvFooter QPushButton:hover {
                background: #21485D;
                border-color: #00DDF5;
            }
            QFrame#SimulationCsvFooter QPushButton:disabled {
                background: #18232C;
                color: #586873;
                border: 1px solid #293943;
            }
        """)
        csv_layout = QVBoxLayout(csv_footer)
        csv_layout.setContentsMargins(10, 8, 10, 8)
        csv_layout.setSpacing(7)
        csv_title = QLabel("CSV FILE")
        csv_layout.addWidget(csv_title)
        csv_buttons = QHBoxLayout()
        csv_buttons.setSpacing(8)
        for button in (
            self.viewer.recorded_path_import_button,
            self.viewer.recorded_path_export_button,
        ):
            recorded_layout.removeWidget(button)
            button.setParent(csv_footer)
            button.setMinimumWidth(0)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            csv_buttons.addWidget(button, 1)
        csv_layout.addLayout(csv_buttons)
        # Keep the same action; after moving analysis export the scheduled
        # poses rather than the static product-local record.
        self.viewer.recorded_path_export_button.clicked.disconnect(
            self.viewer._export_interactive_trajectory_csv)
        self.viewer.recorded_path_export_button.clicked.connect(self._export_analysis_route_csv)

        self.runtime_readiness_label = QLabel("MOVEIT: CHECKING READINESS")
        self.runtime_readiness_label.setWordWrap(True)
        readiness_row = QHBoxLayout()
        readiness_row.addWidget(self.runtime_readiness_label, 1)
        self.runtime_retry_button = QPushButton("RETRY")
        self.runtime_retry_button.setFixedWidth(76)
        self.runtime_retry_button.setToolTip(
            "Recheck Robot 1 ROS/MoveIt and recover the application-owned reachability runtime if needed. "
            "External ROS nodes will not be stopped.")
        readiness_row.addWidget(self.runtime_retry_button, 0, Qt.AlignTop)
        csv_layout.addLayout(readiness_row)
        self.analyse_trajectory_button = QPushButton("ANALYSE TRAJECTORY")
        self.analyse_trajectory_button.setToolTip(
            "Check every recorded spray pose in the selected robot base frame using the existing left-arm MoveIt model."
        )
        self.analyse_trajectory_button.setMinimumHeight(40)
        self.analyse_trajectory_button.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self.analyse_trajectory_button.clicked.connect(
            self._analyse_interactive_trajectory
        )
        csv_layout.addWidget(self.analyse_trajectory_button)

        self.analyse_trajectory_2_button = QPushButton("ANALYSE TRAJECTORY 2")
        self.analyse_trajectory_2_button.setMinimumHeight(40)
        self.analyse_trajectory_2_button.setToolTip(
            "Find corrected stationary painting strokes at the current World X. "
            "Remove proven geometric rejects only; preserve unsolved waypoints for reanalysis.")
        self.analyse_trajectory_2_button.clicked.connect(self._analyse_fixed_x_trajectory)
        csv_layout.addWidget(self.analyse_trajectory_2_button)
        self.analyse_trajectory_3_button = QPushButton("ANALYSE TRAJECTORY 3")
        self.analyse_trajectory_3_button.setMinimumHeight(40)
        self.analyse_trajectory_3_button.setToolTip(
            "Selected robot simulation: full stationary preflight per surface group at current X, then saved X candidates.")
        self.analyse_trajectory_3_button.clicked.connect(self._analyse_trajectory_3)
        csv_layout.addWidget(self.analyse_trajectory_3_button)
        self.analyse_trajectory_4_button = QPushButton("ANALYSE TRAJECTORY 4")
        self.analyse_trajectory_4_button.setMinimumHeight(40)
        self.analyse_trajectory_4_button.setToolTip(
            "Robot 1: directly compensate ATX waypoints for conveyor motion using AT2 solved joints; "
            "validate smooth joint motion and export one timed analysis CSV.")
        self.analyse_trajectory_4_button.clicked.connect(self._analyse_trajectory_4)
        csv_layout.addWidget(self.analyse_trajectory_4_button)
        self.analyse_trajectory_5_button = QPushButton("AT5 — ANALYSE SPRAY-OFF TRANSFERS")
        self.analyse_trajectory_5_button.setMinimumHeight(40)
        self.analyse_trajectory_5_button.setToolTip(
            "Import compensated AT4 pairs, plan fixed-time transfers and validate against the moving product.")
        self.analyse_trajectory_5_button.clicked.connect(self._analyse_trajectory_5)
        csv_layout.addWidget(self.analyse_trajectory_5_button)


        self.stop_analyse_trajectory_button = QPushButton("STOP ANALYSIS")
        self.stop_analyse_trajectory_button.setMinimumHeight(40)
        self.stop_analyse_trajectory_button.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self.stop_analyse_trajectory_button.setToolTip(
            "Finish the current waypoint, save its checkpoint, and leave later points unprocessed."
        )
        self.stop_analyse_trajectory_button.clicked.connect(
            self._request_stop_interactive_trajectory_analysis
        )
        self.stop_analyse_trajectory_button.hide()
        csv_layout.addWidget(self.stop_analyse_trajectory_button)

        right_panel_layout = self.right_panel.layout()
        # _build_right_panel already places a stretch before the action footer.
        # Do not add another stretch here: it would push the action buttons
        # upward and leave empty space beneath them when the CSV footer is hidden.
        right_panel_layout.addWidget(csv_footer)
        self.simulation_csv_footer = csv_footer
        csv_footer.hide()

        self.route_controls_layout.addStretch(1)

    # ========================================================
    # HEADER
    # ========================================================

    def _build_header(self):
        header = QHBoxLayout()
        title_block = QVBoxLayout()

        title = QLabel("OPENARMX PAINTING CONTROL SYSTEM")
        title.setObjectName("MainTitle")

        subtitle = QLabel(
            "INDUSTRIAL SPRAY PAINTING  "
            "•  PRODUCT → GEOMETRY → SURFACES → SPRAY TRAJECTORY"
        )
        subtitle.setObjectName("Subtitle")

        title_block.addWidget(title)
        title_block.addWidget(subtitle)

        header.addLayout(title_block)
        header.addStretch()

        self.system_status = QLabel("● SYSTEM ONLINE")
        self.system_status.setStyleSheet(
            "color: #00E676; font-weight: bold;"
        )
        header.addWidget(self.system_status)

        return header

    # ========================================================
    # LEFT PANEL
    # ========================================================

    def _build_left_panel(self):
        panel = self._panel()

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(9)

        layout.addWidget(self._section("PRODUCT"))

        self.part_name_label = QLabel("NO PRODUCT LOADED")
        self.part_name_label.setWordWrap(True)
        self.part_name_label.setObjectName("MetricValue")
        layout.addWidget(self.part_name_label)

        self.load_button = QPushButton("LOAD STEP PRODUCT")
        self.load_button.clicked.connect(self.load_stl_dialog)
        layout.addWidget(self.load_button)

        layout.addSpacing(5)
        layout.addWidget(self._section("MODEL COORDINATE UNIT"))

        self.coordinate_unit_selector = QComboBox()
        self.coordinate_unit_selector.addItem(
            "Select coordinate unit",
            "unknown",
        )

        for unit in ("mm", "cm", "m", "in", "ft"):
            self.coordinate_unit_selector.addItem(unit, unit)

        self.coordinate_unit_selector.currentIndexChanged.connect(
            self._on_coordinate_unit_changed
        )
        layout.addWidget(self.coordinate_unit_selector)

        layout.addSpacing(5)
        layout.addWidget(self._section("DISPLAY UNIT"))

        self.unit_selector = QComboBox()
        self.unit_selector.addItems(["mm", "cm", "m", "in", "ft"])
        self.unit_selector.setCurrentText("mm")
        self.unit_selector.currentTextChanged.connect(
            self._on_unit_changed
        )
        layout.addWidget(self.unit_selector)

        # Geometry statistics and bounding dimensions are intentionally
        # removed from the left sidebar. Geometry analysis remains available
        # through the workflow and its summary panels.

        layout.addSpacing(8)
        layout.addWidget(self._section("VIEW"))

        self.reset_camera_button = QPushButton("RESET CAMERA")
        self.reset_camera_button.clicked.connect(
            self.viewer.reset_camera
        )
        layout.addWidget(self.reset_camera_button)

        self.world_robot_settings_button = QPushButton("ROBOT SETTINGS")
        self.world_robot_settings_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        )
        self.world_robot_settings_button.setObjectName("PrimaryButton")
        self.world_robot_settings_button.setToolTip(
            "Configure Robot1, Robot2, Robot3 installation poses and the product pose in the World frame."
        )
        self.world_robot_settings_button.clicked.connect(
            self._open_world_robot_settings
        )
        layout.addWidget(self.world_robot_settings_button)

        layout.addSpacing(8)
        layout.addWidget(self._section("SPRAYER"))

        self.sprayer_settings_button = QPushButton(
            "SPRAYER SETTINGS"
        )
        self.sprayer_settings_button.setObjectName("PrimaryButton")
        self.sprayer_settings_button.setToolTip(
            "Configure sprayer technical specifications and preview its spray pattern."
        )
        self.sprayer_settings_button.clicked.connect(
            self._open_sprayer_settings
        )
        layout.addWidget(self.sprayer_settings_button)

        self.robot_settings_button = QPushButton("ROBOT ARM SETTINGS")
        self.robot_settings_button.setObjectName("PrimaryButton")
        self.robot_settings_button.setToolTip(
            "Set painting travel speed and the maximum spacing between spray trajectory points."
        )
        self.robot_settings_button.clicked.connect(self._open_robot_settings)
        layout.addWidget(self.robot_settings_button)

        self.sprayer_profile_label = QLabel(
            f"ACTIVE PROFILE: {self.sprayer_profile.get('name', 'default sprayer')}"
        )
        self.sprayer_profile_label.setObjectName("Muted")
        self.sprayer_profile_label.setWordWrap(True)
        layout.addWidget(self.sprayer_profile_label)

        self.coating_process_button = QPushButton("COATING PROCESS PARAMETERS")
        self.coating_process_button.setObjectName("PrimaryButton")
        self.coating_process_button.setToolTip(
            "Configure target dry-film thickness, paint flow, transfer efficiency, solids and process motion."
        )
        self.coating_process_button.clicked.connect(self._open_coating_process_settings)
        layout.addWidget(self.coating_process_button)

        self.coating_process_label = QLabel(
            f"PROCESS: {self.coating_process.get('name', 'default coating process')}  |  "
            f"TARGET: {self.coating_process.get('target_dry_film_thickness_um', 0.0):.1f} µm"
        )
        self.coating_process_label.setObjectName("Muted")
        self.coating_process_label.setWordWrap(True)
        layout.addWidget(self.coating_process_label)

        layout.addStretch()
        return panel

    # ========================================================
    # RIGHT PANEL - COLLAPSIBLE SECTIONS
    # ========================================================

    
    
    def _build_right_panel(self):
        panel = self._panel()

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # ----------------------------------------------------
        # SPRAY SETTING
        # ----------------------------------------------------
        self.spray_settings_content = QWidget()
        spray_settings_outer = QVBoxLayout(self.spray_settings_content)
        spray_settings_outer.setContentsMargins(4, 4, 4, 4)
        spray_settings_outer.setSpacing(0)

        self.spray_settings_scroll = QScrollArea()
        self.spray_settings_scroll.setObjectName("SpraySettingsScroll")
        self.spray_settings_scroll.setWidgetResizable(True)
        self.spray_settings_scroll.setFrameShape(QFrame.NoFrame)
        self.spray_settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.spray_settings_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.spray_settings_scroll.setMaximumHeight(520)

        spray_settings_body = QWidget()
        self.spray_settings_layout = QVBoxLayout(spray_settings_body)
        self.spray_settings_layout.setContentsMargins(4, 4, 12, 8)
        self.spray_settings_layout.setSpacing(8)
        self.spray_settings_scroll.setWidget(spray_settings_body)
        spray_settings_outer.addWidget(self.spray_settings_scroll)

        self.spray_settings_section = self._make_collapsible_section(
            "SPRAY SETTING",
            "spray_settings",
            self.spray_settings_content,
        )
        self._right_section_buttons["spray_settings"].setMinimumWidth(360)
        self.spray_settings_section.hide()

        # ----------------------------------------------------
        # RECORDED SPRAY PATH
        # ----------------------------------------------------
        self.route_controls_content = QWidget()
        route_outer_layout = QVBoxLayout(self.route_controls_content)
        route_outer_layout.setContentsMargins(4, 4, 4, 4)
        route_outer_layout.setSpacing(0)
        self.route_controls_outer_layout = route_outer_layout

        self.route_controls_scroll = QScrollArea()
        self.route_controls_scroll.setObjectName("RecordedSprayPathScroll")
        self.route_controls_scroll.setWidgetResizable(True)
        self.route_controls_scroll.setFrameShape(QFrame.NoFrame)
        self.route_controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.route_controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.route_controls_scroll.setMinimumHeight(520)
        self.route_controls_scroll.setMaximumHeight(1000)

        route_controls_body = QWidget()
        self.route_controls_layout = QVBoxLayout(route_controls_body)
        self.route_controls_layout.setContentsMargins(4, 4, 12, 8)
        self.route_controls_layout.setSpacing(8)

        self.recorded_spray_group_list = ReorderableSprayGroupList()
        self.recorded_spray_group_list.setToolTip(
            "Drag a spray group up or down to change the execution order. "
            "The path shape and direction inside each group remain unchanged. "
            "Click a row to highlight its waypoints in cyan (display only)."
        )
        self.recorded_spray_group_list.currentItemChanged.connect(self._on_recorded_spray_group_selected)
        self.recorded_spray_group_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )
        self.recorded_spray_group_list.setMinimumHeight(220)
        self.recorded_spray_group_list.setMaximumHeight(520)
        self.recorded_spray_group_list.orderChanged.connect(
            self._on_recorded_spray_groups_reordered
        )
        self.route_controls_layout.addWidget(self.recorded_spray_group_list)

        self.recorded_spray_path_empty_label = QLabel(
            "No finalized spray groups yet. Draw independent strokes, then generate the spray route."
        )
        self.recorded_spray_path_empty_label.setObjectName("Muted")
        self.recorded_spray_path_empty_label.setWordWrap(True)
        self.route_controls_layout.addWidget(self.recorded_spray_path_empty_label)

        self.recorded_spray_path_total_label = QLabel(
            "TOTAL SPRAY LENGTH: 0.0 mm  |  TOTAL EXECUTION TIME: 00:00"
        )
        self.recorded_spray_path_total_label.setObjectName("MetricValue")
        self.recorded_spray_path_total_label.setWordWrap(True)
        self.route_controls_layout.addWidget(self.recorded_spray_path_total_label)

        self.recorded_spray_path_note_label = QLabel(
            "Execution time is spray motion only; MoveIt2 transfer time between groups is not included."
        )
        self.recorded_spray_path_note_label.setObjectName("Muted")
        self.recorded_spray_path_note_label.setWordWrap(True)
        self.route_controls_layout.addWidget(self.recorded_spray_path_note_label)

        self.route_controls_scroll.setWidget(route_controls_body)
        route_outer_layout.addWidget(self.route_controls_scroll)
        self.route_controls_section = self._make_collapsible_section(
            "RECORDED SPRAY PATH",
            "recorded_spray_path",
            self.route_controls_content,
        )
        self._right_section_buttons["recorded_spray_path"].setMinimumWidth(360)
        self.route_controls_section.hide()
        self._recorded_spray_list_updating = False

        # ----------------------------------------------------
        # ACTIVE WORKFLOW SECTION
        # ----------------------------------------------------
        active_content = QWidget()
        active_layout = QVBoxLayout(active_content)
        active_layout.setContentsMargins(5, 2, 5, 4)
        active_layout.setSpacing(5)

        self.current_stage_label = QLabel("PRODUCT SETUP")
        self.current_stage_label.setObjectName("MetricValue")
        self.current_stage_label.setWordWrap(True)
        active_layout.addWidget(self.current_stage_label)

        self.workflow_description = QLabel(
            "Load a product model to begin."
        )
        self.workflow_description.setObjectName("Muted")
        self.workflow_description.setWordWrap(True)
        active_layout.addWidget(self.workflow_description)

        self.hole_insertion_depth_panel = QFrame()
        self.hole_insertion_depth_panel.setObjectName("HoleInsertionDepthPanel")
        self.hole_insertion_depth_panel.setStyleSheet(
            "QFrame#HoleInsertionDepthPanel { background: #10232D; "
            "border: 1px solid #315566; border-radius: 6px; }"
        )
        hole_depth_layout = QVBoxLayout(self.hole_insertion_depth_panel)
        hole_depth_layout.setContentsMargins(9, 7, 9, 8)
        hole_depth_layout.setSpacing(5)
        self.hole_insertion_depth_instruction = QLabel(
            "SCROLL: ADJUST DEPTH  |  CLICK: ADD WAYPOINT"
        )
        self.hole_insertion_depth_instruction.setWordWrap(True)
        self.hole_insertion_depth_instruction.setStyleSheet(
            "color: #B5C9D4; font-size: 8pt; border: none;"
        )
        hole_depth_layout.addWidget(self.hole_insertion_depth_instruction)
        hole_depth_title = QLabel("HOLE INSERTION DEPTH")
        hole_depth_title.setStyleSheet(
            "color: #8FA8B8; font-size: 8pt; font-weight: 800; border: none;"
        )
        hole_depth_layout.addWidget(hole_depth_title)
        self.hole_insertion_depth_value = QLabel("0.0 mm")
        self.hole_insertion_depth_value.setStyleSheet(
            "color: #00E5A8; font-size: 19pt; font-weight: 800; border: none;"
        )
        hole_depth_layout.addWidget(self.hole_insertion_depth_value)
        self.hole_insertion_depth_bar = QProgressBar()
        self.hole_insertion_depth_bar.setRange(0, 1000)
        self.hole_insertion_depth_bar.setValue(0)
        self.hole_insertion_depth_bar.setTextVisible(False)
        self.hole_insertion_depth_bar.setFixedHeight(8)
        self.hole_insertion_depth_bar.setStyleSheet(
            "QProgressBar { background: #1A303B; border: none; border-radius: 4px; } "
            "QProgressBar::chunk { background: #00C995; border-radius: 4px; }"
        )
        hole_depth_layout.addWidget(self.hole_insertion_depth_bar)
        self.hole_insertion_depth_range = QLabel("0 mm  |  HOLE END: --")
        self.hole_insertion_depth_range.setStyleSheet(
            "color: #8FA8B8; font-size: 8pt; border: none;"
        )
        hole_depth_layout.addWidget(self.hole_insertion_depth_range)
        self.hole_insertion_depth_panel.hide()
        active_layout.addWidget(self.hole_insertion_depth_panel)

        self.workflow_status_label = QLabel(
            "STATUS: WAITING FOR PRODUCT"
        )
        self.workflow_status_label.setStyleSheet(
            "color: #FFD740; font-weight: bold;"
        )
        self.workflow_status_label.setWordWrap(True)
        active_layout.addWidget(self.workflow_status_label)

        active_section = self._make_collapsible_section(
            "ACTIVE WORKFLOW",
            "active_workflow",
            active_content,
        )

        self._right_section_buttons[
            "active_workflow"
        ].setChecked(False)

        layout.addWidget(active_section)

        # ----------------------------------------------------
        # PROCESS OVERVIEW SECTION
        # ----------------------------------------------------
        process_content = QWidget()
        process_layout = QVBoxLayout(process_content)
        process_layout.setContentsMargins(5, 2, 5, 4)
        process_layout.setSpacing(4)

        self.pipeline_labels = []

        for item in PIPELINE_ITEMS:
            label = QLabel("○  " + item)
            label.setObjectName("Muted")
            label.setWordWrap(True)

            process_layout.addWidget(label)
            self.pipeline_labels.append(label)

        process_section = self._make_collapsible_section(
            "PROCESS OVERVIEW",
            "process_overview",
            process_content,
        )

        # The first (Product Setup) page should open Process Overview by
        # default, regardless of the hidden route-controls accordion created
        # earlier in the sidebar build sequence.
        self._right_section_buttons["process_overview"].setChecked(True)

        layout.addWidget(process_section)

        # ----------------------------------------------------
        # STAGE SUMMARY SECTION
        # ----------------------------------------------------
        summary_content = QWidget()
        summary_layout = QVBoxLayout(summary_content)
        summary_layout.setContentsMargins(5, 2, 5, 4)
        summary_layout.setSpacing(4)

        summary_row = QHBoxLayout()
        summary_row.setContentsMargins(0, 0, 0, 0)
        summary_row.setSpacing(8)

        self.summary_chart = PatchDistributionChart()
        self.summary_chart.hide()
        summary_row.addWidget(
            self.summary_chart,
            0,
            Qt.AlignVCenter,
        )

        self.analysis_summary = QLabel("AWAITING PRODUCT")
        self.analysis_summary.setWordWrap(True)
        self.analysis_summary.setTextFormat(Qt.RichText)
        self.analysis_summary.setObjectName("Muted")
        summary_row.addWidget(self.analysis_summary, 1)

        summary_layout.addLayout(summary_row)

        # The collapsible section title is the single SUMMARY heading.
        # Keep the legacy inner label hidden for compatibility with
        # existing stage callbacks that still update its text.
        self.summary_section = QLabel("SUMMARY")
        self.summary_section.setObjectName("Muted")
        self.summary_section.hide()
        summary_layout.addWidget(self.summary_section)

        summary_section = self._make_collapsible_section(
            "SUMMARY",
            "stage_summary",
            summary_content,
        )

        self._right_section_buttons[
            "stage_summary"
        ].setChecked(False)

        layout.addWidget(summary_section)

        # ----------------------------------------------------
        # PAINTING PATCHES SECTION
        # ----------------------------------------------------
        self.patch_inspection_panel = QFrame()
        self.patch_inspection_panel.setObjectName(
            "PatchInspectionPanel"
        )

        patch_outer_layout = QVBoxLayout(
            self.patch_inspection_panel
        )
        patch_outer_layout.setContentsMargins(0, 0, 0, 0)
        patch_outer_layout.setSpacing(0)

        patch_content = QWidget()
        patch_layout = QVBoxLayout(patch_content)
        patch_layout.setContentsMargins(5, 2, 5, 4)
        patch_layout.setSpacing(5)

        # ----------------------------------------------------
        # PAINTING SELECTION SUMMARY
        # ----------------------------------------------------
        self.patch_progress_label = QLabel(
            "PAINTING AREAS ASSIGNED: 0 / 0"
        )
        self.patch_progress_label.setObjectName("MetricValue")
        patch_layout.addWidget(self.patch_progress_label)
        surface_hint=QLabel("Click a surface to select it. Shift-click adds/removes surfaces; double-click selects its Group ID. Click one or more robot buttons to add the selection to each robot. Remaining approved surfaces are assigned to the nearest selected area when you continue.")
        surface_hint.setWordWrap(True)
        patch_layout.addWidget(surface_hint)
        from core.painting_geometry import ROBOT_AREA_COLORS
        self.robot_area_controls=QWidget()
        area_layout=QVBoxLayout(self.robot_area_controls)
        area_layout.setContentsMargins(0,0,0,0)
        area_layout.setSpacing(5)
        buttons=QHBoxLayout()
        self.robot_area_buttons=[]
        for i,(robot,color) in enumerate(ROBOT_AREA_COLORS.items(),1):
            button=QPushButton(f"Robot {i}")
            button.setStyleSheet(f"QPushButton {{ color: {color}; border: 1px solid {color}; padding: 6px; font-weight: bold; }}")
            button.setToolTip(f"Add selected surfaces to Robot {i}; keep all existing robot assignments.")
            button.clicked.connect(lambda checked=False,r=robot:self._assign_selected_painting_area(r))
            buttons.addWidget(button)
            self.robot_area_buttons.append(button)
        area_layout.addLayout(buttons)
        self.robot_area_counts=QLabel()
        self.robot_area_counts.setWordWrap(True)
        area_layout.addWidget(self.robot_area_counts)
        clear_button=QPushButton("Clear all robots from selection")
        clear_button.clicked.connect(lambda:self._assign_selected_painting_area(None))
        area_layout.addWidget(clear_button)
        self.robot_area_buttons.append(clear_button)
        patch_layout.addWidget(self.robot_area_controls)
        self.robot_area_controls.hide()

        # ----------------------------------------------------
        # PAINTING SELECTION STATUS
        # Exactly one status label
        # ----------------------------------------------------
        self.patch_inspection_status_label = QLabel(
            "PAINTING AREA ASSIGNMENT INCOMPLETE"
        )
        self.patch_inspection_status_label.setObjectName(
            "PatchInspectionStatus"
        )
        self.patch_inspection_status_label.setAlignment(
            Qt.AlignCenter
        )
        self.patch_inspection_status_label.setWordWrap(True)
        self.patch_inspection_status_label.setStyleSheet("""
            QLabel {
                color: #FFD740;
                font-weight: bold;
                padding: 5px;
            }
        """)
        self.patch_inspection_status_label.hide()

        patch_layout.addWidget(
            self.patch_inspection_status_label
        )

        # ----------------------------------------------------
        # PAINTING SELECTION PROGRESS
        # Exactly one patch progress bar
        # ----------------------------------------------------
        self.patch_progress_bar = QProgressBar()
        self.patch_progress_bar.setRange(0, 100)
        self.patch_progress_bar.setValue(100)
        self.patch_progress_bar.setFormat("%p%")
        self.patch_progress_bar.setFixedHeight(10)

        patch_layout.addWidget(self.patch_progress_bar)

        # ----------------------------------------------------
        # FULL PRODUCT VIEW
        # Restore full opacity after the operator finishes
        # inspecting individual patches.
        # ----------------------------------------------------
        self.show_full_product_button = QPushButton(
            "SHOW FULL PRODUCT"
        )
        self.show_full_product_button.setObjectName(
            "PatchViewButton"
        )
        self.show_full_product_button.setToolTip(
            "Clear the active surface highlight without changing Paint / No Paint decisions."
        )
        self.show_full_product_button.setStyleSheet("""
            QPushButton#PatchViewButton {
                background-color: #17465A;
                color: #EAFBFF;
                border: 1px solid #00B8D9;
                border-radius: 4px;
                padding: 7px 10px;
                font-weight: bold;
            }
            QPushButton#PatchViewButton:hover {
                background-color: #21627A;
                border-color: #4DFFE1;
            }
            QPushButton#PatchViewButton:pressed {
                background-color: #103546;
            }
        """)
        self.show_full_product_button.clicked.connect(
            self._show_full_product_view
        )
        patch_layout.addWidget(self.show_full_product_button)

        # ----------------------------------------------------
        # PATCH LIST
        # ----------------------------------------------------
        self.patch_scroll = QScrollArea()
        self.patch_scroll.setWidgetResizable(True)
        self.patch_scroll.setMinimumHeight(320)
        self.patch_scroll.setMaximumHeight(520)
        self.patch_scroll.setFrameShape(QFrame.NoFrame)
        self.patch_scroll.setStyleSheet("""
            QScrollArea { background: transparent; border: none; }
            QScrollBar:vertical { background: #0B1620; width: 8px; margin: 0; }
            QScrollBar::handle:vertical { background: #365264; border-radius: 4px; min-height: 26px; }
            QScrollBar::handle:vertical:hover { background: #4B788E; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
        """)

        self.patch_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )
        self.patch_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        self.patch_rows_container = QWidget()
        # Scope compact HUD controls to the surface list (not other stages).
        self.patch_rows_container.setStyleSheet("""
            QFrame#PatchRow { background: #101C28; border: 1px solid #263B49; border-radius: 6px; }
            QFrame#PatchRow QLabel, QFrame#PatchRow QCheckBox {
                color: #AFC3D0; font-size: 12px; background: transparent; border: none;
            }
            QFrame#PatchRow QPushButton {
                background: transparent; border: none; color: #E5F1F8;
                text-align: left; font-size: 13px; font-weight: 600; padding: 2px 3px;
            }
            QFrame#PatchRow QPushButton:hover { color: #00E5FF; }
            QFrame#PatchRow QComboBox {
                background: #142633; color: #DAEAF2; border: 1px solid #304858;
                border-radius: 4px; padding: 2px 5px; font-size: 13px;
                min-height: 24px; max-height: 24px;
            }
            QFrame#PatchRow QComboBox:disabled {
                color: #91AAB9; background: #14202A;
            }
            QFrame#PatchRow QComboBox { padding-right: 18px; }
            QFrame#PatchRow QComboBox::drop-down { width: 18px; border: none; }
            QFrame#PatchRow QComboBox::down-arrow { width: 0px; height: 0px; }
        """)

        self.patch_rows_layout = QVBoxLayout(
            self.patch_rows_container
        )
        self.patch_rows_layout.setContentsMargins(
            2, 2, 2, 2
        )
        self.patch_rows_layout.setSpacing(4)

        self.patch_scroll.setWidget(
            self.patch_rows_container
        )

        patch_layout.addWidget(
            self.patch_scroll
        )

        # ----------------------------------------------------
        # PATCH ACCORDION
        # Keep the internal ID unchanged because other
        # functions use "patch_inspection".
        # ----------------------------------------------------
        patch_section = self._make_collapsible_section(
            "PAINTING AREAS",
            "patch_inspection",
            patch_content,
        )

        patch_outer_layout.addWidget(
            patch_section
        )

        # Initially hidden until Stage 2.
        self.patch_inspection_panel.hide()

        layout.addWidget(
            self.patch_inspection_panel
        )

        # Stage-specific controls: settings while drawing, recorded paths after generation.
        layout.addWidget(self.spray_settings_section)
        layout.addWidget(self.route_controls_section)

        # ----------------------------------------------------
        # BOTTOM ACTION AREA
        # ----------------------------------------------------
        layout.addStretch()

        self.action_footer = QFrame()
        self.action_footer.setObjectName("RightPanelActionFooter")
        self.action_footer.setStyleSheet("""
            QFrame#RightPanelActionFooter {
                background: #0D1B26;
                border: none;
                border-radius: 7px;
            }
            QFrame#RightPanelActionFooter QLabel {
                color: #8FA8B8;
                font-size: 8pt;
                font-weight: 800;
                border: none;
            }
            /* Preserve the application's original enabled QPushButton appearance.
               Only disabled controls receive a subdued state below. */
            QFrame#RightPanelActionFooter QPushButton:disabled {
                background: #18232C;
                color: #586873;
                border: 1px solid #293943;
            }
        """)
        action_layout = QVBoxLayout(self.action_footer)
        action_layout.setContentsMargins(9, 8, 9, 9)
        action_layout.setSpacing(6)

        self.start_analysis_button = QPushButton(
            "LOAD STL PRODUCT"
        )
        self.start_analysis_button.setObjectName(
            "PrimaryButton"
        )
        # Space normally activates a focused QPushButton. This workflow
        # action must not steal the 3D viewer's Space-bar spray-mode command.
        # Mouse activation remains available.
        self.start_analysis_button.setFocusPolicy(Qt.NoFocus)
        self.start_analysis_button.clicked.connect(
            self._handle_active_stage_action
        )

        action_layout.addWidget(self.start_analysis_button)

        self.import_route_csv_button = QPushButton("IMPORT ROUTE CSV")
        self.import_route_csv_button.setObjectName("SecondaryButton")
        self.import_route_csv_button.setToolTip(
            "Import one or more robot-base CSV routes as new spray groups. "
            "Existing groups are preserved. Finish any pending drawing first."
        )
        self.import_route_csv_button.clicked.connect(
            self._import_interactive_spray_route_csv
        )
        self.import_route_csv_button.hide()
        action_layout.addWidget(self.import_route_csv_button)

        self.standard_waypoints_button = QPushButton("GENERATE STANDARD WAYPOINTS")
        self.standard_waypoints_button.setObjectName("SecondaryButton")
        self.standard_waypoints_button.setToolTip("Generate and screen standard painting waypoints for Robot 1, 2 or 3.")
        self.standard_waypoints_button.clicked.connect(lambda: self._generate_standard_waypoints())
        self.standard_waypoints_button.hide()
        action_layout.addWidget(self.standard_waypoints_button)
        self.atx_button = QPushButton("ANALYSE TRAJECTORY X")
        self.atx_button.setObjectName("SecondaryButton")
        self.atx_button.setToolTip("Robot 1: independent collision-checked sparse nozzle poses over the configured World X range.")
        self.atx_button.clicked.connect(self._choose_atx_method)
        self.atx_button.hide()
        action_layout.addWidget(self.atx_button)
        self.optimize_side_surface_button=QPushButton("OPTIMIZE SIDE SURFACE")
        self.optimize_side_surface_button.setObjectName("SecondaryButton")
        self.optimize_side_surface_button.setToolTip("Connect checked ATX side-surface samples into vertical strokes without rerunning IK.")
        self.optimize_side_surface_button.clicked.connect(self._optimize_side_surface)
        self.optimize_side_surface_button.setEnabled(False)
        self.optimize_side_surface_button.hide()
        action_layout.addWidget(self.optimize_side_surface_button)
        self.side_compensated_preview_button=QPushButton("SHOW COMPENSATED SIDE BASELINE")
        self.side_compensated_preview_button.setObjectName("SecondaryButton")
        self.side_compensated_preview_button.setCheckable(True)
        self.side_compensated_preview_button.setToolTip("Display-only conveyor-compensated side paths. Toggle off to edit product-local waypoints.")
        self.side_compensated_preview_button.toggled.connect(self._toggle_side_compensated_preview)
        self.side_compensated_preview_button.hide()
        action_layout.addWidget(self.side_compensated_preview_button)
        self.side_virtual_preview_button=QPushButton("VIRTUAL SIDE ALIGNMENT (REFERENCE ONLY)")
        self.side_virtual_preview_button.setObjectName("SecondaryButton")
        self.side_virtual_preview_button.setCheckable(True)
        self.side_virtual_preview_button.setChecked(True)
        self.side_virtual_preview_button.toggled.connect(lambda _:self._toggle_side_compensated_preview(self.side_compensated_preview_button.isChecked()))
        self.side_virtual_preview_button.hide()
        action_layout.addWidget(self.side_virtual_preview_button)
        self.merge_at4_button = QPushButton("MERGE AT4 TRAJECTORIES")
        self.merge_at4_button.setObjectName("SecondaryButton")
        self.merge_at4_button.setMinimumHeight(40)
        self.merge_at4_button.setToolTip(
            "Merge multiple compensated AT4 CSV and joint JSON pairs on a shared World X conveyor clock. "
            "No transfer waypoints or robot motion are generated.")
        self.merge_at4_button.clicked.connect(self._merge_at4_trajectories)
        self.merge_at4_button.hide()
        action_layout.addWidget(self.merge_at4_button)
        self.at5_import_button = QPushButton("AT5 — ANALYSE SPRAY-OFF TRANSFERS")
        self.at5_import_button.setObjectName("SecondaryButton")
        self.at5_import_button.setMinimumHeight(40)
        self.at5_import_button.clicked.connect(self._analyse_trajectory_5)
        self.at5_import_button.hide()
        action_layout.addWidget(self.at5_import_button)
        self.atx_load_button=QPushButton("LOAD ATX RESULT (JSON)")
        self.atx_load_button.setObjectName("SecondaryButton")
        self.atx_load_button.setToolTip("Reuse an exported ATX catalogue for the active robot without rerunning IK.")
        self.atx_load_button.clicked.connect(self._load_atx_result)
        self.atx_load_button.hide()
        action_layout.addWidget(self.atx_load_button)
        self.standard_waypoint_report_button = QPushButton("WAYPOINT GENERATION REPORT")
        self.standard_waypoint_report_button.setObjectName("SecondaryButton")
        self.standard_waypoint_report_button.setToolTip("Reopen the latest completed generation results, progress log and X coverage graph.")
        self.standard_waypoint_report_button.clicked.connect(self._open_standard_waypoint_report)
        self.standard_waypoint_report_button.hide()
        action_layout.addWidget(self.standard_waypoint_report_button)
        self.stop_standard_waypoints_button = QPushButton("CANCEL WAYPOINT GENERATION")
        self.stop_standard_waypoints_button.clicked.connect(self._cancel_standard_waypoints)
        self.stop_standard_waypoints_button.hide()
        action_layout.addWidget(self.stop_standard_waypoints_button)

        self.route_generation_progress = QProgressBar()
        self.route_generation_progress.setObjectName("RouteGenerationProgress")
        self.route_generation_progress.setRange(0, 0)
        self.route_generation_progress.setTextVisible(False)
        self.route_generation_progress.setFixedHeight(7)
        self.route_generation_progress.setStyleSheet(
            "QProgressBar { background: #172B38; border: 1px solid #36566A; "
            "border-radius: 3px; } "
            "QProgressBar::chunk { background: #39B8A5; border-radius: 3px; }"
        )
        self.route_generation_progress.hide()
        action_layout.addWidget(self.route_generation_progress)

        self.save_spray_group_button = QPushButton("SAVE GROUP 1")
        self.save_spray_group_button.setObjectName("SecondaryButton")
        self.save_spray_group_button.setToolTip(
            "Commit the clicked surface points as one independent spray group."
        )
        self.save_spray_group_button.clicked.connect(
            self._save_interactive_spray_group
        )
        self.save_spray_group_button.hide()
        action_layout.addWidget(self.save_spray_group_button)

        self.finish_spray_path_button = QPushButton("FINISH SPRAY PATH")
        self.finish_spray_path_button.setObjectName("PrimaryButton")
        self.finish_spray_path_button.setToolTip(
            "Finalize the spray route after loading or analysing ATX."
        )
        self.finish_spray_path_button.clicked.connect(
            self._finish_interactive_spray_path
        )
        self.finish_spray_path_button.hide()
        action_layout.addWidget(self.finish_spray_path_button)

        # Export is also accessible before simulation, even if route
        # readiness prevents entering the next stage.
        self.route_export_csv_button = QPushButton("EXPORT CSV")
        self.route_export_csv_button.setObjectName("SecondaryButton")
        self.route_export_csv_button.setToolTip(
            "Save the current recorded waypoints without requiring trajectory analysis."
        )
        self.route_export_csv_button.clicked.connect(
            lambda: self._export_current_route_csv(
                "Route editor snapshot; motion validation is not guaranteed."))
        self.route_export_csv_button.hide()
        action_layout.addWidget(self.route_export_csv_button)

        self.interactive_paint_color_button = QPushButton("PAINT COLOR")
        self.interactive_paint_color_button.setObjectName("SecondaryButton")
        self.interactive_paint_color_button.setToolTip(
            "Choose the paint color used by the interactive coating-thickness visualization."
        )
        self.interactive_paint_color_button.clicked.connect(
            self._choose_interactive_paint_color
        )
        self.interactive_paint_color_button.hide()
        action_layout.addWidget(self.interactive_paint_color_button)

        self.route_next_button = QPushButton("SPRAY SIMULATION")
        self.route_next_button.setObjectName("PrimaryButton")
        self.route_next_button.clicked.connect(self._on_route_next_clicked)
        self.route_next_button.hide()
        action_layout.addWidget(self.route_next_button)

        self.simulation_loading_progress = QProgressBar()
        self.simulation_loading_progress.setObjectName("RouteGenerationProgress")
        self.simulation_loading_progress.setRange(0, 0)
        self.simulation_loading_progress.setTextVisible(False)
        self.simulation_loading_progress.setFixedHeight(7)
        self.simulation_loading_progress.setStyleSheet(
            "QProgressBar { background: #172B38; border: 1px solid #36566A; "
            "border-radius: 3px; } "
            "QProgressBar::chunk { background: #39B8A5; border-radius: 3px; }"
        )
        self.simulation_loading_progress.hide()
        action_layout.addWidget(self.simulation_loading_progress)

        self.route_edit_button = QPushButton("ADD TO EXISTING ROUTE")
        self.route_edit_button.setObjectName("SecondaryButton")
        self.route_edit_button.setToolTip(
            "Continue from the existing route. The current sprayed/coated state remains visible; add only the missing spray strokes."
        )
        self.route_edit_button.clicked.connect(self._continue_interactive_spray_path)
        self.route_edit_button.hide()
        action_layout.addWidget(self.route_edit_button)

        self.simulation_back_button = QPushButton("BACK TO ROUTE GENERATION")
        self.simulation_back_button.setObjectName("SecondaryButton")
        self.simulation_back_button.clicked.connect(
            lambda: self._select_workflow_stage(STAGE_SPRAY_TRAJECTORY)
        )
        self.simulation_back_button.hide()
        action_layout.addWidget(self.simulation_back_button)

        # ----------------------------------------------------
        # OPERATION PROGRESS
        # This is a separate progress indicator for running
        # operations, not the patch-selection progress bar.
        # ----------------------------------------------------
        self.operation_panel = QFrame()
        self.operation_panel.setObjectName(
            "OperationProgressPanel"
        )

        progress_layout = QVBoxLayout(
            self.operation_panel
        )
        progress_layout.setContentsMargins(
            8, 8, 8, 8
        )
        progress_layout.setSpacing(6)

        self.operation_status_label = QLabel(
            "PREPARING OPERATION..."
        )
        self.operation_status_label.setStyleSheet(
            "color: #00E5FF; font-weight: bold;"
        )

        progress_layout.addWidget(
            self.operation_status_label
        )

        self.operation_progress = QProgressBar()
        self.operation_progress.setRange(0, 0)
        self.operation_progress.setTextVisible(False)
        self.operation_progress.setFixedHeight(9)

        progress_layout.addWidget(
            self.operation_progress
        )

        self.operation_panel.setStyleSheet("""
            QFrame#OperationProgressPanel {
                background-color: #0D1822;
                border: 1px solid #203746;
                border-radius: 5px;
            }
        """)

        self.operation_panel.hide()

        layout.addWidget(
            self.operation_panel
        )

        layout.addWidget(self.action_footer)

        return panel


    # ========================================================
    # STAGE 2 PATCH LIST
    # ========================================================

    def _clear_patch_rows(self):
        self._highlighted_patch_row_id=None
        self._highlighted_patch_row_ids=set()
        self.patch_row_widgets.clear()

        while self.patch_rows_layout.count():
            item = self.patch_rows_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

    def _get_stage1_patch_ids(self):
        if self.current_stage1_result is None:
            return []

        labels = np.asarray(
            self.current_stage1_result.get(
                "patch_labels",
                [],
            )
        )

        if labels.ndim != 1 or labels.size == 0:
            return []

        return sorted(
            int(value)
            for value in np.unique(labels)
            if int(value) >= 0
        )

    
    
    def _initialize_patch_inspection(self, preserve=False):
        """
        Assign every Stage 1 surface patch to exactly one initial
        Stage 2 decision.

        PLANAR / CURVED -> Paint (included, inspection complete)
        UNCERTAIN / INVALID / unknown -> Requires Inspection

        No patch is silently omitted. Stage 1 patch IDs must cover
        every mesh triangle and match the Stage 1 patch report.
        """

        if self.current_stage1_result is None:
            raise RuntimeError(
                "Stage 1 results are required to initialize patch decisions."
            )

        labels = np.asarray(
            self.current_stage1_result.get("patch_labels", [])
        )

        if (
            labels.ndim != 1
            or labels.size == 0
            or len(labels) != len(self.current_mesh.faces)
        ):
            raise ValueError(
                "Stage 1 patch labels do not cover the complete mesh."
            )

        if np.any(labels < 0):
            raise ValueError(
                "Some mesh triangles have no Surface Patch ID. "
                "Complete surface coverage cannot be guaranteed."
            )

        report_patches = (
            self.current_stage1_result.get("report", {})
            .get("surface_segmentation", {})
            .get("patches", [])
        )

        geometry_by_id = {
            int(patch["patch_id"]): str(
                patch.get("classification", "unknown")
            ).strip().lower()
            for patch in report_patches
        }

        mesh_patch_ids = {
            int(value) for value in np.unique(labels)
        }

        if not geometry_by_id or mesh_patch_ids != set(geometry_by_id):
            raise ValueError(
                "Stage 1 patch report and mesh patch labels do not match. "
                "Every product surface must belong to a reported patch."
            )

        previous = self.patch_inspection if preserve else {}
        self.patch_inspection = {}

        for patch_id in sorted(mesh_patch_ids):
            geometry_class = geometry_by_id[patch_id]
            if patch_id in previous:
                self.patch_inspection[patch_id] = dict(previous[patch_id])
                continue

            if geometry_class in ("planar", "curved"):
                self.patch_inspection[patch_id] = {
                    "inspected": True,
                    "decision": DECISION_PAINT,
                }
            else:
                self.patch_inspection[patch_id] = {
                    "inspected": False,
                    "decision": DECISION_REQUIRES_INSPECTION,
                }

        self.selected_patch_id = None

        self._build_patch_rows()
        self._refresh_patch_progress()



    
    def _build_patch_rows(self):
        """
        Build the Stage 2 patch inspection list.

        Widget values are initialized from patch_inspection.
        """

        self._clear_patch_rows()

        if not self.patch_inspection:
            self.patch_inspection_panel.hide()
            return

        self.patch_inspection_panel.show()

        from core.painting_geometry import TYPES
        catalogue=self._effective_geometry_groups()
        by_id={int(p["patch_id"]):p for p in catalogue.get("patches",[])}
        group_choices=_surface_group_choices(catalogue)
        for patch_id in sorted(self.patch_inspection,
                               key=lambda pid:(by_id.get(pid,{}).get("group_id",2147483647),pid)):

            state = self.patch_inspection[patch_id]

            row = SurfaceSelectionRow(patch_id)
            row.setObjectName("PatchRow")
            row.surfaceFocused.connect(self._select_patch_in_viewer)
            row.groupFocused.connect(self._on_viewer_surface_reclicked)
            row.surfaceShiftFocused.connect(self._toggle_selected_surface)

            outer=QVBoxLayout(row)
            outer.setContentsMargins(8,6,8,6)
            outer.setSpacing(5)
            row_layout = QHBoxLayout()
            row_layout.setSpacing(4)
            outer.addLayout(row_layout)

            # Patch selection button
            select_button = QPushButton(f"Surface {patch_id}")
            select_button.setMinimumWidth(0)
            select_button.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
            select_button.setFixedHeight(25)
            select_button.setToolTip(
                f"Select Surface {patch_id} in the 3D viewer"
            )
            suggested=by_id.get(patch_id)
            if suggested:
                label,color=TYPES.get(suggested["type"],TYPES["review"])
                select_button.setToolTip(f"{label} — {suggested['reason']} | Surface {patch_id}")
                # Always show the recognized type, even when its method needs review.
                marker=QLabel(f"●  {label}")
                marker.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 600;")
                marker.setToolTip(suggested["reason"])
            else:
                marker=QLabel("●  Unclassified surface")
                marker.setStyleSheet("color: #AFC3D0; font-size: 13px;")
            outer.addWidget(marker)
            owner_badge=QLabel("Unassigned")
            owner_badge.hide()
            outer.addWidget(owner_badge)

            select_button.clicked.connect(
                lambda checked=False, pid=patch_id:
                self._select_patch_in_viewer(pid)
            )

            # Inspected checkbox
            inspected_checkbox = SurfaceReviewCheckBox()
            inspected_checkbox.setChecked(
                bool(state.get("inspected", True))
            )

            # Decision dropdown
            decision_selector = SurfaceListComboBox()
            decision_selector.setAccessibleName("Paintable")

            decision_selector.addItem("Paint", DECISION_PAINT)
            decision_selector.addItem("No Paint", DECISION_NO_PAINT)
            decision_selector.addItem(
                "Review required",
                DECISION_REQUIRES_INSPECTION
            )

            decision_selector.setMinimumWidth(0)
            decision_selector.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
            decision_selector.setFixedHeight(30)
            decision_selector.setToolTip(
                "Manual painting decision for this Patch."
            )

            current_decision = state.get(
                "decision",
                DECISION_PAINT
            )

            decision_index = decision_selector.findData(
                current_decision
            )

            if decision_index < 0:
                decision_index = decision_selector.findData(
                    DECISION_PAINT
                )

            decision_selector.setCurrentIndex(decision_index)

            # Connect signals after initializing widget values.
            inspected_checkbox.toggled.connect(
                lambda checked, pid=patch_id:
                self._on_patch_inspected_changed(pid, checked)
            )

            decision_selector.currentIndexChanged.connect(
                lambda index, pid=patch_id, combo=decision_selector:
                self._on_patch_decision_changed(
                    pid,
                    combo.currentData()
                )
            )

            row_layout.addWidget(inspected_checkbox)
            row_layout.addWidget(select_button,1)

            group_editor=method_editor=None
            edit_row=QGridLayout()
            edit_row.setContentsMargins(0,0,0,0)
            edit_row.setHorizontalSpacing(6)
            edit_row.setVerticalSpacing(3)
            if suggested:
                from core.standard_spray_patterns import METHOD_LABELS
                group_label=QLabel("Group")
                group_label.setToolTip("Painting Group ID")
                row_layout.addWidget(group_label)
                group_editor=SurfaceListComboBox()
                group_editor.setAccessibleName("Painting Group ID")
                _fill_surface_group_selector(group_editor,group_choices,suggested["group_id"])
                group_editor.setToolTip("Select an existing or new Group ID; matching IDs collect surfaces in the same ATX group.")
                group_editor.setFixedWidth(94)
                group_editor.setFixedHeight(30)
                row_layout.addWidget(group_editor)
                method_editor=SurfaceListComboBox()
                method_editor.setAccessibleName("Surface type and painting method")
                if suggested["type"]=="invalid":
                    method_editor.addItem("Invalid geometry",None)
                else:
                    for method,label in METHOD_LABELS.items():
                        method_editor.addItem(label,method)
                    method_editor.setCurrentIndex(max(0,method_editor.findData(suggested.get("recommended_method") or "auto")))
                method_editor.setToolTip("Painting surface type / method; existing CAD and ATX checks still apply.")
                method_editor.setMinimumWidth(0)
                method_editor.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
                method_editor.setFixedHeight(30)
                attached=suggested.get("attached_to") is not None
                method_editor.setEnabled(suggested["type"]!="invalid" and not attached)
                group_editor.setEnabled(not attached)
                if attached:
                    group_editor.setToolTip(suggested["reason"])
                    method_editor.clear()
                    method_editor.addItem("Small hole · linked",None)
                    method_editor.setToolTip(suggested["reason"])
                edit_row.addWidget(QLabel("Method"),0,0)
                edit_row.addWidget(method_editor,1,0)
                edit_row.setColumnStretch(0,5)
                edit_row.setColumnStretch(1,4)
                group_editor.currentIndexChanged.connect(lambda index,pid=patch_id,combo=group_editor:
                    self._edit_geometry_group(pid,group_id=combo.currentData()) if index>=0 else None)
                method_editor.currentIndexChanged.connect(lambda _,pid=patch_id,combo=method_editor:
                    self._edit_geometry_group(pid,method=combo.currentData()))
            decision_column=1 if suggested else 0
            edit_row.addWidget(QLabel("Paintable"),0,decision_column)
            edit_row.addWidget(decision_selector,1,decision_column)
            outer.addLayout(edit_row)

            row.watch_controls()
            self.patch_rows_layout.addWidget(row)

            self.patch_row_widgets[patch_id] = {
                "row": row,
                "select_button": select_button,
                "checkbox": inspected_checkbox,
                "decision": decision_selector,
                "group":group_editor,
                "method":method_editor,
                "type_marker":marker,
                "owner":owner_badge,
            }

        self.patch_rows_layout.addStretch()


    def _effective_geometry_groups(self, world_vertical=None):
        from core.painting_geometry import effective_painting_catalogue
        report=(self.current_stage1_result or {}).get("report",{})
        return effective_painting_catalogue(report.get("painting_geometry",{}),world_vertical,
                                            report.get("painting_group_overrides",{}),
                                            sprayer_diameter_mm=float(self.sprayer_profile.get("gun_body_diameter_mm",45.)))

    def _persist_geometry_group_edits(self, changes, *, refresh_view=False):
        if not changes or not self.current_stage1_result:
            return
        report=self.current_stage1_result["report"]
        overrides=report.setdefault("painting_group_overrides",{})
        for pid,edit in changes.items():
            overrides.setdefault(str(pid),{}).update(edit)
        try:
            self.result_manager.save_json(self.current_stl_path,1,"geometry_analysis.json",report)
        except Exception as exc:
            self.status_bar.showMessage(f"WARNING: GROUP EDIT SAVE FAILED: {exc}")
        if refresh_view:
            self.viewer.update_painting_catalogue(self._effective_geometry_groups())

    def _edit_geometry_group(self, patch_id, **edit):
        if self._operation_running or self.active_stage!=STAGE_SURFACE_IDENTIFICATION:
            return
        self._persist_geometry_group_edits({patch_id:edit},refresh_view="method" in edit)
        catalogue=self._effective_geometry_groups()
        if any(r.get("attached_to")==patch_id for r in catalogue["patches"]):
            QTimer.singleShot(0,self._refresh_surface_catalogue_rows)
            if self.current_stage2_result is None:
                self._show_analysis_summary({**self.current_stage1_result["report"],"painting_geometry":catalogue})
            return
        if "group_id" in edit:
            ids=sorted(catalogue["patches"],key=lambda r:(r["group_id"],r["patch_id"]))
            rank=next(i for i,r in enumerate(ids) if r["patch_id"]==patch_id)
            row=self.patch_row_widgets[patch_id]["row"]
            self.patch_rows_layout.removeWidget(row)
            self.patch_rows_layout.insertWidget(rank,row)
            # Existing groups and the next new ID must be consistent across all rows.
            choices=_surface_group_choices(catalogue)
            for record in catalogue["patches"]:
                widgets=self.patch_row_widgets.get(record["patch_id"])
                if widgets and widgets["group"] is not None:
                    _fill_surface_group_selector(widgets["group"],choices,record["group_id"])
        if "method" in edit:
            from core.painting_geometry import TYPES
            record=next(r for r in catalogue["patches"] if r["patch_id"]==patch_id)
            label,color=TYPES[record["type"]]
            marker=self.patch_row_widgets[patch_id]["type_marker"]
            marker.setText(f"●  {label}")
            marker.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 600;")
            marker.setToolTip(record["reason"])
            self.patch_row_widgets[patch_id]["select_button"].setToolTip(f"{label} | Surface {patch_id}")
        if self.current_stage2_result is None:
            self._show_analysis_summary({**self.current_stage1_result["report"],"painting_geometry":catalogue})

    def _refresh_surface_catalogue_rows(self):
        if self.active_stage!=STAGE_SURFACE_IDENTIFICATION or not self.current_stage1_result:
            return
        focused=getattr(self,"_highlighted_patch_row_id",None)
        group_focused=len(getattr(self,"_highlighted_patch_row_ids",()))>1
        self._build_patch_rows()
        catalogue=self._effective_geometry_groups()
        self.viewer.update_painting_catalogue(catalogue)
        if self.current_stage2_result is not None:
            self._refresh_patch_progress()
        if self.current_stage2_result is None:
            self._show_analysis_summary({**self.current_stage1_result["report"],"painting_geometry":catalogue})
        if focused is not None:
            if group_focused:self._on_viewer_surface_reclicked(focused)
            else:self._highlight_patch_row(focused,scroll=False)

    def _highlight_patch_row(self, patch_id, scroll=True):
        """Highlight a single surface, clearing any previous group selection."""
        self._highlight_patch_rows((int(patch_id),),int(patch_id),scroll)

    def _highlight_patch_rows(self, patch_ids, primary=None, scroll=True):
        """Synchronize all selected surface rows with the current viewer focus."""
        selected_ids={int(pid) for pid in patch_ids if int(pid) in self.patch_row_widgets}
        previous=getattr(self,"_highlighted_patch_row_ids",set())
        # Re-polish only rows whose selection state actually changed.
        for current_id in previous.symmetric_difference(selected_ids):
            row_widgets=self.patch_row_widgets.get(current_id)
            if row_widgets is None:
                continue
            selected = current_id in selected_ids
            row = row_widgets["row"]
            row.setStyleSheet(
                "QFrame#PatchRow {"
                " background-color: #153343;"
                " border: 1px solid #00D9F2;"
                " border-radius: 5px;"
                "}"
                if selected
                else ""
            )
            row_widgets["select_button"].setStyleSheet(
                "background: transparent; color: #65E8FF; font-weight: bold; border: none;"
                if selected
                else ""
            )

        self._highlighted_patch_row_ids=selected_ids
        self._highlighted_patch_row_id=primary if primary in selected_ids else None
        self._refresh_area_buttons()
        if scroll and primary in selected_ids:
            self._expand_patch_inspection_section()
            self.patch_inspection_panel.show()
            self.patch_scroll.ensureWidgetVisible(
                self.patch_row_widgets[primary]["row"],
                0,
                24,
            )

    def _show_full_product_view(self):
        """
        Clear the active surface highlight; keep all surface decisions.

        Patch inspection decisions and Inspected checkboxes are preserved.
        The operator can select another Patch at any time to resume
        individual-surface inspection.
        """
        if (
            self.viewer.display_mode != "patches"
            or self.viewer.patch_labels is None
        ):
            return

        try:
            self.viewer.set_selected_patch(None)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Full Product View",
                "The complete product view could not be restored.\n\n"
                f"{exc}",
            )
            return

        self.selected_patch_id = None

        self._highlight_patch_rows((),scroll=False)

        self.status_bar.showMessage(
            "FULL PRODUCT VIEW  |  ALL SURFACES VISIBLE"
        )

    def _on_viewer_patch_selected(self, patch_id):
        """Synchronize a 3D surface click with the right-side Patch list."""
        if int(patch_id) not in self.patch_inspection:
            return

        self.selected_patch_id = int(patch_id)
        self._highlight_patch_row(self.selected_patch_id, scroll=True)
        self.status_bar.showMessage(
            f"SELECTED SURFACE {self.selected_patch_id}  |  "
            "3D SURFACE AND PATCH LIST SYNCHRONIZED"
        )

    def _on_viewer_surface_reclicked(self,patch_id):
        """Double-click highlights the complete current Group ID in CAD and list."""
        if self._operation_running or self.active_stage!=STAGE_SURFACE_IDENTIFICATION:
            return
        patch_id=int(patch_id)
        if patch_id not in self.patch_inspection:
            return
        records=self._effective_geometry_groups()["patches"]
        record=next((r for r in records if r["patch_id"]==patch_id),None)
        if record is None:
            self._select_patch_in_viewer(patch_id)
            return
        group_id=record["group_id"]
        members=tuple(sorted(r["patch_id"] for r in records
                             if r["group_id"]==group_id and r["patch_id"] in self.patch_inspection))
        self.viewer.set_selected_surface_group(members,patch_id)
        self.selected_patch_id=patch_id
        self._highlight_patch_rows(members,patch_id,scroll=True)
        self.status_bar.showMessage(f"SELECTED GROUP {group_id}  |  {len(members)} SURFACES")

    def _sync_surface_selection_colors(self):
        excluded={pid for pid,state in self.patch_inspection.items()
                  if state.get("inspected") and state.get("decision")==DECISION_NO_PAINT}
        self.viewer.set_surface_exclusions(excluded)

    def _select_patch_in_viewer(self, patch_id):
        if patch_id not in self.patch_inspection:
            return

        self.selected_patch_id = int(patch_id)

        try:
            self.viewer.select_surface_patch(
                self.selected_patch_id
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Surface Selection",
                "The 3D viewer could not select this Surface.\n\n"
                f"{exc}",
            )
            return

        self._highlight_patch_row(self.selected_patch_id, scroll=False)

        self.status_bar.showMessage(
            f"SELECTED SURFACE {patch_id}  |  "
            "INSPECT THE HIGHLIGHTED SURFACE"
        )

    def _on_patch_inspected_changed(self, patch_id, checked):
        if patch_id not in self.patch_inspection:
            return

        self.patch_inspection[patch_id]["inspected"] = bool(
            checked
        )

        self._on_patch_inspection_updated()

    def _on_patch_decision_changed(self, patch_id, decision):
        if patch_id not in self.patch_inspection:
            return

        if decision not in DECISION_TO_FACE_STATUS:
            return

        state = self.patch_inspection[patch_id]

        state["decision"] = decision

        # Paint or No Paint automatically completes inspection.
        if decision in (
            DECISION_PAINT,
            DECISION_NO_PAINT,
        ):
            state["inspected"] = True
        else:
            state["inspected"] = False

        # Update the checkbox without triggering another callback.
        widgets = self.patch_row_widgets.get(patch_id)

        if widgets is not None:
            checkbox = widgets["checkbox"]

            checkbox.blockSignals(True)
            checkbox.setChecked(state["inspected"])
            checkbox.blockSignals(False)

        self._on_patch_inspection_updated()

    def _on_patch_inspection_updated(self):
        """
        Handle changes to patch inspection checkboxes
        and painting decisions.
        """

        try:
            self._apply_manual_patch_decisions()

        except Exception as exc:
            traceback.print_exc()

            QMessageBox.critical(
                self,
                "Patch Decision Error",
                str(exc),
            )

            return

        self._sync_surface_selection_colors()
        if self.current_stage2_result is not None:
            eligible=self._eligible_painting_areas()
            updated={p:r for p,r in self.painting_area_assignments.items() if p in eligible}
            if updated!=self.painting_area_assignments:
                self.painting_area_assignments=updated
                self._atx_handoff=None
                self._save_painting_areas()
        self._refresh_patch_progress()
        if self.current_stage2_result is None:
            # Selection before Stage 2 does not bypass its classification.
            return

        self._persist_patch_inspection()
        self.stage_completed[STAGE_SURFACE_IDENTIFICATION]=False

        self._refresh_workflow_ui()

        if self._painting_area_ready():
            self.status_bar.showMessage(
                "SELECTED PAINTING AREAS READY  |  SPRAY TRAJECTORY AVAILABLE"
            )
        else:
            self.status_bar.showMessage(
                "PAINTING AREA ASSIGNMENT INCOMPLETE"
            )

        if self.active_stage == STAGE_SURFACE_IDENTIFICATION:
            self._show_surface_identification_summary()

    def _all_patches_inspected(self):
        if not self.patch_inspection:
            return False

        return all(
            item["inspected"]
            for item in self.patch_inspection.values()
        )

    def _eligible_painting_areas(self):
        if self.current_stage2_result is None:
            return set()
        labels=np.asarray(self.current_stage1_result["patch_labels"],int)
        allowed=np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE
        return {int(p) for p in np.unique(labels[allowed])
                if self.patch_inspection.get(int(p),{}).get("inspected")
                and self.patch_inspection[int(p)]["decision"]==DECISION_PAINT}

    def _painting_area_ready(self):
        from core.painting_geometry import painting_area_counts
        eligible=self._eligible_painting_areas()
        return painting_area_counts(eligible,self.painting_area_assignments)["assigned"]>0

    def _painting_area_complete(self):
        from core.painting_geometry import painting_area_counts
        eligible=self._eligible_painting_areas()
        return bool(eligible) and self._all_patches_inspected() and painting_area_counts(eligible,self.painting_area_assignments)["unassigned"]==0

    def _sync_painting_area_completion(self):
        # Partial assignments are ready for planning, but not completed until
        # the operator advances (or all eligible surfaces have been assigned).
        self.stage_completed[STAGE_SURFACE_IDENTIFICATION] = (
            self._painting_area_ready() and (
                self.stage_completed.get(STAGE_SURFACE_IDENTIFICATION,False)
                or self._painting_area_complete()
            )
        )

    def _robot_paintable_mask(self, labels, allowed):
        from core.painting_geometry import robot_painting_mask
        eligible=self._eligible_painting_areas()
        owners={p:r for p,r in self.painting_area_assignments.items() if p in eligible}
        return robot_painting_mask(labels,allowed,owners,self.selected_robot)

    def _toggle_selected_surface(self, patch_id):
        if self._operation_running or self.active_stage!=STAGE_SURFACE_IDENTIFICATION:
            return
        if patch_id not in self.patch_inspection:
            return
        selected=set(getattr(self,"_highlighted_patch_row_ids",set()))
        selected.symmetric_difference_update({patch_id})
        if not selected:
            self._show_full_product_view()
            return
        primary=patch_id if patch_id in selected else min(selected)
        self.viewer.set_selected_surface_group(selected,primary)
        self.selected_patch_id=primary
        self._highlight_patch_rows(selected,primary)
        self.status_bar.showMessage(f"{len(selected)} SURFACES SELECTED · CHOOSE A ROBOT")

    def _painting_area_editable(self):
        return not (self._operation_running or self.interactive_spray_path is not None
                    or getattr(self.viewer,"_interactive_spray_records",[])
                    or getattr(self.viewer,"_interactive_pending_spray_strokes",[])
                    or getattr(self.viewer,"_interactive_spray_stroke_input_poses",[]))

    def _assign_selected_painting_area(self, robot):
        if self.current_stage2_result is None or self.active_stage!=STAGE_SURFACE_IDENTIFICATION:
            return
        if not self._painting_area_editable():
            QMessageBox.warning(self,"Assign Painting Area","Clear the current spray route before changing its robot assignments.")
            return
        from core.painting_geometry import assign_robot_area
        selected=set(getattr(self,"_highlighted_patch_row_ids",set()))
        updated,changed=assign_robot_area(self.painting_area_assignments,selected,
            self._eligible_painting_areas(),self._effective_geometry_groups(),robot)
        if not changed:
            self.status_bar.showMessage("Select reviewed paintable surfaces first.",8000)
            return
        if updated==self.painting_area_assignments:
            self.status_bar.showMessage("The selected surfaces already have this assignment.",8000)
            return
        self.painting_area_assignments=updated
        self.stage_completed[STAGE_SURFACE_IDENTIFICATION]=False
        self._atx_handoff=None
        self._side_optimization_handoff=None
        self._manual_atx_mesh=None
        self._save_painting_areas()
        self._refresh_patch_progress()
        self._refresh_workflow_ui()
        self._show_surface_identification_summary()
        action=f"ADDED TO {robot.upper()}" if robot else "ALL ROBOT ASSIGNMENTS CLEARED"
        self.status_bar.showMessage(f"{len(changed)} SURFACES · {action}",8000)

    def _complete_unassigned_painting_areas(self):
        """Fill only approved unassigned areas when the operator advances."""
        from core.painting_geometry import complete_nearest_painting_areas
        updated, changed = complete_nearest_painting_areas(
            self.current_mesh.vertices, self.current_mesh.faces,
            self.current_stage1_result["patch_labels"], self._eligible_painting_areas(),
            self.painting_area_assignments, self._effective_geometry_groups())
        if changed:
            self.painting_area_assignments = updated
            self._atx_handoff = None
            self._side_optimization_handoff = None
            self._manual_atx_mesh = None
            self._save_painting_areas()
            self._refresh_patch_progress()
            self.status_bar.showMessage(f"{len(changed)} remaining surfaces assigned by CAD proximity",10000)
        return changed

    def _painting_area_storage(self):
        from core.painting_geometry import painting_area_fingerprint
        path=Path(self.result_manager.result_path(self.current_stl_path,stage_number=2,
                                                  filename="painting_area_assignments.json"))
        fingerprint=painting_area_fingerprint(self.current_mesh.vertices,self.current_mesh.faces,
                                               self.current_stage1_result["patch_labels"],self.coordinate_unit)
        return path,fingerprint

    def _save_painting_areas(self):
        try:
            path,fingerprint=self._painting_area_storage()
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"schema_version":2,"mesh_sha256":fingerprint,
                "assignments":self.painting_area_assignments},indent=2),encoding="utf-8")
            temporary.replace(path)
        except Exception as exc:
            self.status_bar.showMessage(f"PAINTING AREA SAVE FAILED: {exc}",15000)

    def _restore_painting_areas(self):
        try:
            path,fingerprint=self._painting_area_storage()
            if path.exists():
                data=json.loads(path.read_text(encoding="utf-8"))
                if data.get("mesh_sha256")==fingerprint:
                    from core.painting_geometry import assigned_robots
                    self.painting_area_assignments={int(p):assigned_robots(r) for p,r in data["assignments"].items()
                        if int(p) in self.patch_inspection and assigned_robots(r)}
        except Exception as exc:
            self.status_bar.showMessage(f"PAINTING AREA RESTORE FAILED: {exc}",15000)

    def _refresh_area_display(self):
        from core.painting_geometry import assigned_robots, robot_area_color, painting_area_counts
        active=self.current_stage2_result is not None
        self.robot_area_controls.setVisible(active and self.active_stage==STAGE_SURFACE_IDENTIFICATION)
        eligible=self._eligible_painting_areas()
        owners=self.painting_area_assignments
        for pid,widgets in self.patch_row_widgets.items():
            robots=assigned_robots(owners.get(pid)) if active and pid in eligible else ()
            badge=widgets["owner"]
            badge.setVisible(active)
            badge.setText(" + ".join(r.upper() for r in robots) if robots else ("Unassigned" if pid in eligible else "Not assigned"))
            badge.setStyleSheet("font-weight: 600; color: "+(robot_area_color(robots) if robots else "#AFC3D0"))
        if active:
            self.viewer.set_surface_robot_assignments({p:r for p,r in owners.items() if p in eligible})
        counts=painting_area_counts(eligible,owners)
        per=counts["per_robot"]
        self.robot_area_counts.setText(
            f"R1 {per['robot1']}   ·   R2 {per['robot2']}   ·   R3 {per['robot3']}\n"
            f"Assigned {counts['assigned']}/{len(eligible)}   ·   Shared {counts['overlap']}   ·   Unassigned {counts['unassigned']}")
        self._refresh_area_buttons()

    def _refresh_area_buttons(self):
        if not hasattr(self,"robot_area_buttons"):
            return
        enabled=(self.active_stage==STAGE_SURFACE_IDENTIFICATION and self.current_stage2_result is not None
                 and self._painting_area_editable() and bool(getattr(self,"_highlighted_patch_row_ids",set())))
        self.robot_area_controls.setVisible(self.current_stage2_result is not None and self.active_stage==STAGE_SURFACE_IDENTIFICATION)
        for button in self.robot_area_buttons:
            button.setEnabled(enabled)

    def _refresh_patch_progress(self):
        eligible=self._eligible_painting_areas()
        from core.painting_geometry import painting_area_counts
        selected=painting_area_counts(eligible,self.painting_area_assignments)["assigned"]
        percentage=round(100*selected/len(eligible)) if eligible else 0
        pending=sum(not r.get("inspected") for r in self.patch_inspection.values())
        self.patch_progress_label.setText(f"PAINTING AREAS ASSIGNED: {selected} / {len(eligible)} · {pending} to review")
        self.patch_progress_bar.setValue(percentage)
        self._sync_painting_area_completion()
        self._refresh_area_display()
        self._refresh_stage2_action_visibility()
        self._refresh_area_buttons()

    # ========================================================
    # STAGE 2 MANUAL DECISION APPLICATION
    # ========================================================

    def _apply_manual_patch_decisions(self):
        """
        Rebuild the final Stage 2 face labels from the immutable
        automatic Stage 2 baseline plus currently inspected
        manual patch decisions.

        IMPORTANT:
        Never modify the automatic baseline in-place.

        This gives us reversible behavior:

            automatic
                ↓
            inspected + Paint
                ↓
            uncheck Inspected
                ↓
            automatic again
        """

        if self.current_stage2_result is None:
            return

        if self.current_stage1_result is None:
            return

        automatic_labels = (
            self._stage2_automatic_face_status_labels
        )

        if automatic_labels is None:
            # Defensive fallback for older/reloaded state.
            automatic_labels = np.asarray(
                self.current_stage2_result.get(
                    "face_status_labels",
                    [],
                )
            ).copy()

            self._stage2_automatic_face_status_labels = (
                automatic_labels.copy()
            )

        source_labels = np.asarray(
            self.current_stage1_result["patch_labels"]
        )

        automatic_labels = np.asarray(
            automatic_labels
        )

        if (
            source_labels.ndim != 1
            or automatic_labels.ndim != 1
            or len(source_labels) != len(automatic_labels)
        ):
            raise ValueError(
                "Stage 1 Patch Labels and automatic Stage 2 "
                "Face Labels have incompatible dimensions."
            )

        # Start every time from the untouched automatic result.
        face_labels = automatic_labels.copy()

        # Validate only triangles already marked INVALID. The previous
        # implementation materialized full-mesh area and normal arrays
        # inside every patch iteration, repeating large allocations and
        # caching data that this decision step does not otherwise need.
        invalid_indices = np.flatnonzero(
            automatic_labels == FACE_INVALID
        )
        genuinely_invalid = np.zeros(
            len(automatic_labels), dtype=bool
        )
        if invalid_indices.size:
            invalid_faces = np.asarray(
                self.current_mesh.faces[invalid_indices]
            )
            vertices = np.asarray(self.current_mesh.vertices)
            triangles = vertices[invalid_faces]
            finite_triangles = np.all(
                np.isfinite(triangles), axis=(1, 2)
            )
            cross_products = np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            )
            twice_areas = np.linalg.norm(cross_products, axis=1)
            valid_invalid_triangles = (
                finite_triangles
                & np.isfinite(twice_areas)
                & (twice_areas > 0.0)
            )
            genuinely_invalid[invalid_indices[~valid_invalid_triangles]] = True

        for patch_id, state in self.patch_inspection.items():

            decision = state.get("decision")

            if decision not in DECISION_TO_FACE_STATUS:
                continue

            mask = source_labels == int(patch_id)

            if not np.any(mask):
                continue

            # Keep every uncertain / invalid patch explicitly in
            # the REVIEW REQUIRED surface category until an operator
            # resolves it. This also maps Stage 2's provisional
            # INVALID patch result into the review bucket; it does
            # not make that surface paintable.
            if decision == DECISION_REQUIRES_INSPECTION:
                face_labels[mask] = FACE_REQUIRES_INSPECTION
                continue

            # An unchecked patch has not been manually reviewed.
            if not bool(state.get("inspected", False)):
                continue

            manual_status = DECISION_TO_FACE_STATUS[decision]

            # An operator may approve a valid triangle whose automatic
            # surface fit failed. Truly degenerate/non-finite triangles
            # remain INVALID and cannot become spray targets.
            apply_mask = mask & ~genuinely_invalid
            face_labels[apply_mask] = manual_status

        self.current_stage2_result[
            "face_status_labels"
        ] = face_labels

        report = self.current_stage2_result.setdefault(
            "report",
            {},
        )

        report["manual_patch_inspection"] = {
            str(patch_id): {
                "inspected": bool(state["inspected"]),
                "decision": state["decision"],
            }
            for patch_id, state in self.patch_inspection.items()
        }

        report["manual_inspection_complete"] = (
            self._all_patches_inspected()
        )

        self._update_stage2_manual_summary()

    def _update_stage2_manual_summary(self):
        if self.current_stage2_result is None:
            return

        labels = np.asarray(
            self.current_stage2_result["face_status_labels"]
        )

        report = self.current_stage2_result.setdefault(
            "report",
            {},
        )

        summary = report.setdefault("summary", {})

        paint_faces = int(
            np.count_nonzero(
                labels == FACE_PAINTABLE_CANDIDATE
            )
        )

        excluded_faces = int(
            np.count_nonzero(
                labels == FACE_EXCLUDED
            )
        )

        inspection_faces = int(
            np.count_nonzero(
                labels == FACE_REQUIRES_INSPECTION
            )
        )

        invalid_faces = int(
            np.count_nonzero(
                labels == FACE_INVALID
            )
        )

        summary["manual_paint_faces"] = paint_faces
        summary["manual_no_paint_faces"] = excluded_faces
        summary["manual_requires_inspection_faces"] = (
            inspection_faces
        )
        summary["invalid_faces"] = invalid_faces

        # ----------------------------------------------------
        # IMPORTANT:
        # Patch decision counts represent completed human
        # decisions only.
        #
        # Uninspected patches retain the default decision value
        # "requires_inspection", but they are NOT counted as a
        # completed manual decision.
        # ----------------------------------------------------

        summary["manual_paint_patches"] = sum(
            1
            for state in self.patch_inspection.values()
            if state["inspected"]
            and state["decision"] == DECISION_PAINT
        )

        summary["manual_no_paint_patches"] = sum(
            1
            for state in self.patch_inspection.values()
            if state["inspected"]
            and state["decision"] == DECISION_NO_PAINT
        )

        summary["manual_requires_inspection_patches"] = sum(
            1
            for state in self.patch_inspection.values()
            if state["inspected"]
            and state["decision"]
            == DECISION_REQUIRES_INSPECTION
        )

        summary["manual_uninspected_patches"] = sum(
            1
            for state in self.patch_inspection.values()
            if not state["inspected"]
        )

        summary["manual_inspected_patch_count"] = sum(
            1
            for state in self.patch_inspection.values()
            if state["inspected"]
        )

        summary["manual_total_patch_count"] = len(
            self.patch_inspection
        )

        summary["manual_inspection_complete"] = (
            self._all_patches_inspected()
        )

        # Calculate the actual paintable area from source mesh
        # faces using the source coordinate unit.
        if (
            self.current_mesh is not None
            and self._source_unit_ready()
        ):
            face_areas = np.asarray(
                self.current_mesh.area_faces,
                dtype=float,
            )

            if len(face_areas) == len(labels):
                area_factor = (
                    MM_PER_UNIT[self.coordinate_unit] ** 2
                )

                candidate_area_mm2 = float(
                    np.sum(
                        face_areas[
                            labels == FACE_PAINTABLE_CANDIDATE
                        ]
                    ) * area_factor
                )

                summary["total_candidate_area_mm2"] = (
                    candidate_area_mm2
                )

    def _persist_patch_inspection(self):
        if (
            self.current_stage2_result is None
            or self.current_stl_path is None
        ):
            return

        try:
            output_path = self.result_manager.result_path(
                self.current_stl_path,
                stage_number=2,
                filename="surface_patch_inspection.json",
            )

            output_path = Path(output_path)
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            payload = {
                "source_file": str(self.current_stl_path),
                "coordinate_unit": self.coordinate_unit,
                "patch_count": len(self.patch_inspection),
                "inspected_count": sum(
                    1
                    for item in self.patch_inspection.values()
                    if item["inspected"]
                ),
                "all_inspected": self._all_patches_inspected(),
                "patches": {
                    str(patch_id): {
                        "inspected": bool(state["inspected"]),
                        "decision": state["decision"],
                    }
                    for patch_id, state in self.patch_inspection.items()
                },
                "face_status_values": {
                    "excluded": FACE_EXCLUDED,
                    "paintable_candidate": FACE_PAINTABLE_CANDIDATE,
                    "requires_inspection": FACE_REQUIRES_INSPECTION,
                    "invalid": FACE_INVALID,
                },
            }

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    payload,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            self.patch_inspection_path = str(output_path)

            self.current_stage2_result[
                "manual_inspection_json_path"
            ] = str(output_path)

        except Exception as exc:
            traceback.print_exc()
            self.status_bar.showMessage(
                f"WARNING: PATCH INSPECTION SAVE FAILED: {exc}"
            )

    # ========================================================
    # UNIT STATE
    # ========================================================

    def _source_unit_ready(self):
        return (
            self.current_mesh is not None
            and self.coordinate_unit in MM_PER_UNIT
        )

    def _set_coordinate_unit_controls(self):
        has_product = self.current_mesh is not None
        unit_known = self._source_unit_ready()

        self.coordinate_unit_selector.setEnabled(
            has_product
            and not self._operation_running
            and self.source_unit_from_stl == "unknown"
        )

        self.unit_selector.setEnabled(
            has_product
            and unit_known
            and not self._operation_running
        )

    def _reset_downstream_results(self):
        self._manual_atx_mesh=None
        self._atx_handoff=None
        self._side_optimization_handoff=None
        self._conveyor_export_requested = False
        self._conveyor_export_state = None
        self.current_stage1_result = None
        self.current_report = None
        self.current_stage2_result = None
        self.current_stage3_result = None

        self.current_stage3_parameters = None
        self.pending_stage3_parameters = None

        self.patch_inspection = {}
        self.painting_area_assignments = {}
        self.patch_row_widgets = {}
        self.selected_patch_id = None

        # IMPORTANT:
        # The automatic Stage 2 baseline must never survive
        # loading a new product or changing coordinate units.
        self._stage2_automatic_face_status_labels = None
        self.patch_inspection_path = None

        if hasattr(self, "patch_inspection_panel"):
            self._clear_patch_rows()
            self.patch_inspection_panel.hide()

        self.stage_completed[STAGE_GEOMETRY_INSPECTION] = False
        self.stage_completed[STAGE_SURFACE_IDENTIFICATION] = False
        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = False

        if self.current_mesh is not None:
            self.active_stage = STAGE_GEOMETRY_INSPECTION

    def _on_coordinate_unit_changed(self, index):
        if self.current_mesh is None or self._operation_running:
            return

        selected_unit = normalize_unit(
            self.coordinate_unit_selector.currentData()
        )

        if selected_unit == self.coordinate_unit:
            self._set_coordinate_unit_controls()
            self._refresh_workflow_ui()
            return

        if self.source_unit_from_stl != "unknown":
            self.coordinate_unit_selector.blockSignals(True)

            restore_index = self.coordinate_unit_selector.findData(
                self.source_unit_from_stl
            )

            if restore_index >= 0:
                self.coordinate_unit_selector.setCurrentIndex(
                    restore_index
                )

            self.coordinate_unit_selector.blockSignals(False)

            QMessageBox.information(
                self,
                "STL Unit Detected",
                "A coordinate unit was detected in the STL metadata. "
                "The detected unit is used automatically.",
            )
            return

        self.coordinate_unit = selected_unit
        self.manual_unit_selected = (
            selected_unit != "unknown"
        )

        self._reset_downstream_results()

        self._set_coordinate_unit_controls()
        self._update_geometry_metrics()
        self._update_viewer_display_unit()
        self._refresh_selected_robot_pose_display()
        self._refresh_workflow_ui()

        self.analysis_summary.setText(
            "COORDINATE UNIT CONFIGURATION UPDATED\n\n"
            f"ACTIVE COORDINATE UNIT: {selected_unit.upper()}\n\n"
            "PREVIOUS ANALYSIS RESULTS WERE INVALIDATED.\n"
            "RUN GEOMETRY INSPECTION AGAIN."
        )

    def _on_unit_changed(self, unit):
        if self.current_mesh is None:
            return

        self._update_geometry_metrics()
        self._update_viewer_display_unit()

        self.status_bar.showMessage(
            f"DISPLAY UNIT: {unit.upper()}  |  "
            f"STL COORDINATE UNIT: {self.coordinate_unit.upper()}  |  "
            "SOURCE COORDINATES UNCHANGED"
        )

    def _get_display_unit(self):
        return normalize_unit(
            self.unit_selector.currentText()
        )

    def _update_viewer_display_unit(self):
        if self.current_mesh is None:
            return

        self.viewer.set_source_unit(self.coordinate_unit)
        self.viewer.set_display_unit(
            self._get_display_unit()
        )
        self._apply_pending_world_product_transform()
        self._refresh_selected_robot_pose_display()

    def _display_length_factor(self):
        if not self._source_unit_ready():
            return None

        display_unit = self._get_display_unit()

        return (
            MM_PER_UNIT[self.coordinate_unit]
            / MM_PER_UNIT[display_unit]
        )

    def _update_unit_labels(self):
        # Geometry and dimension readouts were removed from the left panel.
        # Keep this method as a compatibility no-op for existing call sites.
        return

    # ========================================================
    # STAGE 3 PARAMETER STATE
    # ========================================================

    def _get_current_spray_parameters(self):
        profile = dict(self.sprayer_profile)
        coating_process = dict(self.coating_process)
        return {
            "standoff_mm": float(profile["standoff_mm"]),
            # Geometric spacing is calculated from the active circular footprint.
            "sprayer_profile": profile,
            "coating_process": coating_process,
            # Capture the operator-confirmed CAD-to-World pose before
            # the background Stage 3 worker starts.
            "product_transform_4x4": self.viewer.get_product_transform().tolist(),
        }

    def _open_world_robot_settings(self):
        if self._operation_running:
            return
        settings_path = self.world_robot_settings_path
        try:
            current_product_transform_m = None
            if (
                getattr(self.viewer, "_pose_actor", None) is not None
                and self._source_unit_ready()
            ):
                current_product_transform_m = self._product_world_transform_m()
            settings = load_world_robot_settings(
                settings_path, product_transform=current_product_transform_m
            )
            settings["selected_robot"] = self.selected_robot
            dialog = WorldRobotSettingsDialog(settings, parent=self)
            if dialog.exec() != QDialog.Accepted:
                return
            dialog.settings["product_world_configured"] = True
            save_world_robot_settings(settings_path, dialog.settings)
            self.world_robot_settings = dict(dialog.settings)
            self.selected_robot = self.world_robot_settings.get(
                "selected_robot", self.selected_robot
            )
            self.viewer.set_selected_robot(self.selected_robot)
            product_pose = self.world_robot_settings["product_world"]
            from ui.world_robot_settings import _pose_matrix
            product_transform_m = _pose_matrix(product_pose)
            self._pending_world_product_transform_m = product_transform_m.copy()
            self._apply_pending_world_product_transform()
            self._refresh_selected_robot_pose_display()
            self.status_bar.showMessage(
                f"WORLD ROBOT SETTINGS SAVED | ACTIVE FRAME: {self.selected_robot.upper()}",
                10000,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Robot Settings Error", str(exc))

    def _open_robot_settings(self):
        if self._operation_running:
            return
        dialog = RobotSettingsDialog(self.robot_settings, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return
        previous_tilt = fixed_x_tilt_limit(self.robot_settings)
        previous_motion = tuple(self.robot_settings[key] for key in
                                ("painting_speed_mm_s", "waypoint_spacing_mm", "at2_min_paint_speed_mm_s", "at2_max_paint_speed_mm_s"))
        self.robot_settings = dict(dialog.settings)
        save_robot_settings(self.robot_settings_path, self.robot_settings)
        tilt_changed = fixed_x_tilt_limit(self.robot_settings) != previous_tilt
        if tilt_changed:
            self._fixed_x_export_state = None
            if tuple(self.robot_settings[key] for key in
                     ("painting_speed_mm_s", "waypoint_spacing_mm", "at2_min_paint_speed_mm_s", "at2_max_paint_speed_mm_s")) == previous_motion:
                # Tilt only affects the next fixed-X analysis, not existing
                # route geometry, timing or conveyor export state.
                self.status_bar.showMessage(
                    f"FIXED-X MAXIMUM NOZZLE TILT: {fixed_x_tilt_limit(self.robot_settings):.1f}° | "
                    "RE-RUN ANALYSE TRAJECTORY 2", 10000)
                return
        self.viewer.set_robot_motion_settings(self.robot_settings)
        if len(getattr(self.viewer, "_interactive_spray_records", [])) >= 2:
            self.viewer._optimize_interactive_recorded_path()
            if self.interactive_spray_path is not None:
                self.interactive_spray_path.update({
                    "total_route_distance_mm": float(
                        self.viewer._interactive_recorded_replay_timing.get(
                            "total_route_distance_mm", 0.0
                        )
                    ) if self.viewer._interactive_recorded_replay_timing else 0.0,
                    "estimated_duration_s": float(
                        self.viewer._interactive_recorded_replay_timing.get(
                            "estimated_duration_s", 0.0
                        )
                    ) if self.viewer._interactive_recorded_replay_timing else 0.0,
                    "robot_motion_settings": dict(self.robot_settings),
                })
                self._show_interactive_route_summary(self.interactive_spray_path)
        self.status_bar.showMessage(
            "ROBOT SETTINGS SAVED | "
            f"PAINTING SPEED: {self.robot_settings['painting_speed_mm_s']:.1f} mm/s | "
            f"WAYPOINT SPACING: {self.robot_settings['waypoint_spacing_mm']:.1f} mm"
        )

    def _open_sprayer_settings(self):
        if self._operation_running:
            return

        dialog = SprayerSettingsDialog(
            config_path=self.sprayer_config_path,
            profiles=self.sprayer_profiles,
            current_profile=self.sprayer_profile,
            parent=self,
        )
        # The dialog stays open after Save/Save As. A saved profile is
        # applied to the main application when the user finally presses
        # the dialog's Cancel button to close it.
        dialog.exec()
        if dialog.selected_profile is None:
            return

        self.sprayer_profiles = dialog.profiles
        self.sprayer_profile = dict(dialog.selected_profile)
        self.active_sprayer_profile_name = self.sprayer_profile.get(
            "name", "default sprayer"
        )
        save_sprayer_profiles(
            self.sprayer_config_path,
            self.sprayer_profiles,
            active_profile_name=self.active_sprayer_profile_name,
        )

        self.sprayer_profile_label.setText(
            f"ACTIVE PROFILE: {self.sprayer_profile.get('name', 'Unnamed')}"
        )
        self.status_bar.showMessage(
            f"SPRAYER PROFILE LOADED: {self.sprayer_profile.get('name', 'Unnamed')}"
        )
        self._on_spray_parameter_changed()
        self._refresh_surface_catalogue_rows()

    def _open_coating_process_settings(self):
        if self._operation_running:
            return
        dialog = CoatingProcessSettingsDialog(
            config_path=self.coating_process_config_path,
            current_process=self.coating_process,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted or dialog.selected_process is None:
            return
        self.coating_process = dict(dialog.selected_process)
        self.viewer.update_coating_process_preview(self.coating_process)
        if self.current_stage3_parameters is not None:
            self.current_stage3_parameters["coating_process"] = dict(self.coating_process)
            if isinstance(self.current_stage3_result, dict):
                trajectory = self.current_stage3_result.get("trajectory", {})
                if isinstance(trajectory, dict):
                    parameters = dict(trajectory.get("parameters", {}))
                    parameters["coating_process"] = dict(self.coating_process)
                    trajectory["parameters"] = parameters
        self.coating_process_label.setText(
            f"PROCESS: {self.coating_process.get('name', 'Unnamed')}  |  "
            f"TARGET: {self.coating_process['target_dry_film_thickness_um']:.1f} µm  |  "
            f"FLOW: {self.coating_process['fluid_flow_ml_min']:.1f} ml/min"
        )
        self.status_bar.showMessage(
            f"COATING PROCESS LOADED: {self.coating_process['name']}"
        )
        self._on_spray_parameter_changed()

    def _stage3_parameters_match(self):
        if self.current_stage3_parameters is None:
            return False

        current = self._get_current_spray_parameters()
        previous = self.current_stage3_parameters
        if current.keys() != previous.keys():
            return False

        for key, value in current.items():
            if key == "product_transform_4x4":
                if not np.allclose(
                    np.asarray(value, dtype=float),
                    np.asarray(previous[key], dtype=float),
                    rtol=0.0,
                    atol=1e-8,
                ):
                    return False
            elif key == "coating_process":
                # Coating material settings do not alter geometric spray spacing.
                continue
            elif value != previous[key]:
                return False

        return True

    def _on_spray_parameter_changed(self, value=None):
        if self._operation_running:
            return

        # Transfer previews use the current profile even after route recording.
        self.viewer.set_transfer_sprayer_profile(self.sprayer_profile)
        # Apply sprayer geometry without allowing its footprint overlap to
        # override the independent robot waypoint-spacing setting.
        if getattr(self.viewer, "_interactive_spray_active", False):
            profile = dict(self.sprayer_profile)
            mm_per_unit = float(MM_PER_UNIT[self.coordinate_unit])
            self.viewer.update_interactive_sprayer_profile(
                profile,
                sampling_spacing=(
                    float(self.robot_settings["waypoint_spacing_mm"]) / mm_per_unit
                ),
            )

        # Keep the visible Stage 3 nozzle-point stand-off synchronized without
        # rerunning the automatic trajectory calculation.
        if self.current_stage3_result is not None:
            self.viewer.update_spray_standoff_preview(
                float(self.sprayer_profile["standoff_mm"])
            )

        if self.current_stage3_result is None:
            if self.active_stage == STAGE_SPRAY_TRAJECTORY:
                self._show_stage3_ready_summary()
            return

        parameters_match = self._stage3_parameters_match()

        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = (
            parameters_match
        )

        if self.active_stage == STAGE_SPRAY_TRAJECTORY:
            if parameters_match:
                self._show_spray_trajectory_summary()
            else:
                self._show_stage3_outdated_summary()

        self._refresh_workflow_ui()

    # ========================================================
    # WORKFLOW STATE
    # ========================================================

    
    def _stage_available(self, stage_index):

        if stage_index == STAGE_PRODUCT_SETUP:
            return True

        if stage_index == STAGE_GEOMETRY_INSPECTION:
            return (
                self.current_mesh is not None
                and self._source_unit_ready()
            )

        if stage_index == STAGE_SURFACE_IDENTIFICATION:
            return (
                self.current_mesh is not None
                and self._source_unit_ready()
                and self.stage_completed[
                    STAGE_GEOMETRY_INSPECTION
                ]
                and self.current_stage1_result is not None
            )

        if stage_index == STAGE_SPRAY_TRAJECTORY:

            painting_area_ready = self._painting_area_ready()

            return (
                self.current_mesh is not None
                and self._source_unit_ready()
                and self.stage_completed[
                    STAGE_GEOMETRY_INSPECTION
                ]
                and self.current_stage1_result is not None
                and painting_area_ready
            )

        if stage_index == STAGE_SPRAY_SIMULATION:
            return (
                self._stage_available(STAGE_SPRAY_TRAJECTORY)
                and self.stage_completed.get(STAGE_SPRAY_TRAJECTORY, False)
                and self.interactive_spray_path is not None
            )

        return False


    def _select_workflow_stage(self, stage_index):
        if self._operation_running:
            return

        if not 0 <= stage_index < len(WORKFLOW_STAGES):
            return

        if not self._stage_available(stage_index):
            return

        previous_stage = self.active_stage
        if (previous_stage == STAGE_SURFACE_IDENTIFICATION
                and stage_index == STAGE_SPRAY_TRAJECTORY and self._painting_area_editable()):
            try:
                self._complete_unassigned_painting_areas()
            except Exception as exc:
                QMessageBox.warning(self,"Automatic Painting Area Assignment",str(exc))
                return
        self.active_stage = stage_index
        if stage_index == STAGE_SPRAY_TRAJECTORY:
            self.stage_completed[STAGE_SURFACE_IDENTIFICATION] = True
        self._refresh_workflow_ui()
        if stage_index == STAGE_SPRAY_SIMULATION:
            recorded_path_button = self._right_section_buttons.get("recorded_spray_path")
            if recorded_path_button is not None:
                recorded_path_button.setChecked(True)

        if stage_index == STAGE_SURFACE_IDENTIFICATION:
            if self._painting_area_editable():
                if self.viewer._interactive_spray_active:
                    self.viewer.finish_interactive_spray_path()
                    self.viewer.interaction_mode_panel.hide()
                self.viewer.show_surface_patches(self.current_mesh,self.current_stage1_result["patch_labels"],
                    painting_catalogue=self._effective_geometry_groups())
                self._highlight_patch_rows((),scroll=False)
                self._sync_surface_selection_colors()
                self._refresh_patch_progress()
            self._expand_patch_inspection_section()
            self._show_surface_identification_summary()

        elif stage_index == STAGE_GEOMETRY_INSPECTION:
            if self.current_report is not None:
                self._show_analysis_summary(self.current_report)

        elif stage_index == STAGE_SPRAY_TRAJECTORY:
            self.viewer.set_recorded_path_page("route")
            if self.interactive_spray_path is None:
                self._show_stage3_ready_summary()
            else:
                self._show_interactive_route_summary(self.interactive_spray_path)

        elif stage_index == STAGE_SPRAY_SIMULATION:
            self.viewer.set_recorded_path_page("simulation")
            self._show_spray_simulation_summary()

        # Start recording only when entering route generation without an
        # existing route. Returning from simulation preserves the route.
        if (
            stage_index == STAGE_SPRAY_TRAJECTORY
            and previous_stage != STAGE_SPRAY_TRAJECTORY
            and self.interactive_spray_path is None
        ):
            self._start_interactive_spray_path()

    
    
    def _refresh_workflow_ui(self):
        route_generation_page = self.active_stage == STAGE_SPRAY_TRAJECTORY
        simulation_page = self.active_stage == STAGE_SPRAY_SIMULATION
        self.spray_settings_section.setVisible(route_generation_page)
        self.viewer.interaction_mode_panel.setVisible(route_generation_page)
        # The same Recorded Spray Path accordion is used on both route
        # generation and simulation pages; keep one authoritative group list.
        self.route_controls_section.setVisible(route_generation_page or simulation_page)
        self.simulation_playback_controls.setVisible(simulation_page)

        spray_settings_button = self._right_section_buttons.get("spray_settings")
        recorded_path_button = self._right_section_buttons.get("recorded_spray_path")
        # Before FINISH SPRAY PATH, open Spray Setting by default so the
        # operator can see the active spray parameters and mode instructions.
        # Once the route is finalized, make Recorded Spray Path the default.
        route_is_finalized = (
            self.interactive_spray_path is not None
            and self.stage_completed.get(STAGE_SPRAY_TRAJECTORY, False)
        )
        current_records = getattr(
            self.viewer, "_interactive_spray_records", []
        ) or []
        recorded_group_ids = {
            int(record.get(
                "group_id",
                int(record.get("stroke_id", 0)) + 1,
            ))
            for record in current_records
            if isinstance(record, dict)
            and not record.get("_stroke_break")
        }
        has_recorded_groups = bool(recorded_group_ids)

        # If any recorded groups remain (including after deleting one group),
        # keep the Recorded Spray Path accordion open. Do not force the user
        # back to Spray Settings merely because the finalized trajectory was
        # invalidated by a deletion.
        if route_generation_page and has_recorded_groups:
            if spray_settings_button is not None and spray_settings_button.isChecked():
                spray_settings_button.setChecked(False)
            if recorded_path_button is not None and not recorded_path_button.isChecked():
                recorded_path_button.setChecked(True)
        elif route_generation_page and not route_is_finalized:
            if spray_settings_button is not None and not spray_settings_button.isChecked():
                spray_settings_button.setChecked(True)
            if recorded_path_button is not None and recorded_path_button.isChecked():
                recorded_path_button.setChecked(False)
        elif route_generation_page or simulation_page:
            if spray_settings_button is not None and spray_settings_button.isChecked():
                spray_settings_button.setChecked(False)
            if recorded_path_button is not None and not recorded_path_button.isChecked():
                recorded_path_button.setChecked(True)
        self._refresh_recorded_spray_path_panel()
        self.simulation_csv_footer.setVisible(simulation_page)
        self.route_export_csv_button.setVisible(route_generation_page and bool(current_records))
        self.route_export_csv_button.setEnabled(bool(current_records))
        self._refresh_analysis_buttons()
        # Product setup loads the default model automatically when the
        # application starts, so the redundant LOAD STL PRODUCT action is
        # not shown. Keep this shared action button for later workflow stages.
        self.start_analysis_button.setVisible(
            self.active_stage not in (
                STAGE_PRODUCT_SETUP,
                STAGE_SPRAY_TRAJECTORY,
                STAGE_SPRAY_SIMULATION,
            )
        )

        stage = WORKFLOW_STAGES[self.active_stage]

        self.current_stage_label.setText(stage["name"])
        self.workflow_description.setText(stage["description"])

        self._set_coordinate_unit_controls()

        # ----------------------------------------------------
        # SYNCHRONIZE STAGE 2 COMPLETION
        # ----------------------------------------------------

        painting_area_ready = self._painting_area_ready()

        self._sync_painting_area_completion()

        # ----------------------------------------------------
        # COLLAPSE PATCH INSPECTION WHEN ENTERING STAGE 3
        # ----------------------------------------------------

        if self.active_stage == STAGE_SPRAY_TRAJECTORY:
            self._collapse_patch_inspection_section()
            # Painting patch selection is locked once spray trajectory
            # simulation begins. Stage 2 remains the editing stage.
            self._set_patch_inspection_readonly(True)
        elif self.active_stage == STAGE_SURFACE_IDENTIFICATION:
            self._set_patch_inspection_readonly(not self._painting_area_editable() if self.current_stage2_result is not None else False)

        # ----------------------------------------------------
        # MAIN ACTION BUTTON
        # ----------------------------------------------------

        if self.active_stage == STAGE_PRODUCT_SETUP:

            self.start_analysis_button.setText(
                "LOAD STL PRODUCT"
            )

            self.start_analysis_button.setEnabled(
                not self._operation_running
            )

        elif self.active_stage == STAGE_GEOMETRY_INSPECTION:

            if self.stage_completed[STAGE_GEOMETRY_INSPECTION]:

                self.start_analysis_button.setText(
                    "GEOMETRY INSPECTION COMPLETE"
                )

                self.start_analysis_button.setEnabled(False)

            else:

                self.start_analysis_button.setText(
                    "ANALYZE GEOMETRY"
                )

                self.start_analysis_button.setEnabled(
                    self.current_mesh is not None
                    and self._source_unit_ready()
                    and not self._operation_running
                )

        elif self.active_stage == STAGE_SURFACE_IDENTIFICATION:

            if self.current_stage2_result is None:

                self.start_analysis_button.setText(
                    "ASSIGN PAINTING AREA"
                )

                self.start_analysis_button.setEnabled(
                    self._stage_available(
                        STAGE_SURFACE_IDENTIFICATION
                    )
                    and not self._operation_running
                )

            elif painting_area_ready:

                # Partial assignments are sufficient for trajectory planning.
                self.start_analysis_button.setText(
                    "SPRAY TRAJECTORY"
                )
                self.start_analysis_button.setEnabled(
                    not self._operation_running
                    and self._stage_available(STAGE_SPRAY_TRAJECTORY)
                )

            else:

                self.start_analysis_button.setText(
                    "PAINTING AREA ASSIGNMENT IN PROGRESS"
                )

                self.start_analysis_button.setEnabled(False)

        elif self.active_stage in (
            STAGE_SPRAY_TRAJECTORY, STAGE_SPRAY_SIMULATION
        ):
            self.start_analysis_button.setVisible(False)

        else:

            self.start_analysis_button.setText(
                stage["action"]
            )

            self.start_analysis_button.setEnabled(False)

        route_page = self.active_stage == STAGE_SPRAY_TRAJECTORY
        simulation_page = self.active_stage == STAGE_SPRAY_SIMULATION
        route_exists = (
            self.interactive_spray_path is not None
            and self.stage_completed.get(STAGE_SPRAY_TRAJECTORY, False)
        )
        recording = bool(self.viewer._interactive_spray_active)
        current_control_points = [
            item for item in (
                getattr(self.viewer, "_interactive_spray_stroke_input_poses", []) or []
            )
            if isinstance(item, dict) and not item.get("_stroke_break", False)
        ]
        has_uncommitted_group = bool(current_control_points)
        atx_pending=bool(self._pending_atx_routes())
        can_generate_route = (
            route_page and self._atx_finish_available()
            and not has_uncommitted_group
            and not getattr(self,"_finishing_spray_route",False)
        )
        self.save_spray_group_button.setVisible(route_page and (recording or atx_pending))
        pending_groups = len(
            getattr(self.viewer, "_interactive_pending_spray_strokes", []) or []
        )
        existing_group_ids = [
            int(item.get("group_id", int(item.get("stroke_id", -1)) + 1))
            for item in (getattr(self.viewer, "_interactive_spray_records", []) or [])
            if isinstance(item, dict)
        ]
        self.save_spray_group_button.setText(
            "APPLY ATX GROUP" if atx_pending and not has_uncommitted_group else
            f"SAVE GROUP {max(existing_group_ids, default=0) + pending_groups + 1}"
        )
        # Keep GROUP SAVE available throughout route editing. The handler
        # validates the current points and reports when fewer than two
        # distinct control points are available.
        self.save_spray_group_button.setEnabled(
            route_page and (recording or atx_pending) and not self._operation_running
        )
        self.import_route_csv_button.setVisible(route_page)
        self.standard_waypoints_button.setVisible(route_page)
        self.atx_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3"))
        manual_atx=(getattr(self,"_manual_atx_mesh",None) is self.current_mesh
                    and self.current_mesh is not None and self.selected_robot in ("robot1","robot2","robot3"))
        self.atx_button.setText("ANALYSE TRAJECTORY X (MANUAL)" if manual_atx else "ANALYSE TRAJECTORY X")
        self.atx_button.setEnabled(route_page and self.selected_robot in ("robot1","robot2","robot3")
            and not self._operation_running and self._stage_available(STAGE_SPRAY_TRAJECTORY)
            and (not manual_atx or bool(self._manual_atx_groups())))
        has_side=any(r.get("_atx_side_source_group") is not None for r in current_records)
        self.side_compensated_preview_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3") and has_side)
        self.side_compensated_preview_button.setEnabled(not self._operation_running and has_side)
        self.side_virtual_preview_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3") and has_side)
        self.side_virtual_preview_button.setEnabled(not self._operation_running and has_side)
        self.optimize_side_surface_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3"))
        self.optimize_side_surface_button.setEnabled(route_page and not self._operation_running
            and self._side_optimization_available())
        handoff=getattr(self,"_atx_handoff",None) or {}
        if handoff.get("side_groups",set()) & handoff.get("applied_groups",set()):
            self.optimize_side_surface_button.setToolTip(
                "Side strokes are already applied. Save remaining groups normally; remove the applied routes and run/load ATX to replace them.")
        else:
            self.optimize_side_surface_button.setToolTip(
                "Optimize manual ATX controls as continuous vertical side strokes (optional)." if handoff.get("manual_side_groups")
                else "Connect checked ATX side-surface samples into vertical strokes without rerunning IK.")
        self.merge_at4_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3"))
        self.merge_at4_button.setEnabled(route_page and self.selected_robot in ("robot1","robot2","robot3")
            and not self._operation_running)
        self.at5_import_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3"))
        self.at5_import_button.setEnabled(route_page and self.current_mesh is not None
            and self.selected_robot in ("robot1","robot2","robot3") and not self._operation_running)
        self.atx_load_button.setVisible(route_page and self.selected_robot in ("robot1","robot2","robot3"))
        self.atx_load_button.setEnabled(route_page and self.selected_robot in ("robot1","robot2","robot3")
            and not self._operation_running and self._stage_available(STAGE_SPRAY_TRAJECTORY))
        self._refresh_standard_waypoint_report_button()
        self.standard_waypoints_button.setEnabled(route_page and not self._operation_running
            and self._stage_available(STAGE_SPRAY_TRAJECTORY))
        self.import_route_csv_button.setEnabled(
            route_page and not self._operation_running
        )
        self.interactive_paint_color_button.setVisible(simulation_page)
        self.interactive_paint_color_button.setEnabled(
            simulation_page and not self._operation_running
        )
        self.finish_spray_path_button.setMinimumHeight(42)
        self.finish_spray_path_button.setVisible(route_page)
        self.finish_spray_path_button.setEnabled(
            can_generate_route and not self._operation_running
        )
        self.route_next_button.setMinimumHeight(42)
        self.route_next_button.setText(
            "LOADING SPRAY SIMULATION..." if self._simulation_loading
            else "SPRAY SIMULATION"
        )
        self.route_next_button.setEnabled(
            route_page and route_exists and not recording
            and not self._operation_running and not self._simulation_loading
        )
        self.simulation_loading_progress.setVisible(self._simulation_loading)
        self.route_next_button.setVisible(
            route_page and route_exists and not recording
        )
        self.route_next_button.setEnabled(
            route_page and route_exists and not recording
            and not self._operation_running and not self._simulation_loading
        )
        if route_page and route_exists and not recording:
            self.route_next_button.show()
            self.route_next_button.raise_()
        # Keep an entry point available after every recorded group has
        # been deleted. In that state this action starts a fresh route rather
        # than trying to resume a route that no longer exists.
        has_recorded_groups = any(
            isinstance(record, dict) and not record.get("_stroke_break")
            for record in (
                getattr(self.viewer, "_interactive_spray_records", []) or []
            )
        )
        self.route_edit_button.setText(
            "ADD TO EXISTING ROUTE"
            if route_exists or has_recorded_groups
            else "START NEW ROUTE"
        )
        self.route_edit_button.setToolTip(
            "Continue the remaining recorded spray groups."
            if route_exists or has_recorded_groups
            else "No recorded spray groups remain. Start a new spray-route recording session."
        )
        self.route_edit_button.setVisible(route_page and not recording)
        self.route_edit_button.setEnabled(
            route_page and not recording and not self._operation_running
        )
        self.simulation_back_button.setVisible(simulation_page)
        self.simulation_back_button.setEnabled(
            simulation_page and not self._operation_running
        )

        if self.active_stage in (
            STAGE_SPRAY_TRAJECTORY, STAGE_SPRAY_SIMULATION
        ):
            self.operation_panel.hide()

        # ----------------------------------------------------
        # WORKFLOW STATUS
        # ----------------------------------------------------

        if self._operation_running:

            self._set_workflow_status(
                "STATUS: OPERATION RUNNING",
                "#FFD740",
            )

        elif self.current_mesh is None:

            self._set_workflow_status(
                "STATUS: WAITING FOR PRODUCT",
                "#FFD740",
            )

        elif not self._source_unit_ready():

            self._set_workflow_status(
                "STATUS: COORDINATE UNIT REQUIRED",
                "#FFD740",
            )

        elif self.active_stage == STAGE_SPRAY_TRAJECTORY:

            self._set_workflow_status(
                "STATUS: ROUTE GENERATION",
                "#00E5FF",
            )

        elif self.active_stage == STAGE_SPRAY_SIMULATION:

            self._set_workflow_status(
                "STATUS: SPRAY ROUTE SIMULATION",
                "#00E676",
            )

        elif (
            self.active_stage == STAGE_SURFACE_IDENTIFICATION
            and painting_area_ready
        ):

            self._set_workflow_status(
                "STATUS: PAINTING AREAS ASSIGNED" if self._painting_area_complete()
                else "STATUS: PARTIAL ASSIGNMENT · READY TO PLAN",
                "#00E676",
            )

        elif (
            self.active_stage == STAGE_SURFACE_IDENTIFICATION
            and self.current_stage2_result is not None
        ):

            self._set_workflow_status(
                "STATUS: PAINTING AREA ASSIGNMENT IN PROGRESS",
                "#FFD740",
            )

        elif (
            self.active_stage == STAGE_GEOMETRY_INSPECTION
            and self.stage_completed[STAGE_GEOMETRY_INSPECTION]
        ):

            self._set_workflow_status(
                "STATUS: GEOMETRY INSPECTION COMPLETE",
                "#00E676",
            )

        elif self.active_stage == STAGE_SURFACE_IDENTIFICATION:

            self._set_workflow_status(
                "STATUS: READY TO ASSIGN PAINTING AREAS",
                "#00E5FF",
            )

        elif self.active_stage == STAGE_GEOMETRY_INSPECTION:

            self._set_workflow_status(
                "STATUS: READY FOR GEOMETRY INSPECTION",
                "#00E5FF",
            )

        else:

            self._set_workflow_status(
                "STATUS: PRODUCT READY",
                "#00E5FF",
            )

        # ----------------------------------------------------
        # FINAL UI SYNCHRONIZATION
        # ----------------------------------------------------

        self._refresh_pipeline()
        self._refresh_stage2_action_visibility()
        self._refresh_area_buttons()



    def _refresh_stage2_action_visibility(self):
        """Enable trajectory planning as soon as any approved area is assigned."""

        if not hasattr(
            self,
            "patch_inspection_status_label",
        ):
            return

        if not hasattr(
            self,
            "start_analysis_button",
        ):
            return

        if (
            self.active_stage
            != STAGE_SURFACE_IDENTIFICATION
        ):
            return

        if self.current_stage2_result is None:
            self.patch_inspection_status_label.hide()

            self.start_analysis_button.setVisible(
                True
            )

            return

        if self._painting_area_ready():

            if self._painting_area_complete():
                self.patch_inspection_status_label.hide()
            else:
                self.patch_inspection_status_label.setText(
                    "PARTIAL ASSIGNMENT · REMAINING PAINTABLE SURFACES WILL BE AUTO-ASSIGNED"
                )
                self.patch_inspection_status_label.setStyleSheet(
                    "color: #FFD740; font-weight: bold;"
                )
                self.patch_inspection_status_label.show()
            self.start_analysis_button.setVisible(True)
            self.start_analysis_button.setText("SPRAY TRAJECTORY")
            self.start_analysis_button.setEnabled(
                not self._operation_running
                and self._stage_available(STAGE_SPRAY_TRAJECTORY)
            )

        else:

            self.start_analysis_button.setText(
                "PAINTING AREA ASSIGNMENT IN PROGRESS"
            )
            self.start_analysis_button.setEnabled(False)
            self.start_analysis_button.setVisible(True)

            self.patch_inspection_status_label.setText(
                "PAINTING AREA ASSIGNMENT IN PROGRESS"
            )

            self.patch_inspection_status_label.setStyleSheet(
                "color: #FFD740; font-weight: bold;"
            )

            self.patch_inspection_status_label.show()
    def _set_workflow_status(self, text, color):
        self.workflow_status_label.setText(text)
        self.workflow_status_label.setStyleSheet(
            f"color: {color}; font-weight: bold;"
        )

    # ========================================================
    # PIPELINE STATUS
    # ========================================================

    def _refresh_pipeline(self):
        pipeline_states = [
            "COMPLETE" if self.current_mesh is not None else "ACTIVE"
        ]

        if self.stage_completed[STAGE_GEOMETRY_INSPECTION]:
            pipeline_states.append("COMPLETE")
        elif self.current_mesh is not None:
            pipeline_states.append(
                "ACTIVE" if self._source_unit_ready() else "WAITING"
            )
        else:
            pipeline_states.append("WAITING")

        if self.stage_completed[STAGE_SURFACE_IDENTIFICATION]:
            pipeline_states.append("COMPLETE")
        elif self.current_stage2_result is not None:
            pipeline_states.append("ACTIVE")
        elif self._stage_available(STAGE_SURFACE_IDENTIFICATION):
            pipeline_states.append("ACTIVE")
        else:
            pipeline_states.append("WAITING")

        if self.stage_completed[STAGE_SPRAY_TRAJECTORY]:
            pipeline_states.append("COMPLETE")
        elif self._stage_available(STAGE_SPRAY_TRAJECTORY):
            pipeline_states.append("ACTIVE")
        else:
            pipeline_states.append("WAITING")

        for label, state, item in zip(
            self.pipeline_labels,
            pipeline_states,
            PIPELINE_ITEMS,
        ):
            if state == "COMPLETE":
                label.setText("●  " + item + "  [COMPLETE]")
                label.setStyleSheet("color: #00E676;")
            elif state == "ACTIVE":
                label.setText("◉  " + item + "  [READY]")
                label.setStyleSheet("color: #00E5FF;")
            elif state == "WAITING":
                label.setText("○  " + item + "  [WAITING]")
                label.setStyleSheet("color: #FFD740;")
            else:
                label.setText("○  " + item + "  [NOT IMPLEMENTED]")
                label.setStyleSheet("color: #71818B;")

    # ========================================================
    # MAIN WORKFLOW ACTION
    # ========================================================

    def _handle_active_stage_action(self):
        """
        Handle the main workflow action button.

        Surface identification:
            Run identification, inspect patches, then enter Stage 3
            when all patches have been inspected.

        Stage 3 generates the initial circular-footprint preview.
        """

        if self._operation_running:
            return

        # ----------------------------------------------------
        # STAGE 1 - PRODUCT SETUP
        # ----------------------------------------------------

        if self.active_stage == STAGE_PRODUCT_SETUP:

            self.load_stl_dialog()
            return

        # ----------------------------------------------------
        # STAGE 2 - GEOMETRY INSPECTION
        # ----------------------------------------------------

        elif self.active_stage == STAGE_GEOMETRY_INSPECTION:

            self.run_geometry_analysis()
            return

        # ----------------------------------------------------
        # STAGE 3 - SURFACE IDENTIFICATION
        # ----------------------------------------------------

        elif self.active_stage == STAGE_SURFACE_IDENTIFICATION:

            # Stage 2 has not been executed yet.
            if self.current_stage2_result is None:

                self.run_surface_identification()
                return

            # Verify the actual inspection records.
            all_inspected = self._painting_area_ready()

            if not all_inspected:

                self.stage_completed[
                    STAGE_SURFACE_IDENTIFICATION
                ] = False

                self._refresh_workflow_ui()

                QMessageBox.warning(
                    self,
                    "No Painting Area Assigned",
                    "Assign at least one reviewed paintable surface to a robot before generating the spray trajectory.",
                )

                return

            # Synchronize Stage 2 completion.
            self.stage_completed[
                STAGE_SURFACE_IDENTIFICATION
            ] = True

            # Stage 3 is now the interactive spray workspace.
            # Do not run the legacy automatic coverage planner, trajectory
            # inspection, JSON/NPY export or screenshot pipeline here.
            # Apply the operator's final Stage 2 decisions, then enter the
            # interactive stage; its entry handler starts recording once.
            self._apply_manual_patch_decisions()
            self._refresh_patch_progress()
            self._persist_patch_inspection()
            self._select_workflow_stage(STAGE_SPRAY_TRAJECTORY)
            return

        # ----------------------------------------------------
        # STAGE 3 - SPRAY TRAJECTORY
        # ----------------------------------------------------

        elif self.active_stage == STAGE_SPRAY_TRAJECTORY:
            # Stage 3 is interactive-only. Never invoke the legacy
            # automatic trajectory generator from the main action button.
            self._start_interactive_spray_path()
            return

    # ========================================================
    # OPERATION UI CONTROL
    # ========================================================

    def _start_operation_ui(self, operation_name):
        self._operation_running = True

        self.operation_status_label.setText(
            operation_name.upper() + "..."
        )
        self.operation_progress.setRange(0, 0)
        self.operation_panel.show()

        self.load_button.setEnabled(False)
        self.coordinate_unit_selector.setEnabled(False)
        self.unit_selector.setEnabled(False)

        self.sprayer_settings_button.setEnabled(False)

        self.system_status.setText("● PROCESSING")
        self.system_status.setStyleSheet(
            "color: #FFD740; font-weight: bold;"
        )

        self.status_bar.showMessage(
            operation_name.upper() + " IN PROGRESS..."
        )

        self._refresh_workflow_ui()

    def _finish_operation_ui(self, success):
        self._flush_reachability_log()
        self._operation_running = False
        self._trajectory_3_running=False
        if hasattr(self, "stop_analyse_trajectory_button"):
            self.stop_analyse_trajectory_button.hide()
            self.stop_analyse_trajectory_button.setEnabled(True)
        if hasattr(self, "analyse_trajectory_button"):
            self.analyse_trajectory_button.show()
        if hasattr(self, "analyse_trajectory_2_button"):
            self.analyse_trajectory_2_button.show()
        if hasattr(self, "analyse_trajectory_3_button"):
            self.analyse_trajectory_3_button.show()
        if hasattr(self, "analyse_trajectory_4_button"):
            self.analyse_trajectory_4_button.show()
        self._reachability_stop_event = None
        self.operation_panel.hide()

        self.load_button.setEnabled(True)

        self.sprayer_settings_button.setEnabled(True)

        self._set_coordinate_unit_controls()

        self.system_status.setText("● SYSTEM ONLINE")
        self.system_status.setStyleSheet(
            "color: #00E676; font-weight: bold;"
        )

        self._refresh_workflow_ui()

        if not success:
            self.status_bar.showMessage("OPERATION FAILED")

    # ========================================================
    # MANUAL REFERENCE POSE STORAGE
    # ========================================================

    def _save_reference_pose(self, pose):
        if self.current_stl_path is None:
            QMessageBox.warning(self, "Reference Pose", "Load a product CAD model before saving a pose.")
            return

        from datetime import datetime, timezone
        output_path = self.result_manager.result_path(
            self.current_stl_path, stage_number=1, filename="reference_poses.json"
        )
        records = []
        if output_path.is_file():
            try:
                with output_path.open("r", encoding="utf-8") as file:
                    existing = json.load(file)
                if isinstance(existing, dict):
                    records = existing.get("poses", [])
                elif isinstance(existing, list):
                    records = existing
            except (OSError, json.JSONDecodeError):
                QMessageBox.critical(
                    self, "Reference Pose",
                    "Existing reference_poses.json is invalid; no data was overwritten."
                )
                return

        record = dict(pose)
        record["pose_id"] = len(records) + 1
        record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        records.append(record)
        saved_path = self.result_manager.save_json(
            stl_path=self.current_stl_path,
            stage_number=1,
            filename="reference_poses.json",
            data={
                "schema_version": 1,
                "product_file": self.current_stl_path.name,
                "world_frame": "WORLD_XYZ",
                "pose_count": len(records),
                "poses": records,
            },
        )
        self.status_bar.showMessage(
            f"REFERENCE POSE {record['pose_id']} SAVED: {saved_path}", 10000
        )
        QMessageBox.information(
            self, "Reference Pose Saved",
            f"Pose {record['pose_id']} saved successfully.\n\n{saved_path}"
        )

    # ========================================================
    # STL LOADING
    # ========================================================

    def load_stl_dialog(self):
        """Compatibility alias: the primary product format is now STEP."""
        self.load_step_dialog()

    def load_step_dialog(self):
        if self._operation_running:
            return

        models_dir = self.project_root / "models"
        last_product_path_value = str(
            self.product_file_settings.value("product/last_step_path", "")
        ).strip()
        last_product_path = (
            Path(last_product_path_value).expanduser()
            if last_product_path_value else None
        )
        if last_product_path is not None and last_product_path.is_file():
            dialog_start_path = last_product_path
        elif (
            last_product_path is not None
            and last_product_path.parent.is_dir()
        ):
            dialog_start_path = last_product_path.parent
        else:
            dialog_start_path = models_dir

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select STEP Product CAD",
            str(dialog_start_path),
            "STEP CAD Files (*.step *.stp *.STEP *.STP)",
        )
        if file_path:
            self.load_part(file_path)

    def load_part(self, file_path):
        if self._operation_running:
            return

        selected_path = Path(file_path).expanduser().resolve()
        if selected_path.suffix.lower() not in (".step", ".stp"):
            QMessageBox.warning(
                self,
                "Unsupported Product Format",
                "OpenArmX accepts STEP AP214 files only (.step / .stp).",
            )
            return

        try:
            mesh = load_step(selected_path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "CAD Loading Error",
                str(exc),
            )
            return

        self._last_standard_waypoint_report=None
        self._standard_report_mesh=None
        self._clear_recorded_spray_group_selection()
        self.current_mesh = mesh
        self.current_stl_path = selected_path
        self.product_file_settings.setValue(
            "product/last_step_path", str(selected_path)
        )
        self.product_file_settings.sync()
        self.current_step_report = mesh.metadata.get("step_geometry_report")
        self.current_step_report_path = None
        if self.current_step_report is not None:
            self.current_step_report_path = self.result_manager.save_json(
                stl_path=self.current_stl_path,
                stage_number=1,
                filename="step_geometry_report.json",
                data=self.current_step_report,
            )

        self._reset_downstream_results()

        self.stage_completed = {
            STAGE_PRODUCT_SETUP: True,
            STAGE_GEOMETRY_INSPECTION: False,
            STAGE_SURFACE_IDENTIFICATION: False,
            STAGE_SPRAY_TRAJECTORY: False,
        }

        self.source_unit_from_stl = get_mesh_source_unit(mesh)

        if self.source_unit_from_stl != "unknown":
            self.coordinate_unit = self.source_unit_from_stl
            self.manual_unit_selected = False
        else:
            self.coordinate_unit = "unknown"
            self.manual_unit_selected = False

        selector_index = self.coordinate_unit_selector.findData(
            self.coordinate_unit
        )

        if selector_index >= 0:
            self.coordinate_unit_selector.blockSignals(True)
            self.coordinate_unit_selector.setCurrentIndex(
                selector_index
            )
            self.coordinate_unit_selector.blockSignals(False)

        self.coordinate_unit_selector.setEnabled(
            self.source_unit_from_stl == "unknown"
        )

        self.active_stage = STAGE_GEOMETRY_INSPECTION

        self.viewer.show_product(mesh)
        self._restore_product_pose_for_path(selected_path)

        # STEP is translated into canonical millimetres by Open CASCADE.
        # Detect internal cylindrical surfaces immediately after import so
        # hole locations and CAD-origin distances are visible before Stage 1.
        hole_candidates = []
        try:
            hole_candidates = detect_hole_candidates(
                mesh,
                coordinate_unit="mm",
            )
        except Exception as exc:
            traceback.print_exc()
            self.status_bar.showMessage(
                f"STEP loaded, but preliminary hole detection failed: {exc}",
                12000,
            )
        self.viewer.set_hole_candidates(hole_candidates)
        diagnostics = mesh.metadata.get("hole_detection_diagnostics", {})
        if hole_candidates:
            self.status_bar.showMessage(
                f"STEP hole-axis candidates detected: {len(hole_candidates)}",
                10000,
            )
        else:
            self.status_bar.showMessage(
                "STEP loaded, but no internal-cylinder candidates were classified. "
                f"B-Rep cylinders: {diagnostics.get('cylindrical_face_count', 'unknown')}; "
                f"orientation counts: {diagnostics.get('cylinder_orientation_counts', {})}. "
                "See terminal output for exact B-Rep diagnostics.",
                15000,
            )

        self.part_name_label.setText(
            self.current_stl_path.name
        )

        self._set_coordinate_unit_controls()
        self._update_geometry_metrics()
        self._update_viewer_display_unit()

        part_dir = self.result_manager.part_dir(
            self.current_stl_path
        )

        self.analysis_summary.setStyleSheet("")

        if self.current_step_report is not None:
            report = self.current_step_report
            topo = report["topology"]

            self.analysis_summary.setText(
                f"STEP CAD LOADED\n"
                f"{topo['faces']:,} CAD FACES"
            )
        else:
            self.analysis_summary.setText(
                f"STEP LOADED\nUNIT: {self.coordinate_unit.upper()}"
            )

        self.summary_section.setText("STAGE SUMMARY")
        self._refresh_workflow_ui()

        self.status_bar.showMessage(
            f"PRODUCT LOADED  |  "
            f"{self.current_stl_path.name}  |  "
            f"COORDINATE UNIT: {self.coordinate_unit.upper()}  |  "
            f"DISPLAY UNIT: {self.unit_selector.currentText()}"
        )

    # ========================================================
    # GEOMETRY DISPLAY
    # ========================================================

    
    def _update_geometry_metrics(self):
        # Geometry and bounding-dimension values are no longer displayed
        # in the left sidebar. Analysis data and reports remain unchanged.
        return


    # ========================================================
    # STAGE 1 - GEOMETRY ANALYSIS
    # ========================================================

    def run_geometry_analysis(self):
        if self.current_mesh is None or self._operation_running:
            return

        if not self._source_unit_ready():
            QMessageBox.warning(
                self,
                "Coordinate Unit Required",
                "The STL file does not contain a recognized "
                "coordinate unit.\n\n"
                "Select the actual coordinate unit before "
                "running Geometry Inspection.",
            )
            return

        if self.stage_completed[STAGE_GEOMETRY_INSPECTION]:
            return

        manual_override = (
            self.coordinate_unit
            if self.manual_unit_selected
            else None
        )

        try:
            world_vertical = self._product_world_transform_m()[:3,:3].T @ np.array([0.,0.,1.])
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Invalid Product Pose", str(exc))
            return

        self._start_operation_ui("GEOMETRY INSPECTION")

        self._worker = OperationWorker(
            execute_stage1,
            mesh=self.current_mesh,
            stl_path=self.current_stl_path,
            result_manager=self.result_manager,
            source_unit=manual_override,
            world_vertical=world_vertical,
            sprayer_diameter_mm=float(self.sprayer_profile.get("gun_body_diameter_mm",45.)),
        )

        self._worker.succeeded.connect(
            self._on_geometry_analysis_complete
        )
        self._worker.failed.connect(
            self._on_geometry_analysis_failed
        )
        self._worker.finished.connect(
            self._on_worker_thread_finished
        )

        self._worker.start()

    
    def _on_geometry_analysis_complete(self, result):
        try:
            report = result["report"]
            labels = result["patch_labels"]

            self.viewer.show_surface_patches(
                self.current_mesh,
                labels,
                painting_catalogue=report.get("painting_geometry"),
            )

            self._update_viewer_display_unit()

            screenshot_path = self.result_manager.result_path(
                self.current_stl_path,
                stage_number=1,
                filename="surface_patches.png",
            )

            try:
                self.viewer.save_screenshot(screenshot_path)
            except Exception as exc:
                print("Screenshot export failed:", exc)

            self.current_stage1_result = result
            self.current_report = report

            # Refresh geometry metrics using the Stage 1 report.
            self._update_geometry_metrics()

            self.stage_completed[
                STAGE_GEOMETRY_INSPECTION
            ] = True

            self.active_stage = STAGE_SURFACE_IDENTIFICATION

            # Present the grouped surface list immediately, before Stage 2.
            # Existing Stage 2 validation remains mandatory.
            self._initialize_patch_inspection()
            self._restore_painting_areas()
            self._sync_surface_selection_colors()
            self._expand_patch_inspection_section()
            self._show_analysis_summary(report)
            self._expand_patch_inspection_section()
            self._finish_operation_ui(True)

            self.status_bar.showMessage(
                "GEOMETRY INSPECTION COMPLETE | "
                f"UNIT: {self.coordinate_unit.upper()} | "
                f"RESULT: {result['json_path']}"
            )

        except Exception as exc:
            traceback.print_exc()
            self._finish_operation_ui(False)

            QMessageBox.critical(
                self,
                "Geometry Display Error",
                str(exc),
            )


    def _on_geometry_analysis_failed(self, error_message):
        self._finish_operation_ui(False)

        self.workflow_status_label.setText(
            "STATUS: GEOMETRY ANALYSIS FAILED"
        )

        QMessageBox.critical(
            self,
            "Geometry Inspection Error",
            error_message,
        )

    # ========================================================
    # STAGE 2 - SURFACE IDENTIFICATION
    # ========================================================

    def run_surface_identification(self):
        if self.current_mesh is None or self._operation_running:
            return

        if self.current_stage1_result is None:
            QMessageBox.warning(
                self,
                "Stage 1 Required",
                "Run Geometry Inspection before "
                "Surface Identification.",
            )
            return

        if self.current_stage2_result is not None:
            return

        self._start_operation_ui(
            "AUTOMATIC SURFACE CLASSIFICATION"
        )

        self._worker = OperationWorker(
            execute_stage2,
            mesh=self.current_mesh,
            stl_path=self.current_stl_path,
            result_manager=self.result_manager,
            stage1_result=self.current_stage1_result,
            coordinate_unit=self.coordinate_unit,
        )

        self._worker.succeeded.connect(
            self._on_surface_identification_complete
        )
        self._worker.failed.connect(
            self._on_surface_identification_failed
        )
        self._worker.finished.connect(
            self._on_worker_thread_finished
        )

        self._worker.start()

    def _on_surface_identification_complete(self, result):
        try:
            self.current_stage2_result = result

            # ------------------------------------------------
            # CRITICAL:
            #
            # Save an immutable copy of the automatic Stage 2
            # face classification BEFORE any manual decisions
            # are applied.
            # ------------------------------------------------

            automatic_labels = np.asarray(
                result.get("face_status_labels", [])
            )

            if automatic_labels.ndim != 1:
                raise ValueError(
                    "Stage 2 face_status_labels must be a 1D array."
                )

            if (
                self.current_mesh is not None
                and len(automatic_labels)
                != len(self.current_mesh.faces)
            ):
                raise ValueError(
                    "Stage 2 face_status_labels count does not "
                    "match the STL face count."
                )

            self._stage2_automatic_face_status_labels = (
                automatic_labels.copy()
            )

            # Create a row for every actual Stage 1 patch.
            self._initialize_patch_inspection(preserve=True)

            # Keep the patch-color view while the operator
            # inspects individual patches.
            self.viewer.show_surface_patches(
                self.current_mesh,
                self.current_stage1_result["patch_labels"],
                painting_catalogue=self._effective_geometry_groups() if self.current_stage1_result.get("report",{}).get("painting_geometry") else None,
            )
            self._sync_surface_selection_colors()

            self._update_viewer_display_unit()

            self.active_stage = STAGE_SURFACE_IDENTIFICATION
            self.stage_completed[
                STAGE_SURFACE_IDENTIFICATION
            ] = False

            self._set_patch_inspection_readonly(False)
            self._expand_patch_inspection_section()
            # This now rebuilds the result from the untouched
            # automatic baseline. Since no patches are inspected
            # yet, the automatic labels remain unchanged.
            self._apply_manual_patch_decisions()
            self._refresh_patch_progress()
            self._persist_patch_inspection()

            self._show_surface_identification_summary()
            self._finish_operation_ui(True)

            self.status_bar.showMessage(
                f"ASSIGN PAINTING AREA  |  SHIFT-CLICK SURFACES AND CHOOSE ROBOT 1, 2 OR 3"
            )

        except Exception as exc:
            traceback.print_exc()
            self._finish_operation_ui(False)

            QMessageBox.critical(
                self,
                "Surface Display Error",
                str(exc),
            )

    def _on_surface_identification_failed(self, error_message):
        self._finish_operation_ui(False)

        self.workflow_status_label.setText(
            "STATUS: PAINTING AREA PREPARATION FAILED"
        )

        QMessageBox.critical(
            self,
            "Surface Identification Error",
            error_message,
        )

    # ========================================================
    # STAGE 3 - SURFACE TYPE MAPPING
    # ========================================================

    def _build_face_surface_types(self):
        if self.current_stage1_result is None:
            return None

        patch_labels = np.asarray(
            self.current_stage1_result.get(
                "patch_labels",
                [],
            )
        )

        if (
            patch_labels.ndim != 1
            or len(patch_labels) != len(self.current_mesh.faces)
        ):
            return None

        report = self.current_stage1_result.get("report", {})

        segmentation = report.get(
            "surface_segmentation",
            {},
        )

        patches = segmentation.get("patches", [])

        if not patches:
            return None

        patch_type_map = {}

        for patch in patches:
            patch_id = patch.get("patch_id")

            classification = str(
                patch.get("classification", "unknown")
            ).lower()

            if "planar" in classification:
                patch_type_map[patch_id] = "planar"
            elif "curved" in classification:
                patch_type_map[patch_id] = "curved"
            else:
                patch_type_map[patch_id] = "unknown"

        face_types = np.full(
            len(patch_labels),
            "unknown",
            dtype="<U16",
        )

        for patch_id, classification in patch_type_map.items():
            try:
                numeric_patch_id = int(patch_id)
            except (TypeError, ValueError):
                continue

            face_types[
                patch_labels == numeric_patch_id
            ] = classification

        return face_types

    # ========================================================
    # STAGE 3 - SPRAY TRAJECTORY GENERATION
    # ========================================================

    def run_spray_trajectory(self, force=False):
        """Generate the first circular-footprint coverage trajectory."""
        if self.viewer.is_trajectory_playing():
            return

        if not self._source_unit_ready():
            QMessageBox.warning(
                self,
                "Coordinate Unit Required",
                "Select the actual coordinate unit for the STEP model first.",
            )
            return

        if self.current_stage2_result is None:
            QMessageBox.warning(
                self,
                "Stage 2 Required",
                "Run Surface Identification before "
                "generating a spray trajectory.",
            )
            return

        if not self._all_patches_inspected():
            QMessageBox.warning(
                self,
                "Patch Inspection Incomplete",
                "Every Patch must be marked Inspected "
                "before Stage 3 can run.",
            )
            return

        if (
            not force
            and self.stage_completed[STAGE_SPRAY_TRAJECTORY]
            and self._stage3_parameters_match()
        ):
            return

        # Ensure the final manual decisions are reflected
        # in the face labels passed to Stage 3.
        self._apply_manual_patch_decisions()
        self._persist_patch_inspection()

        parameters = self._get_current_spray_parameters()
        self.pending_stage3_parameters = parameters.copy()

        self._start_operation_ui(
            "SPRAY TRAJECTORY GENERATION"
        )

        self._worker = OperationWorker(
            execute_stage3,
            mesh=self.current_mesh,
            stl_path=self.current_stl_path,
            result_manager=self.result_manager,
            stage2_result=self.current_stage2_result,
            stage1_report=self.current_report,
            coordinate_unit=self.coordinate_unit,
            standoff_mm=parameters["standoff_mm"],
            sprayer_profile=parameters["sprayer_profile"],
            coating_process=parameters["coating_process"],
            product_transform=parameters["product_transform_4x4"],
        )

        self._worker.succeeded.connect(
            self._on_spray_trajectory_complete
        )
        self._worker.failed.connect(
            self._on_spray_trajectory_failed
        )
        self._worker.finished.connect(
            self._on_worker_thread_finished
        )

        self._worker.start()

    def _choose_interactive_paint_color(self):
        current = getattr(self.viewer, "_trajectory_paint_color_hex", None) or "#D95B43"
        selected = QColorDialog.getColor(QColor(current), self, "Select spray paint color")
        if not selected.isValid():
            return
        self.viewer._trajectory_paint_color_hex = selected.name().upper()
        self.interactive_paint_color_button.setStyleSheet(
            "QPushButton { color: %s; font-weight: 700; }"
            % self.viewer._trajectory_paint_color_hex
        )
        self.interactive_paint_color_button.setText(
            "PAINT COLOR  " + self.viewer._trajectory_paint_color_hex
        )
        self.viewer._interactive_refresh_recorded_paint_color()

    def _refresh_analysis_buttons(self):
        records = getattr(self.viewer, "_interactive_spray_records", []) or []
        enabled = self.active_stage == STAGE_SPRAY_SIMULATION and len(records) >= 2 and not self._operation_running
        # Readiness gates the actual planner, not clicking the analysis action.
        # A click before readiness queues the request and starts recovery.
        self.analyse_trajectory_button.setEnabled(enabled and self.selected_robot=="robot1")
        self.analyse_trajectory_2_button.setEnabled(enabled and self.selected_robot in ("robot1","robot2","robot3"))
        if hasattr(self, "analyse_trajectory_3_button"):
            self.analyse_trajectory_3_button.setEnabled(enabled and self.selected_robot in ("robot1","robot2","robot3"))
        if hasattr(self, "analyse_trajectory_4_button"):
            self.analyse_trajectory_4_button.setEnabled(enabled and self.selected_robot in ("robot1","robot2","robot3"))
        if hasattr(self, "analyse_trajectory_5_button"):
            self.analyse_trajectory_5_button.setEnabled(self.active_stage==STAGE_SPRAY_SIMULATION
                and self.current_mesh is not None and not self._operation_running
                and self.selected_robot in ("robot1","robot2","robot3"))
        if hasattr(self, "runtime_retry_button"):
            self.runtime_retry_button.setEnabled(not self._operation_running and not self._runtime_retry_busy)

    def set_runtime_retry_busy(self, busy):
        self._runtime_retry_busy = bool(busy)
        self.runtime_retry_button.setText("RETRYING…" if busy else "RETRY")
        self.runtime_retry_button.setVisible(busy or not (
            self._trajectory_runtime_ready and self._workspace_runtime_ready))
        self._refresh_analysis_buttons()

    def set_runtime_readiness(self, trajectory_ready, workspace_ready, trajectory_reason, workspace_reason):
        self._trajectory_runtime_ready = bool(trajectory_ready)
        self._workspace_runtime_ready = bool(workspace_ready)
        self._trajectory_runtime_reason = trajectory_reason
        self._workspace_runtime_reason = workspace_reason
        if trajectory_ready and workspace_ready:
            self.runtime_readiness_label.setText("MOVEIT: READY")
            self.runtime_readiness_label.setStyleSheet("color: #00E676; font-weight: bold;")
        else:
            self.runtime_readiness_label.setText(
                ("TRAJECTORY: READY" if trajectory_ready else "TRAJECTORY: " + trajectory_reason) +
                "\n" + ("STANDARD WAYPOINTS: READY" if workspace_ready else "STANDARD WAYPOINTS: " + workspace_reason))
            self.runtime_readiness_label.setStyleSheet("color: #FFD740;")
        self.runtime_readiness_label.setToolTip(
            "Read-only robot state and parameter checks; motion planning services are discovered, not executed.")
        recover_hint = "Click to prepare MoveIt and run analysis when ready. "
        self.analyse_trajectory_button.setToolTip(trajectory_reason if trajectory_ready else recover_hint+trajectory_reason)
        self.analyse_trajectory_2_button.setToolTip(recover_hint+trajectory_reason if not trajectory_ready else
            "Stationary product at current World X; remove proven geometric rejects only.")
        self.runtime_retry_button.setVisible(self._runtime_retry_busy or not (
            trajectory_ready and workspace_ready))
        self._refresh_analysis_buttons()

    def _analyse_fixed_x_trajectory(self, *, export_after=False):
        if self.selected_robot not in ("robot1","robot2","robot3"):
            QMessageBox.warning(self, "Analyse trajectory 2", "Fixed-X analysis supports Robot 1, 2 and 3.")
            return
        return self._analyse_interactive_trajectory(fixed_x=True, export_after=export_after)

    def _analyse_trajectory_3(self):
        if self.selected_robot not in ("robot1","robot2","robot3"):
            QMessageBox.warning(self,"Analyse Trajectory 3","Robot 1, 2 and 3 only.")
            return
        if self.selected_robot=="robot1" and (self._runtime_retry_busy or not self._trajectory_runtime_ready):
            QMessageBox.warning(self,"Analyse Trajectory 3",
                "Prepare the Robot 1 simulation with RETRY first, then run Analyse Trajectory 3.")
            return
        if QMessageBox.question(self,"Analyse Trajectory 3",
                f"Use the idle, dedicated {self.selected_robot} hardware-free or verified fake-hardware MoveIt planning runtime. "
                "The selected CAD collision object will be temporarily placed at each candidate X "
                "and its original scene placement restored. No robot or conveyor motion is requested. "
                "Results are independent stationary group preflights, not a combined execution plan. Continue?",
                QMessageBox.Yes | QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        return self._analyse_interactive_trajectory(fixed_x=True,search_x=True)

    def _merge_at4_trajectories(self):
        from core.at4_merge import merge_at4_pairs
        from ui.world_robot_settings import workspace_motion_settings
        if self._operation_running or self.selected_robot not in ("robot1","robot2","robot3"):
            return
        paths,_=QFileDialog.getOpenFileNames(self,"Select compensated AT4 CSV files (matching joint JSON required)",
                                            "","CSV (*.csv)")
        if not paths:
            return
        try:
            conveyor=workspace_motion_settings(self.world_robot_settings)["workspace_conveyor_speed_mm_s"]
        except Exception as exc:
            QMessageBox.warning(self,"Merge AT4 trajectories",str(exc)); return
        self._start_operation_ui("MERGE AT4 TRAJECTORIES")
        self._worker=OperationWorker(merge_at4_pairs,paths,conveyor,robot_name=self.selected_robot)
        self._worker.succeeded.connect(self._on_at4_merge_complete)
        self._worker.failed.connect(self._on_at4_merge_failed)
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _on_at4_merge_failed(self,message):
        self._finish_operation_ui(False)
        QMessageBox.warning(self,"Merge AT4 trajectories",message)

    def _on_at4_merge_complete(self,result):
        from core.at4_merge import save_merged_at4
        self._finish_operation_ui(True)
        lines=[f"{result['files']} files, {result['groups']} painting groups, {result['samples']} original samples.",
               f"Conveyor: {result['conveyor_mm_s']:.3f} mm/s; common clock: 0–{result['duration_s']:.6f}s.",
               "No transfer waypoints added. MoveGroup transfer planning is separate.",
               "Simulation-only painting data; transfers, approach and execution not validated."]
        for gap in result["gaps"]:
            lines.append(f"{gap['before']} → {gap['after']}: gap {gap['start_s']:.6f}–{gap['end_s']:.6f}s "
                         f"({gap['duration_s']:.6f}s)")
        if QMessageBox.question(self,"Merge AT4 trajectories","\n".join(lines)+"\n\nSave merged CSV and joints JSON?",
                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        path,_=QFileDialog.getSaveFileName(self,"Save merged AT4 CSV and joint JSON",
                                         f"{self.selected_robot}_conveyor_compensated_complete.csv","CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"): path+=".csv"
        try:
            csv_path,joint_path=save_merged_at4(path,result)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Merge AT4 trajectories",str(exc)); return
        QMessageBox.information(self,"Merged AT4 trajectories",f"CSV: {csv_path}\nJoint JSON: {joint_path}\n\n"
                                "Painting timestamps and joint samples preserved on the shared conveyor clock. "
                                "Only time gaps remain between groups; no transfer planning or execution authorization.")

    def _analyse_trajectory_5(self):
        from core.trajectory_5 import run_at5
        from core.trajectory_reachability import _unit_scale_to_meters
        from ui.world_robot_settings import _pose_matrix, workspace_motion_settings
        if self._operation_running or self.selected_robot not in ("robot1","robot2","robot3"):
            return
        if self.current_mesh is None:
            QMessageBox.warning(self,"AT5","Load the same product CAD and configure its pose first.")
            return
        paths,_=QFileDialog.getOpenFileNames(self,"Select AT4 compensated CSVs or one merged CSV (matching joint JSON required)",
                                            "","CSV (*.csv)")
        if not paths:return
        try:
            motion=workspace_motion_settings(self.world_robot_settings)
            base=self._get_selected_robot_product_transform()
            robot=_pose_matrix(self.world_robot_settings["robots"][self.selected_robot])
            scale=_unit_scale_to_meters(self.coordinate_unit)
            settings=dict(conveyor=motion["workspace_conveyor_speed_mm_s"]/1000.,
                current_x=float((robot@base)[0,3]),axis=(robot[:3,:3].T@np.array([1.,0.,0.])).tolist(),
                x_min=motion["workspace_x_min_m"],x_max=motion["workspace_x_max_m"])
            vertices=np.asarray(self.current_mesh.vertices,float).copy()*scale
            faces=np.asarray(self.current_mesh.faces,int).copy()
        except Exception as exc:
            QMessageBox.warning(self,"AT5",str(exc));return
        if QMessageBox.question(self,"AT5 — Conveyor-aware spray-off transfers",
                "Confirm these AT4 exports belong to the selected robot, product CAD and orientation. "
                "AT5 preserves painting samples and fixed World X timing, reconstructs painting under the AT4 "
                "simulation envelope (25 rad/s²) and checks actual live painting limits separately. "
                "Transfers use a 20 rad/s² simulation acceleration envelope; actual live limits are checked "
                "and reported separately. Live position, velocity, jerk and moving-product collision checks remain. "
                "The selected offline scene is temporarily updated and restored. "
                "The exported CSV has the AT4 columns plus spray_on; joint JSON also includes derivatives. "
                "Not controller-ready: initial approach, final stop, concurrent robots and runtime safety remain separate. "
                "No hardware or conveyor commands. Continue?",
                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:return
        self._at5_context=(self.current_mesh,self.selected_robot,base.copy(),scale,copy.deepcopy(motion),
                           robot.copy())
        self._reachability_stop_event=threading.Event()
        self._trajectory_3_running=True
        self._start_operation_ui(f"{self.selected_robot.upper()} — AT5 TRANSFERS")
        self.stop_analyse_trajectory_button.show()
        dialog=QDialog(self);dialog.setWindowTitle(f"{self.selected_robot} — AT5 moving transfer live log")
        dialog.resize(900,560);layout=QVBoxLayout(dialog)
        self._reachability_log_dialog=dialog
        self._at5_log_dialog=dialog
        self._at5_state_label=QLabel("AT5 RUNNING — checking moving product")
        self._at5_state_label.setStyleSheet("color: #FFD740; font-weight: bold; padding: 8px;")
        layout.addWidget(self._at5_state_label)
        self._flush_reachability_log()
        self._reachability_log_view=QPlainTextEdit();self._reachability_log_view.setReadOnly(True)
        layout.addWidget(self._reachability_log_view)
        cancel=QPushButton("STOP AT5 — NO EXPORT")
        self._at5_stop_button=cancel
        cancel.clicked.connect(self._request_stop_interactive_trajectory_analysis)
        layout.addWidget(cancel)
        self._at5_save_button=QPushButton("SAVE AT5 CSV + JOINT JSON")
        self._at5_save_button.hide()
        layout.addWidget(self._at5_save_button)
        dialog.show();dialog.raise_();dialog.activateWindow()
        worker=OperationWorker(run_at5,paths,vertices,faces,base,settings,
            self.project_root.parent/"reachability",robot_name=self.selected_robot,
            stop_event=self._reachability_stop_event,progress_callback=lambda message:worker.progress.emit(message))
        worker.progress.connect(self._append_reachability_log)
        worker.succeeded.connect(self._on_at5_complete)
        worker.failed.connect(self._on_at5_failed)
        worker.finished.connect(self._on_worker_thread_finished)
        if self.selected_robot=="robot1":
            self._at5_pending_worker=worker
            self._at5_state_label.setText("AT5 PREPARING — verifying Robot 1 MoveIt")
            self._append_reachability_log("[MOVEIT] Preparing or verifying the dedicated Robot 1 simulation automatically.")
            self.runtime_recovery_requested.emit("at5")
        else:
            self._worker=worker
            worker.start()

    def _at5_runtime_finished(self,result):
        """Start the exact selected CSV job only after fresh Robot 1 readiness."""
        worker=self._at5_pending_worker
        if worker is None:
            return
        self._at5_pending_worker=None
        event=self._reachability_stop_event
        if event is None or event.is_set():
            worker.deleteLater()
            self._on_at5_failed("AT5 cancelled during MoveIt preparation; no export.")
            return
        if result.get("trajectory_ready") is not True:
            reason=result.get("trajectory_reason","MoveIt readiness not verified.")
            worker.deleteLater()
            self._on_at5_failed(reason)
            return
        self._at5_state_label.setText("AT5 RUNNING — checking moving product")
        self._append_reachability_log("[MOVEIT] READY: "+result.get("trajectory_reason","Robot 1 ready"))
        self._worker=worker
        worker.start()

    def _set_at5_terminal_status(self,success):
        dialog=self._at5_log_dialog
        self._at5_state_label.setText("AT5 PASSED — SIMULATION COMPLETE" if success else "AT5 FAILED / CANCELLED — NO EXPORT")
        self._at5_state_label.setStyleSheet(
            "color: #00E676; font-weight: bold; padding: 8px;" if success
            else "color: #FF5252; font-weight: bold; padding: 8px;")
        self._at5_stop_button.clicked.disconnect(self._request_stop_interactive_trajectory_analysis)
        self._at5_stop_button.setText("CLOSE LOG")
        self._at5_stop_button.setEnabled(True)
        self._at5_stop_button.clicked.connect(dialog.accept)
        dialog.setWindowTitle("AT5 PASSED — simulation complete" if success else "AT5 FAILED — no complete export")
        self.status_bar.showMessage("AT5 PASSED — SIMULATION COMPLETE" if success else "AT5 FAILED / CANCELLED — NO EXPORT")
        self._flush_reachability_log()
        dialog.show();dialog.raise_();dialog.activateWindow()
        return dialog

    def _on_at5_failed(self,message):
        self._append_reachability_log("[AT5 FAILED] "+message)
        self._finish_operation_ui(False)
        parent=self._set_at5_terminal_status(False)
        QMessageBox.warning(parent,"AT5 — no complete export",message)

    def _on_at5_complete(self,result):
        from core.trajectory_5 import save_at5_exports
        from core.trajectory_reachability import _unit_scale_to_meters
        from ui.world_robot_settings import _pose_matrix,workspace_motion_settings
        try:
            mesh,robot,base,scale,motion,robot_pose=self._at5_context
            if (self._reachability_stop_event is not None and self._reachability_stop_event.is_set()):
                raise ValueError("AT5 cancelled; no export.")
            if (mesh is not self.current_mesh or robot!=self.selected_robot or robot!=result["robot_name"]
                    or not np.array_equal(base,self._get_selected_robot_product_transform())
                    or not np.array_equal(robot_pose,_pose_matrix(self.world_robot_settings["robots"][robot]))
                    or scale!=_unit_scale_to_meters(self.coordinate_unit)
                    or motion!=workspace_motion_settings(self.world_robot_settings)):
                raise ValueError("Robot, product pose or conveyor settings changed; no AT5 export.")
        except Exception as exc:
            self._on_at5_failed(str(exc));return
        self._finish_operation_ui(True)
        summary=(f"{result['groups']} painting groups, {result['transfers']} spray-off transfers, "
                 f"{result['samples']} samples; fixed clock {result['duration_s']:.3f}s.\n"
                 "Complete sampled single-robot simulation only. Initial approach, final stop and "
                 "simultaneous robot motion not certified. No controller-ready plan.")
        if result["painting_live_limit_failures"]:
            summary+="\nPainting groups exceeding live dynamics: "+", ".join(result["painting_live_limit_failures"])+". Simulation envelope only."
        if result["transfer_live_limit_failures"]:
            summary+="\nTransfers exceeding live dynamics: "+", ".join(result["transfer_live_limit_failures"])+". 20 rad/s² simulation only; do not execute."
        self._append_reachability_log("[AT5 PASSED] "+summary)
        parent=self._set_at5_terminal_status(True)
        button=self._at5_save_button
        state_label=self._at5_state_label
        log_view=self._reachability_log_view
        # Capture the completed result and its dialog; a later analysis
        # cannot redirect an older log's Save button to a different result.
        def save():
            if self._operation_running:
                QMessageBox.warning(parent,"AT5 — save later","Finish the current analysis before saving this completed result.")
                return
            if (mesh is not self.current_mesh or robot!=self.selected_robot
                    or not np.array_equal(base,self._get_selected_robot_product_transform())
                    or not np.array_equal(robot_pose,_pose_matrix(self.world_robot_settings["robots"][robot]))
                    or scale!=_unit_scale_to_meters(self.coordinate_unit)
                    or motion!=workspace_motion_settings(self.world_robot_settings)):
                QMessageBox.warning(parent,"AT5 — result settings changed","Restore the analysed robot, product and conveyor settings before saving.")
                return
            filename=f"{robot}_at5_complete.csv"
            if result["painting_live_limit_failures"] or result["transfer_live_limit_failures"]:
                filename=f"{robot}_at5_simulation_only.csv"
                QMessageBox.warning(parent,"AT5 — simulation-only dynamics",summary)
            path,_=QFileDialog.getSaveFileName(parent,"AT5 passed — save complete simulation CSV and joint JSON",
                filename,"CSV (*.csv)")
            if not path:
                state_label.setText("AT5 PASSED — NOT SAVED; click SAVE AT5 CSV + JOINT JSON")
                return
            if not path.lower().endswith(".csv"):path+=".csv"
            try:
                csv_path,joint_path=save_at5_exports(path,result)
            except (OSError,ValueError) as exc:
                state_label.setText("AT5 PASSED — EXPORT FAILED; retry SAVE")
                QMessageBox.warning(parent,"AT5 export failed",str(exc));return
            state_label.setText("AT5 PASSED — CSV AND JOINT JSON SAVED")
            self.status_bar.showMessage("AT5 COMPLETE — SIMULATION FILES SAVED")
            log_view.appendPlainText(f"[AT5 EXPORT] CSV: {csv_path}\nJoint JSON: {joint_path}")
            scrollbar=log_view.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
            QMessageBox.information(parent,"AT5 simulation export",summary+f"\n\nCSV: {csv_path}\nJoint JSON: {joint_path}")
        button.clicked.connect(save)
        button.show()
        save()

    def _analyse_trajectory_4(self, *, export_directory=None):
        from core.trajectory_4 import run_at4
        from core.trajectory_reachability import _unit_scale_to_meters
        from core.conveyor_group_report import unsupported_moving_route
        from ui.world_robot_settings import _pose_matrix, workspace_motion_settings
        if (self._operation_running or self.selected_robot not in ("robot1","robot2","robot3") or self.current_mesh is None
                or self.active_stage!=STAGE_SPRAY_SIMULATION):
            return
        state=getattr(self,"_confirmed_x_export_state",None)
        if not (state and state["mesh"] is self.current_mesh and
                state["snapshot"]==self._confirmed_x_snapshot()):
            QMessageBox.warning(self,"Analyse Trajectory 4",
                "Save ATX groups, finish spray path and run complete Analyse Trajectory 2 first. AT4 needs the ATX timing and solved joints.")
            return
        if self.selected_robot=="robot1" and (self._runtime_retry_busy or not self._trajectory_runtime_ready):
            QMessageBox.warning(self,"Analyse Trajectory 4","Prepare the dedicated Robot 1 simulation with RETRY first.")
            return
        try:
            records=self.viewer._interactive_spray_records
            if not records or not all(all(key in r for key in ("_atx_target_speed_mm_s","_atx_end_x_m",
                    "_atx_window_s","_atx_painting_time_s")) for r in records):
                raise ValueError("AT4 is now ATX conveyor compensation only. Save ATX groups, finish spray path and run AT2 first.")
            reason=unsupported_moving_route(records)
            if reason: raise ValueError(reason)
            motion=workspace_motion_settings(self.world_robot_settings)
            base=self._get_selected_robot_product_transform()
            robot=_pose_matrix(self.world_robot_settings["robots"][self.selected_robot])
            scale=_unit_scale_to_meters(self.coordinate_unit)
            settings=dict(conveyor=motion["workspace_conveyor_speed_mm_s"]/1000.,
                current_x=float((robot@base)[0,3]),axis=robot[:3,:3].T@np.array([1.,0.,0.]),
                x_min=motion["workspace_x_min_m"],x_max=motion["workspace_x_max_m"],
                paint_speed=float(self.robot_settings["at2_max_paint_speed_mm_s"])/1000.,
                atx_min_speed=float(self.robot_settings["at2_min_paint_speed_mm_s"])/1000.,
                nominal_mm=float(self.sprayer_profile["standoff_mm"]),scale=scale,
                velocity_scale=1.,acceleration_scale=1.)
            groups=copy.deepcopy(state["report"]["groups"])
            vertices=np.asarray(self.current_mesh.vertices,float).copy()*scale
            faces=np.asarray(self.current_mesh.faces,int).copy()
        except Exception as exc:
            QMessageBox.warning(self,"Analyse Trajectory 4",str(exc)); return
        if QMessageBox.question(self,"Analyse Trajectory 4",
                f"Plan using configured conveyor {settings['conveyor']*1000:.3f} mm/s and "
                f"painting maximum {settings['paint_speed']*1000:.3f} mm/s. "
                "ATX painting starts, speed and assigned time are fixed. Apply conveyor displacement directly to AT2 poses, "
                "solve smooth joints using 100% of live MoveIt velocity limits and a 25 rad/s² simulation-only acceleration limit. Physical controller limits remain unchanged. No X or speed search. "
                "Validate only the assigned painting windows. Approach, inter-group transfers and stopping are excluded and require a separate execution preflight. "
                "The idle, verified simulation scene will be temporarily updated for each collision sample. "
                "No hardware or conveyor commands. Output is a timed painting-only CSV, matching solved joint JSON and diagnostic CSV with independent groups, not a controller-ready plan. "
                + (f"If every stroke passes, save the {self.selected_robot}_conveyor_compensated CSV/JSON pair and analysis CSV in {export_directory}. "
                   if export_directory is not None else "")
                + "Continue?",
                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        snapshot=self._confirmed_x_snapshot()
        mesh=self.current_mesh
        self._reachability_stop_event=threading.Event()
        self._trajectory_3_running=True
        for button in (self.analyse_trajectory_button,self.analyse_trajectory_2_button,
                       self.analyse_trajectory_3_button,self.analyse_trajectory_4_button):
            button.hide()
        self.stop_analyse_trajectory_button.show()
        self.stop_analyse_trajectory_button.setEnabled(True)
        self._start_operation_ui(f"{self.selected_robot.upper()} — ANALYSE TRAJECTORY 4")
        dialog=QDialog(self); dialog.setWindowTitle(f"{self.selected_robot} — AT4 moving conveyor live log")
        dialog.resize(900,560); layout=QVBoxLayout(dialog)
        self._reachability_log_dialog=dialog
        self._flush_reachability_log()
        self._reachability_log_view=QPlainTextEdit()
        self._reachability_log_view.setReadOnly(True); layout.addWidget(self._reachability_log_view)
        dialog.show()
        self._at4_context=(mesh,snapshot,motion,export_directory)
        self._worker=OperationWorker(run_at4,groups,vertices,faces,base,settings,
            self.project_root.parent/"reachability",stop_event=self._reachability_stop_event,robot_name=self.selected_robot,
            progress_callback=lambda message:self._worker.progress.emit(message))
        self._worker.progress.connect(self._append_reachability_log)
        self._worker.succeeded.connect(self._on_at4_complete)
        self._worker.failed.connect(self._on_at4_failed)
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _on_at4_failed(self,message):
        self._append_reachability_log("[AT4 FAILED] "+message)
        self._finish_operation_ui(False)
        QMessageBox.warning(self,"Analyse Trajectory 4",message)

    def _on_at4_complete(self,result):
        from core.trajectory_4 import save_at4_exports
        from ui.world_robot_settings import workspace_motion_settings
        mesh,snapshot,motion,export_directory=self._at4_context
        try:
            if self._reachability_stop_event is not None and self._reachability_stop_event.is_set():
                raise ValueError("AT4 cancelled; no export.")
            if (mesh is not self.current_mesh or snapshot!=self._confirmed_x_snapshot()
                    or motion!=workspace_motion_settings(self.world_robot_settings)):
                raise ValueError("Route, pose or settings changed during AT4; no export.")
            lines=["Complete sampled painting-only simulation validation. All source strokes included.",
                   "Independent groups; approach, inter-group transfers and stopping NOT validated.",
                   "Not controller-ready; separate execution preflight required."]
            if result["phases"]:
                lines.append(f"First painting starts at product World X: {result['phases'][0]['start_x_m']:.6f} m "
                             "(ATX painting window; not a robot approach instruction).")
            for p in result["phases"]:
                label=f"Group {p['group']} stroke {p['stroke']}" if p["phase"]=="PAINT" else "Spray OFF transfer"
                lines.append(f"{label}: {p['start_s']:.3f}–{p['end_s']:.3f}s; "
                    f"X {p['start_x_m']:.6f}–{p['end_x_m']:.6f}m; target {p['target_mm_s']:.1f} mm/s")
            self._append_reachability_log("\n".join(lines))
            self._finish_operation_ui(True)
            if export_directory is not None:
                path=Path(export_directory)/f"{self.selected_robot}_conveyor_compensated.csv"
            else:
                path,_=QFileDialog.getSaveFileName(self,
                    "AT4 passed — save conveyor-compensated CSV and joints JSON",
                    f"{self.selected_robot}_conveyor_compensated.csv","CSV (*.csv)")
                if not path:
                    return
                if not path.lower().endswith(".csv"): path+=".csv"
            try:
                csv_path,joint_path,analysis_path=save_at4_exports(path,result)
            except (OSError,ValueError) as exc:
                self._append_reachability_log("[AT4 EXPORT FAILED] "+str(exc))
                QMessageBox.warning(self,"AT4 passed — export failed",str(exc))
                return
            message=(f"Conveyor-compensated waypoints: {csv_path}\n"
                     f"Compensated solved joints: {joint_path}\n"
                     f"Detailed analysis: {analysis_path}\n\n"
                     "All source strokes passed sampled moving-conveyor painting validation. "
                     "These independent group paths are simulation-only. "
                     "Approach, inter-group transfers and stopping require separate execution preflight. "
                     "No controller-ready .plan.json was created.")
            self._append_reachability_log("[AT4 EXPORT] "+message)
            QMessageBox.information(self,"Conveyor-compensated export",message)
        except Exception as exc:
            self._on_at4_failed(str(exc))

    def _resume_fixed_x_preparation(self):
        worker = self.sender()
        if worker is not self._worker:
            return
        mesh, unit, digest, export_after = self._at2_preparation_context
        self._worker = None
        self._finish_operation_ui(not hasattr(worker, "error"))
        if hasattr(worker, "error"):
            QMessageBox.warning(self, "Analyse trajectory 2", worker.error)
            return
        try:
            if (self.current_mesh is not mesh or self.coordinate_unit != unit
                    or self.selected_robot not in ("robot1","robot2","robot3")
                    or self._confirmed_x_snapshot() != (worker.result[3], *digest[1:])):
                raise ValueError("Route, product or settings changed during preparation; run AT2 again.")
        except Exception as exc:
            QMessageBox.warning(self, "Analyse trajectory 2", str(exc))
            return
        self._analyse_interactive_trajectory(fixed_x=True, export_after=export_after,
                                             _prepared=worker.result)

    def _analyse_interactive_trajectory(self, *, fixed_x=False, export_after=False, search_x=False, _prepared=None):
        """Run left-arm reachability using the active Robot Settings coordinate frame."""
        if (
            self._operation_running
            or self.active_stage != STAGE_SPRAY_SIMULATION
            or self.current_mesh is None
        ):
            return

        if self.selected_robot in ("robot2","robot3") and not fixed_x:
            QMessageBox.warning(self,"Analyse trajectory",f"Use {self.selected_robot.upper()} stationary AT2 or AT3, followed by AT4.")
            return
        source = getattr(self.viewer, "_interactive_spray_records", []) or []
        records = _prepared[0] if _prepared is not None else source
        from core.standard_drafts import has_standard_drafts
        if has_standard_drafts(records) or any("_atx_sparse_control_id" in r or r.get("_atx_side_edited") for r in records):
            QMessageBox.warning(self,"Analyse trajectory","Finish Spray Path before analysing standard or edited side waypoints.")
            return
        if len(records) < 2:
            QMessageBox.warning(
                self,
                "Analyse trajectory",
                "Record at least two spray points before running reachability analysis.",
            )
            return
        if not self._source_unit_ready():
            QMessageBox.warning(
                self,
                "Coordinate unit required",
                "Select the actual product coordinate unit before analysing the trajectory.",
            )
            return
        if self.selected_robot=="robot1" and (self._runtime_retry_busy or not self._trajectory_runtime_ready):
            self.runtime_recovery_requested.emit("fixed_x_export" if fixed_x and export_after else
                                                 "fixed_x" if fixed_x else "trajectory")
            return

        if fixed_x and not search_x and _prepared is None:
            # Own an independent snapshot before letting the event loop run.
            # Numerical route review then runs outside the GUI thread.
            from core.ui_analysis_preparation import prepare_fixed_x_records
            try:
                digest = self._confirmed_x_snapshot(route_digest="")
                snapshot = copy.deepcopy(source)
                mesh, unit = self.current_mesh, self.coordinate_unit
            except Exception as exc:
                QMessageBox.warning(self, "Analyse trajectory 2", str(exc))
                return
            self._start_operation_ui("AT2 — PREPARING WAYPOINTS")
            worker = OperationWorker(prepare_fixed_x_records, snapshot, unit)
            worker.capture_result = True
            self._at2_preparation_context = (mesh, unit, digest, export_after)
            worker.finished.connect(self._resume_fixed_x_preparation)
            self._worker = worker
            worker.start()
            return
        if _prepared is None:
            records = copy.deepcopy(records)

        try:
            product_transform = self.viewer.get_product_transform().copy()
            robot_product_transform = self._get_selected_robot_product_transform()
            robot_name = self.selected_robot
            from ui.world_robot_settings import _pose_matrix, workspace_motion_settings
            conveyor_settings = workspace_motion_settings(self.world_robot_settings)
            world_robot = _pose_matrix(self.world_robot_settings["robots"][robot_name])
            world_product = world_robot @ robot_product_transform
            world_x_robot_direction = world_robot[:3, :3].T @ np.array([1., 0., 0.])
            product_world_x_m = float(world_product[0, 3])
            reachability_dir = self.project_root.parent / "reachability"
            if not (reachability_dir / "Main.py").is_file():
                raise FileNotFoundError(
                    f"Reachability/Main.py was not found: {reachability_dir / 'Main.py'}"
                )
        except Exception as exc:
            QMessageBox.critical(self, "Analyse trajectory", str(exc))
            return

        from core.confirmed_world_x import FIELD,confirmed_x
        from core.trajectory_x_search import ordered_groups
        has_confirmed=any(FIELD in r for r in records)
        if has_confirmed and not fixed_x:
            QMessageBox.warning(self,"Confirmed World X",
                "This route has confirmed group positions. Use Analyse Trajectory 2 or 3. "
                "The legacy single-pose/conveyor analysis does not certify independent X positions.")
            return
        grouped_x=bool(fixed_x and (has_confirmed or robot_name in ("robot2","robot3")))
        if grouped_x:
            try:
                for key,rows in ordered_groups(records).items():
                    if key[0]=="surface" and any("_standard_recommended_world_x_m" in r for r in rows) and not all(FIELD in r for r in rows):
                        raise ValueError("A standard surface group has no confirmed X. Regenerate it and confirm the position.")
                    confirmed_x(rows,product_world_x_m)
            except ValueError as exc:
                QMessageBox.warning(self,"Confirmed World X",str(exc)); return
            if not search_x and QMessageBox.question(self,"Analyse Trajectory 2 — confirmed group X",
                    f"Validate each group independently at its confirmed X in the dedicated {robot_name} simulation. "
                    "The collision object is temporarily repositioned, then restored. No robot or conveyor motion. Continue?",
                    QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
        grouped_analysis=search_x or grouped_x
        recommendations=sorted({float(r["_standard_recommended_world_x_m"]) for r in records
                                if r.get("_standard_recommended_world_x_m") is not None})
        if fixed_x and not grouped_x and recommendations:
            QMessageBox.warning(self,"Confirm group positions",
                "This route was generated before per-group confirmation. Regenerate Standard Waypoints, confirm each group X, and Finish Spray Path.")
            return

        conveyor_mode = not fixed_x and QMessageBox.question(
            self, "Conveyor-aware painting waypoints",
            f"Also generate timed painting waypoints at the configured conveyor speed of {conveyor_settings['workspace_conveyor_speed_mm_s']:g} mm/s? "
            "At zero speed the product stays at its configured X. The original static analysis remains unchanged. "
            "If the current X fails, an earlier entry is searched for a future valve only. "
            "Failed groups may try surface-preserving replacement poses with up to 10° spray-axis tilt. "
            "The moving CSV is a planning preview, not an execution file.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        ) == QMessageBox.Yes

        fixed_x_max_tilt_deg = 10.
        if fixed_x:
            # Repeats are materialized before solving, not at joint export.
            # Legacy explicit OFF rows remain blocked.
            from core.conveyor_group_report import fixed_x_repeat_groups
            try:
                if _prepared is None:
                    repeat_groups = fixed_x_repeat_groups(records)
                    if any(not bool(r.get("spray_on", int(r.get("stroke_id",0)) >= 0)) for r in records):
                        raise ValueError("Use implicit spray-off transfers, not explicit OFF rows.")
                    needs_repeats = any(count > 1 for count, _ in repeat_groups)
                else:
                    needs_repeats = _prepared[2]
            except ValueError as exc:
                QMessageBox.warning(self, "Analyse trajectory 2", str(exc))
                return
            # A legacy/mixed pose-only CSV or edited route can lack hole
            # provenance. Do not infer hole method from a short gap alone.
            # Confirm whole groups on the analysis copy only, so cancellation
            # or failure cannot modify the active route.
            from core.trajectory_reachability import fixed_x_hole_review
            try:
                review = _prepared[1] if _prepared is not None else fixed_x_hole_review(records, self.coordinate_unit)
            except ValueError as exc:
                QMessageBox.warning(self, "Analyse trajectory 2", str(exc))
                return
            for group, short_rows in review.items():
                first, gap = short_rows[0]
                answer = QMessageBox.question(
                    self, "Confirm hole-method group",
                    f"Group {group}: waypoint {first} has a recorded axial gap of {gap:.3f} mm. "
                    f"{len(short_rows)} waypoint(s) in this group lack a recognized hole-method tag "
                    "and are below the 50 mm surface-painting minimum.\n\n"
                    "Is this ENTIRE group a genuine hole-method insertion trajectory? "
                    "Choose Yes only for hole-method groups, not ordinary surface painting. "
                    "Confirmed hole poses will keep their positions and still undergo collision and joint-limit checks. "
                    "For a mixed group, separate the hole and surface paths first.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    QMessageBox.warning(self, "Analyse trajectory 2",
                        f"Group {group} was not confirmed as hole method. Surface-painting distance limits remain active.")
                    return
                for record in records:
                    if int(record.get("group_id", int(record.get("stroke_id", 0))+1)) == group:
                        record["_hole_route"] = True
                        record["surface_point_source"] = "HOLE_INSERTION_PLANE"
        configured_tilt = fixed_x_tilt_limit(self.robot_settings) if fixed_x else 10.
        if fixed_x and configured_tilt > 10.:
            # Persist the ceiling, but approval to use it applies only to
            # this run. Other planners keep their original tilt limits.
            if QMessageBox.question(
                self, "Optional expanded spray-axis tilt",
                f"Use up to {configured_tilt:.1f}° tilt for surface-painting corrections in this analysis? "
                "The default is 10°. Standoff limits, the intended surface hit, "
                "joint limits and collision checks remain unchanged. "
                "Review coating quality before using a wider tilt on hardware. "
                "Hole-method poses are not tilted.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) == QMessageBox.Yes:
                fixed_x_max_tilt_deg = configured_tilt
        search_kwargs={}
        analysis_function=analyze_interactive_trajectory
        if grouped_analysis:
            try:
                from core.trajectory_x_search import search, cad_signature
                factor=float(MM_PER_UNIT[self.coordinate_unit])
                vertices=np.asarray(self.current_mesh.vertices,float).copy()*factor
                faces=np.asarray(self.current_mesh.faces,int).copy()
                labels=np.asarray(self.current_stage1_result["patch_labels"],int)
                allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
                profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
                footprint=_calculate_spray_footprint(profile,float(profile["standoff_mm"]))
                profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
                # Match the archive's JSON representation exactly.
                profile=json.loads(json.dumps(profile,allow_nan=False))
                search_kwargs["search_context"]=dict(vertices_m=vertices*.001,faces=faces,
                    cad_sha256=cad_signature(vertices,faces,labels,allowed),
                    world_product=world_product.copy(),world_robot=world_robot.copy(),
                    profile=profile,spacing=float(self.robot_settings["waypoint_spacing_mm"]),
                    tilt=configured_tilt,motion=conveyor_settings)
                analysis_function=search
                search_kwargs.update(confirmed_only=not search_x,retain_jobs=grouped_x)
            except Exception as exc:
                QMessageBox.warning(self,"Analyse Trajectory 3",str(exc))
                return
        if fixed_x:
            from core.trajectory_repeats import materialize_repeats
            try:
                records, repeated = materialize_repeats(records) if needs_repeats else (records, {})
                if repeated:
                    editor_records, _ = materialize_repeats(self.viewer._interactive_spray_records)
            except (ValueError, TypeError, KeyError) as exc:
                QMessageBox.warning(self, "Analyse trajectory 2", str(exc))
                return
            if repeated:
                # Commit the expanded Cartesian route before capturing the
                # analysis snapshot. Never repeat the solved joint path later.
                self.viewer._interactive_spray_records = editor_records
                self.viewer._interactive_route_control_groups = {}
                self.viewer._interactive_pending_control_group_ids = set()
                self.viewer._interactive_selected_control_group_id = None
                self.viewer._interactive_recorded_replay_timing = None
                self.viewer.clear_transfer_previews(render=False)
                self.viewer._refresh_interactive_recorded_path_actor()
                self._refresh_recorded_spray_path_panel()
                self.status_bar.showMessage("Repeat rounds expanded into one continuous IK route per group.")
        self._confirmed_x_export_state=None
        self._confirmed_x_grouped_running=grouped_x
        self._confirmed_x_search_running=search_x
        self._confirmed_x_run_snapshot=None
        self._reachability_fixed_x_tilt_setting = configured_tilt
        self._fixed_x_export_state = None
        self._fixed_x_export_requested = fixed_x
        self._conveyor_export_requested = conveyor_mode
        self._conveyor_export_state = None
        if conveyor_mode or fixed_x:
            from core.conveyor_group_report import unsupported_moving_route, route_signature
            reason = unsupported_moving_route(records) if conveyor_mode else None
            if reason:
                QMessageBox.warning(self,"Conveyor analysis",reason)
                return
            self._reachability_route_signature = route_signature(
                self.viewer._interactive_spray_records if fixed_x else records)
            self._reachability_mesh_snapshot = self.current_mesh
            if grouped_x:
                self._confirmed_x_run_snapshot=self._confirmed_x_snapshot(route_digest=self._reachability_route_signature)
        self._reachability_motion_snapshot = self._conveyor_motion_settings_snapshot()

        self._reachability_input_snapshot = [
            {
                "nozzle_point_product": np.asarray(
                    record["nozzle_point_product"], dtype=np.float64
                ).copy(),
                "quaternion_product_xyzw": np.asarray(
                    record["quaternion_product_xyzw"], dtype=np.float64
                ).copy(),
                "group_id": int(record.get("group_id", 1)),
            }
            for record in records
        ]
        self._reachability_transform_snapshot = product_transform.copy()
        self._reachability_robot_transform_snapshot = robot_product_transform.copy()
        self._reachability_robot_name_snapshot = robot_name

        self._export_after_fixed_x_analysis = bool(fixed_x and export_after)
        self._trajectory_3_running=grouped_analysis
        self._reachability_stop_event = threading.Event()
        self.analyse_trajectory_button.hide()
        self.analyse_trajectory_2_button.hide()
        self.analyse_trajectory_3_button.hide()
        self.analyse_trajectory_4_button.hide()
        self.stop_analyse_trajectory_button.show()
        self.stop_analyse_trajectory_button.setEnabled(True)

        self._start_operation_ui(
            f"{robot_name.upper()} " + ("ANALYSE TRAJECTORY 3 — WORLD X SEARCH" if search_x else "FIXED-X TRAJECTORY ANALYSIS" if fixed_x else "LEFT ARM REACHABILITY ANALYSIS")
        )

        # Display subprocess output in a dedicated live console window.
        self._reachability_log_dialog = QDialog(self)
        self._reachability_log_dialog.setWindowTitle(
            f"{robot_name.upper()} REACHABILITY - LIVE LOG"
        )
        self._reachability_log_dialog.resize(900, 560)
        log_layout = QVBoxLayout(self._reachability_log_dialog)
        log_heading = QLabel(
            f"{robot_name.upper()} LEFT ARM REACHABILITY PROCESS"
        )
        log_heading.setStyleSheet("color: #00E5FF; font-weight: 800;")
        log_layout.addWidget(log_heading)
        self._flush_reachability_log()
        self._reachability_log_view = QPlainTextEdit()
        self._reachability_log_view.setReadOnly(True)
        self._reachability_log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._reachability_log_view.setStyleSheet(
            "QPlainTextEdit { background: #071018; color: #B8E6C1; "
            "font-family: monospace; font-size: 9pt; border: 1px solid #294454; }"
        )
        log_layout.addWidget(self._reachability_log_view)
        self._reachability_log_view.appendPlainText(
            f"[CONTROL STATION] Starting {robot_name.upper()} left-arm reachability analysis..."
        )
        if fixed_x and repeated:
            for gid, (rounds, count) in repeated.items():
                self._reachability_log_view.appendPlainText(
                    f"[REPEAT] Group {gid}: {rounds} rounds, {count} source waypoints; one continuous stroke.")
        self._reachability_log_dialog.show()
        self._reachability_log_dialog.raise_()
        self._reachability_log_dialog.activateWindow()

        motion = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        self._worker = OperationWorker(
            analysis_function,
            records,
            product_transform,
            self.coordinate_unit,
            str(reachability_dir),
            robot_product_transform=robot_product_transform,
            robot_name=robot_name,
            working_distance_mm=float(self.sprayer_profile["standoff_mm"]),
            product_world_x_m=product_world_x_m,
            world_x_robot_direction=world_x_robot_direction,
            conveyor_paint_speed_mm_s=(float(self.robot_settings["painting_speed_mm_s"])
                                        if conveyor_mode else None),
            conveyor_spacing_mm=(float(self.robot_settings["waypoint_spacing_mm"])
                                 if conveyor_mode else None),
            conveyor_speed_mm_s=conveyor_settings["workspace_conveyor_speed_mm_s"] if conveyor_mode else None,
            conveyor_x_min_m=conveyor_settings["workspace_x_min_m"] if conveyor_mode else None,
            conveyor_x_max_m=conveyor_settings["workspace_x_max_m"] if conveyor_mode else None,
            conveyor_resolution_mm=conveyor_settings["workspace_x_resolution_mm"] if conveyor_mode else None,
            progress_callback=lambda message: self._worker.progress.emit(message),
            stop_event=self._reachability_stop_event,
            fixed_x_filter=fixed_x,
            fixed_x_max_tilt_deg=fixed_x_max_tilt_deg,
            fixed_x_paint_speed_mm_s=(float(self.robot_settings["at2_max_paint_speed_mm_s" if not search_x else "painting_speed_mm_s"]) if fixed_x else None),
            fixed_x_min_paint_speed_mm_s=(float(self.robot_settings["at2_min_paint_speed_mm_s"]) if fixed_x and not search_x else None),
            fixed_x_velocity_scale=motion.value("painting_motion/velocity_scale",1.),
            fixed_x_acceleration_scale=motion.value("painting_motion/acceleration_scale",.8),
            fixed_x_candidate_cache=(getattr(self,"_fixed_x_candidate_cache",None)
                if fixed_x and getattr(self,"_fixed_x_cache_mesh",None) is self.current_mesh else None),
            **search_kwargs,
        )
        self._worker.progress.connect(self._append_reachability_log)
        self._worker.succeeded.connect(
            self._on_confirmed_x_complete if grouped_x else self._on_trajectory_3_complete if search_x else self._on_interactive_reachability_complete
        )
        self._worker.failed.connect(
            self._on_interactive_reachability_failed
        )
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _on_confirmed_x_complete(self,result):
        from core.confirmed_world_x import FIELD
        from core.trajectory_x_search import ordered_groups
        try:
            if (self.current_mesh is not self._reachability_mesh_snapshot or
                    self._confirmed_x_snapshot()!=self._confirmed_x_run_snapshot):
                raise ValueError("Route, confirmed X, pose or settings changed; results discarded.")
            groups=result["groups"]
            records=copy.deepcopy(self.viewer._interactive_spray_records)
            source_groups=ordered_groups(records)
            live_groups={}
            for r in records:
                key=next(iter(ordered_groups([r])))
                live_groups.setdefault(key,[]).append(r)
            moving=any(g.get("preflight_scope")=="MOVING_SIDE_POSE_PREFLIGHT" for g in groups)
            lines=["Independent group preflights; no combined conveyor schedule." if moving else
                   "Independent stationary group preflights; no combined conveyor schedule."]
            for g in groups:
                chosen=g["selected_x_m"]
                key=(g["kind"],g["archive_id"],g["group_id"])
                source_rows=source_groups.get(key,[])
                source=source_rows[0].get("_atx_side_source_group") if source_rows else None
                label=(f"Side surface group {source} / stroke {g['group_id']}" if source is not None else f"Group {g['group_id']}")
                if source is not None:
                    lines.append(f"  Selected side area: {source_rows[0].get('_atx_side_area_start_x_m',g['confirmed_x_m']):.6f}–"
                        f"{source_rows[0].get('_atx_side_area_end_x_m',g['confirmed_x_m']):.6f} m; independent stroke slot follows.")
                lines.append(f"{label}: confirmed X={g['confirmed_x_m']:.6f} m; "
                    +(("MOVING SIDE POSE PREFLIGHT PASSED — AT4 required" if g.get("preflight_scope")=="MOVING_SIDE_POSE_PREFLIGHT"
                       else f"FULL PREFLIGHT PASSED at {chosen:.6f} m") if chosen is not None else
                      "NOT FULLY VALIDATED — retained for AT3/reanalysis"))
                for a in g["attempts"]:
                    lines.append(f"  X={a['x_m']:.6f} m: {a['pass_count']}/{g['waypoints']} planned; "
                        +("PASS" if a["passed"] else str(a["reason"])))
                job=g.get("validated_job")
                if job and "at2_speed_range_mm_s" in job["plan"]:
                    low,high=job["plan"]["at2_speed_range_mm_s"]
                    adaptive_side=any((s.get("timing") or {}).get("profile")=="SIDE_ADAPTIVE_WINDOW_C2"
                                      for s in job["plan"]["sections"])
                    adaptive_exterior=any((s.get("timing") or {}).get("profile")=="EXTERIOR_ADAPTIVE_WINDOW_C2"
                                          for s in job["plan"]["sections"])
                    lines.append(f"  ATX nominal average: {high:.1f} mm/s (moving pose preflight)" if g.get("preflight_scope")=="MOVING_SIDE_POSE_PREFLIGHT"
                                 else f"  ATX nominal average: {high:.1f} mm/s (adaptive side timing)" if adaptive_side
                                 else f"  ATX nominal average: {high:.1f} mm/s (adaptive exterior timing)" if adaptive_exterior
                                 else f"  AT2 permitted cruise: {low:.1f}–{high:.1f} mm/s")
                    for section in job["plan"]["sections"]:
                        timing=section.get("timing",{})
                        if timing.get("profile")=="MOVING_SIDE_POSE_PREFLIGHT":
                            lines.append(f"  All source poses checked at scheduled conveyor X; {timing['duration_s']:.3f}s. Continuous dynamics not yet certified.")
                        elif timing.get("profile") in ("SIDE_ADAPTIVE_WINDOW_C2","EXTERIOR_ADAPTIVE_WINDOW_C2"):
                            lines.append(f"  Section {section['section']}: certified adaptive TCP speed "
                                f"{timing['min_cruise_mm_s']:.1f}–{timing['max_cruise_mm_s']:.1f} mm/s "
                                f"(includes ramps); {timing['duration_s']:.3f}s; full continuous source route")
                        else:
                            lines.append(f"  Section {section['section']}: certified cruise "
                                f"{section['painting_speed_mm_s']:.1f} mm/s"
                                + (f"; {timing['duration_s']:.3f}s" if "duration_s" in timing else ""))
            complete=not result.get("stopped") and len(groups)==len(source_groups) and all(g.get("validated_job") for g in groups)
            # Preserve user route and its repeat metadata. Accepted alternatives
            # become the next confirmed X, not a silent change of product pose.
            if not result.get("stopped"):
                alternatives=[g for g in groups if g.get("validated_job") and
                    abs(g["selected_x_m"]-g["confirmed_x_m"])>1e-9]
                accepted=not alternatives or QMessageBox.question(self,"Confirm AT3 alternative positions",
                    "\n".join(f"Group {g['group_id']}: {g['confirmed_x_m']:.6f} → {g['selected_x_m']:.6f} m"
                              for g in alternatives)+"\nUse these fully validated alternatives?",
                    QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes
                if not accepted: complete=False
                if accepted:
                    # Apply successful product-local corrections without
                    # renumbering source strokes or connecting independent Xs.
                    actor=self.viewer.get_product_transform()
                    rotation=self.viewer._interactive_product_rotation_matrix(actor[:3,:3])
                    for g in groups:
                        key=(g["kind"],g["archive_id"],g["group_id"])
                        job=g.get("validated_job")
                        if not job:
                            for r in live_groups[key]:
                                r["_reachability_status"]="UNRESOLVED"
                                r.pop("_fixed_x_dynamic_status",None)
                            continue
                        for original,corrected,r in zip(source_groups[key],job["records"],live_groups[key]):
                            corrected["_repeat_count"]=original.get("_repeat_count",1)
                            r["_reachability_original_nozzle_point_world"]=np.asarray(r["nozzle_point_world"]).copy()
                            r["_reachability_original_quaternion_product_xyzw"]=np.asarray(r["quaternion_product_xyzw"]).copy()
                            for name in ("nozzle_point_product","quaternion_product_xyzw","spray_direction_product",
                                         "_reachability_status","_fixed_x_dynamic_status","surface_point_source","_hole_route",
                                         "_atx_target_speed_mm_s","_atx_end_x_m","_atx_window_s","_atx_painting_time_s"):
                                if name in corrected: r[name]=copy.deepcopy(corrected[name])
                            r["nozzle_quaternion_product_xyzw"]=r["quaternion_product_xyzw"].copy()
                            r["nozzle_point_world"]=actor[:3,:3]@r["nozzle_point_product"]+actor[:3,3]
                            r["spray_direction_world"]=rotation@r["spray_direction_product"]
                            if FIELD in r or abs(g["selected_x_m"]-g["confirmed_x_m"])>1e-9:
                                r[FIELD]=g["selected_x_m"]
                    self.viewer._interactive_spray_records=records
                    self.viewer._interactive_recorded_replay_timing=None
                    self.viewer.clear_transfer_previews(render=False)
                    self.viewer._refresh_interactive_recorded_path_actor()
                    self._refresh_recorded_spray_path_panel()
                if complete:
                    self._confirmed_x_export_state=dict(mesh=self.current_mesh,
                        snapshot=self._confirmed_x_snapshot(),report=result)
                    lines.append("Moving side waypoint checks passed; run AT4 for continuous validation and compensated export." if moving else
                                 "All source strokes passed full preflight. Export uses the corrected poses and separate confirmed-X plans.")
                else:
                    lines.append("No complete job set export; failed groups retained for reanalysis.")
            self._last_trajectory_3_report=result
            export_after=self._export_after_fixed_x_analysis
            self._export_after_fixed_x_analysis=False
            self._reachability_input_snapshot=None
            self._reachability_transform_snapshot=None
            self._reachability_robot_transform_snapshot=None
            self._reachability_robot_name_snapshot=None
            self._finish_operation_ui(not result.get("stopped"))
            self._append_reachability_log("\n".join(lines))
            dialog=QDialog(self); dialog.setWindowTitle(f"{self.selected_robot} — Confirmed World X results")
            dialog.resize(850,550); layout=QVBoxLayout(dialog)
            report=QPlainTextEdit(); report.setReadOnly(True); report.setPlainText("\n".join(lines)); layout.addWidget(report)
            close=QPushButton("CLOSE"); close.clicked.connect(dialog.accept); layout.addWidget(close)
            dialog.exec()
            if export_after and complete:
                if moving:
                    self._analyse_trajectory_4()
                else:
                    self._export_confirmed_x_jobs(offer_revalidation=False)
        except Exception as exc:
            self._confirmed_x_export_state=None
            self._on_interactive_reachability_failed(str(exc))

    def _on_trajectory_3_complete(self, result):
        """Display independent X results without applying poses or exporting a plan."""
        try:
            from core.conveyor_group_report import route_signature
            records=self.viewer._interactive_spray_records
            if (self.current_mesh is not self._reachability_mesh_snapshot
                    or route_signature(records)!=self._reachability_route_signature
                    or self._conveyor_motion_settings_snapshot()!=self._reachability_motion_snapshot
                    or self.selected_robot!=self._reachability_robot_name_snapshot
                    or fixed_x_tilt_limit(self.robot_settings)!=self._reachability_fixed_x_tilt_setting
                    or not np.allclose(self._get_selected_robot_product_transform(),
                                      self._reachability_robot_transform_snapshot,atol=1e-9,rtol=0)
                    or not np.allclose(self.viewer.get_product_transform(),
                                      self._reachability_transform_snapshot,atol=1e-9,rtol=0)):
                raise ValueError("Route, pose, robot or settings changed during the search; results discarded.")
            self._last_trajectory_3_report=result
            lines=[f"Current configured World X: {result['product_world_x_m']:.6f} m",
                "Stopped — partial diagnostic only." if result.get("stopped") else
                "Independent stationary group results. Original waypoints and settings are unchanged.",
                "The original MoveIt product scene was restored. No combined conveyor or execution plan was produced.",
                "PASS means all current source strokes passed stationary preflight, not 100% coating coverage or repeat execution.",
                "Use the selected X in Robot Settings and Analyse Trajectory 2 to export a stationary job.", ""]
            for group in result["groups"]:
                selected=group["selected_x_m"]
                attempts=group["attempts"]
                outcome=f"FULL PREFLIGHT PASSED at {selected:.6f} m" if selected is not None else (
                    "SEARCH STOPPED" if result.get("stopped") else "NO COMPLETE PREFLIGHT PASS")
                lines.append(f"{group['kind'].title()} group {group['group_id']} — {group['waypoints']} waypoints: {outcome}")
                lines.append(f"  {len(attempts)}/{group['candidate_count']} positions attempted. {group['note']}")
                for a in attempts:
                    lines.append(f"  X={a['x_m']:.6f} m | {a['pass_count']}/{group['waypoints']} planned | "
                        +("FULL PREFLIGHT PASSED" if a["passed"] else str(a["reason"])))
            self._append_reachability_log("[AT3 RESULTS] "+"\n".join(lines))
            self._reachability_input_snapshot=None
            self._reachability_transform_snapshot=None
            self._reachability_robot_transform_snapshot=None
            self._reachability_robot_name_snapshot=None
            self._finish_operation_ui(not result.get("stopped"))
            dialog=QDialog(self)
            dialog.setWindowTitle("Analyse Trajectory 3 — Robot 1 World X results")
            dialog.resize(900,580)
            layout=QVBoxLayout(dialog)
            report=QPlainTextEdit()
            report.setReadOnly(True)
            report.setPlainText("\n".join(lines))
            layout.addWidget(report)
            close=QPushButton("CLOSE")
            close.clicked.connect(dialog.accept)
            layout.addWidget(close)
            dialog.exec()
        except Exception as exc:
            self._on_interactive_reachability_failed(str(exc))

    def _apply_fixed_x_result(self, result, current_records):
        from core.fixed_x_route import filter_fixed_x_route
        from core.trajectory_reachability import format_nearest_waypoint
        from core.conveyor_group_report import fixed_x_route_signature
        export_after = getattr(self, "_export_after_fixed_x_analysis", False)
        self._export_after_fixed_x_analysis = False
        if result.get("stopped"):
            self._reachability_input_snapshot = None
            self._reachability_transform_snapshot = None
            self._reachability_robot_transform_snapshot = None
            self._reachability_robot_name_snapshot = None
            self._finish_operation_ui(False)
            QMessageBox.information(self, "Analyse trajectory 2", "Analysis stopped. No waypoints were changed or removed.")
            return

        from core.trajectory_repeats import repeat_sections_complete
        if not repeat_sections_complete(current_records, result.get("painting_plan")):
            self._fixed_x_export_state = None
            self._reachability_input_snapshot = None
            self._reachability_transform_snapshot = None
            self._reachability_robot_transform_snapshot = None
            self._reachability_robot_name_snapshot = None
            self._finish_operation_ui(False)
            message = ("Repeated stroke did not pass as one continuous analysed section. "
                       "All rounds retained for reanalysis; no validated joint export.")
            self._append_reachability_log(message)
            QMessageBox.warning(self, "Analyse trajectory 2", message)
            return

        # Apply on a copy, so malformed results never partially edit the route.
        original = copy.deepcopy(current_records)
        original_controls = copy.deepcopy(getattr(self.viewer, "_interactive_route_control_groups", {}))
        self.viewer._interactive_spray_records = copy.deepcopy(current_records)
        try:
            self.viewer.apply_reachability_analysis(result)
            # Persist the recognized/confirmed method only after a complete
            # analysis, on the copy that will become the retained route.
            for index in result.get("fixed_x_hole_indices", []):
                record = self.viewer._interactive_spray_records[index]
                record["_hole_route"] = True
                record["surface_point_source"] = "HOLE_INSERTION_PLANE"
            filtered, groups, removed, unresolved = filter_fixed_x_route(
                self.viewer._interactive_spray_records, result["results"])
        except Exception:
            self.viewer._interactive_spray_records = current_records
            self.viewer._refresh_interactive_recorded_path_actor()
            raise

        # A freshly certified section can display its selected bore cruise.
        # Until then the route preview uses the configured speed.
        requested=float(self.robot_settings["painting_speed_mm_s"])
        candidate=result.get("painting_plan") or {}
        bore_speeds={int(s["section"]):float(s["painting_speed_mm_s"])
                     for s in candidate.get("sections",[]) if s.get("internal_bore")}
        for record in filtered:
            record.pop("_analysed_bore_speed_mm_s",None)
            record.pop("_analysed_bore_configured_mm_s",None)
            if int(record["group_id"]) in bore_speeds and not unresolved:
                record["_analysed_bore_speed_mm_s"]=bore_speeds[int(record["group_id"])]
                record["_analysed_bore_configured_mm_s"]=requested
        self._clear_recorded_spray_group_selection()
        self.viewer._interactive_spray_records = filtered
        self.viewer._interactive_route_control_groups = {}
        self.viewer._interactive_pending_control_group_ids = set()
        self.viewer._interactive_spray_stroke_id = max((r["stroke_id"] for r in filtered), default=-1)
        self.viewer._interactive_selected_control_group_id = None
        if len(filtered) < 2:
            self.viewer._interactive_spray_route_optimization = {}
            self.viewer._interactive_recorded_replay_timing = {}
            self.viewer._interactive_route_optimization_metrics = {}
        route_ready = self.viewer._optimize_interactive_recorded_path()
        self.viewer._refresh_interactive_recorded_path_actor()
        self.interactive_spray_path = None
        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = False
        self.stage_completed[STAGE_SPRAY_SIMULATION] = False
        self._refresh_recorded_spray_path_panel()
        self._fixed_x_candidate_cache=result.get("fixed_x_candidate_cache")
        self._fixed_x_cache_mesh=self.current_mesh
        self._fixed_x_export_state = {
            # Only proven geometric rejects are removed. Any retained
            # numerical failure or isolated point prevents a validated export designation.
            "complete": bool(route_ready and not unresolved),
            "unresolved_count": len(unresolved),
            "painting_plan": result.get("painting_plan"),
            "painting_plan_error": result.get("painting_plan_error"),
            "signature": fixed_x_route_signature(filtered),
            "mesh": self.current_mesh, "robot": self.selected_robot,
            "settings": self._conveyor_motion_settings_snapshot(),
            "tilt_setting": self._reachability_fixed_x_tilt_setting,
            "transform": self._reachability_robot_transform_snapshot.copy(),
        }
        self._reachability_input_snapshot = None
        self._reachability_transform_snapshot = None
        self._reachability_robot_transform_snapshot = None
        self._reachability_robot_name_snapshot = None
        self._finish_operation_ui(True)
        joint_ready = bool(self._fixed_x_export_state["complete"] and result.get("painting_plan"))
        lines = [f"Stationary product World X: {result['product_world_x_m']:.6f} m",
                 f"Approved maximum surface tilt: {result.get('fixed_x_max_tilt_deg',10.):.1f}°",
                 f"Input: {len(original)} | Planned: {result['pass_count']} | Corrected: {result['corrected_count']}",
                 f"Geometrically unreachable and removed: {len(removed)}",
                 f"Unsolved and RETAINED for reanalysis: {len(unresolved)}",
                 "Export: " + ("CSV + joint-plan JSON ready (live controller preflight still required)"
                               if joint_ready else "CSV only — retained route is not fully joint-validated"), ""]
        dynamics = result.get("fixed_x_dynamics")
        if dynamics and dynamics.get("speed_mm_s") is not None:
            lines.append(f"Controller preflight at {dynamics['speed_mm_s']:.1f} mm/s:")
            for section in dynamics["sections"]:
                rows=section.get("source_rows",[])
                span=f" · source rows {rows[0]}–{rows[-1]} ({len(rows)} waypoints)" if rows else ""
                lines.append(f"  Section {section['section']} (source group {section.get('source_group','?')}){span}: {section['status']}"
                             + (f" — {section['reason']}" if section["reason"] else ""))
                timing=section.get("timing")
                if timing:
                    lines.append(f"    Cruise: {timing['min_cruise_mm_s']:.1f}–{timing['max_cruise_mm_s']:.1f} mm/s "
                                 f"(target {timing['target_mm_s']:.1f}); {timing['duration_s']:.3f}s; {timing['profile']}")
            lines.append("")
        if not joint_ready:
            lines.append("No complete validated joint companion; geometry-only CSV remains available.")
            if result.get("painting_plan_error"):
                lines.append(f"Reason: {result['painting_plan_error']}")
        for group, counts in groups.items():
            lines.append(f"Source group {group}: {counts['passed']}/{counts['total']} planned; "
                         f"{counts['corrected']} corrected; {counts['removed']} geometric rejects removed; "
                         f"{counts['unresolved']} unsolved retained.")
        lines += ["", "Geometric rejects removed (original rows): " + (", ".join(map(str, removed)) or "none"),
                  "Unsolved retained (original rows): " + (", ".join(map(str, unresolved)) or "none"),
                  f"Total removed: {len(removed)}; retained: {len(filtered)}/{len(original)}.",
                  "Nearest distances refer to actual PASS TCP samples, not the nearest feasible pose in continuous workspace."]
        for row in result["results"]:
            if row["status"]!="FAIL":
                continue
            lines.append(f"Source waypoint {row['index']+1}: {row['path_status']}")
            d=row.get("geometry_diagnostic")
            if d:
                lines.append(
                    f"  {d['reason']} URDF radius {d['radius_mm']:.3f} mm; "
                    f"wrist/tool offset {d['axial_offset_mm']:.3f} mm; "
                    f"max axial advance {d['max_advance_mm']:.3f} mm; "
                    f"best axial distance {d['axial_min_distance_mm']:.3f} vs "
                    f"limit {d['axial_limit_mm']:.3f} mm.")
                if d["alternative_min_distance_mm"] is not None:
                    lines.append(f"  Tilt envelope: {d['alternative_min_distance_mm']:.3f} vs "
                                 f"{d['alternative_limit_mm']:.3f} mm; "
                                 f"max tilt {d['max_tilt_deg']:.1f}°.")
                lines.append(f"  Excess lower bound: {d['excess_lower_bound_mm']:.3f} mm "
                             "(not a proven distance to a feasible pose).")
            else:
                lines.append("  No geometric impossibility proof; original pose retained for correction.")
            lines.append("  "+format_nearest_waypoint(row.get("nearest_validated")))
        recovery_log=result.get("fixed_x_recovery_log") or []
        if recovery_log and not joint_ready:
            lines += ["", "Recovery diagnostics (bounded log excerpts; full progress log remains available):"]
            lines.extend(recovery_log)
        lines += ["", "Orange TCP markers indicate geometry-reachable sections blocked by the last dynamic preflight; "
                  "green/blue arrows still describe geometry. A blocked section is not proof every waypoint is defective.",
                  "Unsolved points remain editable; re-run analysis before exporting them.",
                  "Plans are checked against the current MoveIt scene, not a guarantee of controller execution or painting speed."]
        self._append_reachability_log("[FIXED X] " + "\n".join(lines))
        self.status_bar.showMessage(f"FIXED X ANALYSIS | {len(removed)} GEOMETRIC REMOVED | "
                                    f"{len(unresolved)} UNSOLVED RETAINED | {len(filtered)} TOTAL RETAINED")
        from ui.fixed_x_results_dialog import FixedXResultsDialog
        dialog = FixedXResultsDialog(lines[:6], lines, self)
        if dialog.exec() == FixedXResultsDialog.RESTORE:
            self.viewer._interactive_spray_records = original
            self.viewer._interactive_route_control_groups = original_controls
            self.viewer._interactive_spray_stroke_id = max((int(r["stroke_id"]) for r in original), default=-1)
            self._fixed_x_export_state = None
            self._fixed_x_export_requested = True
            self.viewer._optimize_interactive_recorded_path()
            self.viewer._refresh_interactive_recorded_path_actor()
            self._refresh_recorded_spray_path_panel()
            self._refresh_workflow_ui()
        elif export_after:
            # Do not reopen the revalidation question after an unsuccessful
            # retry. The existing exporter reports the precise remaining error.
            QTimer.singleShot(0, lambda: self._export_analysis_route_csv(offer_revalidation=False))

    def _on_interactive_reachability_complete(self, result):
        try:
            current_records = getattr(
                self.viewer, "_interactive_spray_records", []
            ) or []
            snapshot = getattr(self, "_reachability_input_snapshot", [])
            if len(current_records) != len(snapshot):
                raise RuntimeError(
                    "The recorded route changed while reachability analysis was running. "
                    "Run the analysis again on the current route."
                )
            for index, (record, original) in enumerate(zip(current_records, snapshot)):
                current_position = np.asarray(
                    record["nozzle_point_product"], dtype=np.float64
                )
                current_quaternion = np.asarray(
                    record["quaternion_product_xyzw"], dtype=np.float64
                )
                original_quaternion = original["quaternion_product_xyzw"]
                quaternion_match = abs(float(np.dot(
                    current_quaternion / max(float(np.linalg.norm(current_quaternion)), 1e-12),
                    original_quaternion / max(float(np.linalg.norm(original_quaternion)), 1e-12),
                ))) > 1.0 - 1e-8
                if (
                    not np.allclose(
                        current_position, original["nozzle_point_product"], atol=1e-9
                    )
                    or not quaternion_match
                    or int(record.get("group_id", 1)) != original["group_id"]
                ):
                    raise RuntimeError(
                        f"Trajectory point {index + 1} changed during analysis. "
                        "Run the analysis again on the current route."
                    )
            if not np.allclose(
                self.viewer.get_product_transform(),
                self._reachability_transform_snapshot,
                atol=1e-9,
            ):
                raise RuntimeError(
                    "The product pose changed while reachability analysis was running. "
                    "Run the analysis again with the current product pose."
                )
            if (
                self.selected_robot != self._reachability_robot_name_snapshot
                or not np.allclose(
                    self._get_selected_robot_product_transform(),
                    self._reachability_robot_transform_snapshot,
                    atol=1e-9,
                )
            ):
                raise RuntimeError(
                    "The selected robot or its installation pose changed while "
                    "reachability analysis was running. Run the analysis again."
                )

            if getattr(self,"_conveyor_export_requested",False) or result.get("fixed_x_filter"):
                from core.conveyor_group_report import route_signature
                if (self.current_mesh is not self._reachability_mesh_snapshot
                        or route_signature(current_records) != self._reachability_route_signature
                        or self._conveyor_motion_settings_snapshot() != self._reachability_motion_snapshot):
                    raise ValueError("Route, product or motion settings changed during analysis. Re-run Analyse Trajectory.")

            if result.get("fixed_x_filter"):
                if fixed_x_tilt_limit(self.robot_settings) != self._reachability_fixed_x_tilt_setting:
                    raise ValueError("Fixed-X maximum tilt changed during analysis. Re-run Analyse Trajectory 2.")
                self._apply_fixed_x_result(result, current_records)
                return

            self._append_reachability_log(
                "[PROCESS COMPLETE] Applying reachability results to the 3D route."
            )
            summary = self.viewer.apply_reachability_analysis(result)
            self._refresh_recorded_spray_path_panel()
            preview = result.get("conveyor_preview")
            group_report = None
            reference_x_m = None
            if getattr(self,"_conveyor_export_requested",False):
                from core.conveyor_group_report import build_group_report, route_signature
                from ui.world_robot_settings import _pose_matrix
                robot_world = _pose_matrix(self.world_robot_settings["robots"][result["robot_name"]])
                product_world_reference = robot_world @ self._reachability_robot_transform_snapshot
                reference_x_m = float(product_world_reference[0,3])
                if self._conveyor_motion_settings_snapshot() != self._reachability_motion_snapshot:
                    raise ValueError("Motion settings changed during analysis. Re-run Analyse Trajectory.")
                group_report = build_group_report(snapshot, result.get("results",[]), preview,
                    reference_x_m, robot_world[:3,:3].T @ np.array([1.,0.,0.]))
                if preview:
                    self._append_reachability_log(
                        "[CONVEYOR] " + preview["status"] + "; " + preview["collision_status"])
                    preview = {**preview, "group_report": group_report, "frame_context": {
                        "world_robot": robot_world.tolist(),
                        "world_product_reference": product_world_reference.tolist(),
                        "source_unit": self.coordinate_unit,
                    }}
                    if (not result.get("stopped") and preview["status"] == "TIMED_KINEMATIC_PREVIEW"
                            and not preview.get("failures")):
                        self._conveyor_export_state = {
                            "preview": preview, "robot": result["robot_name"], "mesh": self.current_mesh,
                            "signature": route_signature(current_records),
                            "settings": self._reachability_motion_snapshot,
                        }
                    for row in group_report:
                        self._append_reachability_log(
                            f"[CONVEYOR GROUP] {row['group_id']} start/end X={row['start_x_m']}/{row['end_x_m']} m; "
                            f"planned={row['planned']}/{row['total']}; corrected={row['corrected']}; {row['status']}")
            self._reachability_input_snapshot = None
            self._reachability_transform_snapshot = None
            self._reachability_robot_transform_snapshot = None
            self._reachability_robot_name_snapshot = None
            self._finish_operation_ui(True)
            robot_name = str(result.get("robot_name", self.selected_robot)).upper()
            self.status_bar.showMessage(
                f"{robot_name} LEFT ARM ANALYSIS COMPLETE  |  "
                f"REACHABLE: {summary['pass_count']}  |  "
                f"CORRECTED: {summary['corrected_count']}  |  "
                f"UNREACHABLE: {summary['fail_count']}"
            )
            if result.get("stopped", False):
                self.status_bar.showMessage(
                    f"{robot_name} ANALYSIS STOPPED AT CHECKPOINT  |  "
                    f"PROCESSED: {summary['processed_count']}/{summary['input_count']}  |  "
                    f"UNPROCESSED: {summary['unprocessed_count']}"
                )
                checkpoint = result.get("last_checkpoint")
                if checkpoint:
                    checkpoint_position = (
                        checkpoint.get("selected_position_robot_m")
                        or checkpoint.get("original_position_robot_m")
                    )
                    checkpoint_text = (
                        f"Last completed waypoint: {checkpoint['row_index']}\n"
                        f"Group: {checkpoint['group_id']}  |  t: {checkpoint['t']}\n"
                        f"Result: {checkpoint['result']}  |  "
                        f"Path: {checkpoint.get('path_status', '')}\n"
                        f"TCP position in robot base (m): "
                        f"{checkpoint_position[0]:.6f}, "
                        f"{checkpoint_position[1]:.6f}, "
                        f"{checkpoint_position[2]:.6f}\n"
                    )
                    checkpoint_quaternion = checkpoint.get(
                        "selected_quaternion_xyzw"
                    )
                    if checkpoint_quaternion:
                        checkpoint_text += (
                            "TCP quaternion XYZW: "
                            + ", ".join(f"{value:.6f}" for value in checkpoint_quaternion)
                            + "\n"
                        )
                else:
                    checkpoint_text = "No waypoint had completed before the stop request.\n"

                QMessageBox.information(
                    self,
                    "Analyse trajectory stopped",
                    f"{robot_name} left-arm analysis was stopped safely.\n\n"
                    + checkpoint_text
                    + "\n"
                    f"Completed checkpoints: {summary['processed_count']} / {summary['input_count']}\n"
                    f"Reachable: {summary['pass_count']}\n"
                    f"Corrected: {summary['corrected_count']}\n"
                    f"Unreachable: {summary['fail_count']}\n"
                    f"Not analysed: {summary['unprocessed_count']}\n\n"
                    "Only completed waypoints were classified. Remaining points "
                    "are marked NOT ANALYZED, not unreachable.",
                )
            elif group_report is not None:
                self.status_bar.showMessage(
                    f"{robot_name} CONVEYOR PREVIEW  |  "
                    f"PLANNED: {sum(row['planned'] for row in group_report)}/{summary['input_count']}  |  "
                    "MOVING COLLISIONS NOT VALIDATED")
                self._show_conveyor_group_report(group_report, preview, reference_x_m)
            else:
                QMessageBox.information(
                    self,
                    "Analyse trajectory",
                    f"{robot_name} left-arm reachability analysis completed.\n\n"
                    f"Total points: {summary['input_count']}\n"
                    f"Reachable: {summary['pass_count']}\n"
                    f"Corrected: {summary['corrected_count']}\n"
                    f"Unreachable (black): {summary['fail_count']}\n\n"
                    "Original reachable points were preserved. Corrected points "
                    "were returned to the product coordinate frame.",
                )
        except Exception as exc:
            traceback.print_exc()
            self._export_after_fixed_x_analysis = False
            self._fixed_x_export_state = None
            self._conveyor_export_state = None
            self._reachability_input_snapshot = None
            self._reachability_transform_snapshot = None
            self._reachability_robot_transform_snapshot = None
            self._reachability_robot_name_snapshot = None
            self._finish_operation_ui(False)
            QMessageBox.critical(
                self,
                "Reachability display error",
                str(exc),
            )

    def _request_stop_interactive_trajectory_analysis(self):
        stop_event = self._reachability_stop_event
        if stop_event is None or stop_event.is_set():
            return
        stop_event.set()
        if self._at5_pending_worker is not None:
            worker=self._at5_pending_worker
            self._at5_pending_worker=None
            worker.deleteLater()
            self._on_at5_failed("AT5 cancelled during MoveIt preparation; no export.")
            return
        self.stop_analyse_trajectory_button.setEnabled(False)
        self._append_reachability_log(
            "[CONTROL STATION] Stop requested. The current waypoint will finish before checkpointing."
        )
        self.status_bar.showMessage(
            "STOP REQUESTED — WAITING FOR THE CURRENT WAYPOINT CHECKPOINT"
        )

    def _append_reachability_log(self, message):
        view = getattr(self, "_reachability_log_view", None)
        if view is None:
            return
        pending = getattr(self, "_reachability_log_pending", [])
        if not pending:
            QTimer.singleShot(40, self._flush_reachability_log)
            self._reachability_log_pending = pending
        pending.append((view, str(message)))

    def _flush_reachability_log(self):
        pending = getattr(self, "_reachability_log_pending", [])
        self._reachability_log_pending = []
        if not pending:
            return
        # One layout and scrollbar update per batch, never drop messages.
        chunks = {}
        for view, line in pending:
            chunks.setdefault(view, []).append(line)
        for view, lines in chunks.items():
            view.appendPlainText("\n".join(lines))
            scrollbar = view.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _on_interactive_reachability_failed(self, error_message):
        self._confirmed_x_export_state=None
        self._export_after_fixed_x_analysis = False
        self._fixed_x_export_state = None
        self._append_reachability_log("[FAILED] " + str(error_message))
        self._reachability_input_snapshot = None
        self._reachability_transform_snapshot = None
        self._reachability_robot_transform_snapshot = None
        self._reachability_robot_name_snapshot = None
        self._finish_operation_ui(False)
        QMessageBox.critical(
            self,
            f"{self.selected_robot.upper()} reachability analysis failed",
            error_message,
        )

    def _manual_atx_groups(self):
        """Read existing saved mouse-drawn groups, including sparse pending groups."""
        if (getattr(self.viewer,"_interactive_spray_stroke_input_poses",[]) or
                getattr(self.viewer,"_interactive_spray_recording",False)):
            return {}
        groups={}
        existing=getattr(self.viewer,"_interactive_spray_records",[])
        for r in existing:
            groups.setdefault(int(r["group_id"]),[]).append(r)
        groups={gid:rows for gid,rows in groups.items() if
            not any("_atx_sparse_control_id" in r or "_atx_target_speed_mm_s" in r or "_standard_guide" in r for r in rows)
            and sum(bool(r.get("_is_control_point",True)) for r in rows)>=2}
        # GROUP SAVE queues raw points; Finish normally interpolates them.
        # ATX reads the raw controls directly, before any interpolation.
        base=max([int(r["group_id"]) for r in existing]+
                 [int(r["surface_group_id"]) for r in existing if "surface_group_id" in r and
                  ("_atx_sparse_control_id" in r or "_atx_target_speed_mm_s" in r)],default=0)+1
        from core.trajectory_x_pose import manual_group_records
        for index,raw in enumerate(getattr(self.viewer,"_interactive_pending_spray_strokes",[])):
            gid=base+index
            rows=manual_group_records(raw,gid,self.viewer._interactive_pose_to_product_frame)
            if len(rows)>=2:groups[gid]=rows
        return groups

    def _choose_atx_method(self):
        """Auto generates controls; Manual draws with the normal viewer tools."""
        from PySide6.QtWidgets import QInputDialog
        if getattr(self,"_manual_atx_mesh",None) is self.current_mesh and self.current_mesh is not None:
            groups=self._manual_atx_groups()
            if not groups:return
            choice=str(next(iter(groups)))
            if len(groups)>1:
                choice,ok=QInputDialog.getItem(self,"Manual ATX","Select a drawn group",
                    [str(gid) for gid in sorted(groups)],0,False)
                if not ok:return
            self._manual_atx_mesh=None
            self._analyse_trajectory_x(manual_records=copy.deepcopy(groups[int(choice)]))
            self._refresh_workflow_ui()
            return
        method,ok=QInputDialog.getItem(self,"Analyse Trajectory X","Waypoint generation",
            ["Auto — generate from selected surfaces","Manual — use existing drawing tools"],0,False)
        if not ok:return
        if method.startswith("Auto"):
            self._analyse_trajectory_x()
            return
        self._manual_atx_mesh=self.current_mesh
        if not self.viewer._interactive_spray_active:
            self._start_interactive_spray_path(resume_existing=bool(getattr(self.viewer,"_interactive_spray_records",[])))
        self._refresh_workflow_ui()
        self.status_bar.showMessage("MANUAL ATX: Draw with the existing tools and GROUP SAVE. Analyse Trajectory X activates when ready.",15000)

    def _analyse_trajectory_x(self, *, manual_records=None):
        """Analyze independent ATX poses without editing the existing route."""
        if (self._operation_running or self.active_stage!=STAGE_SPRAY_TRAJECTORY
                or self.selected_robot not in ("robot1","robot2","robot3") or self.current_mesh is None
                or not self._source_unit_ready()):
            return
        try:
            from core.standard_waypoints import preview_world_camera
            from ui.standard_waypoints_dialog import StandardWaypointDialog, StandardProgressDialog
            from ui.world_robot_settings import _pose_matrix, workspace_motion_settings
            if not self.world_robot_settings.get("product_world_configured"):
                raise ValueError("Confirm the product World pose in World Robot Settings first.")
            motion=workspace_motion_settings(self.world_robot_settings)
            factor=float(MM_PER_UNIT[self.coordinate_unit])
            vertices=np.asarray(self.current_mesh.vertices,float).copy()*factor
            faces=np.asarray(self.current_mesh.faces,int).copy()
            labels=np.asarray(self.current_stage1_result["patch_labels"],int).copy()
            allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
            actor=self.viewer.get_product_transform().copy()
            product=self._product_world_transform_m(actor)
            robot=_pose_matrix(self.world_robot_settings["robots"][self.selected_robot])
            main_camera=self.viewer.plotter.camera
            camera=preview_world_camera(dict(position=main_camera.GetPosition(),focal=main_camera.GetFocalPoint(),
                up=main_camera.GetViewUp(),parallel=main_camera.GetParallelProjection(),
                parallel_scale=main_camera.GetParallelScale(),angle=main_camera.GetViewAngle()),actor,factor,product)
            if manual_records is None:
                from core.painting_geometry import independent_painting_targets
                catalogue=self._effective_geometry_groups(product[:3,:3].T@np.array([0.,0.,1.]))
                recommendations={r["patch_id"]:r["recommended_method"] for r in catalogue["patches"]
                                 if r.get("recommended_method") is not None and r.get("attached_to") is None}
                group_assignments={r["patch_id"]:r["group_id"] for r in catalogue["patches"] if r.get("attached_to") is None}
                target_allowed=independent_painting_targets(labels,allowed,catalogue)
                if not np.any(target_allowed):
                    raise ValueError("No independent paintable surfaces assigned to "+self.selected_robot.upper()+".")
                dialog=StandardWaypointDialog(vertices,faces,labels,target_allowed,self,
                    world_product=product,camera=camera,robot_bases={self.selected_robot:robot},robot=self.selected_robot,allow_side_surface=True,
                    recommended_methods=recommendations,group_assignments=group_assignments or None,
                    unresolved_patches=set(group_assignments)-set(recommendations))
                dialog.setWindowTitle("Analyse Trajectory X — select surfaces and groups")
                if dialog.exec()!=QDialog.Accepted:
                    return
                selected=dialog.selected()
                if not selected:
                    return
                surface_groups=dialog.selected_painting_groups()
                methods=dialog.selected_methods()
                self._persist_geometry_group_edits(dialog.geometry_group_edits())
            else:
                selected=[];surface_groups={};methods={}
            profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
            footprint=_calculate_spray_footprint(profile,float(profile["standoff_mm"]))
            profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
            maximum=float(self.robot_settings["painting_speed_mm_s"])
            minimum=float(self.robot_settings["at2_min_paint_speed_mm_s"])
            self._atx_snapshot=(self.current_mesh,vertices,faces,product,camera,
                copy.deepcopy(self.world_robot_settings),copy.deepcopy(self.robot_settings),copy.deepcopy(profile))
            self._atx_stop=threading.Event()
            self._atx_handoff=None
            self._start_operation_ui("ANALYSE TRAJECTORY X")
            self._atx_progress=StandardProgressDialog(self._cancel_atx,self)
            self._atx_progress.setWindowTitle("Analyse Trajectory X — "+self.selected_robot.upper())
            self._atx_progress.stage.setText("Preparing sparse CAD poses…")
            self._atx_progress.show()
            from core.trajectory_x_pose import generate_and_scan
            from core.ui_analysis_preparation import prepare_atx_report
            context=(vertices,faces,labels,allowed,profile,
                float(self.robot_settings["waypoint_spacing_mm"]),fixed_x_tilt_limit(self.robot_settings))
            worker=OperationWorker(prepare_atx_report,generate_and_scan,context,vertices,faces,labels,allowed,selected,profile,
                float(self.robot_settings["waypoint_spacing_mm"]),product,robot,motion,
                self._atx_stop,directory=self.project_root.parent/"reachability",
                surface_groups=surface_groups,methods=methods,
                tilt_deg=fixed_x_tilt_limit(self.robot_settings),
                progress_callback=lambda line:self._worker.progress.emit(line),
                preview_callback=lambda poses:worker.preview.emit(poses),
                manual_records=manual_records,manual_factor=factor,robot_name=self.selected_robot,
                side_speed_bounds=(minimum,maximum,float(self.robot_settings["at2_max_paint_speed_mm_s"])))
            worker.preview.connect(self._show_atx_scan_preview)
            worker.progress.connect(self._atx_progress.update_progress)
            worker.succeeded.connect(self._atx_completed)
            worker.failed.connect(self._atx_failed)
            worker.finished.connect(self._on_worker_thread_finished)
            # Preserve the selected request while the supervisor verifies MoveIt.
            if self.selected_robot in ("robot2","robot3"):
                self._worker=worker
                self._atx_progress.stage.setText(f"Preparing dedicated {self.selected_robot.upper()} MoveIt…")
                worker.start()
            else:
                self._atx_pending_worker=worker
                self._atx_progress.stage.setText("Verifying Robot 1 MoveIt readiness…")
                self._atx_progress.update_progress("[MOVEIT] Verifying Robot 1 model and collision services.")
                self.runtime_recovery_requested.emit("pose_x")
        except Exception as exc:
            self._atx_failed(str(exc))

    def _show_atx_scan_preview(self,poses):
        """Render the exact generated standard controls while the same worker scans."""
        dialog=getattr(self,"_atx_progress",None)
        event=getattr(self,"_atx_stop",None)
        if dialog is None or event is None or event.is_set(): return
        try:
            from core.standard_waypoints import preview_world_points
            from ui.standard_waypoints_dialog import _apply_camera
            import pyvista as pv
            from pyvistaqt import QtInteractor
            mesh,vertices,faces,product,camera,*_=self._atx_snapshot
            if mesh is not self.current_mesh or self.selected_robot not in ("robot1","robot2","robot3"): return
            plot=QtInteractor(dialog)
            self._atx_scan_preview_plot=plot
            label=QLabel(f"{len(poses)} sparse waypoints · independent IK scan running · not validated")
            label.setWordWrap(True)
            dialog.layout().insertWidget(2,label)
            dialog.layout().insertWidget(3,plot.interactor,2)
            dialog.resize(1100,800)
            points=preview_world_points(vertices,product)
            plot.add_mesh(pv.PolyData(points,np.c_[np.full(len(faces),3),faces].ravel()),
                color="#8796a5",opacity=.65)
            # No connecting path or misleading validated colors: these are
            # independent candidate nozzle poses from the standard generator.
            nozzle=preview_world_points([p["nozzle_mm"] for p in poses],product)
            plot.add_points(nozzle,color="#ffdf65",point_size=10,render_points_as_spheres=True)
            _apply_camera(plot,camera)
            plot.render()
        except Exception as exc:
            dialog.update_progress(f"[ATX] 3D preview unavailable: {exc}; scan continues.")

    def _close_atx_scan_preview(self):
        plot=getattr(self,"_atx_scan_preview_plot",None)
        self._atx_scan_preview_plot=None
        if plot is not None:
            try: plot.close()
            except (RuntimeError,ValueError): pass

    def _atx_runtime_finished(self,result,*,target="trajectory"):
        worker=self._atx_pending_worker
        if worker is None:
            return
        self._atx_pending_worker=None
        event=self._atx_stop
        if event is None or event.is_set():
            worker.deleteLater()
            self._atx_failed("MoveIt verification cancelled.")
            return
        if result.get(target+"_ready") is not True:
            reason=result.get(target+"_reason","MoveIt readiness not verified.")
            self._atx_progress.update_progress("[MOVEIT] BLOCKED: "+reason)
            worker.deleteLater()
            self._atx_failed(reason)
            return
        self._atx_progress.update_progress("[MOVEIT] READY: "+result[target+"_reason"])
        self._worker=worker
        worker.start()

    def _cancel_atx(self):
        event=getattr(self,"_atx_stop",None)
        if event is not None:
            event.set()
        worker=self._atx_pending_worker
        if worker is not None:
            self._atx_pending_worker=None
            worker.deleteLater()
            self._atx_failed("MoveIt verification cancelled.")

    def _atx_failed(self,message):
        self._side_optimization_handoff=None
        event=getattr(self,"_atx_stop",None)
        progress=getattr(self,"_atx_progress",None)
        self._close_atx_scan_preview()
        if progress is not None:
            progress.finish()
            self._atx_progress=None
        self._atx_stop=None
        if self._operation_running:
            self._finish_operation_ui(False)
        if event is None or not event.is_set():
            QMessageBox.warning(self,"Analyse Trajectory X",message)

    def _atx_completed(self,result):
        event=self._atx_stop
        self._close_atx_scan_preview()
        self._atx_progress.finish()
        self._atx_progress=None
        self._atx_stop=None
        self._finish_operation_ui(True)
        if event.is_set():
            return
        mesh,vertices,faces,product,camera,world_settings,robot_settings,profile=self._atx_snapshot
        current_profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
        footprint=_calculate_spray_footprint(current_profile,float(current_profile["standoff_mm"]))
        current_profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
        if (mesh is not self.current_mesh or self.selected_robot not in ("robot1","robot2","robot3")
                or not np.allclose(product,self._product_world_transform_m())
                or world_settings!=self.world_robot_settings or robot_settings!=self.robot_settings
                or current_profile!=profile):
            QMessageBox.warning(self,"Analyse Trajectory X","Product or robot changed; run again.")
            return
        try:
            result,selection,availability,signature=result
            from ui.trajectory_x_report import ATXPoseReport
            from core.atx_side_surface import side_group_ids,manual_side_group_ids
            if result.get("robot_name","robot1")!=self.selected_robot:
                raise ValueError("ATX result belongs to a different robot")
            manual_side_groups=manual_side_group_ids(result)
            side_groups=side_group_ids(result)|manual_side_groups
            self._atx_handoff=dict(robot=self.selected_robot,routes=selection["groups"],failures=selection["failed_groups"],
                catalogue=result if side_groups else None, availability=availability if side_groups else None,
                side_groups=side_groups,manual_side_groups=manual_side_groups,side_optimized=False,applied_groups=set(),selected_windows={},
                preview=(vertices,faces,camera) if side_groups else None,
                mesh=mesh,product=product.copy(),world_settings=copy.deepcopy(world_settings),
                robot_settings=copy.deepcopy(robot_settings),signature=signature)
            dialog=ATXPoseReport(vertices,faces,product,camera,result,self,prepared=selection,
                                 availability=availability,optimize_side=False)
            dialog.exec()
            # Closing an unchecked X edit cannot silently restore the
            # previous recommended range through the main Finish button.
            if dialog._window_dirty:
                self._atx_handoff=None
                self._refresh_workflow_ui()
                self.status_bar.showMessage("ATX X area was not confirmed. Run or load ATX again.",15000)
                return
            # Both live analysis and loaded JSON use the same selected
            # interval and common-pose subset, not the original ranking.
            self._atx_handoff["selected_windows"]=dict(dialog._selected_windows)
            self._atx_handoff["routes"]=list(dialog.routes)
            self._atx_handoff["failures"]=list(dialog.failed_groups)
            if manual_side_groups and self._side_optimization_available() and self._confirm_manual_side_optimization():
                # Let the ATX worker completion signal finish before starting
                # a new worker from this modal report callback.
                QTimer.singleShot(0,lambda:self._optimize_side_surface(manual_confirmed=True))
            elif dialog.selected_routes:
                self._commit_atx_handoff(dialog.selected_routes,confirmed=True)
            self._refresh_workflow_ui()
            return

        except Exception as exc:
            QMessageBox.warning(self,"Analyse Trajectory X",str(exc))

    def _load_atx_result(self):
        """Restore a saved independent pose catalogue, not a validated motion plan."""
        if (self._operation_running or self.active_stage!=STAGE_SPRAY_TRAJECTORY
                or self.selected_robot not in ("robot1","robot2","robot3") or self.current_mesh is None
                or not self._source_unit_ready()):
            return
        path,_=QFileDialog.getOpenFileName(self,"Load exported ATX pose catalogue",
            "", "ATX pose JSON (*.json)")
        if not path:return
        try:
            from core.atx_catalogue import load_catalogue
            from core.standard_waypoints import preview_world_camera
            from ui.standard_waypoints_dialog import StandardProgressDialog
            from ui.world_robot_settings import _pose_matrix,workspace_motion_settings
            if not self.world_robot_settings.get("product_world_configured"):
                raise ValueError("Confirm the product World pose in World Robot Settings first.")
            motion=workspace_motion_settings(self.world_robot_settings)
            factor=float(MM_PER_UNIT[self.coordinate_unit])
            vertices=np.asarray(self.current_mesh.vertices,float).copy()*factor
            faces=np.asarray(self.current_mesh.faces,int).copy()
            labels=np.asarray(self.current_stage1_result["patch_labels"],int).copy()
            full_allowed=(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0)
            allowed=self._robot_paintable_mask(labels,full_allowed)
            actor=self.viewer.get_product_transform().copy()
            product=self._product_world_transform_m(actor)
            robot=_pose_matrix(self.world_robot_settings["robots"][self.selected_robot])
            main_camera=self.viewer.plotter.camera
            camera=preview_world_camera(dict(position=main_camera.GetPosition(),focal=main_camera.GetFocalPoint(),
                up=main_camera.GetViewUp(),parallel=main_camera.GetParallelProjection(),
                parallel_scale=main_camera.GetParallelScale(),angle=main_camera.GetViewAngle()),actor,factor,product)
            profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
            footprint=_calculate_spray_footprint(profile,float(profile["standoff_mm"]))
            profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
            self._atx_snapshot=(self.current_mesh,vertices,faces,product,camera,
                copy.deepcopy(self.world_robot_settings),copy.deepcopy(self.robot_settings),copy.deepcopy(profile))
            self._atx_stop=threading.Event()
            self._atx_handoff=None
            self._start_operation_ui("LOAD ATX RESULT")
            self._atx_progress=StandardProgressDialog(self._cancel_atx,self)
            self._atx_progress.setWindowTitle("Load ATX result — "+self.selected_robot.upper())
            self._atx_progress.stage.setText("Checking saved catalogue and CAD compatibility (no IK)…")
            self._atx_progress.show()
            from core.ui_analysis_preparation import prepare_atx_report
            context=(vertices,faces,labels,allowed,profile,
                float(self.robot_settings["waypoint_spacing_mm"]),fixed_x_tilt_limit(self.robot_settings))
            worker=OperationWorker(prepare_atx_report,load_catalogue,context,path,vertices,faces,labels,allowed,profile,
                float(self.robot_settings["waypoint_spacing_mm"]),product,robot,motion,self._atx_stop,
                tilt_deg=fixed_x_tilt_limit(self.robot_settings),robot_name=self.selected_robot,
                legacy_allowed=full_allowed,
                side_speed_bounds=(float(self.robot_settings["at2_min_paint_speed_mm_s"]),
                    float(self.robot_settings["painting_speed_mm_s"]),float(self.robot_settings["at2_max_paint_speed_mm_s"])),
                progress_callback=lambda line:self._worker.progress.emit(line))
            worker.progress.connect(self._atx_progress.update_progress)
            worker.succeeded.connect(self._atx_completed)
            worker.failed.connect(self._atx_failed)
            worker.finished.connect(self._on_worker_thread_finished)
            self._worker=worker
            worker.start()
        except Exception as exc:
            self._atx_failed(str(exc))

    def _toggle_side_compensated_preview(self,enabled):
        try:
            from ui.world_robot_settings import workspace_motion_settings
            motion=workspace_motion_settings(self.world_robot_settings)
            self.viewer.set_side_compensated_preview(enabled,self._product_world_transform_m(),
                motion["workspace_conveyor_speed_mm_s"]/1000.,virtual=self.side_virtual_preview_button.isChecked())
        except Exception as exc:
            QMessageBox.warning(self,"Side baseline preview",str(exc))

    def _side_optimization_available(self):
        handoff=getattr(self,"_atx_handoff",None)
        if (not handoff or handoff["mesh"] is not self.current_mesh
                or self.selected_robot not in ("robot1","robot2","robot3") or handoff.get("robot","robot1")!=self.selected_robot or self.active_stage!=STAGE_SPRAY_TRAJECTORY
                or not handoff.get("side_groups") or handoff.get("catalogue") is None
                or handoff["robot_settings"]!=self.robot_settings
                or handoff["side_groups"] & handoff.get("applied_groups",set())):
            return False
        # X can change after a group is applied, but all other settings must
        # remain compatible with the retained catalogue.
        return (all(handoff["world_settings"].get(k)==v
                    for k,v in self.world_robot_settings.items() if k!="product_world")
                and any(handoff["availability"].get(g,{}).get("best_pass_count",0)>=2
                        for g in handoff["side_groups"]))

    def _confirm_manual_side_optimization(self):
        return QMessageBox.question(self,"Optimize manual ATX drawing?",
            "Apply the continuous side-surface optimiser to the manually drawn ATX waypoints? "
            "It may reorder controls and compensate nozzle positions for the conveyor, retaining original targets. "
            "AT2 and AT4 still validate the proposed route. Choose No to keep the original manual order.",
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def _optimize_side_surface(self,*,manual_confirmed=False):
        if self._operation_running or not self._side_optimization_available():
            return
        handoff=self._atx_handoff
        try:
            self._validate_atx_handoff(handoff)
            catalogue=handoff["catalogue"]
            if handoff.get("manual_side_groups"):
                if not manual_confirmed and not self._confirm_manual_side_optimization():return
                from core.atx_side_surface import manual_side_catalogue
                from ui.world_robot_settings import workspace_motion_settings
                catalogue=manual_side_catalogue(catalogue,workspace_motion_settings(self.world_robot_settings),
                    (float(self.robot_settings["at2_min_paint_speed_mm_s"]),
                     float(self.robot_settings["painting_speed_mm_s"]),float(self.robot_settings["at2_max_paint_speed_mm_s"])))
            # Automatic coverage-first planning: no manual baseline-width
            # prompt and no saved 20 mm constraint on the selected route.
            catalogue["_side_schedule"].pop("corridor_mm",None)
            handoff["optimization_catalogue"]=catalogue
            windows=dict(handoff["selected_windows"])
            if handoff.get("manual_side_groups"):
                # Respect an explicitly confirmed area. Otherwise seed the
                # optimiser with the positive window already ranked by ATX,
                # rather than the entire (mostly unreachable) workspace.
                grid=catalogue["world_x_m"]
                for route in handoff["routes"]:
                    gid=route["group"]
                    if gid in handoff["manual_side_groups"] and gid not in windows and route["start_x_m"]<route["end_x_m"]:
                        lo=next((i for i,x in enumerate(grid) if abs(x-route["start_x_m"])<=1e-9),None)
                        hi=next((i for i,x in enumerate(grid) if abs(x-route["end_x_m"])<=1e-9),None)
                        if lo is not None and hi is not None and lo<hi:windows[gid]=(lo,hi)
            handoff["optimization_windows"]=windows
            from core.ui_analysis_preparation import prepare_side_optimization
            from ui.standard_waypoints_dialog import StandardProgressDialog
            self._atx_stop=threading.Event()
            self._start_operation_ui("OPTIMIZE SIDE SURFACE")
            self._atx_progress=StandardProgressDialog(self._cancel_atx,self)
            self._atx_progress.setWindowTitle("Optimize side surface — "+self.selected_robot.upper())
            self._atx_progress.stage.setText("Connecting vertical strokes from existing ATX samples (no IK)…")
            self._atx_progress.show()
            vertices,faces,_=handoff["preview"]
            labels=np.asarray(self.current_stage1_result["patch_labels"],int).copy()
            allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
            profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
            profile["spray_cone_angle_deg"]=float(_calculate_spray_footprint(profile,float(profile["standoff_mm"]))["included_angle_deg"])
            side_context=(vertices.copy(),faces.copy(),labels,allowed,profile,
                float(self.robot_settings["waypoint_spacing_mm"]),fixed_x_tilt_limit(self.robot_settings))
            handoff["side_context"]=side_context
            worker=OperationWorker(prepare_side_optimization,catalogue,handoff["availability"],
                windows,self._atx_stop,side_context=side_context,
                progress_callback=lambda line:self._worker.progress.emit(line))
            worker.progress.connect(self._atx_progress.update_progress)
            worker.succeeded.connect(self._side_optimization_completed)
            worker.failed.connect(self._atx_failed)
            worker.finished.connect(self._on_worker_thread_finished)
            self._side_optimization_handoff=handoff
            self._worker=worker
            worker.start()
        except Exception as exc:
            self._atx_failed(str(exc))

    def _side_optimization_completed(self,selection):
        event=self._atx_stop
        handoff=self._side_optimization_handoff
        self._side_optimization_handoff=None
        self._atx_progress.finish()
        self._atx_progress=None
        self._atx_stop=None
        self._finish_operation_ui(True)
        if (event.is_set() or handoff is not self._atx_handoff
                or not self._side_optimization_available()):
            return
        try:
            self._validate_atx_handoff(handoff)
            from ui.trajectory_x_report import ATXPoseReport
            vertices,faces,camera=handoff["preview"]
            catalogue=handoff.get("optimization_catalogue",handoff["catalogue"])
            side=handoff["side_groups"]
            excluded=set(map(int,catalogue["surface_groups"].values()))-side
            dialog=ATXPoseReport(vertices,faces,handoff["product"],camera,catalogue,self,
                prepared=selection,availability=handoff["availability"],optimize_side=True,
                selected_windows=handoff.get("optimization_windows",handoff["selected_windows"]),excluded_groups=excluded,side_context=handoff.get("side_context"))
            dialog.setWindowTitle(self.selected_robot.upper()+" — Optimize side surface (provisional)")
            dialog.exec()
            if dialog._window_dirty:
                self.status_bar.showMessage("Side-surface X area not confirmed. Previous selection retained.",15000)
                return
            # Preserve existing Circle, Edge and Hole routes and failures; only
            # replace the uncommitted side-surface proposal.
            replaced=(set(r["group"] for r in dialog.routes) if handoff.get("manual_side_groups") else side)
            handoff["routes"]=[r for r in handoff["routes"] if r["group"] not in replaced]+list(dialog.routes)
            handoff["routes"].sort(key=lambda r:(r["start_x_m"],r["group"]))
            handoff["failures"]=[r for r in handoff["failures"] if r["group"] not in side]+list(dialog.failed_groups)
            handoff["selected_windows"]=dict(dialog._selected_windows)
            handoff["side_optimized"]=True
            if dialog.selected_routes:
                self._commit_atx_handoff(dialog.selected_routes,confirmed=True)
            self.status_bar.showMessage("Side-surface optimization complete — AT2/AT4 validation required.",15000)
        except Exception as exc:
            QMessageBox.warning(self,"Optimize side surface",str(exc))
        finally:
            self._refresh_workflow_ui()

    def _pending_atx_routes(self):
        handoff=getattr(self,"_atx_handoff",None)
        if (not handoff or handoff["mesh"] is not self.current_mesh or self.selected_robot not in ("robot1","robot2","robot3") or handoff.get("robot","robot1")!=self.selected_robot
                or self.active_stage!=STAGE_SPRAY_TRAJECTORY):
            return []
        return handoff["routes"]

    def _atx_applied_for_finish(self):
        handoff=getattr(self,"_atx_handoff",None)
        return bool(handoff and handoff["mesh"] is self.current_mesh
                    and self.selected_robot==handoff.get("robot","robot1") and self.active_stage==STAGE_SPRAY_TRAJECTORY
                    and handoff.get("applied") and (self.viewer._interactive_spray_active
                        or any(r.get("_atx_side_edited") for r in getattr(self.viewer,"_interactive_spray_records",[])))
                    and any("_atx_target_speed_mm_s" in row
                            for row in getattr(self.viewer,"_interactive_spray_records",[])))

    def _atx_finish_available(self):
        # A selected, not-yet-applied catalogue or an already applied ATX
        # group can finish. Ordinary raw controls alone cannot.
        return bool(self._pending_atx_routes() or self._atx_applied_for_finish())

    def _validate_atx_handoff(self,handoff):
        """Recheck the CAD, robot, sprayer and pose context before reusing ATX."""
        from core.atx_catalogue import context_signature
        product=self._product_world_transform_m()
        product[0,3]=handoff["product"][0,3]
        settings=copy.deepcopy(self.world_robot_settings)
        settings["product_world"]=handoff["world_settings"]["product_world"]
        factor=float(MM_PER_UNIT[self.coordinate_unit])
        labels=np.asarray(self.current_stage1_result["patch_labels"],int)
        allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
        profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
        profile["spray_cone_angle_deg"]=float(_calculate_spray_footprint(profile,float(profile["standoff_mm"]))["included_angle_deg"])
        signature=context_signature(np.asarray(self.current_mesh.vertices,float)*factor,
            np.asarray(self.current_mesh.faces,int),labels,allowed,profile,
            float(self.robot_settings["waypoint_spacing_mm"]),fixed_x_tilt_limit(self.robot_settings))
        if (settings!=handoff["world_settings"] or self.robot_settings!=handoff["robot_settings"]
                or not np.allclose(product,handoff["product"],atol=1e-9,rtol=0)
                or signature!=handoff["signature"]):
            self._atx_handoff=None
            raise ValueError("ATX geometry or robot settings changed; run ATX again.")
        return signature

    def _commit_atx_handoff(self,routes=None,*,finish=False,confirmed=False):
        """The report and normal main-window group buttons share one handoff."""
        pending=self._pending_atx_routes()
        if not pending:return False
        handoff=self._atx_handoff
        routes=list(routes if routes is not None else (pending if finish else pending[:1]))
        try:
            signature=self._validate_atx_handoff(handoff)
            if not confirmed and (handoff["failures"] or any(r["uncovered_pose_ids"] or r["uncovered_surface_ids"] or r.get("uncovered_guide_edges") for r in routes)):
                if QMessageBox.question(self,"Approve provisional ATX route",
                    "Only available sparse controls will be saved. Other selected controls or surfaces "
                    "are not certified. Continue?",QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                    return False
            self._save_atx_groups(routes,handoff["product"],signature)
            saved={r["group"] for r in routes}
            handoff["routes"]=[r for r in pending if r["group"] not in saved]
            handoff["applied"]=True
            handoff.setdefault("applied_groups",set()).update(saved)
            # Leave the route editable until the explicit Finish action.
            self._refresh_workflow_ui()
            return True
        except Exception as exc:
            QMessageBox.warning(self,"Save ATX group",str(exc))
            self._refresh_workflow_ui()
            return False

    def _save_atx_groups(self,results,product,signature,*,finish=False):
        """Commit sparse ATX controls to the normal route recording workflow."""
        from core.atx_route_draft import sparse_group_records
        from core.trajectory_x_pose import MANUAL_HIT_TOLERANCE_MM
        from core.trajectory_csv_import import append_route_records
        from ui.world_robot_settings import _pose_record
        pending=list(getattr(self.viewer,"_interactive_pending_spray_strokes",[]))
        manual=all(route.get("manual_controls") is True for route in results)
        if ((pending and not manual)
                or getattr(self.viewer,"_interactive_spray_stroke_input_poses",[])
                or getattr(self.viewer,"_interactive_spray_recording",False)):
            raise ValueError("Finish any pending manual groups first.")
        target=product.copy()
        target[0,3]=min(r["side_partials"][0]["start_x_m"] if r.get("side_partials") and not r.get("explicit_window") else r["start_x_m"] for r in results)
        factor=float(MM_PER_UNIT[self.coordinate_unit])
        actor=self.viewer.get_product_transform().copy()
        drafts=[sparse_group_records(r,factor,actor,float(self.robot_settings[
                    "at2_min_paint_speed_mm_s" if all(p.get("hole_route") for p in r["poses"])
                    else "painting_speed_mm_s"]),signature) for r in results]
        if not self.viewer._interactive_spray_active:self._start_interactive_spray_path(resume_existing=True)
        if not self.viewer._interactive_spray_active:raise ValueError("Route recording could not be initialized.")
        merged=list(self.viewer._interactive_spray_records)
        existing={int(r.get("_atx_side_source_group",r["surface_group_id"])) for r in merged
                  if ("_atx_target_speed_mm_s" in r or "_atx_sparse_control_id" in r) and "surface_group_id" in r}
        replacements=existing.intersection(r["group"] for r in results)
        if replacements:
            if not all(r.get("explicit_window") for r in results if r["group"] in replacements):
                raise ValueError("An ATX source group is already saved. Remove it before saving a replacement.")
            if QMessageBox.question(self,"Replace saved ATX area",
                    "Replace saved ATX source group(s) "+", ".join(map(str,sorted(replacements)))+
                    " with the newly confirmed X area? Existing validation will be invalidated.",
                    QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                raise ValueError("Replacement cancelled; existing route retained.")
            # Work on a copy only; commit after the replacement passes CAD checks.
            merged=[r for r in merged if not (("_atx_target_speed_mm_s" in r or "_atx_sparse_control_id" in r)
                and int(r.get("_atx_side_source_group",r.get("surface_group_id",-1))) in replacements)]
        manual_groups=self._manual_atx_groups() if manual else {}
        base=max([int(r["group_id"]) for r in merged]+list(existing),default=0)+1
        consumed=set()
        for route,records in zip(results,drafts):
            if route.get("manual_controls") is True:
                gid=route["group"]
                controls=[r for r in manual_groups.get(gid,[]) if r.get("_is_control_point",True)]
                source=route["source_poses"]
                matches=len(controls)==len(source) and all(
                    np.allclose(np.asarray(r["nozzle_point_product"])*factor,p["nozzle_mm"],atol=1e-6,rtol=0) and
                    np.linalg.norm(np.asarray(r["surface_point_product"])*factor-p.get("manual_pick_mm",p["surface_mm"]))<=MANUAL_HIT_TOLERANCE_MM and
                    abs(np.dot(r["quaternion_product_xyzw"],p["quat_xyzw"]))>=1-1e-9 and
                    bool(r.get("_hole_route"))==bool(p.get("hole_route"))
                    for r,p in zip(controls,source))
                if matches:
                    if 0<=gid-base<len(pending):consumed.add(gid-base)
                    else:merged=[r for r in merged if int(r["group_id"])!=gid]
                elif pending or gid in manual_groups:
                    raise ValueError("Drawn group changed since ATX. Run manual ATX again.")
            merged=append_route_records(merged,records,gap_s=.01)
        # Validate/materialize before mutating saved records or consuming raw
        # controls. A rejected area/speed/CAD route can be retried intact.
        from PySide6.QtCore import QEventLoop
        self.route_generation_progress.show()
        self.status_bar.showMessage("APPLYING ATX ROUTE — CHECKING CAD AND TIMING")
        self.finish_spray_path_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
            merged,_=self._materialize_atx_records(merged)
        finally:
            self.route_generation_progress.hide()
            QApplication.restoreOverrideCursor()
        if consumed:
            self.viewer._interactive_pending_spray_strokes=[r for i,r in enumerate(pending) if i not in consumed]
            # Clear old raw previews only after a successful handoff; leave
            # other saved raw groups present for the ordinary Finish step.
            if not self.viewer._interactive_pending_spray_strokes:
                for preview in getattr(self.viewer,"_interactive_completed_stroke_preview_actors",[]):
                    self.viewer._interactive_remove_preview_actor_group(preview)
                self.viewer._interactive_completed_stroke_preview_actors=[]
                self.viewer._interactive_route_undo_stack=[]
        self.world_robot_settings["product_world"]=_pose_record(target)
        self._save_product_transform(actor)
        self.viewer.clear_transfer_previews(render=False)
        self.viewer._interactive_spray_records=merged
        if any(r.get("_atx_side_source_group") is not None for r in merged):
            self.viewer._atx_edit_applied_side=True
            from ui.world_robot_settings import workspace_motion_settings
            motion=workspace_motion_settings(self.world_robot_settings)
            self.viewer.set_side_compensated_preview(False,self._product_world_transform_m(),
                motion["workspace_conveyor_speed_mm_s"]/1000.,refresh=False,virtual=False)
            self.side_compensated_preview_button.blockSignals(True)
            self.side_compensated_preview_button.setChecked(False)
            self.side_compensated_preview_button.blockSignals(False)
        self.viewer.recorded_path_replay_button.setEnabled(False)
        self.viewer._interactive_spray_stroke_id=max(int(r["stroke_id"]) for r in merged)
        import time
        self.viewer._interactive_spray_start_timestamp=time.monotonic()-max(float(r.get("t_product_s",0.)) for r in merged)
        self.viewer._interactive_recorded_replay_timing=None
        self.viewer._interactive_deleted_point_undo_stack=[]
        self._fixed_x_export_state=None;self._confirmed_x_export_state=None;self._conveyor_export_state=None
        self.interactive_spray_path=None
        self.stage_completed[STAGE_SPRAY_TRAJECTORY]=False
        self.stage_completed[STAGE_SPRAY_SIMULATION]=False
        self.viewer._refresh_interactive_recorded_path_actor()
        self._refresh_recorded_spray_path_panel()
        self._refresh_workflow_ui()
        self.status_bar.showMessage(f"ATX · {len(results)} GROUP(S) SAVED · "
            f"X={target[0,3]:.6f} m · CAD ROUTE READY · AT2 REQUIRED",15000)

    def _generate_standard_waypoints(self):
        """Select approved patches with editable surface groups at the configured pose."""
        if (self._operation_running or self.active_stage != STAGE_SPRAY_TRAJECTORY
                or self.current_mesh is None or not self._source_unit_ready()):
            return
        if self.selected_robot not in ("robot1","robot2","robot3"):
            QMessageBox.information(self, "Standard waypoints",
                "Select Robot 1, 2 or 3 for standard waypoint generation.")
            return
        if (getattr(self.viewer, "_interactive_pending_spray_strokes", [])
                or getattr(self.viewer, "_interactive_spray_stroke_input_poses", [])
                or getattr(self.viewer, "_interactive_spray_recording", False)):
            QMessageBox.warning(self, "Standard waypoints", "Finish any pending manual groups first.")
            return
        try:
            from ui.standard_waypoints_dialog import StandardWaypointDialog, StandardProgressDialog
            from core.standard_waypoints import generate_and_screen, preview_world_camera
            from ui.world_robot_settings import _pose_matrix, workspace_motion_settings
            labels=np.asarray(self.current_stage1_result["patch_labels"],int)
            allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
            vertices=np.asarray(self.current_mesh.vertices,float).copy()
            faces=np.asarray(self.current_mesh.faces,int).copy()
            if not np.any(allowed):
                raise ValueError("No approved paintable surfaces. Complete Surface Identification first.")
            factor=float(MM_PER_UNIT[self.coordinate_unit])
            if not self.world_robot_settings.get("product_world_configured"):
                raise ValueError("Confirm the product World pose in World Robot Settings first.")
            actor=self.viewer.get_product_transform().copy()
            product=self._product_world_transform_m(actor)
            robots={self.selected_robot:_pose_matrix(self.world_robot_settings["robots"][self.selected_robot])}
            main_camera=self.viewer.plotter.camera
            camera=preview_world_camera(dict(position=main_camera.GetPosition(),
                focal=main_camera.GetFocalPoint(),up=main_camera.GetViewUp(),
                parallel=main_camera.GetParallelProjection(),parallel_scale=main_camera.GetParallelScale(),
                angle=main_camera.GetViewAngle()),actor,factor,product)
            dialog=StandardWaypointDialog(vertices*factor,faces,labels,allowed,self,
                world_product=product,camera=camera,robot_bases=robots,robot=self.selected_robot)
            if dialog.exec()!=QDialog.Accepted:
                return
            selected=dialog.selected()
            methods=dialog.selected_methods()
            surface_groups=dialog.selected_painting_groups()
            profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
            footprint=_calculate_spray_footprint(profile,float(profile["standoff_mm"]))
            profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
            self._standard_snapshot=(self.current_mesh,self.selected_robot,factor,
                actor,product,float(self.robot_settings["painting_speed_mm_s"]),camera,robots)
            self._standard_cancel_event=threading.Event()
            self._start_operation_ui("STANDARD WAYPOINT GENERATION")
            self.viewer.setEnabled(False)
            self.stop_standard_waypoints_button.setEnabled(True)
            self.stop_standard_waypoints_button.show()
            self._standard_progress_log=""
            self._standard_progress_dialog=StandardProgressDialog(self._cancel_standard_waypoints,self)
            self._standard_progress_dialog.setWindowTitle("Generating standard waypoints — "+self.selected_robot.upper())
            self._standard_progress_dialog.show()
            worker=OperationWorker(generate_and_screen,vertices*factor,faces,labels,allowed,
                selected,profile,float(self.robot_settings["waypoint_spacing_mm"]),
                product,robots,self.project_root.parent/"reachability",self._standard_cancel_event,
                progress_callback=lambda line:self._worker.progress.emit(line),methods=methods,
                geometry_tilt_deg=fixed_x_tilt_limit(self.robot_settings),
                surface_groups=surface_groups,world_x_search=workspace_motion_settings(self.world_robot_settings),robot_name=self.selected_robot)
            worker.progress.connect(self._standard_progress_dialog.update_progress)
            worker.succeeded.connect(self._standard_waypoints_completed)
            worker.failed.connect(self._standard_waypoints_failed)
            worker.finished.connect(self._on_worker_thread_finished)
            # Selection stays immediate. Show the normal cancellable progress
            # dialog while the runtime monitor verifies readiness, then start
            # this exact selected job (without reopening the selection dialog).
            if self.selected_robot in ("robot2","robot3"):
                self._worker=worker
                self._standard_progress_dialog.stage.setText(f"Preparing dedicated {self.selected_robot.upper()} MoveIt…")
                worker.start()
            else:
                self._standard_pending_worker=worker
                self._standard_progress_dialog.stage.setText("Verifying Robot 1 MoveIt readiness…")
                self._standard_progress_dialog.update_progress("[MOVEIT] Verifying or recovering planning runtime before geometry generation.")
                self.runtime_recovery_requested.emit("standard_waypoints")
        except Exception as exc:
            self._standard_waypoints_failed(str(exc))

    def _standard_runtime_finished(self, result):
        """Continue the selected job only after a fresh workspace verification."""
        worker=self._standard_pending_worker
        if worker is None:
            return  # Cancelled or already handled.
        self._standard_pending_worker=None
        event=self._standard_cancel_event
        if event is None or event.is_set():
            worker.deleteLater()
            self._standard_waypoints_failed("MoveIt verification cancelled.")
            return
        if result.get("workspace_ready") is not True:
            reason=result.get("workspace_reason","MoveIt readiness not verified.")
            self._standard_progress_dialog.update_progress("[MOVEIT] BLOCKED: "+reason)
            worker.deleteLater()
            self._standard_waypoints_failed(reason)
            return
        self._standard_progress_dialog.update_progress("[MOVEIT] READY: "+result["workspace_reason"])
        self._worker=worker
        worker.start()

    def _cancel_standard_waypoints(self):
        event=getattr(self,"_standard_cancel_event",None)
        if event is not None:
            event.set()
        self.stop_standard_waypoints_button.setEnabled(False)
        if self._standard_pending_worker is not None:
            # The shared startup monitor may finish its health check later,
            # but cancellation must never start the queued geometry worker.
            worker=self._standard_pending_worker
            self._standard_pending_worker=None
            worker.deleteLater()
            self._standard_waypoints_failed("MoveIt verification cancelled.")

    def _finish_standard_progress(self):
        dialog=getattr(self,"_standard_progress_dialog",None)
        if dialog is not None:
            self._standard_progress_log=dialog.time_label.text()+"\n"+dialog.log.toPlainText()
            dialog.finish()
            self._standard_progress_dialog=None

    def _standard_waypoints_failed(self,message):
        pending=self._standard_pending_worker
        self._standard_pending_worker=None
        if pending is not None:
            pending.deleteLater()
        self._finish_standard_progress()
        event=getattr(self,"_standard_cancel_event",None)
        self.stop_standard_waypoints_button.hide()
        self.viewer.setEnabled(True)
        self._standard_cancel_event=None
        self._finish_operation_ui(False)
        if event is None or not event.is_set():
            QMessageBox.warning(self,"Standard waypoints",message)
        else:
            self.status_bar.showMessage("STANDARD WAYPOINT GENERATION CANCELLED")

    def _refresh_standard_waypoint_report_button(self):
        button=getattr(self,"standard_waypoint_report_button",None)
        if button is None:
            return
        available=(getattr(self,"_last_standard_waypoint_report",None) is not None
                   and getattr(self,"_standard_report_mesh",None) is self.current_mesh)
        button.setVisible(self.active_stage in (STAGE_SPRAY_TRAJECTORY,STAGE_SPRAY_SIMULATION))
        button.setEnabled(available and not self._operation_running)

    def _remember_standard_waypoint_report(self,mesh,result,report):
        # Keep only the lightweight report/curve data, not the full CAD,
        # generated guide geometry or mutable append dialog.
        self._last_standard_waypoint_report=dict(
            report=tuple(str(line) for line in report),
            progress_log=str(getattr(self,"_standard_progress_log","")),
            world_x_groups=copy.deepcopy({str(g):info for g,info in result.get("world_x_groups",{}).items()}),
            group_ids=tuple(sorted({str(g) for g in result.get("surface_groups",{}).values()}
                                   |{str(g) for g in result.get("group_coverage",{})},key=int)),
        )
        self._standard_report_mesh=mesh
        self._refresh_standard_waypoint_report_button()

    def _open_standard_waypoint_report(self):
        snapshot=getattr(self,"_last_standard_waypoint_report",None)
        if (snapshot is None or getattr(self,"_standard_report_mesh",None) is not self.current_mesh
                or self._operation_running):
            return
        from ui.standard_coverage_graph import StandardWaypointHistoryDialog
        StandardWaypointHistoryDialog(snapshot,self).exec()

    def _standard_waypoints_completed(self,result):
        from core.standard_drafts import draft_route_records
        from core.trajectory_csv_import import append_route_records
        event=getattr(self,"_standard_cancel_event",None)
        self._finish_standard_progress()
        self.stop_standard_waypoints_button.hide()
        self.viewer.setEnabled(True)
        self._standard_cancel_event=None
        self._finish_operation_ui(True)
        if event is not None and event.is_set():
            return
        try:
            mesh,robot,factor,actor,product,speed,camera,robots=self._standard_snapshot
            if (mesh is not self.current_mesh or robot!=self.selected_robot
                    or self.active_stage!=STAGE_SPRAY_TRAJECTORY
                    or not np.allclose(actor,self.viewer.get_product_transform())
                    or not np.allclose(product,self._product_world_transform_m())):
                raise ValueError("Product or robot changed during generation; run again.")
            archive=result.get("world_x_candidate_archive")
            archive_path=None
            if archive is not None:
                from core.standard_x_candidates import save_archive
                try:
                    archive_path=save_archive(archive)
                except (OSError,ValueError,TypeError) as exc:
                    for stroke in result["strokes"]:
                        stroke.pop("world_x_candidate_archive_id",None)
                    QMessageBox.warning(self,"World X candidate archive",
                        f"Could not save geometric candidate positions: {exc}. Waypoint generation is unchanged.")
            strokes=result["strokes"]
            if not strokes:
                internal_reasons=[f"Surface {patch}: {summary['internal'].get('reason') or 'no retained internal pass after validation'}; "
                    f"neighboring-surface gap: {summary['internal'].get('neighbor_standoff_mm', 'unavailable')} mm; "
                    f"rejections: {summary['internal'].get('rejections', {})}"
                    for patch,summary in result["patch_summary"].items() if summary.get("internal")]
                message=("No continuous spray strokes generated. Rejections: "+str(result["rejected"])
                    +" · Geometric filter: "+str(result.get("geometry_filter",{}))
                    +("\n"+"\n".join(internal_reasons) if internal_reasons else "")
                    +(f"\nWorld X candidate archive: {archive_path}" if archive_path else ""))
                self._remember_standard_waypoint_report(mesh,result,[message])
                raise ValueError(message)
            total=sum(len(s["points"]) for s in strokes)
            controls=sum(len(s["control_indices"]) for s in strokes)
            coverage=result["coverage"]
            screen=result["screen"]
            from core.standard_x_coverage import coverage_text
            adaptive_distances=[float(s["exterior_standoff_mm"]) for s in strokes if "exterior_standoff_mm" in s]
            adaptive_summary=(f"Exterior repair: {len(adaptive_distances)} strokes at {min(adaptive_distances):.1f}–{max(adaptive_distances):.1f} mm."
                              if adaptive_distances else "No adaptive exterior-distance strokes retained.")
            report=[f"Configured World X: {product[0,3]:.4f} m · independent group recommendations",
                f"{controls} visible control waypoints; {total} guide samples after Finish Spray; {len(strokes)} separate strokes",
                f"Selected-surface geometric coverage: {coverage_text(coverage['before_percent'],coverage['before_percent']==100.)} → {coverage_text(coverage['after_percent'],coverage['all_samples_covered'])}"
                + ("" if coverage["all_samples_covered"] else " (remaining uncovered samples)"),
                f"Nominal spray footprint: {result['footprint_mm']:.2f} mm; control spacing up to {result['control_spacing_mm']:.2f} mm (curves may need closer controls).",
                f"Continuous circular hole-crossing guide samples: {sum(p['face']<0 for s in strokes for p in s['points'])} (spray stays on; no surface area credited to the void).",
                f"Neighboring CAD faces: minimum nozzle gap {result['standoff_mm']:.2f} mm (ordinary surfaces); "
                f"{result['internal_neighbor_standoff_mm']:.2f} mm (internal bore only). Nominal target spray distance {result['standoff_mm']:.2f} mm; gun-body collision checked at sampled poses.",
                adaptive_summary,
                f"Added {coverage['repair_strokes']} repair strokes; uncovered area {coverage['uncovered_area_mm2']:.2f} mm²; pass spacing {result['pitch_mm']:.2f} mm",
                f"Coverage search: {coverage['stop_reason']}.",
                f"Blocked baseline strokes (excluded, not credited): {coverage['blocked_baseline_strokes']}; coverage applies to all proposed strokes, not a filtered IK subset.",
                f"Geometric sample rejections: {result['rejected'] or 'none'}",
                f"{robot.upper()} — numerical candidates (URDF position limits), no robot collision, connected IK, dynamics or transfer certification."]
            for gid,info in sorted(result.get("world_x_groups",{}).items(),key=lambda item:int(item[0])):
                report.append(f"Group ID {gid}: best World X {info['world_x_m']:.4f} m · "
                              f"selected surface coverage {coverage_text(info['coverage_percent'],info['all_surface_samples_covered'])} · "
                              f"{info['covered_area_mm2']:.1f}/{info['target_area_mm2']:.1f} mm² · "
                              f"{info['uncovered_samples']} uncovered samples · "
                              f"{info['geometric_count']}/{info['total']} ({info['percent']:.2f}%) waypoint geometry · "
                              f"{info['retained_percent']:.2f}% retainable continuous samples · "
                              f"{info['tested_positions']}/{info['grid_positions']} X positions (complete grid); GPU batches {info['gpu_batches']}.")
                report.append(f"  X scan {info['search_min_x_m']:.4f}–{info['search_max_x_m']:.4f} m at "
                              f"{info['search_step_mm']:g} mm; "
                              f"maximum predicted coverage {coverage_text(info['search_best_coverage_percent'],info['search_best_complete'])}; "
                              f"generated-stroke coverage ceiling {coverage_text(info['generated_surface_ceiling_percent'],info['generated_surface_ceiling_complete'])}.")
            if archive is not None:
                report.append(f"Saved World X candidate archive: {archive_path}" if archive_path
                              else "World X candidates calculated but archive could not be saved.")
                for gid,entry in archive["groups"].items():
                    ranges=entry["sampled_ranges"]
                    detail=", ".join(f"{r['start_m']:.4f}–{r['end_m']:.4f} m ({r['tested_position_count']} tested)"
                                     for r in ranges[:6])
                    if len(ranges)>6:
                        detail+=f", +{len(ranges)-6} more ranges in archive"
                    scores=""
                    if entry["count"]:
                        surface_pct=coverage_text(entry["surface_coverage_percent"],entry["all_surface_samples_covered"])
                        retained_pct=coverage_text(entry["retained_waypoint_percent"],entry["retained_waypoint_percent"]==100.)
                        scores=f" · surface {surface_pct}, retained {retained_pct}"
                    report.append(f"Group {gid}: {entry['count']} candidate X positions · {entry['status']}"
                                  +scores+(f" · {detail}" if detail else ""))
                    if not entry["source_route_unchanged"]:
                        report.append("  Candidate scan used the original generated route; post-filter geometry differs. Recheck before future use.")
                report.append("Saved ranges describe tested samples only. Analyse Trajectory 2 must validate each candidate independently.")
            absent=set(result["surface_groups"].values())-{int(g) for g in result.get("world_x_groups",{})}
            for gid in sorted(absent):
                report.append(f"Group ID {gid}: no generated strokes; 0% selected surface coverage; no X recommendation.")
            report.append("World X recommendations are static planning hypotheses, not a conveyor schedule. "
                          "Confirm each group X when appending; AT2 validates the confirmed positions in simulation.")
            geometry=result.get("geometry_filter")
            if geometry is None:
                report.append(f"{robot.upper()} geometric filtering unavailable; ideal geometry is unverified.")
            else:
                report.append(f"{robot.upper()} geometric filtering: {geometry['rejected']} proven unreachable samples removed; "
                              f"{geometry['isolated']} isolated samples withheld (no continuous stroke).")
                if geometry.get("internal_withheld"):
                    report.append(f"{geometry['internal_withheld']} other points withheld with incomplete internal passes.")
                if geometry["rejected"]:
                    report.append(f"Coverage before {robot.upper()} filtering: {geometry['coverage_before_percent']:.2f}%; "
                                  f"retained strokes: {coverage['after_percent']:.2f}%.")
                    report.extend(f"  Surface {patch}: {count} geometric rejects"
                                  for patch,count in sorted(geometry["by_patch"].items()))
            for patch,summary in sorted(result["patch_summary"].items()):
                report.append(f"Surface {patch} · Group ID {summary['surface_group_id']}: {summary['requested_method']} → {summary['method'].replace('_',' ')}; {summary['groups']} strokes")
                if summary["method"]=="planar_circle":
                    report.append(f"  Nominal concentric passes: {summary['nominal_passes']}; additional full-ring repairs: {summary.get('repair_groups',0)}.")
                if summary.get("internal"):
                    bore=summary["internal"]
                    if "diameter_mm" in bore:
                        ends=", ".join("low-axis end" if end<0 else "high-axis end" for end in bore["open_ends"]) or "none"
                        report.append(f"  Bore Ø {bore['diameter_mm']:.1f} mm, depth {bore['depth_mm']:.1f} mm; open axial ends: {ends}; "
                                      f"max generated tilt {bore['max_design_tilt_deg']:.1f}°; sampled coating depths {bore['sampled_depth_range_mm']} mm.")
                    if bore.get("interrupted"):
                        report.append(f"  Interrupted cylinder; {bore.get('partial_groups',0)} independent arc candidates before final screening.")
                    if bore.get("reason"):
                        report.append("  Internal feasibility: "+bore["reason"])
                    if bore.get("rejections"):
                        report.append(f"  Internal search rejections: {bore['rejections']}")
                    if not summary["groups"]:
                        report.append("  No validated waypoint candidate retained for this bore; surface remains uncovered.")
                    report.append("  Gun-only sampled insertion/withdrawal; full arm approach and transfers require MoveIt validation.")
                stats=coverage["patches"].get(patch)
                if stats:
                    report.append(f"  Selected area: {stats['covered_mm2']:.1f}/{stats['area_mm2']:.1f} mm² covered; {summary.get('repair_groups',0)} repair strokes")
            full=[]
            if screen is not None:
                for name,groups in screen.items():
                    passed=sum(g.count("IK_CANDIDATE") for g in groups)
                    untested=sum(g.count("UNTESTED") for g in groups)
                    complete=[i for i,g in enumerate(groups) if g and all(x=="IK_CANDIDATE" for x in g)]
                    report.append(f"{name.upper()}: {passed}/{total} numerical IK candidates; {len(complete)}/{len(strokes)} all-point candidate strokes; {untested} untested.")
                    for patch in sorted(result["patch_summary"]):
                        indexes=[i for i,s in enumerate(strokes) if s["patch_id"]==patch]
                        if indexes:
                            num=sum(groups[i].count("IK_CANDIDATE") for i in indexes)
                            den=sum(len(groups[i]) for i in indexes)
                            report.append(f"  Surface {patch}: {num}/{den} samples")
                    if name==robot: full=complete
            else:
                report.append("Numerical screening unavailable: "+result.get("screen_error","not attempted"))
            report.append("Sample counts are not coating coverage. Unresolved samples are not proven unreachable.")
            self._remember_standard_waypoint_report(mesh,result,report)
            from ui.standard_waypoints_dialog import StandardWaypointReport
            dialog=StandardWaypointReport(np.asarray(mesh.vertices)*factor,np.asarray(mesh.faces),
                result,robot,report,self,world_product=product,camera=camera,robot_bases=robots,
                progress_log=getattr(self,"_standard_progress_log",""))
            if dialog.exec()!=QDialog.Accepted:
                return
            if dialog.choice=="candidates":
                strokes=[strokes[i] for i in full]
            elif dialog.choice!="all":
                return
            if robot in ("robot1","robot2","robot3") and result.get("world_x_groups"):
                from core.confirmed_world_x import confirmed_choices,confirm_strokes
                choices={}
                for gid,positions in confirmed_choices(result,strokes).items():
                    labels=[f"{x:.9f} m"+(" (recommended)" if i==0 else "")
                            for i,x in enumerate(positions)]
                    selected,ok=QInputDialog.getItem(self,"Confirm group World X",
                        f"Surface group {gid}: select its stationary planning X. "
                        "Alternatives require fresh full validation.",labels,0,False)
                    if not ok: return
                    choices[gid]=positions[labels.index(selected)]
                confirm_strokes(strokes,choices)
            if not self.viewer._interactive_spray_active:
                self._start_interactive_spray_path(resume_existing=True)
            if not self.viewer._interactive_spray_active:
                raise ValueError("Route recording could not be initialized.")
            records=draft_route_records(strokes,factor,actor,speed,float(self.robot_settings["waypoint_spacing_mm"]))
            merged=append_route_records(self.viewer._interactive_spray_records,records,gap_s=.01)
            self.viewer.clear_transfer_previews(render=False)
            self.viewer._interactive_spray_records=merged
            self.viewer.recorded_path_replay_button.setEnabled(False)
            self.viewer._interactive_spray_stroke_id=max(int(r["stroke_id"]) for r in merged)
            import time
            self.viewer._interactive_spray_start_timestamp=time.monotonic()-max(
                float(r.get("t_product_s",0.)) for r in merged)
            self.viewer._interactive_recorded_replay_timing=None
            self.viewer._interactive_deleted_point_undo_stack=[]
            self._fixed_x_export_state=None
            self._conveyor_export_state=None
            self.interactive_spray_path=None
            self.stage_completed[STAGE_SPRAY_TRAJECTORY]=False
            self.stage_completed[STAGE_SPRAY_SIMULATION]=False
            self.viewer._refresh_interactive_recorded_path_actor()
            self._refresh_recorded_spray_path_panel()
            self._refresh_workflow_ui()
            self.status_bar.showMessage("STANDARD CONTROL WAYPOINTS ADDED · FINISH SPRAY PATH TO MATERIALIZE THE FULL ROUTE")
        except Exception as exc:
            QMessageBox.warning(self,"Standard waypoints",str(exc))

    def _import_interactive_spray_route_csv(self):
        """Append predefined CSV groups without replacing the existing route."""
        if (
            self._operation_running
            or self.active_stage != STAGE_SPRAY_TRAJECTORY
            or self.current_mesh is None
            or not self._stage_available(STAGE_SPRAY_TRAJECTORY)
        ):
            return

        # Saved control-point groups are not yet finalized into route records.
        # Do not insert imported groups ahead of those pending drawing groups.
        if (
            getattr(self.viewer, "_interactive_pending_spray_strokes", [])
            or getattr(self.viewer, "_interactive_spray_stroke_input_poses", [])
            or getattr(self.viewer, "_interactive_spray_recording", False)
        ):
            QMessageBox.warning(
                self,
                "Import spray route",
                "Save any current drawing and finish the spray path before importing "
                "additional CSV groups. Existing waypoints will be preserved.",
            )
            return

        # The importer validates every selected file before changing records.
        # Keep the active drawing session intact on cancellation or failure.
        if not self.viewer._import_interactive_trajectory_csv(append=True):
            return

        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = False
        self.stage_completed[STAGE_SPRAY_SIMULATION] = False
        self.interactive_spray_path = None
        self._fixed_x_export_state = None
        self._conveyor_export_state = None
        self.viewer.set_recorded_path_page("route")
        if not self.viewer._interactive_spray_active:
            self._start_interactive_spray_path(resume_existing=True)
        self.viewer._refresh_interactive_recorded_path_actor()
        self.viewer.plotter.render()
        self.status_bar.showMessage(
            "CSV GROUPS ADDED · CONTINUE DRAWING OR IMPORT MORE CSV FILES"
        )
        self._refresh_recorded_spray_path_panel()
        self._refresh_workflow_ui()

    def _start_interactive_spray_path(self, resume_existing=False):
        """Start or continue mouse-driven spray recording on Stage 3."""
        if (
            self._operation_running
            or self.current_mesh is None
            or self.viewer._interactive_spray_active
        ):
            return

        if not self._source_unit_ready():
            QMessageBox.warning(
                self,
                "Coordinate Unit Required",
                "Select the actual coordinate unit before interactive spraying.",
            )
            return

        parameters = self._get_current_spray_parameters()
        mm_per_unit = float(MM_PER_UNIT[self.coordinate_unit])
        footprint = _calculate_spray_footprint(
            parameters["sprayer_profile"],
            float(parameters["standoff_mm"]),
        )
        try:
            self.viewer.start_interactive_spray_path(
                standoff=float(parameters["standoff_mm"]) / mm_per_unit,
                cone_angle_deg=float(footprint["included_angle_deg"]),
                sampling_spacing=(
                    float(self.robot_settings["waypoint_spacing_mm"]) / mm_per_unit
                ),
                sprayer_profile=parameters["sprayer_profile"],
                coating_process=parameters["coating_process"],
                excluded_face_mask=(
                    ~self._robot_paintable_mask(
                        np.asarray(self.current_stage1_result["patch_labels"]),
                        np.asarray(self.current_stage2_result["face_status_labels"]) == FACE_PAINTABLE_CANDIDATE)
                    if isinstance(self.current_stage2_result, dict)
                    and self.current_stage2_result.get("face_status_labels") is not None
                    else None
                ),
                resume_existing=bool(resume_existing),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Interactive Spray Path Error", str(exc))
            return
        self._refresh_workflow_ui()
        stage2_labels = np.asarray(
            self.current_stage2_result.get("face_status_labels", [])
            if isinstance(self.current_stage2_result, dict)
            else []
        )
        excluded_count = (
            int(np.count_nonzero(~self._robot_paintable_mask(
                np.asarray(self.current_stage1_result["patch_labels"]),
                stage2_labels == FACE_PAINTABLE_CANDIDATE)))
            if stage2_labels.shape == (len(self.current_mesh.faces),)
            else len(self.current_mesh.faces)
        )
        paintable_count = max(len(self.current_mesh.faces) - excluded_count, 0)
        action_text = (
            "CONTINUE SPRAYING"
            if resume_existing
            else "START SPRAYING"
        )
        self.status_bar.showMessage(
            f"{self.selected_robot.upper()}: {excluded_count} EXCLUDED FACES | "
            f"{action_text} | CAMERA VIEW ACTIVE | PRESS SPACE FOR SPRAY MODE"
        )
        self.analysis_summary.setText(
            "SPRAY TRAJECTORY\n\n"
            f"ROBOT PAINTABLE TRIANGLES: {paintable_count:,}\n"
            f"ROBOT EXCLUDED / UNCONFIRMED TRIANGLES: {excluded_count:,}\n"
            "Regions excluded for the selected robot are highlighted RED.\n"
            "The sprayer turns RED and deposition is disabled over those regions.\n\n"
            "Camera navigation is active on entry.\n"
            "Press SPACE to switch to spray mode.\n"
            "Move the mouse over paintable Stage 2 surfaces.\n"
            "Hold the left mouse button to paint and record the path.\n"
            "When all strokes are drawn, select GENERATE SPRAY ROUTE to build the spray points."
        )

    def _on_spray_samples_changed(self):
        """Refresh route-generation controls after a completed mouse stroke."""
        self._refresh_recorded_spray_path_panel()
        self._refresh_workflow_ui()

    def _on_manual_route_readiness_changed(self, ready):
        """Enable the next stage when independent spray strokes are finalized."""
        if getattr(self, "_suppress_route_readiness_callback", False):
            return
        ready = bool(ready)
        if any(r.get("_atx_side_edited") for r in self.viewer._interactive_spray_records):
            self._fixed_x_export_state=None
            self._confirmed_x_export_state=None
            self._conveyor_export_state=None
            self.stage_completed[STAGE_SPRAY_SIMULATION]=False
            ready=False
        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = ready
        if ready:
            timing = getattr(
                self.viewer, "_interactive_recorded_replay_timing", None
            ) or {}
            route = getattr(self, "interactive_spray_path", None)
            if isinstance(route, dict):
                route["spray_length_mm"] = float(timing.get("spray_distance_mm", 0.0))
                route["total_route_distance_mm"] = float(timing.get("spray_distance_mm", 0.0))
                route["estimated_duration_s"] = float(timing.get("estimated_duration_s", 0.0))
                route["route_timing"] = {
                    key: value for key, value in timing.items() if key != "timeline"
                }
                route["route_optimization"] = dict(
                    getattr(self.viewer, "_interactive_spray_route_optimization", {})
                )
                self._show_interactive_route_summary(route)
            self.status_bar.showMessage("INDEPENDENT SPRAY STROKES READY")
        else:
            self.status_bar.showMessage("DRAW SPRAY STROKES, THEN GENERATE THE ROUTE")
        self._refresh_workflow_ui()

    def _recorded_spray_group_metrics(self):
        """Return ordered per-group spray distance and time, excluding transfers."""
        records = list(getattr(self.viewer, "_interactive_spray_records", []))
        if not records:
            return []

        mm_factor = self.viewer._get_source_mm_factor()
        if mm_factor is None or not np.isfinite(mm_factor) or mm_factor <= 0.0:
            mm_factor = 1.0
        speed = max(float(self.robot_settings.get("painting_speed_mm_s", 150.0)), 1e-9)

        grouped = {}
        for record in records:
            if not bool(record.get("spray_on", True)):
                continue
            group_id = int(record.get("group_id", int(record.get("stroke_id", 0)) + 1))
            grouped.setdefault(group_id, []).append(record)

        result = []
        for group_id, group_records in grouped.items():
            # One mouse gesture can contain multiple safe contiguous runs.
            # Sum only within each run; never count a fictitious connector
            # between internal collision/excluded-face boundaries.
            runs = {}
            for record in group_records:
                segment_id = int(record.get("stroke_id", group_id - 1))
                runs.setdefault(segment_id, []).append(record)
            distance_units = 0.0
            for run_records in runs.values():
                run_records=run_records[0].get("_standard_guide") or run_records
                points = np.asarray(
                    [record["nozzle_point_product"] for record in run_records],
                    dtype=np.float64,
                ).reshape(-1, 3)
                if len(points) > 1:
                    distance_units += float(
                        np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
                    )
            distance_mm = distance_units * mm_factor
            from core.atx_route_draft import group_speed
            try:atx_speed=group_speed(group_records,20.,350.)
            except ValueError:atx_speed=None
            timing_distance_mm=distance_mm
            if atx_speed is not None and all(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
                                             for r in group_records):
                timing_distance_mm=sum(float(np.linalg.norm(np.diff(
                    [r["surface_point_product"] for r in (run[0].get("_standard_guide") or run)],
                    axis=0),axis=1).sum())*mm_factor for run in runs.values())
            default_speed=(float(self.robot_settings["at2_min_paint_speed_mm_s"])
                if all(r.get("_hole_route") or r.get("surface_point_source")=="HOLE_INSERTION_PLANE"
                       for r in group_records) else speed)
            effective_speed=atx_speed if atx_speed is not None else min([default_speed]+[float(r["_analysed_bore_speed_mm_s"])
                    for r in group_records if r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"
                    and r.get("_analysed_bore_configured_mm_s")==speed])
            draw_order = min(
                int(record.get("_draw_order", group_id))
                for record in group_records
            )
            result.append({
                "group_id": group_id,
                "surface_group_ids": tuple(sorted({int(r["surface_group_id"]) for r in group_records if r.get("surface_group_id") is not None})),
                "draw_order": draw_order,
                "distance_mm": distance_mm,
                "duration_s": timing_distance_mm / effective_speed,
                "atx_speed":atx_speed,
                "materialized_repeat_count": max(int(r.get("_materialized_repeat_count", 1)) for r in group_records),
                "repeat_count": max(
                    1,
                    int(group_records[0].get("_repeat_count", 1)),
                ),
            })
        from core.recorded_painting_areas import aggregate_area_metrics
        return aggregate_area_metrics(records,result,conveyor_mm_s=float(self.world_robot_settings["workspace_conveyor_speed_mm_s"]))

    def _on_recorded_spray_group_selected(self,current,previous=None):
        if getattr(self,"_recorded_spray_list_updating",False):
            return
        list_widget=self.recorded_spray_group_list
        selected_id=int(current.data(Qt.UserRole)) if current is not None else None
        for i in range(list_widget.count()):
            item=list_widget.item(i)
            row=list_widget.itemWidget(item)
            if row is None:
                continue
            active=selected_id is not None and item.data(Qt.UserRole)==selected_id
            if row.property("groupSelected")!=active:
                row.setProperty("groupSelected",active)
                row.style().unpolish(row); row.style().polish(row)
                row.update()
        self.viewer.set_recorded_group_highlight(selected_id)

    def _clear_recorded_spray_group_selection(self):
        if hasattr(self,"recorded_spray_group_list"):
            self.recorded_spray_group_list.setCurrentRow(-1)
            self.recorded_spray_group_list.clearSelection()
        if hasattr(self,"viewer"):
            self.viewer.set_recorded_group_highlight(None)

    def _refresh_recorded_spray_path_panel(self):
        """Refresh both route-generation and simulation views of spray group order."""
        if not hasattr(self, "recorded_spray_group_list"):
            return

        metrics = self._recorded_spray_group_metrics()
        total_distance = sum(
            item["distance_mm"] * item["repeat_count"] for item in metrics
        )
        total_duration = sum(
            item["duration_s"] * item["repeat_count"] for item in metrics
        )
        total_text = (
            f"TOTAL SPRAY LENGTH: {total_distance:.1f} mm\n"
            + (f"TOTAL SPRAY-ON TIME: {total_duration:.2f} s"
               if any(m.get("side_source_group") is not None for m in metrics)
               else f"TOTAL EXECUTION TIME: {self.viewer._format_route_time(total_duration)}")
        )

        list_widget=self.recorded_spray_group_list
        has_side=any(m.get("side_source_group") is not None for m in metrics)
        # The chronological side strokes already have assigned conveyor slots.
        # Dragging/renumbering their parent area would invalidate those slots.
        list_widget.setDragEnabled(not has_side)
        list_widget.setAcceptDrops(not has_side)
        self.recorded_spray_path_empty_label.setVisible(not metrics)
        list_widget.setVisible(bool(metrics))
        self.recorded_spray_path_total_label.setText(total_text)
        signature=tuple((m["group_id"],m["draw_order"],m["distance_mm"],m["duration_s"],m["repeat_count"],m["materialized_repeat_count"],m["surface_group_ids"],m.get("atx_speed"),m.get("member_ids"),m.get("area_x"),m.get("surface_count"),m.get("speed_range"),m.get("area_time_s"),m.get("paint_average_speed_mm_s"))
                        for m in metrics)
        if signature==getattr(self,"_recorded_spray_panel_signature",None) and list_widget.count()==len(metrics):
            return
        selected_item=list_widget.currentItem()
        selected_id=selected_item.data(Qt.UserRole) if selected_item is not None else None
        self._recorded_spray_list_updating=True
        updates=list_widget.updatesEnabled()
        list_widget.setUpdatesEnabled(False)
        try:
            list_widget.clear()

            for index, metric in enumerate(metrics, start=1):
                item = QListWidgetItem()
                item.setData(Qt.UserRole, int(metric["group_id"]))
                item.setSizeHint(QSize(350, 76))
                list_widget.addItem(item)

                row = QWidget()
                row.setObjectName("SprayGroupHudRow")
                row.setAttribute(Qt.WA_StyledBackground, True)
                row.setStyleSheet(
                    "QWidget#SprayGroupHudRow {"
                    " background-color: rgba(31, 42, 54, 185);"
                    " border: none;"
                    " border-bottom: 1px solid #3A4A5A;"
                    "}"
                    "QWidget#SprayGroupHudRow[groupSelected=true] {"
                    " background-color: #214555;"
                    " border-left: 3px solid #00E5FF;"
                    "}"
                    "QLabel#SprayGroupName {"
                    " color: #E6EDF4;"
                    " font-size: 12px;"
                    " font-weight: 700;"
                    "}"
                    "QLabel#SprayGroupMetric {"
                    " color: #AEBECD;"
                    " font-size: 10px;"
                    "}"
                )
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(10, 5, 8, 5)
                row_layout.setSpacing(10)

                side=metric.get("side_source_group")
                group_label = QLabel(f"SIDE GROUP {side}" if side is not None else f"SPRAY {int(metric['draw_order'])}")
                group_label.setObjectName("SprayGroupName")
                group_label.setMinimumWidth(76)
                row_layout.addWidget(group_label)

                metric_layout = QVBoxLayout()
                metric_layout.setContentsMargins(0, 0, 0, 0)
                metric_layout.setSpacing(2)

                length_label = QLabel(f"LENGTH  {metric['distance_mm']:.1f} mm")
                length_label.setObjectName("SprayGroupMetric")
                metric_layout.addWidget(length_label)

                time_label = QLabel(
                    f"TIME  {self.viewer._format_route_time(metric['duration_s'])}"+
                    (f" · {metric['atx_speed']:.2f} mm/s" if metric.get("atx_speed") is not None else "")
                )
                if side is not None and metric.get("area_time_s") is not None:
                    time_label.setText(f"AREA {metric['area_time_s']:.2f} s · PAINT {metric['duration_s']:.2f} s")
                    time_label.setToolTip("Area time includes spray-off/idle. Paint time is the sum of scheduled stroke durations.")
                time_label.setObjectName("SprayGroupMetric")
                metric_layout.addWidget(time_label)
                if side is not None:
                    rate=metric.get("paint_average_speed_mm_s")
                    bounds=metric.get("speed_range")
                    if rate is not None:
                        detail_speed=f"CRUISE {rate:.2f} mm/s"
                        if bounds and bounds[1]-bounds[0]>1e-7:detail_speed+=f" ({bounds[0]:.1f}–{bounds[1]:.1f})"
                        speed_label=QLabel(detail_speed)
                        speed_label.setObjectName("SprayGroupMetric")
                        speed_label.setWordWrap(True)
                        metric_layout.addWidget(speed_label)
                    item.setSizeHint(QSize(350,96))
                    area=metric.get("area_x")
                    detail=f"{metric['stroke_count']} vertical strokes · {metric['surface_count']} surfaces"
                    if area:detail+=f" · X {area[0]:.4f}–{area[1]:.4f} m"
                    surface_group_label=QLabel(detail)
                    surface_group_label.setWordWrap(True)
                    surface_group_label.setObjectName("SprayGroupMetric")
                    metric_layout.addWidget(surface_group_label)
                elif metric["surface_group_ids"]:
                    surface_group_label=QLabel("SURFACE GROUP  "+", ".join(map(str,metric["surface_group_ids"])))
                    surface_group_label.setObjectName("SprayGroupMetric")
                    metric_layout.addWidget(surface_group_label)
                row_layout.addLayout(metric_layout, 1)

                repeat_layout = QVBoxLayout()
                repeat_layout.setContentsMargins(0, 0, 0, 0)
                repeat_layout.setSpacing(2)
                repeat_label = QLabel("REPEAT")
                repeat_label.setObjectName("SprayGroupMetric")
                repeat_spin = QSpinBox()
                repeat_spin.setRange(1, 99)
                baked = int(metric.get("materialized_repeat_count", 1))
                repeat_spin.setValue(baked if baked > 1 else int(metric.get("repeat_count", 1)))
                repeat_spin.setEnabled(baked == 1 and side is None)
                if baked > 1:
                    repeat_label.setText("ROUNDS")
                repeat_spin.setFixedWidth(62)
                repeat_spin.setToolTip(
                    "All rounds are already part of the waypoint route. Regenerate the original group to change the count."
                    if baked > 1 else
                    "Set passes before AT2/AT3. All rounds are expanded and solved together; "
                    "closed paths keep direction, open paths alternate direction."
                )
                repeat_spin.valueChanged.connect(
                    lambda value, gid=int(metric["group_id"]):
                        self._set_recorded_spray_group_repeat_count(gid, value)
                )
                repeat_layout.addWidget(repeat_label)
                repeat_layout.addWidget(repeat_spin)
                if side is not None:
                    repeat_label.setText("FIXED")
                    repeat_spin.setToolTip("Side strokes have fixed ATX conveyor slots; rerun optimization for more passes.")
                row_layout.addLayout(repeat_layout)

                delete_button = QPushButton()
                delete_button.setObjectName("SprayGroupDeleteButton")
                delete_button.setFixedSize(30, 30)
                delete_button.setIcon(self.style().standardIcon(QStyle.SP_TrashIcon))
                delete_button.setIconSize(QSize(15, 15))
                delete_button.setToolTip(
                    (f"Delete SIDE GROUP {side} (all vertical strokes)" if side is not None else f"Delete SPRAY {int(metric['draw_order'])}")
                )
                delete_button.setAccessibleName(
                    (f"Delete SIDE GROUP {side} (all vertical strokes)" if side is not None else f"Delete SPRAY {int(metric['draw_order'])}")
                )
                delete_button.setStyleSheet(
                    "QPushButton#SprayGroupDeleteButton {"
                    " background: transparent;"
                    " color: #AAB8C5;"
                    " border: 1px solid transparent;"
                    " border-radius: 5px;"
                    " padding: 3px;"
                    "}"
                    "QPushButton#SprayGroupDeleteButton:hover {"
                    " background-color: #493039;"
                    " border: 1px solid #76505A;"
                    "}"
                    "QPushButton#SprayGroupDeleteButton:pressed {"
                    " background-color: #352027;"
                    "}"
                )
                group_id = int(metric["group_id"])
                delete_button.clicked.connect(
                    lambda checked=False, gid=group_id:
                        self._confirm_delete_recorded_spray_group(gid)
                )
                row_layout.addWidget(
                    delete_button,
                    0,
                    Qt.AlignRight | Qt.AlignVCenter,
                )

                list_widget.setItemWidget(item, row)
                list_widget.watch_group_row(row,metric["group_id"])
                if selected_id==metric["group_id"]:
                    list_widget.setCurrentItem(item)
            if selected_id is None or not any(m["group_id"]==selected_id for m in metrics):
                list_widget.setCurrentRow(-1)
                list_widget.clearSelection()
            self._recorded_spray_panel_signature=signature
        finally:
            list_widget.setUpdatesEnabled(updates)
            self._recorded_spray_list_updating=False
        self._on_recorded_spray_group_selected(list_widget.currentItem())

    def _set_recorded_spray_group_repeat_count(self, group_id, repeat_count):
        """Set the number of passes to materialize at the next AT2/AT3 run."""
        if self._recorded_spray_list_updating or self._operation_running:
            return
        try:
            group_id = int(group_id)
            repeat_count = max(1, min(99, int(repeat_count)))
        except (TypeError, ValueError):
            return

        records = getattr(self.viewer, "_interactive_spray_records", [])
        from core.recorded_painting_areas import recorded_areas
        if any(a["group_id"]==group_id and a["side_source_group"] is not None for a in recorded_areas(records)):
            return
        changed = False
        for record in records:
            record_group_id = int(
                record.get("group_id", int(record.get("stroke_id", 0)) + 1)
            )
            if record_group_id == group_id and int(record.get("_materialized_repeat_count", 1)) == 1:
                if record.get("_repeat_count", 1) != repeat_count:
                    record["_repeat_count"] = repeat_count
                    changed = True
        if changed:
            self._fixed_x_export_state = None
            self._confirmed_x_export_state = None
            self._conveyor_export_state = None
            self._refresh_recorded_spray_path_panel()
            self.status_bar.showMessage(
                f"SPRAY GROUP {group_id} REPEAT COUNT: {repeat_count} · RUN AT2 AGAIN"
            )

    def _confirm_delete_recorded_spray_group(self, group_id):
        """Ask for confirmation before removing one recorded spray group."""
        if self._recorded_spray_list_updating or self._operation_running:
            return

        try:
            group_id = int(group_id)
        except (TypeError, ValueError):
            return

        from core.recorded_painting_areas import recorded_areas
        area=next((a for a in recorded_areas(self.viewer._interactive_spray_records) if a["group_id"]==group_id),None)
        label=(f"SIDE GROUP {area['side_source_group']} ({len(area['member_ids'])} vertical strokes)"
               if area and area["side_source_group"] is not None else f"SPRAY GROUP {group_id}")
        answer = QMessageBox.question(
            self,
            "DELETE SPRAY GROUP",
            (
                f"Delete {label}?\n\n"
                "Only the selected spray group will be deleted. "
                "The current page, camera, and view mode will remain unchanged.\n\n"
                "Use BACK when you want to navigate to another page."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._delete_recorded_spray_group(group_id)

    def _delete_recorded_spray_group(self, group_id):
        """Delete the selected spray group without changing the current view."""
        if self._recorded_spray_list_updating or self._operation_running:
            return

        try:
            group_id = int(group_id)
        except (TypeError, ValueError):
            return

        records = list(getattr(self.viewer, "_interactive_spray_records", []))
        if not records:
            return

        # Remove only records belonging to the selected user gesture.
        # Keep every surviving group_id and stroke_id unchanged: these IDs
        # are also used by the route actor and playback segmentation, and
        # compacting group IDs here can make unrelated strokes collide.
        from core.recorded_painting_areas import area_member_ids,execution_group_id,recorded_areas
        removed=area_member_ids(records,group_id)
        remaining_records = [record for record in records if execution_group_id(record) not in removed]
        if len(remaining_records) == len(records):
            return

        remaining_group_ids = []
        for record in remaining_records:
            remaining_id = int(record.get(
                "group_id",
                int(record.get("stroke_id", 0)) + 1,
            ))
            if remaining_id not in remaining_group_ids:
                remaining_group_ids.append(remaining_id)

        self.viewer._interactive_spray_records = remaining_records

        # Rebuild route metrics/actors without allowing the readiness signal
        # to trigger a wider workflow refresh during this delete-only action.
        if remaining_records:
            was_suppressed = getattr(
                self, "_suppress_route_readiness_callback", False
            )
            self._suppress_route_readiness_callback = True
            try:
                self.viewer._optimize_interactive_recorded_path()
            finally:
                self._suppress_route_readiness_callback = was_suppressed
        else:
            self.viewer._interactive_spray_route_optimization = {}
            self.viewer._interactive_recorded_replay_timing = {}
            self.viewer._interactive_route_optimization_metrics = {}

        self.viewer._refresh_interactive_recorded_path_actor()

        # A generated trajectory based on the deleted group is stale, but
        # the active page, camera, view mode, and recording session are intact.
        self.interactive_spray_path = None
        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = False
        self.stage_completed[STAGE_SPRAY_SIMULATION] = False
        self._refresh_recorded_spray_path_panel()

        self._refresh_workflow_ui()
        self.status_bar.showMessage(
            f"SPRAY GROUP {group_id} DELETED · "
            f"{len(recorded_areas(remaining_records))} GROUP(S) REMAIN · "
            "CURRENT PAGE AND VIEW UNCHANGED"
        )

    def _on_recorded_spray_groups_reordered(self):
        """Apply the visible list order to the actual route records and replay."""
        if self._recorded_spray_list_updating or self._operation_running:
            return

        source_list = self.sender()
        list_widget = (
            source_list
            if source_list is self.recorded_spray_group_list
            else self.recorded_spray_group_list
        )
        ordered_group_ids = [
            int(list_widget.item(index).data(Qt.UserRole))
            for index in range(list_widget.count())
        ]
        if not ordered_group_ids:
            return

        records = list(getattr(self.viewer, "_interactive_spray_records", []))
        if any(r.get("_atx_side_source_group") is not None for r in records):
            self._recorded_spray_panel_signature=None
            self._refresh_recorded_spray_path_panel()
            return
        grouped_records = {}
        for record in records:
            group_id = int(record.get("group_id", int(record.get("stroke_id", 0)) + 1))
            grouped_records.setdefault(group_id, []).append(record)

        if set(ordered_group_ids) != {
            group_id for group_id, group_records in grouped_records.items()
            if any(bool(record.get("spray_on", True)) for record in group_records)
        }:
            self._refresh_recorded_spray_path_panel()
            return

        reordered_records = []
        for new_index, old_group_id in enumerate(ordered_group_ids):
            new_group_id = new_index + 1
            for record in grouped_records.get(old_group_id, []):
                updated = dict(record)
                # Keep the first-drawn identity separate from mutable execution order.
                updated["_draw_order"] = int(
                    updated.get("_draw_order", old_group_id)
                )
                updated["group_id"] = new_group_id
                updated["stroke_id"] = (
                    new_index if bool(updated.get("spray_on", True))
                    else -new_group_id
                )
                reordered_records.append(updated)

        self._clear_recorded_spray_group_selection()
        self.viewer._interactive_spray_records = reordered_records
        self.viewer._optimize_interactive_recorded_path()
        self.viewer._interactive_spray_route_optimization["stroke_order"] = (
            "USER_DEFINED_DRAG_AND_DROP"
        )
        self.viewer._refresh_interactive_recorded_path_actor()

        route = self.interactive_spray_path
        if isinstance(route, dict):
            mm_factor = self.viewer._get_source_mm_factor() or 1.0
            route.update({
                "nozzle_points_product": np.asarray(
                    [item["nozzle_point_product"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "surface_points_product": np.asarray(
                    [item["surface_point_product"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "spray_directions_product": np.asarray(
                    [item["spray_direction_product"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "nozzle_points_world": np.asarray(
                    [item["nozzle_point_world"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "surface_points_world": np.asarray(
                    [item["surface_point_world"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "spray_directions_world": np.asarray(
                    [item["spray_direction_world"] for item in reordered_records], dtype=float
                ).reshape(-1, 3),
                "timestamps_monotonic_s": np.asarray(
                    [item["timestamp"] for item in reordered_records], dtype=float
                ),
                "spray_poses_product": np.asarray([
                    [
                        item.get("t_product_s", item["timestamp"]),
                        *np.asarray(item["nozzle_point_product"], dtype=float).tolist(),
                        *np.asarray(item["quaternion_product_xyzw"], dtype=float).tolist(),
                    ]
                    for item in reordered_records
                ], dtype=float).reshape(-1, 8),
                "face_indices": np.asarray(
                    [item["face_index"] for item in reordered_records], dtype=np.int64
                ),
                "stroke_ids": np.asarray(
                    [item["stroke_id"] for item in reordered_records], dtype=np.int64
                ),
                "group_ids": np.asarray(
                    [item["group_id"] for item in reordered_records], dtype=np.int64
                ),
                "route_timing": {
                    key: value
                    for key, value in (self.viewer._interactive_recorded_replay_timing or {}).items()
                    if key != "timeline"
                },
                "route_optimization": dict(
                    getattr(self.viewer, "_interactive_spray_route_optimization", {})
                ),
                "route_optimization_metrics": dict(
                    getattr(self.viewer, "_interactive_route_optimization_metrics", {})
                ),
            })
            timing = self.viewer._interactive_recorded_replay_timing or {}
            route["spray_length_mm"] = float(timing.get("spray_distance_mm", 0.0))
            route["total_route_distance_mm"] = float(timing.get("total_route_distance_mm", 0.0))
            route["estimated_duration_s"] = float(timing.get("estimated_duration_s", 0.0))
            route["route_length_product_units"] = (
                route["spray_length_mm"] / float(mm_factor)
            )

        self._show_interactive_route_summary(route)
        self._refresh_recorded_spray_path_panel()
        self.status_bar.showMessage(
            "SPRAY GROUP ORDER UPDATED · PATH SHAPES AND DIRECTIONS PRESERVED"
        )

    def _on_route_next_clicked(self):
        """Open spray simulation and show a loading state during initialization."""
        if (
            self._simulation_loading
            or self._operation_running
            or self.interactive_spray_path is None
            or not self.stage_completed.get(STAGE_SPRAY_TRAJECTORY, False)
        ):
            return

        self._simulation_loading = True
        self.route_next_button.setEnabled(False)
        self.route_next_button.setText("LOADING SPRAY SIMULATION...")
        self.simulation_loading_progress.show()
        self.status_bar.showMessage("LOADING SPRAY SIMULATION...")
        QApplication.processEvents()

        try:
            self._select_workflow_stage(STAGE_SPRAY_SIMULATION)
        except Exception as exc:
            traceback.print_exc()
            self.status_bar.showMessage(
                f"SPRAY SIMULATION COULD NOT BE OPENED: {exc}"
            )
            QMessageBox.critical(
                self, "Spray Simulation", str(exc)
            )
        finally:
            self._simulation_loading = False
            self.simulation_loading_progress.hide()
            self._refresh_workflow_ui()

    def _on_hole_insertion_depth_changed(self, depth_mm, max_depth_mm):
        if float(depth_mm) < 0.0:
            self.hole_insertion_depth_panel.hide()
            return
        depth = float(depth_mm)
        maximum = max(float(max_depth_mm), 0.0)
        self.hole_insertion_depth_value.setText(f"{depth:.1f} mm")
        active_button = self._right_section_buttons.get("active_workflow")
        if active_button is not None and not active_button.isChecked():
            active_button.setChecked(True)
        if maximum > 0.0:
            ratio = max(0.0, min(depth / maximum, 1.0))
            self.hole_insertion_depth_bar.setValue(int(round(ratio * 1000.0)))
            self.hole_insertion_depth_range.setText(
                f"0 mm  |  HOLE END: {maximum:.1f} mm"
            )
        else:
            self.hole_insertion_depth_bar.setValue(0)
            self.hole_insertion_depth_range.setText(
                "DEPTH FROM HOLE ENTRY  |  END DEPTH UNKNOWN"
            )
        self.hole_insertion_depth_panel.show()

    def _toggle_hole_circle_mode(self):
        if not bool(getattr(self.viewer, "_interactive_spray_active", False)):
            return
        enabled = not bool(
            getattr(self.viewer, "_interactive_hole_circle_mode", False)
        )
        result = self.viewer.set_hole_circle_mode(enabled)
        if enabled and not result:
            self.status_bar.showMessage(
                "HOLE CIRCLE: could not enter circle mode. Start inside a detected compatible hole."
            )
            return
        self.status_bar.showMessage(
            "HOLE ROUTE MODE | SET INSERTION DEPTH WITH WHEEL, THEN CLICK WAYPOINTS"
            if result
            else "HOLE ROUTE MODE OFF"
        )
        self._refresh_workflow_ui()

    def _save_interactive_spray_group(self):
        """Commit the clicked surface points as one independent spray group."""
        if self._operation_running:return
        if self._pending_atx_routes() and not getattr(self.viewer,"_interactive_spray_stroke_input_poses",[]):
            self._commit_atx_handoff()
            return
        if not self.viewer._interactive_spray_active:return
        committed = self.viewer.commit_interactive_spray_group()
        if committed < 2:
            self.status_bar.showMessage(
                "GROUP SAVE REQUIRES AT LEAST TWO DISTINCT SURFACE POINTS."
            )
            return
        pending = len(
            getattr(self.viewer, "_interactive_pending_spray_strokes", []) or []
        )
        existing_ids = [
            int(item.get("group_id", int(item.get("stroke_id", -1)) + 1))
            for item in (getattr(self.viewer, "_interactive_spray_records", []) or [])
            if isinstance(item, dict)
        ]
        saved_group = max(existing_ids, default=0) + pending
        self.status_bar.showMessage(
            f"GROUP {saved_group} SAVED | {committed} CONTROL POINTS"
        )
        self._refresh_workflow_ui()

    def _materialize_atx_records(self, records):
        """CAD-check ATX drafts without mutating the viewer until successful."""
        hole_checks=0
        if any("_atx_sparse_control_id" in r or r.get("_atx_side_edited") for r in records):
            from core.atx_route_draft import finish_sparse_groups
            from ui.world_robot_settings import workspace_motion_settings
            factor=float(MM_PER_UNIT[self.coordinate_unit])
            profile=dict(self._get_current_spray_parameters()["sprayer_profile"])
            footprint=_calculate_spray_footprint(profile,float(profile["standoff_mm"]))
            profile["spray_cone_angle_deg"]=float(footprint["included_angle_deg"])
            labels=np.asarray(self.current_stage1_result["patch_labels"],int)
            allowed=self._robot_paintable_mask(labels,(np.asarray(self.current_stage2_result["face_status_labels"])==FACE_PAINTABLE_CANDIDATE)&(labels>=0))
            motion=workspace_motion_settings(self.world_robot_settings)
            def hole_sample_validator(point,quaternion):
                nonlocal hole_checks
                hole_checks+=1
                from scipy.spatial.transform import Rotation
                # Collision helpers use this same mesh transform.
                matrix=self.viewer._interactive_spray_transform
                nozzle=matrix[:3,:3]@(np.asarray(point)/factor)+matrix[:3,3]
                direction=matrix[:3,:3]@Rotation.from_quat(quaternion).as_matrix()[:,2]
                direction/=np.linalg.norm(direction)
                _,gun=self.viewer._interactive_build_gun_visual(nozzle,direction,render=False)
                return (self.viewer._interactive_spray_surface is not None
                        and not self.viewer._interactive_check_gun_collision(gun)
                        and not self.viewer._interactive_hole_spray_plume_touches_wall(nozzle,direction))
            records=finish_sparse_groups(records,
                np.asarray(self.current_mesh.vertices,float)*factor,np.asarray(self.current_mesh.faces,int),
                labels,allowed,profile,float(self.robot_settings["waypoint_spacing_mm"]),
                fixed_x_tilt_limit(self.robot_settings),factor,self.viewer.get_product_transform(),
                motion["workspace_conveyor_speed_mm_s"]/1000.,
                float(self.robot_settings["at2_min_paint_speed_mm_s"]),
                float(self.robot_settings["at2_max_paint_speed_mm_s"]),
                hole_sample_validator=hole_sample_validator,
                preferred_speed=float(self.robot_settings["painting_speed_mm_s"]))
        return records,hole_checks

    def _finish_interactive_spray_path(self):
        """Finalize only after ATX is available for the current product."""
        if self._operation_running or getattr(self,"_finishing_spray_route",False):return
        if not self._atx_finish_available():return
        handoff=self._atx_handoff
        if handoff.get("side_groups",set())-handoff.get("applied_groups",set()):
            # Finish consumes pending groups only when no subset was already
            # applied. Tell the operator if side surfaces would be omitted.
            planned={r["group"] for r in handoff["routes"]} if not self._atx_applied_for_finish() else set()
            missing=handoff["side_groups"]-handoff.get("applied_groups",set())-planned
            if missing and QMessageBox.question(self,"Unapplied side surfaces",
                "Some side surfaces are not applied. Use OPTIMIZE SIDE SURFACE and apply their routes first, "
                "or finish only the currently selected groups. Finish without these side surfaces?",
                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
        uncommitted = [
            item for item in (
                getattr(self.viewer, "_interactive_spray_stroke_input_poses", []) or []
            )
            if isinstance(item, dict) and not item.get("_stroke_break", False)
        ]
        if uncommitted:
            QMessageBox.warning(
                self,
                "Unsaved Spray Group",
                "Save the current control points with GROUP SAVE before finishing the route.",
            )
            return

        # On closing the report without Apply, consume the selected ATX
        # routes. If the operator applied a subset, finish that subset only.
        if not self._atx_applied_for_finish():
            if not self._commit_atx_handoff(finish=True):
                return
        if not self.viewer._interactive_spray_active and any(r.get("_atx_side_edited") for r in getattr(self.viewer,"_interactive_spray_records",[])):
            self._start_interactive_spray_path(resume_existing=True)
        if not self.viewer._interactive_spray_active:return
        if getattr(self.viewer,"_interactive_pending_spray_strokes",[]):
            QMessageBox.warning(self,"ATX required",
                "Some drawn groups have not been applied through ATX. Analyse and apply them before finishing.")
            return

        # Give Qt a chance to paint the loading state before route optimization.
        self.route_generation_progress.show()
        self.status_bar.showMessage(
            "GENERATING SPRAY ROUTE... PLEASE WAIT"
        )
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self._finishing_spray_route=True
        self.finish_spray_path_button.setEnabled(False)
        from PySide6.QtCore import QEventLoop
        previous_suppression=getattr(self,"_suppress_route_readiness_callback",False)
        self._suppress_route_readiness_callback=True
        error=None
        from time import perf_counter
        finish_started=perf_counter()
        hole_checks=0
        try:
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
            records=self.viewer._interactive_spray_records
            self.viewer._interactive_spray_records,hole_checks=self._materialize_atx_records(records)
            result = self.viewer.finish_interactive_spray_path()
        except Exception as exc:
            error=str(exc)
        finally:
            print(f"[FINISH SPRAY PATH] {perf_counter()-finish_started:.2f}s · "
                  f"{hole_checks} manual hole CAD checks",flush=True)
            self._suppress_route_readiness_callback=previous_suppression
            self._finishing_spray_route=False
            self.route_generation_progress.hide()
            QApplication.restoreOverrideCursor()
            self._refresh_workflow_ui()
        if error is not None:
            self._refresh_workflow_ui()
            QMessageBox.critical(self,"Spray Route Generation Error",error)
            return
        self.interactive_spray_path = result
        if result is None:
            self.status_bar.showMessage("INTERACTIVE SPRAY PATH CANCELLED")
            self._refresh_workflow_ui()
            return

        route_timing = getattr(
            self.viewer, "_interactive_recorded_replay_timing", None
        ) or {}
        route_ready = route_timing.get("safety_status") == "SAFE"
        self.stage_completed[STAGE_SPRAY_TRAJECTORY] = bool(route_ready)
        self.stage_completed[STAGE_SPRAY_SIMULATION] = False
        self.viewer.set_recorded_path_page("route", refresh_route=False)
        self._refresh_workflow_ui()

        nozzle_points = np.asarray(result["nozzle_points_product"], dtype=float)
        spray_distance = float(result.get("spray_length_mm", 0.0))
        self.analysis_summary.setText(
            "INDEPENDENT INTERACTIVE SPRAY STROKES\n\n"
            f"RECORDED SPRAY POSES: {len(nozzle_points):,}\n"
            f"SPRAY GROUPS: {len(np.unique(result.get('group_ids', result.get('stroke_ids', [])))):,}\n"
            f"SPRAY DISTANCE: {spray_distance:.1f} mm\n"
            f"ESTIMATED SPRAY TIME: {self.viewer._format_route_time(float(result.get('estimated_duration_s', 0.0)))}\n"
            f"{self._route_speed_summary(result)}\n\n"
            "Each group is an independent spray stroke.\n"
            "No line, sample, or interpolation is inserted between groups.\n"
            "MoveIt2 plans robot transfer motion between groups."
        )
        self.status_bar.showMessage(
            f"SPRAY ROUTE GENERATED | {len(np.unique(result.get('group_ids', result.get('stroke_ids', []))))} INDEPENDENT GROUPS | SPRAY {spray_distance:.1f} mm"
        )
        self.route_next_button.setVisible(True)
        self.route_next_button.setEnabled(True)
        self.route_edit_button.setVisible(True)
        self.route_edit_button.setEnabled(True)
        self._show_interactive_route_summary(result)
        self._refresh_workflow_ui()

    def _route_speed_summary(self, result):
        speeds = (result.get("route_timing") or {}).get("atx_speeds_mm_s", [])
        if speeds:
            return "ATX GROUP SPEEDS: " + ", ".join(f"{s:.2f}" for s in speeds) + " mm/s"
        return f"ROBOT SPEED: {float(self.robot_settings['painting_speed_mm_s']):.1f} mm/s (configured)"

    def _show_interactive_route_summary(self, result):
        """Summarize independent spray strokes without transfer geometry."""
        if not isinstance(result, dict):
            return
        spray_distance = float(result.get("spray_length_mm", 0.0))
        groups = len(np.unique(result.get("group_ids", result.get("stroke_ids", []))))
        self.summary_chart.hide()
        self.summary_section.setText("ROUTE GENERATION")
        self.analysis_summary.setStyleSheet("color: #00E676;")
        self.analysis_summary.setText(
            "INDEPENDENT SPRAY STROKES READY FOR SIMULATION\n\n"
            f"RECORDED SPRAY POSES: {len(result.get('nozzle_points_product', [])):,}\n"
            f"SPRAY GROUPS: {groups:,}\n"
            f"SPRAY DISTANCE: {spray_distance:.1f} mm\n"
            f"{self._route_speed_summary(result)}\n\n"
            "Each group is a separate spray stroke.\n"
            "No inter-stroke connector or interpolated spray path exists.\n"
            "MoveIt2 plans transfer motion between groups."
        )

    def _show_spray_simulation_summary(self):
        self.summary_chart.hide()
        self.summary_section.setText("SPRAY SIMULATION")
        self.analysis_summary.setStyleSheet("color: #D8E5ED;")
        self.analysis_summary.setText(
            "SPRAY ROUTE SIMULATION\n\n"
            "The product starts in its unpainted state.\n"
            "Only the surface reached during SPRAY ON is coated.\n"
            "The spray sequence stops at every group boundary. MoveIt2 plans the transfer to the next group.\n\n"
            "Simulation playback uses the recorded path sequence.\n"
            "No robot execution speed or controller frequency is assumed."
        )

    def _continue_interactive_spray_path(self):
        """Resume an existing route, or start a fresh one when none remains."""
        if (
            self._operation_running
            or self.active_stage != STAGE_SPRAY_TRAJECTORY
            or self.current_mesh is None
        ):
            return

        existing_records = getattr(
            self.viewer, "_interactive_spray_records", []
        ) or []
        route_exists = bool(existing_records)
        if self.viewer._interactive_spray_active:
            return

        # Resume the surviving strokes when any recorded samples remain.
        # Only an empty record set (after deleting every group) starts fresh.
        self.stage_completed[STAGE_SPRAY_SIMULATION] = False
        if not route_exists:
            self.interactive_spray_path = None
            self.stage_completed[STAGE_SPRAY_TRAJECTORY] = False

        self.viewer.set_recorded_path_page("route")
        self._start_interactive_spray_path(resume_existing=route_exists)
        self._refresh_workflow_ui()

    def _display_current_trajectory(self):
        if self.current_stage3_result is None:
            return

        trajectory = self.current_stage3_result["trajectory"]
        face_surface_types = self._build_face_surface_types()
        face_status_labels = (
            self.current_stage2_result.get("face_status_labels")
            if isinstance(self.current_stage2_result, dict)
            else None
        )
        patch_labels = (
            self.current_stage1_result.get("patch_labels")
            if isinstance(self.current_stage1_result, dict)
            else None
        )

        self.viewer.show_spray_trajectory(
            self.current_mesh,
            trajectory,
            face_surface_types=face_surface_types,
            face_status_labels=face_status_labels,
            patch_labels=patch_labels,
        )

        # Display the generated trajectory as a static preview.
        self._update_viewer_display_unit()

    def _on_spray_trajectory_complete(self, result):
        try:
            self.current_stage3_result = result

            self.current_stage3_parameters = (
                self.pending_stage3_parameters.copy()
                if self.pending_stage3_parameters is not None
                else self._get_current_spray_parameters()
            )

            self.pending_stage3_parameters = None

            self.stage_completed[
                STAGE_SPRAY_TRAJECTORY
            ] = True

            self.active_stage = STAGE_SPRAY_TRAJECTORY

            self._display_current_trajectory()

            screenshot_path = self.result_manager.result_path(
                self.current_stl_path,
                stage_number=3,
                filename="spray_trajectory.png",
            )

            try:
                self.viewer.save_screenshot(screenshot_path)
            except Exception as exc:
                print(
                    "Stage 3 screenshot export failed:",
                    exc,
                )

            self._show_spray_trajectory_summary()
            self._finish_operation_ui(True)

            self.status_bar.showMessage(
                "SPRAY TRAJECTORY GENERATED  |  "
                f"SAMPLES: {result['sample_count']:,}  |  "
                f"RESULT: {result['json_path']}"
            )

        except Exception as exc:
            traceback.print_exc()
            self._finish_operation_ui(False)

            QMessageBox.critical(
                self,
                "Trajectory Display Error",
                str(exc),
            )

    def _on_spray_trajectory_failed(self, error_message):
        self.pending_stage3_parameters = None
        self._finish_operation_ui(False)

        self.workflow_status_label.setText(
            "STATUS: SPRAY TRAJECTORY GENERATION FAILED"
        )
        self.workflow_status_label.setStyleSheet(
            "color: #FF5252; font-weight: bold;"
        )

        QMessageBox.critical(
            self,
            "Spray Trajectory Error",
            error_message,
        )

    # ========================================================
    # STAGE 3 SUMMARIES
    # ========================================================

    @staticmethod
    def _format_status(value):
        if value is None:
            return "NOT AVAILABLE"

        return str(value).replace("_", " ").upper()

    def _show_stage3_ready_summary(self):
        self.summary_chart.hide()
        self.summary_section.setText("SPRAY TRAJECTORY")
        self.analysis_summary.setStyleSheet("color: #D8E5ED;")
        self.analysis_summary.setText("READY FOR SPRAY TRAJECTORY")

    def _show_stage3_outdated_summary(self):
        self.summary_chart.hide()
        self.summary_section.setText("SPRAY TRAJECTORY")
        self.analysis_summary.setStyleSheet("color: #FFD740;")
        self.analysis_summary.setText("TRAJECTORY PARAMETERS CHANGED")

    def _show_spray_trajectory_summary(self):
        # Keep the shared Stage 1/2 summary area, but do not expose
        # post-generation diagnostics or downstream workflow information.
        self.summary_chart.hide()
        self.summary_section.setText("SPRAY TRAJECTORY")
        self.analysis_summary.setStyleSheet("color: #00E676;")
        self.analysis_summary.setText("SPRAY TRAJECTORY GENERATED")

    # ========================================================
    # STAGE 1 SUMMARY
    # ========================================================

    def _show_analysis_summary(self, report):
        catalogue=report.get("painting_geometry")
        if catalogue is not None:
            from core.painting_geometry import TYPES
            self.summary_chart.hide()
            counts=catalogue["counts"]
            self.analysis_summary.setStyleSheet("QLabel { color: #D8E5ED; font-size: 9pt; }")
            self.analysis_summary.setText(
                f"<b style='color:#00E5FF'>{len(catalogue['patches']):,} SURFACES · {catalogue.get('group_count',len(catalogue['patches'])):,} GROUPS</b><br>"+
                "<br>".join(f"<span style='color:{color}'>● {label.upper()}: {counts.get(kind,0):,}</span>"
                            for kind,(label,color) in TYPES.items())+
                "<br><br>Geometry suggestions only. Confirm paintable surfaces and validate with ATX.")
            return
        segmentation = report.get("surface_segmentation", {})
        patches = segmentation.get("patches", [])

        patch_count = int(
            segmentation.get("patch_count", len(patches))
        )

        counts = {
            "planar": 0,
            "curved": 0,
            "uncertain": 0,
            "invalid": 0,
        }
        cylinder_counts = {
            "internal": 0,
            "external": 0,
            "orientation_uncertain": 0,
        }

        for patch in patches:
            classification = str(
                patch.get("classification", "invalid")
            ).lower()

            if classification not in counts:
                classification = "invalid"

            counts[classification] += 1

            if classification == "curved":
                cylinder = patch.get("cylindrical_fit", {})
                if cylinder.get("status") == "candidate":
                    surface_type = cylinder.get("surface_type")
                    if surface_type == "internal_cylindrical_surface":
                        cylinder_counts["internal"] += 1
                    elif surface_type == "external_cylindrical_surface":
                        cylinder_counts["external"] += 1
                    elif surface_type == "cylindrical_surface_orientation_uncertain":
                        cylinder_counts["orientation_uncertain"] += 1

        # Keep report totals authoritative while safely handling older reports.
        classified_patch_records = sum(counts.values())
        if classified_patch_records < patch_count:
            counts["invalid"] += patch_count - classified_patch_records

        classified = counts["planar"] + counts["curved"]
        unresolved = counts["uncertain"] + counts["invalid"]
        curved_other = max(
            0,
            counts["curved"] - sum(cylinder_counts.values()),
        )

        def percentage(value):
            return (
                f"{100.0 * value / patch_count:.1f}%"
                if patch_count > 0
                else "0.0%"
            )

        mesh_info = report.get("mesh", {})
        valid_triangles = int(mesh_info.get("valid_faces", 0))
        invalid_triangles = int(mesh_info.get("invalid_faces", 0))
        degenerate_triangles = int(mesh_info.get("degenerate_faces", 0))
        zero_normal_triangles = int(mesh_info.get("zero_normal_faces", 0))

        self.summary_chart.set_values(counts)
        self.summary_chart.show()

        self.analysis_summary.setStyleSheet(
            "QLabel { color: #D8E5ED; font-size: 9pt; }"
        )
        self.analysis_summary.setText(
            f"<b style='color:#00E5FF'>{patch_count:,} TOTAL SURFACES</b><br>"
            f"<span style='color:#00E676'>● PLANAR: {counts['planar']:,} ({percentage(counts['planar'])})</span><br>"
            f"<span style='color:#00B8D9'>● CURVED: {counts['curved']:,} ({percentage(counts['curved'])})</span><br>"
            f"<span style='color:#FFD740'>● UNCERTAIN: {counts['uncertain']:,} ({percentage(counts['uncertain'])})</span><br>"
            f"<span style='color:#FF5252'>● INVALID: {counts['invalid']:,} ({percentage(counts['invalid'])})</span>"
            f"<br><br><b>CLASSIFIED:</b> <span style='color:#00E676'>{classified:,}</span> "
            f"<span style='color:#8195A3'>|</span> "
            f"<b>UNRESOLVED:</b> <span style='color:#FFD740'>{unresolved:,}</span>"
        )

    # ========================================================
    # STAGE 2 SUMMARY
    # ========================================================

    def _show_surface_identification_summary(self):
        self.summary_chart.hide()
        if self.current_stage2_result is None:
            if self.current_stage1_result is not None:
                self.summary_section.setText("STAGE 2 - READY")
                self.analysis_summary.setStyleSheet("")

                patch_count = len(self.patch_inspection)
                self.analysis_summary.setText(
                    f"{patch_count:,} SURFACES TO REVIEW"
                )
            return

        total = len(self.patch_inspection)

        inspected = sum(
            1
            for item in self.patch_inspection.values()
            if item["inspected"]
        )

        # ----------------------------------------------------
        # Only count actual completed manual decisions.
        # ----------------------------------------------------

        paint_count = sum(
            1
            for item in self.patch_inspection.values()
            if item["decision"] == DECISION_PAINT
        )

        no_paint_count = sum(
            1
            for item in self.patch_inspection.values()
            if item["decision"] == DECISION_NO_PAINT
        )

        # Every patch belongs to exactly one visible bucket.
        # Any patch without a completed Paint / No Paint decision
        # remains in REVIEW REQUIRED, including unchecked rows.
        requires_count = total - paint_count - no_paint_count

        self.analysis_summary.setStyleSheet(
            "color: #00E676;"
            if inspected == total and total > 0
            else "color: #FFD740;"
        )

        from core.painting_geometry import painting_area_counts
        eligible=self._eligible_painting_areas()
        assigned_count=painting_area_counts(eligible,self.painting_area_assignments)["assigned"]

        self.analysis_summary.setText(
            f"SURFACE COVERAGE: {total:,} / {total:,} (100%)\n"
            f"PAINT: {paint_count:,}\n"
            f"UNPAINT: {no_paint_count:,}\n"
            f"REVIEW REQUIRED: {requires_count:,}\n"
            f"DECIDED: {inspected:,} / {total:,}\n"
            f"ASSIGNED: {assigned_count} / {len(eligible)}"
        )


    # ========================================================
    # WORKER CLEANUP
    # ========================================================

    def _on_worker_thread_finished(self):
        if self.sender() is self._worker:
            self._worker = None


    # ========================================================
    # SHUTDOWN
    # ========================================================

    def closeEvent(self, event):
        self._cancel_atx()
        if self._at5_pending_worker is not None:
            if self._reachability_stop_event is not None:
                self._reachability_stop_event.set()
            self._at5_pending_worker.deleteLater()
            self._at5_pending_worker=None
        standard_event = getattr(self, "_standard_cancel_event", None)
        if standard_event is not None:
            standard_event.set()
        if getattr(self,"_trajectory_3_running",False):
            search_event=getattr(self,"_reachability_stop_event",None)
            if search_event is not None: search_event.set()
        if self._worker is not None:
            if self._worker.isRunning():
                self._worker.wait()

        self.viewer.close()
        event.accept()
