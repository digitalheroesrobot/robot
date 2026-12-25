from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QScrollArea,
    QWidget,
    QInputDialog,
)


DEFAULT_SPRAYER_PROFILE = {
    "name": "default sprayer",
    "manufacturer": "Unspecified",
    "model": "Generic HVLP starting profile",
    "technology": "HVLP air spray",
    "pattern_type": "round_cone",
    "nozzle_orifice_mm": 1.4,
    "nozzle_length_mm": 25.0,
    "gun_body_length_mm": 220.0,
    "gun_body_diameter_mm": 45.0,
    "gun_collision_clearance_mm": 2.0,
    "deposition_model": "beta_gaussian_overspray",
    "deposition_beta": 2.0,
    "core_deposition_fraction": 0.88,
    "overspray_tail_fraction": 0.12,
    "overspray_tail_sigma_fraction": 0.35,
    "tcp_to_nozzle_tip_mm": 0.0,
    "standoff_mm": 180.0,
    "internal_neighbor_standoff_mm": 0.0,
    "exterior_repair_max_standoff_mm": 100.0,
    "spray_cone_angle_deg": 45.0,
    "overlap_percent": 50.0,
    "atomizing_air_pressure_bar": 1.7,
    "fluid_pressure_bar": 0.0,
    "fluid_flow_ml_min": 0.0,
    "nozzle_length_is_estimate": True,
    "gun_body_dimensions_are_estimate": True,
    "profile_notes": (
        "Generic starting values, not a certified sprayer specification or a "
        "verified specification for a particular Chinese product. Gun body "
        "length 220 mm and maximum diameter 45 mm are provisional collision "
        "envelope estimates; measure the actual purchased sprayer and replace "
        "both values before relying on collision results. Confirm all settings "
        "against the actual sprayer and coating process."
    ),
}


def load_sprayer_profiles(config_path: str | Path) -> list[dict]:
    """Load local sprayer profiles; create the default config on first run."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        profiles = [deepcopy(DEFAULT_SPRAYER_PROFILE)]
        save_sprayer_profiles(path, profiles)
        return profiles

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        profiles = payload.get("profiles", []) if isinstance(payload, dict) else []
        if not isinstance(profiles, list):
            raise ValueError("The profiles entry must be a list.")
        valid = []
        migrated = False
        for item in profiles:
            if not isinstance(item, dict):
                continue
            if not str(item.get("name", "")).strip():
                continue
            merged = deepcopy(DEFAULT_SPRAYER_PROFILE)
            merged.update(deepcopy(item))
            # This application supports circular-cone spray only.
            # Preserve the operator-entered angle when migrating older profiles.
            merged["pattern_type"] = "round_cone"
            # This application has one supported spray geometry:
            # a circular cone. Strip obsolete fan-pattern and motion-spacing
            # fields from imported profiles; neither can affect Stage 3.
            obsolete_profile_keys = [
                key for key in merged
                if key.startswith("fan_")
                or key in {
                    "sampling_spacing_mm",
                    "travel_speed_mm_s",
                    "min_travel_speed_mm_s",
                    "max_travel_acceleration_mm_s2",
                }
            ]
            if (
                item.get("pattern_type") != "round_cone"
                or obsolete_profile_keys
            ):
                migrated = True
            for key in obsolete_profile_keys:
                merged.pop(key, None)
            merged["pattern_type"] = "round_cone"

            # Older local profiles stored these dimensions as 0.0 ("not
            # specified"). Upgrade only missing/zero values; preserve every
            # positive user-entered measurement.
            profile_migrated = False
            for dimension_key in (
                "gun_body_length_mm",
                "gun_body_diameter_mm",
            ):
                raw_value = item.get(dimension_key)
                try:
                    dimension_value = float(raw_value)
                except (TypeError, ValueError):
                    dimension_value = 0.0
                if dimension_value <= 0.0:
                    merged[dimension_key] = float(
                        DEFAULT_SPRAYER_PROFILE[dimension_key]
                    )
                    migrated = True
                    profile_migrated = True

            if profile_migrated and (
                not item.get("gun_body_dimensions_are_estimate", False)
            ):
                merged["gun_body_dimensions_are_estimate"] = True
            from core.standard_clearance import internal_neighbor_standoff
            internal_neighbor_standoff(merged)
            from core.standard_adaptive_standoff import exterior_repair_limit
            exterior_repair_limit(merged)
            valid.append(merged)

        if not any(
            str(item.get("name", "")).strip().lower() == "default sprayer"
            for item in valid
        ):
            valid.insert(0, deepcopy(DEFAULT_SPRAYER_PROFILE))
            migrated = True

        # Persist migration so the UI, saved profile and future runs all
        # agree on the effective values. The original file is only rewritten
        # when a legacy/missing dimension actually needs upgrading.
        if migrated:
            active_name = (
                str(payload.get("active_profile", "default sprayer"))
                if isinstance(payload, dict)
                else "default sprayer"
            )
            save_sprayer_profiles(path, valid, active_profile_name=active_name)

        return valid or [deepcopy(DEFAULT_SPRAYER_PROFILE)]
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not read sprayer profile configuration: {path}\n{exc}"
        ) from exc


def load_active_sprayer_profile_name(config_path: str | Path) -> str:
    path = Path(config_path)
    if not path.exists():
        return "default sprayer"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return str(payload.get("active_profile", "default sprayer"))
    except (OSError, json.JSONDecodeError):
        pass
    return "default sprayer"


def save_sprayer_profiles(
    config_path: str | Path,
    profiles: list[dict],
    active_profile_name: str | None = None,
) -> None:
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if active_profile_name is None:
        active_profile_name = load_active_sprayer_profile_name(path)
    payload = {
        "schema_version": 1,
        "active_profile": str(active_profile_name),
        "profiles": profiles,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class SprayPatternPreview(QWidget):
    """Live schematic preview of nozzle length and spray envelope."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile = deepcopy(DEFAULT_SPRAYER_PROFILE)
        self.setMinimumSize(340, 400)

    def set_profile(self, profile: dict):
        self.profile = deepcopy(profile)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.fillRect(self.rect(), QColor("#0A151E"))

            width = self.width()
            height = self.height()
            cx = width * 0.50
            tip_y = 76.0

            profile = self.profile
            standoff = max(1.0, float(profile.get("standoff_mm", 180.0)))
            angle = max(
                1.0,
                min(150.0, float(profile.get("spray_cone_angle_deg", 45.0))),
            )
            overlap = max(
                0.0, min(90.0, float(profile.get("overlap_percent", 50.0)))
            )
            fallback_sample_spacing = 1.0

            # Full included cone angle: diameter = 2 * distance * tan(angle / 2).
            spray_width_mm = (
                2.0 * standoff * math.tan(math.radians(angle * 0.5))
            )
            track_pitch_mm = spray_width_mm * (1.0 - overlap / 100.0)
            effective_sample_spacing = (
                track_pitch_mm
                if spray_width_mm > 0.0 and track_pitch_mm > 0.0
                else fallback_sample_spacing
            )

            # Use ONE physical-to-screen scale for both the cone width and
            # nozzle-to-target distance. Independent horizontal/vertical
            # scales distort the spray angle and make the schematic misleading.
            # The 0.75 px/mm nominal scale keeps normal operating distances
            # visually responsive; reduce it only when the current geometry
            # would exceed the available preview area.
            pitch_mm = track_pitch_mm
            horizontal_extent_mm = spray_width_mm + 2.0 * pitch_mm
            available_width_px = max(1.0, float(width - 28))
            available_height_px = max(1.0, float(height - 112) - tip_y)
            scale_candidates = [0.75]
            if horizontal_extent_mm > 0.0:
                scale_candidates.append(
                    available_width_px / horizontal_extent_mm
                )
            if standoff > 0.0:
                scale_candidates.append(available_height_px / standoff)
            preview_pixels_per_mm = max(0.01, min(scale_candidates))

            visual_half_width = 0.5 * spray_width_mm * preview_pixels_per_mm
            pitch_px = pitch_mm * preview_pixels_per_mm

            # Both dimensions now use the same scale, so the cone angle shown
            # on screen matches the configured full included angle.
            vertical_gap_px = standoff * preview_pixels_per_mm
            surface_y = tip_y + vertical_gap_px

            # Adjacent pass boundaries, cone edges and target footprint.
            painter.setPen(QPen(QColor("#4C9EAE"), 1.4, Qt.DashLine))
            painter.setBrush(QColor(0, 150, 180, 18))
            for offset in (-pitch_px, pitch_px):
                painter.drawLine(
                    int(cx + offset), int(tip_y),
                    int(cx + offset - visual_half_width), int(surface_y - 8),
                )
                painter.drawLine(
                    int(cx + offset), int(tip_y),
                    int(cx + offset + visual_half_width), int(surface_y - 8),
                )

            painter.setPen(QPen(QColor("#00E5FF"), 2))
            painter.setBrush(QColor(0, 190, 220, 62))
            painter.drawLine(
                int(cx), int(tip_y), int(cx - visual_half_width), int(surface_y - 8)
            )
            painter.drawLine(
                int(cx), int(tip_y), int(cx + visual_half_width), int(surface_y - 8)
            )
            painter.drawEllipse(
                int(cx - visual_half_width), int(surface_y - 9),
                int(2.0 * visual_half_width), 18,
            )

            # Nozzle tip and centerline are references; mechanical dimensions
            # do not change the theoretical spray footprint.
            painter.setPen(QPen(QColor("#DCEAF1"), 2))
            painter.drawLine(int(cx), int(tip_y - 18), int(cx), int(tip_y - 2))
            painter.setBrush(QColor("#00E5FF"))
            painter.drawEllipse(int(cx - 5), int(tip_y - 5), 10, 10)
            painter.setPen(QPen(QColor("#A9C2D0"), 1, Qt.DashLine))
            painter.drawLine(int(cx), int(tip_y + 4), int(cx), int(surface_y))

            # Target-surface sample markers use the same effective spacing
            # shown numerically below. This fixes the undefined sample_spacing.
            painter.setPen(QPen(QColor("#DCEAF1"), 2))
            painter.drawLine(12, int(surface_y), width - 12, int(surface_y))
            painter.setPen(QPen(QColor("#00F5A0"), 1.5))
            painter.setBrush(QColor("#00F5A0"))
            sample_count = max(
                2,
                min(
                    14,
                    int(round(spray_width_mm / effective_sample_spacing)) + 1,
                ),
            )
            for index in range(sample_count):
                ratio = index / max(1, sample_count - 1)
                x = cx - visual_half_width + ratio * 2.0 * visual_half_width
                painter.drawEllipse(int(x - 2), int(surface_y - 3), 4, 6)

            # Width and adjacent-track pitch dimension lines.
            painter.setPen(QPen(QColor("#00E5FF"), 1.5))
            painter.drawLine(
                int(cx - visual_half_width), int(surface_y + 10),
                int(cx + visual_half_width), int(surface_y + 10),
            )
            painter.drawLine(
                int(cx - visual_half_width), int(surface_y + 5),
                int(cx - visual_half_width), int(surface_y + 15),
            )
            painter.drawLine(
                int(cx + visual_half_width), int(surface_y + 5),
                int(cx + visual_half_width), int(surface_y + 15),
            )

            pitch_start = cx + visual_half_width
            pitch_end = pitch_start + pitch_px
            painter.setPen(QPen(QColor("#FFB000"), 1.5))
            painter.drawLine(
                int(pitch_start), int(surface_y + 25),
                int(pitch_end), int(surface_y + 25),
            )
            painter.drawLine(
                int(pitch_start), int(surface_y + 20),
                int(pitch_start), int(surface_y + 30),
            )
            painter.drawLine(
                int(pitch_end), int(surface_y + 20),
                int(pitch_end), int(surface_y + 30),
            )

            painter.setPen(QColor("#EAF7FC"))
            painter.drawText(14, 24, "TRAJECTORY SPRAY ENVELOPE")
            painter.setPen(QColor("#00E5FF"))
            painter.drawText(14, 45, f"WORKING DISTANCE: {standoff:.1f} mm")
            painter.setPen(QColor("#EAF7FC"))
            painter.drawText(
                14, int(surface_y + 48),
                f"SPRAY WIDTH: {spray_width_mm:.1f} mm  |  ANGLE: {angle:.1f} deg"
            )
            painter.setPen(QColor("#FFB000"))
            painter.drawText(
                14, int(surface_y + 68),
                f"TRACK PITCH: {track_pitch_mm:.1f} mm  |  OVERLAP: {overlap:.1f}%"
            )
            painter.setPen(QColor("#00F5A0"))
            painter.drawText(
                14, int(surface_y + 88),
                f"COVERAGE GRID SPACING: {effective_sample_spacing:.1f} mm"
            )
        finally:
            # Qt requires every active painter to be ended even if drawing
            # or profile parsing raises an exception.
            if painter.isActive():
                painter.end()

    @staticmethod
    def _point(x: float, y: float):
        from PySide6.QtCore import QPoint
        return QPoint(int(round(x)), int(round(y)))


class SprayerSettingsDialog(QDialog):
    """Profile editor with immediate spray-envelope preview and JSON import/export."""

    def _cancel_dialog(self):
        self._close_requested = True
        super().reject()

    def reject(self):
        # Ignore Escape and implicit reject requests. Closing is allowed
        # through the window close button, Save Profile, or Cancel.
        if self._close_requested:
            super().reject()

    def closeEvent(self, event):
        # The window's X button is an explicit close action.
        self._close_requested = True
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

    def __init__(
        self,
        config_path: str | Path,
        profiles: list[dict],
        current_profile: dict,
        parent=None,
    ):
        super().__init__(parent)
        self._close_requested = False
        self.config_path = Path(config_path)
        self.profiles = deepcopy(profiles)
        self.current_profile = deepcopy(current_profile)
        self.selected_profile = None
        self._loading = False
        self._build_ui()
        self._populate_profiles()
        active_index = self.profile_selector.findText(
            str(self.current_profile.get("name", "default sprayer"))
        )
        if active_index >= 0:
            self.profile_selector.setCurrentIndex(active_index)
        self._load_profile(self.current_profile)

    def _build_ui(self):
        self.setWindowTitle("SPRAYER TECHNICAL SPECIFICATIONS")
        self.setMinimumSize(980, 560)
        self.resize(1100, 650)
        root = QVBoxLayout(self)

        header = QLabel("SPRAYER PROFILE")
        header.setStyleSheet("color: #00E5FF; font-size: 15pt; font-weight: bold;")
        root.addWidget(header)

        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("PROFILE"))
        self.profile_selector = QComboBox()
        self.profile_selector.currentIndexChanged.connect(self._on_profile_changed)
        profile_row.addWidget(self.profile_selector, 1)
        root.addLayout(profile_row)

        body = QHBoxLayout()
        form_host = QWidget()
        form = QFormLayout(form_host)
        form.setLabelAlignment(Qt.AlignRight)
        form.setVerticalSpacing(7)

        self.name_edit = QLineEdit()
        self.manufacturer_edit = QLineEdit()
        self.model_edit = QLineEdit()
        self.technology_combo = QComboBox()
        self.technology_combo.addItems([
            "HVLP air spray",
            "Conventional air spray",
            "LVMP / compliant air spray",
            "Airless",
            "Air-assisted airless",
            "Electrostatic",
            "Other / unspecified",
        ])
        self.pattern_combo = QComboBox()
        self.pattern_combo.addItem(
            "Round cone — circular footprint", "round_cone"
        )
        self.pattern_combo.setEnabled(False)

        self.pattern_description = QLabel()
        self.pattern_description.setWordWrap(True)
        self.pattern_description.setStyleSheet(
            "color: #AFC5D1; padding: 3px 5px 7px 5px;"
        )
        self.pattern_description.setToolTip(
            "Select the actual spray pattern produced by the installed nozzle. "
            "The choice controls trajectory spacing, surface footprint preview "
            "and geometric coverage estimation."
        )
        # Put the parameters most often adjusted for trajectory generation
        # at the top of the left-hand form for quick access.
        self.fields = {}
        field_specs = [
            ("standoff_mm", "Working distance (mm)", 20.0, 1000.0, 1),
            ("exterior_repair_max_standoff_mm", "Exterior repair max distance (mm)", 0.0, 100.0, 1),
            ("internal_neighbor_standoff_mm", "Internal bore neighbor gap (mm)", 0.0, 1000.0, 1),
            ("spray_cone_angle_deg", "Full spray angle (deg)", 1.0, 150.0, 1),
            ("overlap_percent", "Track overlap (%)", 0.0, 90.0, 1),
            ("nozzle_orifice_mm", "Nozzle orifice (mm)", 0.1, 10.0, 2),
            ("nozzle_length_mm", "Nozzle length (mm)", 0.0, 300.0, 1),
            ("gun_body_length_mm", "Gun body length (mm)", 0.0, 600.0, 1),
            ("gun_body_diameter_mm", "Gun body diameter (mm)", 0.0, 200.0, 1),
            ("gun_collision_clearance_mm", "Gun collision clearance (mm)", 0.0, 20.0, 1),
            ("deposition_beta", "Core Beta shape", 0.5, 20.0, 2),
            ("core_deposition_fraction", "Core deposition fraction (%)", 0.0, 100.0, 1),
            ("overspray_tail_fraction", "Overspray tail fraction (%)", 0.0, 100.0, 1),
            ("overspray_tail_sigma_fraction", "Overspray tail sigma / R", 0.05, 2.0, 2),
            ("tcp_to_nozzle_tip_mm", "TCP to nozzle tip (mm)", 0.0, 500.0, 1),
            ("atomizing_air_pressure_bar", "Atomizing air pressure (bar)", 0.0, 10.0, 2),
            ("fluid_pressure_bar", "Fluid pressure (bar)", 0.0, 500.0, 2),
            ("fluid_flow_ml_min", "Fluid flow (ml/min)", 0.0, 10000.0, 1),
        ]

        trajectory_keys = {
            "standoff_mm",
            "exterior_repair_max_standoff_mm",
            "internal_neighbor_standoff_mm",
            "spray_cone_angle_deg",
            "overlap_percent",
        }
        process_only_keys = {"fluid_flow_ml_min"}
        def add_profile_field(key, label, minimum, maximum, decimals):
            spin = QDoubleSpinBox()
            spin.setRange(minimum, maximum)
            spin.setDecimals(decimals)
            spin.setKeyboardTracking(False)
            spin.setSingleStep(0.1 if decimals > 1 else 1.0)
            if key == "exterior_repair_max_standoff_mm":
                spin.setSpecialValueText("Disabled")
                spin.setToolTip("Difficult exterior surfaces only: try the nominal working distance first, then up to the approved maximum (50–100 mm). 0 disables repair. Existing clearance, spray angle and collision checks remain unchanged.")
            elif key == "internal_neighbor_standoff_mm":
                spin.setSpecialValueText("Same as working distance")
                spin.setToolTip("Internal bore only: minimum distance from the nozzle to neighboring CAD surfaces. Enter 0 to inherit the working distance, or at least 40 mm. Does not change target distance or gun collision clearance.")
            elif key == "nozzle_length_mm":
                spin.setToolTip(
                    "This is a mechanical dimension. The default is illustrative; "
                    "replace it with the actual sprayer drawing."
                )
            elif key == "gun_body_length_mm":
                spin.setToolTip(
                    "Approximate mechanical length of the gun body, excluding "
                    "the separately configured nozzle length. Initial generic "
                    "estimate: 220 mm. Replace with the actual sprayer dimension "
                    "before relying on collision results."
                )
            elif key == "gun_body_diameter_mm":
                spin.setToolTip(
                    "Approximate maximum outer diameter of the gun body. "
                    "Initial generic estimate: 45 mm. Replace with the actual "
                    "sprayer dimension before relying on collision results."
                )
            elif key in (
                "tcp_to_nozzle_tip_mm",
                "fluid_pressure_bar",
                "fluid_flow_ml_min",
            ):
                spin.setToolTip(
                    "A value of 0 means not specified. Enter the value from "
                    "the sprayer data sheet or validated paint process."
                )
            elif key == "gun_collision_clearance_mm":
                spin.setToolTip(
                    "Conservative clearance added to the sprayer collision envelope. "
                    "Use a measured value from the actual gun/tool geometry."
                )
            elif key == "deposition_beta":
                spin.setToolTip(
                    "Beta profile shape for the nominal spray footprint. "
                    "Higher values concentrate deposition toward the center."
                )
            elif key == "core_deposition_fraction":
                spin.setToolTip(
                    "Fraction of deposited paint assigned to the nominal Beta core."
                )
            elif key == "overspray_tail_fraction":
                spin.setToolTip(
                    "Fraction assigned to the weak infinite-range overspray tail."
                )
            elif key == "overspray_tail_sigma_fraction":
                spin.setToolTip(
                    "Gaussian overspray-tail width as a fraction of the nominal "
                    "spray radius. This controls how far the weak tail extends."
                )
            elif key == "spray_cone_angle_deg":
                spin.setToolTip(
                    "Full included spray-pattern angle. This determines the "
                    "theoretical spray width at the working distance; it is "
                    "not the nozzle's surface-incidence angle."
                )
            elif key == "overlap_percent":
                spin.setToolTip(
                    "Target overlap between adjacent spray passes. "
                    "This controls pass spacing; it is not point spacing "
                    "along an individual pass."
                )
            spin.valueChanged.connect(self._refresh_preview)
            self.fields[key] = spin
            form.addRow(label, spin)

        trajectory_header = QLabel("TRAJECTORY GENERATION")
        trajectory_header.setStyleSheet(
            "color: #00E5FF; font-weight: bold; padding-top: 5px;"
        )
        form.addRow(trajectory_header)
        form.addRow("Spray pattern", self.pattern_combo)
        form.addRow(self.pattern_description)

        for key, label, minimum, maximum, decimals in field_specs:
            if key in trajectory_keys:
                add_profile_field(key, label, minimum, maximum, decimals)


        sprayer_header = QLabel("SPRAYER PROFILE / TECHNICAL SPECIFICATIONS")
        sprayer_header.setStyleSheet(
            "color: #00E5FF; font-weight: bold; padding-top: 8px;"
        )
        form.addRow(sprayer_header)
        form.addRow("Profile name", self.name_edit)
        form.addRow("Manufacturer", self.manufacturer_edit)
        form.addRow("Model / part number", self.model_edit)
        form.addRow("Atomization technology", self.technology_combo)

        for key, label, minimum, maximum, decimals in field_specs:
            if key not in trajectory_keys and key not in process_only_keys:
                add_profile_field(key, label, minimum, maximum, decimals)

        self.profile_notes = QLabel()
        self.profile_notes.setWordWrap(True)
        self.profile_notes.setStyleSheet("color: #9DB3C0; padding: 5px;")
        form.addRow("Notes", self.profile_notes)

        form_host.setMinimumWidth(470)

        # Keep the preview and action buttons visible while the technical
        # specification form scrolls independently in the shorter dialog.
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        form_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        form_scroll.setWidget(form_host)
        body.addWidget(form_scroll, 3)

        self.preview = SprayPatternPreview()
        body.addWidget(self.preview, 2)
        root.addLayout(body, 1)

        actions = QHBoxLayout()
        self.save_button = QPushButton("SAVE PROFILE")
        self.save_as_button = QPushButton("SAVE AS NEW")
        self.import_button = QPushButton("IMPORT")
        self.export_button = QPushButton("EXPORT")
        cancel_button = QPushButton("CANCEL")
        for button in (self.save_button, self.save_as_button, self.import_button,
                       self.export_button, cancel_button):
            button.setMinimumHeight(34)
            actions.addWidget(button)
        self.save_button.clicked.connect(self._save_and_accept)
        self.save_as_button.clicked.connect(self._save_as_new)
        self.import_button.clicked.connect(self._import_profile)
        self.export_button.clicked.connect(self._export_profile)
        cancel_button.clicked.connect(self._cancel_dialog)
        # Enter must never trigger QDialog's implicit accept behavior.
        for button in (
            self.save_button, self.save_as_button, self.import_button,
            self.export_button, cancel_button,
        ):
            button.setAutoDefault(False)
            button.setDefault(False)
        root.addLayout(actions)

        self.setStyleSheet("""
            QDialog { background-color: #101D27; color: #EAF2F7; }
            QLabel { color: #DCEAF1; }
            QLineEdit, QComboBox, QDoubleSpinBox {
                background-color: #172B38;
                color: #F2F8FB;
                border: 1px solid #365365;
                border-radius: 3px;
                padding: 5px;
                min-height: 23px;
            }
            QPushButton {
                background-color: #17465A;
                color: #EAFBFF;
                border: 1px solid #00B8D9;
                border-radius: 4px;
                padding: 6px 10px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #21627A; }
        """)

        for widget in (self.name_edit, self.manufacturer_edit, self.model_edit):
            widget.textChanged.connect(self._refresh_preview)
        self.technology_combo.currentTextChanged.connect(self._refresh_preview)
        self.fields["standoff_mm"].valueChanged.connect(self._update_pattern_controls)
        self.fields["spray_cone_angle_deg"].valueChanged.connect(self._update_pattern_controls)

    def _populate_profiles(self):
        self._loading = True
        self.profile_selector.clear()
        for profile in self.profiles:
            self.profile_selector.addItem(
                str(profile.get("name", "Unnamed profile")),
                str(profile.get("name", "Unnamed profile")),
            )
        self._loading = False

    def _on_profile_changed(self, index):
        if self._loading or index < 0:
            return
        name = self.profile_selector.itemData(index)
        profile = next(
            (item for item in self.profiles if item.get("name") == name),
            None,
        )
        if profile is not None:
            self._load_profile(profile)

    def _load_profile(self, profile):
        data = deepcopy(DEFAULT_SPRAYER_PROFILE)
        data.update(deepcopy(profile))
        from core.standard_clearance import internal_neighbor_standoff
        internal_neighbor_standoff(data)
        from core.standard_adaptive_standoff import exterior_repair_limit
        exterior_repair_limit(data)
        self._loading = True
        self.current_profile = deepcopy(data)
        self.name_edit.setText(str(data.get("name", "default sprayer")))
        self.manufacturer_edit.setText(str(data.get("manufacturer", "")))
        self.model_edit.setText(str(data.get("model", "")))
        self.technology_combo.setCurrentText(str(data.get("technology", "Other / unspecified")))
        self.pattern_combo.setCurrentIndex(0)
        for key, spin in self.fields.items():
            spin.setValue(float(data.get(key, 0.0) or 0.0))
        self.profile_notes.setText(str(data.get("profile_notes", "")))
        self._loading = False
        self._update_pattern_controls()
        self._refresh_preview()

    def _update_pattern_controls(self):
        """Keep round-cone geometry explicit and display its computed footprint."""
        standoff_mm = float(self.fields["standoff_mm"].value())
        full_angle_deg = float(self.fields["spray_cone_angle_deg"].value())
        footprint_diameter_mm = (
            2.0 * standoff_mm
            * math.tan(math.radians(full_angle_deg * 0.5))
        )
        core_fraction = float(self.fields["core_deposition_fraction"].value())
        tail_fraction = float(self.fields["overspray_tail_fraction"].value())
        tail_sigma = float(self.fields["overspray_tail_sigma_fraction"].value())
        self.pattern_description.setText(
            "Nominal round cone + weak infinite-range Gaussian overspray tail. "
            f"Core width: {footprint_diameter_mm:.1f} mm | "
            f"core/tail: {core_fraction:.1f}/{tail_fraction:.1f}% | "
            f"tail sigma/R: {tail_sigma:.2f} | "
            f"working distance {standoff_mm:.1f} mm | "
            f"full angle {full_angle_deg:.1f}°."
        )

    def _collect_profile(self):
        profile = {
            "name": self.name_edit.text().strip(),
            "manufacturer": self.manufacturer_edit.text().strip(),
            "model": self.model_edit.text().strip(),
            "technology": self.technology_combo.currentText(),
            "pattern_type": "round_cone",
            "profile_notes": self.profile_notes.text(),
        }
        profile.update({
            key: float(spin.value())
            for key, spin in self.fields.items()
        })
        previous_nozzle_length = float(
            self.current_profile.get("nozzle_length_mm", 25.0)
        )
        profile["nozzle_length_is_estimate"] = bool(
            self.current_profile.get("nozzle_length_is_estimate", False)
            and math.isclose(
                profile["nozzle_length_mm"],
                previous_nozzle_length,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        )
        return profile

    def _refresh_preview(self, *_):
        if self._loading:
            return
        profile = self._collect_profile()
        self.preview.set_profile(profile)

    def _save_current_to_config(self, profile):
        if not profile["name"]:
            raise ValueError("Enter a profile name.")
        from core.standard_clearance import internal_neighbor_standoff
        internal_neighbor_standoff(profile)
        from core.standard_adaptive_standoff import exterior_repair_limit
        exterior_repair_limit(profile)
        replacement_index = next(
            (
                index for index, item in enumerate(self.profiles)
                if item.get("name", "").strip().lower()
                == profile["name"].strip().lower()
            ),
            None,
        )
        if replacement_index is None:
            self.profiles.append(profile)
        else:
            self.profiles[replacement_index] = profile
        save_sprayer_profiles(
            self.config_path,
            self.profiles,
            active_profile_name=profile["name"],
        )
        self.current_profile = deepcopy(profile)

    def _save_and_accept(self):
        try:
            profile = self._collect_profile()
            self._save_current_to_config(profile)
            self.selected_profile = deepcopy(profile)
            self._populate_profiles()
            self.profile_selector.setCurrentText(profile["name"])
            self._refresh_preview()
            self._close_requested = True
            super().accept()
        except Exception as exc:
            QMessageBox.warning(self, "Sprayer Profile", str(exc))

    def _save_as_new(self):
        suggested = self.name_edit.text().strip() + " copy"
        name, accepted = QInputDialog.getText(
            self, "Save Sprayer As New", "New profile name:", text=suggested
        )
        if not accepted:
            return
        profile = self._collect_profile()
        profile["name"] = name.strip()
        try:
            if not profile["name"]:
                raise ValueError("Enter a profile name.")
            from core.standard_clearance import internal_neighbor_standoff
            internal_neighbor_standoff(profile)
            from core.standard_adaptive_standoff import exterior_repair_limit
            exterior_repair_limit(profile)
            if any(
                item.get("name", "").strip().lower() == profile["name"].lower()
                for item in self.profiles
            ):
                raise ValueError("A profile with this name already exists.")
            self.profiles.append(profile)
            save_sprayer_profiles(
                self.config_path,
                self.profiles,
                active_profile_name=profile["name"],
            )
            self.current_profile = deepcopy(profile)
            self._populate_profiles()
            self.profile_selector.setCurrentText(profile["name"])
            self.name_edit.setText(profile["name"])
            self.current_profile = deepcopy(profile)
            self.selected_profile = deepcopy(profile)
            self._refresh_preview()
        except Exception as exc:
            QMessageBox.warning(self, "Sprayer Profile", str(exc))

    def _import_profile(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import Sprayer Profile", "", "Sprayer JSON (*.json)"
        )
        if not filename:
            return
        try:
            payload = json.loads(Path(filename).read_text(encoding="utf-8"))
            profile = payload.get("profile", payload)
            if not isinstance(profile, dict) or not profile.get("name"):
                raise ValueError("The selected JSON does not contain a named profile.")
            self._load_profile(profile)
            self.name_edit.setText(str(profile["name"]))
            self._save_current_to_config(self._collect_profile())
            self._populate_profiles()
            self.profile_selector.setCurrentText(profile["name"])
            self.selected_profile = deepcopy(self.current_profile)
        except Exception as exc:
            QMessageBox.warning(self, "Import Sprayer Profile", str(exc))

    def _export_profile(self):
        profile = self._collect_profile()
        suggested = (profile["name"] or "sprayer").replace(" ", "_") + ".json"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Sprayer Profile", suggested, "Sprayer JSON (*.json)"
        )
        if not filename:
            return
        try:
            Path(filename).write_text(
                json.dumps({"schema_version": 1, "profile": profile},
                           indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export Sprayer Profile", str(exc))
