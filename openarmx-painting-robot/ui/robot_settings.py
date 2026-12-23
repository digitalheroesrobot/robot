from __future__ import annotations

import json
import math
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)


DEFAULT_ROBOT_SETTINGS = {
    "painting_speed_mm_s": 150.0,
    "at2_min_paint_speed_mm_s": 20.0,
    "at2_max_paint_speed_mm_s": 350.0,
    "waypoint_spacing_mm": 5.0,
    "fixed_x_max_tilt_deg": 45.0,
    "compute_backend": "auto",
}


def fixed_x_tilt_limit(settings: dict) -> float:
    """Configured ceiling for the optional, per-run fixed-X tilt expansion."""
    value = float(settings.get("fixed_x_max_tilt_deg", DEFAULT_ROBOT_SETTINGS["fixed_x_max_tilt_deg"]))
    if not math.isfinite(value) or not 10.0 <= value <= 45.0:
        raise ValueError("Analyse Trajectory 2 maximum tilt must be between 10 and 45 degrees.")
    return value


def at2_speed_range(settings):
    lower=float(settings.get("at2_min_paint_speed_mm_s",20.))
    upper=float(settings.get("at2_max_paint_speed_mm_s",350.))
    if not 20 <= lower <= upper <= 350:
        raise ValueError("AT2 minimum and maximum must be within 20–350 mm/s, in order.")
    return lower,upper


def load_robot_settings(path: str | Path) -> dict:
    config = Path(path)
    config.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(DEFAULT_ROBOT_SETTINGS)
    if config.exists():
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for key in ("painting_speed_mm_s", "waypoint_spacing_mm"):
                    value = float(payload.get(key, settings[key]))
                    if value > 0:
                        settings[key] = value
                settings["fixed_x_max_tilt_deg"] = fixed_x_tilt_limit(payload)
                settings["at2_min_paint_speed_mm_s"],settings["at2_max_paint_speed_mm_s"]=at2_speed_range(payload)
                mode=payload.get("compute_backend","auto")
                if mode not in ("auto","cpu","gpu"):
                    raise ValueError("Unknown computation backend")
                # Migrate only an unmigrated old default pair; preserve custom
                # user ranges, including intentionally reselected 30–300.
                if (payload.get("at2_speed_policy_version") is None
                        and settings["at2_min_paint_speed_mm_s"]==30.
                        and settings["at2_max_paint_speed_mm_s"]==300.):
                    settings["at2_min_paint_speed_mm_s"]=20.
                    settings["at2_max_paint_speed_mm_s"]=350.
                    save_robot_settings(config,settings | {"compute_backend":payload.get("compute_backend","auto")})
                mode=payload.get("compute_backend","auto")
                if mode not in ("auto","cpu","gpu"):
                    raise ValueError("Unknown computation backend")
                settings["compute_backend"]=mode
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            raise RuntimeError(f"Could not read robot settings: {config}")
    else:
        save_robot_settings(config, settings)
    return settings


def save_robot_settings(path: str | Path, settings: dict) -> None:
    config = Path(path)
    config.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "at2_speed_policy_version": 2,
        "painting_speed_mm_s": float(settings["painting_speed_mm_s"]),
        "at2_min_paint_speed_mm_s": at2_speed_range(settings)[0],
        "at2_max_paint_speed_mm_s": at2_speed_range(settings)[1],
        "waypoint_spacing_mm": float(settings["waypoint_spacing_mm"]),
        "fixed_x_max_tilt_deg": fixed_x_tilt_limit(settings),
        "compute_backend": settings.get("compute_backend","auto"),
    }
    temporary = config.with_suffix(config.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config)


class RobotSettingsDialog(QDialog):
    """Robot travel speed, spatial spray-waypoint and fixed-X tilt settings."""

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ROBOT ARM SETTINGS")
        self.setMinimumWidth(420)
        self.settings = dict(DEFAULT_ROBOT_SETTINGS)
        self.settings.update(settings or {})
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        title = QLabel("PAINTING ROBOT MOTION")
        title.setStyleSheet("font-size: 14pt; font-weight: bold; color: #00E5FF;")
        root.addWidget(title)

        form = QFormLayout()
        form.setVerticalSpacing(12)

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(1.0, 5000.0)
        self.speed_spin.setDecimals(1)
        self.speed_spin.setSuffix(" mm/s")
        self.speed_spin.setValue(float(self.settings["painting_speed_mm_s"]))
        form.addRow("Painting travel speed (other planners)", self.speed_spin)
        self.at2_min_spin=QDoubleSpinBox()
        self.at2_max_spin=QDoubleSpinBox()
        for spin,value,label in zip((self.at2_min_spin,self.at2_max_spin),
                                    at2_speed_range(self.settings),
                                    ("AT2 minimum painting speed","AT2 maximum painting speed")):
            spin.setRange(20.,350.)
            spin.setDecimals(1)
            spin.setSuffix(" mm/s")
            spin.setValue(value)
            form.addRow(label,spin)

        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.5, 100.0)
        self.spacing_spin.setDecimals(1)
        self.spacing_spin.setSingleStep(0.5)
        self.spacing_spin.setSuffix(" mm")
        self.spacing_spin.setValue(float(self.settings["waypoint_spacing_mm"]))
        form.addRow("Trajectory point spacing", self.spacing_spin)

        self.tilt_spin = QDoubleSpinBox()
        self.tilt_spin.setRange(10.0, 45.0)
        self.tilt_spin.setDecimals(1)
        self.tilt_spin.setSingleStep(0.5)
        self.tilt_spin.setSuffix("°")
        self.tilt_spin.setValue(fixed_x_tilt_limit(self.settings))
        self.tilt_spin.setToolTip("Analyse Trajectory 2 only; expanded tilt requires confirmation for each analysis.")
        form.addRow("Maximum nozzle tilt (Analyse Trajectory 2)", self.tilt_spin)

        self.compute_combo=QComboBox()
        for label,mode in (("Automatic (GPU if available)","auto"),("CPU only","cpu"),("NVIDIA GPU (CPU fallback)","gpu")):
            self.compute_combo.addItem(label,mode)
        self.compute_combo.setCurrentIndex(max(0,self.compute_combo.findData(self.settings["compute_backend"])))
        self.compute_combo.setToolTip("Optional CUDA planning kernels; final CPU validation and physical control are unchanged.")
        form.addRow("Computation backend",self.compute_combo)
        root.addLayout(form)
        note = QLabel(
            "Painting speed determines the estimated route time. Trajectory point spacing "
            "sets the maximum arc-length distance between generated spray points along each "
            "stroke. Curved strokes are smoothed and resampled along the curve. "
            "The tilt setting is the maximum optional surface-painting correction for "
            "Analyse Trajectory 2 only; 10° is used unless you confirm a wider limit. "
            "AT2 tests cruise speeds within its range; real-motion speed gates still apply. Other planners retain their configured speed."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #9FB3C1;")
        root.addWidget(note)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("CANCEL")
        cancel.clicked.connect(self.reject)
        save = QPushButton("SAVE")
        save.setDefault(True)
        save.clicked.connect(self._accept_settings)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        root.addLayout(buttons)

    def _accept_settings(self):
        speed = float(self.speed_spin.value())
        spacing = float(self.spacing_spin.value())
        if speed <= 0.0 or spacing <= 0.0:
            QMessageBox.warning(
                self, "Invalid settings",
                "Painting speed and trajectory point spacing must be greater than zero.",
            )
            return
        if self.at2_min_spin.value()>self.at2_max_spin.value():
            QMessageBox.warning(self,"Invalid settings","AT2 minimum speed must not exceed maximum.")
            return
        self.settings = {
            "at2_min_paint_speed_mm_s":float(self.at2_min_spin.value()),
            "at2_max_paint_speed_mm_s":float(self.at2_max_spin.value()),
            "painting_speed_mm_s": speed,
            "waypoint_spacing_mm": spacing,
            "fixed_x_max_tilt_deg": fixed_x_tilt_limit({"fixed_x_max_tilt_deg": self.tilt_spin.value()}),
            "compute_backend": self.compute_combo.currentData(),
        }
        self.accept()


