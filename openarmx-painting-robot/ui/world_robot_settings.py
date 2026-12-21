from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from core.world_pose import world_rpy_to_rotation_matrix
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDialog, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QStyle, QVBoxLayout, QWidget,
)


DEFAULT_WORLD_ROBOT_SETTINGS = {
    "selected_robot": "robot1",
    "workspace_conveyor_speed_mm_s": 30.0,
    "workspace_x_resolution_mm": 5.0,
    "workspace_x_min_m": 0.0,
    "workspace_x_max_m": 5.1,
    "product_world_configured": False,
    "robots": {
        f"robot{i}": {"position": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]}
        for i in range(1, 4)
    },
    "product_world": {"position": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]},
}


def workspace_motion_settings(settings):
    """Validate settings used by the independent painting workspace scan."""
    values = {}
    for key, low, high in (
        ("workspace_conveyor_speed_mm_s", 0.0, 5000.0),
        ("workspace_x_resolution_mm", 0.1, 100.0),
        ("workspace_x_min_m", -10000.0, 10000.0),
        ("workspace_x_max_m", -10000.0, 10000.0),
    ):
        value = float(settings.get(key, DEFAULT_WORLD_ROBOT_SETTINGS[key]))
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {key}: expected {low}–{high}.")
        values[key] = value
    if values["workspace_x_min_m"] >= values["workspace_x_max_m"]:
        raise ValueError("Workspace minimum World X must be less than maximum World X.")
    return values


def _rotation_from_rpy(rpy_deg):
    return world_rpy_to_rotation_matrix(rpy_deg)


def _rpy_from_rotation(rotation):
    sy = float(np.hypot(rotation[0, 0], rotation[1, 0]))
    if sy >= 1e-8:
        rpy = [
            np.arctan2(rotation[2, 1], rotation[2, 2]),
            np.arctan2(-rotation[2, 0], sy),
            np.arctan2(rotation[1, 0], rotation[0, 0]),
        ]
    else:
        rpy = [
            np.arctan2(-rotation[1, 2], rotation[1, 1]),
            np.arctan2(-rotation[2, 0], sy),
            0.0,
        ]
    return np.degrees(rpy)


def _pose_matrix(pose):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = _rotation_from_rpy(pose["rpy_deg"])
    matrix[:3, 3] = np.asarray(pose["position"], dtype=np.float64)
    return matrix


def _pose_record(matrix):
    return {
        "position": matrix[:3, 3].astype(float).tolist(),
        "rpy_deg": _rpy_from_rotation(matrix[:3, :3]).astype(float).tolist(),
    }


def load_world_robot_settings(path: str | Path, product_transform=None) -> dict:
    settings = json.loads(json.dumps(DEFAULT_WORLD_ROBOT_SETTINGS))
    config = Path(path)
    if config.exists():
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                settings.update(workspace_motion_settings(payload))
                selected_robot = str(payload.get("selected_robot", "robot1")).lower()
                settings["selected_robot"] = (
                    selected_robot if selected_robot in ("robot1", "robot2", "robot3")
                    else "robot1"
                )
                settings["product_world_configured"] = bool(
                    payload.get("product_world_configured", "product_world" in payload)
                )
                for robot_name in ("robot1", "robot2", "robot3"):
                    pose = payload.get("robots", {}).get(robot_name, {})
                    if isinstance(pose, dict):
                        settings["robots"][robot_name] = {
                            "position": list(pose.get("position", [0.0] * 3)),
                            "rpy_deg": list(pose.get("rpy_deg", [0.0] * 3)),
                        }
                product = payload.get("product_world", {})
                if isinstance(product, dict):
                    settings["product_world"] = {
                        "position": list(product.get("position", [0.0] * 3)),
                        "rpy_deg": list(product.get("rpy_deg", [0.0] * 3)),
                    }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read World robot settings: {config}") from exc

    if product_transform is not None:
        matrix = np.asarray(product_transform, dtype=np.float64)
        if matrix.shape == (4, 4) and np.all(np.isfinite(matrix)):
            settings["product_world"] = _pose_record(matrix)
    return settings


def save_world_robot_settings(path: str | Path, settings: dict) -> None:
    config = Path(path)
    config.parent.mkdir(parents=True, exist_ok=True)
    selected_robot = str(settings.get("selected_robot", "robot1")).lower()
    payload = {
        **workspace_motion_settings(settings),
        "selected_robot": (
            selected_robot if selected_robot in ("robot1", "robot2", "robot3")
            else "robot1"
        ),
        "product_world_configured": bool(
            settings.get("product_world_configured", False)
        ),
        "robots": {
            name: {
                "position": [float(v) for v in settings["robots"][name]["position"]],
                "rpy_deg": [float(v) for v in settings["robots"][name]["rpy_deg"]],
            }
            for name in ("robot1", "robot2", "robot3")
        },
        "product_world": {
            "position": [float(v) for v in settings["product_world"]["position"]],
            "rpy_deg": [float(v) for v in settings["product_world"]["rpy_deg"]],
        },
    }
    temporary = config.with_suffix(config.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config)


class WorldRobotSettingsDialog(QDialog):
    """HUD-style World-frame robot installation and product pose editor."""

    FIELD_NAMES = ("X", "Y", "Z", "R", "P", "Y")

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WORLD & ROBOT CONFIGURATION")
        self.setMinimumSize(900, 760)
        self.resize(1040, 900)
        self.setModal(True)
        self.settings = json.loads(json.dumps(settings))
        self._input_fields = {}
        self._output_fields = {}
        self._build_ui()
        self._refresh_local_poses()

    def _style(self):
        self.setStyleSheet("""
            QDialog { background: #08131D; color: #DCEAF2; }
            QLabel { color: #DCEAF2; }
            QLabel#DialogTitle { color: #00E5FF; font-size: 17pt; font-weight: 900; }
            QLabel#SectionCaption { color: #70A7BC; font-size: 9pt; font-weight: 800; }
            QLabel#UnitNote { color: #8EA6B4; font-size: 9pt; }
            QGroupBox {
                color: #00DDF5; font-weight: 800;
                border: 1px solid #31566A; border-radius: 8px;
                margin-top: 13px; padding: 12px 9px 9px 9px;
                background: #0D1D29;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
            QDoubleSpinBox {
                min-height: 31px; background: #102635; color: #F0F7FA;
                border: 1px solid #365D70; border-radius: 4px; padding: 3px 6px;
                selection-background-color: #007D91;
            }
            QDoubleSpinBox:focus { border: 1px solid #00E5FF; }
            QLineEdit {
                min-height: 31px; background: #101F2A; color: #9FE8F2;
                border: 1px solid #29495B; border-radius: 4px; padding: 3px 7px;
                font-family: monospace; font-weight: 700;
            }
            QPushButton {
                min-height: 38px; min-width: 120px; border-radius: 5px;
                padding: 5px 14px; font-weight: 900;
                background: #18384A; color: #EAF7FC; border: 1px solid #3A7188;
            }
            QPushButton:hover { background: #20546A; border-color: #00E5FF; }
            QPushButton#SaveButton { background: #006B78; border-color: #00E5FF; }
            QPushButton#SaveButton:hover { background: #00899A; }
            QScrollArea { border: none; background: transparent; }
        """)

    def _build_ui(self):
        self._style()
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        title = QLabel("ROBOT SETTINGS")
        title.setObjectName("DialogTitle")
        root.addWidget(title)
        subtitle = QLabel("WORLD FRAME • INSTALLATION POSES • LIVE COORDINATE TRANSFORMS")
        subtitle.setObjectName("SectionCaption")
        root.addWidget(subtitle)
        note = QLabel("Linear units: meters (m)     Angular units: degrees (°)     Rotation order: R → P → Y (Rz · Ry · Rx)")
        note.setObjectName("UnitNote")
        root.addWidget(note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(2, 4, 8, 4)
        body_layout.setSpacing(8)

        robot_group = QGroupBox("ROBOT INSTALLATION — WORLD FRAME")
        robot_layout = QVBoxLayout(robot_group)
        robot_layout.setSpacing(8)
        for index in range(1, 4):
            name = f"robot{index}"
            robot_layout.addWidget(self._make_pose_editor(
                f"ROBOT {index}", ("robot", name), self.settings["robots"][name]
            ))
        body_layout.addWidget(robot_group)

        product_group = QGroupBox("PRODUCT POSE — WORLD FRAME")
        product_layout = QVBoxLayout(product_group)
        product_layout.addWidget(self._make_pose_editor(
            "PRODUCT / CAD ORIGIN", ("product", "world"), self.settings["product_world"]
        ))
        body_layout.addWidget(product_group)

        conveyor_group = QGroupBox("PAINTING WORKSPACE — CONVEYOR")
        conveyor_form = QFormLayout(conveyor_group)
        self._workspace_motion_fields = {}
        for key, label, unit, low, high in (
            ("workspace_conveyor_speed_mm_s", "Conveyor speed (+World X)", " mm/s", 0.0, 5000.0),
            ("workspace_x_resolution_mm", "World X search step", " mm", 0.1, 100.0),
            ("workspace_x_min_m", "Minimum product World X", " m", -10000.0, 10000.0),
            ("workspace_x_max_m", "Maximum product World X", " m", -10000.0, 10000.0),
        ):
            spin = QDoubleSpinBox()
            spin.setDecimals(4 if unit == " m" else 1)
            spin.setRange(low, high)
            spin.setSuffix(unit)
            spin.setValue(workspace_motion_settings(self.settings)[key])
            self._workspace_motion_fields[key] = spin
            if key == "workspace_conveyor_speed_mm_s":
                spin.setSingleStep(1.0)
                spin.setKeyboardTracking(False)
                row = QHBoxLayout()
                row.addWidget(spin)
                zero = QPushButton("Set 0 (stationary)")
                zero.clicked.connect(lambda checked=False, field=spin: field.setValue(0.0))
                row.addWidget(zero)
                conveyor_form.addRow(label, row)
            else:
                conveyor_form.addRow(label, spin)
        workspace_note = QLabel("These settings apply to all conveyor previews and workspace scans. "
                                "Set 0 mm/s to keep the product at its configured position.")
        workspace_note.setWordWrap(True)
        workspace_note.setObjectName("UnitNote")
        conveyor_form.addRow(workspace_note)
        body_layout.addWidget(conveyor_group)

        local_group = QGroupBox("AUTOMATIC PRODUCT POSES IN ROBOT BASE FRAMES")
        local_layout = QVBoxLayout(local_group)
        local_note = QLabel("Read-only values. Updated immediately whenever a World-frame input changes.")
        local_note.setObjectName("UnitNote")
        local_layout.addWidget(local_note)
        for index in range(1, 4):
            row = QVBoxLayout()
            label = QLabel(f"ROBOT {index} BASE FRAME")
            label.setObjectName("SectionCaption")
            row.addWidget(label)
            fields = QLineEdit()
            fields.setReadOnly(True)
            fields.setText("X 0.000000   Y 0.000000   Z 0.000000   R 0.000°   P 0.000°   Y 0.000°")
            self._output_fields[f"robot{index}"] = fields
            row.addWidget(fields)
            local_layout.addLayout(row)
        body_layout.addWidget(local_group)
        body_layout.addStretch(1)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("CANCEL")
        cancel.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton))
        cancel.setAutoDefault(False)
        cancel.setDefault(False)
        cancel.clicked.connect(self.reject)
        save = QPushButton("SAVE")
        save.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        save.setObjectName("SaveButton")
        save.setAutoDefault(False)
        save.setDefault(False)
        save.clicked.connect(self._save)
        footer.addWidget(cancel)
        footer.addWidget(save)
        root.addLayout(footer)

    def _make_pose_editor(self, title, key, pose):
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(2, 3, 2, 3)
        heading = QLabel(title)
        heading.setObjectName("SectionCaption")
        layout.addWidget(heading)

        grid = QGridLayout()
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(4)
        values = list(pose["position"]) + list(pose["rpy_deg"])
        for column, (field_name, value) in enumerate(zip(self.FIELD_NAMES, values)):
            label = QLabel(field_name)
            label.setAlignment(Qt.AlignCenter)
            label.setObjectName("UnitNote")
            spin = QDoubleSpinBox()
            spin.setDecimals(4 if column < 3 else 3)
            spin.setRange(-10000.0 if column < 3 else -36000.0,
                          10000.0 if column < 3 else 36000.0)
            spin.setSingleStep(0.01 if column < 3 else 1.0)
            spin.setValue(float(value))
            spin.setKeyboardTracking(True)
            spin.valueChanged.connect(self._refresh_local_poses)
            grid.addWidget(label, 0, column)
            grid.addWidget(spin, 1, column)
            self._input_fields.setdefault(key, []).append(spin)
        layout.addLayout(grid)
        return wrapper

    def _read_pose(self, key):
        values = [float(field.value()) for field in self._input_fields[key]]
        return {"position": values[:3], "rpy_deg": values[3:]}

    def _refresh_local_poses(self, *_):
        try:
            product = self._read_pose(("product", "world"))
            transform_world_product = _pose_matrix(product)
            for index in range(1, 4):
                name = f"robot{index}"
                transform_world_robot = _pose_matrix(
                    self._read_pose(("robot", name))
                )
                transform_robot_product = np.linalg.inv(
                    transform_world_robot
                ) @ transform_world_product
                pose = _pose_record(transform_robot_product)
                x, y, z = pose["position"]
                roll, pitch, yaw = pose["rpy_deg"]
                self._output_fields[name].setText(
                    f"X {x:+.4f} m    Y {y:+.4f} m    Z {z:+.4f} m    "
                    f"R {roll:+.3f}°    P {pitch:+.3f}°    Y {yaw:+.3f}°"
                )
        except (ValueError, np.linalg.LinAlgError) as exc:
            for field in self._output_fields.values():
                field.setText(f"TRANSFORM ERROR: {exc}")

    def _save(self):
        selected_robot = self.settings.get("selected_robot", "robot1")
        product_world_configured = bool(
            self.settings.get("product_world_configured", False)
        )
        try:
            workspace = workspace_motion_settings({key: field.value() for key, field in self._workspace_motion_fields.items()})
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid workspace settings", str(exc))
            return
        self.settings = {
            **workspace,
            "selected_robot": selected_robot,
            "product_world_configured": product_world_configured,
            "robots": {
                f"robot{i}": self._read_pose(("robot", f"robot{i}"))
                for i in range(1, 4)
            },
            "product_world": self._read_pose(("product", "world")),
        }
        self.accept()

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

