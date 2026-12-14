"""Independent simulation parameters for Robot 2."""

from pathlib import Path
import json

from PySide6.QtCore import QSettings, Qt, QTimer
from ..product_pose import update_world_derived_product_poses, world_derived_pose_text

from ..common import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QDoubleSpinBox, QScrollArea, COLORS, HUDPanel


class Parameters2Page(QWidget):
    """Robot 2 world placement and painting parameters, stored independently."""

    def __init__(self):
        super().__init__()
        self.settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        self.world_pose_file = (
            Path.home() / ".local" / "share" / "OpenArmXControlStation"
            / "robot2_world_pose.json"
        )
        self._migrate_robot2_world_height()
        self._seed_robot2_settings_from_robot1()
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 12, 18, 16)
        layout.setSpacing(12)
        scroll.setWidget(content)
        root.addWidget(scroll)

        heading = QLabel("ROBOT 2 PARAMETERS")
        heading.setObjectName("Section")
        layout.addWidget(heading)

        self.widgets = {}
        self.status_labels = {}
        self._add_pose_panel(
            layout,
            "ROBOT 2 WORLD POSITION",
            "robot2/world_pose",
            {
                "x": (0.3945, -5.0, 5.0, 0.001, " m"),
                "y": (-0.5000, -5.0, 5.0, 0.001, " m"),
                "z": (0.5000, -5.0, 5.0, 0.001, " m"),
                "roll": (0.0, -360.0, 360.0, 0.1, " °"),
                "pitch": (0.0, -360.0, 360.0, 0.1, " °"),
                "yaw": (60.0, -360.0, 360.0, 0.1, " °"),
            },
            "World-to-robot2_world transform. Applied when the simulation starts.",
        )
        self._add_pose_panel(
            layout,
            "PUMP PRODUCT POSE / ROBOT 2",
            "robot2/product_pose",
            {
                "x": (0.12, -5.0, 5.0, 0.001, " m"),
                "y": (0.725, -5.0, 5.0, 0.001, " m"),
                "z": (0.44, -5.0, 5.0, 0.001, " m"),
                "roll": (118.83, -360.0, 360.0, 0.1, " °"),
                "pitch": (16.25, -360.0, 360.0, 0.1, " °"),
                "yaw": (-93.64, -360.0, 360.0, 0.1, " °"),
            },
            "Automatically calculated from the shared World product pose in Robot 2 base coordinates. All six values are read-only.",
        )

        motion = HUDPanel("ROBOT 2 PAINTING MOTION")
        self._add_value_row(motion, "VELOCITY SCALE", "robot2/painting_motion/velocity_scale", 1.0, 0.01, 1.0, 0.05, "")
        self._add_value_row(motion, "ACCELERATION SCALE", "robot2/painting_motion/acceleration_scale", 0.8, 0.01, 3.0, 0.05, "")
        self._add_value_row(motion, "JOINT ACCELERATION LIMIT", "robot2/motion/joint_acceleration_limit", 1.0, 1.0, 10.0, 1.0, " rad/s²", decimals=0)
        self._add_value_row(motion, "TCP POSITION TOLERANCE", "robot2/tcp_verification/position_tolerance_mm", 10.0, 0.1, 50.0, 0.5, " mm")
        self._add_value_row(motion, "TCP ORIENTATION TOLERANCE", "robot2/tcp_verification/orientation_tolerance_degrees", 3.0, 0.1, 180.0, 0.5, " °")
        note = QLabel(
            "Robot 2 CSV execution uses only Robot 2 motion scales and TCP tolerances. "
            "Its joint acceleration limit is applied to all seven MoveIt joints when "
            "the simulation starts; restart the simulation after changing that limit. "
            "Changes are saved automatically."
        )
        note.setObjectName("Dim")
        note.setWordWrap(True)
        motion.add_widget(note)
        layout.addWidget(motion)
        layout.addStretch(1)
        self._write_world_pose_file()
        self._pose_refresh_timer = QTimer(self)
        self._pose_refresh_timer.setInterval(500)
        self._pose_refresh_timer.timeout.connect(self._refresh_world_derived_pose_display)
        self._pose_refresh_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        self.settings.sync()
        update_world_derived_product_poses(self.settings)
        self._refresh_world_derived_pose_display()
        prefix = "robot2/product_pose"
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            widget = self.widgets.get(f"{prefix}/{axis}")
            if widget is None:
                continue
            try:
                value = float(self.settings.value(f"{prefix}/{axis}", widget.value()))
            except (TypeError, ValueError):
                continue
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _migrate_robot2_world_height(self):
        """Move the existing default Robot 2 world height from 0.8 m to 0.5 m."""
        key = "robot2/world_pose/z"
        raw = self.settings.value(key)
        try:
            current = float(raw) if raw is not None else 0.8
        except (TypeError, ValueError):
            current = 0.8
        if raw is None or abs(current - 0.8) < 1e-9:
            self.settings.setValue(key, 0.5)
            self.settings.sync()

    def _seed_robot2_settings_from_robot1(self):
        """Copy current Robot 1 settings once; Robot 2 remains independently editable."""
        pairs = {
            "robot2/painting_motion/velocity_scale": "painting_motion/velocity_scale",
            "robot2/painting_motion/acceleration_scale": "painting_motion/acceleration_scale",
            "robot2/motion/joint_acceleration_limit": "motion/joint_acceleration_limit",
            "robot2/tcp_verification/position_tolerance_mm": "tcp_verification/position_tolerance_mm",
            "robot2/tcp_verification/orientation_tolerance_degrees": "tcp_verification/orientation_tolerance_degrees",
        }
        for robot2_key, robot1_key in pairs.items():
            if not self.settings.contains(robot2_key):
                source_value = self.settings.value(robot1_key)
                if source_value is not None:
                    self.settings.setValue(robot2_key, source_value)
        self.settings.sync()

    def _write_world_pose_file(self):
        values = {
            key: float(self.settings.value(f"robot2/world_pose/{key}", default))
            for key, default in {
                "x": 0.3945, "y": -0.5000, "z": 0.5000,
                "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
            }.items()
        }
        self.world_pose_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.world_pose_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.world_pose_file)

    def _add_pose_panel(self, parent_layout, title, prefix, defaults, note_text):
        panel = HUDPanel(title)
        for row_keys, row_title in ((("x", "y", "z"), "POSITION"), (("roll", "pitch", "yaw"), "ORIENTATION / RPY")):
            row = QHBoxLayout()
            row.addWidget(QLabel(row_title))
            for key in row_keys:
                default, minimum, maximum, step, suffix = defaults[key]
                widget = QDoubleSpinBox()
                widget.setDecimals(3 if suffix == " m" else 2)
                widget.setRange(minimum, maximum)
                widget.setSingleStep(step)
                widget.setSuffix(suffix)
                widget.setKeyboardTracking(False)
                widget.setMinimumWidth(118)
                try:
                    value = float(self.settings.value(f"{prefix}/{key}", default))
                except (TypeError, ValueError):
                    value = default
                widget.setValue(value)
                if prefix.endswith("/product_pose"):
                    widget.setReadOnly(True)
                else:
                    widget.valueChanged.connect(
                        lambda value, setting_key=f"{prefix}/{key}": self._save(setting_key, value)
                    )
                self.widgets[f"{prefix}/{key}"] = widget
                row.addWidget(QLabel(key.upper()))
                row.addWidget(widget, 1)
            panel.add_layout(row)
            if prefix == "robot2/product_pose" and row_title == "POSITION":
                self.world_derived_pose_label = QLabel()
                self.world_derived_pose_label.setWordWrap(True)
                self.world_derived_pose_label.setStyleSheet(
                    "color:#FF4545; font-weight:700; font-size:11px;"
                )
                panel.add_widget(self.world_derived_pose_label)
        note = QLabel(note_text)
        note.setObjectName("Dim")
        note.setWordWrap(True)
        panel.add_widget(note)
        status = QLabel("SAVED AUTOMATICALLY")
        status.setObjectName("Dim")
        panel.add_widget(status)
        self.status_labels[prefix] = status
        parent_layout.addWidget(panel)

    def _refresh_world_derived_pose_display(self):
        self.settings.sync()
        update_world_derived_product_poses(self.settings)
        if hasattr(self, "world_derived_pose_label"):
            self.world_derived_pose_label.setText(
                world_derived_pose_text(self.settings, 2)
            )
        prefix = "robot2/product_pose"
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            widget = self.widgets.get(f"{prefix}/{axis}")
            if widget is None:
                continue
            try:
                value = float(self.settings.value(f"{prefix}/{axis}", widget.value()))
            except (TypeError, ValueError):
                continue
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _add_value_row(self, panel, label, key, default, minimum, maximum, step, suffix, decimals=2):
        row = QHBoxLayout()
        name = QLabel(label)
        name.setObjectName("Dim")
        widget = QDoubleSpinBox()
        widget.setDecimals(decimals)
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setSuffix(suffix)
        widget.setKeyboardTracking(False)
        raw = self.settings.value(key, default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = default
        if not minimum <= value <= maximum:
            value = default
        widget.setValue(value)
        widget.valueChanged.connect(lambda value, setting_key=key: self._save(setting_key, value))
        self.widgets[key] = widget
        row.addWidget(name, 1)
        row.addWidget(widget)
        panel.add_layout(row)

    def _save(self, key, value):
        self.settings.setValue(key, float(value))
        self.settings.sync()
        if key.startswith("robot2/world_pose/"):
            try:
                self._write_world_pose_file()
                update_world_derived_product_poses(self.settings)
                self._refresh_world_derived_pose_display()
            except (OSError, TypeError, ValueError) as error:
                status = self.status_labels.get("robot2/world_pose")
                if status is not None:
                    status.setText(f"SAVE FAILED: {error}")
        prefix = key.rsplit("/", 1)[0]
        if prefix in self.status_labels:
            self.status_labels[prefix].setText("SAVED AUTOMATICALLY")
