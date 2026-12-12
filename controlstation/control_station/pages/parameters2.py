"""Independent simulation parameters for Robot 2."""

from PySide6.QtCore import QSettings, Qt
from ..common import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QDoubleSpinBox, QScrollArea, COLORS, HUDPanel


class Parameters2Page(QWidget):
    """Robot 2 world placement and painting parameters, stored independently."""

    def __init__(self):
        super().__init__()
        self.settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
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
                "z": (0.8000, -5.0, 5.0, 0.001, " m"),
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
            "Uses the same pump mesh and default pose as Robot 1, in Robot 2 base coordinates.",
        )

        motion = HUDPanel("ROBOT 2 PAINTING MOTION")
        self._add_value_row(motion, "VELOCITY SCALE", "robot2/painting_motion/velocity_scale", 1.0, 0.01, 1.0, 0.05, "")
        self._add_value_row(motion, "ACCELERATION SCALE", "robot2/painting_motion/acceleration_scale", 0.8, 0.01, 3.0, 0.05, "")
        self._add_value_row(motion, "JOINT ACCELERATION LIMIT", "robot2/motion/joint_acceleration_limit", 1.0, 1.0, 10.0, 1.0, " rad/s²", decimals=0)
        self._add_value_row(motion, "TCP POSITION TOLERANCE", "robot2/tcp_verification/position_tolerance_mm", 10.0, 0.1, 50.0, 0.5, " mm")
        self._add_value_row(motion, "TCP ORIENTATION TOLERANCE", "robot2/tcp_verification/orientation_tolerance_degrees", 3.0, 0.1, 180.0, 0.5, " °")
        note = QLabel("Robot 2 simulation and CSV execution use these independent values. Changes are saved automatically.")
        note.setObjectName("Dim")
        note.setWordWrap(True)
        motion.add_widget(note)
        layout.addWidget(motion)
        layout.addStretch(1)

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
                widget.valueChanged.connect(
                    lambda value, setting_key=f"{prefix}/{key}": self._save(setting_key, value)
                )
                self.widgets[f"{prefix}/{key}"] = widget
                row.addWidget(QLabel(key.upper()))
                row.addWidget(widget, 1)
            panel.add_layout(row)
        note = QLabel(note_text)
        note.setObjectName("Dim")
        note.setWordWrap(True)
        panel.add_widget(note)
        status = QLabel("SAVED AUTOMATICALLY")
        status.setObjectName("Dim")
        panel.add_widget(status)
        self.status_labels[prefix] = status
        parent_layout.addWidget(panel)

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
        prefix = key.rsplit("/", 1)[0]
        if prefix in self.status_labels:
            self.status_labels[prefix].setText("SAVED AUTOMATICALLY")
