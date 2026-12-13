"""Robot parameter inspection and hardware build page."""

from PySide6.QtCore import QSettings, Qt

from ..common import (
    json,
    os,
    time,
    signal,
    shutil,
    datetime,
    Path,
    QTimer,
    QProcess,
    QUrl,
    QDesktopServices,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QMessageBox,
    QDoubleSpinBox,
    QComboBox,
    QScrollArea,
    COLORS,
    HUDPanel,
    EmbeddedTerminal,
    start_embedded_command,
    read_terminal_pid,
    read_terminal_wrapper_pid,
    terminal_process_group_exists,
)

# PAGE 04 - PARAMETERS
# ============================================================

class ParametersPage(QWidget):

    WORKSPACE = Path.home() / "openarmx_ws"
    def __init__(self, robot_control_page=None, device_page=None):
        super().__init__()
        self.robot_control_page = robot_control_page
        self.device_page = device_page
        self.build_process = None
        self.build_pid_file = None
        self.build_exit_file = None
        self.build_source_backup = None
        self.calibration_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        self.initial_pose_rpy_path = (
            self.WORKSPACE / "megapose6d_cpu" / "live_data"
            / "initial_standard_pose_rpy.json"
        )
        self._initial_pose_rpy_cleanup_error = None
        try:
            self.initial_pose_rpy_path.unlink(missing_ok=True)
        except OSError as exc:
            self._initial_pose_rpy_cleanup_error = str(exc)
        try:
            zero_tolerance = float(
                self.calibration_settings.value(
                    "zero_calibration/tolerance_degrees", 2.0
                )
            )
        except (TypeError, ValueError):
            zero_tolerance = 2.0
        if not 0.1 <= zero_tolerance <= 5.0:
            zero_tolerance = 2.0

        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(8, 8, 8, 8)
        page_layout.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setObjectName("ParametersScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        content = QWidget()
        content.setObjectName("ParametersContent")
        outer = QVBoxLayout(content)
        outer.setContentsMargins(14, 12, 18, 16)
        outer.setSpacing(12)
        scroll.setWidget(content)
        page_layout.addWidget(scroll)

        heading = QLabel("ROBOT PARAMETERS")
        heading.setObjectName("Section")
        outer.addWidget(heading)

        zero_panel = HUDPanel("ZERO CALIBRATION")
        zero_row = QHBoxLayout()
        zero_label = QLabel("ACCEPTABLE ZERO POSITION ERROR")
        zero_label.setObjectName("Dim")
        self.zero_tolerance_spin = QDoubleSpinBox()
        self.zero_tolerance_spin.setDecimals(2)
        self.zero_tolerance_spin.setRange(0.10, 5.00)
        self.zero_tolerance_spin.setSingleStep(0.10)
        self.zero_tolerance_spin.setSuffix(" °")
        self.zero_tolerance_spin.setKeyboardTracking(False)
        self.zero_tolerance_spin.setMinimumWidth(116)
        self.zero_tolerance_spin.setValue(zero_tolerance)
        self.zero_tolerance_spin.valueChanged.connect(
            self._save_zero_tolerance
        )
        self.zero_tolerance_status = QLabel("SAVED AUTOMATICALLY")
        self.zero_tolerance_status.setObjectName("Dim")
        zero_row.addWidget(zero_label, 1)
        zero_row.addWidget(self.zero_tolerance_spin)
        zero_row.addWidget(self.zero_tolerance_status)
        zero_panel.add_layout(zero_row)

        duration_row = QHBoxLayout()
        duration_label = QLabel("ZERO CORRECTION DURATION")
        duration_label.setObjectName("Dim")
        self.zero_duration_spin = QDoubleSpinBox()
        self.zero_duration_spin.setDecimals(1)
        self.zero_duration_spin.setRange(1.0, 30.0)
        self.zero_duration_spin.setSingleStep(0.5)
        self.zero_duration_spin.setSuffix(" s")
        self.zero_duration_spin.setKeyboardTracking(False)
        self.zero_duration_spin.setMinimumWidth(116)
        try:
            zero_duration = float(
                self.calibration_settings.value(
                    "zero_calibration/duration_seconds", 5.0
                )
            )
        except (TypeError, ValueError):
            zero_duration = 5.0
        if not 1.0 <= zero_duration <= 30.0:
            zero_duration = 5.0
        self.zero_duration_spin.setValue(zero_duration)
        self.zero_duration_spin.valueChanged.connect(self._save_zero_duration)
        self.zero_duration_status = QLabel("SAVED AUTOMATICALLY")
        self.zero_duration_status.setObjectName("Dim")
        duration_row.addWidget(duration_label, 1)
        duration_row.addWidget(self.zero_duration_spin)
        duration_row.addWidget(self.zero_duration_status)
        zero_panel.add_layout(duration_row)

        zero_note = QLabel(
            "Applied to each of the 15 arm motors. Communication, fault, "
            "and motion checks remain mandatory."
        )
        zero_note.setObjectName("Dim")
        zero_note.setWordWrap(True)
        zero_panel.add_widget(zero_note)
        outer.addWidget(zero_panel)

        product_pose_panel = HUDPanel("PUMP PRODUCT POSE  /  ROBOT 1")
        self.product_pose_widgets = {}
        product_pose_defaults = {
            "x": (0.35, -5.0, 5.0, 0.001, " m"),
            "y": (0.65, -5.0, 5.0, 0.001, " m"),
            "z": (0.40, -5.0, 5.0, 0.001, " m"),
            "roll": (-71.85, -360.0, 360.0, 0.1, " °"),
            "pitch": (-23.82, -360.0, 360.0, 0.1, " °"),
            "yaw": (0.0, -360.0, 360.0, 0.1, " °"),
        }
        legacy_position = {"x": 0.12, "y": 0.725, "z": 0.44}
        for key, old_value in legacy_position.items():
            setting_key = f"pump_paint_sim/product_pose/{key}"
            raw_value = self.calibration_settings.value(setting_key)
            try:
                saved_value = float(raw_value) if raw_value is not None else old_value
            except (TypeError, ValueError):
                saved_value = old_value
            if raw_value is None or abs(saved_value - old_value) < 1e-9:
                self.calibration_settings.setValue(
                    setting_key, product_pose_defaults[key][0]
                )
        legacy_orientation = {
            "roll": 118.83, "pitch": 16.25, "yaw": -93.64,
        }
        for key, old_value in legacy_orientation.items():
            setting_key = f"pump_paint_sim/product_pose/{key}"
            raw_value = self.calibration_settings.value(setting_key)
            try:
                saved_value = float(raw_value) if raw_value is not None else old_value
            except (TypeError, ValueError):
                saved_value = old_value
            if raw_value is None or abs(saved_value - old_value) < 1e-9:
                self.calibration_settings.setValue(
                    setting_key, product_pose_defaults[key][0]
                )
        self.calibration_settings.sync()

        for row_keys, row_title in (
            (("x", "y", "z"), "POSITION"),
            (("roll", "pitch", "yaw"), "ORIENTATION / RPY"),
        ):
            pose_row = QHBoxLayout()
            pose_row.addWidget(QLabel(row_title))
            for key in row_keys:
                default, minimum, maximum, step, suffix = product_pose_defaults[key]
                spin = QDoubleSpinBox()
                spin.setDecimals(3 if suffix == " m" else 2)
                spin.setRange(minimum, maximum)
                spin.setSingleStep(step)
                spin.setSuffix(suffix)
                spin.setKeyboardTracking(False)
                spin.setMinimumWidth(118)
                try:
                    saved = float(self.calibration_settings.value(
                        f"pump_paint_sim/product_pose/{key}", default
                    ))
                except (TypeError, ValueError):
                    saved = default
                spin.setValue(saved)
                spin.valueChanged.connect(
                    lambda value, setting_key=key:
                        self._save_product_pose(setting_key, value)
                )
                self.product_pose_widgets[key] = spin
                pose_row.addWidget(QLabel(key.upper()))
                pose_row.addWidget(spin, 1)
            product_pose_panel.add_layout(pose_row)

        self.product_pose_status = QLabel("SAVED AUTOMATICALLY")
        self.product_pose_status.setObjectName("Dim")
        product_pose_panel.add_widget(self.product_pose_status)
        product_pose_note = QLabel(
            "Robot 1 product pose in the original Robot 1 base coordinates. "
            "This setting remains independent from the shared World product pose."
        )
        product_pose_note.setObjectName("Dim")
        product_pose_note.setWordWrap(True)
        product_pose_panel.add_widget(product_pose_note)
        outer.addWidget(product_pose_panel)

        world_product_pose_panel = HUDPanel("PUMP PRODUCT POSE  /  WORLD")
        self.world_product_pose_widgets = {}
        world_product_pose_defaults = {
            "x": (0.590, -5.0, 5.0, 0.001, " m"),
            "y": (0.005, -5.0, 5.0, 0.001, " m"),
            "z": (1.200, -5.0, 5.0, 0.001, " m"),
            "roll": (-71.85, -360.0, 360.0, 0.1, " °"),
            "pitch": (-23.82, -360.0, 360.0, 0.1, " °"),
            "yaw": (180.0, -360.0, 360.0, 0.1, " °"),
        }
        for row_keys, row_title in (
            (("x", "y", "z"), "WORLD POSITION"),
            (("roll", "pitch", "yaw"), "WORLD ORIENTATION / RPY"),
        ):
            pose_row = QHBoxLayout()
            pose_row.addWidget(QLabel(row_title))
            for key in row_keys:
                default, minimum, maximum, step, suffix = world_product_pose_defaults[key]
                spin = QDoubleSpinBox()
                spin.setDecimals(3 if suffix == " m" else 2)
                spin.setRange(minimum, maximum)
                spin.setSingleStep(step)
                spin.setSuffix(suffix)
                spin.setKeyboardTracking(False)
                spin.setMinimumWidth(118)
                try:
                    saved = float(self.calibration_settings.value(
                        f"pump_paint_sim/world_product_pose/{key}", default
                    ))
                except (TypeError, ValueError):
                    saved = default
                spin.setValue(saved)
                spin.valueChanged.connect(
                    lambda value, setting_key=key:
                        self._save_world_product_pose(setting_key, value)
                )
                self.world_product_pose_widgets[key] = spin
                pose_row.addWidget(QLabel(key.upper()))
                pose_row.addWidget(spin, 1)
            world_product_pose_panel.add_layout(pose_row)

        self.world_product_pose_status = QLabel("SAVED AUTOMATICALLY")
        self.world_product_pose_status.setObjectName("Dim")
        world_product_pose_panel.add_widget(self.world_product_pose_status)
        world_product_pose_note = QLabel(
            "Shared product pose in the World frame for the common product visualization "
            "and conveyor path. Robot 1, Robot 2, and Robot 3 local product settings remain separate."
        )
        world_product_pose_note.setObjectName("Dim")
        world_product_pose_note.setWordWrap(True)
        world_product_pose_panel.add_widget(world_product_pose_note)
        outer.addWidget(world_product_pose_panel)

        conveyor_panel = HUDPanel("CONVEYOR TRACKING")
        conveyor_row = QHBoxLayout()
        conveyor_label = QLabel("CONVEYOR SPEED")
        conveyor_label.setObjectName("Dim")
        self.conveyor_speed_spin = QDoubleSpinBox()
        self.conveyor_speed_spin.setDecimals(1)
        self.conveyor_speed_spin.setRange(0.0, 30.0)
        self.conveyor_speed_spin.setSingleStep(0.5)
        self.conveyor_speed_spin.setSuffix(" mm/s")
        self.conveyor_speed_spin.setKeyboardTracking(False)
        self.conveyor_speed_spin.setMinimumWidth(132)
        try:
            raw_conveyor_speed = self.calibration_settings.value(
                "conveyor/speed_mm_s", None
            )
            conveyor_speed = (
                30.0 if raw_conveyor_speed is None else float(raw_conveyor_speed)
            )
            migration_done = str(
                self.calibration_settings.value(
                    "conveyor/speed_default_migrated_30", "false"
                )
            ).strip().lower() in ("1", "true", "yes")
            if not migration_done:
                if abs(conveyor_speed - 2.0) <= 1e-9:
                    conveyor_speed = 30.0
                    self.calibration_settings.setValue(
                        "conveyor/speed_mm_s", conveyor_speed
                    )
                self.calibration_settings.setValue(
                    "conveyor/speed_default_migrated_30", True
                )
                self.calibration_settings.sync()
        except (TypeError, ValueError):
            conveyor_speed = 0.0
        if not 0.0 <= conveyor_speed <= 30.0:
            conveyor_speed = 0.0
        self.conveyor_speed_spin.setValue(conveyor_speed)
        self.conveyor_speed_spin.valueChanged.connect(
            self._save_conveyor_speed
        )
        self.conveyor_speed_status = QLabel("SAVED AUTOMATICALLY")
        self.conveyor_speed_status.setObjectName("Dim")
        conveyor_row.addWidget(conveyor_label, 1)
        conveyor_row.addWidget(self.conveyor_speed_spin)
        conveyor_row.addWidget(self.conveyor_speed_status)
        conveyor_panel.add_layout(conveyor_row)

        initial_x_row = QHBoxLayout()
        initial_x_label = QLabel("INITIAL PRODUCT X POSITION")
        initial_x_label.setObjectName("Dim")
        self.initial_product_x_spin = QDoubleSpinBox()
        self.initial_product_x_spin.setDecimals(3)
        self.initial_product_x_spin.setRange(-5.0, 5.0)
        self.initial_product_x_spin.setSingleStep(0.01)
        self.initial_product_x_spin.setSuffix(" m")
        self.initial_product_x_spin.setKeyboardTracking(False)
        self.initial_product_x_spin.setMinimumWidth(132)
        try:
            initial_product_x = float(
                self.calibration_settings.value(
                    "conveyor/initial_product_x_m", 0.0
                )
            )
        except (TypeError, ValueError):
            initial_product_x = 0.0
        if not -5.0 <= initial_product_x <= 5.0:
            initial_product_x = 0.0
        self.initial_product_x_spin.setValue(initial_product_x)
        self.initial_product_x_spin.valueChanged.connect(
            self._save_initial_product_x
        )
        initial_x_row.addWidget(initial_x_label, 1)
        initial_x_row.addWidget(self.initial_product_x_spin)
        conveyor_panel.add_layout(initial_x_row)

        conveyor_note = QLabel(
            "Set the shared product mesh-center X position in World. "
            "RUN ORIGINAL CSV, RUN ORIGINAL CSV 2, and RUN ORIGINAL CSV 3 "
            "place the product here and keep the conveyor stopped for waypoint tests. "
            "Initial Y, Z, and orientation come from Pump Product Pose / World."
        )
        conveyor_note.setObjectName("Dim")
        conveyor_note.setWordWrap(True)
        conveyor_panel.add_widget(conveyor_note)
        outer.addWidget(conveyor_panel)

        csv_trigger_panel = HUDPanel("AUTOMATIC CSV START POSITION / WORLD")
        self.csv_start_position_widgets = {}
        csv_trigger_defaults = {
            1: 0.590,
            2: 0.254,
            3: 0.950,
        }
        for robot_number, default_x in csv_trigger_defaults.items():
            trigger_row = QHBoxLayout()
            trigger_label = QLabel(f"ROBOT {robot_number} CSV START X")
            trigger_label.setObjectName("Dim")
            trigger_spin = QDoubleSpinBox()
            trigger_spin.setDecimals(3)
            trigger_spin.setRange(-5.0, 5.0)
            trigger_spin.setSingleStep(0.001)
            trigger_spin.setSuffix(" m")
            trigger_spin.setKeyboardTracking(False)
            trigger_spin.setMinimumWidth(132)
            setting_key = f"conveyor/robot{robot_number}_csv_start_x_world_m"
            try:
                saved_x = float(self.calibration_settings.value(setting_key, default_x))
            except (TypeError, ValueError):
                saved_x = default_x
            if not -5.0 <= saved_x <= 5.0:
                saved_x = default_x
            trigger_spin.setValue(saved_x)
            trigger_spin.valueChanged.connect(
                lambda value, robot=robot_number:
                    self._save_csv_start_position(robot, value)
            )
            self.csv_start_position_widgets[robot_number] = trigger_spin
            trigger_row.addWidget(trigger_label, 1)
            trigger_row.addWidget(trigger_spin)
            csv_trigger_panel.add_layout(trigger_row)
        self.csv_start_position_status = QLabel("SAVED AUTOMATICALLY")
        self.csv_start_position_status.setObjectName("Dim")
        csv_trigger_panel.add_widget(self.csv_start_position_status)
        csv_trigger_note = QLabel(
            "World X coordinate of the moving product mesh center. "
            "Each robot starts its own loaded CSV once when the product crosses its position. "
            "Simulation test only; hardware automatic triggering remains disabled."
        )
        csv_trigger_note.setObjectName("Dim")
        csv_trigger_note.setWordWrap(True)
        csv_trigger_panel.add_widget(csv_trigger_note)
        outer.addWidget(csv_trigger_panel)

        motion_scale_panel = HUDPanel("PAINTING MOTION SCALE")
        self.painting_scale_widgets = {}
        self.painting_scale_invalid_values = {}
        motion_scale_defaults = {
            "velocity": (1.00, 0.01, 1.00, 0.05),
            "acceleration": (0.80, 0.01, 3.00, 0.05),
        }
        motion_scale_row = QHBoxLayout()
        for key, label in (
            ("velocity", "VELOCITY SCALE"),
            ("acceleration", "ACCELERATION SCALE"),
        ):
            default, minimum, maximum, step = motion_scale_defaults[key]
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(132)
            raw_saved = self.calibration_settings.value(
                f"painting_motion/{key}_scale", default
            )
            try:
                saved = float(raw_saved)
            except (TypeError, ValueError):
                saved = None

            saved_is_valid = (
                saved is not None
                and minimum <= saved <= maximum
            )
            if saved_is_valid:
                spin.setValue(saved)
            else:
                # Keep the invalid stored value untouched. The displayed
                # minimum is only an editable replacement, not a saved value.
                spin.setValue(minimum)
                self.painting_scale_invalid_values[key] = str(raw_saved)

            spin.valueChanged.connect(
                lambda value, setting_key=key:
                    self._save_painting_motion_scale(setting_key, value)
            )
            self.painting_scale_widgets[key] = spin
            motion_scale_row.addWidget(QLabel(label))
            motion_scale_row.addWidget(spin, 1)
        motion_scale_panel.add_layout(motion_scale_row)
        motion_scale_note = QLabel(
            "Applied to the next painting run. Velocity must be greater than 0 and no more than 1.00."
        )
        motion_scale_note.setObjectName("Dim")
        motion_scale_note.setWordWrap(True)
        motion_scale_panel.add_widget(motion_scale_note)
        self.painting_scale_status = QLabel("SAVED AUTOMATICALLY")
        self.painting_scale_status.setObjectName("Dim")
        if "velocity" in self.painting_scale_invalid_values:
            invalid_value = self.painting_scale_invalid_values["velocity"]
            self.painting_scale_status.setText(
                f"WARNING: SAVED VELOCITY VALUE {invalid_value} IS INVALID. "
                "Choose and save a value from 0.01 to 1.00."
            )
            self.painting_scale_status.setStyleSheet(
                f"color: {COLORS['yellow']}; font-weight: bold;"
            )
        motion_scale_panel.add_widget(self.painting_scale_status)
        outer.addWidget(motion_scale_panel)

        joint_acceleration_panel = HUDPanel("JOINT ACCELERATION LIMIT")
        joint_acceleration_row = QHBoxLayout()
        joint_acceleration_label = QLabel("JOINT ACCELERATION LIMIT")
        joint_acceleration_label.setObjectName("Dim")
        self.joint_acceleration_combo = QComboBox()
        self.joint_acceleration_combo.setMinimumWidth(132)
        for acceleration_value in range(1, 11):
            self.joint_acceleration_combo.addItem(
                f"{acceleration_value} rad/s²", acceleration_value
            )
        raw_acceleration_limit = self.calibration_settings.value(
            "motion/joint_acceleration_limit",
            self.calibration_settings.value("simulation/joint_acceleration_limit", 1)
        )
        try:
            saved_acceleration_limit = int(str(raw_acceleration_limit).strip())
        except (TypeError, ValueError):
            saved_acceleration_limit = 0
        self.joint_acceleration_invalid_value = not (
            1 <= saved_acceleration_limit <= 10
        )
        if self.joint_acceleration_invalid_value:
            saved_acceleration_limit = 1
        self.joint_acceleration_combo.setCurrentIndex(
            saved_acceleration_limit - 1
        )
        self.joint_acceleration_combo.currentIndexChanged.connect(
            self._save_joint_acceleration_limit
        )
        self.joint_acceleration_status = QLabel(
            "INVALID SAVED VALUE — DEFAULTING TO 1" 
            if self.joint_acceleration_invalid_value
            else "SAVED AUTOMATICALLY"
        )
        self.joint_acceleration_status.setObjectName("Dim")
        joint_acceleration_row.addWidget(joint_acceleration_label, 1)
        joint_acceleration_row.addWidget(self.joint_acceleration_combo)
        joint_acceleration_row.addWidget(self.joint_acceleration_status)
        joint_acceleration_panel.add_layout(joint_acceleration_row)
        joint_acceleration_note = QLabel(
            "Applied to MoveIt trajectory planning for both simulation and the real robot. "
            "The same limit is assigned to all 14 arm joints. ACCELERATION SCALE is applied on top. "
            "This is not a direct motor-driver acceleration command. Start low and verify measured motion."
        )
        joint_acceleration_note.setObjectName("Dim")
        joint_acceleration_note.setWordWrap(True)
        joint_acceleration_panel.add_widget(joint_acceleration_note)
        outer.addWidget(joint_acceleration_panel)

        verification_panel = HUDPanel("TCP POSE VERIFICATION")
        self.tcp_verification_widgets = {}
        verification_defaults = {
            "position_tolerance_mm": (10.0, 0.1, 50.0, 0.5, " mm"),
            "orientation_tolerance_degrees": (3.0, 0.1, 180.0, 0.5, " °"),
        }
        verification_row = QHBoxLayout()
        for key, label in (
            ("position_tolerance_mm", "POSITION ERROR"),
            ("orientation_tolerance_degrees", "ORIENTATION ERROR"),
        ):
            default, minimum, maximum, step, suffix = verification_defaults[key]
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(132)
            raw_saved = self.calibration_settings.value(f"tcp_verification/{key}", default)
            try:
                saved = float(raw_saved)
            except (TypeError, ValueError):
                saved = default
            if not minimum <= saved <= maximum:
                saved = default
            spin.setValue(saved)
            spin.valueChanged.connect(
                lambda value, setting_key=key: self._save_tcp_verification_setting(setting_key, value)
            )
            self.tcp_verification_widgets[key] = spin
            verification_row.addWidget(QLabel(label))
            verification_row.addWidget(spin, 1)
        verification_panel.add_layout(verification_row)
        verification_note = QLabel(
            "Applied to the next painting run. These values control TCP pose verification only; "
            "they do not change MoveIt approach-planning constraints."
        )
        verification_note.setObjectName("Dim")
        verification_note.setWordWrap(True)
        verification_panel.add_widget(verification_note)
        self.tcp_verification_status = QLabel("SAVED AUTOMATICALLY")
        self.tcp_verification_status.setObjectName("Dim")
        verification_panel.add_widget(self.tcp_verification_status)
        outer.addWidget(verification_panel)

        actions = QHBoxLayout()

        self.save_parameters_button = QPushButton("SAVE CURRENT PARAMETERS")
        self.save_parameters_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
        )
        self.save_parameters_button.clicked.connect(self.save_current_parameters)
        actions.addWidget(self.save_parameters_button, 1)

        self.build_button = QPushButton("BUILD HARDWARE")
        self.build_button.setStyleSheet(
            f"color: {COLORS['orange']}; border: 1px solid {COLORS['orange']};"
        )
        self.build_button.clicked.connect(self.build_config)
        actions.addWidget(self.build_button, 1)
        outer.addLayout(actions)

        self.status = QLabel("STATUS: READY")
        self.status.setObjectName("Dim")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

        build_terminal_panel = HUDPanel("INTEGRATED BUILD TERMINAL")
        self.build_terminal_output = EmbeddedTerminal(self)
        self.build_terminal_output.setMinimumHeight(190)
        build_terminal_panel.add_widget(self.build_terminal_output)
        outer.addWidget(build_terminal_panel, 1)

        self._initial_pose_rpy_timer = QTimer(self)
        self._initial_pose_rpy_timer.setInterval(500)
        self._initial_pose_rpy_timer.timeout.connect(
            self._poll_megapose_initial_pose_rpy
        )
        self._initial_pose_rpy_timer.start()
        self._log("PARAMETERS PAGE READY. KP/KD monitoring and automatic ROS polling are disabled.")
        if self._initial_pose_rpy_cleanup_error:
            self._log(
                "Could not clear stale MegaPose initial-pose event: "
                f"{self._initial_pose_rpy_cleanup_error}"
            )

    def _poll_megapose_initial_pose_rpy(self):
        """Apply a newly checkpointed MegaPose initial orientation to Product Pose settings."""
        path = self.initial_pose_rpy_path
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rpy = {
                key: float(payload[key])
                for key in ("roll", "pitch", "yaw")
            }
            if not all(-360.0 <= value <= 360.0 for value in rpy.values()):
                raise ValueError("Initial RPY values are outside the supported range.")

            for key, value in rpy.items():
                widget = self.product_pose_widgets[key]
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
                self.calibration_settings.setValue(
                    f"pump_paint_sim/product_pose/{key}",
                    float(widget.value()),
                )
            self.calibration_settings.sync()
            if self.calibration_settings.status() != QSettings.Status.NoError:
                raise OSError("QSettings could not save the MegaPose initial RPY values.")

            path.unlink(missing_ok=True)
            self.product_pose_status.setText("INITIAL STANDARD RPY SAVED")
            self._log(
                "Pump Product Pose / RViz RPY updated from MegaPose initial pose: "
                f"roll={rpy['roll']:.2f}, pitch={rpy['pitch']:.2f}, "
                f"yaw={rpy['yaw']:.2f} deg."
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._log(f"Failed to apply MegaPose initial standard RPY: {exc}")
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        finally:
            for key in ("roll", "pitch", "yaw"):
                widget = self.product_pose_widgets.get(key)
                if widget is not None:
                    widget.blockSignals(False)

    def save_current_parameters(self):
        """Persist every editable value currently shown on the Parameters page."""
        try:
            self.calibration_settings.setValue(
                "zero_calibration/tolerance_degrees",
                float(self.zero_tolerance_spin.value()),
            )
            self.calibration_settings.setValue(
                "zero_calibration/duration_seconds",
                float(self.zero_duration_spin.value()),
            )

            for key, widget in self.product_pose_widgets.items():
                self.calibration_settings.setValue(
                    f"pump_paint_sim/product_pose/{key}",
                    float(widget.value()),
                )

            for key, widget in self.painting_scale_widgets.items():
                self.calibration_settings.setValue(
                    f"painting_motion/{key}_scale",
                    float(widget.value()),
                )

            self.calibration_settings.setValue(
                "conveyor/speed_mm_s",
                float(self.conveyor_speed_spin.value()),
            )
            self.calibration_settings.setValue(
                "conveyor/initial_product_x_m",
                float(self.initial_product_x_spin.value()),
            )

            self.calibration_settings.setValue(
                "motion/joint_acceleration_limit",
                int(self.joint_acceleration_combo.currentData()),
            )

            for key, widget in self.tcp_verification_widgets.items():
                self.calibration_settings.setValue(
                    f"tcp_verification/{key}", float(widget.value())
                )

            self.calibration_settings.sync()
            if self.calibration_settings.status() != QSettings.Status.NoError:
                raise OSError("QSettings could not write the parameter settings.")

            self.zero_tolerance_status.setText("SAVED")
            self.zero_duration_status.setText("SAVED")
            self.product_pose_status.setText("SAVED")
            self.conveyor_speed_status.setText("SAVED")
            self.painting_scale_status.setText("SAVED")
            self.painting_scale_status.setStyleSheet("")
            self.painting_scale_invalid_values.clear()
            self.joint_acceleration_status.setText("SAVED")
            self.joint_acceleration_invalid_value = False
            self.tcp_verification_status.setText("SAVED")
            self.status.setText("STATUS: ALL CURRENT PARAMETERS SAVED")
            self._log(
                "All current Parameters values saved: zero calibration, "
                "product pose, conveyor speed, and painting motion scales."
            )
            QMessageBox.information(
                self,
                "PARAMETERS SAVED",
                "All values currently displayed in the Parameters page "
                "have been saved successfully.",
            )
        except Exception as exc:
            self.status.setText("STATUS: PARAMETER SAVE FAILED")
            self._log(f"SAVE PARAMETERS ERROR: {exc}")
            QMessageBox.critical(self, "Save Parameters Failed", str(exc))

    def _save_zero_tolerance(self, value):
        self.calibration_settings.setValue(
            "zero_calibration/tolerance_degrees", float(value)
        )
        self.zero_tolerance_status.setText("SAVED AUTOMATICALLY")
        self._log(f"Zero-position tolerance saved: ±{value:.2f} degrees.")

    def _save_zero_duration(self, value):
        self.calibration_settings.setValue(
            "zero_calibration/duration_seconds", float(value)
        )
        self.zero_duration_status.setText("SAVED AUTOMATICALLY")
        self._log(f"Zero-correction duration saved: {value:.1f} seconds.")

    def _save_product_pose(self, key, value):
        self.calibration_settings.setValue(
            f"pump_paint_sim/product_pose/{key}", float(value)
        )
        self.product_pose_status.setText("SAVED AUTOMATICALLY")
        self._log(f"Pump product pose saved: {key}={value:.3f}")

    def _save_world_product_pose(self, key, value):
        self.calibration_settings.setValue(
            f"pump_paint_sim/world_product_pose/{key}", float(value)
        )
        self.calibration_settings.sync()
        self.world_product_pose_status.setText("SAVED AUTOMATICALLY")
        self._log(f"World product pose saved: {key}={value:.3f}")

    def _save_csv_start_position(self, robot_number, value):
        self.calibration_settings.setValue(
            f"conveyor/robot{robot_number}_csv_start_x_world_m", float(value)
        )
        self.calibration_settings.sync()
        self.csv_start_position_status.setText("SAVED AUTOMATICALLY")
        self._log(
            f"Robot {robot_number} World CSV start X saved: {value:.3f} m."
        )

    def _save_conveyor_speed(self, value):
        self.calibration_settings.setValue("conveyor/speed_mm_s", float(value))
        self.conveyor_speed_status.setText("SAVED AUTOMATICALLY")
        self._log(f"Conveyor speed saved: {value:.1f} mm/s.")

    def _save_initial_product_x(self, value):
        self.calibration_settings.setValue(
            "conveyor/initial_product_x_m", float(value)
        )
        self.calibration_settings.sync()
        self.conveyor_speed_status.setText("SAVED AUTOMATICALLY")

        pose_defaults = {
            "y": 0.005,
            "z": 1.2,
            "roll": -71.85,
            "pitch": -23.82,
            "yaw": 180.0,
        }
        try:
            pose = {
                key: float(
                    self.calibration_settings.value(
                        f"pump_paint_sim/world_product_pose/{key}", default
                    )
                )
                for key, default in pose_defaults.items()
            }
            position = [float(value), pose["y"], pose["z"]]
            rpy = [pose["roll"], pose["pitch"], pose["yaw"]]
            if not all(
                __import__("math").isfinite(component)
                for component in position + rpy
            ):
                raise ValueError("Product pose contains a non-finite value.")

            sequence = time.time_ns()
            payload = {
                "frame_id": "world",
                "position": position,
                "rpy": rpy,
                "sequence": sequence,
            }
            for snapshot_file in (
                Path("/tmp/openarmx_paint_visualization_snapshot.json"),
                Path("/tmp/openarmx_stl_visualization_snapshot.json"),
            ):
                temporary_file = snapshot_file.with_suffix(".json.tmp")
                temporary_file.write_text(
                    json.dumps(payload), encoding="utf-8"
                )
                temporary_file.replace(snapshot_file)

            self._log(
                f"INITIAL PRODUCT X UPDATED: World X={value:.3f} m. "
                "RViz product pose update published."
            )
        except (OSError, TypeError, ValueError) as error:
            self._log(f"RVIZ PRODUCT POSITION UPDATE FAILED: {error}")
            self.conveyor_speed_status.setText("RVIZ UPDATE FAILED")

    def _save_painting_motion_scale(self, key, value):
        self.calibration_settings.setValue(
            f"painting_motion/{key}_scale", float(value)
        )
        self.painting_scale_invalid_values.pop(key, None)
        if self.painting_scale_invalid_values:
            self.painting_scale_status.setText(
                "WARNING: " + ", ".join(
                    f"{name.upper()} SAVED VALUE {raw} IS INVALID"
                    for name, raw in self.painting_scale_invalid_values.items()
                )
            )
            self.painting_scale_status.setStyleSheet(
                f"color: {COLORS['yellow']}; font-weight: bold;"
            )
        else:
            self.painting_scale_status.setText("SAVED AUTOMATICALLY")
            self.painting_scale_status.setStyleSheet("")
        self._log(f"Painting {key} scale saved: {value:.2f}")

    def _save_joint_acceleration_limit(self, index):
        acceleration_limit = self.joint_acceleration_combo.itemData(index)
        if acceleration_limit is None:
            return
        self.calibration_settings.setValue(
            "motion/joint_acceleration_limit", int(acceleration_limit)
        )
        self.joint_acceleration_invalid_value = False
        self.joint_acceleration_status.setText("SAVED AUTOMATICALLY")
        self._log(
            "Joint acceleration limit saved for simulation and real robot: "
            f"{int(acceleration_limit)} rad/s^2."
        )

    def _save_tcp_verification_setting(self, key, value):
        self.calibration_settings.setValue(f"tcp_verification/{key}", float(value))
        self.tcp_verification_status.setText("SAVED AUTOMATICALLY")
        self._log(f"TCP verification setting saved: {key}={value:.1f}")

    def _log(self, message):
        self.build_terminal_output.append_output(f"[PARAMETERS] {message}\n")
        print(f"[PARAMETERS] {message}", flush=True)

    def _find_hardware_source(self):
        source_name = "v10_simple_hardware.cpp"
        # The workspace repositories live directly under openarmx_ws.
        # Keep the package's own internal "src" directory: it contains C++ sources.
        candidates = [
            self.WORKSPACE / "openarmx_ros2" / "openarmx_hardware" / "src" / source_name,
        ]
        for path in candidates:
            if path.is_file():
                return path
        search_root = self.WORKSPACE / "openarmx_ros2"
        if search_root.is_dir():
            matches = list(search_root.glob(f"**/{source_name}"))
            for path in matches:
                if path.is_file():
                    return path
        raise FileNotFoundError(
            f"Cannot locate {source_name} under {search_root}."
        )

    def _stop_reconfiguration_processes(self):
        """Request graceful shutdown; never force-kill robot or player processes."""
        stopped = []
        control = self.robot_control_page
        if control is None:
            return stopped

        for attr, label in (
            ("csv_process", "CSV SERVO PLAYER"),
            ("home_process", "BACK HOME LEFT ARM"),
            ("servo_process", "LEFT SERVO"),
            ("real_process", "REAL ROBOT"),
            ("sim_process", "SIMULATION"),
        ):
            process = getattr(control, attr, None)
            pgid = control._read_process_group(attr) or control._process_groups.get(attr)
            wrapper_pid = read_terminal_wrapper_pid(control._pid_files.get(attr))
            process_running = (
                process is not None
                and process.state() != QProcess.ProcessState.NotRunning
            )
            if not process_running and not pgid and not wrapper_pid:
                continue

            if pgid is not None and pgid > 1:
                control._signal_process_group(pgid, signal.SIGINT, label)
            elif wrapper_pid is not None:
                os.kill(wrapper_pid, signal.SIGTERM)

            if process_running and not process.waitForFinished(20000):
                raise RuntimeError(
                    f"{label} did not exit within 20 seconds. Build cancelled; "
                    "do not force-kill the process. Verify the robot is stopped."
                )
            deadline = time.monotonic() + 2.0
            while pgid and terminal_process_group_exists(pgid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if pgid and terminal_process_group_exists(pgid):
                raise RuntimeError(
                    f"{label} terminal closed but process group {pgid} is still alive. "
                    "Build cancelled; verify the robot is stopped."
                )
            stopped.append(label)

        device = self.device_page
        if device is not None:
            for label, manager in (
                ("MOTOR MANAGER", device.motor_manager_process),
                ("MOTOR CALIBRATION", device.motor_process),
            ):
                if manager is None or manager.state() == QProcess.ProcessState.NotRunning:
                    continue
                manager_pgid = int(manager.processId())
                if manager_pgid > 1:
                    try:
                        os.killpg(manager_pgid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                if not manager.waitForFinished(15000):
                    raise RuntimeError(
                        f"{label} did not close after SIGINT. Build cancelled; verify it manually."
                    )
                if manager_pgid > 1 and terminal_process_group_exists(manager_pgid):
                    raise RuntimeError(
                        f"{label} process group {manager_pgid} is still alive. Build cancelled."
                    )
                stopped.append(label)
        return stopped

    def _on_build_terminal_finished(self, terminal_exit_code, exit_status):
        self.build_button.setEnabled(True)
        command_exit_code = None
        if self.build_exit_file is not None:
            try:
                command_exit_code = int(
                    Path(self.build_exit_file).read_text(encoding="utf-8").strip()
                )
            except (OSError, ValueError):
                command_exit_code = None
        if command_exit_code is None:
            command_exit_code = (
                terminal_exit_code
                if exit_status == QProcess.ExitStatus.NormalExit else 130
            )

        if command_exit_code == 0:
            self.status.setText(
                "STATUS: BUILD SUCCESS — RESTART REAL ROBOT TO LOAD COMPILED DEFAULTS"
            )
            self._log("openarmx_hardware build completed successfully.")
            QMessageBox.information(
                self, "HARDWARE BUILD COMPLETE",
                "openarmx_hardware build completed successfully.\n\n"
                "The C++ source was compiled exactly as saved; the GUI did not modify hardware gain values.\\n"
                f"Source backup:\\n{self.build_source_backup}\\n\\n"
                "Restart the Real Robot from the Control Station when safe. "
                "KP/KD values can be inspected manually from a terminal with ros2 param get."
            )
        else:
            self.status.setText(
                f"STATUS: HARDWARE BUILD FAILED / CANCELLED — EXIT {command_exit_code}"
            )
            self._log(f"Hardware build terminal exited with code {command_exit_code}.")
            QMessageBox.critical(
                self, "Hardware Build Failed",
                f"colcon build did not complete successfully. Exit code: {command_exit_code}.\n\n"
                "The edited source and pre-build backup were preserved. Review the integrated build terminal."
            )
        self.build_process = None

    def _on_build_terminal_error(self, error):
        self.build_button.setEnabled(True)
        self.status.setText(f"STATUS: BUILD TERMINAL ERROR — {error}")
        self._log(f"Build terminal error: {error}")
        self.build_process = None

    def active_process_names(self):
        process = self.build_process
        wrapper_pid = read_terminal_wrapper_pid(self.build_pid_file)
        pgid = read_terminal_pid(self.build_pid_file)
        if (
            (process is not None and process.state() != QProcess.ProcessState.NotRunning)
            or wrapper_pid is not None
            or terminal_process_group_exists(pgid)
        ):
            return ["HARDWARE BUILD"]
        return []

    def shutdown_all(self):
        process = self.build_process
        if process is None:
            return
        if process.state() != QProcess.ProcessState.NotRunning:
            pgid = int(process.processId())
            if pgid > 1:
                try:
                    os.killpg(pgid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            if not process.waitForFinished(8000):
                if pgid > 1:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if not process.waitForFinished(2000):
                    if pgid > 1:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.waitForFinished(1000)
        self.build_process = None

    def open_hardware_source(self):
        """Open the actual V10 hardware C++ source in the desktop's default editor."""
        try:
            source_path = self._find_hardware_source()
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(source_path)))
            if not opened:
                raise RuntimeError(
                    "The desktop could not open the source file. "
                    "Check that a default text editor is installed."
                )
            self._log(f"Opened hardware source in the default editor: {source_path}")
            self.status.setText("STATUS: HARDWARE SOURCE OPENED — EDIT KP/KD DEFAULT ARRAYS, SAVE, THEN BUILD")
        except Exception as exc:
            self._log(f"OPEN SOURCE ERROR: {exc}")
            QMessageBox.critical(self, "Open Hardware Source Failed", str(exc))

    def build_config(self):
        """Build the manually edited hardware source without rewriting its KP/KD arrays."""
        source_path = None
        source_backup = None

        answer = QMessageBox.warning(
            self, "BUILD OPENARMX HARDWARE",
            "This operation will:\n"
            "1. Locate the current v10_simple_hardware.cpp source file.\n"
            "2. Create a timestamped backup of that source file.\n"
            "3. Gracefully stop Simulation, CSV Servo Player, Back Home, Left Servo, Real Robot, Motor Manager and Motor Calibration if running.\n"
            "4. Build the existing openarmx_hardware source with colcon.\n\n"
            "IMPORTANT: The GUI will NOT edit or overwrite any KP/KD values in the C++ file.\n"
            "First use OPEN HARDWARE SOURCE, edit kp_values_ / kd_values_ manually, save the file, then build.\n\n"
            "The robot must be stationary. Keep the physical E-stop accessible.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            source_path = self._find_hardware_source()
            original_source = source_path.read_text(encoding="utf-8")
            if "kp_values_" not in original_source or "kd_values_" not in original_source:
                raise RuntimeError(
                    "The selected source does not contain both kp_values_ and kd_values_. "
                    "No build was started."
                )

            source_backup = source_path.with_name(
                source_path.name + ".backup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            shutil.copy2(source_path, source_backup)
            self._log(f"Hardware source: {source_path}")
            self._log(f"Pre-build source backup: {source_backup}")

            stopped = self._stop_reconfiguration_processes()
            if stopped:
                self._log("Gracefully stopped: " + ", ".join(stopped))

            command = (
                "source /opt/ros/humble/setup.bash && "
                "colcon build --symlink-install --packages-select openarmx_hardware "
                "--cmake-args -DPython3_EXECUTABLE=/usr/bin/python3"
            )
            self.build_source_backup = source_backup
            self.build_process = start_embedded_command(
                self, command, self.WORKSPACE,
                self.build_terminal_output, "HARDWARE BUILD"
            )
            self.build_process.finished.connect(self._on_build_terminal_finished)
            self.build_process.errorOccurred.connect(self._on_build_terminal_error)
            self.build_process.start("setsid", ["bash", "-lc", command])
            self.build_button.setEnabled(False)
            self.status.setText("STATUS: COLCON BUILD RUNNING — SEE INTEGRATED BUILD TERMINAL")
            self._log("Colcon build started in the integrated terminal.")
            return
        except Exception as exc:
            self.status.setText("STATUS: HARDWARE BUILD FAILED — CHECK LOG")
            self._log(f"BUILD ERROR: {exc}")
            QMessageBox.critical(self, "Hardware Build Failed", str(exc))





# ============================================================
