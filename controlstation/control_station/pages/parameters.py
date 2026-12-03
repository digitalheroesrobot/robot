"""Robot parameter inspection and hardware build page."""

from PySide6.QtCore import QSettings, Qt

from ..common import (
    json,
    os,
    time,
    signal,
    shutil,
    subprocess,
    datetime,
    Path,
    QTimer,
    QProcess,
    QUrl,
    QDesktopServices,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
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
    PARAM_DIR = Path.home() / ".config" / "openarmx_control_station" / "kp_kd"

    # Defaults must match v10_simple_hardware.cpp, arm joints J1-J7 only.
    DEFAULTS = {
        "left": {
            "kp": [1000.0, 1000.0, 1000.0, 1000.0, 200.0, 200.0, 100.0],
            "kd": [30.0, 30.0, 30.0, 30.0, 5.0, 5.0, 5.0],
        },
    }

    NODE_NAMES = {
        "left": "/openarmx_left_hardware_params",
    }

    def __init__(self, robot_control_page=None, device_page=None):
        super().__init__()
        self.robot_control_page = robot_control_page
        self.device_page = device_page
        self.widgets = {"left": {"kp": [], "kd": []}}
        self.build_process = None
        self.build_pid_file = None
        self.build_exit_file = None
        self.build_source_backup = None
        self.PARAM_DIR.mkdir(parents=True, exist_ok=True)
        self.calibration_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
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

        heading = QLabel("REAL ROBOT  /  MIT CONTROL GAINS")
        heading.setObjectName("Section")
        outer.addWidget(heading)

        note = QLabel(
            "LEFT ARM J1–J7 ONLY. Live values are read from the running hardware ROS "
            "parameters. In MIT mode, v10_simple_hardware.cpp copies these same values "
            "into every CAN motion command. CSP mode does not use these gains. "
            "The motor firmware does not provide a separate KP/KD readback here. "
            "Gripper J8 is excluded."
        )
        note.setObjectName("Dim")
        note.setWordWrap(True)
        outer.addWidget(note)

        mode_note = QLabel(
            "LIVE ROS HARDWARE READBACK  |  LEFT ARM J1–J7 ONLY  |  MIT CAN COMMAND SOURCE"
        )
        mode_note.setStyleSheet(f"color: {COLORS['yellow']}; font-weight: bold;")
        outer.addWidget(mode_note)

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

        product_pose_panel = HUDPanel("PUMP PRODUCT POSE  /  RVIZ")
        self.product_pose_widgets = {}
        product_pose_defaults = {
            "x": (0.12, -5.0, 5.0, 0.001, " m"),
            "y": (0.725, -5.0, 5.0, 0.001, " m"),
            "z": (0.44, -5.0, 5.0, 0.001, " m"),
            "roll": (118.83, -360.0, 360.0, 0.1, " °"),
            "pitch": (16.25, -360.0, 360.0, 0.1, " °"),
            "yaw": (-93.64, -360.0, 360.0, 0.1, " °"),
        }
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
            "Position is in meters in openarmx_body_link0. "
            "Orientation uses roll / pitch / yaw in degrees. "
            "Applied the next time a CSV path is visualized."
        )
        product_pose_note.setObjectName("Dim")
        product_pose_note.setWordWrap(True)
        product_pose_panel.add_widget(product_pose_note)
        outer.addWidget(product_pose_panel)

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

        tables = QHBoxLayout()
        tables.setSpacing(14)
        for arm, title in (("left", "LEFT ARM"),):
            panel = HUDPanel(f"{title} J1–J7  /  KP · KD")
            header = QGridLayout()
            header.setHorizontalSpacing(12)
            header.setVerticalSpacing(9)
            header.setColumnMinimumWidth(0, 48)
            header.setColumnStretch(1, 1)
            header.setColumnStretch(2, 1)
            for col, label in enumerate(("JOINT", "KP", "KD")):
                item = QLabel(label)
                item.setStyleSheet(f"color: {COLORS['cyan']}; font-weight: bold;")
                header.addWidget(item, 0, col)
            for joint in range(7):
                row = joint + 1
                name = QLabel(f"J{joint + 1}")
                name.setObjectName("Dim")
                kp = QDoubleSpinBox()
                kp.setDecimals(3)
                kp.setRange(0.0, 100000.0)
                kp.setSingleStep(10.0 if joint < 4 else 1.0)
                kp.setKeyboardTracking(False)
                kp.setMinimumWidth(132)
                kp.setReadOnly(True)
                kp.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                kp.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                kp.setStyleSheet("QDoubleSpinBox { padding: 7px 10px; color: #DCE8EF; background: #101820; border: 1px solid #304452; border-radius: 5px; }")
                kp.setValue(0.0)  # Zero means no live hardware readback yet.
                kd = QDoubleSpinBox()
                kd.setDecimals(3)
                kd.setRange(0.0, 10000.0)
                kd.setSingleStep(1.0 if joint < 4 else 0.1)
                kd.setKeyboardTracking(False)
                kd.setMinimumWidth(132)
                kd.setReadOnly(True)
                kd.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                kd.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                kd.setStyleSheet("QDoubleSpinBox { padding: 7px 10px; color: #DCE8EF; background: #101820; border: 1px solid #304452; border-radius: 5px; }")
                kd.setValue(0.0)  # Zero means no live hardware readback yet.
                header.addWidget(name, row, 0)
                header.addWidget(kp, row, 1)
                header.addWidget(kd, row, 2)
                self.widgets[arm]["kp"].append(kp)
                self.widgets[arm]["kd"].append(kd)
            panel.add_layout(header)
            tables.addWidget(panel, 1)
        outer.addLayout(tables)

        actions = QHBoxLayout()
        self.load_runtime_button = QPushButton("READ RUNTIME KP/KD")
        self.load_runtime_button.clicked.connect(self.load_runtime)
        self.build_button = QPushButton("BUILD HARDWARE")
        self.build_button.setStyleSheet(
            f"color: {COLORS['orange']}; border: 1px solid {COLORS['orange']};"
        )
        self.build_button.clicked.connect(self.build_config)
        self.restart_verify_button = QPushButton("RESTART REAL ROBOT + VERIFY")
        self.restart_verify_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
        )
        self.restart_verify_button.clicked.connect(self.restart_real_robot_and_verify)
        self.restart_verify_button.setEnabled(False)
        actions.addWidget(self.load_runtime_button, 1)
        actions.addWidget(self.build_button, 1)
        actions.addWidget(self.restart_verify_button, 1)
        outer.addLayout(actions)

        self.status = QLabel("STATUS: WAITING FOR LEFT HARDWARE ROS NODE — LIVE KP/KD NOT YET READ")
        self.status.setObjectName("Dim")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

        # Keep the display synchronized with the running hardware parameters.
        # These are the exact software values copied into MIT CAN command fields.
        self.runtime_refresh_timer = QTimer(self)
        self.runtime_refresh_timer.setInterval(3000)
        self.runtime_refresh_timer.timeout.connect(self._poll_runtime_display)
        QTimer.singleShot(1200, self._poll_runtime_display)
        self.runtime_refresh_timer.start()

        build_terminal_panel = HUDPanel("INTEGRATED BUILD TERMINAL")
        self.build_terminal_output = EmbeddedTerminal(self)
        self.build_terminal_output.setMinimumHeight(190)
        build_terminal_panel.add_widget(self.build_terminal_output)
        outer.addWidget(build_terminal_panel, 1)

        self._log("PARAMETERS PAGE READY. KP/KD fields remain zero until live hardware ROS values are read.")
        self._log("KP/KD values are display-only. Runtime readback confirms ROS parameter values, not a separate motor-firmware gain feedback.")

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

    def _log(self, message):
        self.build_terminal_output.append_output(f"[PARAMETERS] {message}\n")
        print(f"[PARAMETERS] {message}", flush=True)

    def _values(self):
        return {
            "left": {
                "kp": [w.value() for w in self.widgets["left"]["kp"]],
                "kd": [w.value() for w in self.widgets["left"]["kd"]],
            }
        }

    def _set_values(self, values):
        for kind in ("kp", "kd"):
            items = values["left"][kind]
            if len(items) != 7:
                raise ValueError(f"LEFT {kind.upper()} must contain exactly 7 values.")
            for widget, value in zip(self.widgets["left"][kind], items):
                number = float(value)
                if not (number > 0.0 and number < float("inf")):
                    raise ValueError(f"Invalid LEFT {kind.upper()} value: {value}")
                widget.setValue(number)

    def _backup_path(self, timestamp):
        return self.PARAM_DIR / f"kp_kd_{timestamp}.json"

    def _write_backup(self, values, label="manual"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self._backup_path(timestamp)
        payload = {
            "schema": 1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "label": label,
            "scope": "real_robot_mit_arm_joints_1_to_7",
            "values": values,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.refresh_backups()
        self._log(f"Backup created: {path.name}")
        return path

    def refresh_backups(self):
        # KP/KD backup controls were removed; keep this legacy helper harmless.
        if not hasattr(self, "backup_combo"):
            return
        current = self.backup_combo.currentData()
        self.backup_combo.clear()
        files = sorted(self.PARAM_DIR.glob("kp_kd_*.json"), reverse=True)
        for path in files:
            self.backup_combo.addItem(path.name, str(path))
        if current:
            index = self.backup_combo.findData(current)
            if index >= 0:
                self.backup_combo.setCurrentIndex(index)

    def save_config_backup(self):
        try:
            path = self._write_backup(self._values(), "manual_save")
            self.status.setText(f"STATUS: CONFIGURATION BACKED UP — {path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Backup Failed", str(exc))

    def restore_selected_backup(self):
        path_text = self.backup_combo.currentData()
        if not path_text:
            QMessageBox.information(self, "No Backup", "There is no saved KP/KD backup to restore.")
            return
        path = Path(path_text)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            values = payload["values"]
            self._set_values(values)
            self._log(f"Loaded backup into editor: {path.name}")
            answer = QMessageBox.question(
                self, "RESTORE KP/KD CONFIGURATION",
                "The selected backup is loaded into the editor. Apply these values to the running "
                "REAL ROBOT now?\n\nThis sends dynamic ROS parameters and requires MIT mode.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.apply_runtime()
            else:
                self.status.setText(f"STATUS: BACKUP LOADED INTO EDITOR — {path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Restore Failed", str(exc))

    def _ros_env(self):
        # The CLI must join the same ROS graph as the running robot processes.
        # In particular, preserve ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY.
        return os.environ.copy()

    def _run_ros(self, args, timeout=8):
        result = subprocess.run(
            ["bash", "-lc", "source /opt/ros/humble/setup.bash >/dev/null 2>&1 && " +
             " ".join(subprocess.list2cmdline([str(x)]) for x in args)],
            cwd=str(self.WORKSPACE),
            env=self._ros_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout or "ROS command failed").strip())
        return result.stdout.strip()

    def _discover_runtime_nodes(self):
        output = self._run_ros(["ros2", "node", "list"], timeout=15)
        nodes = sorted({line.strip() for line in output.splitlines() if line.strip()})
        discovered = {}
        arm = "left"
        candidates = [
            node for node in nodes
            if "hardware_params" in node.lower()
            and "openarmx" in node.lower()
            and "left" in node.lower()
        ]
        if len(candidates) == 1:
            discovered[arm] = candidates[0]
        elif len(candidates) > 1:
            raise RuntimeError(
                "LEFT hardware parameter node is ambiguous: " + ", ".join(candidates)
            )
        else:
            raise RuntimeError(
                "LEFT hardware parameter node not found. "
                f"ROS nodes currently visible: {', '.join(nodes) if nodes else '(none)'}"
            )
        return discovered

    def _poll_runtime_display(self):
        """Silently refresh the live left-arm KP/KD display from ROS."""
        try:
            runtime_nodes = self._discover_runtime_nodes()
            node_name = runtime_nodes["left"]
            loaded = {"left": {"kp": [], "kd": []}}
            for kind in ("kp", "kd"):
                for joint in range(1, 8):
                    output = self._run_ros(
                        ["ros2", "param", "get", node_name, f"{kind}_joint{joint}"],
                        timeout=5,
                    )
                    loaded["left"][kind].append(float(output.rsplit(":", 1)[-1].strip()))
            self._set_values(loaded)
            message = (
                "LIVE: LEFT J1–J7 KP/KD FROM RUNNING HARDWARE NODE — "
                "MIT CAN COMMAND SOURCE VALUES — " + node_name
            )
            if self.status.text() != message:
                self.status.setText(message)
                self._log("Live KP/KD display synchronized from the running LEFT hardware node.")
        except Exception as exc:
            message = "WAITING: LEFT HARDWARE ROS NODE NOT VISIBLE — KP/KD DISPLAY IS NOT LIVE"
            if self.status.text() != message:
                self.status.setText(message)
                self._log(f"Live KP/KD refresh unavailable: {exc}")

    def load_runtime(self):
        try:
            # Discover fully-qualified names first so ROS namespaces are supported.
            runtime_nodes = self._discover_runtime_nodes()
            loaded = {"left": {"kp": [], "kd": []}}
            node_name = runtime_nodes["left"]
            for kind in ("kp", "kd"):
                for joint in range(1, 8):
                    name = f"{kind}_joint{joint}"
                    output = self._run_ros([
                        "ros2", "param", "get", node_name, name
                    ], timeout=10)
                    value_text = output.rsplit(":", 1)[-1].strip()
                    loaded["left"][kind].append(float(value_text))
            self._set_values(loaded)
            self.status.setText(
                "STATUS: LEFT ARM J1–J7 RUNTIME KP/KD READ FROM ROS — "
                f"{node_name}"
            )
            self._log(
                "Left arm runtime KP/KD readback successful: 14 values "
                "(KP J1-J7 and KD J1-J7). Node: " + node_name
            )
        except Exception as exc:
            self.status.setText("STATUS: RUNTIME KP/KD READ FAILED — SEE DIAGNOSTIC")
            self._log(f"Runtime KP/KD read error: {exc}")
            QMessageBox.warning(
                self, "Runtime KP/KD Read Failed",
                f"{exc}\n\nStart the REAL ROBOT process and verify that it uses "
                "the same ROS_DOMAIN_ID as this Control Station."
            )

    def apply_runtime(self):
        values = self._values()
        try:
            arm = "left"
            for kind in ("kp", "kd"):
                for joint, value in enumerate(values[arm][kind], start=1):
                    self._run_ros([
                        "ros2", "param", "set", self.NODE_NAMES[arm],
                        f"{kind}_joint{joint}", f"{value:.6f}"
                    ])
            # Verify only the seven left-arm joints after applying.
            for kind in ("kp", "kd"):
                for joint, expected in enumerate(values[arm][kind], start=1):
                    actual = float(self._run_ros([
                        "ros2", "param", "get", self.NODE_NAMES[arm],
                        f"{kind}_joint{joint}"
                    ]).split(":")[-1].strip())
                    if abs(actual - expected) > 1e-5:
                        raise RuntimeError(
                            f"Readback mismatch: LEFT {kind.upper()} J{joint}: "
                            f"expected {expected}, got {actual}"
                        )
            self.status.setText(
                "STATUS: LEFT ARM APPLIED + VERIFIED — 14 ROS PARAMETERS READ BACK (MIT MODE REQUIRED)"
            )
            self._log("Left arm KP/KD: all 14 runtime ROS parameters were set and read back successfully.")
            QMessageBox.information(
                self, "KP/KD UPDATED",
                "All 14 left-arm KP/KD ROS parameters were applied and verified by ROS parameter readback.\n\n"
                "This confirms the ROS parameter values and callback update path; it is not a "
                "separate readback from the motor firmware. Confirm the hardware is operating in MIT mode."
            )
        except Exception as exc:
            self.status.setText("STATUS: APPLY / VERIFICATION FAILED")
            self._log(f"Apply error: {exc}")
            QMessageBox.critical(self, "KP/KD Apply Failed", str(exc))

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
            self.restart_verify_button.setEnabled(True)
            self._log("openarmx_hardware build completed successfully.")
            QMessageBox.information(
                self, "HARDWARE BUILD COMPLETE",
                "openarmx_hardware build completed successfully.\n\n"
                "The C++ source was compiled exactly as saved; the GUI did not modify KP/KD arrays.\n"
                f"Source backup:\n{self.build_source_backup}\n\n"
                "The new compiled defaults take effect after the Real Robot hardware process is restarted. "
                "Use RESTART REAL ROBOT + VERIFY, then READ RUNTIME KP/KD. "
                "Runtime readback verifies ROS parameter values, not motor-firmware feedback."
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

    def restart_real_robot_and_verify(self):
        control = self.robot_control_page
        if control is None:
            QMessageBox.warning(self, "Robot Control Unavailable", "ROBOT CONTROL page is not connected.")
            return
        process = control.real_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Real Robot Already Running",
                "The Real Robot process is already running. Use READ RUNTIME KP/KD to verify it."
            )
            self.load_runtime()
            return

        # start_real_robot() includes its own explicit physical-motion confirmation.
        control.start_real_robot()
        process = control.real_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            self.status.setText("STATUS: REAL ROBOT RESTARTING — RUNTIME VERIFY SCHEDULED")
            self._log("Real Robot launch requested. Waiting 25 seconds before ROS parameter readback.")
            QTimer.singleShot(25000, self.load_runtime)
        else:
            self._log("Real Robot restart was cancelled or could not be started.")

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
