"""Dedicated painting workflow page for profile, CSV, MoveIt and paint execution."""

from ..common import (
    COLORS,
    QApplication,
    csv,
    EmbeddedTerminal,
    HUDPanel,
    json,
    math,
    os,
    Path,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProcess,
    QPushButton,
    Qt,
    QTimer,
    QVBoxLayout,
    shlex,
    signal,
    start_embedded_command,
    stop_terminal_process_group,
    sys,
    terminal_process_group_exists,
    time,
)
from ..i18n import translate


class PaintingWorkPage(QFrame):
    """Three-column workspace with isolated process groups for each job."""

    MOVEIT_DIR = (
        Path.home() / "openarmx_ws" / "src" / "openarmx_ros2"
        / "openarmx_bimanual_moveit_config"
    )
    PAINT_DIR = Path.home() / "openarmx_ws" / "src" / "openarmx-control" / "scripts"
    PAINT_SCRIPT = PAINT_DIR / "openarmx_csv_tcp_path.py"
    DEFAULT_PROFILE = (
        Path.home() / "openarmx_ws" / "src" / "openarmx-painting-robot"
        / "config" / "sprayer_profiles.json"
    )

    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")

        self.profile_path = None
        self.profile_name = None
        self.profile_model = ""
        self.profile_technology = ""
        self.profile_nozzle = None
        self.profile_standoff = None
        self.csv_path = None
        self.csv_waypoints = 0
        self.csv_groups = 0

        self.environment_process = None
        self.painting_process = None
        self._environment_mode = None
        self._process_groups = {}
        self._registration_attempts = {}
        self._stopping = set()
        self._closing = False

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self._build_left_sidebar(root)
        self._build_center_workspace(root)
        self._build_right_sidebar(root)

        self._refresh_controls()
        self._log("PAINTING WORK PAGE READY")

    def _build_left_sidebar(self, root):
        panel = HUDPanel("WORKFLOW CONTROL")
        panel.setFixedWidth(238)

        self.profile_button = QPushButton("OPEN PROFILE")
        self.profile_button.setMinimumHeight(42)
        self.profile_button.clicked.connect(self.open_profile)
        panel.add_widget(self.profile_button)

        self.profile_status = QLabel("NO PROFILE LOADED")
        self.profile_status.setObjectName("Dim")
        self.profile_status.setWordWrap(True)
        panel.add_widget(self.profile_status)

        self.csv_button = QPushButton("LOAD CSV PATH")
        self.csv_button.setMinimumHeight(42)
        self.csv_button.clicked.connect(self.open_csv)
        panel.add_widget(self.csv_button)

        self.csv_status = QLabel("NO CSV LOADED")
        self.csv_status.setObjectName("Dim")
        self.csv_status.setWordWrap(True)
        panel.add_widget(self.csv_status)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setStyleSheet("color: #20303D;")
        panel.add_widget(separator)

        self.sim_button = QPushButton("START SIMULATION")
        self.sim_button.setMinimumHeight(54)
        self.sim_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.sim_button.clicked.connect(self.toggle_simulation)
        panel.add_widget(self.sim_button)

        self.real_button = QPushButton("START REAL ROBOT")
        self.real_button.setMinimumHeight(54)
        self.real_button.setStyleSheet(
            f"color: {COLORS['orange']}; border: 1px solid {COLORS['orange']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.real_button.clicked.connect(self.toggle_real_robot)
        panel.add_widget(self.real_button)

        panel.layout.addStretch(1)
        self.environment_status = QLabel("STATUS: STANDBY")
        self.environment_status.setObjectName("Dim")
        self.environment_status.setWordWrap(True)
        panel.add_widget(self.environment_status)

        root.addWidget(panel)

    def _build_center_workspace(self, root):
        center = QVBoxLayout()
        center.setSpacing(10)

        self.view3d_panel = HUDPanel("3D PATH VIEW")
        self.view3d_placeholder = QLabel(
            "3D VIEWPORT IS RESERVED FOR THE TRAJECTORY PREVIEW."
        )
        self.view3d_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view3d_placeholder.setWordWrap(True)
        self.view3d_placeholder.setMinimumHeight(230)
        self.view3d_placeholder.setStyleSheet(
            "background:#070B10; color:#59616A; border:1px dashed #20303D;"
        )
        self.view3d_panel.add_widget(self.view3d_placeholder)
        center.addWidget(self.view3d_panel, 3)

        self.camera_panel = HUDPanel("CAMERA VIEW")
        self.camera_placeholder = QLabel("CAMERA FEED WILL APPEAR HERE.")
        self.camera_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_placeholder.setMinimumHeight(115)
        self.camera_placeholder.setStyleSheet(
            "background:#070B10; color:#59616A; border:1px dashed #20303D;"
        )
        self.camera_panel.add_widget(self.camera_placeholder)
        center.addWidget(self.camera_panel, 2)

        terminal_panel = HUDPanel("PROCESS OUTPUT")
        self.terminal = EmbeddedTerminal(self)
        self.terminal.setMinimumHeight(105)
        self.terminal.setMaximumHeight(145)
        terminal_panel.add_widget(self.terminal)
        center.addWidget(terminal_panel, 1)

        root.addLayout(center, 1)

    def _build_right_sidebar(self, root):
        panel = HUDPanel("PAINT CONTROL")
        panel.setFixedWidth(238)

        self.painting_status = QLabel("PAINTING READY")
        self.painting_status.setObjectName("Dim")
        self.painting_status.setWordWrap(True)
        panel.add_widget(self.painting_status)

        panel.layout.addStretch(1)

        self.paint_button = QPushButton("START PAINTING")
        self.paint_button.setMinimumHeight(62)
        self.paint_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
            "font-size: 13px; font-weight: bold;"
        )
        self.paint_button.clicked.connect(self.toggle_painting)
        panel.add_widget(self.paint_button)

        root.addWidget(panel)

    def _log(self, message):
        self.terminal.append_output(str(message) + "\n")
        print("[PAINTING WORK] " + str(message), flush=True)

    def open_profile(self):
        start_dir = (
            self.profile_path.parent if self.profile_path
            else self.DEFAULT_PROFILE.parent
        )
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "OPEN PROFILE",
            str(start_dir),
            "Sprayer profiles (*.json);;JSON files (*.json);;All files (*)",
        )
        if not filename:
            return

        path = Path(filename).expanduser().resolve()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(translate("Profile root must be a JSON object."))
            profiles = data.get("profiles")
            active_name = data.get("active_profile")
            if not isinstance(profiles, list) or not active_name:
                raise ValueError(translate(
                    "Profile must contain an active profile and a profiles list."
                ))
            active = next(
                (item for item in profiles
                 if isinstance(item, dict) and item.get("name") == active_name),
                None,
            )
            if active is None:
                raise ValueError(translate(
                    "Selected profile was not found in the profile list."
                ))
            self.profile_path = path
            self.profile_name = str(active_name)
            self.profile_model = str(active.get("model", "")).strip()
            self.profile_technology = str(active.get("technology", "")).strip()
            self.profile_nozzle = active.get("nozzle_orifice_mm")
            self.profile_standoff = active.get("standoff_mm")
            self._update_profile_status()
            self._log(
                f"{translate('PROFILE LOADED')}: {self.profile_name} ({path})"
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(
                self,
                "Profile file invalid",
                f"{translate('Could not load profile:')} {exc}",
            )

    @staticmethod
    def _validate_csv(path):
        required = ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")
        groups = {}
        total = 0

        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("CSV file has no header.")
            missing = [name for name in required if name not in reader.fieldnames]
            if missing:
                raise ValueError(
                    translate("Missing CSV columns:") + " " + ", ".join(missing)
                )

            for row_number, row in enumerate(reader, start=2):
                group_id = (row.get("group_id") or "").strip()
                if not group_id:
                    raise ValueError(
                        f"{translate('CSV ROW')} {row_number} "
                        f"{translate('EMPTY GROUP ID')}."
                    )

                values = {}
                for name in required[:-1]:
                    raw = (row.get(name) or "").strip()
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"{translate('CSV ROW')} {row_number} "
                            f"{translate('INVALID NUMBER IN COLUMN')} {name}."
                        )
                    if not math.isfinite(value):
                        raise ValueError(
                            f"{translate('CSV ROW')} {row_number} "
                            f"{translate('NON-FINITE NUMBER IN COLUMN')} {name}."
                        )
                    values[name] = value

                q_norm = math.sqrt(sum(values[key] ** 2 for key in ("qx", "qy", "qz", "qw")))
                if not math.isfinite(q_norm) or q_norm < 1e-12:
                    raise ValueError(
                        f"{translate('CSV ROW')} {row_number} "
                        f"{translate('INVALID QUATERNION')}."
                    )

                point = (values["x"], values["y"], values["z"])
                previous = groups.setdefault(group_id, [])
                if previous:
                    dx = point[0] - previous[-1][0]
                    dy = point[1] - previous[-1][1]
                    dz = point[2] - previous[-1][2]
                    if math.sqrt(dx * dx + dy * dy + dz * dz) > 0.50:
                        raise ValueError(
                            translate("CSV group has a waypoint jump greater than 0.50 m.")
                        )
                previous.append(point)
                total += 1

        if total == 0:
            raise ValueError(translate("CSV contains no waypoints."))
        if any(len(points) < 2 for points in groups.values()):
            raise ValueError(translate("Each group needs at least 2 waypoints."))
        return total, len(groups)

    def open_csv(self):
        start_dir = self.csv_path.parent if self.csv_path else self.PAINT_DIR
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "LOAD CSV PATH",
            str(start_dir),
            "CSV files (*.csv);;All files (*)",
        )
        if not filename:
            return

        path = Path(filename).expanduser().resolve()
        try:
            total, group_count = self._validate_csv(path)
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(
                self,
                "CSV FILE INVALID",
                f"{translate('Could not load CSV:')} {exc}",
            )
            return

        self.csv_path = path
        self.csv_waypoints = total
        self.csv_groups = group_count
        self._update_csv_status()
        self._log(
            f"{translate('CSV LOADED')}: {path} "
            f"({total} {translate('WAYPOINTS')}, {group_count} {translate('GROUPS')})"
        )
        self._refresh_controls()

    def _update_profile_status(self):
        if self.profile_path is None or self.profile_name is None:
            self.profile_status.setText(translate("NO PROFILE LOADED"))
            return

        details = " · ".join(
            value for value in (self.profile_model, self.profile_technology) if value
        )
        measurements = []
        if self.profile_nozzle is not None:
            measurements.append(
                f"{translate('NOZZLE')}: {self.profile_nozzle} mm"
            )
        if self.profile_standoff is not None:
            measurements.append(
                f"{translate('STANDOFF')}: {self.profile_standoff} mm"
            )
        self.profile_status.setText(
            f"{translate('ACTIVE PROFILE')}: {self.profile_name}\n"
            f"{details}\n{' · '.join(measurements)}\n{self.profile_path.name}"
        )

    def _update_csv_status(self):
        if self.csv_path is None:
            self.csv_status.setText(translate("NO CSV LOADED"))
            return
        self.csv_status.setText(
            f"{self.csv_path.name}\n{self.csv_waypoints} "
            f"{translate('WAYPOINTS')} / {self.csv_groups} {translate('GROUPS')}"
        )

    def retranslate(self):
        self._update_profile_status()
        self._update_csv_status()
        self._refresh_controls()

    def toggle_simulation(self):
        if self._environment_mode == "simulation":
            self._stop_environment()
        elif self._environment_mode is None:
            self._start_environment("simulation")

    def toggle_real_robot(self):
        if self._environment_mode == "real":
            self._stop_environment()
        elif self._environment_mode is None:
            self._start_environment("real")

    def _start_environment(self, mode):
        if self._process_active("environment_process") or "environment_process" in self._stopping:
            return
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            QMessageBox.warning(
                self, "PAINTING IS RUNNING",
                "Stop painting before changing the robot environment.",
            )
            return

        if not self.MOVEIT_DIR.is_dir():
            QMessageBox.critical(
                self, "Launch Directory Not Found",
                f"{translate('Cannot find directory:')} {self.MOVEIT_DIR}",
            )
            return

        script_name = (
            "run_bimanual_moveit_sim.sh"
            if mode == "simulation"
            else "run_bimanual_moveit_with_can2.0.sh"
        )
        script_path = self.MOVEIT_DIR / script_name
        if not script_path.is_file():
            QMessageBox.critical(
                self, "Launch Script Not Found",
                f"{translate('Cannot find launch script:')} {script_path}",
            )
            return

        if mode == "real":
            answer = QMessageBox.warning(
                self,
                "REAL ROBOT START",
                "Start the real robot MoveIt environment? Confirm the robot workspace is clear.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.MOVEIT_DIR))} && "
            "unset GTK_PATH && "
            f"exec bash {shlex.quote(str(script_path))}"
        )
        self._environment_mode = mode
        self.environment_status.setText("STATUS: OPENING TERMINAL...")
        self._launch_managed_process(
            "environment_process",
            command,
            self.MOVEIT_DIR,
            "SIMULATION" if mode == "simulation" else "REAL ROBOT",
        )
        self._refresh_controls()

    def _stop_environment(self):
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            QMessageBox.warning(
                self, "PAINTING IS RUNNING",
                "Stop painting before stopping the robot environment.",
            )
            return
        self._request_stop("environment_process")

    def toggle_painting(self):
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            self._request_stop("painting_process")
            return
        if "painting_process" in self._stopping:
            return
        if self.csv_path is None or not self.csv_path.is_file():
            QMessageBox.warning(
                self, "CSV PATH REQUIRED",
                "Load a CSV trajectory before starting painting.",
            )
            return
        if not self._process_active("environment_process"):
            QMessageBox.warning(
                self, "ROBOT ENVIRONMENT REQUIRED",
                "Start the simulation or real robot environment first.",
            )
            return
        if not self.PAINT_SCRIPT.is_file():
            QMessageBox.critical(
                self, "PAINT PROGRAM NOT FOUND",
                f"{translate('Cannot find program:')} {self.PAINT_SCRIPT}",
            )
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            "unset GTK_PATH && "
            "exec python3 openarmx_csv_tcp_path.py "
            f"--csv {shlex.quote(str(self.csv_path))}"
        )
        self.painting_status.setText("STATUS: OPENING TERMINAL...")
        self._launch_managed_process(
            "painting_process", command, self.PAINT_DIR, "PAINTING"
        )
        self._refresh_controls()

    def _launch_managed_process(self, attribute, command, working_directory, title):
        self._process_groups.pop(attribute, None)
        self._registration_attempts.pop(attribute, None)

        process = start_embedded_command(
            self, command, working_directory, self.terminal, title
        )
        process.started.connect(
            lambda attr=attribute: self._record_process_group(attr, 0)
        )
        process.finished.connect(
            lambda code, status, attr=attribute:
                self._process_finished(attr, code, status)
        )
        process.errorOccurred.connect(
            lambda error, attr=attribute: self._process_error(attr, error)
        )
        setattr(self, attribute, process)

        bootstrap = (
            "import os, sys; "
            "os.setpgid(0, 0); "
            "os.execvpe('bash', ['bash', '-lc', sys.argv[1]], os.environ)"
        )
        process.start(sys.executable, ["-c", bootstrap, command])

    def _process_active(self, attribute):
        process = getattr(self, attribute, None)
        return process is not None and process.state() != QProcess.ProcessState.NotRunning

    def _record_process_group(self, attribute, attempt):
        process = getattr(self, attribute, None)
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            return
        pid = int(process.processId())
        try:
            pgid = os.getpgid(pid)
        except (ProcessLookupError, PermissionError, OSError):
            pgid = None

        if pgid == pid and pid > 1:
            self._process_groups[attribute] = pgid
            self._registration_attempts.pop(attribute, None)
            self._log(f"{attribute}: verified private process group {pgid}")
            self._refresh_controls()
            if attribute in self._stopping:
                self._signal_group(attribute, signal.SIGINT)
            return

        if attempt < 40:
            self._registration_attempts[attribute] = attempt + 1
            QTimer.singleShot(
                50, lambda attr=attribute, count=attempt + 1:
                    self._record_process_group(attr, count)
            )
        else:
            self._log(
                translate(
                    "Private process group could not be verified; refusing to signal unrelated processes."
                )
            )

    def _signal_group(self, attribute, sig):
        pgid = self._process_groups.get(attribute)
        if pgid is None or int(pgid) <= 1:
            return False
        try:
            os.killpg(int(pgid), sig)
            self._log(f"{attribute}: sent {sig.name} to private group {pgid}")
            return True
        except ProcessLookupError:
            return False
        except (PermissionError, OSError) as exc:
            self._log(f"{attribute}: process-group signal failed: {exc}")
            return False

    def _request_stop(self, attribute):
        if attribute in self._stopping:
            return
        if not self._process_active(attribute) and not terminal_process_group_exists(
            self._process_groups.get(attribute)
        ):
            self._complete_process_stop(attribute)
            return

        self._stopping.add(attribute)
        self._refresh_controls()
        if not self._signal_group(attribute, signal.SIGINT):
            self._wait_for_group_and_signal(attribute, 0)
        # Allow the CSV client up to 10 seconds to request MoveIt action
        # cancellation and a further 5 seconds for the controller to settle.
        QTimer.singleShot(16000, lambda attr=attribute: self._escalate_stop(attr, signal.SIGTERM))
        QTimer.singleShot(19000, lambda attr=attribute: self._escalate_stop(attr, signal.SIGKILL))

    def _wait_for_group_and_signal(self, attribute, attempt):
        if attribute not in self._stopping:
            return
        if self._signal_group(attribute, signal.SIGINT):
            return
        if attempt < 40 and self._process_active(attribute):
            QTimer.singleShot(
                50, lambda attr=attribute, count=attempt + 1:
                    self._wait_for_group_and_signal(attr, count)
            )
            return

        process = getattr(self, attribute, None)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            process.terminate()
            QTimer.singleShot(1500, lambda attr=attribute: self._kill_qprocess_if_needed(attr))

    def _escalate_stop(self, attribute, sig):
        if attribute not in self._stopping:
            return
        if terminal_process_group_exists(self._process_groups.get(attribute)):
            self._signal_group(attribute, sig)
        elif self._process_active(attribute):
            process = getattr(self, attribute, None)
            if sig == signal.SIGKILL:
                self._kill_qprocess_if_needed(attribute)
            elif process is not None:
                process.terminate()

    def _kill_qprocess_if_needed(self, attribute):
        process = getattr(self, attribute, None)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            process.kill()

    def _process_finished(self, attribute, exit_code, exit_status):
        self._log(
            f"{attribute}: process exited (code={exit_code}, status={exit_status})"
        )
        if self._closing:
            return

        pgid = self._process_groups.get(attribute)
        if pgid and terminal_process_group_exists(pgid):
            if attribute not in self._stopping:
                self._stopping.add(attribute)
                self._signal_group(attribute, signal.SIGTERM)
            QTimer.singleShot(
                5000, lambda attr=attribute: self._force_cleanup_group(attr)
            )
        else:
            self._complete_process_stop(attribute)

    def _force_cleanup_group(self, attribute):
        pgid = self._process_groups.get(attribute)
        if pgid and terminal_process_group_exists(pgid):
            self._signal_group(attribute, signal.SIGKILL)
            QTimer.singleShot(
                300, lambda attr=attribute: self._verify_group_cleanup(attr, 0)
            )
        else:
            self._complete_process_stop(attribute)

    def _verify_group_cleanup(self, attribute, attempt):
        pgid = self._process_groups.get(attribute)
        if pgid and terminal_process_group_exists(pgid):
            if attempt < 15:
                QTimer.singleShot(
                    100, lambda attr=attribute, count=attempt + 1:
                        self._verify_group_cleanup(attr, count)
                )
                return
            self._log(
                translate("Process group still running after forced stop. Retry STOP.")
            )
            self._stopping.discard(attribute)
            self._refresh_controls()
            return
        self._complete_process_stop(attribute)

    def _complete_process_stop(self, attribute):
        process = getattr(self, attribute, None)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            self._refresh_controls()
            return

        self._process_groups.pop(attribute, None)
        self._registration_attempts.pop(attribute, None)
        self._stopping.discard(attribute)
        if process is not None:
            process.deleteLater()
            setattr(self, attribute, None)

        if attribute == "environment_process":
            self._environment_mode = None
            if self._process_active("painting_process") or terminal_process_group_exists(
                self._process_groups.get("painting_process")
            ):
                self._request_stop("painting_process")
        if attribute == "painting_process":
            self.painting_status.setText("PAINTING READY")

        self._refresh_controls()

    def _process_error(self, attribute, error):
        self._log(f"{attribute}: process error {error}")
        if self._process_active(attribute):
            self._request_stop(attribute)
        else:
            self._complete_process_stop(attribute)

    def _refresh_controls(self):
        env_active = (
            self._environment_mode is not None
            or self._process_active("environment_process")
            or terminal_process_group_exists(self._process_groups.get("environment_process"))
            or "environment_process" in self._stopping
        )
        sim_running = env_active and self._environment_mode == "simulation"
        real_running = env_active and self._environment_mode == "real"
        env_stopping = "environment_process" in self._stopping
        paint_active = (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
            or "painting_process" in self._stopping
        )

        self.sim_button.setText(
            "STOP SIMULATION" if sim_running else "START SIMULATION"
        )
        self.real_button.setText(
            "STOP REAL ROBOT" if real_running else "START REAL ROBOT"
        )
        self.sim_button.setEnabled(
            not env_stopping and not paint_active
            and (sim_running or not env_active)
        )
        self.real_button.setEnabled(
            not env_stopping and not paint_active
            and (real_running or not env_active)
        )

        paint_stopping = "painting_process" in self._stopping
        self.paint_button.setText(
            "STOP PAINTING" if paint_active else "START PAINTING"
        )
        self.paint_button.setEnabled(
            not paint_stopping
            and (paint_active or (
                self._process_active("environment_process")
                and self.csv_path is not None
                and self.csv_path.is_file()
            ))
        )

        if env_stopping:
            self.environment_status.setText("STOPPING...")
        elif env_active:
            self.environment_status.setText(
                "SIMULATION" if sim_running else "REAL ROBOT"
            )
        else:
            self.environment_status.setText("STATUS: STANDBY")

        if paint_stopping:
            self.painting_status.setText("STOPPING...")
        elif paint_active:
            self.painting_status.setText("PAINTING")
        else:
            self.painting_status.setText("PAINTING READY")

    def active_process_names(self):
        active = []
        if (
            self._environment_mode is not None
            or self._process_active("environment_process")
            or terminal_process_group_exists(self._process_groups.get("environment_process"))
            or "environment_process" in self._stopping
        ):
            active.append("PAINTING WORK ENVIRONMENT")
        if (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
            or "painting_process" in self._stopping
        ):
            active.append("CSV TCP PAINTING")
        return active

    def shutdown_all(self):
        """Stop only process groups created by this page; never scan or kill ROS globally."""
        self._closing = True
        for attribute in ("painting_process", "environment_process"):
            process = getattr(self, attribute, None)
            pgid = self._process_groups.get(attribute)

            if pgid is None and process is not None:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    QApplication.processEvents()
                    if process.state() == QProcess.ProcessState.NotRunning:
                        break
                    pid = int(process.processId())
                    try:
                        candidate = os.getpgid(pid)
                    except (ProcessLookupError, PermissionError, OSError):
                        candidate = None
                    if candidate == pid and pid > 1:
                        pgid = candidate
                        self._process_groups[attribute] = pgid
                        break
                    time.sleep(0.05)

            if pgid and terminal_process_group_exists(pgid):
                grace = 16.0 if attribute == "painting_process" else 5.0
                stopped = stop_terminal_process_group(
                    pgid, graceful_seconds=grace
                )
                if not stopped or terminal_process_group_exists(pgid):
                    self._closing = False
                    raise RuntimeError(
                        f"Could not stop {attribute} process group {pgid}."
                    )
            elif process is not None and process.state() != QProcess.ProcessState.NotRunning:
                process.terminate()
                if not process.waitForFinished(2000):
                    process.kill()
                    process.waitForFinished(1500)

            if process is not None and process.state() != QProcess.ProcessState.NotRunning:
                process.waitForFinished(1500)
            if process is not None and process.state() != QProcess.ProcessState.NotRunning:
                self._closing = False
                raise RuntimeError(
                    f"Could not stop {attribute}; its launcher is still running."
                )

            self._process_groups.pop(attribute, None)
            self._stopping.discard(attribute)
            if process is not None:
                process.deleteLater()
                setattr(self, attribute, None)
            if attribute == "environment_process":
                self._environment_mode = None
