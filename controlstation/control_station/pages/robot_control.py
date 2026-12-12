"""Robot launch, execution, and player configuration page."""

import math

from ..common import (
    os,
    shlex,
    time,
    signal,
    sys,
    Path,
    QTimer,
    QProcess,
    QApplication,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QMessageBox,
    QDoubleSpinBox,
    QFileDialog,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QSpinBox,
    COLORS,
    HUDPanel,
    EmbeddedTerminal,
    PlaceholderPage,
    start_embedded_command,
    read_terminal_wrapper_pid,
    terminal_process_group_exists,
)
from PySide6.QtCore import QSettings

# PAGE 02 - ROBOT CONTROL
# ============================================================

class RobotControlPage(PlaceholderPage):

    MOVEIT_DIR = Path.home() / "openarmx_ws" / "openarmx_ros2" / "openarmx_bimanual_moveit_config"

    def __init__(self):
        super().__init__(
            "ROBOT CONTROL",
            "BIMANUAL MOVEIT 2  /  SIMULATION OR REAL ROBOT"
        )

        self.sim_process = None
        self.sim3_process = None
        self.real_process = None
        self.servo_process = None
        self.csv_process = None
        self.home_process = None
        self._active_csv_mode = None

        # The selected Python program is independent of the CSV preview table.
        # Keep the historical player as the default for backward compatibility.
        self.selected_python_path = (
            Path.home() / "openarmx_ws" / "openarmx-painting-robot"
            / "scene" / "scripts" / "openarmx_csv_servo_player.py"
        )
        self._process_groups = {}
        self._pid_files = {}
        self._pgid_registration_attempts = {}
        self._stopping = set()
        self._closing = False
        self._development_mode = False
        self._start_three_robot_view_callback = None
        self._stop_three_robot_view_callback = None

        grid = QGridLayout()
        grid.setSpacing(12)

        sim_panel = HUDPanel("SIMULATION ENVIRONMENT")
        sim_description = QLabel(
            "Launch the bimanual MoveIt 2 simulation without connecting to real motors."
        )
        sim_description.setObjectName("Dim")
        sim_description.setWordWrap(True)
        sim_panel.add_widget(sim_description)

        self.sim_button = QPushButton("START SIMULATION")
        self.sim_button.setMinimumHeight(56)
        self.sim_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 13px;"
        )
        self.sim_button.clicked.connect(self.start_simulation)
        sim_panel.add_widget(self.sim_button)
        self.sim_status = QLabel("STATUS: STANDBY")
        self.sim_status.setObjectName("Dim")
        sim_panel.add_widget(self.sim_status)

        sim3_description = QLabel(
            "Launch three independent fake-hardware robots in the shared world; "
            "the 3D scene is embedded in the central viewport."
        )
        sim3_description.setObjectName("Dim")
        sim3_description.setWordWrap(True)
        sim3_description.hide()

        self.sim3_button = QPushButton("START SIMULATION 3")
        self.sim3_button.setMinimumHeight(48)
        self.sim3_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.sim3_button.clicked.connect(self.toggle_three_robot_simulation)
        self.sim3_button.hide()
        self.sim3_status = QLabel("STATUS: STANDBY")
        self.sim3_status.setObjectName("Dim")
        self.sim3_status.hide()
        grid.addWidget(sim_panel, 0, 0)

        real_panel = HUDPanel("REAL ROBOT ENVIRONMENT")
        real_description = QLabel(
            "Launch bimanual MoveIt 2 with the CAN 2.0 hardware interface."
        )
        real_description.setObjectName("Dim")
        real_description.setWordWrap(True)
        real_panel.add_widget(real_description)

        self.real_button = QPushButton("START REAL ROBOT")
        self.real_button.setMinimumHeight(56)
        self.real_button.setStyleSheet(
            f"color: {COLORS['orange']}; border: 1px solid {COLORS['orange']};"
            "font-size: 13px;"
        )
        self.real_button.clicked.connect(self.start_real_robot)
        real_panel.add_widget(self.real_button)
        self.real_status = QLabel("STATUS: STANDBY")
        self.real_status.setObjectName("Dim")
        real_panel.add_widget(self.real_status)
        grid.addWidget(real_panel, 0, 1)

        servo_panel = HUDPanel("LEFT ARM SERVO")
        servo_description = QLabel(
            "Launch the left-arm MoveIt Servo interface using left_servo.launch.py."
        )
        servo_description.setObjectName("Dim")
        servo_description.setWordWrap(True)
        servo_panel.add_widget(servo_description)

        self.servo_button = QPushButton("START LEFT SERVO")
        self.servo_button.setMinimumHeight(56)
        self.servo_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
            "font-size: 13px;"
        )
        self.servo_button.clicked.connect(self.start_left_servo)
        servo_panel.add_widget(self.servo_button)
        self.servo_status = QLabel("STATUS: STANDBY")
        self.servo_status.setObjectName("Dim")
        servo_panel.add_widget(self.servo_status)
        grid.addWidget(servo_panel, 0, 2)

        csv_panel = HUDPanel("CSV SERVO PLAYER")
        csv_description = QLabel(
            "Run openarmx_csv_servo_player.py in preview mode or send its trajectory to the real robot."
        )
        csv_description.setObjectName("Dim")
        csv_description.setWordWrap(True)
        csv_panel.add_widget(csv_description)

        # Select any Python script to launch from this panel.
        python_file_row = QHBoxLayout()
        python_file_row.setSpacing(8)

        self.python_file_label = QLabel(str(self.selected_python_path))
        self.python_file_label.setObjectName("Dim")
        self.python_file_label.setWordWrap(True)

        self.python_file_button = QPushButton("SELECT PYTHON FILE")
        self.python_file_button.clicked.connect(self.browse_python_file)

        python_file_row.addWidget(self.python_file_label, 1)
        python_file_row.addWidget(self.python_file_button)
        csv_panel.add_layout(python_file_row)

        csv_buttons = QHBoxLayout()
        csv_buttons.setSpacing(10)

        self.csv_dry_button = QPushButton("RUN SELECTED FILE")
        self.csv_dry_button.setMinimumHeight(48)
        self.csv_dry_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.csv_dry_button.clicked.connect(self.start_csv_dry_run)
        csv_buttons.addWidget(self.csv_dry_button, 1)

        # Return the left arm to its configured home pose. This is a real
        # motion command, so it has a separate process and confirmation.
        self.home_button = QPushButton("BACK HOME — LEFT ARM")
        self.home_button.setMinimumHeight(48)
        self.home_button.setStyleSheet(
            f"color: {COLORS['yellow']}; border: 1px solid {COLORS['yellow']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.home_button.clicked.connect(self.start_backhome)
        csv_buttons.addWidget(self.home_button, 1)

        self.csv_execute_button = QPushButton("EXECUTE ON ROBOT")
        self.csv_execute_button.setMinimumHeight(48)
        self.csv_execute_button.setStyleSheet(
            f"color: {COLORS['red']}; border: 1px solid {COLORS['red']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.csv_execute_button.clicked.connect(self.start_csv_execute)
        csv_buttons.addWidget(self.csv_execute_button, 1)

        self.csv_stop_button = QPushButton("STOP & HOLD")
        self.csv_stop_button.setMinimumHeight(48)
        self.csv_stop_button.setEnabled(False)
        self.csv_stop_button.setStyleSheet(
            f"color: {COLORS['red']}; border: 1px solid {COLORS['red']};"
            "font-size: 12px; font-weight: bold;"
        )
        self.csv_stop_button.clicked.connect(self.stop_csv_player)
        csv_buttons.addWidget(self.csv_stop_button, 1)

        csv_panel.add_layout(csv_buttons)
        self.csv_status = QLabel("STATUS: STANDBY")
        self.csv_status.setObjectName("Dim")
        csv_panel.add_widget(self.csv_status)
        self.home_status = QLabel("BACK HOME: STANDBY")
        self.home_status.setObjectName("Dim")
        csv_panel.add_widget(self.home_status)
        grid.addWidget(csv_panel, 1, 0, 1, 3)

        self.layout().insertLayout(2, grid)

        terminal_panel = HUDPanel("PROCESS TERMINALS  /  LIVE OUTPUT")
        self.terminal_tabs = QTabWidget()

        # Keep each launch mode's stdout/stderr in its own terminal. In
        # particular, Real Robot and Left Servo must never share a widget.
        self.robot_terminal = EmbeddedTerminal(self)
        self.sim_terminal = EmbeddedTerminal(self)
        self.sim3_terminal = EmbeddedTerminal(self)
        self.servo_terminal = EmbeddedTerminal(self)
        self.csv_terminal = EmbeddedTerminal(self)

        for terminal in (
            self.robot_terminal,
            self.sim_terminal,
            self.sim3_terminal,
            self.servo_terminal,
            self.csv_terminal,
        ):
            terminal.setMinimumHeight(190)

        # Real Robot is deliberately the default/first visible terminal.
        self.terminal_tabs.addTab(self.robot_terminal, "REAL ROBOT")
        self.terminal_tabs.addTab(self.sim_terminal, "SIMULATION")
        self.terminal_tabs.addTab(self.sim3_terminal, "SIMULATION 3")
        self.terminal_tabs.addTab(self.servo_terminal, "LEFT SERVO")
        self.terminal_tabs.addTab(self.csv_terminal, "CONTROL / CSV PLAYER")
        self.terminal_tabs.setCurrentIndex(0)
        terminal_panel.add_widget(self.terminal_tabs)
        self.layout().insertWidget(3, terminal_panel)

        # Keep launch interlocks synchronized with actual managed process state.
        self._csv_controls_locked = False
        self._control_state_timer = QTimer(self)
        self._control_state_timer.setInterval(250)
        self._control_state_timer.timeout.connect(self._refresh_csv_prerequisites)
        self._control_state_timer.start()
        self._refresh_csv_prerequisites()

        self.write_terminal("ROBOT CONTROL PAGE READY — five independent process terminals enabled (REAL ROBOT selected by default).")

    def set_development_mode(self, enabled=True):
        """Keep simulation actions available while locking hardware-capable controls."""
        self._development_mode = bool(enabled)
        if not self._development_mode:
            return
        for button in (
            self.real_button,
            self.servo_button,
            self.python_file_button,
            self.csv_dry_button,
            self.csv_execute_button,
            self.home_button,
        ):
            button.setEnabled(False)
            button.setToolTip("Disabled in simulation-only development mode.")
        self.real_status.setText("STATUS: DISABLED IN DEVELOPMENT MODE")
        self.servo_status.setText("STATUS: DISABLED IN DEVELOPMENT MODE")
        self.csv_status.setText("STATUS: HARDWARE / SCRIPT ACTIONS DISABLED")
        self.home_status.setText("STATUS: DISABLED IN DEVELOPMENT MODE")

    def set_three_robot_view_callbacks(self, start_callback, stop_callback):
        self._start_three_robot_view_callback = start_callback
        self._stop_three_robot_view_callback = stop_callback

    def _notify_three_robot_view_stop(self):
        callback = self._stop_three_robot_view_callback
        if callback is not None:
            callback()

    def toggle_three_robot_simulation(self):
        if self._managed_process_is_active("sim3_process"):
            self._stop_moveit("sim3_process")
            self._notify_three_robot_view_stop()
            return

        conflicting = (
            "sim_process", "real_process", "servo_process",
            "csv_process", "home_process",
        )
        if any(self._managed_process_is_active(name) for name in conflicting):
            QMessageBox.warning(
                self,
                "Simulation 3 Unavailable",
                "Stop the other Robot Control jobs before starting the three-robot simulation.",
            )
            return

        workspace = Path.home() / "openarmx_ws"
        if not workspace.is_dir():
            QMessageBox.critical(
                self,
                "Workspace Not Found",
                f"Cannot find the OpenArmX workspace: {workspace}",
            )
            return

        start_view = self._start_three_robot_view_callback
        if start_view is None or not start_view():
            QMessageBox.warning(
                self,
                "Simulation 3 View Unavailable",
                "The central 3D viewport is not available. Stop the current Painting Work environment and try again.",
            )
            return

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        try:
            conveyor_speed_mm_s = float(settings.value("conveyor/speed_mm_s", 2.0))
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, "Invalid Conveyor Speed",
                "Set a numeric conveyor speed on the Parameters page before starting Simulation 3.",
            )
            self._notify_three_robot_view_stop()
            return
        if not math.isfinite(conveyor_speed_mm_s) or not 0.0 <= conveyor_speed_mm_s <= 30.0:
            QMessageBox.warning(
                self, "Invalid Conveyor Speed",
                "Simulation 3 conveyor speed must be between 0 and 30 mm/s.",
            )
            self._notify_three_robot_view_stop()
            return
        conveyor_speed_m_s = conveyor_speed_mm_s / 1000.0
        initial_product_x_m = float(
            settings.value("conveyor/initial_product_x_m", 0.0)
        )
        if not math.isfinite(initial_product_x_m) or not 0.0 <= initial_product_x_m <= 4.975:
            QMessageBox.warning(
                self, "Invalid Initial Product Position",
                "Initial product X must be between 0 and 4.975 meters.",
            )
            self._notify_three_robot_view_stop()
            return
        self._launch_moveit(
            None,
            "sim3_process",
            self.sim3_status,
            "SIMULATION 3",
            launch_command=(
                "ros2 launch openarmx_description three_robot_moveit.launch.py "
                f"conveyor_speed:={conveyor_speed_m_s:.6f} "
                f"product_initial_x:={initial_product_x_m:.6f}"
            ),
            working_directory=Path.home() / "openarmx_ws",
        )

    def _terminal_for_mode(self, mode_name=None):
        name = str(mode_name or "").upper()
        if "CSV" in name or "CONTROL" in name:
            return self.csv_terminal
        if "SIMULATION 3" in name:
            return self.sim3_terminal
        if "SIMULATION" in name:
            return self.sim_terminal
        if "SERVO" in name:
            return self.servo_terminal
        return self.robot_terminal

    def write_terminal(self, message, mode_name=None):
        if message:
            prefix = f"[{mode_name}] " if mode_name else ""
            line = f"{prefix}{message}"
            self._terminal_for_mode(mode_name).append_output(line + "\n")
            print(line, flush=True)

    def _read_process_group(self, process_attribute):
        process = getattr(self, process_attribute, None)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            pid = int(process.processId())
            if pid > 1:
                try:
                    pgid = os.getpgid(pid)
                except (ProcessLookupError, PermissionError, OSError):
                    return self._process_groups.get(process_attribute)
                # The launcher is required to make its own PID the process
                # group ID. Never signal an inherited/shared process group.
                if pgid != pid:
                    self.write_terminal(
                        f"[{process_attribute}] PROCESS IS NOT IN ITS PRIVATE GROUP "
                        f"(PID={pid}, PGID={pgid}); refusing group registration."
                    )
                    return self._process_groups.get(process_attribute)
                for other_attr, other_pgid in self._process_groups.items():
                    if other_attr != process_attribute and other_pgid == pgid:
                        self.write_terminal(
                            f"[{process_attribute}] PGID COLLISION with {other_attr}; "
                            "refusing to register or signal this group."
                        )
                        return None
                self._process_groups[process_attribute] = pgid
                return pgid
        return self._process_groups.get(process_attribute)

    def _record_process_group(self, process_attribute):
        process = getattr(self, process_attribute, None)
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            self._pgid_registration_attempts.pop(process_attribute, None)
            return

        pgid = self._read_process_group(process_attribute)
        if pgid:
            self._pgid_registration_attempts.pop(process_attribute, None)
            _, mode_name = self._process_info(process_attribute)
            self.write_terminal(
                f"Verified private process group registered: PID=PGID={pgid}.",
                mode_name
            )
            return

        # QProcess.started fires as soon as the Python bootstrap is exec'd,
        # slightly before it can call os.setpgid(). Retry asynchronously rather
        # than accepting the inherited parent PGID or leaving the group unknown.
        attempts = self._pgid_registration_attempts.get(process_attribute, 0) + 1
        self._pgid_registration_attempts[process_attribute] = attempts
        if attempts <= 40 and process.state() != QProcess.ProcessState.NotRunning:
            QTimer.singleShot(
                50, lambda attr=process_attribute: self._record_process_group(attr)
            )
        else:
            self._pgid_registration_attempts.pop(process_attribute, None)
            _, mode_name = self._process_info(process_attribute)
            self.write_terminal(
                "ERROR: could not verify a private process group after 2 seconds; "
                "automatic group signalling is disabled for this launch.",
                mode_name
            )

    def _process_info(self, process_attribute):
        mapping = {
            "sim_process": (self.sim_status, "SIMULATION"),
            "sim3_process": (self.sim3_status, "SIMULATION 3"),
            "real_process": (self.real_status, "REAL ROBOT"),
            "servo_process": (self.servo_status, "LEFT SERVO"),
            "csv_process": (
                self.csv_status,
                self._active_csv_mode or "CSV SERVO PLAYER"
            ),
            "home_process": (self.home_status, "BACK HOME LEFT ARM"),
        }
        return mapping[process_attribute]

    def _process_button(self, process_attribute):
        buttons = {
            "sim_process": self.sim_button,
            "sim3_process": self.sim3_button,
            "real_process": self.real_button,
            "servo_process": self.servo_button,
        }
        if process_attribute == "csv_process":
            return self.csv_stop_button
        if process_attribute == "home_process":
            return self.home_button
        return buttons[process_attribute]

    def _launch_moveit(
        self, script_name, process_attribute, status_label, mode_name,
        launch_command=None, working_directory=None
    ):
        launch_dir = Path(working_directory).expanduser() if working_directory else self.MOVEIT_DIR
        script_path = None

        # A ROS 2 launch command is executed directly; it does not have a
        # shell-script path to validate. Only the two MoveIt wrapper launches
        # use script_name and require a real .sh file.
        if launch_command is not None:
            if not launch_dir.is_dir():
                QMessageBox.critical(
                    self, "Launch Directory Not Found",
                    f"Cannot find directory:\n{launch_dir}"
                )
                status_label.setText("STATUS: DIRECTORY NOT FOUND")
                return
            command_body = launch_command
        else:
            if not script_name:
                QMessageBox.critical(
                    self, "Launch Configuration Error",
                    "Neither a ROS 2 launch command nor a shell script was provided."
                )
                status_label.setText("STATUS: INVALID LAUNCH CONFIGURATION")
                return
            if not self.MOVEIT_DIR.is_dir():
                QMessageBox.critical(
                    self, "MoveIt Directory Not Found",
                    f"Cannot find directory:\n{self.MOVEIT_DIR}"
                )
                status_label.setText("STATUS: DIRECTORY NOT FOUND")
                return
            script_path = self.MOVEIT_DIR / script_name
            if not script_path.is_file():
                QMessageBox.critical(
                    self, "Launch Script Not Found",
                    f"Cannot find launch script:\n{script_path}"
                )
                status_label.setText("STATUS: SCRIPT NOT FOUND")
                return
            launch_dir = self.MOVEIT_DIR
            command_body = f"bash {script_path}"

        process = getattr(self, process_attribute)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            self._stop_moveit(process_attribute)
            return
        if process_attribute in self._stopping:
            self.write_terminal(f"[{mode_name}] Previous session is still shutting down; wait before restarting.")
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            "unset GTK_PATH && "
            f"exec {command_body}"
        )

        self._process_groups.pop(process_attribute, None)
        self._pid_files.pop(process_attribute, None)

        process = start_embedded_command(
            self, command, launch_dir, self._terminal_for_mode(mode_name), mode_name
        )
        process.started.connect(
            lambda attr=process_attribute: self._record_process_group(attr)
        )
        process.finished.connect(
            lambda exit_code, exit_status, attr=process_attribute:
                self._process_finished(attr, exit_code, exit_status)
        )
        process.errorOccurred.connect(
            lambda error, attr=process_attribute:
                self._process_error(attr, error)
        )

        setattr(self, process_attribute, process)
        self.write_terminal(f"Started {mode_name} inside the integrated terminal.")
        # Do not rely on util-linux setsid: it may fork when its caller is
        # already a process-group leader, leaving QProcess tracking the wrong
        # PID. The Python bootstrap creates a private PGID equal to its own PID
        # and execs bash without changing PID. Therefore QProcess PID == PGID
        # for the complete lifetime of this launch (including ROS/RViz children).
        process_group_bootstrap = (
            "import os, sys; "
            "os.setpgid(0, 0); "
            "os.execvpe('bash', ['bash', '-lc', sys.argv[1]], os.environ)"
        )
        process.start(
            sys.executable,
            ["-c", process_group_bootstrap, command]
        )
        self._set_launch_button_state(process_attribute, True)
        self._refresh_csv_prerequisites()
        if process_attribute == "csv_process":
            self._set_csv_controls_locked(True)
        status_label.setText("STATUS: OPENING TERMINAL...")

    @staticmethod
    def _process_is_active(process):
        return (
            process is not None
            and process.state() != QProcess.ProcessState.NotRunning
        )

    def _managed_process_is_active(self, process_attribute):
        process = getattr(self, process_attribute, None)
        pgid = self._read_process_group(process_attribute) or self._process_groups.get(
            process_attribute
        )
        wrapper_pid = read_terminal_wrapper_pid(
            self._pid_files.get(process_attribute)
        )
        return (
            self._process_is_active(process)
            or terminal_process_group_exists(pgid)
            or wrapper_pid is not None
            or process_attribute in self._stopping
        )

    def _refresh_csv_prerequisites(self):
        """Apply launch interlocks from live process state."""
        csv_active = (
            self._process_is_active(self.csv_process)
            or "csv_process" in self._stopping
            or self._csv_controls_locked
        )
        if csv_active:
            # During a CSV run, STOP & HOLD is the only enabled command.
            for button in (
                self.sim_button, self.sim3_button, self.real_button,
                self.servo_button, self.home_button,
                self.csv_dry_button, self.csv_execute_button
            ):
                button.setEnabled(False)
            self.csv_stop_button.setEnabled(True)
            self.csv_stop_button.setText(
                "RETRY STOP" if "csv_process" in self._stopping else "STOP & HOLD"
            )
            return

        if self._managed_process_is_active("sim3_process"):
            for button in (
                self.sim_button, self.real_button, self.servo_button,
                self.home_button, self.csv_dry_button, self.csv_execute_button,
            ):
                button.setEnabled(False)
            self.sim3_button.setEnabled("sim3_process" not in self._stopping)
            self.csv_stop_button.setEnabled(False)
            return

        sim_ready = (
            self._process_is_active(self.sim_process)
            and "sim_process" not in self._stopping
        )
        real_ready = (
            self._process_is_active(self.real_process)
            and "real_process" not in self._stopping
        )
        servo_ready = (
            self._process_is_active(self.servo_process)
            and "servo_process" not in self._stopping
        )
        home_active = (
            self._process_is_active(self.home_process)
            or "home_process" in self._stopping
        )

        self.sim_button.setEnabled("sim_process" not in self._stopping)
        self.servo_button.setEnabled("servo_process" not in self._stopping)
        self.real_button.setEnabled("real_process" not in self._stopping)
        self.home_button.setEnabled("home_process" not in self._stopping)

        # Simulation and real robot execution use separate prerequisites.
        can_start_dry_run = (
            sim_ready and servo_ready
            and not real_ready
            and not home_active
        )
        can_execute_robot = (
            (real_ready or sim_ready)
            and servo_ready
            and not home_active
        )

        self.csv_dry_button.setEnabled(can_start_dry_run)
        self.csv_execute_button.setEnabled(can_execute_robot)
        self.csv_stop_button.setEnabled(False)
        self.csv_stop_button.setText("STOP & HOLD")
        sim3_conflicts = any(
            self._managed_process_is_active(attribute)
            for attribute in (
                "sim_process", "real_process", "servo_process",
                "csv_process", "home_process",
            )
        )
        self.sim3_button.setEnabled(
            not sim3_conflicts and "sim3_process" not in self._stopping
        )
        if self._development_mode:
            for button in (
                self.real_button, self.servo_button, self.home_button,
                self.python_file_button, self.csv_dry_button,
                self.csv_execute_button,
            ):
                button.setEnabled(False)

    def _set_csv_controls_locked(self, locked):
        self._csv_controls_locked = bool(locked)
        self._refresh_csv_prerequisites()

    def _set_launch_button_state(self, process_attribute, running):
        if process_attribute == "sim_process":
            self.sim_button.setText("STOP SIMULATION" if running else "START SIMULATION")
        elif process_attribute == "sim3_process":
            self.sim3_button.setText("STOP SIMULATION 3" if running else "START SIMULATION 3")
        elif process_attribute == "real_process":
            self.real_button.setText("STOP REAL ROBOT" if running else "START REAL ROBOT")
        elif process_attribute == "servo_process":
            self.servo_button.setText("STOP LEFT SERVO" if running else "START LEFT SERVO")
        elif process_attribute == "home_process":
            self.home_button.setText("STOP BACK HOME" if running else "BACK HOME — LEFT ARM")
        elif process_attribute == "csv_process":
            if running:
                self._set_csv_controls_locked(True)
            else:
                self.csv_dry_button.setText("START DRY RUN")
                self.csv_execute_button.setText("EXECUTE ON ROBOT")
                self._set_csv_controls_locked(False)
        self._refresh_csv_prerequisites()

    def _signal_process_group(self, pgid, sig, mode_name):
        # Never allow killpg(0, ...) or killpg(1, ...): those are not a
        # dedicated child process group and could affect unrelated processes.
        if pgid is None or int(pgid) <= 1:
            self.write_terminal(
                f"[{mode_name}] Process-group signal deferred: no valid child PGID yet."
            )
            return False
        try:
            os.killpg(pgid, sig)
            self.write_terminal(f"[{mode_name}] Sent {sig.name} to process group {pgid}.")
            return True
        except ProcessLookupError:
            self.write_terminal(f"[{mode_name}] Process group {pgid} is fully terminated.")
            return False
        except PermissionError as exc:
            self.write_terminal(f"[{mode_name}] Permission error signalling process group {pgid}: {exc}")
            return False
        except OSError as exc:
            self.write_terminal(f"[{mode_name}] Process-group signal error: {exc}")
            return False

    def _stop_moveit(self, process_attribute):
        status_label, mode_name = self._process_info(process_attribute)
        process = getattr(self, process_attribute)
        pgid = self._read_process_group(process_attribute)

        if (process is None or process.state() == QProcess.ProcessState.NotRunning) and not pgid:
            self._set_launch_button_state(process_attribute, False)
            status_label.setText("STATUS: NOT RUNNING")
            return
        if process_attribute in self._stopping:
            return

        self._stopping.add(process_attribute)
        self._set_launch_button_state(process_attribute, True)
        button = self._process_button(process_attribute)
        button.setText("STOPPING...")
        button.setEnabled(False)
        status_label.setText("STATUS: REQUESTING ROS 2 SHUTDOWN...")

        if not pgid:
            wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(process_attribute))
            if wrapper_pid:
                self.write_terminal(
                    f"Command PGID is not ready; stopping managed launcher {wrapper_pid} to exit.", mode_name
                )
                try:
                    os.kill(wrapper_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                QTimer.singleShot(
                    500, lambda attr=process_attribute: self._wait_for_process_group_and_stop(attr, 0)
                )
                return
            self.write_terminal("Waiting for the managed process to publish its process-group ID.", mode_name)
            QTimer.singleShot(
                100, lambda attr=process_attribute: self._wait_for_process_group_and_stop(attr, 0)
            )
            return

        self._begin_process_group_stop(process_attribute, pgid)

    def _wait_for_process_group_and_stop(self, process_attribute, attempt):
        status_label, mode_name = self._process_info(process_attribute)
        pgid = self._read_process_group(process_attribute)
        if pgid:
            self._begin_process_group_stop(process_attribute, pgid)
            return

        process = getattr(self, process_attribute)
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            self._finalize_shutdown(process_attribute, None)
            return
        wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(process_attribute))
        if wrapper_pid:
            try:
                os.kill(wrapper_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if attempt < 80:
            QTimer.singleShot(
                100, lambda attr=process_attribute, count=attempt + 1:
                    self._wait_for_process_group_and_stop(attr, count)
            )
            return

        self._stopping.discard(process_attribute)
        self._set_launch_button_state(process_attribute, True)
        button = self._process_button(process_attribute)
        button.setText("RETRY STOP")
        button.setEnabled(True)
        status_label.setText("STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP")

    def _begin_process_group_stop(self, process_attribute, pgid):
        status_label, mode_name = self._process_info(process_attribute)
        self.write_terminal(f"Sending graceful SIGINT to process group {pgid}.", mode_name)
        self._signal_process_group(pgid, signal.SIGINT, mode_name)

        # CSV STOP & HOLD gives the player time to cancel its MoveIt goal and
        # send zero Servo velocity before any escalation is considered.
        if process_attribute == "csv_process":
            status_label.setText("STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO")
            QTimer.singleShot(
                15000,
                lambda attr=process_attribute, group=pgid:
                    self._csv_stop_timeout(attr, group)
            )
            return

        status_label.setText("STATUS: GRACEFUL SHUTDOWN REQUESTED")
        QTimer.singleShot(
            8000,
            lambda attr=process_attribute, group=pgid:
                self._escalate_shutdown(attr, group, signal.SIGTERM, 3000)
        )

    def _csv_stop_timeout(self, process_attribute, pgid):
        process = getattr(self, process_attribute)
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            return
        status_label, mode_name = self._process_info(process_attribute)
        self.write_terminal(
            f"[{mode_name}] WARNING: controlled stop is taking longer than 15 seconds. "
            "No force-kill was sent; verify the robot/controller state before taking further action."
        )
        status_label.setText("STATUS: STOP REQUEST PENDING — VERIFY ROBOT")
        # Keep STOP & HOLD available for a repeated SIGINT request.
        self.csv_stop_button.setText("RETRY STOP")
        self.csv_stop_button.setEnabled(True)

    def _escalate_shutdown(self, process_attribute, pgid, sig, next_delay):
        if self._closing:
            return
        status_label, mode_name = self._process_info(process_attribute)
        if sig == signal.SIGTERM:
            self.write_terminal(f"[{mode_name}] ROS graceful shutdown timeout; escalating to SIGTERM.")
        else:
            self.write_terminal(f"[{mode_name}] Remaining processes did not exit; escalating to SIGKILL.")

        alive = self._signal_process_group(pgid, sig, mode_name)
        if sig == signal.SIGTERM:
            QTimer.singleShot(
                next_delay,
                lambda attr=process_attribute, group=pgid:
                    self._escalate_shutdown(attr, group, signal.SIGKILL, 0)
            )
        else:
            self._finalize_shutdown(process_attribute, pgid)

    def _finalize_shutdown(self, process_attribute, pgid):
        if self._closing:
            return
        status_label, mode_name = self._process_info(process_attribute)
        # One final group check/signal prevents orphaned ROS nodes remaining
        # after the original ros2 launch process has already exited.
        if pgid is not None and int(pgid) > 1:
            try:
                os.killpg(pgid, 0)
                self.write_terminal(f"[{mode_name}] Process group still exists after shutdown; final SIGKILL.")
                self._signal_process_group(pgid, signal.SIGKILL, mode_name)
            except ProcessLookupError:
                self.write_terminal(f"[{mode_name}] Confirmed: no processes remain in group {pgid}.")
        else:
            self.write_terminal(f"[{mode_name}] No valid process group remained to clean up.")

        wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(process_attribute))
        if wrapper_pid:
            try:
                os.kill(wrapper_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        process = getattr(self, process_attribute)
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            # This QProcess owns the managed command; wait for it after group cleanup.
            process.waitForFinished(6000)
            if process.state() != QProcess.ProcessState.NotRunning:
                process.terminate()
                process.waitForFinished(1500)

        pid_path = self._pid_files.get(process_attribute)
        if pid_path:
            Path(pid_path).unlink(missing_ok=True)
        self._process_groups.pop(process_attribute, None)
        self._stopping.discard(process_attribute)
        self._set_launch_button_state(process_attribute, False)
        if process_attribute == "csv_process":
            self._active_csv_mode = None
            self._set_csv_controls_locked(False)
        button = self._process_button(process_attribute)
        button.setEnabled(process_attribute != "csv_process")
        status_label.setText("STATUS: STOPPED — PROCESS GROUP CLEANED")
        self.write_terminal(f"[{mode_name}] Shutdown sequence complete.")

    def _process_finished(self, process_attribute, exit_code, exit_status):
        status_label, mode_name = self._process_info(process_attribute)
        pgid = self._read_process_group(process_attribute) or self._process_groups.get(process_attribute)

        if self._closing:
            # shutdown_all() owns final process-group verification and cleanup.
            # Keep the cached PGID even if the terminal client exits first.
            return

        self.write_terminal(
            f"Managed command finished: exit_code={exit_code}, status={exit_status}.",
            mode_name
        )
        if process_attribute == "sim3_process":
            self._notify_three_robot_view_stop()

        if process_attribute in self._stopping:
            status_label.setText("STATUS: VERIFYING PROCESS GROUP EXIT...")
            QTimer.singleShot(
                300,
                lambda attr=process_attribute, group=pgid:
                    self._finalize_shutdown(attr, group)
            )
            return

        if pgid:
            self._stopping.add(process_attribute)
            button = self._process_button(process_attribute)
            button.setText("CLEANING...")
            button.setEnabled(False)
            status_label.setText("STATUS: CHECKING REMAINING ROS PROCESSES...")
            QTimer.singleShot(
                300,
                lambda attr=process_attribute, group=pgid:
                    self._cleanup_after_natural_exit(attr, group)
            )
        else:
            self._set_launch_button_state(process_attribute, False)
            if process_attribute == "csv_process":
                self._active_csv_mode = None
                self._set_csv_controls_locked(False)
            self._refresh_csv_prerequisites()
            status_label.setText(f"STATUS: EXITED (CODE {exit_code})")

    def _cleanup_after_natural_exit(self, process_attribute, pgid):
        if self._closing:
            return
        status_label, mode_name = self._process_info(process_attribute)
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            self._finalize_shutdown(process_attribute, pgid)
            return
        self.write_terminal(f"[{mode_name}] Launcher exited but child processes remain; terminating the group.")
        self._signal_process_group(pgid, signal.SIGTERM, mode_name)
        QTimer.singleShot(
            2000,
            lambda attr=process_attribute, group=pgid:
                self._finalize_shutdown(attr, group)
        )

    def _process_error(self, process_attribute, error):
        status_label, mode_name = self._process_info(process_attribute)
        self.write_terminal(f"EXTERNAL TERMINAL PROCESS ERROR: {error}.", mode_name)
        if process_attribute == "sim3_process":
            self._notify_three_robot_view_stop()
        pgid = self._read_process_group(process_attribute)
        if pgid:
            self._stopping.add(process_attribute)
            self._signal_process_group(pgid, signal.SIGTERM, mode_name)
            QTimer.singleShot(
                1500,
                lambda attr=process_attribute, group=pgid:
                    self._finalize_shutdown(attr, group)
            )
        else:
            self._set_launch_button_state(process_attribute, False)
            status_label.setText("STATUS: PROCESS LAUNCH ERROR")

    def shutdown_all(self, graceful_timeout=15.0):
        """
        Stop all ROS jobs started by this page. SIGINT is sent first; TERM/KILL are final fallbacks.
        """
        self._closing = True
        attributes = (
            "csv_process", "home_process", "servo_process",
            "real_process", "sim_process", "sim3_process"
        )

        # Give just-started commands a short opportunity to publish their process ID.
        pid_deadline = time.monotonic() + 2.0
        while time.monotonic() < pid_deadline:
            QApplication.processEvents()
            for attr in attributes:
                process = getattr(self, attr)
                if process is not None and process.state() != QProcess.ProcessState.NotRunning:
                    self._read_process_group(attr)
            if all(
                getattr(self, attr) is None
                or getattr(self, attr).state() == QProcess.ProcessState.NotRunning
                or self._read_process_group(attr) is not None
                for attr in attributes
            ):
                break
            time.sleep(0.05)

        # Request graceful shutdown for every active command group in parallel.
        for attr in attributes:
            process = getattr(self, attr)
            pgid = self._read_process_group(attr) or self._process_groups.get(attr)
            active = process is not None and process.state() != QProcess.ProcessState.NotRunning
            if pgid and (active or terminal_process_group_exists(pgid)):
                _, mode_name = self._process_info(attr)
                self._signal_process_group(pgid, signal.SIGINT, mode_name)
            elif active:
                wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(attr))
                if wrapper_pid:
                    try:
                        os.kill(wrapper_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

        def pending_jobs():
            pending = []
            for attr in attributes:
                process = getattr(self, attr)
                pgid = self._read_process_group(attr) or self._process_groups.get(attr)
                wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(attr))
                terminal_running = (
                    process is not None
                    and process.state() != QProcess.ProcessState.NotRunning
                )
                if terminal_running or terminal_process_group_exists(pgid) or (
                    wrapper_pid is not None
                ):
                    pending.append((attr, pgid))
            return pending

        deadline = time.monotonic() + graceful_timeout
        while time.monotonic() < deadline:
            QApplication.processEvents()
            if not pending_jobs():
                break
            time.sleep(0.05)

        remaining = pending_jobs()
        for attr, pgid in remaining:
            _, mode_name = self._process_info(attr)
            if pgid:
                self._signal_process_group(pgid, signal.SIGTERM, mode_name)
            else:
                wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(attr))
                if wrapper_pid:
                    try:
                        os.kill(wrapper_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

        term_deadline = time.monotonic() + 2.0
        while time.monotonic() < term_deadline:
            QApplication.processEvents()
            if not pending_jobs():
                break
            time.sleep(0.05)

        remaining = pending_jobs()
        for attr, pgid in remaining:
            _, mode_name = self._process_info(attr)
            if pgid:
                self._signal_process_group(pgid, signal.SIGKILL, mode_name)
            else:
                wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(attr))
                if wrapper_pid:
                    try:
                        os.kill(wrapper_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

        # Wait for managed command processes after their process groups were stopped.
        for attr in attributes:
            process = getattr(self, attr)
            if process is not None and process.state() != QProcess.ProcessState.NotRunning:
                process.waitForFinished(2500)
                if process.state() != QProcess.ProcessState.NotRunning:
                    process.kill()
                    process.waitForFinished(1000)

            pgid = self._read_process_group(attr) or self._process_groups.get(attr)
            if terminal_process_group_exists(pgid):
                _, mode_name = self._process_info(attr)
                self.write_terminal(
                    f"WARNING: process group {pgid} remains after shutdown escalation.",
                    mode_name
                )
                self._signal_process_group(pgid, signal.SIGKILL, mode_name)
                time.sleep(0.1)

            pid_path = self._pid_files.get(attr)
            if pid_path:
                Path(pid_path).unlink(missing_ok=True)
                Path(pid_path).with_name(Path(pid_path).stem + ".wrapper.pid").unlink(missing_ok=True)
            self._process_groups.pop(attr, None)
            self._stopping.discard(attr)
            self._set_launch_button_state(attr, False)

    def active_process_names(self):
        names = []
        for attr in (
            "sim_process", "sim3_process", "real_process", "servo_process",
            "csv_process", "home_process"
        ):
            process = getattr(self, attr)
            pgid = self._read_process_group(attr) or self._process_groups.get(attr)
            wrapper_pid = read_terminal_wrapper_pid(self._pid_files.get(attr))
            if (
                (process is not None and process.state() != QProcess.ProcessState.NotRunning)
                or terminal_process_group_exists(pgid)
                or wrapper_pid is not None
            ):
                names.append(self._process_info(attr)[1])
        return names

    def start_backhome(self):
        if self.home_process is not None and self.home_process.state() != QProcess.ProcessState.NotRunning:
            self._stop_moveit("home_process")
            return
        if self.csv_process is not None and self.csv_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(
                self, "CSV Servo Player Is Running",
                "Stop the CSV Servo Player before sending the arm home."
            )
            return

        script_path = (
            Path.home() / "openarmx_ws" / "openarmx-control"
            / "scripts" / "backhome.py"
        )
        if not script_path.is_file():
            QMessageBox.critical(
                self, "Backhome Script Not Found",
                f"Cannot find program:\n{script_path}"
            )
            self.home_status.setText("STATUS: PROGRAM NOT FOUND")
            return

        answer = QMessageBox.warning(
            self,
            "RETURN LEFT ARM TO HOME",
            "This command will move the REAL LEFT ARM using backhome.py.\n\n"
            "Command: python3 backhome.py --arm left --duration 5\n\n"
            "Make sure the robot workspace is clear and it is safe to move.\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self._launch_moveit(
            None, "home_process", self.home_status, "BACK HOME LEFT ARM",
            launch_command=f"python3 {script_path} --arm left --duration 5",
            working_directory=script_path.parent
        )

    def stop_csv_player(self):
        process = self.csv_process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            self.csv_status.setText("STATUS: CSV PLAYER IS NOT RUNNING")
            self._set_launch_button_state("csv_process", False)
            return

        if "csv_process" in self._stopping:
            pgid = self._process_groups.get("csv_process")
            self._signal_process_group(pgid, signal.SIGINT, "CSV SERVO PLAYER")
            self.write_terminal(
                "[CSV SERVO PLAYER] Repeated STOP & HOLD signal sent."
            )
            self.csv_stop_button.setEnabled(False)
            QTimer.singleShot(
                15000,
                lambda attr="csv_process", group=pgid:
                    self._csv_stop_timeout(attr, group)
            )
            return

        self._stop_moveit("csv_process")

    def browse_python_file(self):
        """Choose the Python program launched by RUN SELECTED FILE / EXECUTE."""
        start_dir = (
            self.selected_python_path.parent
            if self.selected_python_path
            else Path.home() / "openarmx_ws"
        )
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Python Program",
            str(start_dir),
            "Python files (*.py);;All files (*)"
        )
        if not filename:
            return

        selected = Path(filename).expanduser().resolve()
        if not selected.is_file() or selected.suffix.lower() != ".py":
            QMessageBox.warning(
                self,
                "Invalid Python Program",
                "Please select an existing .py file."
            )
            return

        self.selected_python_path = selected
        self.python_file_label.setText(str(selected))
        self.write_terminal(
            f"Selected Python program: {selected}",
            "CSV SERVO PLAYER"
        )

    def _selected_python_program(self):
        """Return the currently selected script or display a useful error."""
        script_path = Path(self.selected_python_path).expanduser()
        if not script_path.is_file():
            QMessageBox.critical(
                self,
                "Python Program Not Found",
                f"Cannot find selected Python program:\n{script_path}"
            )
            self.csv_status.setText("STATUS: PYTHON PROGRAM NOT FOUND")
            return None
        if script_path.suffix.lower() != ".py":
            QMessageBox.critical(
                self,
                "Invalid Python Program",
                "The selected file must have a .py extension."
            )
            return None
        return script_path.resolve()

    def _launch_selected_python(self, execute_on_robot=False):
        """Launch the selected script through the existing managed process group."""
        if (
            self.csv_process is not None
            and self.csv_process.state() != QProcess.ProcessState.NotRunning
        ):
            self.stop_csv_player()
            return

        script_path = self._selected_python_program()
        if script_path is None:
            return

        # Preserve the original CSV Servo Player command-line convention.
        # Other Python files are launched exactly as selected, with no
        # unexpected arguments appended.
        arguments = []
        if (
            execute_on_robot
            and script_path.name == "openarmx_csv_servo_player.py"
        ):
            try:
                source = script_path.read_text(encoding="utf-8")
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "Cannot Verify CSV Player",
                    f"Cannot read selected player source:\n{script_path}\n\n{exc}"
                )
                return

            if (
                "cancel_goal_async()" not in source
                or "signal.signal(signal.SIGINT" not in source
            ):
                QMessageBox.critical(
                    self,
                    "CSV Player Requires STOP & HOLD Update",
                    "Real execution of the original CSV Servo Player is blocked "
                    "because its source does not contain the expected controlled "
                    "trajectory-cancellation and SIGINT handling."
                )
                self.csv_status.setText(
                    "STATUS: UPDATE CSV PLAYER FOR SAFE STOP"
                )
                return

            arguments.append("--execute")

        mode = (
            "PYTHON EXECUTE"
            if execute_on_robot
            else "PYTHON RUN"
        )

        if execute_on_robot:
            answer = QMessageBox.warning(
                self,
                "PYTHON PROGRAM EXECUTION",
                "The selected Python program will be executed.\n\n"
                f"PROGRAM:\n{script_path}\n\n"
                "If this program commands the real robot, the robot may move.\n\n"
                "STOP & HOLD sends SIGINT to the managed process group. "
                "A selected custom script must implement its own safe "
                "SIGINT / trajectory-cancellation handling; the Control "
                "Station cannot guarantee that an arbitrary script will "
                "stop the robot safely.\n\n"
                "Confirm the robot workspace is clear. Continue?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        command = " ".join(
            [shlex.quote(sys.executable), shlex.quote(str(script_path))]
            + [shlex.quote(arg) for arg in arguments]
        )

        self._active_csv_mode = mode
        self._launch_moveit(
            None,
            "csv_process",
            self.csv_status,
            self._active_csv_mode,
            launch_command=command,
            working_directory=script_path.parent
        )

    def start_csv_dry_run(self):
        self._launch_selected_python(execute_on_robot=False)

    def start_csv_execute(self):
        self._launch_selected_python(execute_on_robot=True)

    def start_simulation(self):
        self._launch_moveit(
            "run_bimanual_moveit_sim.sh", "sim_process",
            self.sim_status, "SIMULATION"
        )

    def start_left_servo(self):
        self._launch_moveit(
            None, "servo_process", self.servo_status, "LEFT SERVO",
            launch_command="ros2 launch openarmx_bimanual_moveit_config left_servo.launch.py",
            working_directory=Path.home() / "openarmx_ws"
        )

    def start_real_robot(self):
        if self.real_process is not None and self.real_process.state() != QProcess.ProcessState.NotRunning:
            self._stop_moveit("real_process")
            return

        answer = QMessageBox.warning(
            self,
            "REAL ROBOT START",
            "This will start MoveIt 2 with the real robot CAN hardware interface.\n\n"
            "Make sure the robot area is clear and both CAN interfaces are correctly connected.\n\n"
            "Do you want to continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self._launch_moveit(
            "run_bimanual_moveit_with_can2.0.sh", "real_process",
            self.real_status, "REAL ROBOT"
        )


# ============================================================
# CSV SERVO PLAYER CONFIGURATION DIALOG
# ============================================================

class PlayerConfigDialog(QDialog):
    JOINT_NAMES = [f"openarmx_left_joint{i}" for i in range(1, 8)]
    # UI metadata only. Actual values always come from the JSON file.
    SCALAR_FIELDS = [
        ("joint_limit_margin", "Joint limit margin", 0.0, 0.2, 0.001, " rad", 3),
        ("limit_replan_attempts", "Limit replan attempts", 1, 500, 1, "", 0),
        ("position_tolerance", "Position tolerance", 0.00001, 0.5, 0.001, " m", 3),
        ("orientation_tolerance", "Orientation tolerance", 0.00001, math.pi, 0.01, " rad", 3),
        ("servo_rate", "Servo rate", 1.0, 500.0, 1.0, " Hz", 3),
        ("servo_linear_gain", "Servo linear gain", 0.0, 10.0, 0.05, "", 3),
        ("servo_angular_gain", "Servo angular gain", 0.0, 10.0, 0.05, "", 3),
        ("max_linear_speed", "Maximum linear speed", 0.0001, 1.0, 0.001, " m/s", 3),
        ("max_angular_speed", "Maximum angular speed", 0.0001, 10.0, 0.001, " rad/s", 3),
        ("cartesian_max_step", "Cartesian max step", 0.00001, 0.1, 0.0001, " m", 3),
        ("cartesian_min_fraction", "Cartesian min fraction", 0.00001, 1.0, 0.001, "", 3),
        ("max_csv_jump", "Maximum CSV jump", 0.00001, 10.0, 0.001, " m", 3),
        ("max_correction_time", "Maximum correction time", 0.001, 120.0, 0.1, " s", 3),
        ("max_linear_acceleration", "Maximum linear acceleration", 0.00001, 10.0, 0.001, " m/s²", 3),
        ("max_angular_acceleration", "Maximum angular acceleration", 0.00001, 50.0, 0.01, " rad/s²", 3),
        ("servo_log_period", "Servo log period", 0.001, 10.0, 0.01, " s", 3),
        ("command_tf_cache_period", "Command TF cache period", 0.001, 10.0, 0.01, " s", 3),
        ("max_feedback_age", "Maximum feedback age", 0.001, 10.0, 0.01, " s", 3),
    ]

    def __init__(self, config, config_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OPENARMX CSV SERVO PLAYER CONFIGURATION")
        self.resize(760, 760)
        self.scalar_widgets = {}
        self.limit_widgets = {}
        self.limit_detour_distances = [float(v) for v in config["limit_detour_distances"]]

        root = QVBoxLayout(self)
        path_label = QLabel(f"CONFIG FILE: {config_path}")
        path_label.setWordWrap(True)
        root.addWidget(path_label)

        form = QFormLayout()
        for key, label, minimum, maximum, step, suffix, decimals in self.SCALAR_FIELDS:
            if key == "limit_replan_attempts":
                widget = QSpinBox()
                widget.setRange(int(minimum), int(maximum))
                widget.setSingleStep(int(step))
            else:
                widget = QDoubleSpinBox()
                widget.setDecimals(decimals)
                widget.setRange(float(minimum), float(maximum))
                widget.setSingleStep(float(step))
                widget.setSuffix(suffix)
                widget.setKeyboardTracking(False)
            widget.setValue(config[key])
            self.scalar_widgets[key] = widget
            form.addRow(label, widget)
        root.addLayout(form)

        detour_label = QLabel(
            "Limit detour distances (m): " +
            ", ".join(f"{v:.3f}" for v in self.limit_detour_distances)
        )
        detour_label.setObjectName("Dim")
        root.addWidget(detour_label)

        limits_label = QLabel("LEFT ARM JOINT LIMITS  /  RADIANS")
        limits_label.setStyleSheet("font-weight:bold; color:#42D9FF; padding-top:8px;")
        root.addWidget(limits_label)
        self.limit_table = QTableWidget(7, 3)
        self.limit_table.setHorizontalHeaderLabels(["JOINT", "PHYSICAL LOWER", "PHYSICAL UPPER"])
        self.limit_table.verticalHeader().setVisible(False)
        self.limit_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.limit_table.setMinimumHeight(250)
        for row, name in enumerate(self.JOINT_NAMES):
            self.limit_table.setItem(row, 0, QTableWidgetItem(name))
            low, high = config["joint_limits"][name]
            for col, value in ((1, low), (2, high)):
                spin = QDoubleSpinBox()
                spin.setDecimals(5)
                spin.setRange(-10.0, 10.0)
                spin.setSingleStep(0.01)
                spin.setKeyboardTracking(False)
                spin.setValue(float(value))
                self.limit_table.setCellWidget(row, col, spin)
                self.limit_widgets[(name, col)] = spin
        root.addWidget(self.limit_table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.confirm_save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def confirm_save(self):
        answer = QMessageBox.question(
            self,
            "Confirm Player Configuration Changes",
            "You are about to save these Player settings to the JSON configuration file.\\n\\n"
            "Incorrect values can change robot motion, speed, tolerance, or joint-limit "
            "behavior on the next launch.\\n\\n"
            "Have you checked every value and do you want to save these changes?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.accept()

    def get_config(self):
        result = {}
        for key, widget in self.scalar_widgets.items():
            result[key] = int(widget.value()) if key == "limit_replan_attempts" else float(widget.value())
        result["joint_limits"] = {}
        for name in self.JOINT_NAMES:
            result["joint_limits"][name] = [
                float(self.limit_widgets[(name, 1)].value()),
                float(self.limit_widgets[(name, 2)].value()),
            ]
        # Preserve the JSON list-valued detour setting when saving the dialog.
        result["limit_detour_distances"] = list(self.limit_detour_distances)
        return result


# ============================================================
