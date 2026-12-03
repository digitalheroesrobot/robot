"""Device discovery and CAN interface configuration page."""

from PySide6.QtCore import QThread, Signal

from ..common import (
    json,
    os,
    re,
    shlex,
    signal,
    shutil,
    subprocess,
    sys,
    Path,
    QScrollArea,
    QTimer,
    QProcess,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    Qt,
    QLabel,
    QPushButton,
    QMessageBox,
    COLORS,
    HUDPanel,
    EmbeddedTerminal,
    start_embedded_command,
    stop_terminal_process_group,
)

# PAGE 01 - DEVICE CONNECTION
# ============================================================

class DeviceStatusWorker(QThread):
    """Run USB and CAN inspection away from the GUI thread."""

    finished_status = Signal(object)

    def run(self):
        usb_count, usb_info = DevicePage.detect_peak_usb()
        interfaces = {name: DevicePage.inspect_can_interface(name) for name in ("can0", "can1")}
        self.finished_status.emit({"usb_count": usb_count, "usb_info": usb_info, "interfaces": interfaces})


class MotorStartupWorker(QThread):
    """Verify motor communication or execute the approved factory-zero sequence."""

    HOME_DURATION_SECONDS = 30.0
    HOME_COMMAND_HZ = 50
    HOME_KP = 10.0
    HOME_KD = 1.0

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.success = False
        self.message = ""

    def _move_fourteen_joints_smoothly_to_zero(self, arms):
        """Execute homing while recording commands, timing, and motor feedback."""
        import csv
        import math
        import time
        from datetime import datetime

        duration = self.HOME_DURATION_SECONDS
        frequency = self.HOME_COMMAND_HZ
        steps = int(duration * frequency)
        joints = []

        # Save diagnostics in the workspace log directory.
        log_dir = Path.home() / "openarmx_ws" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = log_dir / f"motor_zero_{stamp}.csv"
        png_path = log_dir / f"motor_zero_{stamp}.png"
        self.diagnostics_path = str(csv_path)

        # Read and validate every starting position before sending any motion.
        for arm_name, arm in arms:
            for motor_id in range(1, 8):
                status = arm.get_status(motor_id, timeout=0.5)
                if not status or "angle" not in status:
                    raise RuntimeError(
                        f"Cannot read {arm_name} arm motor {motor_id}; "
                        "smooth homing was cancelled before motion."
                    )

                start_position = float(status["angle"])
                if not math.isfinite(start_position):
                    raise RuntimeError(
                        f"Invalid position from {arm_name} arm motor {motor_id}."
                    )

                limits = arm.get_motor_limits(motor_id)
                p_min = float(limits["P_MIN"])
                p_max = float(limits["P_MAX"])
                v_min = float(limits["V_MIN"])
                v_max = float(limits["V_MAX"])
                if not (p_min <= start_position <= p_max and p_min <= 0.0 <= p_max):
                    raise RuntimeError(
                        f"{arm_name} arm motor {motor_id} position is outside "
                        "the configured position limits; homing was cancelled."
                    )

                peak_velocity = 1.875 * abs(start_position) / duration
                if peak_velocity > min(abs(v_min), abs(v_max)):
                    raise RuntimeError(
                        f"{arm_name} arm motor {motor_id} needs up to "
                        f"{peak_velocity:.3f} rad/s, exceeding its configured "
                        "velocity limit; 30-second homing was cancelled."
                    )

                joints.append({
                    "arm_name": arm_name,
                    "arm": arm,
                    "motor_id": motor_id,
                    "start_position": start_position,
                })

        fields = [
            "wall_time", "step", "scheduled_elapsed_s", "actual_elapsed_s",
            "arm", "motor_id", "start_position_rad", "target_position_rad",
            "target_velocity_rad_s", "command_send_interval_ms",
            "feedback_elapsed_s", "feedback_angle_rad",
            "feedback_velocity_rad_s", "feedback_error",
        ]
        rows = []
        last_send_by_joint = {}
        start_time = time.perf_counter()
        previous_send_time = None
        actual_elapsed_values = []

        try:
            for step in range(steps + 1):
                scheduled_elapsed = min(step / frequency, duration)
                s = scheduled_elapsed / duration
                smooth = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                smooth_velocity = (
                    30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4
                ) / duration

                row_indexes = {}
                for joint in joints:
                    arm_name = joint["arm_name"]
                    arm = joint["arm"]
                    motor_id = joint["motor_id"]
                    start_position = joint["start_position"]
                    target_position = start_position * (1.0 - smooth)
                    target_velocity = -start_position * smooth_velocity

                    send_time = time.perf_counter()
                    actual_elapsed = send_time - start_time
                    actual_elapsed_values.append(actual_elapsed)
                    joint_key = (arm_name, motor_id)
                    prior_send = last_send_by_joint.get(joint_key)
                    send_interval_ms = (
                        (send_time - prior_send) * 1000.0
                        if prior_send is not None else None
                    )
                    last_send_by_joint[joint_key] = send_time

                    result = arm.move_joint_mit(
                        motor_id,
                        position=target_position,
                        velocity=target_velocity,
                        torque=0.0,
                        kp=self.HOME_KP,
                        kd=self.HOME_KD,
                        wait_response=False,
                        verbose=False,
                    )
                    if result != 0:
                        raise RuntimeError(
                            f"MIT command failed on {arm_name} arm motor {motor_id} "
                            f"at {actual_elapsed:.2f} seconds (state={result})."
                        )

                    row = {
                        "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                        "step": step,
                        "scheduled_elapsed_s": f"{scheduled_elapsed:.6f}",
                        "actual_elapsed_s": f"{actual_elapsed:.6f}",
                        "arm": arm_name,
                        "motor_id": motor_id,
                        "start_position_rad": f"{start_position:.8f}",
                        "target_position_rad": f"{target_position:.8f}",
                        "target_velocity_rad_s": f"{target_velocity:.8f}",
                        "command_send_interval_ms": (
                            f"{send_interval_ms:.3f}"
                            if send_interval_ms is not None else ""
                        ),
                        "feedback_elapsed_s": "",
                        "feedback_angle_rad": "",
                        "feedback_velocity_rad_s": "",
                        "feedback_error": "",
                    }
                    row_indexes[joint_key] = len(rows)
                    rows.append(row)

                # Poll one joint per control cycle, rotating across all 14 joints.
                # This limits feedback traffic while still sampling every joint
                # repeatedly. The measured command intervals expose any polling delay.
                sample_index = step % len(joints)
                sampled_joint = joints[sample_index]
                sampled_key = (
                    sampled_joint["arm_name"], sampled_joint["motor_id"]
                )
                try:
                    feedback = sampled_joint["arm"].get_status(
                        sampled_joint["motor_id"], timeout=0.005
                    )
                    feedback_row = rows[row_indexes[sampled_key]]
                    feedback_row["feedback_elapsed_s"] = (
                        f"{time.perf_counter() - start_time:.6f}"
                    )
                    if feedback and "angle" in feedback:
                        feedback_row["feedback_angle_rad"] = (
                            f"{float(feedback['angle']):.8f}"
                        )
                        if "velocity" in feedback:
                            feedback_row["feedback_velocity_rad_s"] = (
                                f"{float(feedback['velocity']):.8f}"
                            )
                    else:
                        feedback_row["feedback_error"] = "No status response"
                except Exception as exc:
                    rows[row_indexes[sampled_key]]["feedback_error"] = str(exc)

                if step < steps:
                    next_deadline = start_time + (step + 1) / frequency
                    remaining = next_deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
        finally:
            # Preserve the CSV even if a command or feedback operation fails.
            with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            # A missing matplotlib installation must never interrupt homing.
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(15, 1, figsize=(14, 30), sharex=True)
                for index, joint in enumerate(joints):
                    ax = axes[index]
                    selected = [
                        row for row in rows
                        if row["arm"] == joint["arm_name"]
                        and int(row["motor_id"]) == joint["motor_id"]
                    ]
                    target_t = [float(row["actual_elapsed_s"]) for row in selected]
                    target_q = [float(row["target_position_rad"]) for row in selected]
                    feedback = [
                        row for row in selected if row["feedback_angle_rad"] != ""
                    ]
                    feedback_t = [float(row["feedback_elapsed_s"]) for row in feedback]
                    feedback_q = [float(row["feedback_angle_rad"]) for row in feedback]
                    label = f"{joint['arm_name'].upper()} ID {joint['motor_id']}"
                    ax.plot(target_t, target_q, label="Target")
                    if feedback:
                        ax.plot(feedback_t, feedback_q, ".", markersize=2, label="Actual")
                    ax.set_ylabel(f"{label}\nrad")
                    ax.grid(True, alpha=0.3)
                    if index == 0:
                        ax.legend(loc="upper right")
                timing_ax = axes[14]
                send_intervals = [
                    (float(row["actual_elapsed_s"]), float(row["command_send_interval_ms"]))
                    for row in rows if row["command_send_interval_ms"] != ""
                ]
                if send_intervals:
                    timing_ax.plot(
                        [item[0] for item in send_intervals],
                        [item[1] for item in send_intervals],
                        linewidth=0.7,
                    )
                timing_ax.axhline(1000.0 / frequency, linestyle="--", label="20 ms target")
                timing_ax.set_ylabel("Send interval\nms")
                timing_ax.set_xlabel("Elapsed time (s)")
                timing_ax.grid(True, alpha=0.3)
                timing_ax.legend(loc="upper right")
                fig.suptitle("Motor Zero: Target vs Feedback and CAN Command Timing")
                fig.tight_layout()
                fig.savefig(png_path, dpi=130)
                plt.close(fig)
                self.diagnostics_plot_path = str(png_path)
            except Exception as exc:
                self.diagnostics_plot_path = ""
                self.diagnostics_plot_error = str(exc)

        return len(joints), str(csv_path), getattr(self, "diagnostics_plot_path", "")

    def run(self):
        robot = None
        arms = []
        original_motor_ids = []
        try:
            from openarmx_arm_driver import Robot

            robot = Robot(right_can_channel="can0", left_can_channel="can1")
            right_arm = getattr(robot, "right_arm", None)
            left_arm = getattr(robot, "left_arm", None)
            if (
                right_arm is None or left_arm is None
                or not hasattr(right_arm, "motor_ids")
                or not hasattr(left_arm, "motor_ids")
            ):
                raise RuntimeError(
                    "Cannot verify both arm motor lists; startup motion was blocked."
                )

            arms = [("right", right_arm), ("left", left_arm)]
            original_motor_ids = [(arm, list(arm.motor_ids)) for _, arm in arms]

            # The gripper is ID 8 on both arms. Restrict every Robot-level
            # mode/enable/disable operation to the 14 arm joints only.
            for _, arm in arms:
                arm.motor_ids = list(range(1, 8))
                if list(arm.motor_ids) != list(range(1, 8)):
                    raise RuntimeError(
                        "Could not safely restrict both arms to motor IDs 1-7."
                    )

            if self.task == "check":
                failures = []
                for arm_name, arm in arms:
                    for motor_id in range(1, 8):
                        try:
                            if not arm.get_status(motor_id):
                                failures.append(f"{arm_name} motor {motor_id}")
                        except Exception as exc:
                            failures.append(f"{arm_name} motor {motor_id}: {exc}")
                if failures:
                    raise RuntimeError(
                        "Motor communication is not ready: " + ", ".join(failures)
                    )
                self.success = True
                self.message = "All 14 arm joints responded (right 1-7, left 1-7; grippers excluded)."
                return

            if self.task != "go_home":
                raise RuntimeError(f"Unknown motor startup task: {self.task}")

            def progress_callback(*_args, **_kwargs):
                pass

            mode_results = robot.set_mode_all(
                "mit", verbose=True, progress_callback=progress_callback
            )
            mode_failed = mode_results["summary"]["failed"]
            if mode_failed:
                raise RuntimeError(
                    f"MIT mode setup failed on {mode_failed} motor(s); no homing motion was sent."
                )

            enable_results = robot.enable_all(
                verbose=True, progress_callback=progress_callback
            )
            enable_failed = enable_results["summary"]["failed"]
            if enable_failed:
                raise RuntimeError(
                    f"Motor enable failed on {enable_failed} motor(s); homing motion was cancelled."
                )

            moved_joints, diagnostics_csv, diagnostics_png = self._move_fourteen_joints_smoothly_to_zero(arms)

            disable_results = robot.disable_all(
                verbose=True, timeout=2.0,
                progress_callback=progress_callback
            )
            disable_failed = disable_results["summary"]["failed"]
            if disable_failed:
                raise RuntimeError(
                    f"Arms reached zero, but {disable_failed} motor(s) "
                    "could not release holding torque."
                )

            self.success = True
            self.message = (
                f"Smooth {self.HOME_DURATION_SECONDS:.1f}-second zero motion "
                f"completed on {moved_joints} joints; both grippers (ID 8) "
                "were excluded and holding torque was released. "
                f"CSV: {diagnostics_csv}. "
                + (f"Graph: {diagnostics_png}." if diagnostics_png else "Graph unavailable; CSV was saved.")
            )
        except Exception as exc:
            self.success = False
            self.message = str(exc)
            diagnostics_path = getattr(self, "diagnostics_path", "")
            if diagnostics_path:
                self.message += f"\\nDiagnostic CSV (partial run): {diagnostics_path}"
        finally:
            if robot is not None:
                try:
                    robot.shutdown()
                except Exception:
                    pass
            for arm, motor_ids in original_motor_ids:
                arm.motor_ids = motor_ids


class DevicePage(QWidget):
    PEAK_USB_ID = "0c72:0012"
    REQUIRED_USB_COUNT = 1
    CAN_BITRATE = 1000000

    def __init__(self, log_callback=None):
        super().__init__()
        self.log_callback = log_callback or (lambda message: None)
        self.can_process = None
        self.can_pid_file = None
        self.can_exit_file = None
        self.can_widgets = {}
        self.status_worker = None
        self.last_usb_count = None
        self.last_usb_info = []
        self.can_command_exit_code = None
        self.can_ready = False
        self.auto_retry_blocked = False
        self.auto_retry_delay_ms = 3000
        self.last_connection_error = None
        self.motor_process = None
        self.motor_pid_file = None
        self.motor_manager_process = None
        self.motor_manager_pid_file = None
        self.motor_startup_worker = None
        self._motor_check_pending = False
        self._startup_home_prompted = False
        self._home_in_progress = False
        self._last_motor_check_error = None
        self._motor_calibration_guard = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        main = QVBoxLayout(content)
        main.setContentsMargins(12, 12, 12, 12)
        main.setSpacing(10)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        # Operator-first connection diagram: one physical USB converter,
        # with two independent CAN channels branching from the same device.
        connection_panel = HUDPanel("CONNECTION STATUS")
        visual_layout = QVBoxLayout()
        visual_layout.setSpacing(12)

        adapter_card = QFrame()
        adapter_card.setStyleSheet(
            "QFrame { background: #101a22; border: 1px solid #2d4654; border-radius: 8px; }"
        )
        adapter_row = QHBoxLayout(adapter_card)
        adapter_row.setContentsMargins(18, 12, 18, 12)
        adapter_row.setSpacing(16)

        self.usb_icon = QLabel("USB")
        self.usb_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.usb_icon.setFixedSize(62, 48)
        self.usb_icon.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 2px solid {COLORS['cyan']}; "
            "border-radius: 6px; font-size: 18px; font-weight: bold;"
        )
        adapter_row.addWidget(self.usb_icon)

        adapter_identity = QVBoxLayout()
        adapter_title = QLabel("DUAL-CAN FD ADAPTER")
        adapter_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #e6edf3;")
        adapter_subtitle = QLabel("1 USB CONNECTION  →  2 CAN CHANNELS")
        adapter_subtitle.setObjectName("Dim")
        adapter_identity.addWidget(adapter_title)
        adapter_identity.addWidget(adapter_subtitle)
        adapter_row.addLayout(adapter_identity, 1)

        self.usb_status = QLabel("CHECKING...")
        self.usb_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.usb_status.setStyleSheet(
            f"color: {COLORS['dim']}; font-size: 17px; font-weight: bold;"
        )
        adapter_row.addWidget(self.usb_status)
        visual_layout.addWidget(adapter_card)

        branch = QLabel("┌───────────────────────┴───────────────────────┐")
        branch.setAlignment(Qt.AlignmentFlag.AlignCenter)
        branch.setStyleSheet(f"color: {COLORS['cyan']}; font-size: 18px;")
        visual_layout.addWidget(branch)

        can_grid = QGridLayout()
        can_grid.setSpacing(12)
        can_grid.addWidget(self.create_can_panel("can0", "RIGHT ARM"), 0, 0)
        can_grid.addWidget(self.create_can_panel("can1", "LEFT ARM"), 0, 1)
        visual_layout.addLayout(can_grid)
        connection_panel.add_layout(visual_layout)
        main.addWidget(connection_panel)

        action_panel = HUDPanel("CONNECTION CONTROL")
        self.connect_button = QPushButton("RETRY CONNECTION")
        self.connect_button.setMinimumHeight(48)
        self.connect_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px;"
        )
        self.connect_button.clicked.connect(self.retry_connection)

        self.motor_zero_button = QPushButton("MOTOR ZERO CALIBRATION")
        self.motor_zero_button.setMinimumHeight(48)
        self.motor_zero_button.setStyleSheet(
            f"color: {COLORS['orange']}; border: 1px solid {COLORS['orange']};"
            "font-size: 12px;"
            "QPushButton:disabled { color: #77818B; border: 1px solid #39434D; }"
        )
        self.motor_zero_button.setToolTip(
            "Move both arms to factory zero. Disabled during painting or simulation."
        )
        self.motor_zero_button.clicked.connect(self.manual_motor_zero)

        connection_action_row = QHBoxLayout()
        connection_action_row.setSpacing(10)
        connection_action_row.addWidget(self.connect_button, 1)
        connection_action_row.addWidget(self.motor_zero_button, 1)
        action_panel.add_layout(connection_action_row)

        main.addWidget(action_panel)

        # Launch the original motor dashboard as a separate application.
        self.motor_button = QPushButton("OPEN MOTOR CALIBRATION")
        self.motor_button.setMinimumHeight(46)
        self.motor_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px;"
        )
        self.motor_button.clicked.connect(self.open_motor_calibration)

        # Launch the standalone OpenArmX Motor Manager using its dedicated
        # Miniconda environment, with PYTHONPATH explicitly removed.
        self.motor_manager_button = QPushButton("MOTOR MANAGER")
        self.motor_manager_button.setMinimumHeight(46)
        self.motor_manager_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
            "font-size: 12px;"
        )
        self.motor_manager_button.clicked.connect(self.open_motor_manager)

        # Keep both launcher buttons on the same horizontal row.
        motor_button_row = QHBoxLayout()
        motor_button_row.setSpacing(10)
        motor_button_row.addWidget(self.motor_button, 1)
        motor_button_row.addWidget(self.motor_manager_button, 1)
        main.addLayout(motor_button_row)

        device_terminal_panel = HUDPanel("INTEGRATED DEVICE TERMINAL")
        self.terminal_output = EmbeddedTerminal(self)
        self.terminal_output.setMinimumHeight(150)
        device_terminal_panel.add_widget(self.terminal_output)
        main.addWidget(device_terminal_panel)

        # Monitor hardware continuously; all shell inspection runs in QThread.
        self.auto_retry_timer = QTimer(self)
        self.auto_retry_timer.setSingleShot(True)
        self.auto_retry_timer.timeout.connect(self._run_auto_retry)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh_status)
        self.refresh_timer.start(2000)
        self.motor_guard_timer = QTimer(self)
        self.motor_guard_timer.setInterval(250)
        self.motor_guard_timer.timeout.connect(self._refresh_motor_zero_button)
        self.motor_guard_timer.start()
        self.refresh_status()

    def set_motor_calibration_guard(self, guard_callback):
        """Provide the Painting Work page's live motion/simulation interlock."""
        self._motor_calibration_guard = guard_callback
        self._refresh_motor_zero_button()

    def _motor_calibration_block_reason(self):
        if self._motor_calibration_guard is None:
            return None
        try:
            return self._motor_calibration_guard()
        except Exception as exc:
            return f"Cannot verify painting/simulation state: {exc}"

    def _refresh_motor_zero_button(self):
        if not hasattr(self, "motor_zero_button"):
            return
        blocked_reason = self._motor_calibration_block_reason()
        worker_busy = (
            self.motor_startup_worker is not None
            and self.motor_startup_worker.isRunning()
        )
        enabled = (
            self.can_ready and not worker_busy
            and not self._home_in_progress and not blocked_reason
        )
        self.motor_zero_button.setEnabled(bool(enabled))
        if blocked_reason:
            self.motor_zero_button.setToolTip(
                f"Unavailable while {blocked_reason.lower()}"
            )
        elif not self.can_ready:
            self.motor_zero_button.setToolTip(
                "Connect CAN0 and CAN1 before zero calibration."
            )
        elif worker_busy or self._home_in_progress:
            self.motor_zero_button.setToolTip("Motor initialization is already running.")
        else:
            self.motor_zero_button.setToolTip(
                "Move both arms to factory zero. Motor holding torque is released afterward."
            )

    def manual_motor_zero(self):
        if not self.can_ready:
            QMessageBox.warning(
                self, "CAN CONNECTION REQUIRED",
                "Connect both CAN channels before motor zero calibration."
            )
            return
        blocked_reason = self._motor_calibration_block_reason()
        if blocked_reason:
            QMessageBox.warning(
                self, "MOTOR ZERO CALIBRATION UNAVAILABLE",
                f"Motor zero calibration is disabled because {blocked_reason}."
            )
            self._refresh_motor_zero_button()
            return
        if self.motor_startup_worker is not None and self.motor_startup_worker.isRunning():
            return

        answer = QMessageBox.warning(
            self,
            "MOTOR ZERO CALIBRATION",
            "Move both arms to the factory zero position now?\n\n"
            "Both arms will move. Keep people and objects clear. "
            "After reaching zero, motor holding torque will be released; "
            "the arms may fall under gravity. Securely support both arms "
            "before proceeding.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._start_motor_home()

    def write_terminal(self, message):
        self.log_callback(str(message))
        self.terminal_output.append_output(f"[DEVICE CONNECTION] {message}\n")
        print(f"[DEVICE CONNECTION] {message}", flush=True)

    def open_motor_calibration(self):
        workspace = Path.home() / "openarmx_ws"
        script_path = workspace / "src" / "controlstation" / "motor_calibration.py"
        if not script_path.is_file():
            QMessageBox.critical(
                self,
                "Motor Calibration Not Found",
                f"Cannot find the dashboard file:\n{script_path}"
            )
            self.write_terminal("ERROR: motor_calibration.py was not found.")
            return

        if self.motor_process is not None and self.motor_process.state() != QProcess.ProcessState.NotRunning:
            self.write_terminal("Motor calibration dashboard is already running.")
            return

        try:
            command = (
                "source /opt/ros/humble/setup.bash && "
                f"source {shlex.quote(str(workspace / 'install' / 'setup.bash'))} && "
                f"cd {shlex.quote(str(workspace / 'src' / 'controlstation'))} && "
                f"exec python3 {shlex.quote(str(script_path))}"
            )
            self.motor_process = start_embedded_command(
                self, command, workspace / "src" / "controlstation",
                self.terminal_output, "MOTOR CALIBRATION"
            )
            self.motor_process.start("setsid", ["bash", "-lc", command])
            self.write_terminal(
                f"Motor calibration dashboard launched as a managed child process (PID {self.motor_process.processId()})."
            )
        except Exception as exc:
            self.write_terminal(f"ERROR launching motor calibration dashboard: {exc}")
            QMessageBox.critical(
                self,
                "Motor Calibration Launch Error",
                str(exc)
            )

    def open_motor_manager(self):
        workspace = Path.home() / "openarmx_ws"
        manager_dir = workspace / "src" / "openarmx_motor_manager"
        script_path = manager_dir / "GUI_MultiRobot.py"

        if not script_path.is_file():
            QMessageBox.critical(
                self,
                "Motor Manager Not Found",
                f"Cannot find the Motor Manager script:\n{script_path}"
            )
            self.write_terminal(f"ERROR: GUI_MultiRobot.py not found: {script_path}")
            return

        if self.motor_manager_process is not None and self.motor_manager_process.state() != QProcess.ProcessState.NotRunning:
            self.write_terminal("Motor Manager is already running.")
            return

        try:
            command = (
                "source /opt/ros/humble/setup.bash && "
                f"source {shlex.quote(str(workspace / 'install' / 'setup.bash'))} && "
                f"cd {shlex.quote(str(manager_dir))} && "
                f"exec python3 {shlex.quote(str(script_path))}"
            )
            self.motor_manager_process = start_embedded_command(
                self, command, manager_dir, self.terminal_output, "MOTOR MANAGER"
            )
            self.motor_manager_process.start("setsid", ["bash", "-lc", command])
            self.write_terminal(
                f"Motor Manager launched as a managed child process (PID {self.motor_manager_process.processId()})."
            )
        except Exception as exc:
            self.write_terminal(f"ERROR launching Motor Manager: {exc}")
            QMessageBox.critical(
                self,
                "Motor Manager Launch Error",
                str(exc)
            )

    @staticmethod
    def _led_style(color):
        # Static radial gradients create a polished lens without animation.
        palettes = {
            COLORS["green"]: ("#E4FFF4", "#00FF9C", "#00A96C", "#075B43"),
            COLORS["blue"]: ("#E5F2FF", "#55B5FF", "#1676E8", "#083D83"),
            COLORS["red"]: ("#FFE8EC", "#FF526F", "#D51E43", "#74132A"),
            COLORS["orange"]: ("#FFF2D9", "#FFB547", "#D9790B", "#75400A"),
            COLORS["dead"]: ("#D5D9DC", "#818B94", "#515B64", "#303840"),
        }
        highlight, bright, mid, edge = palettes.get(
            color, ("#DCEAF2", color, color, "#263746")
        )
        return (
            "background: qradialgradient(cx: 0.32, cy: 0.27, radius: 0.92, "
            "fx: 0.32, fy: 0.27, "
            f"stop: 0 {highlight}, stop: 0.20 {bright}, "
            f"stop: 0.66 {mid}, stop: 1 {edge});"
            f"border: 1px solid {edge}; border-radius: 11px;"
        )

    @classmethod
    def create_led(cls, color):
        led = QLabel()
        led.setFixedSize(22, 22)
        led.setStyleSheet(cls._led_style(color))
        return led

    def set_led(self, led, color):
        led.setStyleSheet(self._led_style(color))

    def create_can_panel(self, interface, arm):
        panel = QFrame()
        panel.setStyleSheet(
            "QFrame { background: #101a22; border: 1px solid #2d4654; border-radius: 8px; }"
        )
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        title = QLabel(f"{interface.upper()}  ·  {arm}")
        title.setStyleSheet("color: #dce7ee; font-size: 14px; font-weight: bold;")
        layout.addWidget(title)

        row = QHBoxLayout()
        led = self.create_led(COLORS["dead"])
        led.setFixedSize(22, 22)
        row.addWidget(led)
        status = QLabel("CHECKING...")
        status.setStyleSheet(
            f"color: {COLORS['dim']}; font-size: 17px; font-weight: bold;"
        )
        row.addWidget(status, 1)
        layout.addLayout(row)

        self.can_widgets[interface] = {"led": led, "status": status}
        return panel

    @staticmethod
    def detect_peak_usb():
        lsusb_path = shutil.which("lsusb")
        if not lsusb_path:
            return None, "lsusb command not found (install usbutils)"

        try:
            result = subprocess.run(
                [lsusb_path], capture_output=True, text=True,
                timeout=3.0, check=False
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return None, str(exc)

        if result.returncode != 0:
            return None, result.stderr.strip() or "lsusb failed"

        matches = [
            line.strip() for line in result.stdout.splitlines()
            if DevicePage.PEAK_USB_ID.lower() in line.lower()
        ]
        return len(matches), matches

    @staticmethod
    def inspect_can_interface(interface):
        """Inspect CAN state with JSON parsing and iproute2 text fallback."""
        ip_path = shutil.which("ip")
        if not ip_path:
            return {"exists": False, "up": False, "lower_up": False,
                    "kind": None, "bitrate": None, "can_state": None,
                    "tx_errors": None, "rx_errors": None,
                    "error": "ip command not found"}
        try:
            result = subprocess.run(
                [ip_path, "-details", "-json", "link", "show", "dev", interface],
                capture_output=True, text=True, timeout=3.0, check=False
            )
            if result.returncode != 0:
                return {"exists": False, "up": False, "lower_up": False,
                        "kind": None, "bitrate": None, "can_state": None,
                        "tx_errors": None, "rx_errors": None,
                        "error": result.stderr.strip() or "interface not found"}

            items = json.loads(result.stdout)
            if not items:
                raise ValueError("empty ip link JSON response")
            item = items[0]
            linkinfo = item.get("linkinfo", {}) or {}
            info_data = linkinfo.get("info_data", {}) or {}
            kind = linkinfo.get("info_kind")
            flags = item.get("flags", []) or []
            operstate = str(item.get("operstate", "")).upper()
            bitrate = info_data.get("bitrate")
            can_state = info_data.get("state") or info_data.get("can_state")
            berr = info_data.get("berr_counter", {}) or {}
            tx_errors, rx_errors = berr.get("tx"), berr.get("rx")
            is_up = "UP" in flags or operstate == "UP"
            lower_up = "LOWER_UP" in flags

            if kind == "can" and (bitrate is None or can_state is None or not lower_up):
                text_result = subprocess.run(
                    [ip_path, "-details", "link", "show", "dev", interface],
                    capture_output=True, text=True, timeout=3.0, check=False
                )
                if text_result.returncode == 0:
                    output = text_result.stdout
                    m = re.search(r"\bbitrate\s+(\d+)", output)
                    if bitrate is None and m:
                        bitrate = int(m.group(1))
                    m = re.search(r"\bcan state\s+([A-Z-]+)", output, re.IGNORECASE)
                    if can_state is None and m:
                        can_state = m.group(1).upper()
                    m = re.search(
                        r"berr-counter\s+tx\s+(\d+)\s+rx\s+(\d+)",
                        output, re.IGNORECASE
                    )
                    if m:
                        tx_errors, rx_errors = int(m.group(1)), int(m.group(2))
                    if not lower_up and output.splitlines():
                        lower_up = "LOWER_UP" in output.splitlines()[0]

            return {
                "exists": True, "up": is_up and kind == "can",
                "lower_up": lower_up, "kind": kind,
                "bitrate": int(bitrate) if bitrate is not None else None,
                "can_state": can_state, "tx_errors": tx_errors,
                "rx_errors": rx_errors, "error": None
            }
        except (ValueError, TypeError, json.JSONDecodeError,
                subprocess.TimeoutExpired, OSError) as exc:
            return {"exists": False, "up": False, "lower_up": False,
                    "kind": None, "bitrate": None, "can_state": None,
                    "tx_errors": None, "rx_errors": None,
                    "error": f"cannot inspect CAN interface: {exc}"}

    def set_can_display(self, interface, connected, detail=None, usb_present=False):
        widgets = self.can_widgets[interface]
        if connected:
            color = COLORS["blue"]
            status_text = f"{interface.upper()} CONNECTED"
        elif detail == "CAN CONNECTION / RECOVERY IN PROGRESS":
            color = COLORS["orange"]
            status_text = "CONNECTING..."
        elif usb_present:
            color = COLORS["red"]
            status_text = f"{interface.upper()} NOT CONNECTED"
        else:
            color = COLORS["dead"]
            status_text = "WAITING FOR USB"

        self.set_led(widgets["led"], color)
        widgets["status"].setText(status_text)
        widgets["status"].setStyleSheet(
            f"color: {color}; font-size: 17px; font-weight: bold;"
        )

    def refresh_status(self):
        """Schedule one background status check; never block or overlap the UI."""
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            return
        if self.status_worker is not None and self.status_worker.isRunning():
            return
        worker = DeviceStatusWorker(self)
        worker.finished_status.connect(self.apply_status_result)
        worker.finished.connect(lambda w=worker: self._status_worker_finished(w))
        self.status_worker = worker
        worker.start()

    def _status_worker_finished(self, worker):
        if self.status_worker is worker:
            self.status_worker = None
        worker.deleteLater()

    @staticmethod
    def can_interface_ready(info):
        return (
            info.get("exists") and info.get("up") and info.get("kind") == "can" and
            info.get("bitrate") == DevicePage.CAN_BITRATE and info.get("lower_up") and
            str(info.get("can_state") or "").upper() == "ERROR-ACTIVE"
        )

    def apply_status_result(self, result):
        usb_count, usb_info = result["usb_count"], result["usb_info"]
        interfaces = result["interfaces"]
        self.last_usb_count = usb_count
        self.last_usb_info = usb_info if isinstance(usb_info, list) else []

        if usb_count is None:
            error_text = str(usb_info)
            self.usb_status.setText("USB CHECK ERROR")
            self.usb_status.setStyleSheet(f"color: {COLORS['red']}; font-size: 17px; font-weight: bold;")
            self.usb_icon.setStyleSheet(
                f"color: {COLORS['red']}; border: 2px solid {COLORS['red']}; "
                "border-radius: 6px; font-size: 18px; font-weight: bold;"
            )
            for interface in ("can0", "can1"):
                self.set_can_display(interface, False, "USB CHECK FAILED")
            self.can_ready = False
            self._show_connection_error(f"USB inspection error: {error_text}")
            return

        usb_present = usb_count >= self.REQUIRED_USB_COUNT
        if not usb_present:
            # A physical USB disconnect/reconnect is a new recovery opportunity.
            self.auto_retry_blocked = False
            self.auto_retry_timer.stop()
            self.auto_retry_delay_ms = 3000
        self.usb_status.setText("USB CONNECTED" if usb_present else "USB NOT CONNECTED")
        usb_color = COLORS["green"] if usb_present else COLORS["red"]
        self.usb_status.setStyleSheet(
            f"color: {usb_color}; font-size: 17px; font-weight: bold;"
        )
        self.usb_icon.setStyleSheet(
            f"color: {usb_color}; border: 2px solid {usb_color}; "
            "border-radius: 6px; font-size: 18px; font-weight: bold;"
        )

        for interface in ("can0", "can1"):
            info = interfaces.get(interface, {})
            ready = usb_present and self.can_interface_ready(info)
            state = info.get("can_state") or "UNKNOWN"
            detail = (
                f"CLASSIC CAN | 1 Mbps | LOWER_UP={info.get('lower_up')} | STATE={state}"
                if ready else
                info.get("error") or (
                    f"KIND={info.get('kind')} | UP={info.get('up')} | "
                    f"LOWER_UP={info.get('lower_up')} | BITRATE={info.get('bitrate')} | "
                    f"STATE={state} | TX ERR={info.get('tx_errors')} | RX ERR={info.get('rx_errors')}"
                )
            )
            self.set_can_display(interface, ready, detail, usb_present=usb_present)

        self.can_ready = (
            usb_present and
            all(self.can_interface_ready(interfaces.get(name, {})) for name in ("can0", "can1"))
        )
        if self.can_ready:
            self.last_connection_error = None
            self.auto_retry_timer.stop()
            self.auto_retry_blocked = False
            self.auto_retry_delay_ms = 3000
            self._start_motor_connection_check()
            return

        if not usb_present:
            self._show_connection_error(
                f"USB connection error: USB-CAN FD adapter not detected. Detected count={usb_count}"
            )
            return

        failures = []
        for name in ("can0", "can1"):
            info = interfaces.get(name, {})
            if not self.can_interface_ready(info):
                state = info.get("can_state") or "UNKNOWN"
                failures.append(
                    f"{name}: {info.get('error') or 'CAN not ready'} "
                    f"(state={state}, bitrate={info.get('bitrate')}, "
                    f"LOWER_UP={info.get('lower_up')})"
                )
        message = "CAN communication error: " + " / ".join(failures)
        if self.auto_retry_blocked:
            message += " — Administrator authorization was cancelled or failed. Press RETRY CONNECTION."
        else:
            message += " — Automatic reconnection will be attempted."
        self._show_connection_error(message)
        if not self.auto_retry_blocked:
            self._schedule_auto_retry()

    def _start_motor_connection_check(self):
        """Wait for actual motor replies, then ask once before factory homing."""
        if (
            not self.can_ready or self._startup_home_prompted
            or self._motor_check_pending or self._home_in_progress
            or self._motor_calibration_block_reason()
        ):
            return
        worker = MotorStartupWorker("check")
        self.motor_startup_worker = worker
        self._motor_check_pending = True
        worker.finished.connect(
            lambda w=worker: self._on_motor_startup_worker_finished(w)
        )
        self.write_terminal("CAN links are ready. Verifying actual motor communication...")
        worker.start()

    def _start_motor_home(self):
        if self._home_in_progress:
            return
        blocked_reason = self._motor_calibration_block_reason()
        if not self.can_ready or blocked_reason:
            self._refresh_motor_zero_button()
            QMessageBox.warning(
                self, "MOTOR ZERO CALIBRATION UNAVAILABLE",
                "Motor zero calibration cannot start now. "
                + (blocked_reason or "Both CAN channels must be connected.")
            )
            return
        self._home_in_progress = True
        self._refresh_motor_zero_button()
        worker = MotorStartupWorker("go_home")
        self.motor_startup_worker = worker
        worker.finished.connect(
            lambda w=worker: self._on_motor_startup_worker_finished(w)
        )
        self.write_terminal(
            "Operator approved factory homing. Keep clear of both arms; holding torque "
            "will be released after homing."
        )
        worker.start()

    def _on_motor_startup_worker_finished(self, worker):
        if self.motor_startup_worker is worker:
            self.motor_startup_worker = None
        worker.deleteLater()

        if worker.task == "check":
            self._motor_check_pending = False
            if not worker.success:
                if worker.message != self._last_motor_check_error:
                    self.write_terminal(
                        "Motor communication is not fully ready; checking again: "
                        + worker.message
                    )
                    self._last_motor_check_error = worker.message
                return

            self._last_motor_check_error = None
            if (
                not self.can_ready or self._startup_home_prompted
                or self._motor_calibration_block_reason()
            ):
                return

            self._startup_home_prompted = True
            answer = QMessageBox.question(
                self,
                "MOTOR COMMUNICATION CONFIRMED",
                "Both arms' configured motors are responding.\n\n"
                "Return both arms to the factory zero position now?\n\n"
                "The arms will move. Keep people and objects clear. "
                "After homing, motor holding torque will be released and an arm "
                "may drop under gravity. Securely support the arms before proceeding.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._start_motor_home()
            else:
                self.write_terminal(
                    "Factory homing was declined. No motor motion was commanded."
                )
            return

        self._home_in_progress = False
        self._refresh_motor_zero_button()
        if worker.success:
            self.write_terminal(worker.message)
            QMessageBox.information(
                self, "FACTORY HOMING COMPLETE", worker.message
            )
        else:
            self.write_terminal("FACTORY HOMING FAILED: " + worker.message)
            QMessageBox.critical(
                self, "FACTORY HOMING FAILED", worker.message
            )

    def _show_connection_error(self, message):
        if message != self.last_connection_error:
            self.write_terminal(message)
            self.last_connection_error = message

    def _schedule_auto_retry(self, delay_ms=None):
        if self.can_ready or self.auto_retry_blocked:
            return
        if self.last_usb_count is None or self.last_usb_count < self.REQUIRED_USB_COUNT:
            return
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            return
        if not self.auto_retry_timer.isActive():
            self.auto_retry_timer.start(
                self.auto_retry_delay_ms if delay_ms is None else delay_ms
            )

    def _run_auto_retry(self):
        if self.can_ready or self.auto_retry_blocked:
            return
        if self.status_worker is not None and self.status_worker.isRunning():
            self.auto_retry_timer.start(500)
            return
        self._start_can_configuration(manual=False)

    def retry_connection(self):
        """The single operator action: clear retry lock and request reconnection."""
        self.auto_retry_blocked = False
        self.auto_retry_delay_ms = 3000
        self.auto_retry_timer.stop()
        self._start_can_configuration(manual=True)

    def connect_both_can(self):
        # Backward-compatible slot name for any existing internal callers.
        self.retry_connection()

    def _start_can_configuration(self, manual=False):
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            return
        if self.status_worker is not None and self.status_worker.isRunning():
            if not manual:
                self.auto_retry_timer.start(500)
            return
        if self.last_usb_count is None:
            if manual:
                self._show_connection_error("Checking USB devices. Please wait.")
            self.refresh_status()
            return
        if self.last_usb_count < self.REQUIRED_USB_COUNT:
            self._show_connection_error(
                f"USB connection error: USB-CAN FD adapter not detected. Detected count={self.last_usb_count} "
                "Reconnect the USB adapter; recovery will resume automatically."
            )
            return

        self.auto_retry_timer.stop()
        self.set_can_display("can0", False, "CAN CONNECTION / RECOVERY IN PROGRESS", usb_present=True)
        self.set_can_display("can1", False, "CAN CONNECTION / RECOVERY IN PROGRESS", usb_present=True)
        self.connect_button.setEnabled(False)
        self.connect_button.setText("RECONNECTING...")

        script = r"""
set -e
echo "=== CONFIGURE CAN0 (RIGHT ARM) ==="
ip link set can0 down
ip link set can0 type can bitrate 1000000
ip link set can0 up
echo "=== CONFIGURE CAN1 (LEFT ARM) ==="
ip link set can1 down
ip link set can1 type can bitrate 1000000
ip link set can1 up
echo "CAN0 AND CAN1 COMMANDS COMPLETED"
"""
        try:
            pkexec = shutil.which("pkexec")
            if not pkexec:
                raise RuntimeError("pkexec is required for graphical administrator authorization.")
            command = f"{shlex.quote(pkexec)} bash -lc {shlex.quote(script)}"
            self.can_process = start_embedded_command(
                self, command, Path.home(), self.terminal_output, "CAN AUTO CONNECTION"
            )
            self.can_process.finished.connect(self.on_can_process_finished)
            self.can_process.errorOccurred.connect(self.on_can_process_error)
            self.can_process.start("setsid", ["bash", "-lc", command])
        except Exception as exc:
            self.connect_button.setEnabled(True)
            self.connect_button.setText("RETRY CONNECTION")
            self.can_process = None
            self._show_connection_error(f"CAN connection setup error: {exc}")
            if manual:
                QMessageBox.critical(self, "CAN Connection Error", str(exc))
            else:
                self.auto_retry_delay_ms = min(self.auto_retry_delay_ms * 2, 30000)
                self._schedule_auto_retry(self.auto_retry_delay_ms)

    def on_can_process_finished(self, terminal_exit_code, exit_status):
        self.connect_button.setEnabled(True)
        self.connect_button.setText("RETRY CONNECTION")
        exit_code = (
            terminal_exit_code
            if exit_status == QProcess.ExitStatus.NormalExit else 130
        )
        self.can_process = None
        if exit_code in (126, 127):
            # Do not repeatedly open an administrator dialog after cancellation
            # or when no PolicyKit authentication agent is available.
            self.auto_retry_blocked = True
            self._show_connection_error(
                "Administrator authorization was cancelled or the authorization service is unavailable. "
                "Check the authorization setup, then press RETRY CONNECTION."
            )
        elif exit_code != 0:
            self.auto_retry_delay_ms = min(self.auto_retry_delay_ms * 2, 30000)
            self._show_connection_error(
                f"CAN configuration command failed (exit {exit_code}). {self.auto_retry_delay_ms // 1000} seconds until retry."
            )
        else:
            self.auto_retry_delay_ms = 3000
            self.write_terminal("CAN configuration commands completed. Verifying actual link state.")
        self.refresh_timer.start(2000)
        self.refresh_status()
        if exit_code not in (126, 127) and not self.can_ready:
            self._schedule_auto_retry(self.auto_retry_delay_ms)

    def on_can_process_error(self, error):
        self.connect_button.setEnabled(True)
        self.connect_button.setText("RETRY CONNECTION")
        self.can_process = None
        self.auto_retry_delay_ms = min(self.auto_retry_delay_ms * 2, 30000)
        self._show_connection_error(
            f"CAN connection process error: {error}. Preparing automatic retry."
        )
        self.refresh_timer.start(2000)
        self.refresh_status()
        self._schedule_auto_retry(self.auto_retry_delay_ms)

    def shutdown_all(self):
        """Stop every child application/terminal launched from this page."""
        self.refresh_timer.stop()
        self.auto_retry_timer.stop()
        self.motor_guard_timer.stop()
        if self.motor_startup_worker is not None and self.motor_startup_worker.isRunning():
            if not self.motor_startup_worker.wait(30000):
                raise RuntimeError(
                    "Motor initialization is still active; refusing to close the Control Station."
                )
        if self.status_worker is not None and self.status_worker.isRunning():
            # Each bounded system command can take up to three seconds; wait
            # for the worker before Qt destroys its owning page.
            self.status_worker.wait(16000)
        can_pid = (
            int(self.can_process.processId())
            if self.can_process is not None
            and self.can_process.state() != QProcess.ProcessState.NotRunning else None
        )
        if can_pid and can_pid > 1:
            stop_terminal_process_group(can_pid, graceful_seconds=2.0)
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            self.can_process.waitForFinished(4000)
            if self.can_process.state() != QProcess.ProcessState.NotRunning:
                self.can_process.kill()
                self.can_process.waitForFinished(1500)

        for process in (self.motor_process, self.motor_manager_process):
            if process is None or process.state() == QProcess.ProcessState.NotRunning:
                continue
            pgid = int(process.processId())
            if pgid > 1:
                try:
                    os.killpg(pgid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            if not process.waitForFinished(5000):
                if pgid > 1:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if not process.waitForFinished(1500):
                    if pgid > 1:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.waitForFinished(1000)




# ============================================================
