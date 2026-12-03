"""Painting workspace with tabbed views and isolated robot processes."""

from ..common import (
    COLORS,
    QApplication,
    csv,
    EmbeddedTerminal,
    HUDPanel,
    math,
    os,
    Path,
    QFileDialog,
    QFrame,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProcess,
    QProgressBar,
    QPushButton,
    QScrollArea,
    threading,
    Qt,
    QTimer,
    QTabWidget,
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
from PySide6.QtCore import QSettings


class PaintingWorkPage(QFrame):
    """Three-column workspace with isolated process groups for each job."""

    MOVEIT_DIR = (
        Path.home() / "openarmx_ws" / "src" / "openarmx_ros2"
        / "openarmx_bimanual_moveit_config"
    )
    CONTROL_DIR = Path.home() / "openarmx_ws" / "src" / "openarmx-control"
    PUMP_SIM_DIR = Path.home() / "openarmx_ws" / "src" / "pump_paint_sim"
    PAINT_DIR = CONTROL_DIR / "scripts"
    MONITOR_DIR = CONTROL_DIR / "monitor"
    PAINT_SCRIPTS = {
        "left": "openarmx_csv_tcp_path.py",
        "right": "openarmx_csv_tcp_path_right.py",
        "both": "openarmx_csv_tcp_path_both.py",
    }

    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")

        self.csv_path = None
        self.csv_waypoints = 0
        self.csv_groups = 0
        self.csv_estimated_seconds = 0.0

        self.environment_process = None
        self.monitor_process = None
        self.home_process = None
        self.painting_process = None
        self.visualization_process = None
        self._pending_visualization_csv = None
        self._environment_mode = None
        self._process_groups = {}
        self._registration_attempts = {}
        self._stopping = set()
        self._closing = False
        self._mode_prompt_open = False
        self._painting_cycle_completed = False
        self._joint_telemetry_lock = threading.Lock()
        self._joint_telemetry_stop_event = threading.Event()
        self._joint_telemetry_thread = None
        self._joint_telemetry_data = {
            "positions": {},
            "efforts": {},
            "limits": {},
            "effort_limits": {},
            "last_update": None,
            "status": "STARTING",
        }
        self.joint_position_labels = {}
        self.joint_limit_labels = {}
        self.joint_limit_bars = {}
        self.joint_torque_labels = {}
        self.joint_torque_bars = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self._build_left_sidebar(root)
        self._build_center_workspace(root)
        self._build_right_sidebar(root)

        self._joint_telemetry_timer = QTimer(self)
        self._joint_telemetry_timer.setInterval(150)
        self._joint_telemetry_timer.timeout.connect(
            self._update_joint_telemetry_ui
        )
        self._joint_telemetry_timer.start()
        self._start_joint_telemetry()

        self._refresh_controls()
        self._log("PAINTING WORK PAGE READY")

    @staticmethod
    def _sidebar_scroll_area(panel):
        """Keep sidebar controls reachable on short or low-resolution screens."""
        panel.setMinimumWidth(176)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setWidget(panel)
        scroll.setMinimumWidth(190)
        scroll.setMaximumWidth(250)
        return scroll

    def _build_left_sidebar(self, root):
        panel = HUDPanel("WORKFLOW CONTROL")

        panel.add_widget(QLabel("ARM MODE"))
        self.arm_selector = QComboBox()
        self.arm_selector.addItem("LEFT ARM", "left")
        self.arm_selector.addItem("RIGHT ARM", "right")
        self.arm_selector.addItem("BOTH ARMS", "both")
        self.arm_selector.currentIndexChanged.connect(self._update_csv_summary)
        panel.add_widget(self.arm_selector)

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

        self.paint_button = QPushButton("START PAINTING")
        self.paint_button.setMinimumHeight(58)
        self.paint_button.setStyleSheet(
            f"color: {COLORS['green']}; background: #102017; "
            f"border: 1px solid {COLORS['green']}; font-size: 15px; font-weight: bold;"
            "QPushButton:disabled { color: #77818B; background: #171D23; "
            "border: 1px solid #39434D; }"
        )
        self.paint_button.clicked.connect(self.toggle_painting)
        panel.add_widget(self.paint_button)

        self.stop_paint_button = QPushButton("STOP PAINTING")
        self.stop_paint_button.setMinimumHeight(58)
        self.stop_paint_button.setStyleSheet(
            f"color: {COLORS['orange']}; background: #21170E; "
            f"border: 1px solid {COLORS['orange']}; font-size: 15px; font-weight: bold;"
            "QPushButton:disabled { color: #77818B; background: #171D23; "
            "border: 1px solid #39434D; }"
        )
        self.stop_paint_button.clicked.connect(self.stop_painting)
        panel.add_widget(self.stop_paint_button)

        self.home_button = QPushButton("RETURN TO HOME\n返回原点")
        self.home_button.setMinimumHeight(64)
        self.home_button.setStyleSheet(
            f"color: {COLORS['cyan']}; background: #0B1820; "
            f"border: 1px solid {COLORS['cyan']}; font-size: 15px; font-weight: bold;"
            "QPushButton:disabled { color: #77818B; background: #171D23; "
            "border: 1px solid #39434D; }"
        )
        self.home_button.clicked.connect(self.return_to_home)
        panel.add_widget(self.home_button)

        panel.layout.addStretch(1)
        self.environment_status = QLabel("STATUS: STANDBY")
        self.environment_status.setObjectName("Dim")
        self.environment_status.setWordWrap(True)
        panel.add_widget(self.environment_status)

        root.addWidget(self._sidebar_scroll_area(panel))

    def _build_center_workspace(self, root):
        center = QVBoxLayout()
        center.setSpacing(10)

        self.view_tabs = QTabWidget()
        self.view_tabs.setDocumentMode(True)
        self.view_tabs.setStyleSheet(
            "QTabWidget::pane { background: #070B10; border: 1px solid #20303D; }"
            "QTabBar::tab { background: #111820; color: #87929D; "
            "padding: 9px 18px; border: 1px solid #263542; }"
            "QTabBar::tab:selected { background: #172632; color: #E6F1F7; "
            "border-bottom: 2px solid #42C7F5; }"
        )

        view3d_page = QFrame()
        view3d_layout = QVBoxLayout(view3d_page)
        view3d_layout.setContentsMargins(8, 8, 8, 8)
        self.view3d_placeholder = QLabel(
            "3D VIEWPORT IS RESERVED FOR THE TRAJECTORY PREVIEW."
        )
        self.view3d_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view3d_placeholder.setWordWrap(True)
        self.view3d_placeholder.setStyleSheet(
            "background:#070B10; color:#59616A; border:1px dashed #20303D;"
        )
        view3d_layout.addWidget(self.view3d_placeholder)
        self.view_tabs.addTab(view3d_page, "3D PATH VIEW")

        camera_page = QFrame()
        camera_layout = QVBoxLayout(camera_page)
        camera_layout.setContentsMargins(8, 8, 8, 8)
        self.camera_placeholder = QLabel("CAMERA FEED WILL APPEAR HERE.")
        self.camera_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_placeholder.setStyleSheet(
            "background:#070B10; color:#59616A; border:1px dashed #20303D;"
        )
        camera_layout.addWidget(self.camera_placeholder)
        self.view_tabs.addTab(camera_page, "CAMERA VIEW")
        center.addWidget(self.view_tabs, 1)

        terminal_panel = HUDPanel("PROCESS OUTPUT")
        terminal_actions = QHBoxLayout()
        terminal_actions.setSpacing(6)

        self.copy_terminal_button = QPushButton("COPY OUTPUT")
        self.copy_terminal_button.setMinimumHeight(36)
        self.copy_terminal_button.clicked.connect(self.copy_terminal_output)
        terminal_actions.addWidget(self.copy_terminal_button)

        self.clear_terminal_button = QPushButton("CLEAR")
        self.clear_terminal_button.setMinimumHeight(36)
        self.clear_terminal_button.clicked.connect(self.clear_terminal_output)
        terminal_actions.addWidget(self.clear_terminal_button)
        terminal_actions.addStretch(1)

        terminal_panel.add_layout(terminal_actions)
        self.terminal = EmbeddedTerminal(self)
        self.terminal.setMinimumHeight(90)
        self.terminal.setMaximumHeight(130)
        terminal_panel.add_widget(self.terminal)
        center.addWidget(terminal_panel, 0)

        root.addLayout(center, 1)

    def _build_right_sidebar(self, root):
        panel = HUDPanel("PAINT CONTROL")

        self.painting_status = QLabel("PAINTING READY")
        self.painting_status.setObjectName("Dim")
        self.painting_status.setWordWrap(True)
        panel.add_widget(self.painting_status)

        summary_separator = QFrame()
        summary_separator.setFrameShape(QFrame.Shape.HLine)
        summary_separator.setStyleSheet("color: #20303D;")
        panel.add_widget(summary_separator)

        self.csv_summary = QLabel("TRAJECTORY INFORMATION")
        self.csv_summary.setWordWrap(True)
        self.csv_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        panel.add_widget(self.csv_summary)

        telemetry_separator = QFrame()
        telemetry_separator.setFrameShape(QFrame.Shape.HLine)
        telemetry_separator.setStyleSheet("color: #20303D;")
        panel.add_widget(telemetry_separator)

        self.telemetry_status = QLabel("JOINT FEEDBACK: WAITING FOR ROS 2")
        self.telemetry_status.setObjectName("Dim")
        self.telemetry_status.setWordWrap(True)
        panel.add_widget(self.telemetry_status)

        for arm in ("left", "right"):
            arm_panel = HUDPanel(f"{arm.upper()} ARM  /  LIVE JOINTS")
            for joint_index in range(1, 8):
                joint_name = f"openarmx_{arm}_joint{joint_index}"
                joint_frame = QFrame()
                joint_frame.setStyleSheet(
                    "QFrame { background:#0B1118; border:1px solid #20303D; "
                    "border-radius:4px; }"
                )
                joint_layout = QVBoxLayout(joint_frame)
                joint_layout.setContentsMargins(6, 4, 6, 4)
                joint_layout.setSpacing(2)

                heading = QHBoxLayout()
                name_label = QLabel(f"J{joint_index}")
                name_label.setStyleSheet(
                    f"color:{COLORS['cyan']}; font-weight:bold; border:none;"
                )
                position_label = QLabel("-- rad")
                position_label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                position_label.setStyleSheet("border:none;")
                heading.addWidget(name_label)
                heading.addStretch(1)
                heading.addWidget(position_label)
                joint_layout.addLayout(heading)

                limit_row = QHBoxLayout()
                limit_label = QLabel("LIMIT --")
                limit_label.setMinimumWidth(62)
                limit_label.setStyleSheet("border:none;")
                limit_bar = QProgressBar()
                limit_bar.setRange(0, 100)
                limit_bar.setValue(0)
                limit_bar.setTextVisible(False)
                limit_bar.setFixedHeight(9)
                limit_bar.setStyleSheet(
                    "QProgressBar { background:#17212B; border:0; border-radius:4px; }"
                    "QProgressBar::chunk { background:#42C7F5; border-radius:4px; }"
                )
                limit_row.addWidget(limit_label)
                limit_row.addWidget(limit_bar, 1)
                joint_layout.addLayout(limit_row)

                torque_row = QHBoxLayout()
                torque_label = QLabel("TORQUE --")
                torque_label.setMinimumWidth(112)
                torque_label.setStyleSheet("border:none;")
                torque_bar = QProgressBar()
                torque_bar.setRange(0, 100)
                torque_bar.setValue(0)
                torque_bar.setTextVisible(False)
                torque_bar.setFixedHeight(9)
                torque_bar.setStyleSheet(
                    "QProgressBar { background:#17212B; border:0; border-radius:4px; }"
                    "QProgressBar::chunk { background:#F0A34A; border-radius:4px; }"
                )
                torque_row.addWidget(torque_label)
                torque_row.addWidget(torque_bar, 1)
                joint_layout.addLayout(torque_row)

                arm_panel.add_widget(joint_frame)
                self.joint_position_labels[joint_name] = position_label
                self.joint_limit_labels[joint_name] = limit_label
                self.joint_limit_bars[joint_name] = limit_bar
                self.joint_torque_labels[joint_name] = torque_label
                self.joint_torque_bars[joint_name] = torque_bar

            panel.add_widget(arm_panel)

        panel.layout.addStretch(1)
        root.addWidget(self._sidebar_scroll_area(panel))

    def _start_joint_telemetry(self):
        if self._joint_telemetry_thread is not None:
            return
        self._joint_telemetry_stop_event.clear()
        self._joint_telemetry_thread = threading.Thread(
            target=self._joint_telemetry_loop,
            name="control-station-joint-telemetry",
            daemon=True,
        )
        self._joint_telemetry_thread.start()

    def _joint_telemetry_loop(self):
        """Read both arms from /joint_states and limits from robot_description."""
        node = None
        owns_ros_context = False
        try:
            import xml.etree.ElementTree as ET
            import rclpy
            from sensor_msgs.msg import JointState
            from rcl_interfaces.srv import GetParameters
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

            if not rclpy.ok():
                rclpy.init(args=None)
                owns_ros_context = True

            node = rclpy.create_node("control_station_joint_telemetry")
            joint_names = {
                f"openarmx_{arm}_joint{index}"
                for arm in ("left", "right")
                for index in range(1, 8)
            }

            def joint_state_callback(message):
                positions = {}
                efforts = {}
                for index, name in enumerate(message.name):
                    if name not in joint_names:
                        continue
                    if index < len(message.position):
                        positions[name] = float(message.position[index])
                    if index < len(message.effort):
                        efforts[name] = float(message.effort[index])
                if positions or efforts:
                    with self._joint_telemetry_lock:
                        self._joint_telemetry_data["positions"].update(positions)
                        self._joint_telemetry_data["efforts"].update(efforts)
                        self._joint_telemetry_data["last_update"] = time.monotonic()
                        self._joint_telemetry_data["status"] = "LIVE"

            joint_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
            )
            node.create_subscription(
                JointState, "/joint_states", joint_state_callback, joint_qos
            )
            parameter_client = node.create_client(
                GetParameters, "/robot_state_publisher/get_parameters"
            )
            limits_loaded = False
            next_limit_attempt = 0.0
            with self._joint_telemetry_lock:
                self._joint_telemetry_data["status"] = "WAITING FOR JOINT STATES"

            while not self._joint_telemetry_stop_event.is_set() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.10)
                if limits_loaded or time.monotonic() < next_limit_attempt:
                    continue
                next_limit_attempt = time.monotonic() + 5.0
                if not parameter_client.wait_for_service(timeout_sec=0.2):
                    with self._joint_telemetry_lock:
                        self._joint_telemetry_data["status"] = "WAITING FOR ROBOT DESCRIPTION"
                    continue

                request = GetParameters.Request()
                request.names = ["robot_description"]
                future = parameter_client.call_async(request)
                rclpy.spin_until_future_complete(node, future, timeout_sec=1.5)
                if not future.done() or not future.result() or not future.result().values:
                    continue

                description = future.result().values[0].string_value
                try:
                    root = ET.fromstring(description)
                    limits = {}
                    effort_limits = {}
                    for joint in root.findall("joint"):
                        name = joint.get("name")
                        if name not in joint_names:
                            continue
                        limit = joint.find("limit")
                        if limit is None:
                            limits[name] = ("N/A", "N/A")
                            effort_limits[name] = 10.0
                            continue
                        lower, upper = limit.get("lower"), limit.get("upper")
                        limits[name] = (
                            (float(lower), float(upper))
                            if lower is not None and upper is not None
                            else ("CONT", "CONT")
                        )
                        effort = limit.get("effort")
                        effort_limits[name] = float(effort) if effort else 10.0
                    if limits:
                        with self._joint_telemetry_lock:
                            self._joint_telemetry_data["limits"] = limits
                            self._joint_telemetry_data["effort_limits"] = effort_limits
                            self._joint_telemetry_data["status"] = "LIMITS LOADED"
                        limits_loaded = True
                except (ET.ParseError, TypeError, ValueError):
                    with self._joint_telemetry_lock:
                        self._joint_telemetry_data["status"] = "URDF LIMIT PARSE ERROR"

        except Exception as exc:
            with self._joint_telemetry_lock:
                self._joint_telemetry_data["status"] = f"ROS TELEMETRY ERROR: {exc}"
        finally:
            if node is not None:
                try:
                    node.destroy_node()
                except Exception:
                    pass
            if owns_ros_context:
                try:
                    import rclpy
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception:
                    pass

    def _update_joint_telemetry_ui(self):
        with self._joint_telemetry_lock:
            snapshot = {
                "positions": dict(self._joint_telemetry_data["positions"]),
                "efforts": dict(self._joint_telemetry_data["efforts"]),
                "limits": dict(self._joint_telemetry_data["limits"]),
                "effort_limits": dict(self._joint_telemetry_data["effort_limits"]),
                "last_update": self._joint_telemetry_data["last_update"],
                "status": self._joint_telemetry_data["status"],
            }

        last_update = snapshot["last_update"]
        if last_update is not None and time.monotonic() - last_update < 1.5:
            self.telemetry_status.setText("JOINT FEEDBACK: LIVE")
        elif last_update is not None:
            self.telemetry_status.setText("JOINT FEEDBACK: STALE")
        else:
            self.telemetry_status.setText("JOINT FEEDBACK: " + snapshot["status"])

        for name, position_label in self.joint_position_labels.items():
            position = snapshot["positions"].get(name)
            position_label.setText(
                "-- rad" if position is None
                else f"{position:+.3f} rad  ({math.degrees(position):+.1f}°)"
            )

            limits = snapshot["limits"].get(name)
            if (
                position is not None and limits is not None
                and isinstance(limits[0], (int, float))
                and isinstance(limits[1], (int, float))
                and limits[1] > limits[0]
            ):
                lower, upper = limits
                midpoint = (lower + upper) / 2.0
                half_range = (upper - lower) / 2.0
                usage = min(100.0, max(
                    0.0, abs(position - midpoint) / half_range * 100.0
                ))
                self.joint_limit_labels[name].setText(f"LIMIT {usage:.0f}%")
                self.joint_limit_bars[name].setValue(round(usage))
                self.joint_limit_bars[name].setToolTip(
                    f"URDF range: {lower:+.3f} to {upper:+.3f} rad"
                )
            elif limits and limits[0] == "CONT":
                self.joint_limit_labels[name].setText("LIMIT CONT.")
                self.joint_limit_bars[name].setValue(0)
            elif limits:
                self.joint_limit_labels[name].setText("LIMIT N/A")
                self.joint_limit_bars[name].setValue(0)
            else:
                self.joint_limit_labels[name].setText("LIMIT --")
                self.joint_limit_bars[name].setValue(0)

            effort = snapshot["efforts"].get(name)
            effort_limit = snapshot["effort_limits"].get(name, 10.0)
            if effort is None:
                self.joint_torque_labels[name].setText("TORQUE --")
                self.joint_torque_bars[name].setValue(0)
            else:
                load = min(100.0, abs(effort) / max(float(effort_limit), 1e-6) * 100.0)
                self.joint_torque_labels[name].setText(
                    f"{effort:+.2f} Nm  {load:.0f}%"
                )
                self.joint_torque_bars[name].setValue(round(load))

    def copy_terminal_output(self):
        QApplication.clipboard().setText(self.terminal.toPlainText())

    def clear_terminal_output(self):
        self.terminal._raw_lines.clear()
        self.terminal._pending_text = ""
        self.terminal.clear()

    def _log(self, message):
        self.terminal.append_output(str(message) + "\n")
        print("[PAINTING WORK] " + str(message), flush=True)

    @staticmethod
    def _validate_csv(path):
        required = ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")
        groups = {}
        group_times = {}
        timestamps = []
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
                group_times.setdefault(group_id, []).append(values["t"])
                timestamps.append(values["t"])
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
        if all(
            timestamps[index] >= timestamps[index - 1]
            for index in range(1, len(timestamps))
        ):
            estimated_seconds = max(timestamps) - min(timestamps)
        else:
            estimated_seconds = sum(
                max(values) - min(values) for values in group_times.values()
            )
        return total, len(groups), max(0.0, estimated_seconds)

    @staticmethod
    def _format_duration(seconds):
        seconds = max(0, int(round(seconds)))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {seconds:02d}s"
        if minutes:
            return f"{minutes}m {seconds:02d}s"
        return f"{seconds}s"

    def open_csv(self):
        start_dir = self.csv_path.parent if self.csv_path else self.PAINT_DIR
        # Use a non-native dialog so the file grid can be enlarged reliably.
        # Large icon tiles make CSV selection easier on shop-floor touchscreens.
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
        from PySide6.QtWidgets import QFileIconProvider, QListView

        class CsvIconProvider(QFileIconProvider):
            """Provide a clear, consistently large icon for CSV files."""

            def icon(self, info):
                if info.isFile() and info.suffix().lower() == "csv":
                    pixmap = QPixmap(96, 96)
                    pixmap.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(pixmap)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    painter.setPen(QPen(QColor("#39c9e6"), 3))
                    painter.setBrush(QColor("#142a35"))
                    painter.drawRoundedRect(15, 8, 66, 80, 7, 7)
                    painter.setPen(QPen(QColor("#39c9e6"), 2))
                    painter.drawLine(61, 9, 61, 27)
                    painter.drawLine(61, 27, 80, 27)
                    painter.setPen(QColor("#ffffff"))
                    font = painter.font()
                    font.setBold(True)
                    font.setPixelSize(20)
                    painter.setFont(font)
                    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "CSV")
                    painter.end()
                    return QIcon(pixmap)
                return super().icon(info)

        dialog = QFileDialog(self, "LOAD CSV PATH", str(start_dir))
        dialog.setIconProvider(CsvIconProvider(dialog))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        dialog.setNameFilters([
            "CSV files (*.csv)",
            "All files (*)",
        ])
        dialog.selectNameFilter("CSV files (*.csv)")
        dialog.setViewMode(QFileDialog.ViewMode.List)

        # QFileDialog contains more than one QListView. Only change the actual
        # file grid; changing every QListView also breaks the Places sidebar.
        file_view = dialog.findChild(QListView, "listView")
        if file_view is not None:
            file_view.setViewMode(QListView.ViewMode.IconMode)
            file_view.setIconSize(QSize(96, 96))
            file_view.setGridSize(QSize(156, 142))
            file_view.setSpacing(10)
            file_view.setResizeMode(QListView.ResizeMode.Adjust)
            file_view.setMovement(QListView.Movement.Static)

        screen = self.screen()
        if screen is not None:
            area = screen.availableGeometry()
            dialog.resize(
                max(720, int(area.width() * 0.82)),
                max(540, int(area.height() * 0.82)),
            )
        else:
            dialog.resize(1000, 700)

        filename = ""
        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                filename = selected_files[0]
        if not filename:
            return

        path = Path(filename).expanduser().resolve()
        try:
            total, group_count, estimated_seconds = self._validate_csv(path)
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
        self.csv_estimated_seconds = estimated_seconds
        self._update_csv_status()
        self._update_csv_summary()
        self._log(
            f"{translate('CSV LOADED')}: {path} "
            f"({total} {translate('WAYPOINTS')}, {group_count} {translate('GROUPS')})"
        )
        self._start_csv_visualization(path)
        self._refresh_controls()

    def _start_csv_visualization(self, csv_path):
        """Show the selected product and painting path in RViz."""
        csv_path = Path(csv_path).resolve()
        if self._closing:
            return
        if (
            self._process_active("visualization_process")
            or terminal_process_group_exists(
                self._process_groups.get("visualization_process")
            )
            or "visualization_process" in self._stopping
        ):
            self._pending_visualization_csv = csv_path
            self._request_stop("visualization_process")
            return

        run_script = self.PUMP_SIM_DIR / "run.sh"
        if not run_script.is_file():
            QMessageBox.critical(
                self, "VISUALIZATION SCRIPT NOT FOUND",
                f"Cannot find visualization script: {run_script}",
            )
            return

        settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        pose_defaults = {
            "x": 0.12, "y": 0.725, "z": 0.44,
            "roll": 118.83, "pitch": 16.25, "yaw": -93.64,
        }
        pose_values = {
            key: float(settings.value(f"pump_paint_sim/product_pose/{key}", default))
            for key, default in pose_defaults.items()
        }
        pose_arguments = (
            "--product-position "
            + " ".join(shlex.quote(f"{pose_values[key]:.6f}") for key in ("x", "y", "z"))
            + " --product-rpy "
            + " ".join(
                shlex.quote(f"{pose_values[key]:.6f}")
                for key in ("roll", "pitch", "yaw")
            )
        )
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PUMP_SIM_DIR))} && "
            f"exec bash {shlex.quote(str(run_script))} "
            f"{shlex.quote(str(csv_path))} {pose_arguments}"
        )
        self._log(f"Starting RViz trajectory/product visualization: {csv_path}")
        self._launch_managed_process(
            "visualization_process", command, self.PUMP_SIM_DIR,
            "PAINT PATH VISUALIZATION",
        )

    def _update_csv_status(self):
        if self.csv_path is None:
            self.csv_status.setText(translate("NO CSV LOADED"))
            return
        self.csv_status.setText(
            f"{self.csv_path.name}\n{self.csv_waypoints} "
            f"{translate('WAYPOINTS')} / {self.csv_groups} {translate('GROUPS')}"
        )

    def _update_csv_summary(self, *_):
        arm_key = self.arm_selector.currentData()
        arm_label = {
            "left": translate("LEFT ARM"),
            "right": translate("RIGHT ARM"),
            "both": translate("BOTH ARMS"),
        }.get(arm_key, translate("LEFT ARM"))
        if self.csv_path is None:
            filename = translate("NO CSV LOADED")
            waypoints = groups = duration = "—"
        else:
            filename = self.csv_path.name
            waypoints = str(self.csv_waypoints)
            groups = str(self.csv_groups)
            duration = self._format_duration(self.csv_estimated_seconds)
        self.csv_summary.setText(
            f"{translate('ARM MODE')}: {arm_label}\n"
            f"{translate('TRAJECTORY FILE')}: {filename}\n"
            f"{translate('TOTAL WAYPOINTS')}: {waypoints}\n"
            f"{translate('GROUP COUNT')}: {groups}\n"
            f"{translate('ESTIMATED TIME')}: {duration}"
        )

    def retranslate(self):
        self._update_csv_status()
        self._update_csv_summary()
        self._refresh_controls()

    def on_page_activated(self):
        """Ask for the operating mode when the Painting Work page is entered."""
        if (
            self._environment_mode is not None
            or self._process_active("environment_process")
            or terminal_process_group_exists(
                self._process_groups.get("environment_process")
            )
            or self._mode_prompt_open
            or self._closing
        ):
            return

        self._mode_prompt_open = True
        try:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("SELECT ROBOT MODE")
            dialog.setText(
                "Choose the operating mode for this painting session."
            )
            dialog.setInformativeText(
                "The selected MoveIt environment and RViz will start automatically."
            )
            simulation = dialog.addButton(
                "SIMULATION", QMessageBox.ButtonRole.AcceptRole
            )
            real_robot = dialog.addButton(
                "REAL ROBOT", QMessageBox.ButtonRole.AcceptRole
            )
            dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.exec()
            selected = dialog.clickedButton()
        finally:
            self._mode_prompt_open = False

        if selected is simulation:
            self._start_environment("simulation")
        elif selected is real_robot:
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
        if self._process_active("home_process") or terminal_process_group_exists(
            self._process_groups.get("home_process")
        ):
            QMessageBox.warning(
                self, "HOME MOTION IN PROGRESS",
                "Wait for the home motion to finish before starting painting.",
            )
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
        arm_mode = self.arm_selector.currentData()
        script_name = self.PAINT_SCRIPTS.get(arm_mode)
        script_path = self.PAINT_DIR / script_name if script_name else None
        if script_path is None or not script_path.is_file():
            QMessageBox.critical(
                self, "PAINT PROGRAM NOT FOUND",
                f"{translate('Selected arm program is not available yet:')} "
                f"{script_path or arm_mode}",
            )
            return

        if not self.MONITOR_DIR.is_dir():
            QMessageBox.critical(
                self, "MONITOR DIRECTORY NOT FOUND",
                f"{translate('Cannot find directory:')} {self.MONITOR_DIR}",
            )
            return
        monitor_script = self.MONITOR_DIR / "arm_monitor_ui.py"
        if not monitor_script.is_file():
            QMessageBox.critical(
                self, "MONITOR PROGRAM NOT FOUND",
                f"{translate('Cannot find monitor program:')} {monitor_script}",
            )
            return

        monitor_command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.MONITOR_DIR))} && "
            "exec python3 arm_monitor_ui.py"
        )
        if not (
            self._process_active("monitor_process")
            or terminal_process_group_exists(self._process_groups.get("monitor_process"))
        ):
            self._launch_managed_process(
                "monitor_process", monitor_command, self.MONITOR_DIR, "ARM MONITOR"
            )

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            "unset GTK_PATH && "
            f"exec python3 {shlex.quote(script_name)} "
            f"--csv {shlex.quote(str(self.csv_path))}"
        )
        self.painting_status.setText("STATUS: OPENING TERMINAL...")
        self._painting_cycle_completed = False
        self._launch_managed_process(
            "painting_process", command, self.PAINT_DIR, "PAINTING"
        )
        self._refresh_controls()

    def stop_painting(self):
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            self._request_stop("painting_process")

    def return_to_home(self):
        environment_active = (
            self._process_active("environment_process")
            or terminal_process_group_exists(self._process_groups.get("environment_process"))
        )
        if not environment_active or "environment_process" in self._stopping:
            QMessageBox.warning(
                self, "ROBOT ENVIRONMENT REQUIRED",
                "Start the simulation or real robot environment before returning home.",
            )
            return
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            QMessageBox.warning(
                self, "PAINTING IS RUNNING",
                "Stop painting before moving the arm to its home position.",
            )
            return
        if self._process_active("home_process") or "home_process" in self._stopping:
            return

        arm_mode = self.arm_selector.currentData()
        arms = ("left", "right") if arm_mode == "both" else (arm_mode,)
        if self._environment_mode == "real":
            answer = QMessageBox.warning(
                self,
                "REAL ROBOT HOME MOTION",
                f"Move {' and '.join(arms)} arm(s) to the home position? "
                "Confirm the robot workspace is clear.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        commands = " && ".join(
            f"python3 backhome.py --arm {arm} --duration 5"
            for arm in arms
        )
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            f"{commands}"
        )
        self._launch_managed_process(
            "home_process", command, self.PAINT_DIR, "RETURN TO HOME"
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
            self._painting_cycle_completed = True
            self.painting_status.setText("PAINTING READY")
        if attribute == "home_process":
            self._log("HOME MOTION PROCESS FINISHED")
        if attribute == "visualization_process" and self._pending_visualization_csv is not None:
            pending_csv = self._pending_visualization_csv
            self._pending_visualization_csv = None
            if not self._closing:
                QTimer.singleShot(
                    0, lambda path=pending_csv: self._start_csv_visualization(path)
                )

        self._refresh_controls()

    def _process_error(self, attribute, error):
        self._log(f"{attribute}: process error {error}")
        if self._process_active(attribute):
            self._request_stop(attribute)
        else:
            self._complete_process_stop(attribute)

    @staticmethod
    def _apply_state_button_style(button, accent, active):
        """Make the running mode visually distinct from an idle mode."""
        border = accent if active else "#34424F"
        background = "#10202A" if active else "#0B1117"
        foreground = accent if active else "#AAB4BE"
        border_width = 2 if active else 1
        button.setStyleSheet(
            "QPushButton {"
            f" color: {foreground}; background: {background};"
            f" border: {border_width}px solid {border};"
            " border-radius: 4px; font-size: 15px; font-weight: bold;"
            " padding: 5px;"
            "}"
            "QPushButton:hover:enabled {"
            f" border-color: {accent};"
            " background: #172632;"
            "}"
            "QPushButton:disabled {"
            " color: #77818B; background: #171D23;"
            " border: 1px solid #39434D;"
            "}"
        )

    def _refresh_controls(self):
        env_active = (
            self._environment_mode is not None
            or self._process_active("environment_process")
            or terminal_process_group_exists(self._process_groups.get("environment_process"))
            or "environment_process" in self._stopping
        )
        env_stopping = "environment_process" in self._stopping
        home_active = (
            self._process_active("home_process")
            or terminal_process_group_exists(self._process_groups.get("home_process"))
            or "home_process" in self._stopping
        )
        paint_active = (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
            or "painting_process" in self._stopping
        )
        paint_stopping = "painting_process" in self._stopping

        self._apply_state_button_style(
            self.paint_button, COLORS["green"], paint_active
        )
        self._apply_state_button_style(
            self.stop_paint_button, COLORS["orange"], paint_stopping
        )
        self._apply_state_button_style(
            self.home_button, COLORS["cyan"], home_active
        )

        self.paint_button.setText("START PAINTING")
        self.stop_paint_button.setText(
            "STOPPING..." if paint_stopping else "STOP PAINTING"
        )
        self.paint_button.setEnabled(
            env_active and not env_stopping and not paint_active
            and not paint_stopping and not home_active
        )
        self.stop_paint_button.setEnabled(
            paint_active and not paint_stopping
        )
        self.home_button.setText(
            "RETURNING HOME...\n正在返回原点..." if home_active
            else "RETURN TO HOME\n返回原点"
        )
        self.home_button.setEnabled(
            env_active and not env_stopping and not paint_active
            and not paint_stopping and not home_active
            and self._painting_cycle_completed
        )
        self.arm_selector.setEnabled(
            not paint_active and not paint_stopping and not home_active
        )
        self.csv_button.setEnabled(
            not paint_active and not paint_stopping and not home_active
        )
        self._update_csv_summary()

        if env_stopping:
            self.environment_status.setText("STOPPING...")
        elif env_active:
            self.environment_status.setText(
                "SIMULATION" if self._environment_mode == "simulation"
                else "REAL ROBOT"
            )
        else:
            self.environment_status.setText("MODE NOT SELECTED")

        if paint_stopping:
            self.painting_status.setText("STOPPING...")
        elif paint_active:
            self.painting_status.setText("PAINTING")
        elif self._painting_cycle_completed:
            self.painting_status.setText("PAINTING STOPPED — HOME AVAILABLE")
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
        if (
            self._process_active("monitor_process")
            or terminal_process_group_exists(self._process_groups.get("monitor_process"))
            or "monitor_process" in self._stopping
        ):
            active.append("ARM MONITOR")
        if (
            self._process_active("home_process")
            or terminal_process_group_exists(self._process_groups.get("home_process"))
            or "home_process" in self._stopping
        ):
            active.append("RETURN TO HOME")
        if (
            self._process_active("visualization_process")
            or terminal_process_group_exists(self._process_groups.get("visualization_process"))
            or "visualization_process" in self._stopping
        ):
            active.append("PAINT PATH / PRODUCT VISUALIZATION")
        return active

    def shutdown_all(self):
        """Stop only process groups created by this page; never scan or kill ROS globally."""
        self._closing = True
        self._pending_visualization_csv = None
        self._joint_telemetry_timer.stop()
        self._joint_telemetry_stop_event.set()
        if self._joint_telemetry_thread is not None:
            self._joint_telemetry_thread.join(timeout=3.0)
            self._joint_telemetry_thread = None
        for attribute in ("painting_process", "monitor_process", "home_process", "visualization_process", "environment_process"):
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
