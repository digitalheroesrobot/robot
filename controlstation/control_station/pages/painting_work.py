"""Painting workspace with tabbed views and isolated robot processes."""

from ..ros_process_scope import owns_process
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
    QGridLayout,
    QComboBox,
    QDoubleSpinBox,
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
from ..rviz_embed import RvizRenderPanelWidget
from ..megapose_camera_embed import MegaPoseCameraWidget
from ..trajectory_selector import select_nearest_trajectory
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QInputDialog
import json

def _rpy_to_quaternion(roll, pitch, yaw):
    """Convert XYZ Euler angles in degrees to an XYZW quaternion."""
    half_roll = math.radians(roll) * 0.5
    half_pitch = math.radians(pitch) * 0.5
    half_yaw = math.radians(yaw) * 0.5
    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _quaternion_multiply(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )


def _quaternion_rotate_vector(quaternion, vector):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def _quaternion_to_rpy(quaternion):
    x, y, z, w = quaternion
    sin_roll_cos_pitch = 2.0 * (w * x + y * z)
    cos_roll_cos_pitch = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sin_roll_cos_pitch, cos_roll_cos_pitch)
    sin_pitch = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sin_pitch) if abs(sin_pitch) >= 1.0 else math.asin(sin_pitch)
    sin_yaw_cos_pitch = 2.0 * (w * z + x * y)
    cos_yaw_cos_pitch = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(sin_yaw_cos_pitch, cos_yaw_cos_pitch)
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def _world_pose_to_robot_base(world_position, world_rpy, base_position, base_rpy):
    """Express a World product pose in a robot base frame."""
    base_q = _rpy_to_quaternion(*base_rpy)
    inverse_base_q = (-base_q[0], -base_q[1], -base_q[2], base_q[3])
    delta = tuple(world_position[i] - base_position[i] for i in range(3))
    local_position = _quaternion_rotate_vector(inverse_base_q, delta)
    world_q = _rpy_to_quaternion(*world_rpy)
    local_q = _quaternion_multiply(inverse_base_q, world_q)
    local_rpy = _quaternion_to_rpy(local_q)
    return local_position, local_rpy



def _robot_base_pose_to_world(local_position, local_rpy, base_position, base_rpy):
    """Express a robot-base product pose in the World frame."""
    base_q = _rpy_to_quaternion(*base_rpy)
    local_q = _rpy_to_quaternion(*local_rpy)
    world_position_offset = _quaternion_rotate_vector(base_q, local_position)
    world_position = tuple(
        base_position[index] + world_position_offset[index]
        for index in range(3)
    )
    world_q = _quaternion_multiply(base_q, local_q)
    return world_position, _quaternion_to_rpy(world_q)


def _angle_delta_degrees(first, second):
    return tuple(math.degrees(math.atan2(
        math.sin(math.radians(a - b)),
        math.cos(math.radians(a - b)),
    )) for a, b in zip(first, second))




class PaintingWorkPage(QFrame):
    """Three-column workspace with isolated process groups for each job."""

    DEVELOPMENT_MODE = os.environ.get("OPENARMX_DEVELOPMENT_MODE") == "1"

    MOVEIT_DIR = (
        Path.home() / "openarmx_ws" / "openarmx_ros2"
        / "openarmx_bimanual_moveit_config"
    )
    CONTROL_DIR = Path.home() / "openarmx_ws" / "openarmx-control"
    CONTROLSTATION_DIR = Path.home() / "openarmx_ws" / "controlstation"
    PUMP_SIM_DIR = Path.home() / "openarmx_ws" / "pump_paint_sim"
    PAINT_DIR = CONTROL_DIR / "scripts"
    MONITOR_DIR = CONTROL_DIR / "monitor"
    PAINT_SCRIPT = "openarmx_csv_tcp_path.py"
    TRAJECTORY_VISIBILITY_FILE = Path("/tmp/openarmx_trajectory_visibility")
    TCP_TRAJECTORY_VISIBILITY_FILE = Path("/tmp/openarmx_tcp_trajectory_visibility")

    def __init__(self, parameters2_page=None, parameters3_page=None):
        super().__init__()
        self.parameters2_page = parameters2_page
        self.parameters3_page = parameters3_page
        self.setObjectName("Panel")

        self._translation_bindings = []
        self._combo_translation_bindings = []
        self.csv_path = None
        self.product_stl_path = None
        self._source_csv_path = None
        self.robot2_csv_path = None
        self.robot3_csv_path = None
        self._product_wait_armed = False
        self._product_wait_armed_at = None
        self._product_arrival_auto_triggered = False
        self._last_megapose_sequence = None
        self._last_megapose_x = None
        self._last_megapose_pose_received_at = None
        self._last_megapose_settings_sync_at = 0.0
        self._conveyor_sequence_waiting_for_pose = False
        self._product_arrival_pending = False
        self._conveyor_job_config = None
        self._pending_csv_test_product_sync = None
        self._csv_test_product_pose_ready_for = None
        self._conveyor_mode_active = False
        self._conveyor_preview_only = False
        self._conveyor_sequence = None
        self._conveyor_sequence_stage = 0
        self._conveyor_sequence_active_attribute = None
        self._conveyor_sequence_robot_started = False
        self._conveyor_sequence_wait_logged = False
        self._conveyor_sequence_failed_robots = []
        self._conveyor_sequence_results = {}
        self._live_trajectory_process = None
        self._live_trajectory_output = None
        self._accepted_product_snapshot = None
        self.csv_waypoints = 0
        self.csv_groups = 0
        self.csv_estimated_seconds = 0.0

        self.environment_process = None
        self.zero_calibration_process = None
        self._zero_calibration_completed = False
        self._zero_calibration_failed = False
        self._auto_zero_wait_active = False
        self._auto_zero_wait_attempts = 0
        self.monitor_process = None
        self.home_process = None
        self._home_operation = None
        self.painting_process = None
        self.visualization_process = None
        self.stl_visualization_process = None
        self.robot2_painting_process = None
        self.robot2_home_process = None
        self.robot2_visualization_process = None
        self.robot3_painting_process = None
        self.robot3_home_process = None
        self.robot3_visualization_process = None
        self._pending_visualization_csv = None
        self._pending_visualization_mesh_path = None
        self._pending_visualization_product_x = None
        self._pending_visualization_robot1_local_pose = None
        self._pending_stl_visualization = False
        self._pending_stl_robot1_local_pose = None
        self._pending_robot2_visualization_csv = None
        self._pending_robot3_visualization_csv = None
        self._pending_visualization_register_collision = False
        self._pending_robot2_visualization_register_collision = False
        self._pending_robot3_visualization_register_collision = False
        self.rviz_process = None
        self.rviz_renderpanel_widget = None
        self._pending_rviz_restart = False
        self._rviz_launch_failed = False
        self._environment_mode = None
        self._process_groups = {}
        self._registration_attempts = {}
        self._stopping = set()
        self._environment_stop_spinner_frames = ("◐", "◓", "◑", "◒")
        self._environment_stop_spinner_index = 0
        self._environment_stop_spinner_timer = QTimer(self)
        self._environment_stop_spinner_timer.setInterval(110)
        self._environment_stop_spinner_timer.timeout.connect(
            self._advance_environment_stop_spinner
        )
        self._closing = False
        self._trajectory_visible = False
        self._tcp_trajectory_visible = False
        for visibility_file in (
            self.TRAJECTORY_VISIBILITY_FILE,
            self.TCP_TRAJECTORY_VISIBILITY_FILE,
        ):
            try:
                visibility_file.write_text("0", encoding="utf-8")
            except OSError:
                pass
        self._startup_calibration_resolved = os.environ.get("OPENARMX_DEVELOPMENT_MODE") == "1"
        self._startup_calibration_success = self._startup_calibration_resolved
        self._startup_calibration_message = ""
        self._painting_cycle_completed = False
        self._painting_completion_signal_received = False
        self._painting_stop_requested = False
        self._painting_output_buffer = ""
        self._painting_result_recorded = False
        self._session_failed_count = 0
        self._active_paint_product_name = None
        self._session_product_counts = {}
        self._session_records_saved = False
        self._joint_telemetry_lock = threading.Lock()
        self._joint_telemetry_stop_event = threading.Event()
        self._joint_telemetry_thread = None
        self._joint_telemetry_data = {
            "efforts": {},
            "effort_limits": {},
            "last_update": None,
            "tcp_speed_mm_s": None,
            "tcp_speed_update": None,
            "painting_speed_active": False,
            "painting_speed_integral": 0.0,
            "painting_speed_duration": 0.0,
            "painting_speed_previous": None,
            "painting_speed_previous_time": None,
            "painting_average_speed_mm_s": None,
            "painting_average_ready": False,
            "status": "STARTING",
        }
        self.joint_torque_labels = {}
        self.joint_torque_bars = {}
        self._painting_elapsed_start = None
        self._painting_elapsed_end = None

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self._build_left_sidebar(root)
        self._build_center_workspace(root)
        self._build_right_sidebar(root)
        self._create_startup_overlay()
        if self.DEVELOPMENT_MODE:
            self._startup_overlay.hide()
            self.real_robot_button.setEnabled(False)
            self.environment_status.setText(
                translate("DEVELOPMENT MODE — CAN / MOTOR ZERO CALIBRATION DISABLED; SIMULATION ONLY")
            )

        self._joint_telemetry_timer = QTimer(self)
        self._joint_telemetry_timer.setInterval(500)
        self._joint_telemetry_timer.timeout.connect(
            self._update_joint_telemetry_ui
        )
        self._joint_telemetry_timer.start()

        # Keep the RViz control synchronized if RViz is closed directly (Ctrl+C).
        self._rviz_status_timer = QTimer(self)
        self._rviz_status_timer.setInterval(1000)
        self._rviz_status_timer.timeout.connect(self._refresh_controls)
        self._rviz_status_timer.start()

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        saved_stl = str(settings.value("pump_paint_sim/product_stl_path", "") or "").strip()
        if saved_stl and Path(saved_stl).is_file():
            self.product_stl_path = Path(saved_stl).resolve()
            self.load_stl_button.setToolTip(str(self.product_stl_path))
        self._refresh_controls()
        self._world_product_pose_signature = self._read_world_product_pose_signature()
        self._world_product_pose_timer = QTimer(self)
        self._world_product_pose_timer.setInterval(150)
        self._world_product_pose_timer.timeout.connect(
            self._refresh_world_product_pose_from_settings
        )
        self._world_product_pose_timer.start()
        self._log("PAINTING WORK PAGE READY")

        self._megapose_camera_restart_pending = False
        self._megapose_camera_reset_pending = False
        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(self.megapose_camera_widget.stop)
        # MegaPose starts from the camera widget's showEvent, after the CAMERA VIEW tab is visible.

    def _bind_translation(self, widget, source):
        self._translation_bindings.append((widget, source))
        widget.setText(translate(source))
        return widget

    def _bind_panel_translation(self, panel, source):
        self._translation_bindings.append((panel.heading, source))
        panel.heading.setText(translate(source))
        return panel

    def _bind_combo_translation(self, combo, entries):
        self._combo_translation_bindings.append((combo, tuple(entries)))
        for index, (source, _data) in enumerate(entries):
            combo.setItemText(index, translate(source))
        return combo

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
        panel = self._bind_panel_translation(HUDPanel("WORKFLOW CONTROL"), "WORKFLOW CONTROL")

        self.load_stl_button = QPushButton("LOAD STL")
        self.load_stl_button.setMinimumHeight(42)
        self.load_stl_button.clicked.connect(self.open_product_stl)
        panel.add_widget(self.load_stl_button)

        self.csv_button = self._bind_translation(QPushButton(), "LOAD CSV PATH")
        self.csv_button.setMinimumHeight(42)
        self.csv_button.clicked.connect(self.open_csv)
        panel.add_widget(self.csv_button)

        self.csv_status = QFrame()
        self.csv_status.setObjectName("CsvStatusPanel")
        self.csv_status.setStyleSheet(
            "QFrame#CsvStatusPanel { background:#07121A; border:1px solid #24404C; "
            "border-left:2px solid #36D9D0; border-radius:5px; }"
        )
        csv_status_layout = QVBoxLayout(self.csv_status)
        csv_status_layout.setContentsMargins(10, 8, 10, 8)
        csv_status_layout.setSpacing(7)

        self.csv_filename_label = QLabel(translate("NO CSV LOADED"))
        self.csv_filename_label.setObjectName("CsvFilename")
        self.csv_filename_label.setStyleSheet(
            "QLabel#CsvFilename { color:#E5F7FA; font-size:15px; "
            "font-weight:700; background:transparent; border:none; }"
        )
        self.csv_filename_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        csv_status_layout.addWidget(self.csv_filename_label)

        csv_metrics_layout = QHBoxLayout()
        csv_metrics_layout.setContentsMargins(0, 0, 0, 0)
        csv_metrics_layout.setSpacing(6)
        self.csv_metric_values = {}
        self.csv_metric_captions = {}
        for key, caption in (
            ("waypoints", "WAYPOINTS"),
            ("groups", "GROUPS"),
            ("duration", "ESTIMATED TIME"),
        ):
            metric = QFrame()
            metric.setObjectName("CsvMetric")
            metric.setStyleSheet(
                "QFrame#CsvMetric { background:#0B1C26; border:1px solid #1D3945; "
                "border-radius:3px; }"
            )
            metric_layout = QVBoxLayout(metric)
            metric_layout.setContentsMargins(7, 5, 7, 5)
            metric_layout.setSpacing(1)
            value_label = QLabel("--")
            value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            value_label.setStyleSheet(
                "color:#55E6D2; font-size:17px; font-weight:700; "
                "background:transparent; border:none;"
            )
            caption_label = QLabel(translate(caption))
            caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption_label.setStyleSheet(
                "color:#8199A5; font-size:7px; font-weight:600; "
                "letter-spacing:0px; background:transparent; border:none;"
            )
            caption_label.setMinimumWidth(0)
            caption_label.setWordWrap(False)
            metric_layout.addWidget(value_label)
            metric_layout.addWidget(caption_label)
            csv_metrics_layout.addWidget(metric, 1)
            self.csv_metric_values[key] = value_label
            self.csv_metric_captions[key] = (caption_label, caption)
        csv_status_layout.addLayout(csv_metrics_layout)
        panel.add_widget(self.csv_status)

        robot2_csv_panel = self._bind_panel_translation(
            HUDPanel("ROBOT 2 CSV PATH"), "ROBOT 2 CSV PATH"
        )
        self.robot2_csv_button = self._bind_translation(
            QPushButton(), "LOAD CSV PATH 2"
        )
        self.robot2_csv_button.setMinimumHeight(38)
        self.robot2_csv_button.clicked.connect(self.open_robot2_csv)
        robot2_csv_panel.add_widget(self.robot2_csv_button)
        self.robot2_csv_filename_label = QLabel(translate("NO CSV LOADED"))
        self.robot2_csv_filename_label.setObjectName("CsvFilename")
        self.robot2_csv_filename_label.setWordWrap(True)
        self.robot2_csv_filename_label.setStyleSheet(
            "QLabel#CsvFilename { color:#E5F7FA; font-size:12px; font-weight:700; "
            "background:transparent; border:none; }"
        )
        robot2_csv_panel.add_widget(self.robot2_csv_filename_label)
        panel.add_widget(robot2_csv_panel)

        robot3_csv_panel = self._bind_panel_translation(
            HUDPanel("ROBOT 3 CSV PATH"), "ROBOT 3 CSV PATH"
        )
        self.robot3_csv_button = self._bind_translation(
            QPushButton(), "LOAD CSV PATH 3"
        )
        self.robot3_csv_button.setMinimumHeight(38)
        self.robot3_csv_button.clicked.connect(self.open_robot3_csv)
        robot3_csv_panel.add_widget(self.robot3_csv_button)
        self.robot3_csv_filename_label = QLabel(translate("NO CSV LOADED"))
        self.robot3_csv_filename_label.setObjectName("CsvFilename")
        self.robot3_csv_filename_label.setWordWrap(True)
        self.robot3_csv_filename_label.setStyleSheet(
            "QLabel#CsvFilename { color:#E5F7FA; font-size:12px; font-weight:700; "
            "background:transparent; border:none; }"
        )
        robot3_csv_panel.add_widget(self.robot3_csv_filename_label)
        panel.add_widget(robot3_csv_panel)

        self.trajectory_visibility_button = self._bind_translation(
            QPushButton(), "SHOW CSV TRAJECTORIES"
        )
        self.trajectory_visibility_button.setMinimumHeight(40)
        self.trajectory_visibility_button.setStyleSheet(
            f"color:{COLORS['cyan']}; background:#0B1820; "
            f"border:1px solid {COLORS['cyan']}; font-weight:700; padding:6px 10px;"
        )
        self.trajectory_visibility_button.clicked.connect(
            self._toggle_trajectory_visibility
        )
        panel.add_widget(self.trajectory_visibility_button)

        self.tcp_trajectory_visibility_button = self._bind_translation(
            QPushButton(), "SHOW TCP TRAJECTORY"
        )
        self.tcp_trajectory_visibility_button.setMinimumHeight(40)
        self.tcp_trajectory_visibility_button.setStyleSheet(
            f"color:{COLORS['cyan']}; background:#0B1820; "
            f"border:1px solid {COLORS['cyan']}; font-weight:700; padding:6px 10px;"
        )
        self.tcp_trajectory_visibility_button.clicked.connect(
            self._toggle_tcp_trajectory_visibility
        )
        panel.add_widget(self.tcp_trajectory_visibility_button)

        from PySide6.QtWidgets import QLCDNumber

        product_count_panel = self._bind_panel_translation(HUDPanel("PRODUCTS PAINTED"), "PRODUCTS PAINTED")
        self.product_count_display = QLCDNumber()
        self.product_count_display.setDigitCount(7)
        self.product_count_display.setSegmentStyle(
            QLCDNumber.SegmentStyle.Filled
        )
        self.product_count_display.display(0)
        self.product_count_display.setFixedHeight(50)
        self.product_count_display.setMinimumWidth(160)
        self.product_count_display.setStyleSheet(
            "QLCDNumber { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, "
            "stop:0 #0B1B23, stop:1 #04090E); color:#55FFD6; "
            "border:1px solid #287A78; border-bottom:2px solid #42E8C5; "
            "border-radius:3px; padding:2px; }"
        )
        product_count_panel.add_widget(self.product_count_display)
        panel.add_widget(product_count_panel)

        failed_count_panel = self._bind_panel_translation(HUDPanel("FAILED / STOPPED"), "FAILED / STOPPED")
        self.failed_count_display = QLCDNumber()
        self.failed_count_display.setDigitCount(7)
        self.failed_count_display.setSegmentStyle(
            QLCDNumber.SegmentStyle.Filled
        )
        self.failed_count_display.display(0)
        self.failed_count_display.setFixedHeight(50)
        self.failed_count_display.setMinimumWidth(160)
        self.failed_count_display.setStyleSheet(
            "QLCDNumber { background:qlineargradient(x1:0,y1:0,x2:0,y2:1, "
            "stop:0 #211014, stop:1 #0A0609); color:#FF777F; "
            "border:1px solid #7A3C46; border-bottom:2px solid #FF626F; "
            "border-radius:3px; padding:2px; }"
        )
        failed_count_panel.add_widget(self.failed_count_display)
        panel.add_widget(failed_count_panel)

        speed_panel = self._bind_panel_translation(HUDPanel("PAINTING SPEED"), "PAINTING SPEED")
        self.tcp_speed_label = QLabel("--.- mm/s")
        self.tcp_speed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tcp_speed_label.setStyleSheet(
            "color:#42C7F5; font-size:25px; font-weight:700; "
            "font-family:monospace; padding:8px 2px;"
        )
        speed_panel.add_widget(self.tcp_speed_label)
        self.tcp_speed_status = self._bind_translation(QLabel(speed_panel), "WAITING FOR TCP TELEMETRY")
        self.tcp_speed_status.setObjectName("Dim")
        self.tcp_speed_status.hide()
        self._tcp_speed_blink_visible = True
        self._tcp_speed_last_blink = 0.0
        panel.add_widget(speed_panel)

        mode_separator = QFrame()
        mode_separator.setFrameShape(QFrame.Shape.HLine)
        mode_separator.setStyleSheet("color: #20303D;")
        panel.add_widget(mode_separator)

        panel.add_widget(self._bind_translation(QLabel(), "ROBOT MODE"))
        self.simulation_button = self._bind_translation(QPushButton(), "SIMULATION")
        self.simulation_button.setMinimumHeight(48)
        self.simulation_button.clicked.connect(lambda: self._toggle_environment("simulation"))
        panel.add_widget(self.simulation_button)

        self.real_robot_button = self._bind_translation(QPushButton(), "REAL ROBOT")
        self.real_robot_button.setMinimumHeight(48)
        self.real_robot_button.clicked.connect(lambda: self._toggle_environment("real"))
        panel.add_widget(self.real_robot_button)

        panel.layout.addStretch(1)
        self.environment_status = self._bind_translation(QLabel(), "STATUS: STANDBY")
        self.environment_status.setObjectName("Dim")
        self.environment_status.setWordWrap(True)
        panel.add_widget(self.environment_status)

        left_sidebar = self._sidebar_scroll_area(panel)
        left_sidebar.setMinimumWidth(320)
        left_sidebar.setMaximumWidth(390)
        root.addWidget(left_sidebar)

    def _save_product_tracking_mode(self, index):
        mode = self.product_tracking_mode_combo.itemData(index)
        if mode not in ("virtual", "megapose"):
            mode = "virtual"
        settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        settings.setValue("conveyor/product_tracking_mode", mode)
        settings.sync()
        self._log(f"PRODUCT TRACKING MODE SELECTED: {mode.upper()}.")

    def _toggle_trajectory_visibility(self):
        visible = not self._trajectory_visible
        try:
            self.TRAJECTORY_VISIBILITY_FILE.write_text(
                "1" if visible else "0", encoding="utf-8"
            )
        except OSError as error:
            self._log(f"TRAJECTORY VISIBILITY UPDATE FAILED: {error}")
            return

        self._trajectory_visible = visible
        self.trajectory_visibility_button.setText(
            translate("HIDE CSV TRAJECTORIES" if visible else "SHOW CSV TRAJECTORIES")
        )
        self._log(
            "TRAJECTORY DISPLAY ENABLED."
            if visible else "TRAJECTORY DISPLAY HIDDEN."
        )

    def _toggle_tcp_trajectory_visibility(self):
        visible = not self._tcp_trajectory_visible
        try:
            self.TCP_TRAJECTORY_VISIBILITY_FILE.write_text(
                "1" if visible else "0", encoding="utf-8"
            )
        except OSError as error:
            self._log(f"TCP TRAJECTORY VISIBILITY UPDATE FAILED: {error}")
            return

        self._tcp_trajectory_visible = visible
        self.tcp_trajectory_visibility_button.setText(
            translate(
                "HIDE TCP TRAJECTORY"
                if visible else "SHOW TCP TRAJECTORY"
            )
        )
        self._log(
            "TCP TRAJECTORY DISPLAY ENABLED."
            if visible else "TCP TRAJECTORY DISPLAY HIDDEN."
        )

    def _read_world_product_pose_signature(self):
        settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        settings.sync()
        defaults = {
            "x": 0.590,
            "y": 0.005,
            "z": 1.200,
            "roll": -71.85,
            "pitch": -23.82,
            "yaw": 180.0,
        }
        return tuple(
            float(settings.value(f"pump_paint_sim/world_product_pose/{key}", default))
            for key, default in defaults.items()
        )

    @staticmethod
    def _write_product_pose_snapshot(path, frame_id, position, rpy):
        payload = {
            "frame_id": frame_id,
            "position": [float(value) for value in position],
            "rpy": [float(value) for value in rpy],
            "sequence": time.time_ns(),
        }
        temporary_path = path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(payload), encoding="utf-8")
        temporary_path.replace(path)

    def _refresh_world_product_pose_from_settings(self, force=False):
        """Refresh the loaded product mesh and its MoveIt scene from shared World pose."""
        try:
            signature = self._read_world_product_pose_signature()
            if not all(math.isfinite(value) for value in signature):
                return
            if (
                not force
                and signature == getattr(self, "_world_product_pose_signature", None)
            ):
                return
            self._world_product_pose_signature = signature

            world_position = signature[:3]
            world_rpy = signature[3:]
            settings = QSettings(
                "DigitalHeroesRobot", "OpenArmXControlStation"
            )
            settings.setValue("conveyor/initial_product_x_m", world_position[0])

            if hasattr(self, "initial_product_x_spin"):
                self.initial_product_x_spin.blockSignals(True)
                self.initial_product_x_spin.setValue(world_position[0])
                self.initial_product_x_spin.blockSignals(False)
                self.initial_product_x_status.setText("UPDATED")

            robot1_position, robot1_rpy = _world_pose_to_robot_base(
                world_position,
                world_rpy,
                (0.9400, 0.6550, 0.8000),
                (0.0, 0.0, 180.0),
            )
            for key, value in zip(("x", "y", "z"), robot1_position):
                settings.setValue(f"robot1/product_pose/{key}", value)
                settings.setValue(f"pump_paint_sim/product_pose/{key}", value)
            for key, value in zip(("roll", "pitch", "yaw"), robot1_rpy):
                settings.setValue(f"robot1/product_pose/{key}", value)
                settings.setValue(f"pump_paint_sim/product_pose/{key}", value)
            settings.sync()

            stl_frame = "openarmx_body_link0"
            stl_position = robot1_position
            stl_rpy = robot1_rpy

            if (
                self.product_stl_path is not None
                and self._process_active("stl_visualization_process")
            ):
                self._write_product_pose_snapshot(
                    Path("/tmp/openarmx_stl_visualization_snapshot.json"),
                    stl_frame,
                    stl_position,
                    stl_rpy,
                )

            if self._process_active("visualization_process"):
                self._write_product_pose_snapshot(
                    Path("/tmp/openarmx_paint_visualization_snapshot.json"),
                    "openarmx_body_link0",
                    robot1_position,
                    robot1_rpy,
                )

            self._log(
                "WORLD PRODUCT POSE REFRESHED: "
                f"world_xyz=({world_position[0]:.6f}, {world_position[1]:.6f}, "
                f"{world_position[2]:.6f}), "
                f"world_rpy=({world_rpy[0]:.3f}, {world_rpy[1]:.3f}, "
                f"{world_rpy[2]:.3f}). Loaded 3D product and active collision scene "
                "were refreshed without reloading the STL."
            )
        except (OSError, TypeError, ValueError) as error:
            if hasattr(self, "initial_product_x_status"):
                self.initial_product_x_status.setText("UPDATE FAILED")
            self._log(f"WORLD PRODUCT POSE REFRESH FAILED: {error}")

    def _save_initial_product_x(self, value):
        settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        settings.setValue("conveyor/initial_product_x_m", float(value))
        settings.setValue("pump_paint_sim/world_product_pose/x", float(value))
        settings.sync()
        self._refresh_world_product_pose_from_settings(force=True)
        self.initial_product_x_status.setText("SAVED")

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
        rviz_toolbar = QHBoxLayout()
        rviz_toolbar.setContentsMargins(0, 0, 0, 4)
        self.rviz_status_label = self._bind_translation(QLabel(), "RVIZ  /  ENVIRONMENT CONTROLLED")
        self.rviz_status_label.setObjectName("Dim")
        rviz_toolbar.addWidget(self.rviz_status_label)
        rviz_toolbar.addStretch(1)

        tracking_mode_label = self._bind_translation(
            QLabel(), "PRODUCT TRACKING MODE"
        )
        rviz_toolbar.addWidget(tracking_mode_label)
        self.product_tracking_mode_combo = QComboBox()
        tracking_mode_entries = (
            ("VIRTUAL", "virtual"),
            ("MEGAPOSE", "megapose"),
        )
        for label, value in tracking_mode_entries:
            self.product_tracking_mode_combo.addItem(translate(label), value)
        self._bind_combo_translation(
            self.product_tracking_mode_combo, tracking_mode_entries
        )
        tracking_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        saved_tracking_mode = str(
            tracking_settings.value("conveyor/product_tracking_mode", "virtual")
        ).strip().lower()
        mode_index = self.product_tracking_mode_combo.findData(
            saved_tracking_mode if saved_tracking_mode in ("virtual", "megapose")
            else "virtual"
        )
        self.product_tracking_mode_combo.setCurrentIndex(max(0, mode_index))
        self.product_tracking_mode_combo.currentIndexChanged.connect(
            self._save_product_tracking_mode
        )
        self.product_tracking_mode_combo.setMinimumWidth(112)
        rviz_toolbar.addWidget(self.product_tracking_mode_combo)

        product_x_label = self._bind_translation(
            QLabel(), "INITIAL PRODUCT X POSITION"
        )
        product_x_label.setObjectName("Dim")
        rviz_toolbar.addWidget(product_x_label)

        self.initial_product_x_spin = QDoubleSpinBox()
        self.initial_product_x_spin.setDecimals(3)
        self.initial_product_x_spin.setRange(-5.0, 5.0)
        self.initial_product_x_spin.setSingleStep(0.001)
        self.initial_product_x_spin.setSuffix(" m")
        self.initial_product_x_spin.setKeyboardTracking(False)
        self.initial_product_x_spin.setMinimumWidth(118)
        product_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        try:
            initial_product_x = float(
                product_settings.value("conveyor/initial_product_x_m", 0.0)
            )
        except (TypeError, ValueError):
            initial_product_x = 0.0
        if not -5.0 <= initial_product_x <= 5.0:
            initial_product_x = 0.0
        self.initial_product_x_spin.setValue(initial_product_x)
        self.initial_product_x_spin.valueChanged.connect(
            self._save_initial_product_x
        )
        rviz_toolbar.addWidget(self.initial_product_x_spin)

        self.initial_product_x_status = QLabel("SAVED")
        self.initial_product_x_status.setObjectName("Dim")
        rviz_toolbar.addWidget(self.initial_product_x_status)

        self.restart_rviz_button = self._bind_translation(QPushButton(), "STOP RVIZ")
        self.restart_rviz_button.setMinimumHeight(36)
        self.restart_rviz_button.setStyleSheet(
            f"color:{COLORS['cyan']}; background:#0B1820; "
            f"border:1px solid {COLORS['cyan']}; font-weight:600; padding:4px 12px;"
            "QPushButton:disabled { color:#77818B; background:#171D23; "
            "border:1px solid #39434D; }"
        )
        self.restart_rviz_button.clicked.connect(self.toggle_rviz)
        # RViz is managed automatically with the environment; no manual button
        # is shown in the 3D viewport.
        self.restart_rviz_button.hide()
        view3d_layout.addLayout(rviz_toolbar)

        rviz_frame = QFrame(view3d_page)
        rviz_frame.setObjectName("RVizHUDFrame")
        rviz_frame.setStyleSheet(
            "QFrame#RVizHUDFrame { background:#050A10; "
            "border:1px solid #00AFC8; border-radius:3px; }"
        )
        rviz_frame_layout = QGridLayout(rviz_frame)
        rviz_frame_layout.setContentsMargins(2, 2, 2, 2)
        rviz_frame_layout.setHorizontalSpacing(0)
        rviz_frame_layout.setVerticalSpacing(0)

        self.rviz_renderpanel_widget = RvizRenderPanelWidget(rviz_frame)
        self.rviz_renderpanel_widget.embedded.connect(
            self._on_renderpanel_embedded
        )
        self.rviz_renderpanel_widget.failed.connect(
            lambda message: self._log(f"RViz RenderPanel embedding failed: {message}")
        )
        rviz_frame_layout.addWidget(self.rviz_renderpanel_widget, 0, 0)

        arrow_style = (
            "QPushButton { color:#55E6D2; background:#0B1C26; "
            "border:1px solid #286071; border-radius:4px; "
            "font-size:18px; font-weight:700; padding:0px; }"
            "QPushButton:hover { color:#FFFFFF; background:#123442; "
            "border:1px solid #55E6D2; }"
            "QPushButton:pressed { background:#1B5360; }"
        )
        self.terminal_toggle_button = QPushButton("⌄", rviz_frame)
        self.terminal_toggle_button.setToolTip(translate("EXPAND TERMINALS"))
        self.terminal_toggle_button.setFixedSize(42, 24)
        self.terminal_toggle_button.setStyleSheet(arrow_style)
        self.terminal_toggle_button.clicked.connect(self._toggle_terminal_panel)
        rviz_frame_layout.addWidget(
            self.terminal_toggle_button, 1, 0,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom
        )

        self.sidebar_toggle_button = QPushButton("›", rviz_frame)
        self.sidebar_toggle_button.setToolTip(translate("COLLAPSE JOINT MONITOR"))
        self.sidebar_toggle_button.setFixedSize(24, 42)
        self.sidebar_toggle_button.setStyleSheet(arrow_style)
        self.sidebar_toggle_button.clicked.connect(self._toggle_joint_monitor)
        rviz_frame_layout.addWidget(
            self.sidebar_toggle_button, 0, 1,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        rviz_frame_layout.setRowStretch(0, 1)
        rviz_frame_layout.setColumnStretch(0, 1)
        view3d_layout.addWidget(rviz_frame, 1)
        self.view_tabs.addTab(view3d_page, translate("3D PATH VIEW"))

        camera_page = QFrame()
        camera_layout = QVBoxLayout(camera_page)
        camera_layout.setContentsMargins(8, 8, 8, 8)
        camera_toolbar = QHBoxLayout()
        camera_toolbar.setContentsMargins(0, 0, 0, 4)
        self.megapose_camera_status = self._bind_translation(QLabel(), "MEGAPOSE CAMERA  /  INITIALIZING IN THE ISOLATED CONDA ENVIRONMENT")
        self.megapose_camera_status.setObjectName("Dim")
        camera_toolbar.addWidget(self.megapose_camera_status, 1)
        self.megapose_camera_restart_button = self._bind_translation(QPushButton(), "RESTART CAMERA")
        self.megapose_camera_restart_button.setMinimumHeight(30)
        self.megapose_camera_restart_button.setEnabled(False)
        self.megapose_camera_restart_button.clicked.connect(
            self._restart_megapose_camera
        )
        camera_toolbar.addWidget(self.megapose_camera_restart_button)
        self.megapose_camera_reset_button = self._bind_translation(
            QPushButton(), "RESET TRACKING STATE"
        )
        self.megapose_camera_reset_button.setMinimumHeight(30)
        self.megapose_camera_reset_button.setEnabled(False)
        self.megapose_camera_reset_button.clicked.connect(
            self._reset_megapose_camera_state
        )
        camera_toolbar.addWidget(self.megapose_camera_reset_button)
        camera_layout.addLayout(camera_toolbar)

        camera_controls_hint = self._bind_translation(
            QLabel(), "Drag in the camera view to select the target.  R: reselect  |  "
            "P: pause/resume tracking  |  Q: stop MegaPose"
        )
        camera_controls_hint.setObjectName("Dim")
        camera_controls_hint.setWordWrap(True)
        camera_layout.addWidget(camera_controls_hint)

        self.megapose_camera_widget = MegaPoseCameraWidget(
            Path.home() / "openarmx_ws" / "megapose6d_cpu",
            camera_page,
        )
        self.megapose_camera_widget.embedded.connect(
            self._on_megapose_camera_embedded
        )
        self.megapose_camera_widget.failed.connect(
            self._on_megapose_camera_failed
        )
        self.megapose_camera_widget.stopped.connect(
            self._on_megapose_camera_stopped
        )
        self.megapose_camera_widget.pose_updated.connect(
            self._on_megapose_pose_updated
        )
        camera_layout.addWidget(self.megapose_camera_widget, 1)
        self.view_tabs.addTab(camera_page, translate("CAMERA VIEW"))
        center.addWidget(self.view_tabs, 1)

        terminal_panel = self._bind_panel_translation(HUDPanel("PROCESS TERMINALS"), "PROCESS TERMINALS")
        self.terminal_panel = terminal_panel
        self.terminal_panel.setMinimumHeight(260)
        self.terminal_panel.setMaximumHeight(380)
        terminal_actions = QHBoxLayout()
        terminal_actions.setSpacing(6)

        self.copy_terminal_button = self._bind_translation(QPushButton(), "COPY OUTPUT")
        self.copy_terminal_button.setMinimumHeight(32)
        self.copy_terminal_button.clicked.connect(self.copy_terminal_output)
        terminal_actions.addWidget(self.copy_terminal_button)

        self.clear_terminal_button = self._bind_translation(QPushButton(), "CLEAR")
        self.clear_terminal_button.setMinimumHeight(32)
        self.clear_terminal_button.clicked.connect(self.clear_terminal_output)
        terminal_actions.addWidget(self.clear_terminal_button)
        terminal_actions.addStretch(1)

        terminal_panel.add_layout(terminal_actions)
        self.terminal_tabs = QTabWidget()
        self.terminal_tabs.setDocumentMode(True)
        self.terminal_tabs.setStyleSheet(
            "QTabWidget::pane { background:#05080C; border:1px solid #20303D; }"
            "QTabBar::tab { background:#111820; color:#87929D; padding:6px 14px; "
            "border:1px solid #263542; }"
            "QTabBar::tab:selected { background:#172632; color:#E6F1F7; "
            "border-bottom:2px solid #42C7F5; }"
        )
        self.environment_terminal = EmbeddedTerminal(self)
        self.control_terminal = EmbeddedTerminal(self)
        self.megapose_terminal = EmbeddedTerminal(self)
        self.megapose_camera_widget.log_output.connect(
            self.megapose_terminal.append_output
        )
        for terminal in (
            self.environment_terminal,
            self.control_terminal,
            self.megapose_terminal,
        ):
            terminal.setMinimumHeight(90)
            terminal.setMaximumHeight(130)
        self.terminal_tabs.addTab(
            self.environment_terminal, translate("SIMULATION / REAL ROBOT")
        )
        self.terminal_tabs.addTab(
            self.control_terminal, translate("CONTROL SCRIPTS")
        )
        self.terminal_tabs.addTab(
            self.megapose_terminal, translate("MEGAPOSE")
        )
        self.terminal = self.control_terminal
        terminal_panel.add_widget(self.terminal_tabs)
        center.addWidget(self.terminal_panel, 0)
        self.terminal_panel.hide()

        root.addLayout(center, 1)

    def _on_megapose_camera_embedded(self):
        self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  NATIVE QT VIEW ACTIVE"))
        self.megapose_camera_restart_button.setEnabled(True)
        self.megapose_camera_reset_button.setEnabled(True)
        self._log("MegaPose frames are rendered directly by the Control Station Qt camera view.")

    def _on_megapose_camera_failed(self, message):
        self.megapose_terminal.append_output(
            f"MEGAPOSE STARTUP FAILED: {message}\n"
        )
        self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  UNAVAILABLE"))
        self.megapose_camera_restart_button.setEnabled(True)
        self.megapose_camera_reset_button.setEnabled(True)
        self._log(f"MegaPose camera startup failed: {message}")

    def _on_megapose_camera_stopped(self):
        if self._megapose_camera_reset_pending:
            self._megapose_camera_reset_pending = False
            if not self._clear_megapose_tracking_state_files():
                self.megapose_camera_status.setText(
                    translate("MEGAPOSE CAMERA  /  RESET FAILED")
                )
                self.megapose_camera_restart_button.setEnabled(True)
                self.megapose_camera_reset_button.setEnabled(True)
                return
            self.megapose_camera_status.setText(
                translate("MEGAPOSE CAMERA  /  STARTING...")
            )
            self.megapose_camera_restart_button.setEnabled(False)
            self.megapose_camera_reset_button.setEnabled(False)
            QTimer.singleShot(300, self.megapose_camera_widget.start)
            return
        if self._megapose_camera_restart_pending:
            self._megapose_camera_restart_pending = False
            self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  STARTING..."))
            self.megapose_camera_restart_button.setEnabled(False)
            QTimer.singleShot(300, self.megapose_camera_widget.start)
            return
        if not self.megapose_camera_widget.last_stop_was_unexpected:
            self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  STOPPED"))
        elif self.megapose_camera_widget.last_stop_was_camera_disconnect:
            self.megapose_camera_status.setText(
                translate("MEGAPOSE CAMERA  /  CAMERA DISCONNECTED")
            )
            QMessageBox.warning(
                self,
                translate("REALSENSE CAMERA DISCONNECTED"),
                translate(
                    "The RealSense camera stopped sending frames or was disconnected. "
                    "MegaPose exited because it cannot continue without live camera frames.\n\n"
                    "Check the USB 3.x cable and port, reconnect the camera, then select RESTART CAMERA. "
                    "Do not continue painting until live pose tracking is restored."
                ),
            )
        else:
            self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  STOPPED"))
            QMessageBox.warning(
                self,
                translate("MEGAPOSE STOPPED"),
                translate(
                    "MegaPose has stopped unexpectedly. Check the camera and MegaPose log, then select RESTART CAMERA. "
                    "Do not continue painting until live pose tracking is restored."
                ),
            )
        self.megapose_camera_restart_button.setEnabled(True)
        self.megapose_camera_reset_button.setEnabled(True)

    def _on_megapose_pose_updated(self, pose):
        """Update shared World X and trigger the active MegaPose station sequence."""
        sequence_id = pose.get("sequence")
        if sequence_id is None or sequence_id == self._last_megapose_sequence:
            return
        self._last_megapose_sequence = sequence_id

        try:
            object_x = float(pose["x"])
            sample_time = float(pose["monotonic_timestamp"])
        except (KeyError, TypeError, ValueError):
            return
        if not all(math.isfinite(value) for value in (object_x, sample_time)):
            return

        now = time.monotonic()
        sample_age = now - sample_time
        if sample_age < -0.05 or sample_age > 1.0:
            return

        self._last_megapose_x = object_x
        self._last_megapose_pose_received_at = now

        tracking_mode = (
            self.product_tracking_mode_combo.currentData()
            if hasattr(self, "product_tracking_mode_combo") else "virtual"
        )
        if tracking_mode == "megapose":
            settings = QSettings(
                "DigitalHeroesRobot", "OpenArmXControlStation"
            )
            try:
                previous_world_x = float(settings.value(
                    "pump_paint_sim/world_product_pose/x", object_x
                ))
            except (TypeError, ValueError):
                previous_world_x = object_x
            active_sequence = self._conveyor_sequence
            megapose_sequence_active = (
                active_sequence is not None
                and active_sequence.get("tracking_mode") == "megapose"
            )
            station_locked = (
                megapose_sequence_active
                and active_sequence.get("station_active", False)
            )

            if megapose_sequence_active:
                active_sequence["current_x"] = object_x
                if self._conveyor_sequence_waiting_for_pose:
                    stage = self._conveyor_sequence_stage
                    stations = active_sequence["stations"]
                    if stage < len(stations):
                        robot, destination_x = stations[stage]
                        previous_x = active_sequence.get("previous_live_x")
                        if not active_sequence.get("station_armed", False):
                            if object_x < destination_x:
                                active_sequence["station_armed"] = True
                                self._log(
                                    f"ROBOT {robot} STATION ARMED: "
                                    f"live_x={object_x:.6f} m is before "
                                    f"target_x={destination_x:.6f} m."
                                )
                        elif (
                            previous_x is not None
                            and previous_x < destination_x <= object_x
                        ):
                            self._conveyor_sequence_waiting_for_pose = False
                            self._log(
                                f"MEGAPOSE PRODUCT CROSSED ROBOT {robot} STATION: "
                                f"target_x={destination_x:.6f} m, "
                                f"previous_x={previous_x:.6f} m, "
                                f"measured_x={object_x:.6f} m."
                            )
                            active_sequence["previous_live_x"] = object_x
                            self._conveyor_sequence_arrived(robot)
                active_sequence["previous_live_x"] = object_x

            # Freeze the simulated product at the station while its CSV is running.
            if not station_locked and (
                not megapose_sequence_active
                or active_sequence.get("station_active", False) is False
            ):
                if abs(previous_world_x - object_x) > 1e-7:
                    settings.setValue(
                        "pump_paint_sim/world_product_pose/x", object_x
                    )
                    if now - self._last_megapose_settings_sync_at >= 0.10:
                        settings.sync()
                        self._last_megapose_settings_sync_at = now
            return

        # Preserve the legacy single-product trigger for callers that still arm it.
        if (
            not self._product_wait_armed
            or self._product_arrival_auto_triggered
            or self._product_wait_armed_at is None
        ):
            return
        try:
            target_x = float(QSettings(
                "DigitalHeroesRobot", "OpenArmXControlStation"
            ).value("pump_paint_sim/product_pose/x", 0.12))
        except (TypeError, ValueError):
            return
        if not math.isfinite(target_x):
            return
        previous_x = getattr(self, "_legacy_megapose_previous_x", None)
        self._legacy_megapose_previous_x = object_x
        if previous_x is None:
            return
        crossed_target = (
            previous_x <= target_x <= object_x
            or previous_x >= target_x >= object_x
        )
        if not crossed_target:
            return

        self._product_arrival_auto_triggered = True
        self._product_wait_armed = False
        self._product_wait_armed_at = None
        self._log(
            "AUTOMATIC PRODUCT ARRIVAL: "
            f"target_x={target_x:.6f} m, "
            f"previous_x={previous_x:.6f} m, measured_x={object_x:.6f} m."
        )
        self.product_arrived(automatic=True)
        self._refresh_controls()

    def product_arrived(self, automatic=False):
        """Generate and execute the existing product-specific trajectory workflow."""

        if self._is_at4_csv(self._source_csv_path or self.csv_path):
            self._product_wait_armed = False
            QMessageBox.warning(self, "AT4 replay", "Use RUN ORIGINAL CSV. AT4 samples cannot be transformed or sent to the legacy IK controller.")
            self._refresh_controls()
            return

        if not self._product_wait_armed and not automatic:
            QMessageBox.warning(
                self, translate("PRODUCT WAIT MODE REQUIRED"),
                translate("Press ARM / WAIT FOR PRODUCT before confirming product arrival."),
            )
            return
        if self._live_trajectory_process is not None:
            return
        if not self._process_active("environment_process") or not self._zero_calibration_completed:
            QMessageBox.warning(
                self, translate("ROBOT ENVIRONMENT NOT READY"),
                translate("Product arrival is blocked until the robot environment is active ")
                + translate("and zero calibration is verified."),
            )
            return
        if self._process_active("painting_process") or self._process_active("home_process"):
            QMessageBox.warning(
                self, translate("ROBOT MOTION IN PROGRESS"),
                translate("Wait until the current robot motion has finished."),
            )
            return
        if not self.megapose_camera_widget.is_running:
            QMessageBox.warning(
                self, translate("MEGAPOSE CAMERA UNAVAILABLE"),
                translate("Start the MegaPose camera and wait for a valid tracked pose."),
            )
            return

        source_csv = self._source_csv_path or self.csv_path
        trajectory_prefix = (
            source_csv.stem
            if source_csv is not None and source_csv.is_file()
            else None
        )

        try:
            with self.megapose_camera_widget.POSE_PATH.open("r", encoding="utf-8") as stream:
                pose = json.load(stream)
            pose_timestamp = float(pose["timestamp"])
            pose_age = time.time() - pose_timestamp
            if not 0.0 <= pose_age <= 1.0:
                raise ValueError(f"MegaPose result is stale ({pose_age:.2f} seconds old).")
            if pose.get("sequence") is None:
                raise ValueError("MegaPose sequence number is missing.")
            if pose.get("velocity_valid") is not True:
                raise ValueError(
                    "MegaPose velocity estimate is not initialized yet."
                )

            target_position = [float(pose[key]) for key in ("x", "y", "z")]
            if pose.get("orientation_ready") is not True:
                raise ValueError(
                    "MegaPose initial orientation calibration is not complete."
                )
            relative_rpy = tuple(
                float(pose[key])
                for key in ("delta_roll", "delta_pitch", "delta_yaw")
            )
            measured_object_velocity = [
                float(value) for value in pose["velocity"]
            ]
            if len(measured_object_velocity) != 3:
                raise ValueError("MegaPose velocity has an invalid size.")
            numeric_values = (
                target_position + list(relative_rpy) + measured_object_velocity
            )
            if not all(math.isfinite(value) for value in numeric_values):
                raise ValueError("MegaPose pose contains a non-finite value.")
            trajectory_directory = self.CONTROL_DIR / "trajectories"
            selected_csv, selected_rpy, axis_errors = select_nearest_trajectory(
                trajectory_directory,
                trajectory_prefix,
                relative_rpy,
                max_axis_error=3.0,
            )

            self._live_trajectory_process = None
            self._live_trajectory_output = selected_csv
            settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
            base_rpy = (
                float(settings.value("pump_paint_sim/product_pose/roll", 118.83)),
                float(settings.value("pump_paint_sim/product_pose/pitch", 16.25)),
                float(settings.value("pump_paint_sim/product_pose/yaw", -93.64)),
            )
            self._accepted_product_snapshot = {
                "csv_path": str(selected_csv.resolve()),
                "frame_id": "openarmx_body_link0",
                "sequence": int(pose["sequence"]),
                "position": target_position,
                "rpy": [base_rpy[index] + relative_rpy[index] for index in range(3)],
            }
            self.product_arrived_button.setEnabled(False)
            self.megapose_camera_status.setText(
                translate(f"MEGAPOSE / SNAPSHOT {pose['sequence']} ACCEPTED; VALIDATING PATH")
            )
            self._log(
                f"PRODUCT ARRIVAL ACCEPTED: sequence={pose['sequence']}, "
                f"pose_age={pose_age:.3f}s, "
                f"measured_position=({target_position[0]:.5f}, "
                f"{target_position[1]:.5f}, {target_position[2]:.5f}) m, "
                f"measured_velocity=({measured_object_velocity[0]:.5f}, "
                f"{measured_object_velocity[1]:.5f}, {measured_object_velocity[2]:.5f}) m/s."
            )
            self._log(
                "RELATIVE RPY FROM PUMP PRODUCT POSE: "
                f"roll={relative_rpy[0]:.3f}, pitch={relative_rpy[1]:.3f}, "
                f"yaw={relative_rpy[2]:.3f} deg."
            )
            self._log(
                "PRE-GENERATED TRAJECTORY SELECTED: "
                f"{selected_csv.name}; filename_rpy="
                f"({selected_rpy[0]:.3f}, {selected_rpy[1]:.3f}, "
                f"{selected_rpy[2]:.3f}) deg; axis_errors="
                f"({axis_errors[0]:.3f}, {axis_errors[1]:.3f}, "
                f"{axis_errors[2]:.3f}) deg."
            )
            self._product_wait_armed = False
            self._product_wait_armed_at = None
            self._product_arrival_auto_triggered = True
            self._on_live_trajectory_finished(
                0, QProcess.ExitStatus.NormalExit
            )
            self._refresh_controls()
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            if automatic:
                self._product_wait_armed = False
                self._product_wait_armed_at = None
            self._log(f"PRODUCT ARRIVAL REJECTED: {exc}")
            QMessageBox.warning(
                self, translate("PRODUCT POSE NOT READY"),
                translate(f"Could not create a safe product trajectory: {exc}"),
            )
            self._refresh_controls()

    def _on_live_trajectory_finished(self, exit_code, exit_status):
        process = self._live_trajectory_process
        output_csv = self._live_trajectory_output
        self._live_trajectory_process = None
        self._live_trajectory_output = None
        if process is not None:
            stdout = bytes(process.readAllStandardOutput()).decode(
                "utf-8", errors="replace"
            ).strip()
            stderr = bytes(process.readAllStandardError()).decode(
                "utf-8", errors="replace"
            ).strip()
            if stdout:
                self._log(stdout)
            if stderr:
                self._log(stderr)
            process.deleteLater()

        if (
            exit_code != 0
            or exit_status != QProcess.ExitStatus.NormalExit
            or output_csv is None
            or not output_csv.is_file()
        ):
            self._log("LIVE PRODUCT TRAJECTORY GENERATION FAILED; ROBOT MOTION BLOCKED.")
            QMessageBox.critical(
                self, translate("TRAJECTORY GENERATION FAILED"),
                translate("The product-specific CSV could not be generated. ")
                + translate("The robot was not started. Check the Control Scripts terminal."),
            )
            self._refresh_controls()
            return

        try:
            total, group_count, estimated_seconds = self._validate_csv(output_csv)
        except (OSError, ValueError, UnicodeError) as exc:
            self._log(f"GENERATED CSV VALIDATION FAILED: {exc}")
            QMessageBox.critical(
                self, translate("GENERATED TRAJECTORY INVALID"),
                translate(f"The generated CSV failed validation: {exc}. ")
                + translate("The robot was not started."),
            )
            self._refresh_controls()
            return

        self.csv_path = output_csv
        self.csv_waypoints = total
        self.csv_groups = group_count
        self.csv_estimated_seconds = estimated_seconds
        self._update_csv_status()
        self._log(
            f"LIVE PRODUCT CSV READY: {output_csv} "
            f"({total} waypoints, {group_count} groups)."
        )
        snapshot = self._accepted_product_snapshot
        if snapshot is not None:
            snapshot_path = Path("/tmp/openarmx_paint_visualization_snapshot.json")
            temporary_path = snapshot_path.with_suffix(".json.tmp")
            try:
                temporary_path.write_text(json.dumps(snapshot), encoding="utf-8")
                temporary_path.replace(snapshot_path)
                self._log(
                    f"RVIZ DYNAMIC SNAPSHOT PUBLISHED: sequence={snapshot['sequence']}, "
                    f"CSV={output_csv.name}; visualization only."
                )
            except OSError as error:
                self._log(f"RVIZ SNAPSHOT UPDATE FAILED: {error}")
        self._product_arrival_pending = True
        self.toggle_painting()

    def _restart_megapose_camera(self):
        if self.megapose_camera_widget.is_running:
            self._megapose_camera_restart_pending = True
            self.megapose_camera_restart_button.setEnabled(False)
            self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  RESTARTING..."))
            self.megapose_camera_widget.stop_async()
            return
        self.megapose_camera_restart_button.setEnabled(False)
        self.megapose_camera_status.setText(translate("MEGAPOSE CAMERA  /  STARTING..."))
        self.megapose_camera_widget.start()

    def _clear_megapose_tracking_state_files(self):
        output_dir = (
            self.megapose_camera_widget.camera_root
            / "local_data"
            / "examples"
            / "industrial-part"
            / "outputs"
        )
        state_files = (
            output_dir / "restart_pose_state.pt",
            output_dir / "live_filtered_motion_log.csv",
        )
        try:
            for path in state_files:
                path.unlink(missing_ok=True)
                self._log(f"MEGAPOSE RESET: removed {path.name}")
        except OSError as exc:
            self._log(f"MEGAPOSE RESET FAILED: {exc}")
            QMessageBox.warning(
                self,
                translate("MEGAPOSE RESET FAILED"),
                translate(f"Could not remove MegaPose state files: {exc}"),
            )
            return False
        return True

    def _reset_megapose_camera_state(self):
        if (
            self._process_active("painting_process")
            or self._process_active("home_process")
            or self._live_trajectory_process is not None
        ):
            QMessageBox.warning(
                self,
                translate("ROBOT MOTION IN PROGRESS"),
                translate("Stop painting and wait for trajectory generation to finish before resetting MegaPose."),
            )
            return

        self.megapose_camera_reset_button.setEnabled(False)
        self.megapose_camera_restart_button.setEnabled(False)
        if self.megapose_camera_widget.is_running:
            self._megapose_camera_reset_pending = True
            self.megapose_camera_status.setText(
                translate("MEGAPOSE CAMERA  /  RESETTING...")
            )
            self.megapose_camera_widget.stop_async()
            return

        if not self._clear_megapose_tracking_state_files():
            self.megapose_camera_reset_button.setEnabled(True)
            self.megapose_camera_restart_button.setEnabled(True)
            return
        self.megapose_camera_status.setText(
            translate("MEGAPOSE CAMERA  /  STARTING...")
        )
        QTimer.singleShot(300, self.megapose_camera_widget.start)

    def _build_right_sidebar(self, root):
        panel = self._bind_panel_translation(HUDPanel("PAINTING TIME"), "PAINTING TIME")

        # Compact elapsed-time display: icon + full HH:MM:SS value.
        painting_time_frame = QFrame()
        painting_time_frame.setStyleSheet(
            "QFrame { background:#0B1118; border:1px solid #1B2A35; "
            "border-radius:5px; }"
        )
        painting_time_layout = QHBoxLayout(painting_time_frame)
        painting_time_layout.setContentsMargins(7, 5, 7, 5)
        painting_time_layout.setSpacing(6)

        painting_clock_icon = QLabel("◷")
        painting_clock_icon.setFixedWidth(20)
        painting_clock_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        painting_clock_icon.setStyleSheet(
            "color:#42C7F5; font-size:18px; border:none;"
        )
        painting_time_layout.addWidget(painting_clock_icon)

        self.painting_elapsed_label = QLabel("--:--:--")
        self.painting_elapsed_label.setMinimumWidth(104)
        self.painting_elapsed_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter
        )
        self.painting_elapsed_label.setStyleSheet(
            "color:#D8E2EA; font-size:13px; font-weight:700; "
            "font-family:monospace; border:none; padding:0px 2px;"
        )
        painting_time_layout.addWidget(self.painting_elapsed_label, 1)
        panel.add_widget(painting_time_frame)

        telemetry_separator = QFrame()
        telemetry_separator.setFrameShape(QFrame.Shape.HLine)
        telemetry_separator.setStyleSheet("color: #20303D;")
        panel.add_widget(telemetry_separator)

        self.telemetry_status = self._bind_translation(QLabel(), "JOINT FEEDBACK: WAITING FOR ROS 2")
        self.telemetry_status.setObjectName("Dim")
        self.telemetry_status.setWordWrap(True)
        panel.add_widget(self.telemetry_status)

        arm_panel = self._bind_panel_translation(HUDPanel("LEFT ARM  /  TORQUE LOAD"), "LEFT ARM  /  TORQUE LOAD")
        for joint_index in range(1, 8):
            joint_name = f"openarmx_left_joint{joint_index}"
            joint_frame = QFrame()
            joint_frame.setStyleSheet(
                "QFrame { background:#0B1118; border:1px solid #1B2A35; "
                "border-radius:5px; }"
            )
            joint_layout = QVBoxLayout(joint_frame)
            joint_layout.setContentsMargins(8, 5, 8, 5)
            joint_layout.setSpacing(4)

            torque_row = QHBoxLayout()
            torque_row.setContentsMargins(0, 0, 0, 0)
            torque_row.setSpacing(8)

            name_label = QLabel(f"J{joint_index}")
            name_label.setStyleSheet(
                f"color:{COLORS['cyan']}; font-weight:600; border:none;"
            )
            torque_label = QLabel("-- Nm")
            torque_label.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            torque_label.setStyleSheet(
                "color:#D8E2EA; font-size:13px; border:none;"
            )
            torque_row.addWidget(name_label)
            torque_row.addStretch(1)
            torque_row.addWidget(torque_label)
            joint_layout.addLayout(torque_row)

            torque_bar = QProgressBar()
            torque_bar.setRange(0, 100)
            torque_bar.setValue(0)
            torque_bar.setTextVisible(False)
            torque_bar.setFixedHeight(5)
            torque_bar.setStyleSheet(
                "QProgressBar { background:#1A2630; border:0; border-radius:2px; }"
                "QProgressBar::chunk { background:#35BFE8; border-radius:2px; }"
            )
            joint_layout.addWidget(torque_bar)

            arm_panel.add_widget(joint_frame)
            self.joint_torque_labels[joint_name] = torque_label
            self.joint_torque_bars[joint_name] = torque_bar

        panel.add_widget(arm_panel)

        action_separator = QFrame()
        action_separator.setFrameShape(QFrame.Shape.HLine)
        action_separator.setStyleSheet("color: #20303D;")
        panel.add_widget(action_separator)

        self.paint_button = self._bind_translation(QPushButton(), "WAIT FOR PRODUCT / CONVEYOR")
        self.paint_button.setMinimumHeight(48)
        self.paint_button.clicked.connect(self.start_conveyor_painting)
        panel.add_widget(self.paint_button)

        self.stop_conveyor_button = self._bind_translation(
            QPushButton(), "STOP CONVEYOR"
        )
        self.stop_conveyor_button.setMinimumHeight(48)
        self.stop_conveyor_button.clicked.connect(self.stop_conveyor)
        panel.add_widget(self.stop_conveyor_button)

        self.original_csv_button = self._bind_translation(
            QPushButton(), "RUN ORIGINAL CSV"
        )
        self.original_csv_button.setMinimumHeight(48)
        self.original_csv_button.setToolTip(
            translate("Run the loaded Robot 1 CSV without transformation. In stationary simulation, a matching .plan.json uses the validated controller.")
        )
        self.original_csv_button.clicked.connect(self.run_original_csv)
        panel.add_widget(self.original_csv_button)

        self.robot2_original_csv_button = self._bind_translation(
            QPushButton(), "RUN ORIGINAL CSV 2"
        )
        self.robot2_original_csv_button.setMinimumHeight(48)
        self.robot2_original_csv_button.setToolTip(
            translate("Execute Robot 2 original CSV independently of Robot 1.")
        )
        self.robot2_original_csv_button.clicked.connect(self.run_original_csv2)
        panel.add_widget(self.robot2_original_csv_button)

        self.robot2_stop_paint_button = self._bind_translation(
            QPushButton(), "STOP PAINTING 2"
        )
        self.robot2_stop_paint_button.setMinimumHeight(44)
        self.robot2_stop_paint_button.clicked.connect(
            lambda: self._request_stop("robot2_painting_process")
        )
        panel.add_widget(self.robot2_stop_paint_button)

        self.robot2_home_button = self._bind_translation(
            QPushButton(), "⌂ RETURN TO HOME 2"
        )
        self.robot2_home_button.setMinimumHeight(44)
        self.robot2_home_button.clicked.connect(self.return_to_home2)
        panel.add_widget(self.robot2_home_button)

        self.robot3_original_csv_button = self._bind_translation(
            QPushButton(), "RUN ORIGINAL CSV 3"
        )
        self.robot3_original_csv_button.setMinimumHeight(48)
        self.robot3_original_csv_button.setToolTip(
            translate("Execute Robot 3 original CSV independently of Robot 1.")
        )
        self.robot3_original_csv_button.clicked.connect(self.run_original_csv3)
        panel.add_widget(self.robot3_original_csv_button)

        self.robot3_stop_paint_button = self._bind_translation(
            QPushButton(), "STOP PAINTING 3"
        )
        self.robot3_stop_paint_button.setMinimumHeight(44)
        self.robot3_stop_paint_button.clicked.connect(
            lambda: self._request_stop("robot3_painting_process")
        )
        panel.add_widget(self.robot3_stop_paint_button)

        self.robot3_home_button = self._bind_translation(
            QPushButton(), "⌂ RETURN TO HOME 3"
        )
        self.robot3_home_button.setMinimumHeight(44)
        self.robot3_home_button.clicked.connect(self.return_to_home3)
        panel.add_widget(self.robot3_home_button)

        self.stop_paint_button = self._bind_translation(QPushButton(), "STOP PAINTING")
        self.stop_paint_button.setMinimumHeight(52)
        self.stop_paint_button.clicked.connect(self.stop_painting)
        panel.add_widget(self.stop_paint_button)

        self.home_button = self._bind_translation(QPushButton(), "⌂ RETURN TO HOME")
        self.home_button.setMinimumHeight(56)
        self.home_button.clicked.connect(self.return_to_home)
        panel.add_widget(self.home_button)

        self.ready_position_button = self._bind_translation(QPushButton(), "CHECK READY POSITION")
        self.ready_position_button.setMinimumHeight(44)
        self.ready_position_button.setToolTip(translate(
            "Check the operator-established real Robot 1 pose against the selected validated job. No motion."))
        self.ready_position_button.clicked.connect(self.check_ready_position)
        panel.add_widget(self.ready_position_button)

        panel.layout.addStretch(1)
        self.right_sidebar_scroll = self._sidebar_scroll_area(panel)
        self.right_sidebar_scroll.setMinimumWidth(320)
        self.right_sidebar_scroll.setMaximumWidth(390)
        root.addWidget(self.right_sidebar_scroll)

    def _toggle_terminal_panel(self):
        expanded = not self.terminal_panel.isVisible()
        if expanded:
            self.terminal_panel.setMinimumHeight(260)
            self.terminal_panel.setMaximumHeight(380)
            self.terminal_panel.show()
            self.terminal_toggle_button.setText("⌃")
            self.terminal_toggle_button.setToolTip(translate("COLLAPSE TERMINALS"))
        else:
            self.terminal_panel.hide()
            self.terminal_toggle_button.setText("⌄")
            self.terminal_toggle_button.setToolTip(translate("EXPAND TERMINALS"))
        self._resize_rviz_viewport()

    def _toggle_joint_monitor(self):
        expanded = not self.right_sidebar_scroll.isVisible()
        self.right_sidebar_scroll.setVisible(expanded)
        self.sidebar_toggle_button.setText("›" if expanded else "‹")
        self.sidebar_toggle_button.setToolTip(
            translate("COLLAPSE JOINT MONITOR") if expanded else translate("EXPAND JOINT MONITOR")
        )
        self._resize_rviz_viewport()

    def _resize_rviz_viewport(self):
        widget = self.rviz_renderpanel_widget
        if widget is not None and widget.is_embedded:
            QTimer.singleShot(80, widget._fit_host_window)
            QTimer.singleShot(250, widget._fit_host_window)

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
        """Read the seven left-arm joints from /joint_states and robot_description."""
        node = None
        owns_ros_context = False
        try:
            import xml.etree.ElementTree as ET
            import rclpy
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Float32, String
            from rcl_interfaces.srv import GetParameters
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

            if not rclpy.ok():
                rclpy.init(args=None)
                owns_ros_context = True

            node = rclpy.create_node("control_station_joint_telemetry")
            joint_names = {
                f"openarmx_left_joint{index}"
                for index in range(1, 8)
            }

            def monitor_status_callback(message):
                try:
                    event = json.loads(message.data).get("event", "")
                except (TypeError, ValueError, AttributeError):
                    return
                now = time.monotonic()
                if event == "PAINTING_START":
                    if self._painting_elapsed_start is None:
                        self._painting_elapsed_start = now
                        self._painting_elapsed_end = None
                    with self._joint_telemetry_lock:
                        self._joint_telemetry_data.update({
                            "painting_speed_active": True,
                            "painting_speed_integral": 0.0,
                            "painting_speed_duration": 0.0,
                            "painting_speed_previous": None,
                            "painting_speed_previous_time": None,
                            "painting_average_speed_mm_s": None,
                            "painting_average_ready": False,
                        })
                elif event in ("PROGRAM_END", "ROBOT_STOP"):
                    if self._painting_elapsed_start is not None:
                        self._painting_elapsed_end = now
                    with self._joint_telemetry_lock:
                        data = self._joint_telemetry_data
                        previous = data["painting_speed_previous"]
                        previous_time = data["painting_speed_previous_time"]
                        if (
                            data["painting_speed_active"]
                            and previous is not None
                            and previous_time is not None
                            and 0.0 < now - previous_time <= 1.0
                        ):
                            dt = now - previous_time
                            data["painting_speed_integral"] += previous * dt
                            data["painting_speed_duration"] += dt
                        duration = data["painting_speed_duration"]
                        data["painting_average_speed_mm_s"] = (
                            data["painting_speed_integral"] / duration
                            if duration > 0.0 else None
                        )
                        data["painting_speed_active"] = False
                        data["painting_average_ready"] = True

            def joint_state_callback(message):
                efforts = {}
                for index, name in enumerate(message.name):
                    if name in joint_names and index < len(message.effort):
                        efforts[name] = float(message.effort[index])
                if efforts:
                    with self._joint_telemetry_lock:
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

            def tcp_speed_callback(message):
                value = float(message.data)
                if math.isfinite(value) and value >= 0.0:
                    now = time.monotonic()
                    with self._joint_telemetry_lock:
                        data = self._joint_telemetry_data
                        data["tcp_speed_mm_s"] = value
                        data["tcp_speed_update"] = now
                        if data["painting_speed_active"]:
                            previous = data["painting_speed_previous"]
                            previous_time = data["painting_speed_previous_time"]
                            if previous is not None and previous_time is not None:
                                dt = now - previous_time
                                if 0.0 < dt <= 1.0:
                                    data["painting_speed_integral"] += (
                                        (previous + value) * 0.5 * dt
                                    )
                                    data["painting_speed_duration"] += dt
                            data["painting_speed_previous"] = value
                            data["painting_speed_previous_time"] = now

            node.create_subscription(
                Float32, "/actual_tcp_speed", tcp_speed_callback, 1
            )
            monitor_status_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            node.create_subscription(
                String, "/monitor_status",
                monitor_status_callback, monitor_status_qos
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
                    effort_limits = {}
                    for joint in root.findall("joint"):
                        name = joint.get("name")
                        if name not in joint_names:
                            continue
                        limit = joint.find("limit")
                        effort = limit.get("effort") if limit is not None else None
                        effort_limits[name] = float(effort) if effort else 10.0
                    if effort_limits:
                        with self._joint_telemetry_lock:
                            self._joint_telemetry_data["effort_limits"] = effort_limits
                            self._joint_telemetry_data["status"] = "TORQUE LIMITS LOADED"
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

    @staticmethod
    def _format_painting_elapsed(seconds):
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _update_joint_telemetry_ui(self):
        start = self._painting_elapsed_start
        end = self._painting_elapsed_end
        if start is None:
            self.painting_elapsed_label.setText(translate("--:--:--"))
        else:
            elapsed = max(0.0, (end if end is not None else time.monotonic()) - start)
            self.painting_elapsed_label.setText(
                self._format_painting_elapsed(elapsed)
            )

        with self._joint_telemetry_lock:
            snapshot = {
                "efforts": dict(self._joint_telemetry_data["efforts"]),
                "effort_limits": dict(self._joint_telemetry_data["effort_limits"]),
                "last_update": self._joint_telemetry_data["last_update"],
                "status": self._joint_telemetry_data["status"],
                "tcp_speed_mm_s": self._joint_telemetry_data["tcp_speed_mm_s"],
                "tcp_speed_update": self._joint_telemetry_data["tcp_speed_update"],
                "painting_speed_active": self._joint_telemetry_data["painting_speed_active"],
                "painting_average_speed_mm_s": self._joint_telemetry_data["painting_average_speed_mm_s"],
                "painting_average_ready": self._joint_telemetry_data["painting_average_ready"],
            }

        speed_update = snapshot["tcp_speed_update"]
        if snapshot["painting_average_ready"]:
            average = snapshot["painting_average_speed_mm_s"]
            if average is None:
                self.tcp_speed_label.setText(translate("--.- mm/s"))
                self.tcp_speed_status.setText(translate("AVERAGE SPEED  /  NO VALID SAMPLES"))
            else:
                self.tcp_speed_label.setText(translate(f"{average:.1f} mm/s"))
                self.tcp_speed_status.setText(translate("PAINTING COMPLETE  /  AVERAGE SPEED"))
            now = time.monotonic()
            if now - self._tcp_speed_last_blink >= 0.5:
                self._tcp_speed_blink_visible = not self._tcp_speed_blink_visible
                self._tcp_speed_last_blink = now
            color = "#42C7F5" if self._tcp_speed_blink_visible else "#153B4A"
            self.tcp_speed_label.setStyleSheet(
                f"color:{color}; font-size:25px; font-weight:700; "
                "font-family:monospace; padding:8px 2px;"
            )
        elif speed_update is not None and time.monotonic() - speed_update < 1.0:
            speed_value = snapshot["tcp_speed_mm_s"]
            self.tcp_speed_label.setText(translate(f"{speed_value:.1f} mm/s"))
            self.tcp_speed_status.setText(translate("LIVE  /  READ-ONLY TELEMETRY"))
            self.tcp_speed_label.setStyleSheet(
                "color:#42C7F5; font-size:25px; font-weight:700; "
                "font-family:monospace; padding:8px 2px;"
            )
        else:
            self.tcp_speed_label.setText(translate("--.- mm/s"))
            self.tcp_speed_status.setText(translate("TCP SPEED: WAITING / STALE"))
            self.tcp_speed_label.setStyleSheet(
                "color:#42C7F5; font-size:25px; font-weight:700; "
                "font-family:monospace; padding:8px 2px;"
            )

        last_update = snapshot["last_update"]
        if last_update is not None and time.monotonic() - last_update < 1.5:
            self.telemetry_status.setText(translate("MOTOR LOAD  /  LIVE"))
        elif last_update is not None:
            self.telemetry_status.setText(translate("MOTOR LOAD  /  STALE"))
        else:
            self.telemetry_status.setText(translate("MOTOR LOAD  /  ") + translate(snapshot["status"]))

        for name, torque_label in self.joint_torque_labels.items():
            effort = snapshot["efforts"].get(name)
            effort_limit = snapshot["effort_limits"].get(name, 10.0)
            bar = self.joint_torque_bars[name]
            if effort is None:
                torque_label.setText(translate("-- Nm"))
                bar.setValue(0)
                bar.setToolTip(translate("Waiting for motor torque feedback"))
                continue

            load = min(
                100.0,
                abs(effort) / max(float(effort_limit), 1e-6) * 100.0
            )
            torque_label.setText(translate(f"{effort:+.2f} Nm"))
            bar.setValue(round(load))
            bar.setToolTip(
                translate("Motor load:") + f" {load:.1f}% "
                + translate("of URDF effort limit") + f" ({effort_limit:.2f} Nm)"
            )

    def _selected_terminal(self):
        return self.terminal_tabs.currentWidget()

    def copy_terminal_output(self):
        terminal = self._selected_terminal()
        if terminal is not None:
            QApplication.clipboard().setText(terminal.toPlainText())

    def clear_terminal_output(self):
        terminal = self._selected_terminal()
        if terminal is None:
            return
        terminal._raw_lines.clear()
        terminal._pending_text = ""
        terminal.clear()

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

        dialog = QFileDialog(self, translate("LOAD CSV PATH"), str(start_dir))
        dialog.setIconProvider(CsvIconProvider(dialog))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        dialog.setNameFilters([
            translate("CSV files (*.csv)"),
            translate("All files (*)"),
        ])
        dialog.selectNameFilter(translate("CSV files (*.csv)"))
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
                translate("CSV FILE INVALID"),
                translate(f"{translate('Could not load CSV:')} {exc}"),
            )
            return

        self.csv_path = path
        self._source_csv_path = path
        self._product_wait_armed = False
        self._product_wait_armed_at = None
        self._product_arrival_auto_triggered = False
        self._last_megapose_sequence = None
        self._last_megapose_x = None
        self._accepted_product_snapshot = None
        self.csv_waypoints = total
        self.csv_groups = group_count
        self.csv_estimated_seconds = estimated_seconds
        self._update_csv_status()
        self._log(
            f"{translate('CSV LOADED')}: {path} "
            f"({total} {translate('WAYPOINTS')}, {group_count} {translate('GROUPS')})"
        )
        if self._is_at4_csv(path):
            self._log("AT4 compensated CSV loaded. Use RUN ORIGINAL CSV for direct timed simulation motion.")
        # Both AT2 and AT4 TCP columns are already in Robot 1 base-frame metres.
        # The existing RViz visualizer reads those columns without transforming
        # them; world_x_m is extra metadata, not a second TCP X offset.
        # Never register collision geometry from the CSV-only display.
        self._start_csv_visualization(path, register_collision=False,
                                      mesh_path=self.product_stl_path)
        self._refresh_controls()

    def open_robot2_csv(self):
        start_dir = (
            self.robot2_csv_path.parent
            if self.robot2_csv_path is not None else self.PAINT_DIR
        )
        filename, _ = QFileDialog.getOpenFileName(
            self,
            translate("LOAD CSV PATH 2"),
            str(start_dir),
            translate("CSV files (*.csv);;All files (*)"),
        )
        if not filename:
            return
        path = Path(filename).expanduser().resolve()
        try:
            total, groups, duration = self._validate_csv(path)
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(
                self, translate("CSV FILE INVALID"),
                translate(f"Robot 2 CSV validation failed: {exc}"),
            )
            return
        self.robot2_csv_path = path
        self.robot2_csv_filename_label.setText(path.name)
        self._log(
            f"ROBOT 2 CSV LOADED: {path} ({total} waypoints, {groups} groups, "
            f"{self._format_duration(duration)})."
        )
        self._start_robot2_csv_visualization(path)
        self._refresh_controls()

    def _start_robot2_csv_visualization(self, csv_path, register_collision=False):
        csv_path = Path(csv_path).resolve()
        if self._closing:
            return
        if (
            self._process_active("robot2_visualization_process")
            or terminal_process_group_exists(
                self._process_groups.get("robot2_visualization_process")
            )
            or "robot2_visualization_process" in self._stopping
        ):
            self._pending_robot2_visualization_csv = csv_path
            self._pending_robot2_visualization_register_collision = bool(register_collision)
            self._request_stop("robot2_visualization_process")
            return

        run_script = self.PUMP_SIM_DIR / "run_robot2.sh"
        if not run_script.is_file():
            QMessageBox.critical(
                self, translate("VISUALIZATION SCRIPT NOT FOUND"),
                translate(f"Cannot find Robot 2 visualization script: {run_script}"),
            )
            return

        collision_ack_path = Path("/tmp/openarmx_robot2_product_collision_scene_ack.json")
        try:
            collision_ack_path.unlink(missing_ok=True)
        except OSError as error:
            self._log(f"Robot 2 collision acknowledgement reset failed: {error}")

        snapshot_path = Path("/tmp/openarmx_robot2_paint_visualization_snapshot.json")
        try:
            snapshot_path.unlink(missing_ok=True)
            Path(str(snapshot_path) + ".ack").unlink(missing_ok=True)
        except OSError as error:
            self._log(f"Robot 2 RViz snapshot reset failed: {error}")

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        defaults = {
            "x": 0.12, "y": 0.725, "z": 0.44,
            "roll": 118.83, "pitch": 16.25, "yaw": -93.64,
        }
        pose = {}
        for key, default in defaults.items():
            value = float(settings.value(f"robot2/product_pose/{key}", default))
            if not math.isfinite(value):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT 2 PRODUCT POSE"),
                    translate(f"Robot 2 product {key.upper()} must be a finite number."),
                )
                return
            pose[key] = value
        pose_args = (
            "--product-position "
            + " ".join(shlex.quote(f"{pose[key]:.6f}") for key in ("x", "y", "z"))
            + " --product-rpy "
            + " ".join(shlex.quote(f"{pose[key]:.6f}") for key in ("roll", "pitch", "yaw"))
        )
        pose_args += " --hide-product"
        if not register_collision:
            pose_args += " --disable-collision-object"
        csv_visual_mesh = self.PUMP_SIM_DIR / "meshes" / "pump_A.STL"
        if not csv_visual_mesh.is_file():
            QMessageBox.warning(
                self, translate("PRODUCT STL NOT FOUND"),
                translate(f"Default CSV visualization STL does not exist: {csv_visual_mesh}"),
            )
            return
        self._log(f"Robot 2 CSV visualization uses default STL: {csv_visual_mesh}")
        command = (
            "unset OPENARMX_PRODUCT_STL && "
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PUMP_SIM_DIR))} && "
            f"exec bash {shlex.quote(str(run_script))} "
            f"{shlex.quote(str(csv_path))} {pose_args}"
        )
        world_defaults = {
            "x": 0.590, "y": 0.005, "z": 1.2,
            "roll": -71.85, "pitch": -23.82, "yaw": 180.0,
        }
        world_pose = {
            key: float(settings.value(f"pump_paint_sim/world_product_pose/{key}", value))
            for key, value in world_defaults.items()
        }
        self._log_robot2_stl_pose_comparison(
            settings,
            tuple(world_pose[key] for key in ("x", "y", "z")),
            tuple(world_pose[key] for key in ("roll", "pitch", "yaw")),
            "Robot 2 CSV STL load",
        )
        self._log(
            "ROBOT 2 PRODUCT POSE FROM PARAMETERS 2: "
            f"position=({pose['x']:.6f}, {pose['y']:.6f}, {pose['z']:.6f}) m, "
            f"rpy=({pose['roll']:.3f}, {pose['pitch']:.3f}, {pose['yaw']:.3f}) deg."
        )
        self._log(
            f"Starting Robot 2 CSV path visualization (shared World product is managed centrally): {csv_path}"
        )
        self._launch_managed_process(
            "robot2_visualization_process", command, self.PUMP_SIM_DIR,
            "ROBOT 2 PRODUCT / CSV VISUALIZATION",
        )

    def run_original_csv2(self):
        if (
            self._process_active("robot2_home_process")
            or terminal_process_group_exists(
                self._process_groups.get("robot2_home_process")
            )
            or "robot2_home_process" in self._stopping
        ):
            QMessageBox.warning(
                self, translate("ROBOT MOTION IN PROGRESS"),
                translate("Wait until Robot 2 home motion has finished."),
            )
            return
        if self._process_active("robot2_painting_process") or terminal_process_group_exists(
            self._process_groups.get("robot2_painting_process")
        ):
            return
        if self._environment_mode != "simulation" or not self._process_active("environment_process"):
            QMessageBox.warning(
                self, translate("SIMULATION REQUIRED"),
                translate("Start the simulation environment before running Robot 2 CSV."),
            )
            return
        csv_path = self.robot2_csv_path
        if csv_path is None or not csv_path.is_file():
            QMessageBox.warning(
                self, translate("CSV PATH REQUIRED"),
                translate("Load a valid Robot 2 CSV before starting RUN ORIGINAL CSV 2."),
            )
            return
        if any(Path(str(csv_path)+suffix).is_file() for suffix in (".plan.json",".joints.json")):
            QMessageBox.warning(self,"Validated painting",
                "Analyse Trajectory 2 sidecars are for stationary Robot 1; no legacy controller fallback.")
            return
        try:
            if self._is_at4_csv(csv_path):
                raise ValueError("AT4 exports are for Robot 1 simulation replay only.")
            self._validate_csv(csv_path)
            settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
            settings.beginGroup("robot2")
            velocity = float(settings.value("painting_motion/velocity_scale", 1.00))
            acceleration = float(settings.value("painting_motion/acceleration_scale", 0.80))
            position_tolerance = float(settings.value("tcp_verification/position_tolerance_mm", 10.0))
            orientation_tolerance = float(settings.value("tcp_verification/orientation_tolerance_degrees", 3.0))
        except (OSError, ValueError, TypeError, UnicodeError) as exc:
            QMessageBox.warning(
                self, translate("INVALID ROBOT 2 PARAMETERS"),
                translate(f"Robot 2 CSV settings are invalid: {exc}"),
            )
            return
        if not 0.0 < velocity <= 1.0 or not 0.01 <= acceleration <= 3.0:
            QMessageBox.warning(
                self, translate("INVALID ROBOT 2 MOTION SCALE"),
                translate("Robot 2 velocity must be in (0, 1] and acceleration in [0.01, 3.00]."),
            )
            return
        script = self.PAINT_DIR / "openarmx_robot2_csv_tcp_path.py"
        if not script.is_file():
            QMessageBox.critical(
                self, translate("PAINT PROGRAM NOT FOUND"),
                translate(f"Cannot find Robot 2 CSV program: {script}"),
            )
            return
        if self._csv_test_product_pose_ready_for != 2:
            self._queue_csv_run_after_product_sync(2)
            return
        self._csv_test_product_pose_ready_for = None
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            "unset GTK_PATH && "
            f"exec python3 {shlex.quote(str(script))} "
            f"--csv {shlex.quote(str(csv_path))} "
            f"--velocity-scale {velocity:.2f} "
            f"--acceleration-scale {acceleration:.2f} "
            f"--verify-position-tolerance-mm {position_tolerance:.1f} "
            f"--verify-orientation-tolerance-deg {orientation_tolerance:.1f}"
        )
        self._log(f"Starting Robot 2 original CSV independently: {csv_path}")
        collision_wait_started_at = time.time()
        self._start_robot2_csv_visualization(csv_path, register_collision=True)
        self._wait_for_collision_registration(
            2,
            lambda: self._launch_managed_process(
                "robot2_painting_process", command, self.PAINT_DIR,
                "ROBOT 2 CSV PAINTING",
            ),
            collision_wait_started_at,
        )

    def open_robot3_csv(self):
        start_dir = (
            self.robot3_csv_path.parent
            if self.robot3_csv_path is not None else self.PAINT_DIR
        )
        filename, _ = QFileDialog.getOpenFileName(
            self,
            translate("LOAD CSV PATH 3"),
            str(start_dir),
            translate("CSV files (*.csv);;All files (*)"),
        )
        if not filename:
            return
        path = Path(filename).expanduser().resolve()
        try:
            total, groups, duration = self._validate_csv(path)
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(
                self, translate("CSV FILE INVALID"),
                translate(f"Robot 3 CSV validation failed: {exc}"),
            )
            return
        self.robot3_csv_path = path
        self.robot3_csv_filename_label.setText(path.name)
        self._log(
            f"ROBOT 3 CSV LOADED: {path} ({total} waypoints, {groups} groups, "
            f"{self._format_duration(duration)})."
        )
        self._start_robot3_csv_visualization(path)
        self._refresh_controls()

    def _start_robot3_csv_visualization(self, csv_path, register_collision=False):
        csv_path = Path(csv_path).resolve()
        if self._closing:
            return
        if (
            self._process_active("robot3_visualization_process")
            or terminal_process_group_exists(
                self._process_groups.get("robot3_visualization_process")
            )
            or "robot3_visualization_process" in self._stopping
        ):
            self._pending_robot3_visualization_csv = csv_path
            self._pending_robot3_visualization_register_collision = bool(register_collision)
            self._request_stop("robot3_visualization_process")
            return

        run_script = self.PUMP_SIM_DIR / "run_robot3.sh"
        if not run_script.is_file():
            QMessageBox.critical(
                self, translate("VISUALIZATION SCRIPT NOT FOUND"),
                translate(f"Cannot find Robot 3 visualization script: {run_script}"),
            )
            return

        collision_ack_path = Path("/tmp/openarmx_robot3_product_collision_scene_ack.json")
        try:
            collision_ack_path.unlink(missing_ok=True)
        except OSError as error:
            self._log(f"Robot 3 collision acknowledgement reset failed: {error}")

        snapshot_path = Path("/tmp/openarmx_robot3_paint_visualization_snapshot.json")
        try:
            snapshot_path.unlink(missing_ok=True)
            Path(str(snapshot_path) + ".ack").unlink(missing_ok=True)
        except OSError as error:
            self._log(f"Robot 3 RViz snapshot reset failed: {error}")

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        defaults = {
            "x": 0.590, "y": 0.005, "z": 1.2,
            "roll": -71.85, "pitch": -23.82, "yaw": 180.0,
        }
        pose = {}
        for key, default in defaults.items():
            value = float(settings.value(f"robot3/product_pose/{key}", default))
            if not math.isfinite(value):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT 3 PRODUCT POSE"),
                    translate(f"Robot 3 product {key.upper()} must be a finite number."),
                )
                return
            pose[key] = value
        pose_args = (
            "--product-position "
            + " ".join(shlex.quote(f"{pose[key]:.6f}") for key in ("x", "y", "z"))
            + " --product-rpy "
            + " ".join(shlex.quote(f"{pose[key]:.6f}") for key in ("roll", "pitch", "yaw"))
        )
        if not register_collision:
            pose_args += " --disable-collision-object"
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PUMP_SIM_DIR))} && "
            f"exec bash {shlex.quote(str(run_script))} "
            f"{shlex.quote(str(csv_path))} {pose_args}"
        )
        self._log(
            "ROBOT 3 PRODUCT POSE FROM PARAMETERS 3: "
            f"position=({pose['x']:.6f}, {pose['y']:.6f}, {pose['z']:.6f}) m, "
            f"rpy=({pose['roll']:.3f}, {pose['pitch']:.3f}, {pose['yaw']:.3f}) deg."
        )
        self._log(
            f"Starting Robot 3 CSV path visualization (shared World product is managed centrally): {csv_path}"
        )
        self._launch_managed_process(
            "robot3_visualization_process", command, self.PUMP_SIM_DIR,
            "ROBOT 3 PRODUCT / CSV VISUALIZATION",
        )

    def run_original_csv3(self):
        if (
            self._process_active("robot3_home_process")
            or terminal_process_group_exists(
                self._process_groups.get("robot3_home_process")
            )
            or "robot3_home_process" in self._stopping
        ):
            QMessageBox.warning(
                self, translate("ROBOT MOTION IN PROGRESS"),
                translate("Wait until Robot 3 home motion has finished."),
            )
            return
        if self._process_active("robot3_painting_process") or terminal_process_group_exists(
            self._process_groups.get("robot3_painting_process")
        ):
            return
        if self._environment_mode != "simulation" or not self._process_active("environment_process"):
            QMessageBox.warning(
                self, translate("SIMULATION REQUIRED"),
                translate("Start the simulation environment before running Robot 3 CSV."),
            )
            return
        csv_path = self.robot3_csv_path
        if csv_path is None or not csv_path.is_file():
            QMessageBox.warning(
                self, translate("CSV PATH REQUIRED"),
                translate("Load a valid Robot 3 CSV before starting RUN ORIGINAL CSV 3."),
            )
            return
        if any(Path(str(csv_path)+suffix).is_file() for suffix in (".plan.json",".joints.json")):
            QMessageBox.warning(self,"Validated painting",
                "Analyse Trajectory 2 sidecars are for stationary Robot 1; no legacy controller fallback.")
            return
        try:
            if self._is_at4_csv(csv_path):
                raise ValueError("AT4 exports are for Robot 1 simulation replay only.")
            self._validate_csv(csv_path)
            settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
            settings.beginGroup("robot3")
            velocity = float(settings.value("painting_motion/velocity_scale", 1.00))
            acceleration = float(settings.value("painting_motion/acceleration_scale", 0.80))
            position_tolerance = float(settings.value("tcp_verification/position_tolerance_mm", 10.0))
            orientation_tolerance = float(settings.value("tcp_verification/orientation_tolerance_degrees", 3.0))
        except (OSError, ValueError, TypeError, UnicodeError) as exc:
            QMessageBox.warning(
                self, translate("INVALID ROBOT 3 PARAMETERS"),
                translate(f"Robot 3 CSV settings are invalid: {exc}"),
            )
            return
        if not 0.0 < velocity <= 1.0 or not 0.01 <= acceleration <= 3.0:
            QMessageBox.warning(
                self, translate("INVALID ROBOT 3 MOTION SCALE"),
                translate("Robot 3 velocity must be in (0, 1] and acceleration in [0.01, 3.00]."),
            )
            return
        script = self.PAINT_DIR / "openarmx_robot3_csv_tcp_path.py"
        if not script.is_file():
            QMessageBox.critical(
                self, translate("PAINT PROGRAM NOT FOUND"),
                translate(f"Cannot find Robot 3 CSV program: {script}"),
            )
            return
        if self._csv_test_product_pose_ready_for != 3:
            self._queue_csv_run_after_product_sync(3)
            return
        self._csv_test_product_pose_ready_for = None
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            "unset GTK_PATH && "
            f"exec python3 {shlex.quote(str(script))} "
            f"--csv {shlex.quote(str(csv_path))} "
            f"--velocity-scale {velocity:.2f} "
            f"--acceleration-scale {acceleration:.2f} "
            f"--verify-position-tolerance-mm {position_tolerance:.1f} "
            f"--verify-orientation-tolerance-deg {orientation_tolerance:.1f}"
        )
        self._log(f"Starting Robot 3 original CSV independently: {csv_path}")
        collision_wait_started_at = time.time()
        self._start_robot3_csv_visualization(csv_path, register_collision=True)
        self._wait_for_collision_registration(
            3,
            lambda: self._launch_managed_process(
                "robot3_painting_process", command, self.PAINT_DIR,
                "ROBOT 3 CSV PAINTING",
            ),
            collision_wait_started_at,
        )

    def _return_robot_to_home(self, robot_number):
        """Move one simulation-only robot to its independently verified home pose."""
        if self._environment_mode != "simulation" or not (
            self._process_active("environment_process")
            or terminal_process_group_exists(
                self._process_groups.get("environment_process")
            )
        ):
            QMessageBox.warning(
                self, translate("SIMULATION ENVIRONMENT REQUIRED"),
                translate(f"Start the simulation environment before returning Robot {robot_number} home."),
            )
            return

        paint_attribute = f"robot{robot_number}_painting_process"
        home_attribute = f"robot{robot_number}_home_process"
        if (
            self._process_active(paint_attribute)
            or terminal_process_group_exists(self._process_groups.get(paint_attribute))
            or paint_attribute in self._stopping
        ):
            QMessageBox.warning(
                self, translate("ROBOT MOTION IN PROGRESS"),
                translate(f"Stop Robot {robot_number} painting before returning it home."),
            )
            return
        if (
            self._process_active(home_attribute)
            or terminal_process_group_exists(self._process_groups.get(home_attribute))
            or home_attribute in self._stopping
        ):
            return

        script = self.PAINT_DIR / f"backhome{robot_number}.py"
        if not script.is_file():
            QMessageBox.critical(
                self, translate("HOME PROGRAM NOT FOUND"),
                translate(f"Cannot find Robot {robot_number} home program: {script}"),
            )
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            f"exec python3 {shlex.quote(str(script))} --arm left --duration 5"
        )
        self._log(f"Starting independent Robot {robot_number} return-to-home motion.")
        self._launch_managed_process(
            home_attribute, command, self.PAINT_DIR,
            f"ROBOT {robot_number} RETURN TO HOME",
        )
        self._refresh_controls()

    def return_to_home2(self):
        self._return_robot_to_home(2)

    def return_to_home3(self):
        self._return_robot_to_home(3)

    def _log_robot2_stl_pose_comparison(self, settings, world_position, world_rpy, source):
        """Compare the Parameters2 Robot 2 pose against the World STL pose."""
        settings.sync()
        local_defaults = {
            "x": 0.12, "y": 0.725, "z": 0.44,
            "roll": 118.83, "pitch": 16.25, "yaw": -93.64,
        }
        base_defaults = {
            "x": 0.3945, "y": -0.5000, "z": 0.5000,
            "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
        }
        local_values = {
            key: float(settings.value(f"robot2/product_pose/{key}", value))
            for key, value in local_defaults.items()
        }
        base_values = {
            key: float(settings.value(f"robot2/world_pose/{key}", value))
            for key, value in base_defaults.items()
        }
        local_position = tuple(local_values[key] for key in ("x", "y", "z"))
        local_rpy = tuple(local_values[key] for key in ("roll", "pitch", "yaw"))
        base_position = tuple(base_values[key] for key in ("x", "y", "z"))
        base_rpy = tuple(base_values[key] for key in ("roll", "pitch", "yaw"))
        robot2_world_position, robot2_world_rpy = _robot_base_pose_to_world(
            local_position, local_rpy, base_position, base_rpy
        )
        world_as_robot2_position, world_as_robot2_rpy = _world_pose_to_robot_base(
            world_position, world_rpy, base_position, base_rpy
        )
        position_delta_world = tuple(
            world_position[index] - robot2_world_position[index]
            for index in range(3)
        )
        position_delta_robot2 = tuple(
            world_as_robot2_position[index] - local_position[index]
            for index in range(3)
        )
        orientation_delta = _angle_delta_degrees(world_rpy, robot2_world_rpy)
        self._log(f"STL POSE COMPARISON ({source}):")
        self._log(
            "  Parameters2 Robot 2 base pose: "
            f"XYZ=({local_position[0]:.6f}, {local_position[1]:.6f}, {local_position[2]:.6f}) m, "
            f"RPY=({local_rpy[0]:.3f}, {local_rpy[1]:.3f}, {local_rpy[2]:.3f}) deg."
        )
        self._log(
            "  Robot 2 base in World: "
            f"XYZ=({base_position[0]:.6f}, {base_position[1]:.6f}, {base_position[2]:.6f}) m, "
            f"RPY=({base_rpy[0]:.3f}, {base_rpy[1]:.3f}, {base_rpy[2]:.3f}) deg."
        )
        self._log(
            "  Parameters2 STL transformed to World: "
            f"XYZ=({robot2_world_position[0]:.6f}, {robot2_world_position[1]:.6f}, "
            f"{robot2_world_position[2]:.6f}) m, "
            f"RPY=({robot2_world_rpy[0]:.3f}, {robot2_world_rpy[1]:.3f}, "
            f"{robot2_world_rpy[2]:.3f}) deg."
        )
        self._log(
            "  Load STL World pose: "
            f"XYZ=({world_position[0]:.6f}, {world_position[1]:.6f}, {world_position[2]:.6f}) m, "
            f"RPY=({world_rpy[0]:.3f}, {world_rpy[1]:.3f}, {world_rpy[2]:.3f}) deg."
        )
        self._log(
            "  World STL expressed in Robot 2 base: "
            f"XYZ=({world_as_robot2_position[0]:.6f}, {world_as_robot2_position[1]:.6f}, "
            f"{world_as_robot2_position[2]:.6f}) m, "
            f"RPY=({world_as_robot2_rpy[0]:.3f}, {world_as_robot2_rpy[1]:.3f}, "
            f"{world_as_robot2_rpy[2]:.3f}) deg."
        )
        self._log(
            "  POSE DELTA (World STL minus Parameters2): "
            f"World XYZ=({position_delta_world[0]:+.6f}, {position_delta_world[1]:+.6f}, "
            f"{position_delta_world[2]:+.6f}) m; "
            f"Robot2 XYZ=({position_delta_robot2[0]:+.6f}, {position_delta_robot2[1]:+.6f}, "
            f"{position_delta_robot2[2]:+.6f}) m; "
            f"RPY=({orientation_delta[0]:+.3f}, {orientation_delta[1]:+.3f}, "
            f"{orientation_delta[2]:+.3f}) deg."
        )

    def _sync_and_log_robot_local_product_poses(self, settings, world_position, world_rpy):
        """Store and report the shared World product pose in each robot base frame."""
        settings.sync()
        robot_bases = {
            2: (
                tuple(float(settings.value(f"robot2/world_pose/{axis}", default))
                      for axis, default in (("x", 0.3945), ("y", -0.5000), ("z", 0.5000))),
                tuple(
                    float(settings.value(f"robot2/world_pose/{axis}", default))
                    for axis, default in (
                        ("roll", 0.0), ("pitch", 0.0), ("yaw", 60.0)
                    )
                ),
            ),
            3: (
                tuple(float(settings.value(f"robot3/world_pose/{axis}", default))
                      for axis, default in (("x", 1.7000), ("y", -0.4500), ("z", 0.8000))),
                tuple(float(settings.value(f"robot3/world_pose/{axis}", default))
                      for axis, default in (("roll", 0.0), ("pitch", 0.0), ("yaw", 90.0))),
            ),
        }
        self._log(
            "STL WORLD PRODUCT POSE: "
            f"position=({world_position[0]:.6f}, {world_position[1]:.6f}, "
            f"{world_position[2]:.6f}) m, "
            f"rpy=({world_rpy[0]:.3f}, {world_rpy[1]:.3f}, {world_rpy[2]:.3f}) deg."
        )
        for robot_number, (base_position, base_rpy) in robot_bases.items():
            local_position, local_rpy = _world_pose_to_robot_base(
                world_position, world_rpy, base_position, base_rpy
            )
            if robot_number == 2:
                prefix = "robot2/shared_world_product_pose"
                for axis, coordinate in zip(("x", "y", "z"), local_position):
                    settings.setValue(f"{prefix}/{axis}", coordinate)
                for axis, angle in zip(("roll", "pitch", "yaw"), local_rpy):
                    settings.setValue(f"{prefix}/{axis}", angle)
            else:
                prefix = f"robot{robot_number}/product_pose"
                for axis, coordinate in zip(("x", "y", "z"), local_position):
                    settings.setValue(f"{prefix}/{axis}", coordinate)
                for axis, angle in zip(("roll", "pitch", "yaw"), local_rpy):
                    settings.setValue(f"{prefix}/{axis}", angle)
            self._log(
                f"STL PRODUCT POSE IN ROBOT {robot_number} BASE: "
                f"position=({local_position[0]:.6f}, {local_position[1]:.6f}, "
                f"{local_position[2]:.6f}) m, "
                f"rpy=({local_rpy[0]:.3f}, {local_rpy[1]:.3f}, "
                f"{local_rpy[2]:.3f}) deg."
            )
        settings.sync()

    def _start_csv_visualization(
        self, csv_path, product_x=None, register_collision=False,
        mesh_path=None, robot1_local_pose=None
    ):
        """Display a Robot 1-frame CSV path and optionally register its selected mesh."""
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
            self._pending_visualization_mesh_path = (
                Path(mesh_path).expanduser().resolve() if mesh_path else None
            )
            self._pending_visualization_product_x = product_x
            self._pending_visualization_robot1_local_pose = (
                dict(robot1_local_pose) if robot1_local_pose is not None else None
            )
            self._pending_visualization_register_collision = bool(register_collision)
            self._request_stop("visualization_process")
            return

        run_script = self.PUMP_SIM_DIR / "run.sh"
        if not run_script.is_file():
            QMessageBox.critical(
                self, translate("VISUALIZATION SCRIPT NOT FOUND"),
                translate(f"Cannot find visualization script: {run_script}"),
            )
            return

        collision_ack_path = Path("/tmp/openarmx_robot1_product_collision_scene_ack.json")
        try:
            collision_ack_path.unlink(missing_ok=True)
        except OSError as error:
            self._log(f"Robot 1 collision acknowledgement reset failed: {error}")

        snapshot_path = Path("/tmp/openarmx_paint_visualization_snapshot.json")
        try:
            snapshot_path.unlink(missing_ok=True)
            Path(str(snapshot_path) + ".ack").unlink(missing_ok=True)
        except OSError as error:
            self._log(f"RVIZ snapshot reset failed (robot control unaffected): {error}")

        settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        settings.sync()
        pose_defaults = {
            "x": 0.590, "y": 0.005, "z": 1.2,
            "roll": -71.85, "pitch": -23.82, "yaw": 180.0,
        }
        pose_values = {
            key: float(settings.value(f"pump_paint_sim/world_product_pose/{key}", default))
            for key, default in pose_defaults.items()
        }
        if product_x is not None:
            pose_values["x"] = float(product_x)
        if self._environment_mode == "real":
            if robot1_local_pose is None:
                local_position, local_rpy = _world_pose_to_robot_base(
                    [pose_values["x"], pose_values["y"], pose_values["z"]],
                    [pose_values["roll"], pose_values["pitch"], pose_values["yaw"]],
                    (0.9400, 0.6550, 0.8000),
                    (0.0, 0.0, 180.0),
                )
            else:
                local_position = tuple(
                    float(robot1_local_pose[key]) for key in ("x", "y", "z")
                )
                local_rpy = tuple(
                    float(robot1_local_pose[key]) for key in ("roll", "pitch", "yaw")
                )
            if not all(math.isfinite(value) for value in (*local_position, *local_rpy)):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT 1 PRODUCT POSE"),
                    translate("The Robot 1 product pose contains a non-finite value."),
                )
                return
            for key, value in zip(("x", "y", "z"), local_position):
                settings.setValue(f"robot1/product_pose/{key}", value)
                settings.setValue(f"pump_paint_sim/product_pose/{key}", value)
            for key, value in zip(("roll", "pitch", "yaw"), local_rpy):
                settings.setValue(f"robot1/product_pose/{key}", value)
                settings.setValue(f"pump_paint_sim/product_pose/{key}", value)
            self._log(
                "REAL ROBOT CSV WORLD-TO-ROBOT 1 TRANSFORM: "
                f"world_xyz=({pose_values['x']:.6f}, {pose_values['y']:.6f}, {pose_values['z']:.6f}), "
                f"world_rpy=({pose_values['roll']:.3f}, {pose_values['pitch']:.3f}, {pose_values['yaw']:.3f}), "
                f"robot1_xyz=({local_position[0]:.6f}, {local_position[1]:.6f}, {local_position[2]:.6f}), "
                f"robot1_rpy=({local_rpy[0]:.3f}, {local_rpy[1]:.3f}, {local_rpy[2]:.3f})."
            )
        else:
            self._sync_and_log_robot_local_product_poses(
                settings,
                [pose_values["x"], pose_values["y"], pose_values["z"]],
                [pose_values["roll"], pose_values["pitch"], pose_values["yaw"]],
            )
        settings.sync()
        robot1_local_pose = {
            key: float(settings.value(f"robot1/product_pose/{key}", 0.0))
            for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        if not all(math.isfinite(value) for value in robot1_local_pose.values()):
            QMessageBox.warning(
                self, translate("INVALID ROBOT 1 PRODUCT POSE"),
                translate("Robot 1 product position and orientation must be finite numbers."),
            )
            return
        pose_arguments = (
            "--product-frame openarmx_body_link0 --product-position "
            + " ".join(
                shlex.quote(f"{robot1_local_pose[key]:.6f}")
                for key in ("x", "y", "z")
            )
            + " --product-rpy "
            + " ".join(
                shlex.quote(f"{robot1_local_pose[key]:.6f}")
                for key in ("roll", "pitch", "yaw")
            )
        )
        pose_arguments += " --hide-product"
        if not register_collision:
            pose_arguments += " --disable-collision-object"
        csv_visual_mesh = (
            Path(mesh_path).expanduser().resolve()
            if mesh_path else self.PUMP_SIM_DIR / "meshes" / "pump_A.STL"
        )
        if not csv_visual_mesh.is_file():
            QMessageBox.warning(
                self, translate("STL FILE REQUIRED"),
                translate(f"Cannot find the selected STL mesh: {csv_visual_mesh}"),
            )
            return
        mesh_environment = (
            "OPENARMX_PRODUCT_STL=" + shlex.quote(str(csv_visual_mesh)) + " "
            if mesh_path else "unset OPENARMX_PRODUCT_STL && "
        )
        self._log(f"Robot 1 CSV visualization mesh: {csv_visual_mesh}")
        command = (
            mesh_environment
            + "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PUMP_SIM_DIR))} && "
            f"exec bash {shlex.quote(str(run_script))} "
            f"{shlex.quote(str(csv_path))} {pose_arguments}"
        )
        self._log(f"Starting Robot 1 local-frame STL and CSV path visualization: {csv_path}")
        self._launch_managed_process(
            "visualization_process", command, self.PUMP_SIM_DIR,
            "PAINT PATH / PRODUCT COLLISION",
        )

    def _start_stl_visualization(self, product_x=None, robot1_local_pose=None):
        """Display and register the selected STL without requiring a CSV."""
        if self._closing or self.product_stl_path is None:
            return
        if (
            self._process_active("stl_visualization_process")
            or terminal_process_group_exists(
                self._process_groups.get("stl_visualization_process")
            )
            or "stl_visualization_process" in self._stopping
        ):
            self._pending_stl_visualization = True
            self._pending_stl_robot1_local_pose = (
                dict(robot1_local_pose) if robot1_local_pose is not None else None
            )
            self._request_stop("stl_visualization_process")
            return

        run_script = self.PUMP_SIM_DIR / "run.sh"
        if not run_script.is_file():
            QMessageBox.critical(
                self, translate("VISUALIZATION SCRIPT NOT FOUND"),
                translate(f"Cannot find STL visualization script: {run_script}"),
            )
            return

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        defaults = {
            "x": 0.590, "y": 0.005, "z": 1.2,
            "roll": -71.85, "pitch": -23.82, "yaw": 180.0,
        }
        world_pose = {
            key: float(settings.value(f"pump_paint_sim/world_product_pose/{key}", value))
            for key, value in defaults.items()
        }
        if product_x is not None:
            world_pose["x"] = float(product_x)
        world_position = [world_pose["x"], world_pose["y"], world_pose["z"]]
        world_rpy = [world_pose["roll"], world_pose["pitch"], world_pose["yaw"]]
        if not all(math.isfinite(value) for value in world_position + world_rpy):
            QMessageBox.warning(
                self, translate("INVALID WORLD PRODUCT POSE"),
                translate("The World product position and orientation must be finite numbers."),
            )
            return

        if robot1_local_pose is None:
            robot1_base_position = (0.9400, 0.6550, 0.8000)
            robot1_base_rpy = (0.0, 0.0, 180.0)
            local_position, local_rpy = _world_pose_to_robot_base(
                world_position, world_rpy,
                robot1_base_position, robot1_base_rpy,
            )
        else:
            local_position = tuple(
                float(robot1_local_pose[key]) for key in ("x", "y", "z")
            )
            local_rpy = tuple(
                float(robot1_local_pose[key]) for key in ("roll", "pitch", "yaw")
            )
        pose = dict(zip(
            ("x", "y", "z", "roll", "pitch", "yaw"),
            (*local_position, *local_rpy),
        ))
        if not all(math.isfinite(value) for value in pose.values()):
            QMessageBox.warning(
                self, translate("INVALID ROBOT 1 PRODUCT POSE"),
                translate("The World-to-Robot 1 product pose conversion returned an invalid value."),
            )
            return
        product_frame = "openarmx_body_link0"
        for key in ("x", "y", "z", "roll", "pitch", "yaw"):
            settings.setValue(f"robot1/product_pose/{key}", pose[key])
            settings.setValue(f"pump_paint_sim/product_pose/{key}", pose[key])
        settings.sync()
        self._log(
            "LOAD STL WORLD-TO-ROBOT 1 TRANSFORM: "
            f"world_xyz={tuple(round(value, 6) for value in world_position)}, "
            f"world_rpy={tuple(round(value, 4) for value in world_rpy)}, "
            f"robot1_xyz={tuple(round(value, 6) for value in local_position)}, "
            f"robot1_rpy={tuple(round(value, 4) for value in local_rpy)}."
        )
        position = [pose[key] for key in ("x", "y", "z")]
        rpy = [pose[key] for key in ("roll", "pitch", "yaw")]
        snapshot_path = Path("/tmp/openarmx_stl_visualization_snapshot.json")
        snapshot_payload = {
            "frame_id": product_frame,
            "position": position,
            "rpy": rpy,
            "sequence": time.time_ns(),
        }
        try:
            temporary_snapshot = snapshot_path.with_suffix(".json.tmp")
            temporary_snapshot.write_text(
                json.dumps(snapshot_payload), encoding="utf-8"
            )
            temporary_snapshot.replace(snapshot_path)
            Path("/tmp/openarmx_robot1_stl_collision_scene_ack.json").unlink(missing_ok=True)
        except OSError as error:
            QMessageBox.critical(
                self, translate("PRODUCT POSE UPDATE FAILED"),
                translate(f"Could not prepare the product pose: {error}"),
            )
            return
        pose_arguments = (
            "--product-frame " + shlex.quote(product_frame)
            + " --product-position "
            + " ".join(shlex.quote(repr(float(pose[key]))) for key in ("x", "y", "z"))
            + " --product-rpy "
            + " ".join(shlex.quote(repr(float(pose[key]))) for key in ("roll", "pitch", "yaw"))
        )
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PUMP_SIM_DIR))} && "
            "OPENARMX_PRODUCT_STL="
            + shlex.quote(str(self.product_stl_path))
            + " exec bash "
            + shlex.quote(str(run_script))
            + " "
            + pose_arguments
            + " --snapshot-file /tmp/openarmx_stl_visualization_snapshot.json"
            + " --collision-ack-file /tmp/openarmx_robot1_stl_collision_scene_ack.json"
            + " --node-name paint_product_stl_visualizer"
        )
        self._log(f"Starting STL product visualization and MoveIt collision registration: {self.product_stl_path}")
        self._launch_managed_process(
            "stl_visualization_process", command, self.PUMP_SIM_DIR,
            "PRODUCT STL VISUALIZATION",
        )

    def open_product_stl(self):
        selected, _ = QFileDialog.getOpenFileName(
            self,
            translate("LOAD PRODUCT STL"),
            str(self.product_stl_path.parent) if self.product_stl_path else str(self.PUMP_SIM_DIR / "meshes"),
            "STL Mesh (*.stl *.STL)",
        )
        if not selected:
            return
        path = Path(selected).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".stl":
            QMessageBox.warning(
                self, translate("INVALID STL FILE"),
                translate("Select an existing STL mesh file."),
            )
            return
        self.product_stl_path = path
        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.setValue("pump_paint_sim/product_stl_path", str(path))
        self.load_stl_button.setToolTip(str(path))
        self._log(f"PRODUCT STL SELECTED: {path}; registering in Robot 1 MoveIt.")
        if self.csv_path is not None and self.csv_path.is_file():
            self._start_csv_visualization(self.csv_path, register_collision=False, mesh_path=path)
        started_at = time.time()
        self._start_stl_visualization()
        if self._process_active("environment_process"):
            self._wait_for_collision_registration(
                1, lambda: self._log("SELECTED STL COLLISION REGISTERED."),
                started_at, expected_mesh_path=path, stl_only=True, load_only=True)

    def _update_csv_status(self):
        if self.csv_path is None:
            self.csv_filename_label.setText(translate("NO CSV LOADED"))
            for value_label in self.csv_metric_values.values():
                value_label.setText("--")
        else:
            self.csv_filename_label.setText(self.csv_path.name)
            self.csv_metric_values["waypoints"].setText(str(self.csv_waypoints))
            self.csv_metric_values["groups"].setText(str(self.csv_groups))
            self.csv_metric_values["duration"].setText(
                self._format_duration(self.csv_estimated_seconds)
            )
        for caption_label, source in self.csv_metric_captions.values():
            caption_label.setText(translate(source))

    def retranslate(self):
        for widget, source in self._translation_bindings:
            try:
                widget.setText(translate(source))
            except RuntimeError:
                continue
        for combo, entries in self._combo_translation_bindings:
            for index, (source, _data) in enumerate(entries):
                combo.setItemText(index, translate(source))
        self.view_tabs.setTabText(0, translate("3D PATH VIEW"))
        self.view_tabs.setTabText(1, translate("CAMERA VIEW"))
        self.terminal_tabs.setTabText(
            0, translate("SIMULATION / REAL ROBOT")
        )
        self.terminal_tabs.setTabText(
            1, translate("CONTROL SCRIPTS")
        )
        self._update_csv_status()
        self._refresh_controls()

    def on_startup_calibration_finished(self, success, message=""):
        """Release the startup input lock after CAN and factory-zero calibration."""
        if self._closing or self._startup_calibration_resolved:
            return
        self._startup_calibration_resolved = True
        self._startup_calibration_success = bool(success)
        self._startup_calibration_message = str(message or "")
        if success:
            self._startup_overlay.hide()
            self.environment_status.setText(translate("STARTUP CALIBRATION COMPLETE — SELECT A ROBOT MODE"))
        else:
            self._startup_message_label.setText(
                translate("STARTUP CALIBRATION FAILED — Painting Work remains locked. "
                "Open Device Connection to inspect CAN and retry.")
            )
            QMessageBox.critical(
                self, translate("STARTUP CALIBRATION FAILED"),
                translate("Automatic CAN / motor zero calibration did not complete. ")
                + translate("Painting Work remains locked until startup calibration succeeds.\\n\\n")
                + self._startup_calibration_message,
            )
        self._refresh_controls()

    def on_page_activated(self):
        """Operating modes are selected directly from the left sidebar."""
        self._refresh_controls()

    def _create_startup_overlay(self):
        self._startup_overlay = QFrame(self)
        self._startup_overlay.setStyleSheet("QFrame { background: rgba(4, 9, 14, 238); border: none; }")
        self._startup_overlay.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self._startup_overlay)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addStretch(1)
        title = self._bind_translation(QLabel(), "INITIALIZING CAN COMMUNICATION")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color:#E6F1F7; font-size:20px; font-weight:700; border:none;")
        layout.addWidget(title)
        progress = QProgressBar()
        progress.setRange(0, 0)
        progress.setTextVisible(False)
        progress.setFixedHeight(8)
        progress.setMaximumWidth(420)
        layout.addWidget(progress, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._startup_title_label = title
        self._startup_message_label = self._bind_translation(QLabel(), "Checking left-arm CAN1 and verifying all seven left-arm joints at zero...")
        self._startup_message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._startup_message_label.setWordWrap(True)
        self._startup_message_label.setStyleSheet(
            "color:#AAB8C4; font-size:13px; border:none;"
        )
        layout.addWidget(self._startup_message_label)
        layout.addStretch(1)
        self._startup_overlay.setGeometry(self.rect())
        self._startup_overlay.show()
        self._startup_overlay.raise_()

    def _show_mode_initialization_overlay(self, mode, message):
        """Block Painting Work controls until environment startup and zero verification finish."""
        mode_label = "SIMULATION" if mode == "simulation" else "REAL ROBOT"
        self._startup_title_label.setText(translate("INITIALIZING") + " " + translate(mode_label))
        self._startup_message_label.setText(translate(message))
        self._startup_overlay.setGeometry(self.rect())
        self._startup_overlay.show()
        self._startup_overlay.raise_()
        self._startup_overlay.setFocus(Qt.FocusReason.OtherFocusReason)

    def _hide_mode_initialization_overlay(self):
        """Hide the mode overlay only after startup interlocks have succeeded."""
        if self._startup_calibration_resolved and self._startup_calibration_success:
            self._startup_overlay.hide()

    def resizeEvent(self, event):
        if hasattr(self, "_startup_overlay") and self._startup_overlay.isVisible():
            self._startup_overlay.setGeometry(self.rect())
            self._startup_overlay.raise_()
        super().resizeEvent(event)

    def _toggle_environment(self, mode):
        if self._environment_mode == mode:
            if not self._zero_calibration_completed:
                return
            if (
                self._process_active("painting_process")
                or terminal_process_group_exists(self._process_groups.get("painting_process"))
                or self._process_active("home_process")
                or terminal_process_group_exists(self._process_groups.get("home_process"))
            ):
                QMessageBox.warning(
                    self, translate("ROBOT MOTION IN PROGRESS"),
                    translate("Stop painting and wait for home motion to finish before stopping the environment."),
                )
                return
            self._stop_environment()
            return
        if self._environment_mode is not None:
            return
        self._start_environment(mode)

    def _start_environment(self, mode):
        if self.DEVELOPMENT_MODE and mode != "simulation":
            QMessageBox.warning(
                self, translate("DEVELOPMENT MODE"),
                translate("The development entry point is simulation-only. Use the standard entry point for real robot operation."),
            )
            return
        if not self._startup_calibration_resolved or not self._startup_calibration_success:
            return
        if self._process_active("environment_process") or "environment_process" in self._stopping:
            return
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            QMessageBox.warning(
                self, translate("PAINTING IS RUNNING"),
                translate("Stop painting before changing the robot environment."),
            )
            return

        if not self.MOVEIT_DIR.is_dir():
            QMessageBox.critical(
                self, translate("Launch Directory Not Found"),
                translate(f"{translate('Cannot find directory:')} {self.MOVEIT_DIR}"),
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
                self, translate("Launch Script Not Found"),
                translate(f"{translate('Cannot find launch script:')} {script_path}"),
            )
            return

        calibration_script = self.CONTROLSTATION_DIR / "motor_calibration.py"
        if not self.DEVELOPMENT_MODE and not calibration_script.is_file():
            QMessageBox.critical(
                self, translate("MOTOR CALIBRATION PROGRAM NOT FOUND"),
                translate(f"Cannot find the automatic ZERO POSITION program: {calibration_script}"),
            )
            return

        if mode == "real":
            answer = QMessageBox.warning(
                self,
                translate("REAL ROBOT START"),
                translate("Start the real robot MoveIt environment? Confirm the robot workspace is clear."),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        acceleration_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        raw_acceleration_limits = {
            1: acceleration_settings.value(
                "motion/joint_acceleration_limit",
                acceleration_settings.value("simulation/joint_acceleration_limit", 1),
            ),
            2: acceleration_settings.value("robot2/motion/joint_acceleration_limit", 1),
            3: acceleration_settings.value("robot3/motion/joint_acceleration_limit", 1),
        }
        # An explicit, session-local override is available ONLY for Robot 1
        # fake-hardware simulation. Never save it to the shared real settings.
        simulation_override = (os.environ.get("OPENARMX_SIMULATION_ACCELERATION_LIMIT")
                               if mode == "simulation" else None)
        if simulation_override is not None:
            raw_acceleration_limits[1] = simulation_override
        joint_acceleration_limits = {}
        for robot_number, raw_value in raw_acceleration_limits.items():
            maximum = 20 if robot_number == 1 and simulation_override is not None else 10
            try:
                value = int(str(raw_value).strip())
            except (TypeError, ValueError):
                QMessageBox.warning(
                    self,
                    translate("INVALID JOINT ACCELERATION LIMIT"),
                    translate(
                        f"Robot {robot_number} joint acceleration limit is invalid. "
                        f"Select an integer from 1 to {maximum}."
                    ),
                )
                return
            if not 1 <= value <= maximum:
                QMessageBox.warning(
                    self,
                    translate("INVALID JOINT ACCELERATION LIMIT"),
                    translate(
                        f"Robot {robot_number} joint acceleration limit must be from 1 to {maximum}."
                    ),
                )
                return
            joint_acceleration_limits[robot_number] = value
        joint_acceleration_limit = joint_acceleration_limits[1]

        if mode == "real" and joint_acceleration_limit > 1:
            answer = QMessageBox.warning(
                self,
                translate("REAL ROBOT ACCELERATION TEST"),
                translate(
                    "The selected MoveIt joint acceleration limit is "
                )
                + f"{joint_acceleration_limit} rad/s². "
                + translate(
                    "This value will be assigned to all 14 arm joints in trajectory planning. "
                    "It is not a motor-side safety limit. Keep the workspace clear, "
                    "use a low-risk test motion, and verify measured joint acceleration. "
                    "Do you want to start the real robot environment?"
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        joint_acceleration_export = (
            "export OPENARMX_JOINT_ACCELERATION_LIMIT="
            f"{joint_acceleration_limits[1]} && "
            "export OPENARMX_ROBOT2_JOINT_ACCELERATION_LIMIT="
            f"{joint_acceleration_limits[2]} && "
            "export OPENARMX_ROBOT3_JOINT_ACCELERATION_LIMIT="
            f"{joint_acceleration_limits[3]} && "
        )

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.MOVEIT_DIR))} && "
            "unset GTK_PATH && "
            "export OPENARMX_EMBEDDED_RVIZ=1 && "
            f"{joint_acceleration_export}"
            f"exec bash {shlex.quote(str(script_path))}"
        )
        startup_message = (
            "Starting the simulation. The 3D viewport is loading independently. "
            "Hardware checks are disabled."
            if self.DEVELOPMENT_MODE else
            "Starting the robot environment while the 3D viewport loads independently, "
            "then verifying the left arm's seven joint positions at zero. Please wait..."
        )
        self._show_mode_initialization_overlay(mode, startup_message)
        self._environment_mode = mode
        self._zero_calibration_completed = False
        self._zero_calibration_failed = False
        self._auto_zero_wait_active = True
        self._auto_zero_wait_attempts = 0
        self.environment_status.setText(
            translate("STATUS: STARTING ENVIRONMENT — WAITING FOR RVIZ...")
        )
        self._launch_managed_process(
            "environment_process",
            command,
            self.MOVEIT_DIR,
            "SIMULATION" if mode == "simulation" else "REAL ROBOT",
        )
        self._start_joint_telemetry()
        if self.product_stl_path is not None and self.product_stl_path.is_file():
            self._start_stl_visualization()
        if self.rviz_renderpanel_widget is not None:
            self._log(
                "Launching the RViz RenderPanel asynchronously alongside MoveIt."
            )
            self.rviz_renderpanel_widget.start()
        QTimer.singleShot(500, self._wait_for_environment_before_auto_zero)
        self._refresh_controls()

    def _wait_for_environment_before_auto_zero(self):
        """Continue environment startup without waiting for RViz window embedding."""
        if (
            self._closing
            or not self._auto_zero_wait_active
            or self._environment_mode is None
            or "environment_process" in self._stopping
        ):
            return

        environment_alive = (
            self._process_active("environment_process")
            or terminal_process_group_exists(
                self._process_groups.get("environment_process")
            )
        )
        if not environment_alive:
            self._auto_zero_wait_active = False
            self._zero_calibration_failed = True
            self.environment_status.setText(
                translate("STATUS: ENVIRONMENT FAILED — ZERO NOT RUN")
            )
            self._hide_mode_initialization_overlay()
            self._refresh_controls()
            return

        if self.rviz_renderpanel_widget is not None:
            if not self.rviz_renderpanel_widget.is_running:
                self._log(
                    "Starting the RViz RenderPanel asynchronously; environment startup will not wait for window embedding."
                )
                self.rviz_renderpanel_widget.start()
        else:
            self._log(
                "RViz RenderPanel widget is unavailable; continuing environment startup without the 3D panel."
            )

        self._auto_zero_wait_active = False
        if self.DEVELOPMENT_MODE:
            self._zero_calibration_completed = True
            self._zero_calibration_failed = False
            self.environment_status.setText(
                translate("STATUS: SIMULATION READY — HARDWARE CALIBRATION SKIPPED")
            )
            self._hide_mode_initialization_overlay()
            self._log(
                "Development mode: simulation startup is independent of RViz embedding; hardware calibration is disabled."
            )
            self._refresh_controls()
            return

        self._start_auto_zero_calibration()

    def _start_auto_zero_calibration(self):
        if self.DEVELOPMENT_MODE:
            self._log("Development mode: automatic motor zero calibration is disabled.")
            return
        if (
            self._closing
            or self._environment_mode is None
            or self._zero_calibration_completed
            or self._process_active("zero_calibration_process")
        ):
            return
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.CONTROLSTATION_DIR))} && "
            "exec python3 motor_calibration.py --auto-zero "
            "--duration 5 --timeout 180"
        )
        self._zero_calibration_failed = False
        self.environment_status.setText(
            translate("STATUS: WAITING FOR JOINT FEEDBACK / ZERO CALIBRATION...")
        )
        self._log(
            "RViz is running. Starting motor_calibration.py --auto-zero; "
            "waiting for fresh feedback on all seven left-arm joints and the left arm controller."
        )
        self._launch_managed_process(
            "zero_calibration_process", command,
            self.CONTROLSTATION_DIR, "AUTOMATIC ZERO POSITION"
        )
        self._refresh_controls()

    def _on_renderpanel_embedded(self):
        self._log("RViz 3D render surface embedded into the Control Station.")
        try:
            self._stop_environment_rviz_process()
            self.rviz_status_label.setText(translate("RVIZ  /  EMBEDDED"))
        except Exception as exc:
            self._log(f"Could not close the original RViz window after embedding: {exc}")
        self._refresh_controls()

    def _environment_rviz_is_running(self):
        """Check for RViz started inside the private MoveIt process group."""
        pgid = self._process_groups.get("environment_process")
        if pgid is None or int(pgid) <= 1:
            return False
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if (entry / "comm").read_text().strip() != "rviz2":
                    continue
                stat_fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if int(stat_fields[2]) == int(pgid) and stat_fields[0] != "Z":
                    return True
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
                continue
        return False

    @staticmethod
    def _rviz_process_ids():
        """Return only RViz 2 PIDs owned by this Control Station/domain."""
        pids = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if (entry / "comm").read_text().strip() != "rviz2":
                    continue
                stat_fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if stat_fields[0] != "Z" and owns_process(int(entry.name)):
                    pids.append(int(entry.name))
            except (
                FileNotFoundError, ProcessLookupError, PermissionError,
                ValueError, IndexError,
            ):
                continue
        return pids

    def _rviz_is_running(self):
        return (
            bool(self._rviz_process_ids())
            or self._process_active("rviz_process")
            or (
                self.rviz_renderpanel_widget is not None
                and self.rviz_renderpanel_widget.is_running
            )
        )

    def _stop_rviz_processes(self):
        """Send Ctrl+C-equivalent SIGINT only to RViz processes, never ROS groups."""
        pids = set(self._rviz_process_ids())
        process = self.rviz_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            pid = int(process.processId())
            if pid > 1:
                pids.add(pid)
        if not pids:
            return

        for pid in sorted(pids):
            try:
                if owns_process(pid) or (process is not None and int(process.processId()) == pid):
                    os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass

        def remaining_pids():
            remaining = []
            for pid in pids:
                try:
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    if fields[0] != "Z":
                        remaining.append(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
                    continue
            return remaining

        deadline = time.monotonic() + 3.0
        remaining = remaining_pids()
        while remaining and time.monotonic() < deadline:
            time.sleep(0.05)
            remaining = remaining_pids()

        if remaining:
            self._log(f"RViz did not exit after SIGINT; sending SIGTERM only to RViz PIDs: {remaining}")
            for pid in remaining:
                try:
                    if owns_process(pid) or (process is not None and int(process.processId()) == pid):
                        os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 1.0
            while remaining and time.monotonic() < deadline:
                time.sleep(0.05)
                remaining = remaining_pids()

        for pid in remaining:
            try:
                if owns_process(pid) or (process is not None and int(process.processId()) == pid):
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._log("Ctrl+C-equivalent stop sent only to RViz; MoveIt and other ROS nodes were not signaled.")

    def toggle_rviz(self):
        """Stop RViz completely, then expose Start; never restart in one click."""
        if self._closing:
            return

        if self._rviz_is_running():
            self.rviz_status_label.setText(translate("RVIZ  /  STOPPING..."))
            self.restart_rviz_button.setEnabled(False)
            try:
                self._stop_rviz_processes()
            except Exception as exc:
                self.rviz_status_label.setText(translate("RVIZ  /  STOP FAILED"))
                self._log(f"RViz stop failed: {exc}")
                QMessageBox.critical(self, translate("RVIZ STOP FAILED"), str(exc))
            self._refresh_controls()
            return

        environment_active = (
            self._environment_mode is not None
            or self._process_active("environment_process")
            or terminal_process_group_exists(
                self._process_groups.get("environment_process")
            )
        )
        if not environment_active or "environment_process" in self._stopping:
            QMessageBox.warning(
                self, translate("ROBOT ENVIRONMENT REQUIRED"),
                translate("Start the simulation or real robot environment before starting RViz."),
            )
            return

        self.restart_rviz_button.setEnabled(False)
        self.rviz_status_label.setText(translate("RVIZ  /  STARTING..."))
        try:
            self._start_standalone_rviz()
        except Exception as exc:
            self._rviz_launch_failed = True
            self.rviz_status_label.setText(translate("RVIZ  /  START FAILED"))
            self._log(f"RViz start failed: {exc}")
            QMessageBox.critical(self, translate("RVIZ START FAILED"), str(exc))
            self._refresh_controls()

    def _stop_environment_rviz_process(self):
        """Stop only RViz processes verified inside the MoveIt process group."""
        pgid = self._process_groups.get("environment_process")
        if pgid is None or int(pgid) <= 1:
            raise RuntimeError(
                "The MoveIt environment process group is not verified; "
                "refusing to stop an unverified RViz process."
            )

        def find_environment_rviz_pids():
            matches = []
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if (entry / "comm").read_text().strip() != "rviz2":
                        continue
                    fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                    if fields[0] != "Z" and int(fields[2]) == int(pgid):
                        matches.append(int(entry.name))
                except (
                    FileNotFoundError, ProcessLookupError, PermissionError,
                    ValueError, IndexError,
                ):
                    continue
            return matches

        rviz_pids = find_environment_rviz_pids()
        if not rviz_pids:
            self._log(
                f"No standalone RViz process found in MoveIt process group {pgid}."
            )
            return

        for pid in rviz_pids:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass

        def wait_for_exit(timeout):
            deadline = time.monotonic() + timeout
            remaining = find_environment_rviz_pids()
            while remaining and time.monotonic() < deadline:
                time.sleep(0.05)
                remaining = find_environment_rviz_pids()
            return remaining

        remaining = wait_for_exit(2.0)
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        remaining = wait_for_exit(1.5)
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        remaining = wait_for_exit(0.5)
        if remaining:
            raise RuntimeError(
                "Standalone RViz processes remain after shutdown: "
                + ", ".join(str(pid) for pid in remaining)
            )

        self._log(
            f"Stopped {len(rviz_pids)} standalone RViz process(es) "
            f"in MoveIt process group {pgid}; MoveIt and robot nodes remain running."
        )

    def _start_standalone_rviz(self):
        """Launch RViz independently with the same MoveIt parameters and config."""
        config_path = self.MOVEIT_DIR / "config" / "moveit.rviz"
        if not config_path.is_file():
            raise FileNotFoundError(f"RViz configuration not found: {config_path}")

        parameter_path = "/tmp/openarmx_rviz_restart_params.yaml"
        python_code = (
            "import yaml; "
            "from moveit_configs_utils import MoveItConfigsBuilder; "
            "params = MoveItConfigsBuilder('openarmx_bimanual', "
            "package_name='openarmx_bimanual_moveit_config').to_moveit_configs().to_dict(); "
            f"yaml.safe_dump({{'rviz2': {{'ros__parameters': params}}}}, "
            f"open({parameter_path!r}, 'w'), sort_keys=False)"
        )
        rviz_executable = "/opt/ros/humble/lib/rviz2/rviz2"
        # Sanitize LD_LIBRARY_PATH using resolved paths, not string prefixes:
        # Snap paths can be introduced through symlinks and still win the
        # dynamic-loader search, causing a GLIBC_PRIVATE libpthread mismatch.
        rviz_exec_code = (
            "import os, sys; "
            "paths = os.environ.get('LD_LIBRARY_PATH', '').split(':'); "
            "is_snap = lambda path: (os.path.realpath(path) == '/snap' "
            "or os.path.realpath(path).startswith('/snap/')); "
            "removed = [path for path in paths if path and is_snap(path)]; "
            "safe = [path for path in paths if path and not is_snap(path)]; "
            "(os.environ.__setitem__('LD_LIBRARY_PATH', ':'.join(safe)) if safe "
            "else os.environ.pop('LD_LIBRARY_PATH', None)); "
            "os.environ.pop('LD_PRELOAD', None); "
            "os.environ.pop('LD_AUDIT', None); "
            "print('[RVIZ] Removed Snap library entries:', removed, flush=True); "
            "os.execv(sys.argv[0], [sys.argv[0], '-d', sys.argv[1], "
            "'--ros-args', '--params-file', sys.argv[2]])"
        )
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            "python3 -c " + shlex.quote(python_code) + " && "
            "unset LD_PRELOAD LD_AUDIT && "
            f"python3 -c {shlex.quote(rviz_exec_code)} "
            f"{shlex.quote(rviz_executable)} "
            f"{shlex.quote(str(config_path))} {shlex.quote(parameter_path)}"
        )
        self._pending_rviz_restart = False
        self._rviz_launch_failed = False
        self._launch_managed_process(
            "rviz_process", command, self.MOVEIT_DIR, "RVIZ"
        )
        self.rviz_status_label.setText(translate("RVIZ  /  STARTING..."))
        self._log(
            "RViz launch requested with Snap library paths removed; "
            "MoveIt and motor nodes were not restarted."
        )
        QTimer.singleShot(1500, self._verify_standalone_rviz_start)
        self._refresh_controls()

    def _verify_standalone_rviz_start(self):
        """Report success only if the independently launched RViz is still alive."""
        if self._closing:
            return
        if self._process_active("rviz_process"):
            self._rviz_launch_failed = False
            self.rviz_status_label.setText(translate("RVIZ  /  RUNNING"))
            self._log("RViz process is alive after startup verification.")
        else:
            self._rviz_launch_failed = True
            self.rviz_status_label.setText(translate("RVIZ  /  START FAILED"))
            self._log("RViz exited before startup verification completed.")
        self._refresh_controls()

    def _advance_environment_stop_spinner(self):
        if "environment_process" not in self._stopping:
            self._environment_stop_spinner_timer.stop()
            return
        self._environment_stop_spinner_index = (
            self._environment_stop_spinner_index + 1
        ) % len(self._environment_stop_spinner_frames)
        symbol = self._environment_stop_spinner_frames[
            self._environment_stop_spinner_index
        ]
        button = (
            self.simulation_button
            if self._environment_mode == "simulation"
            else self.real_robot_button
        )
        button.setText(translate(f"{symbol} STOPPING..."))
        button.setEnabled(False)

    def _stop_environment(self):
        if (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
        ):
            QMessageBox.warning(
                self, translate("PAINTING IS RUNNING"),
                translate("Stop painting before stopping the robot environment."),
            )
            return
        if self.rviz_renderpanel_widget is not None:
            self.rviz_renderpanel_widget.stop_async()
        self._request_stop("environment_process")

    def _wait_for_collision_registration(
        self, robot_number, callback, started_at, attempt=0, expected_mesh_path=None, stl_only=False, load_only=False
    ):
        """Start motion only after this robot's current product mesh is in its MoveIt scene."""
        robot_number = int(robot_number)
        if self._closing or (load_only and self.product_stl_path != expected_mesh_path):
            return
        ack_paths = {
            1: Path("/tmp/openarmx_robot1_product_collision_scene_ack.json"),
            2: Path("/tmp/openarmx_robot2_product_collision_scene_ack.json"),
            3: Path("/tmp/openarmx_robot3_product_collision_scene_ack.json"),
        }
        frames = {
            1: "openarmx_body_link0",
            2: "openarmx_robot2_body_link0",
            3: "openarmx_robot3_body_link0",
        }
        services = {
            1: "/apply_planning_scene",
            2: "/robot2/apply_planning_scene",
            3: "/robot3/apply_planning_scene",
        }
        pose_prefix = "robot1/product_pose" if robot_number == 1 else f"robot{robot_number}/product_pose"
        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        expected_position = [
            float(settings.value(f"{pose_prefix}/{axis}", 0.0))
            for axis in ("x", "y", "z")
        ]
        expected_rpy = [
            float(settings.value(f"{pose_prefix}/{axis}", 0.0))
            for axis in ("roll", "pitch", "yaw")
        ]
        ack_path = (Path("/tmp/openarmx_robot1_stl_collision_scene_ack.json")
                    if stl_only and robot_number == 1 else ack_paths[robot_number])
        try:
            if ack_path.is_file():
                ack = json.loads(ack_path.read_text(encoding="utf-8"))
                actual_position = [float(value) for value in ack.get("position", [])]
                actual_rpy = [float(value) for value in ack.get("rpy", [])]
                ack_time = float(ack.get("acknowledged_wall_time", 0.0))
                fresh_stl_snapshot = True
                if stl_only:
                    snapshot = json.loads(Path("/tmp/openarmx_stl_visualization_snapshot.json").read_text(encoding="utf-8"))
                    sequence = int(snapshot["sequence"])
                    fresh_stl_snapshot = (sequence >= int(started_at * 1e9)
                                          and int(ack.get("sequence", -1)) == sequence
                                          and ack_time >= started_at)
                registered = (
                    fresh_stl_snapshot
                    and ack.get("frame_id") == frames[robot_number]
                    and ack.get("collision_object_id") == "pump_collision"
                    and services[robot_number] in ack.get("scene_services", [])
                    and Path(ack.get("collision_mesh_path") or "").resolve()
                    == Path(
                        expected_mesh_path or (self.PUMP_SIM_DIR / "meshes" / "pump_A.STL")
                    ).expanduser().resolve()
                    and len(actual_position) == 3
                    and len(actual_rpy) == 3
                    and ack_time >= started_at - 0.5
                    and all(abs(a - b) <= 1e-5 for a, b in zip(actual_position, expected_position))
                    and all(abs(a - b) <= 1e-4 for a, b in zip(actual_rpy, expected_rpy))
                )
                if registered:
                    self._log(
                        f"ROBOT {robot_number} PRODUCT COLLISION OBJECT VERIFIED IN "
                        f"{frames[robot_number]} ({services[robot_number]})."
                    )
                    callback()
                    return
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass

        if attempt >= 120:
            if load_only:
                self._log("SELECTED STL COLLISION NOT YET CONFIRMED; MoveIt may not be ready. "
                          "Check the MoveIt and STL visualizer logs.")
                return
            if robot_number == 1:
                self._product_arrival_pending = False
            self._log(
                f"ROBOT {robot_number} COLLISION REGISTRATION FAILED OR TIMED OUT; "
                "CSV motion was not started."
            )
            QMessageBox.warning(
                self, translate("PRODUCT COLLISION NOT VERIFIED"),
                translate(
                    f"Robot {robot_number} product collision object was not confirmed in its "
                    "MoveIt planning scene. The CSV trajectory was not started."
                ),
            )
            return
        QTimer.singleShot(
            250,
            lambda: self._wait_for_collision_registration(
                robot_number, callback, started_at, attempt + 1,
                expected_mesh_path, stl_only, load_only,
            ),
        )

    def _queue_csv_run_after_product_sync(self, robot_number):
        """Calculate only the selected robot's local product pose, then run its CSV."""
        robot_number = int(robot_number)
        if robot_number not in (1, 2, 3):
            QMessageBox.warning(
                self, translate("INVALID ROBOT"),
                translate("Select Robot 1, Robot 2, or Robot 3."),
            )
            return

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        try:
            world_position = [
                float(settings.value("pump_paint_sim/world_product_pose/x", 0.590)),
                float(settings.value("pump_paint_sim/world_product_pose/y", 0.005)),
                float(settings.value("pump_paint_sim/world_product_pose/z", 1.2)),
            ]
            world_rpy = [
                float(settings.value(f"pump_paint_sim/world_product_pose/{key}", default))
                for key, default in (("roll", -71.85), ("pitch", -23.82), ("yaw", 180.0))
            ]
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, translate("INVALID PRODUCT POSITION"),
                translate("The selected product position and orientation must be numeric."),
            )
            return

        if not all(math.isfinite(value) for value in (*world_position, *world_rpy)):
            QMessageBox.warning(
                self, translate("INVALID PRODUCT POSITION"),
                translate("The selected product pose contains a non-finite value."),
            )
            return

        if robot_number in (2, 3):
            defaults = {
                2: {
                    "x": 0.3945, "y": -0.5000, "z": 0.5000,
                    "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
                },
                3: {
                    "x": 1.7000, "y": -0.4500, "z": 0.8000,
                    "roll": 0.0, "pitch": 0.0, "yaw": 90.0,
                },
            }[robot_number]
            base_position = [
                float(settings.value(f"robot{robot_number}/world_pose/{axis}", defaults[axis]))
                for axis in ("x", "y", "z")
            ]
            base_rpy = [
                float(settings.value(f"robot{robot_number}/world_pose/{axis}", defaults[axis]))
                for axis in ("roll", "pitch", "yaw")
            ]
            local_position, local_rpy = _world_pose_to_robot_base(
                world_position, world_rpy, base_position, base_rpy
            )
            local_pose = (*local_position, *local_rpy)
            if not all(math.isfinite(value) for value in local_pose):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT PRODUCT POSITION"),
                    translate(f"Robot {robot_number} product pose calculation returned an invalid value."),
                )
                return
            for axis, value in zip(("x", "y", "z"), local_position):
                settings.setValue(f"robot{robot_number}/product_pose/{axis}", value)
            for axis, value in zip(("roll", "pitch", "yaw"), local_rpy):
                settings.setValue(f"robot{robot_number}/product_pose/{axis}", value)
            settings.sync()
            self._log(
                f"ROBOT {robot_number} PRODUCT POSE ONLY: "
                f"position=({local_position[0]:.6f}, {local_position[1]:.6f}, "
                f"{local_position[2]:.6f}) m, "
                f"rpy=({local_rpy[0]:.3f}, {local_rpy[1]:.3f}, {local_rpy[2]:.3f}) deg."
            )
        else:
            base_position = (0.9400, 0.6550, 0.8000)
            base_rpy = (0.0, 0.0, 180.0)
            local_position, local_rpy = _world_pose_to_robot_base(
                world_position, world_rpy, base_position, base_rpy
            )
            if not all(math.isfinite(value) for value in (*local_position, *local_rpy)):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT PRODUCT POSITION"),
                    translate("Robot 1 product pose calculation returned an invalid value."),
                )
                return
            for axis, value in zip(("x", "y", "z"), local_position):
                settings.setValue(f"pump_paint_sim/product_pose/{axis}", value)
                settings.setValue(f"robot1/product_pose/{axis}", value)
            for axis, value in zip(("roll", "pitch", "yaw"), local_rpy):
                settings.setValue(f"pump_paint_sim/product_pose/{axis}", value)
                settings.setValue(f"robot1/product_pose/{axis}", value)
            settings.sync()
            self._log(
                "ROBOT 1 PRODUCT POSE FROM WORLD: "
                f"position=({local_position[0]:.6f}, {local_position[1]:.6f}, "
                f"{local_position[2]:.6f}) m, "
                f"rpy=({local_rpy[0]:.3f}, {local_rpy[1]:.3f}, {local_rpy[2]:.3f}) deg."
            )

        self._csv_test_product_pose_ready_for = robot_number
        if robot_number == 1:
            self.run_original_csv()
        elif robot_number == 2:
            self.run_original_csv2()
        else:
            self.run_original_csv3()

    @staticmethod
    def _is_at4_csv(path):
        if path is None or not Path(path).is_file():
            return False
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            return "world_x_m" in (csv.DictReader(stream).fieldnames or [])

    def _run_at4_replay(self, source_csv):
        """AT4 executes only through its dedicated, fake-hardware joint controller."""
        if self._environment_mode != "simulation" or not self._process_active("environment_process"):
            QMessageBox.warning(self, "AT4 simulation", "Start the simulation environment. AT4 exports are not hardware execution plans.")
            return
        if self._conveyor_sequence is not None or self._conveyor_job_config is not None:
            QMessageBox.warning(self, "AT4 simulation", "Stop the legacy conveyor sequence first.")
            return
        for attr in ("painting_process", "robot2_painting_process", "robot3_painting_process",
                     "home_process", "robot2_home_process", "robot3_home_process",
                     "zero_calibration_process", "conveyor_motion_process"):
            if self._process_active(attr) or terminal_process_group_exists(self._process_groups.get(attr)) or attr in self._stopping:
                QMessageBox.warning(self, "AT4 simulation", f"Wait for {attr} to finish.")
                return
        try:
            if not Path(str(source_csv)+".joints.json").is_file():
                raise ValueError("Keep the matching exported .csv.joints.json beside the AT4 CSV.")
            mesh = self.product_stl_path
            if mesh is None or not mesh.is_file():
                raise ValueError("Load the corresponding product STL.")
            settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
            settings.sync()
            speed = float(settings.value("conveyor/speed_mm_s", 30.0))
            pose = [float(settings.value(f"pump_paint_sim/world_product_pose/{k}", d))
                    for k,d in (("y",.005),("z",1.2),("roll",-71.85),("pitch",-23.82),("yaw",180.))]
            if not all(math.isfinite(v) for v in [speed,*pose]) or speed <= 0:
                raise ValueError("Invalid conveyor settings or product pose.")
            current_x = float(settings.value("pump_paint_sim/world_product_pose/x", .590))
            if not math.isfinite(current_x):
                raise ValueError("Invalid current product World X.")
            script = self.PAINT_DIR / "openarmx_at4_execute.py"
            if not script.is_file():
                raise ValueError("AT4 direct controller script missing; update the repository.")
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "AT4 simulation", str(exc))
            return
        if QMessageBox.question(self, "AT4 — direct simulated controller",
                "Move Robot 1 in the verified fake-hardware simulation using saved joints and conveyor timing. "
                "Approach, painting interpolation and transfers must pass preflight. "
                "No real hardware or spray commands will be sent. Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        args = ["python3", str(script), "--csv", str(source_csv), "--conveyor-mm-s", str(speed),
                "--execute-fake-hardware", "--mesh", str(mesh), "--product-pose", *map(str,pose),
                "--current-x", str(current_x)]
        command = ("source /opt/ros/humble/setup.bash && source ~/openarmx_ws/install/setup.bash && "
                   "unset GTK_PATH && exec " + " ".join(map(shlex.quote,args)))
        self._conveyor_preview_only = True
        self._painting_cycle_completed = False
        self._painting_completion_signal_received = False
        self._painting_stop_requested = False
        self._painting_result_recorded = True
        self._validated_real_motion = False
        self._launch_managed_process("painting_process",command,self.PAINT_DIR,"AT4 DIRECT SIMULATION")
        self._refresh_controls()

    def run_original_csv(self):
        """Run the loaded source CSV unchanged, without waiting for MegaPose."""
        if self._product_wait_armed or self._product_arrival_pending:
            QMessageBox.warning(
                self,
                translate("PAINTING MODE BUSY"),
                translate("Cancel the live product wait or finish the current trajectory before selecting the original CSV mode."),
            )
            return
        if self._live_trajectory_process is not None:
            return
        source_csv = (
            self.csv_path
            if self._environment_mode == "real"
            else (self._source_csv_path or self.csv_path)
        )
        if source_csv is None or not source_csv.is_file():
            QMessageBox.warning(
                self,
                translate("CSV PATH REQUIRED"),
                translate("Load a valid original painting CSV before starting the original CSV mode."),
            )
            return
        try:
            total, group_count, estimated_seconds = self._validate_csv(source_csv)
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(
                self,
                translate("CSV FILE INVALID"),
                translate(f"The original CSV failed validation: {exc}"),
            )
            return

        try:
            if self._is_at4_csv(source_csv):
                self._run_at4_replay(source_csv)
                return
        except (OSError, UnicodeError, csv.Error) as exc:
            QMessageBox.warning(self, "AT4 replay", str(exc))
            return

        # Standalone Robot 1 uses the validated controller in either environment.
        # Keep the three-robot conveyor sequence on its existing controller.
        standalone = self._conveyor_sequence is None and self._conveyor_job_config is None
        companion = Path(str(source_csv) + ".plan.json")
        use_validated = standalone and self._environment_mode in ("simulation","real") and companion.is_file()
        try:
            with source_csv.open(newline="",encoding="utf-8-sig") as stream:
                bore_csv="surface_point_source" in (csv.DictReader(stream).fieldnames or [])
        except (OSError, UnicodeError, csv.Error) as exc:
            QMessageBox.warning(self,"Validated painting",str(exc))
            return
        has_analysis_companion=companion.is_file() or Path(str(source_csv)+".joints.json").is_file()
        if (bore_csv or has_analysis_companion or standalone) and not use_validated:
            # A plain nine-column fixed-X CSV cannot carry the old bore/reset
            # marker. Never silently dispatch it to the legacy controller.
            QMessageBox.warning(self,"Validated painting",
                "Stationary RUN ORIGINAL CSV requires the exact Analyse Trajectory 2 CSV and matching .plan.json in simulation and real mode. No legacy fallback.")
            return

        selected_mesh = None
        if self.product_stl_path is not None:
            selected_mesh = self.product_stl_path
        if use_validated or self._environment_mode == "real":
            if selected_mesh is None or not selected_mesh.is_file():
                QMessageBox.warning(
                    self, translate("STL FILE REQUIRED"),
                    translate("Load the product STL before running this CSV."),
                )
                return

        if self._csv_test_product_pose_ready_for != 1:
            self._queue_csv_run_after_product_sync(1)
            return
        self._csv_test_product_pose_ready_for = None

        if standalone and self._environment_mode == "simulation" and not use_validated:
            # Ordinary original CSVs still work, but never silently send an
            # analysis export without a joint plan to the old IK controller.
            if QMessageBox.question(
                self, "No validated joint plan",
                "No matching .plan.json exists. Export a complete Analyse Trajectory 2 "
                "result to use the new controller. Run this CSV with the legacy TCP controller instead?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return

        self.csv_path = source_csv
        self._accepted_product_snapshot = None
        self.csv_waypoints = total
        self.csv_groups = group_count
        self.csv_estimated_seconds = estimated_seconds
        self._update_csv_status()
        self._log(
            f"ORIGINAL CSV MODE SELECTED: {source_csv}; "
            f"{total} waypoints, {group_count} groups. "
            "No MegaPose snapshot or trajectory transformation will be used."
        )
        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        settings.sync()
        initial_x = float(settings.value("pump_paint_sim/world_product_pose/x", 0.590))
        if use_validated:
            # The STL-only visualizer owns registration; the CSV viewer never
            # registers a second/default mesh. Wait for this exact fresh STL.
            started_at = time.time()
            local_pose = None
            if self._environment_mode == "real":
                local_pose = {key: float(settings.value(f"robot1/product_pose/{key}", 0.0))
                              for key in ("x", "y", "z", "roll", "pitch", "yaw")}
                if not all(math.isfinite(value) for value in local_pose.values()):
                    QMessageBox.warning(self, "Validated painting", "Invalid Robot 1 product pose.")
                    return
            self._start_csv_visualization(source_csv, product_x=initial_x,
                                          register_collision=False, mesh_path=selected_mesh,
                                          robot1_local_pose=local_pose)
            self._start_stl_visualization(robot1_local_pose=local_pose)
            self._log("RUN ORIGINAL CSV: waiting for selected STL collision registration; "
                      "validated Robot 1 controller will verify live geometry and pose.")
            self._product_arrival_pending = True
            self._wait_for_collision_registration(
                1, lambda: self.toggle_painting(validated_csv=source_csv),
                started_at, expected_mesh_path=selected_mesh, stl_only=True)
            return
        collision_wait_started_at = time.time()
        robot1_local_pose = None
        if self._environment_mode == "real":
            settings.sync()
            robot1_local_pose = {
                key: float(settings.value(f"robot1/product_pose/{key}", 0.0))
                for key in ("x", "y", "z", "roll", "pitch", "yaw")
            }
            if not all(math.isfinite(value) for value in robot1_local_pose.values()):
                QMessageBox.warning(
                    self, translate("INVALID ROBOT 1 PRODUCT POSE"),
                    translate("The current World-to-Robot 1 product pose is invalid."),
                )
                return
            self._log(
                "REAL ROBOT CSV START: using one World-pose snapshot for both the "
                "selected STL display and its Robot 1 collision object."
            )
            self._start_stl_visualization(robot1_local_pose=robot1_local_pose)
        self._start_csv_visualization(
            source_csv,
            product_x=initial_x,
            register_collision=True,
            mesh_path=selected_mesh,
            robot1_local_pose=robot1_local_pose,
        )
        self._product_arrival_pending = True
        self._wait_for_collision_registration(
            1,
            self.toggle_painting,
            collision_wait_started_at,
            expected_mesh_path=selected_mesh,
        )

    def _build_conveyor_preview_csv(self, settings, initial_x):
        """Merge the three original CSV paths into one static World-aligned preview."""
        robot_specs = (
            (1, self.csv_path, {
                "x": 0.9400, "y": 0.6550, "z": 0.8000,
                "roll": 0.0, "pitch": 0.0, "yaw": 180.0,
            }),
            (2, self.robot2_csv_path, {
                "x": 0.3945, "y": -0.5000, "z": 0.5000,
                "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
            }),
            (3, self.robot3_csv_path, {
                "x": 1.7000, "y": -0.4500, "z": 0.8000,
                "roll": 0.0, "pitch": 0.0, "yaw": 90.0,
            }),
        )
        robot_bases = {}
        trigger_positions = {}
        for robot_number, source, defaults in robot_specs:
            if source is None or not Path(source).is_file():
                raise ValueError(f"Robot {robot_number} CSV is not loaded.")
            raw_trigger = settings.value(
                f"conveyor/robot{robot_number}_csv_start_x_world_m", None
            )
            if raw_trigger is None:
                raise ValueError(
                    f"Robot {robot_number} CSV start X is missing from Parameters."
                )
            trigger_x = float(raw_trigger)
            base = {
                key: float(settings.value(
                    f"robot{robot_number}/world_pose/{key}", default
                ))
                for key, default in defaults.items()
            }
            values = [trigger_x, *base.values()]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"Robot {robot_number} conveyor placement contains a non-finite value."
                )
            trigger_positions[robot_number] = trigger_x
            robot_bases[robot_number] = base

        robot1_base = robot_bases[1]
        robot1_position = tuple(robot1_base[key] for key in ("x", "y", "z"))
        robot1_q = _rpy_to_quaternion(
            robot1_base["roll"], robot1_base["pitch"], robot1_base["yaw"]
        )
        inverse_robot1_q = (-robot1_q[0], -robot1_q[1], -robot1_q[2], robot1_q[3])

        output_path = Path("/tmp/openarmx_conveyor_three_robot_preview.csv")
        output_rows = []
        output_fields = None
        for robot_number, source, _defaults in robot_specs:
            source = Path(source).expanduser().resolve()
            with source.open("r", newline="", encoding="utf-8-sig") as stream:
                sample = stream.read(4096)
                stream.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\\t")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(stream, dialect=dialect)
                if not reader.fieldnames:
                    raise ValueError(f"Robot {robot_number} CSV header is missing.")
                fieldnames = list(reader.fieldnames)
                normalized = {name.strip().lower(): name for name in fieldnames}
                required = {"x", "y", "z", "qx", "qy", "qz", "qw", "group_id"}
                missing = required - set(normalized)
                if missing:
                    raise ValueError(
                        f"Robot {robot_number} CSV is missing columns: "
                        + ", ".join(sorted(missing))
                    )
                if output_fields is None:
                    output_fields = fieldnames
                    output_normalized = normalized
                elif set(normalized) != set(output_normalized):
                    raise ValueError(
                        "Robot 1, 2, and 3 CSV files must use the same column names."
                    )

                base = robot_bases[robot_number]
                base_position = tuple(base[key] for key in ("x", "y", "z"))
                base_q = _rpy_to_quaternion(
                    base["roll"], base["pitch"], base["yaw"]
                )
                conveyor_offset = trigger_positions[robot_number] - initial_x
                for row_index, source_row in enumerate(reader, start=1):
                    try:
                        local_position = tuple(
                            float(source_row[normalized[key]])
                            for key in ("x", "y", "z")
                        )
                        local_q = tuple(
                            float(source_row[normalized[key]])
                            for key in ("qx", "qy", "qz", "qw")
                        )
                    except (TypeError, ValueError, KeyError) as error:
                        raise ValueError(
                            f"Robot {robot_number} CSV waypoint {row_index} is invalid: {error}"
                        ) from error
                    if not all(math.isfinite(value) for value in (*local_position, *local_q)):
                        raise ValueError(
                            f"Robot {robot_number} CSV waypoint {row_index} is not finite."
                        )
                    q_norm = math.sqrt(sum(value * value for value in local_q))
                    if q_norm < 1e-12:
                        raise ValueError(
                            f"Robot {robot_number} CSV waypoint {row_index} has an invalid quaternion."
                        )
                    local_q = tuple(value / q_norm for value in local_q)

                    world_offset = _quaternion_rotate_vector(base_q, local_position)
                    world_position = tuple(
                        base_position[index] + world_offset[index]
                        for index in range(3)
                    )
                    world_position = (
                        world_position[0] + conveyor_offset,
                        world_position[1],
                        world_position[2],
                    )
                    robot1_local = _quaternion_rotate_vector(
                        inverse_robot1_q,
                        tuple(
                            world_position[index] - robot1_position[index]
                            for index in range(3)
                        ),
                    )
                    world_q = _quaternion_multiply(base_q, local_q)
                    robot1_local_q = _quaternion_multiply(
                        inverse_robot1_q, world_q
                    )
                    q_norm = math.sqrt(sum(value * value for value in robot1_local_q))
                    robot1_local_q = tuple(
                        value / q_norm for value in robot1_local_q
                    )

                    merged_row = {
                        name: source_row.get(name, "") for name in output_fields
                    }
                    for key, value in zip(("x", "y", "z"), robot1_local):
                        merged_row[output_normalized[key]] = f"{value:.9f}"
                    for key, value in zip(("qx", "qy", "qz", "qw"), robot1_local_q):
                        merged_row[output_normalized[key]] = f"{value:.9f}"
                    merged_row[output_normalized["group_id"]] = (
                        f"robot{robot_number}_{source_row[normalized['group_id']]}"
                    )
                    output_rows.append(merged_row)

        if not output_fields or not output_rows:
            raise ValueError("No trajectory points were available for the three-robot preview.")
        with output_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=output_fields)
            writer.writeheader()
            writer.writerows(output_rows)

        self._log(
            "STATIC THREE-ROBOT PATH PREVIEW: "
            + ", ".join(
                f"Robot {robot}: trigger X={trigger_positions[robot]:.3f} m, "
                f"{sum(1 for row in output_rows if str(row[output_normalized['group_id']]).startswith(f'robot{robot}_'))} points"
                for robot in (1, 2, 3)
            )
            + "; source CSV files were not modified; collision checking is disabled."
        )
        return output_path

    def start_conveyor_painting(self):
        """Start the camera-independent conveyor job using the selected CSV."""
        if self._product_arrival_pending or self._process_active("painting_process"):
            return
        if not self._process_active("environment_process"):
            QMessageBox.warning(
                self, translate("ROBOT ENVIRONMENT REQUIRED"),
                translate("Start the simulation or real robot environment first."),
            )
            return
        if self._environment_mode != "simulation":
            QMessageBox.warning(
                self, translate("SIMULATION REQUIRED"),
                translate("The three-robot conveyor sequence is simulation-only."),
            )
            return
        for attribute in (
            "painting_process", "robot2_painting_process", "robot3_painting_process",
            "home_process", "robot2_home_process", "robot3_home_process",
            "conveyor_motion_process",
        ):
            if self._process_active(attribute) or terminal_process_group_exists(
                self._process_groups.get(attribute)
            ):
                QMessageBox.warning(
                    self, translate("ROBOT MOTION IN PROGRESS"),
                    translate(f"Wait for {attribute} to finish before starting the conveyor sequence."),
                )
                return

        if self.csv_path is None or not self.csv_path.is_file():
            QMessageBox.warning(
                self, translate("CSV PATH REQUIRED"),
                translate("Load a CSV trajectory before starting conveyor painting."),
            )
            return
        if self._process_active("home_process"):
            QMessageBox.warning(
                self, translate("HOME MOTION IN PROGRESS"),
                translate("Wait for the home motion to finish before starting painting."),
            )
            return

        try:
            if self._is_at4_csv(self._source_csv_path or self.csv_path):
                self._run_at4_replay(self._source_csv_path or self.csv_path)
                return
            if any(self._is_at4_csv(p) for p in (self.robot2_csv_path,self.robot3_csv_path)):
                raise ValueError("AT4 replay is Robot 1 only; no legacy conveyor fallback.")
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            QMessageBox.warning(self,"AT4 replay",str(exc))
            return

        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        tracking_mode = (
            self.product_tracking_mode_combo.currentData()
            if hasattr(self, "product_tracking_mode_combo") else "virtual"
        )
        try:
            live_megapose_x = self._last_megapose_x
            initial_x = float(
                live_megapose_x
                if tracking_mode == "megapose" and live_megapose_x is not None
                else settings.value(
                    "pump_paint_sim/world_product_pose/x"
                    if tracking_mode == "megapose"
                    else "conveyor/initial_product_x_m",
                    0.590 if tracking_mode == "megapose" else 0.0,
                )
            )
            target_x = 5.1
            product_y = float(settings.value("pump_paint_sim/world_product_pose/y", 0.005))
            product_z = float(settings.value("pump_paint_sim/world_product_pose/z", 1.2))
            raw_conveyor_speed = settings.value("conveyor/speed_mm_s", None)
            conveyor_speed = 30.0 if raw_conveyor_speed is None else float(raw_conveyor_speed)
            product_rpy = [
                float(settings.value(f"pump_paint_sim/world_product_pose/{key}", default))
                for key, default in (("roll", -71.85), ("pitch", -23.82), ("yaw", 180.0))
            ]
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, translate("INVALID CONVEYOR PARAMETERS"),
                translate("Conveyor and product pose parameters must be numeric."),
            )
            return
        values = [initial_x, target_x, product_y, product_z, *product_rpy]
        if tracking_mode == "virtual":
            values.append(conveyor_speed)
        if not all(math.isfinite(value) for value in values):
            QMessageBox.warning(
                self, translate("INVALID CONVEYOR PARAMETERS"),
                translate("Conveyor parameters contain a non-finite value."),
            )
            return
        if tracking_mode == "virtual" and not 0.0 <= conveyor_speed <= 30.0:
            QMessageBox.warning(
                self, translate("INVALID CONVEYOR SPEED"),
                translate("Conveyor speed must be between 0 and 30 mm/s."),
            )
            return
        if (
            tracking_mode == "virtual"
            and abs(initial_x - target_x) > 1e-6
            and conveyor_speed <= 0.0
        ):
            QMessageBox.warning(
                self, translate("CONVEYOR SPEED REQUIRED"),
                translate("Set a positive conveyor speed before waiting for the product."),
            )
            return

        if tracking_mode == "megapose":
            pose_age = (
                time.monotonic() - self._last_megapose_pose_received_at
                if self._last_megapose_pose_received_at is not None else float("inf")
            )
            if pose_age > 1.0 or self._last_megapose_x is None:
                QMessageBox.warning(
                    self, translate("MEGAPOSE TRACKING REQUIRED"),
                    translate(
                        "Wait until MegaPose is providing fresh product position data "
                        "before starting the MegaPose conveyor sequence."
                    ),
                )
                return

        try:
            total, group_count, estimated_seconds = self._validate_csv(self.csv_path)
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(
                self, translate("CSV FILE INVALID"),
                translate(f"The selected CSV failed validation: {exc}"),
            )
            return

        self.csv_waypoints = total
        self.csv_groups = group_count
        self.csv_estimated_seconds = estimated_seconds
        self._update_csv_status()
        self._conveyor_job_config = {
            "initial_x": initial_x,
            "target_x": target_x,
            "product_y": product_y,
            "product_z": product_z,
            "conveyor_speed_mm_s": conveyor_speed,
            "product_rpy": product_rpy,
        }
        self._accepted_product_snapshot = None
        try:
            preview_csv = self._build_conveyor_preview_csv(settings, initial_x)
        except (OSError, ValueError, TypeError, csv.Error) as exc:
            QMessageBox.warning(
                self, translate("CONVEYOR PATH PREVIEW FAILED"),
                translate(f"Could not position the three original CSV paths: {exc}"),
            )
            self._conveyor_job_config = None
            return
        self._start_csv_visualization(preview_csv, product_x=initial_x)
        trigger_x = {
            robot: float(settings.value(f"conveyor/robot{robot}_csv_start_x_world_m"))
            for robot in (1, 2, 3)
        }
        ordered = [(2, trigger_x[2]), (1, trigger_x[1]), (3, trigger_x[3])]
        valid_station_order = (
            initial_x <= ordered[0][1] < ordered[1][1] < ordered[2][1] <= target_x
            if tracking_mode == "virtual"
            else initial_x < ordered[1][1] < ordered[2][1] <= target_x
        )
        if not valid_station_order:
            QMessageBox.warning(
                self, translate("INVALID CONVEYOR STATION ORDER"),
                translate(
                    "Virtual mode requires the initial X before Robot 2, then Robot 1, "
                    "then Robot 3. MegaPose mode requires the live product X before "
                    "Robot 1 and Robot 3; Robot 2 may already have been reached."
                ),
            )
            self._conveyor_job_config = None
            return
        self._conveyor_sequence = {
            "initial_x": initial_x, "current_x": initial_x, "target_x": target_x,
            "product_y": product_y, "product_z": product_z,
            "speed": conveyor_speed, "rpy": product_rpy,
            "preview_csv": preview_csv,
            "stations": ordered,
            "tracking_mode": tracking_mode,
            "previous_live_x": initial_x,
            "station_armed": False,
            "station_active": False,
        }
        self._conveyor_sequence_waiting_for_pose = False
        self._conveyor_sequence_stage = 0
        self._conveyor_sequence_failed_robots = []
        self._conveyor_sequence_results = {}
        self._conveyor_mode_active = True
        self._conveyor_job_config = None
        self._log(
            f"{tracking_mode.upper()} PRODUCT SEQUENCE ARMED: "
            "Robot 2 RUN ORIGINAL CSV 2 -> Robot 1 RUN ORIGINAL CSV -> "
            "Robot 3 RUN ORIGINAL CSV 3. Each existing button handler is reused."
        )
        if tracking_mode == "virtual":
            self._log(
                "VIRTUAL CONVEYOR: "
                f"mesh-center path X={initial_x:.4f}..{target_x:.4f} m, "
                f"Y={product_y:.4f} m, Z={product_z:.4f} m, "
                f"speed={conveyor_speed:.2f} mm/s."
            )
        else:
            self._log(
                "MEGAPOSE TRACKING: virtual conveyor motion is disabled; "
                "station arrival is triggered only when live World X crosses each "
                "station threshold from below. The simulated product is frozen at the "
                "station while its CSV is running; after completion, the next station "
                "must be approached and crossed again."
            )
        self.product_tracking_mode_combo.setEnabled(False)
        self._conveyor_sequence_move_next()

    def _conveyor_sequence_move_next(self):
        sequence = self._conveyor_sequence
        if sequence is None or self._closing:
            return
        if sequence.get("tracking_mode") == "megapose":
            if self._conveyor_sequence_stage >= len(sequence["stations"]):
                self._log(
                    "MEGAPOSE PRODUCT SEQUENCE FINISHED: "
                    "Robot 2 -> Robot 1 -> Robot 3 completed successfully."
                )
                self._conveyor_sequence = None
                self._conveyor_sequence_active_attribute = None
                self._conveyor_sequence_waiting_for_pose = False
                self._conveyor_mode_active = False
                self.product_tracking_mode_combo.setEnabled(not self._closing)
                self._refresh_controls()
                return
            robot, destination_x = sequence["stations"][
                self._conveyor_sequence_stage
            ]
            current_x = self._last_megapose_x
            pose_age = (
                time.monotonic() - self._last_megapose_pose_received_at
                if self._last_megapose_pose_received_at is not None else float("inf")
            )
            if current_x is None or pose_age > 1.0:
                self._conveyor_sequence_waiting_for_pose = True
                self._log(
                    "MEGAPOSE POSITION IS STALE; waiting for a fresh live World X sample."
                )
                return
            sequence["current_x"] = current_x
            sequence["previous_live_x"] = current_x
            sequence["station_armed"] = current_x < destination_x
            self._conveyor_sequence_waiting_for_pose = True
            if sequence["station_armed"]:
                self._log(
                    f"WAITING FOR MEGAPOSE PRODUCT TO CROSS ROBOT {robot} STATION: "
                    f"target_x={destination_x:.6f} m, current_x={current_x:.6f} m."
                )
            else:
                self._log(
                    f"ROBOT {robot} STATION NOT ARMED: move the product back below "
                    f"X={destination_x:.6f} m, then pass it again."
                )
            return

        stations = sequence["stations"]
        if self._conveyor_sequence_stage < len(stations):
            robot, destination_x = stations[self._conveyor_sequence_stage]
            label = f"ROBOT {robot} STATION"
        else:
            robot = None
            destination_x = sequence["target_x"]
            label = "FINAL CONVEYOR POSITION"
        if abs(destination_x - sequence["current_x"]) <= 1e-6:
            self._conveyor_sequence_arrived(robot)
            return
        script = self.PAINT_DIR / "conveyor_paint_executor.py"
        args = (
            f"--preview-only --preview-csv {shlex.quote(str(sequence['preview_csv']))} "
            f"--initial-x {sequence['current_x']:.6f} --target-x {destination_x:.6f} "
            f"--product-y {sequence['product_y']:.6f} --product-z {sequence['product_z']:.6f} "
            f"--product-rpy " + " ".join(f"{value:.6f}" for value in sequence["rpy"]) +
            f" --conveyor-speed-mm-s {sequence['speed']:.3f}"
        )
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            f"exec python3 {shlex.quote(str(script))} {args}"
        )
        self._conveyor_sequence_motion_destination = destination_x
        self._conveyor_sequence_motion_robot = robot
        self._log(
            f"CONVEYOR MOVING TO {label}: WORLD X={destination_x:.3f} m."
        )
        self._launch_managed_process(
            "conveyor_motion_process", command, self.PAINT_DIR,
            "CONVEYOR PRODUCT MOTION",
        )

    def _conveyor_sequence_arrived(self, robot):
        sequence = self._conveyor_sequence
        if sequence is None:
            return
        if robot is None:
            failed = self._conveyor_sequence_failed_robots
            self._log(
                "BUTTON-DRIVEN CONVEYOR SEQUENCE FINISHED AT "
                f"X={sequence['target_x']:.3f} m. "
                f"Failed robots: {failed or 'none'}."
            )
            self._conveyor_sequence = None
            self._conveyor_mode_active = False
            self._refresh_controls()
            return
        self._conveyor_sequence_waiting_for_pose = False
        station_x = float(sequence["stations"][self._conveyor_sequence_stage][1])
        sequence["current_x"] = station_x
        sequence["station_active"] = True
        self._log(
            f"PRODUCT SIMULATION FROZEN AT ROBOT {robot} STATION X={station_x:.3f} m."
        )
        settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
        world_pose = {
            "x": station_x,
            "y": sequence["product_y"],
            "z": sequence["product_z"],
            "roll": sequence["rpy"][0],
            "pitch": sequence["rpy"][1],
            "yaw": sequence["rpy"][2],
        }
        for axis, value in world_pose.items():
            settings.setValue(f"pump_paint_sim/world_product_pose/{axis}", float(value))
        settings.sync()
        self._log(
            f"PRODUCT WORLD POSE CAPTURED AT ROBOT {robot} STATION: "
            f"xyz=({world_pose['x']:.6f}, {world_pose['y']:.6f}, "
            f"{world_pose['z']:.6f}) m, "
            f"rpy=({world_pose['roll']:.3f}, {world_pose['pitch']:.3f}, "
            f"{world_pose['yaw']:.3f}) deg."
        )
        attributes = {1: "painting_process", 2: "robot2_painting_process", 3: "robot3_painting_process"}
        self._conveyor_sequence_active_attribute = attributes[robot]
        self._conveyor_sequence_robot_started = False
        self._conveyor_sequence_wait_logged = False
        self._log(
            f"SYNCING PRODUCT POSE AND CALLING EXISTING RUN ORIGINAL CSV "
            f"{robot} WORKFLOW."
        )
        self._queue_csv_run_after_product_sync(robot)
        QTimer.singleShot(250, self._conveyor_sequence_poll_robot)

    def _conveyor_sequence_poll_robot(self):
        sequence = self._conveyor_sequence
        attribute = self._conveyor_sequence_active_attribute
        if sequence is None or attribute is None or self._closing:
            return
        robot = {
            "robot2_painting_process": 2,
            "painting_process": 1,
            "robot3_painting_process": 3,
        }.get(attribute)
        if not self._conveyor_sequence_robot_started:
            if attribute in self._conveyor_sequence_results:
                self._conveyor_sequence_failed_robots.append(robot)
                self._log(
                    f"ROBOT {robot} CSV PROCESS FAILED TO START; "
                    "CONVEYOR SEQUENCE HALTED AT THE CURRENT STATION."
                )
                self._conveyor_sequence = None
                self._conveyor_sequence_active_attribute = None
                self._conveyor_sequence_waiting_for_pose = False
                self._conveyor_mode_active = False
                self.product_tracking_mode_combo.setEnabled(not self._closing)
                self._refresh_controls()
                return
            if not self._conveyor_sequence_wait_logged:
                self._log(
                    f"ROBOT {robot} CSV START IS PENDING (COLLISION REGISTRATION "
                    "OR PROCESS LAUNCH); CONVEYOR REMAINS STOPPED."
                )
                self._conveyor_sequence_wait_logged = True
            QTimer.singleShot(250, self._conveyor_sequence_poll_robot)
            return

        active = self._process_active(attribute) or terminal_process_group_exists(
            self._process_groups.get(attribute)
        )
        if active or attribute not in self._conveyor_sequence_results:
            QTimer.singleShot(250, self._conveyor_sequence_poll_robot)
            return

        exit_code = self._conveyor_sequence_results[attribute]
        if exit_code != 0:
            self._conveyor_sequence_failed_robots.append(robot)
            self._log(
                f"ROBOT {robot} CSV FAILED (exit={exit_code}); "
                "CONVEYOR SEQUENCE HALTED AT THE CURRENT STATION."
            )
            self._conveyor_sequence = None
            self._conveyor_sequence_active_attribute = None
            self._conveyor_sequence_waiting_for_pose = False
            self._conveyor_mode_active = False
            self.product_tracking_mode_combo.setEnabled(not self._closing)
            self._refresh_controls()
            return

        self._log(
            f"ROBOT {robot} CSV PROCESS FINISHED SUCCESSFULLY; "
            "LIVE PRODUCT TRACKING IS RELEASED. The next station requires a new "
            "approach from below its configured X threshold."
        )
        sequence["station_active"] = False
        self._conveyor_sequence_active_attribute = None
        self._conveyor_sequence_stage += 1
        QTimer.singleShot(100, self._conveyor_sequence_move_next)

    def _conveyor_sequence_motion_finished(self, exit_code, exit_status):
        sequence = self._conveyor_sequence
        if sequence is None:
            return
        if exit_code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self._log("CONVEYOR MOTION FAILED; sequence stopped for safety.")
            self._conveyor_sequence = None
            self._conveyor_mode_active = False
            self._refresh_controls()
            return
        sequence["current_x"] = self._conveyor_sequence_motion_destination
        QTimer.singleShot(
            100, lambda robot=self._conveyor_sequence_motion_robot:
                self._conveyor_sequence_arrived(robot)
        )

    def toggle_painting(self, *, validated_csv=None):
        if not self._product_arrival_pending:
            return
        self._product_arrival_pending = False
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
                self, translate("HOME MOTION IN PROGRESS"),
                translate("Wait for the home motion to finish before starting painting."),
            )
            return
        if self.csv_path is None or not self.csv_path.is_file():
            QMessageBox.warning(
                self, translate("CSV PATH REQUIRED"),
                translate("Load a CSV trajectory before starting painting."),
            )
            return
        if not self._process_active("environment_process"):
            QMessageBox.warning(
                self, translate("ROBOT ENVIRONMENT REQUIRED"),
                translate("Start the simulation or real robot environment first."),
            )
            return

        if self._conveyor_job_config is None and not self._zero_calibration_completed:
            QMessageBox.warning(
                self, translate("ZERO CALIBRATION REQUIRED"),
                translate("Wait until automatic ZERO POSITION has completed and all ")
                + translate("seven left-arm joint positions have been verified."),
            )
            return
        script_name = self.PAINT_SCRIPT
        # Only RUN ORIGINAL CSV explicitly hands off a stationary source CSV.
        # A missing/changed plan after dispatch must block rather than fall back.
        use_validated_plan = validated_csv is not None
        # Neither old bore-tagged files nor plain fixed-X exports with
        # companion metadata may fall back to the legacy controller.
        if not use_validated_plan:
            try:
                paths=[self.csv_path]
                if self._conveyor_sequence is None and self._conveyor_job_config is None and self._source_csv_path is not None:
                    paths.append(self._source_csv_path)
                if any(self._is_at4_csv(p) for p in paths):
                    raise ValueError("AT4 exports require RUN ORIGINAL CSV in simulation replay mode.")
                if any(Path(str(p)+suffix).is_file() for p in paths for suffix in (".plan.json",".joints.json")):
                    raise ValueError("Analyse Trajectory 2 CSV requires its matching validated joint plan and RUN ORIGINAL CSV.")
                with self.csv_path.open(newline="",encoding="utf-8-sig") as stream:
                    if "surface_point_source" in (csv.DictReader(stream).fieldnames or []):
                        raise ValueError("Internal-bore CSV requires its matching validated joint plan and RUN ORIGINAL CSV.")
            except (OSError, UnicodeError, csv.Error, ValueError) as exc:
                QMessageBox.warning(self,"Validated painting",str(exc))
                return
        real_motion = use_validated_plan and self._environment_mode == "real"
        spray_off_factor = 0.1
        if use_validated_plan:
            if (self._environment_mode not in ("simulation","real")
                    or self._conveyor_sequence is not None
                    or self._conveyor_job_config is not None
                    or Path(validated_csv).resolve() != self.csv_path.resolve()):
                QMessageBox.warning(self, "Validated painting",
                    "Validated control requires the selected stationary Robot 1 CSV.")
                return
            try:
                selected_mesh = self.product_stl_path
                if selected_mesh is None or not selected_mesh.is_file():
                    raise ValueError("Load the corresponding product STL first")
                validated_plan = Path(str(validated_csv)+".plan.json")
                plan_x = float(json.loads(validated_plan.read_text(encoding="utf-8"))["world_x_m"])
                settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
                settings.sync()
                current_x = float(settings.value("pump_paint_sim/world_product_pose/x", 0.590))
                if not math.isfinite(plan_x) or not math.isfinite(current_x):
                    raise ValueError("Invalid World X")
                if abs(current_x - plan_x) > 1e-6:
                    raise ValueError(f"Configured product World X={current_x:.6f} m differs from "
                                     f"the analysed World X={plan_x:.6f} m. Set the product pose first.")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                QMessageBox.warning(self, "Validated painting", f"Invalid companion plan: {exc}")
                return
            if real_motion:
                percent, accepted = QInputDialog.getDouble(
                    self, "Real motion — spray-off transfer speed",
                    "Transfer speed (% of validated timing; maximum 10% during commissioning):",
                    10.0, 1.0, 10.0, 1)
                if not accepted:
                    return
                spray_off_factor = percent / 100.0
            if QMessageBox.question(
                self, "Validated painting — real motion" if real_motion else "Validated painting — simulation",
                f"Confirm the product is stationary at World X={plan_x:.6f} m with the exported pose, and that the selected STL is the same product and CAD origin (mm). "
                + ("All groups will be checked before a separate physical-motion authorization. Spray must be physically isolated; commissioning caps remain active."
                   if real_motion else "The full plan will be collision- and timing-checked before any simulated motion. No physical spray control will be issued.")
                + " Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            script_name = "openarmx_validated_painting.py"
        script_path = self.PAINT_DIR / script_name
        if not script_path.is_file():
            QMessageBox.critical(
                self, translate("PAINT PROGRAM NOT FOUND"),
                translate(f"Cannot find the left-arm paint program: {script_path}"),
            )
            return

        if not self.MONITOR_DIR.is_dir():
            QMessageBox.critical(
                self, translate("MONITOR DIRECTORY NOT FOUND"),
                translate(f"{translate('Cannot find directory:')} {self.MONITOR_DIR}"),
            )
            return
        monitor_script = self.MONITOR_DIR / "arm_monitor_ui.py"
        if not monitor_script.is_file():
            QMessageBox.critical(
                self, translate("MONITOR PROGRAM NOT FOUND"),
                translate(f"{translate('Cannot find monitor program:')} {monitor_script}"),
            )
            return

        # Always use the persisted value exactly as stored. Never silently
        # replace an invalid value; block painting and ask the user to correct it.
        motion_settings = QSettings(
            "DigitalHeroesRobot", "OpenArmXControlStation"
        )
        raw_velocity_scale = motion_settings.value(
            "painting_motion/velocity_scale", 1.00
        )
        try:
            velocity_scale = float(raw_velocity_scale)
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, translate("INVALID VELOCITY SCALE"),
                translate(f"The saved velocity scale ({raw_velocity_scale!r}) is not numeric. ")
                + translate("Open PARAMETERS → PAINTING MOTION SCALE and save a value ")
                + translate("greater than 0 and no more than 1.00. Painting was not started."),
            )
            return
        if not 0.0 < velocity_scale <= 1.0:
            QMessageBox.warning(
                self, translate("INVALID VELOCITY SCALE"),
                translate(f"The saved velocity scale is {velocity_scale:.3f}. ")
                + translate("MoveIt2 requires a value greater than 0 and no more than 1.00. ")
                + translate("The saved value was not changed. Open PARAMETERS → ")
                + translate("PAINTING MOTION SCALE, choose a valid value, and save it. ")
                + translate("Painting was not started."),
            )
            return

        try:
            acceleration_scale = float(motion_settings.value(
                "painting_motion/acceleration_scale", 0.80
            ))
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, translate("INVALID ACCELERATION SCALE"),
                translate("The saved acceleration scale is not numeric. ")
                + translate("Correct it in PARAMETERS before starting painting."),
            )
            return

        try:
            verify_position_tolerance_mm = float(motion_settings.value(
                "tcp_verification/position_tolerance_mm", 10.0
            ))
            verify_orientation_tolerance_degrees = float(motion_settings.value(
                "tcp_verification/orientation_tolerance_degrees", 3.0
            ))
        except (TypeError, ValueError):
            QMessageBox.warning(
                self, translate("INVALID TCP VERIFICATION SETTINGS"),
                translate("TCP verification settings are invalid. Open PARAMETERS → ")
                + translate("TCP POSE VERIFICATION and correct the values. Painting was not started."),
            )
            return
        if not 0.1 <= verify_position_tolerance_mm <= 50.0:
            QMessageBox.warning(
                self, translate("INVALID TCP POSITION TOLERANCE"),
                translate("TCP position tolerance must be between 0.1 and 50.0 mm."),
            )
            return
        if not 0.1 <= verify_orientation_tolerance_degrees <= 180.0:
            QMessageBox.warning(
                self, translate("INVALID TCP ORIENTATION TOLERANCE"),
                translate("TCP orientation tolerance must be between 0.1 and 180.0 degrees."),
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

        conveyor_mode = self._conveyor_job_config is not None
        if conveyor_mode:
            conveyor = self._conveyor_job_config
            if self._environment_mode != "simulation":
                QMessageBox.warning(
                    self, translate("SIMULATION REQUIRED"),
                    translate("Three-robot automatic CSV triggering is simulation-only. No real robot motion was started."),
                )
                self._product_arrival_pending = False
                self._conveyor_job_config = None
                return
            executor_path = self.PAINT_DIR / "conveyor_paint_executor.py"
            robot_specs = (
                (1, self.csv_path, script_path),
                (2, self.robot2_csv_path, self.PAINT_DIR / "openarmx_robot2_csv_tcp_path.py"),
                (3, self.robot3_csv_path, self.PAINT_DIR / "openarmx_robot3_csv_tcp_path.py"),
            )
            for robot_number, robot_csv, robot_executor in robot_specs:
                if robot_csv is None or not robot_csv.is_file():
                    QMessageBox.warning(
                        self, translate("THREE ROBOT CSV FILES REQUIRED"),
                        translate(f"Load and validate Robot {robot_number} CSV before starting automatic conveyor mode."),
                    )
                    self._product_arrival_pending = False
                    self._conveyor_job_config = None
                    return
                try:
                    self._validate_csv(robot_csv)
                except (OSError, ValueError, UnicodeError) as exc:
                    QMessageBox.warning(
                        self, translate("CSV FILE INVALID"),
                        translate(f"Robot {robot_number} CSV validation failed: {exc}"),
                    )
                    self._product_arrival_pending = False
                    self._conveyor_job_config = None
                    return
                if not robot_executor.is_file():
                    QMessageBox.critical(
                        self, translate("PAINT PROGRAM NOT FOUND"),
                        translate(f"Cannot find Robot {robot_number} CSV executor: {robot_executor}"),
                    )
                    self._product_arrival_pending = False
                    self._conveyor_job_config = None
                    return
            if not executor_path.is_file():
                QMessageBox.critical(
                    self, translate("CONVEYOR EXECUTOR NOT FOUND"),
                    translate(f"Cannot find conveyor executor: {executor_path}"),
                )
                self._product_arrival_pending = False
                self._conveyor_job_config = None
                return

            settings = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")
            trigger_values = {}
            robot_motion_values = {
                1: (
                    velocity_scale, acceleration_scale,
                    verify_position_tolerance_mm,
                    verify_orientation_tolerance_degrees,
                )
            }
            for robot_number in (1, 2, 3):
                try:
                    raw_trigger_x = settings.value(
                        f"conveyor/robot{robot_number}_csv_start_x_world_m", None
                    )
                    if raw_trigger_x is None:
                        raise ValueError(
                            "Automatic CSV start position is missing from Parameters."
                        )
                    trigger_x = float(raw_trigger_x)
                    if robot_number in (2, 3):
                        settings.beginGroup(f"robot{robot_number}")
                        values = (
                            float(settings.value("painting_motion/velocity_scale", 1.00)),
                            float(settings.value("painting_motion/acceleration_scale", 0.80)),
                            float(settings.value("tcp_verification/position_tolerance_mm", 10.0)),
                            float(settings.value("tcp_verification/orientation_tolerance_degrees", 3.0)),
                        )
                        settings.endGroup()
                        robot_motion_values[robot_number] = values
                    if not math.isfinite(trigger_x):
                        raise ValueError("World X trigger must be finite.")
                    trigger_values[robot_number] = trigger_x
                except (TypeError, ValueError) as exc:
                    QMessageBox.warning(
                        self, translate("INVALID CSV START POSITION"),
                        translate(f"Robot {robot_number} World CSV start position is invalid: {exc}"),
                    )
                    self._product_arrival_pending = False
                    self._conveyor_job_config = None
                    return

            rpy_args = " ".join(
                shlex.quote(f"{value:.6f}")
                for value in conveyor["product_rpy"]
            )
            arguments = [
                f"--initial-x {conveyor['initial_x']:.6f}",
                f"--target-x {conveyor['target_x']:.6f}",
                f"--product-y {conveyor['product_y']:.6f}",
                f"--product-z {conveyor['product_z']:.6f}",
                f"--product-rpy {rpy_args}",
                f"--conveyor-speed-mm-s {conveyor['conveyor_speed_mm_s']:.3f}",
                "--relative-tcp-speed-mm-s 50.0",
            ]
            for robot_number, robot_csv, robot_executor in robot_specs:
                robot_velocity, robot_acceleration, robot_position_tolerance, robot_orientation_tolerance = robot_motion_values[robot_number]
                arguments.extend((
                    f"--robot{robot_number}-csv {shlex.quote(str(robot_csv))}",
                    f"--robot{robot_number}-executor {shlex.quote(str(robot_executor))}",
                    f"--robot{robot_number}-start-x {trigger_values[robot_number]:.6f}",
                    f"--robot{robot_number}-velocity-scale {robot_velocity:.2f}",
                    f"--robot{robot_number}-acceleration-scale {robot_acceleration:.2f}",
                    f"--robot{robot_number}-position-tolerance-mm {robot_position_tolerance:.1f}",
                    f"--robot{robot_number}-orientation-tolerance-deg {robot_orientation_tolerance:.1f}",
                ))
            command = (
                "source /opt/ros/humble/setup.bash && "
                "source ~/openarmx_ws/install/setup.bash && "
                f"cd {shlex.quote(str(self.PAINT_DIR))} && "
                "unset GTK_PATH && "
                f"exec python3 {shlex.quote(str(executor_path))} "
                + " ".join(arguments)
            )
            self._log(
                "SEQUENTIAL CONVEYOR CSV ARMED (ROBOT 2 -> ROBOT 1 -> ROBOT 3): "
                + ", ".join(
                    f"Robot {number} World X={trigger_values[number]:.3f} m"
                    for number in (2, 1, 3)
                )
                + ". Conveyor stops at each station until its CSV completes."
            )
        else:
            arguments = (
                f"--velocity-scale {velocity_scale!r} --acceleration-scale {acceleration_scale!r} "
                f"--stationary-world-x {plan_x!r} "
                + (f"--execute-real --expected-hardware-plugin openarmx_hardware/OpenArmX_v10HW "
                   f"--spray-off-speed-factor {spray_off_factor!r} " if real_motion else "--execute-simulation ")
                + f"--product-stl {shlex.quote(str(selected_mesh))}"
                if use_validated_plan else
                f"--velocity-scale {velocity_scale:.2f} "
                f"--acceleration-scale {acceleration_scale:.2f} "
                f"--verify-position-tolerance-mm {verify_position_tolerance_mm:.1f} "
                f"--verify-orientation-tolerance-deg {verify_orientation_tolerance_degrees:.1f}"
            )
            command = (
                "source /opt/ros/humble/setup.bash && "
                "source ~/openarmx_ws/install/setup.bash && "
                f"cd {shlex.quote(str(self.PAINT_DIR))} && "
                "unset GTK_PATH && "
                f"exec python3 {shlex.quote(script_name)} "
                f"--csv {shlex.quote(str(self.csv_path))} "
                + arguments
            )
        self._validated_real_motion = real_motion
        self._real_motion_authorization_requested = False
        self._active_paint_product_name = self.csv_path.stem.strip() or self.csv_path.name
        self._painting_elapsed_start = None
        self._painting_elapsed_end = None
        self._painting_cycle_completed = False
        self._painting_completion_signal_received = False
        self._painting_stop_requested = False
        self._painting_output_buffer = ""
        self._painting_result_recorded = False
        with self._joint_telemetry_lock:
            self._joint_telemetry_data.update({
                "painting_speed_active": False,
                "painting_speed_integral": 0.0,
                "painting_speed_duration": 0.0,
                "painting_speed_previous": None,
                "painting_speed_previous_time": None,
                "painting_average_speed_mm_s": None,
                "painting_average_ready": False,
            })
        self._conveyor_mode_active = conveyor_mode
        self._launch_managed_process(
            "painting_process", command, self.PAINT_DIR,
            "CONVEYOR PAINTING" if conveyor_mode else (
                "VALIDATED PAINTING" if use_validated_plan else "PAINTING"),
            output_callback=self._handle_painting_output,
        )
        self._conveyor_job_config = None
        self._refresh_controls()

    def _handle_painting_output(self, output):
        """Accept only the executor's explicit successful completion marker."""
        self._painting_output_buffer = (
            self._painting_output_buffer + str(output)
        )[-512:]
        if getattr(self, "_validated_real_motion", False):
            if ("[REAL MOTION AUTHORIZATION REQUIRED]" in self._painting_output_buffer
                    and not self._real_motion_authorization_requested):
                self._real_motion_authorization_requested = True
                process = self.painting_process
                QTimer.singleShot(0, lambda: self._authorize_validated_real_motion(process))
            if "[REAL MOTION COMPLETED]" in self._painting_output_buffer:
                self._painting_completion_signal_received = True
        elif "PROGRAM_END: CSV TCP PATH COMPLETED" in self._painting_output_buffer:
            self._painting_completion_signal_received = True

    def _authorize_validated_real_motion(self, process):
        if (process is None or process is not self.painting_process
                or not self._process_active("painting_process")
                or self._environment_mode != "real" or self._closing
                or self._painting_stop_requested or "painting_process" in self._stopping):
            return
        confirmed = QMessageBox.warning(
            self, "Authorize physical robot motion",
            "Full plan preflight completed. Qualified operator only: verify the actual product pose, "
            "stationary conveyor, physically isolated spray, exclusion zone, active safety interlocks, "
            "approved hardware limits and independent stop. All validated groups may move. "
            "Software checks are not safety-rated safeguards. Authorize motion now?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes
        if (process is not self.painting_process or not self._process_active("painting_process")
                or self._environment_mode != "real" or self._closing
                or self._painting_stop_requested or "painting_process" in self._stopping):
            return
        if confirmed:
            command = b"CONFIRM ALL GROUPS MOTION ONLY\n"
            if process.write(command) != len(command):
                self._request_stop("painting_process")
        process.closeWriteChannel()

    def _record_painting_failure(self):
        """Increment the incomplete-cycle counter at most once per run."""
        if self._painting_result_recorded:
            return
        self._painting_result_recorded = True
        self._session_failed_count += 1
        self.failed_count_display.display(
            min(self._session_failed_count, 9999999)
        )
        self._log("PAINTING CYCLE RECORDED AS FAILED / STOPPED.")

    def stop_conveyor(self):
        if not self._conveyor_mode_active:
            return
        active_attribute = self._conveyor_sequence_active_attribute
        self._conveyor_sequence = None
        self._conveyor_sequence_waiting_for_pose = False
        self._conveyor_mode_active = False
        self._conveyor_sequence_active_attribute = None
        self.product_tracking_mode_combo.setEnabled(not self._closing)
        if self._process_active("conveyor_motion_process"):
            self._request_stop("conveyor_motion_process")
        if active_attribute and self._process_active(active_attribute):
            self._request_stop(active_attribute)
        self._log(
            "CONVEYOR SEQUENCE STOP REQUESTED: stopping product motion and any active CSV job at its current position."
        )
        self.stop_painting()

    def stop_painting(self):
        self._product_wait_armed = False
        self._product_wait_armed_at = None
        self._product_arrival_auto_triggered = False
        self._last_megapose_sequence = None
        self._last_megapose_x = None
        self._conveyor_job_config = None
        self._refresh_controls()
        if self._process_active("painting_process") or terminal_process_group_exists(
            self._process_groups.get("painting_process")
        ):
            self._request_stop("painting_process")

    def check_ready_position(self):
        """Read-only commissioning check; share the home slot for mutual exclusion."""
        if (self._environment_mode != "real"
                or not self._process_active("environment_process")
                or "environment_process" in self._stopping
                or not self._zero_calibration_completed
                or self._closing):
            QMessageBox.warning(self, "Ready position", "Complete the normal real robot startup first.")
            return
        if (self._conveyor_sequence is not None or self._conveyor_job_config is not None
                or self._product_arrival_pending or self._product_wait_armed
                or any(self._process_active(name) or name in self._stopping
                       or terminal_process_group_exists(self._process_groups.get(name))
                       for name in ("home_process","painting_process","robot2_painting_process",
                                    "robot3_painting_process","zero_calibration_process"))):
            QMessageBox.warning(self, "Ready position", "Wait until all painting, home and calibration operations are idle.")
            return
        try:
            source = self._source_csv_path or self.csv_path
            if source is None or not Path(source).is_file():
                raise ValueError("Load the exported Analyse Trajectory 2 CSV first")
            source = Path(source)
            companion = Path(str(source)+".plan.json")
            if not companion.is_file():
                raise ValueError("The matching .plan.json is required")
            plan_x = float(json.loads(companion.read_text(encoding="utf-8"))["world_x_m"])
            mesh = self.product_stl_path
            if mesh is None or not Path(mesh).is_file():
                raise ValueError("Load the corresponding product STL first")
            settings = QSettings("DigitalHeroesRobot","OpenArmXControlStation")
            settings.sync()
            current_x = float(settings.value("pump_paint_sim/world_product_pose/x",.590))
            velocity = float(settings.value("painting_motion/velocity_scale",1.0))
            acceleration = float(settings.value("painting_motion/acceleration_scale",.8))
            if not math.isfinite(plan_x) or not math.isfinite(current_x) or abs(plan_x-current_x)>1e-6:
                raise ValueError("Configured World X must match the exported plan")
            if not (0<velocity<=1 and 0<acceleration<=1):
                raise ValueError("Saved motion scales must be in (0, 1]")
            script = self.PAINT_DIR / "openarmx_validated_painting.py"
            if not script.is_file():
                raise ValueError("Validated controller script not found")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Ready position", str(exc))
            return
        if QMessageBox.question(
            self, "Check ready position — no motion",
            "Confirm the qualified operator has established the intended ready pose, "
            "the product and conveyor are stationary, the selected STL is registered, "
            "and spraying is disabled. This only checks the current measured pose; "
            "it does not move the robot or approve painting.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(self.PAINT_DIR))} && "
            f"exec python3 {shlex.quote(str(script))} "
            "--preflight-real --ready-position-only "
            "--expected-hardware-plugin openarmx_hardware/OpenArmX_v10HW "
            f"--csv {shlex.quote(str(source.resolve()))} "
            f"--product-stl {shlex.quote(str(Path(mesh).resolve()))} "
            f"--stationary-world-x {plan_x!r} "
            f"--velocity-scale {velocity!r} --acceleration-scale {acceleration!r}"
        )
        self._home_operation = "ready_check"
        self._log("READY POSITION: checking the current pose only; no motion or spray commands.")
        self._launch_managed_process("home_process", command, self.PAINT_DIR, "CHECK READY POSITION")
        self._refresh_controls()

    def return_to_home(self):
        environment_active = (
            self._process_active("environment_process")
            or terminal_process_group_exists(self._process_groups.get("environment_process"))
        )
        if not environment_active or "environment_process" in self._stopping:
            QMessageBox.warning(
                self, translate("ROBOT ENVIRONMENT REQUIRED"),
                translate("Start the simulation or real robot environment before returning home."),
            )
            return
        if not self._zero_calibration_completed:
            QMessageBox.warning(
                self, translate("ZERO CALIBRATION REQUIRED"),
                translate("Wait until automatic ZERO POSITION has completed and all ")
                + translate("seven left-arm joint positions have been verified."),
            )
            return
        if (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
        ):
            QMessageBox.warning(
                self, translate("PAINTING IS RUNNING"),
                translate("Stop painting before moving the arm to its home position."),
            )
            return
        if self._process_active("home_process") or "home_process" in self._stopping:
            return

        arms = ("left",)
        if self._environment_mode == "real":
            answer = QMessageBox.warning(
                self,
                translate("REAL ROBOT HOME MOTION"),
                translate("Move") + " " + " and ".join(
                    translate("LEFT ARM")
                    for arm in arms
                ) + " " + translate("to the home position?") + " "
                + translate("Confirm the robot workspace is clear."),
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
        self._home_operation = "home_motion"
        self._launch_managed_process(
            "home_process", command, self.PAINT_DIR, "RETURN TO HOME"
        )
        self._refresh_controls()

    def _launch_managed_process(
        self, attribute, command, working_directory, title,
        output_callback=None,
    ):
        self._process_groups.pop(attribute, None)
        self._registration_attempts.pop(attribute, None)

        terminal = (
            self.environment_terminal
            if attribute == "environment_process"
            else self.control_terminal
        )
        process = start_embedded_command(
            self, command, working_directory, terminal, title,
            output_callback=output_callback,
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
            "os.execvpe('bash', ['bash', '-c', sys.argv[1]], os.environ)"
        )
        process.start(sys.executable, ["-c", bootstrap, command])

    def _process_active(self, attribute):
        process = getattr(self, attribute, None)
        return process is not None and process.state() != QProcess.ProcessState.NotRunning

    def _record_process_group(self, attribute, attempt):
        if (
            attribute == self._conveyor_sequence_active_attribute
            and self._conveyor_sequence is not None
        ):
            self._conveyor_sequence_robot_started = True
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

        if attribute == "painting_process":
            self._painting_stop_requested = True
        self._stopping.add(attribute)
        if attribute == "environment_process":
            self._environment_stop_spinner_index = 0
            self._environment_stop_spinner_timer.start()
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
        if attribute == "environment_process" and not self._zero_calibration_completed:
            intentional_stop = (
                self._closing or attribute in self._stopping
                or self._environment_mode is None
            )
            if not intentional_stop:
                self._zero_calibration_failed = True
                self._auto_zero_wait_active = False
                self.environment_status.setText(
                    translate("STATUS: ENVIRONMENT EXITED — ZERO NOT VERIFIED")
                )
                self._hide_mode_initialization_overlay()
        if attribute == "rviz_process" and exit_code != 0:
            self._rviz_launch_failed = True
            self.rviz_status_label.setText(translate("RVIZ  /  START FAILED"))
        if attribute == "conveyor_motion_process":
            QTimer.singleShot(
                150, lambda code=exit_code, status=exit_status:
                    self._conveyor_sequence_motion_finished(code, status)
            )
        if attribute in ("painting_process", "robot2_painting_process", "robot3_painting_process"):
            if self._conveyor_sequence is not None:
                self._conveyor_sequence_results[attribute] = exit_code
        if attribute == "painting_process":
            self._conveyor_mode_active = self._conveyor_sequence is not None
            if self._conveyor_preview_only and attribute == "painting_process":
                self._conveyor_preview_only = False
                self._conveyor_job_config = None
                self._painting_cycle_completed = False
                self._log(
                    "CONVEYOR PATH PREVIEW FINISHED; no painting result or product count was recorded."
                )
                self._refresh_controls()
            else:
                self._painting_cycle_completed = (
                    self._painting_completion_signal_received
                    and not self._painting_stop_requested
                    and exit_code == 0
                    and exit_status == QProcess.ExitStatus.NormalExit
                )
                if getattr(self, "_validated_real_motion", False):
                    self._log("REAL MOTION COMPLETED; no painted product counted." if self._painting_cycle_completed
                              else "REAL MOTION INCOMPLETE / STOPPED; no painted product counted.")
                    self._painting_result_recorded = True
                    self._validated_real_motion = False
                elif self._painting_cycle_completed:
                    self._log(
                        "PAINTING COMPLETION SIGNAL VERIFIED; HOME MOTION IS AVAILABLE."
                    )
                    product_name = (
                        self._active_paint_product_name or "UNKNOWN_PRODUCT"
                    )
                    record_date = time.strftime("%Y-%m-%d")
                    record_key = (record_date, product_name)
                    self._session_product_counts[record_key] = (
                        self._session_product_counts.get(record_key, 0) + 1
                    )
                    self.product_count_display.display(
                        min(sum(self._session_product_counts.values()), 9999999)
                    )
                    self._painting_result_recorded = True
                    self._log(
                        f"COMPLETED PRODUCT COUNT UPDATED: {product_name} "
                        f"({self._session_product_counts[record_key]} completed)"
                    )
                else:
                    self._record_painting_failure()
                    self._log(
                        "PAINTING CYCLE MARKED INCOMPLETE: completion marker missing, "
                        "stop requested, or process exited unsuccessfully."
                    )
        if attribute == "zero_calibration_process":
            self._auto_zero_wait_active = False
            intentional_stop = (
                self._closing or attribute in self._stopping
                or self._environment_mode is None
                or "environment_process" in self._stopping
            )
            if (
                exit_code == 0
                and exit_status == QProcess.ExitStatus.NormalExit
                and not intentional_stop
            ):
                self._zero_calibration_completed = True
                self._zero_calibration_failed = False
                self._log(
                    "AUTOMATIC ZERO POSITION VERIFIED: all seven left-arm joint "
                    "feedback values are within ±0.03 rad."
                )
                self._hide_mode_initialization_overlay()
            elif not intentional_stop:
                self._zero_calibration_completed = False
                self._zero_calibration_failed = True
                self._hide_mode_initialization_overlay()
                self._log(
                    f"Automatic ZERO POSITION failed (exit_code={exit_code}, "
                    f"exit_status={exit_status}); painting remains disabled."
                )
                QMessageBox.critical(
                    self, translate("ZERO POSITION CALIBRATION FAILED"),
                    translate("Automatic calibration did not complete and verify all seven ")
                    + translate("left-arm joints. Painting is disabled. Check the process terminal ")
                    + translate("and robot environment before retrying."),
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
        if attribute == "environment_process":
            self._environment_stop_spinner_timer.stop()
        if process is not None:
            process.deleteLater()
            setattr(self, attribute, None)

        if attribute == "environment_process":
            if self.rviz_renderpanel_widget is not None:
                self.rviz_renderpanel_widget.stop_async()
            self._environment_mode = None
            self._auto_zero_wait_active = False
            self._zero_calibration_completed = False
            if (
                self._process_active("zero_calibration_process")
                or terminal_process_group_exists(
                    self._process_groups.get("zero_calibration_process")
                )
            ):
                self._request_stop("zero_calibration_process")
            if self._process_active("painting_process") or terminal_process_group_exists(
                self._process_groups.get("painting_process")
            ):
                self._request_stop("painting_process")
        if attribute == "home_process":
            if self._home_operation == "ready_check":
                self._log("READY POSITION CHECK FINISHED; see terminal for result. No motion authorization.")
            else:
                self._log(
                    "HOME MOTION PROCESS CLEANUP COMPLETED; see the backhome.py "
                    "HOME VERIFIED result for measured-position confirmation."
                )
            self._home_operation = None
        if attribute == "stl_visualization_process" and self._pending_stl_visualization:
            self._pending_stl_visualization = False
            pending_local_pose = self._pending_stl_robot1_local_pose
            self._pending_stl_robot1_local_pose = None
            if not self._closing:
                QTimer.singleShot(
                    0, lambda pose=pending_local_pose:
                    self._start_stl_visualization(robot1_local_pose=pose)
                )
        if attribute == "visualization_process" and self._pending_visualization_csv is not None:
            pending_csv = self._pending_visualization_csv
            pending_mesh = self._pending_visualization_mesh_path
            pending_product_x = self._pending_visualization_product_x
            pending_local_pose = self._pending_visualization_robot1_local_pose
            register_collision = self._pending_visualization_register_collision
            self._pending_visualization_csv = None
            self._pending_visualization_mesh_path = None
            self._pending_visualization_product_x = None
            self._pending_visualization_robot1_local_pose = None
            self._pending_visualization_register_collision = False
            if not self._closing:
                QTimer.singleShot(
                    0, lambda path=pending_csv, enabled=register_collision,
                    mesh=pending_mesh, product_x=pending_product_x,
                    pose=pending_local_pose:
                    self._start_csv_visualization(
                        path, product_x=product_x, register_collision=enabled,
                        mesh_path=mesh, robot1_local_pose=pose
                    )
                )
        if attribute == "robot2_visualization_process" and self._pending_robot2_visualization_csv is not None:
            pending_csv = self._pending_robot2_visualization_csv
            register_collision = self._pending_robot2_visualization_register_collision
            self._pending_robot2_visualization_csv = None
            self._pending_robot2_visualization_register_collision = False
            if not self._closing:
                QTimer.singleShot(
                    0, lambda path=pending_csv, enabled=register_collision:
                    self._start_robot2_csv_visualization(path, register_collision=enabled)
                )
        if attribute == "robot3_visualization_process" and self._pending_robot3_visualization_csv is not None:
            pending_csv = self._pending_robot3_visualization_csv
            register_collision = self._pending_robot3_visualization_register_collision
            self._pending_robot3_visualization_csv = None
            self._pending_robot3_visualization_register_collision = False
            if not self._closing:
                QTimer.singleShot(
                    0, lambda path=pending_csv, enabled=register_collision:
                    self._start_robot3_csv_visualization(path, register_collision=enabled)
                )
        if attribute == "rviz_process":
            self.rviz_status_label.setText(translate("RVIZ  /  STOPPED"))

        self._refresh_controls()

    def _process_error(self, attribute, error):
        self._log(f"{attribute}: process error {error}")
        if (
            attribute == self._conveyor_sequence_active_attribute
            and self._conveyor_sequence is not None
            and error == QProcess.ProcessError.FailedToStart
        ):
            self._conveyor_sequence_results[attribute] = -1
        if (
            attribute == "painting_process"
            and error == QProcess.ProcessError.FailedToStart
        ):
            self._record_painting_failure()
        if attribute in ("environment_process", "zero_calibration_process"):
            self._zero_calibration_failed = True
            self._auto_zero_wait_active = False
            self.environment_status.setText(
                translate("STATUS: INITIALIZATION FAILED — ZERO NOT VERIFIED")
            )
            self._hide_mode_initialization_overlay()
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
        run_csv_path = (
            self.csv_path
            if self._environment_mode == "real"
            else self._source_csv_path
        )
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

        mode_active = self._environment_mode
        mode_stopping = "environment_process" in self._stopping
        self.simulation_button.setText(
            translate("SIMULATION STARTING...") if mode_active == "simulation" and not self._zero_calibration_completed
            else (translate("STOP SIMULATION") if mode_active == "simulation" else translate("SIMULATION"))
        )
        self.real_robot_button.setText(
            translate("REAL ROBOT STARTING...") if mode_active == "real" and not self._zero_calibration_completed
            else (translate("STOP REAL ROBOT") if mode_active == "real" else translate("REAL ROBOT"))
        )
        self._apply_state_button_style(self.simulation_button, COLORS["cyan"], mode_active == "simulation")
        self._apply_state_button_style(self.real_robot_button, COLORS["orange"], mode_active == "real")
        can_select_mode = (
            self._startup_calibration_resolved and self._startup_calibration_success
            and mode_active is None and not mode_stopping and not self._closing
        )
        self.simulation_button.setEnabled(
            can_select_mode or (mode_active == "simulation" and self._zero_calibration_completed and not mode_stopping)
        )
        self.real_robot_button.setEnabled(
            (not self.DEVELOPMENT_MODE) and (
                can_select_mode or (mode_active == "real" and self._zero_calibration_completed and not mode_stopping)
            )
        )

        self.paint_button.setText(translate("WAIT FOR PRODUCT / CONVEYOR"))
        calibration_active = (
            self._process_active("zero_calibration_process")
            or terminal_process_group_exists(
                self._process_groups.get("zero_calibration_process")
            )
            or "zero_calibration_process" in self._stopping
        )
        self.robot2_original_csv_button.setEnabled(
            env_active and self._environment_mode == "simulation"
            and self.robot2_csv_path is not None and self.robot2_csv_path.is_file()
            and not self._process_active("robot2_painting_process")
            and not terminal_process_group_exists(self._process_groups.get("robot2_painting_process"))
            and not self._process_active("robot2_home_process")
            and not terminal_process_group_exists(self._process_groups.get("robot2_home_process"))
            and "robot2_home_process" not in self._stopping
            and "robot2_painting_process" not in self._stopping and not self._closing
        )
        self.robot3_original_csv_button.setEnabled(
            env_active and self._environment_mode == "simulation"
            and self.robot3_csv_path is not None and self.robot3_csv_path.is_file()
            and not self._process_active("robot3_painting_process")
            and not terminal_process_group_exists(self._process_groups.get("robot3_painting_process"))
            and not self._process_active("robot3_home_process")
            and not terminal_process_group_exists(self._process_groups.get("robot3_home_process"))
            and "robot3_home_process" not in self._stopping
            and "robot3_painting_process" not in self._stopping and not self._closing
        )
        self.robot2_stop_paint_button.setEnabled(
            self._process_active("robot2_painting_process")
            or terminal_process_group_exists(self._process_groups.get("robot2_painting_process"))
        )
        self.robot3_stop_paint_button.setEnabled(
            self._process_active("robot3_painting_process")
            or terminal_process_group_exists(self._process_groups.get("robot3_painting_process"))
        )
        for robot_number in (2, 3):
            home_attribute = f"robot{robot_number}_home_process"
            paint_attribute = f"robot{robot_number}_painting_process"
            home_active = (
                self._process_active(home_attribute)
                or terminal_process_group_exists(self._process_groups.get(home_attribute))
                or home_attribute in self._stopping
            )
            paint_active = (
                self._process_active(paint_attribute)
                or terminal_process_group_exists(self._process_groups.get(paint_attribute))
                or paint_attribute in self._stopping
            )
            home_button = getattr(self, f"robot{robot_number}_home_button")
            home_button.setText(
                translate(f"⌂ RETURNING HOME {robot_number}...")
                if home_active else translate(f"⌂ RETURN TO HOME {robot_number}")
            )
            home_button.setEnabled(
                env_active and self._environment_mode == "simulation"
                and not paint_active and not home_active and not self._closing
            )
            self._apply_state_button_style(
                home_button, COLORS["cyan"], home_active
            )
        self.load_stl_button.setEnabled(
            not paint_active and not home_active and not self._closing
            and not self._product_arrival_pending
        )
        self.original_csv_button.setText(
            translate("RUN ORIGINAL CSV (REAL)")
            if self._environment_mode == "real"
            else translate("RUN ORIGINAL CSV")
        )
        self.original_csv_button.setEnabled(
            env_active and self._zero_calibration_completed
            and not calibration_active and not env_stopping
            and not paint_active and not paint_stopping and not home_active
            and self._live_trajectory_process is None
            and not self._product_wait_armed
            and not self._product_arrival_pending
            and run_csv_path is not None
            and run_csv_path.is_file()
            and (
                self._environment_mode != "real"
                or (
                    self.product_stl_path is not None
                    and self.product_stl_path.is_file()
                )
            )
            and not self._closing
        )
        self.stop_paint_button.setText(
            translate("🛑 STOPPING...") if paint_stopping
            else translate("🛑 STOP PAINTING")
        )
        self.paint_button.setEnabled(
            env_active and self._zero_calibration_completed
            and not calibration_active and not env_stopping
            and not paint_active and not paint_stopping and not home_active
            and self._live_trajectory_process is None
        )
        self.stop_conveyor_button.setEnabled(
            self._conveyor_mode_active and not paint_stopping and not self._closing
        )
        if hasattr(self, "product_tracking_mode_combo"):
            self.product_tracking_mode_combo.setEnabled(
                not self._conveyor_mode_active and not self._closing
            )
        self.stop_paint_button.setEnabled(
            paint_active and not paint_stopping
        )
        ready_check_active = home_active and self._home_operation == "ready_check"
        self.home_button.setText(
            translate("⌂ RETURNING HOME...") if home_active and not ready_check_active
            else translate("⌂ RETURN TO HOME")
        )
        self.ready_position_button.setText(
            translate("CHECKING READY POSITION...") if ready_check_active
            else translate("CHECK READY POSITION"))
        self.ready_position_button.setEnabled(
            env_active and self._environment_mode == "real" and not env_stopping
            and self._zero_calibration_completed and not home_active and not paint_active
            and not paint_stopping and not self._product_wait_armed
            and not self._product_arrival_pending and not self._closing
            and self._conveyor_sequence is None and self._conveyor_job_config is None
        )
        self.home_button.setEnabled(
            env_active and not env_stopping and not paint_active
            and not paint_stopping and not home_active
            and self._zero_calibration_completed
            and (
                self._painting_cycle_completed
                or self._painting_result_recorded
            )
        )
        self.csv_button.setEnabled(
            not self._product_wait_armed
            and not paint_active and not paint_stopping and not home_active
        )
        rviz_running = self._rviz_is_running()
        rviz_stopping = "rviz_process" in self._stopping
        self.restart_rviz_button.setText(
            translate("STOP RVIZ") if rviz_running or rviz_stopping else translate("START RVIZ")
        )
        self.restart_rviz_button.setEnabled(
            (rviz_running or env_active) and not rviz_stopping
        )
        if rviz_stopping:
            self.rviz_status_label.setText(translate("RVIZ  /  STOPPING..."))
        elif self._rviz_launch_failed:
            self.rviz_status_label.setText(translate("RVIZ  /  START FAILED"))
        elif rviz_running:
            self.rviz_status_label.setText(translate("RVIZ  /  RUNNING"))
        elif env_active:
            self.rviz_status_label.setText(translate("RVIZ  /  STOPPED"))
        else:
            self.rviz_status_label.setText(translate("RVIZ  /  OFFLINE"))
        self._update_csv_status()

        if env_stopping:
            self.environment_status.setText(translate("STOPPING..."))
            button = (
                self.simulation_button
                if self._environment_mode == "simulation"
                else self.real_robot_button
            )
            button.setText(
                translate(f"{self._environment_stop_spinner_frames[self._environment_stop_spinner_index]} STOPPING...")
            )
            button.setEnabled(False)
        elif calibration_active:
            self.environment_status.setText(
                translate("ZERO CALIBRATION: WAITING FOR CONTROLLERS / MOVING TO 0...")
            )
        elif self._zero_calibration_failed:
            self.environment_status.setText(
                translate("ZERO CALIBRATION FAILED — PAINTING DISABLED")
            )
        elif env_active and not self._zero_calibration_completed:
            self.environment_status.setText(
                translate("WAITING FOR ENVIRONMENT / ZERO CALIBRATION")
            )
        elif env_active:
            self.environment_status.setText(
                (translate("SIMULATION") if self._environment_mode == "simulation"
                 else translate("REAL ROBOT")) + " — " + translate("ZERO VERIFIED")
            )
        else:
            self.environment_status.setText(translate("MODE NOT SELECTED"))


    def motor_calibration_block_reason(self):
        """Return why factory-zero motion must be blocked, or None when safe."""
        painting_active = (
            self._process_active("painting_process")
            or terminal_process_group_exists(self._process_groups.get("painting_process"))
            or "painting_process" in self._stopping
        )
        if painting_active:
            return "painting is running or stopping"

        simulation_active = (
            self._environment_mode == "simulation"
            and (
                self._process_active("environment_process")
                or terminal_process_group_exists(
                    self._process_groups.get("environment_process")
                )
                or "environment_process" in self._stopping
                or self._environment_mode is not None
            )
        )
        if simulation_active:
            return "the simulation environment is running"

        home_active = (
            self._process_active("home_process")
            or terminal_process_group_exists(self._process_groups.get("home_process"))
            or "home_process" in self._stopping
        )
        if home_active:
            return "another home motion is running"

        return None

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
            self._process_active("zero_calibration_process")
            or terminal_process_group_exists(
                self._process_groups.get("zero_calibration_process")
            )
            or "zero_calibration_process" in self._stopping
        ):
            active.append("AUTOMATIC ZERO POSITION CALIBRATION")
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
        if (
            self._process_active("stl_visualization_process")
            or terminal_process_group_exists(self._process_groups.get("stl_visualization_process"))
            or "stl_visualization_process" in self._stopping
        ):
            active.append("LOAD STL PRODUCT VISUALIZATION")
        if (
            self._process_active("robot2_painting_process")
            or terminal_process_group_exists(self._process_groups.get("robot2_painting_process"))
            or "robot2_painting_process" in self._stopping
        ):
            active.append("ROBOT 2 CSV TCP PAINTING")
        if (
            self._process_active("robot3_painting_process")
            or terminal_process_group_exists(self._process_groups.get("robot3_painting_process"))
            or "robot3_painting_process" in self._stopping
        ):
            active.append("ROBOT 3 CSV TCP PAINTING")
        for robot_number in (2, 3):
            attribute = f"robot{robot_number}_home_process"
            if (
                self._process_active(attribute)
                or terminal_process_group_exists(self._process_groups.get(attribute))
                or attribute in self._stopping
            ):
                active.append(f"ROBOT {robot_number} RETURN TO HOME")
        if (
            self._process_active("robot2_visualization_process")
            or terminal_process_group_exists(self._process_groups.get("robot2_visualization_process"))
            or "robot2_visualization_process" in self._stopping
        ):
            active.append("ROBOT 2 PRODUCT / CSV VISUALIZATION")
        if (
            self._process_active("robot3_visualization_process")
            or terminal_process_group_exists(self._process_groups.get("robot3_visualization_process"))
            or "robot3_visualization_process" in self._stopping
        ):
            active.append("ROBOT 3 PRODUCT / CSV VISUALIZATION")
        if (
            self._process_active("rviz_process")
            or terminal_process_group_exists(self._process_groups.get("rviz_process"))
            or "rviz_process" in self._stopping
            or (
                self.rviz_renderpanel_widget is not None
                and self.rviz_renderpanel_widget.is_running
            )
        ):
            active.append("RVIZ RENDERPANEL")
        return active

    def _save_painting_session_records(self):
        """Append completed product counts for this application session."""
        if self._session_records_saved:
            return
        self._session_records_saved = True
        if not self._session_product_counts:
            return

        record_path = (
            Path.home() / ".local" / "share" / "OpenArmXControlStation"
            / "painting_records.csv"
        )
        try:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = (
                not record_path.exists() or record_path.stat().st_size == 0
            )
            with record_path.open("a", newline="", encoding="utf-8") as record_file:
                writer = csv.writer(record_file)
                if needs_header:
                    writer.writerow(("date", "product_name", "count"))
                for (record_date, product_name), count in sorted(
                    self._session_product_counts.items()
                ):
                    writer.writerow((record_date, product_name, count))
            self._log(f"PAINTING SESSION RECORDS SAVED: {record_path}")
        except (OSError, csv.Error) as exc:
            self._session_records_saved = False
            self._log(f"FAILED TO SAVE PAINTING SESSION RECORDS: {exc}")

    def shutdown_all(self):
        """Stop only process groups created by this page; never scan or kill ROS globally."""
        self._closing = True
        self._save_painting_session_records()
        self._joint_telemetry_timer.stop()
        self._rviz_status_timer.stop()
        self._joint_telemetry_stop_event.set()
        if self.rviz_renderpanel_widget is not None:
            self.rviz_renderpanel_widget.stop()
        if self._joint_telemetry_thread is not None:
            self._joint_telemetry_thread.join(timeout=3.0)
            self._joint_telemetry_thread = None
        for attribute in ("painting_process", "robot2_painting_process", "robot3_painting_process", "monitor_process", "home_process", "robot2_home_process", "robot3_home_process", "visualization_process", "stl_visualization_process", "robot2_visualization_process", "robot3_visualization_process", "rviz_process", "zero_calibration_process", "environment_process"):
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
