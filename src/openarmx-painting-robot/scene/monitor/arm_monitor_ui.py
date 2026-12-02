#!/usr/bin/env python3

import sys
import threading
import math
import csv
import os
import json
import xml.etree.ElementTree as ET

import rclpy
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import tf2_ros
from sensor_msgs.msg import JointState
from moveit_msgs.msg import RobotTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rcl_interfaces.srv import GetParameters
from std_msgs.msg import String

from PySide6.QtCore import QObject, Signal, Slot, QSettings, Qt, QTimer, QEvent
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QGridLayout, QLabel,
    QProgressBar, QGroupBox, QFrame, QPushButton, QDialog, QDoubleSpinBox,
    QDialogButtonBox, QFormLayout, QHBoxLayout, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QPlainTextEdit,
)
from PySide6.QtGui import QColor, QBrush

HUD_STYLE = """
QMainWindow { background-color: #0a0e14; }
QWidget {
    background-color: #0a0e14;
    color: #c8d6e5;
    font-family: "Consolas", "Monaco", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #1e2a3a;
    border-radius: 4px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
    color: #00e5ff;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #00e5ff; }
QLabel#header { color: #00e5ff; font-size: 18px; font-weight: bold; letter-spacing: 2px; }
QLabel#status { color: #7bed9f; }
QProgressBar { border: 1px solid #1e2a3a; border-radius: 3px; text-align: center; background-color: #111820; height: 16px; }
QProgressBar::chunk { background-color: #00e5ff; border-radius: 2px; }
QFrame#separator { background-color: #1e2a3a; max-height: 1px; }
QPushButton { background-color: #1e2a3a; color: #00e5ff; border: 1px solid #00e5ff; border-radius: 3px; padding: 4px 12px; }
QPushButton:hover { background-color: #2a3a4a; }
QPushButton:disabled { color: #5a6a7a; border: 1px solid #1e2a3a; }
QDoubleSpinBox { background-color: #111820; color: #c8d6e5; border: 1px solid #1e2a3a; border-radius: 3px; padding: 2px; }
QSlider::groove:horizontal { border: 1px solid #1e2a3a; height: 8px; background: #111820; margin: 2px 0; border-radius: 4px; }
QSlider::handle:horizontal { background: #00e5ff; border: 1px solid #00e5ff; width: 14px; margin: -4px 0; border-radius: 7px; }
QFrame#led_gray { background-color: #2a3a4a; border-radius: 6px; }

QTableWidget {
    background-color: #0d131c;
    gridline-color: #1e2a3a;
    border: 1px solid #1e2a3a;
    color: #c8d6e5;
    selection-background-color: transparent;
    selection-color: #c8d6e5;
}
QHeaderView::section {
    background-color: #1e2a3a;
    color: #00e5ff;
    padding: 3px;
    border: 1px solid #0d131c;
    font-size: 11px;
}
QTableWidget QTableCornerButton::section { background-color: #1e2a3a; }
QScrollBar:vertical { background: #0d131c; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #2a3a4a; border-radius: 5px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #00e5ff; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { background: #0d131c; height: 10px; margin: 0; }
QScrollBar::handle:horizontal { background: #2a3a4a; border-radius: 5px; min-width: 20px; }
QScrollBar::handle:horizontal:hover { background: #00e5ff; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
"""


class LEDIndicator(QFrame):
    def __init__(self, size=16):
        super().__init__()
        self.setFixedSize(size, size)
        self.setObjectName('led_gray')

    def set_color(self, color: QColor):
        self.setStyleSheet(
            f"background-color: rgb({color.red()}, {color.green()}, {color.blue()}); border-radius: 6px;"
        )


class MonitorRosNode(QObject):
    waypoint_tracker_received = Signal(dict)
    joint_state_received = Signal(float, dict, dict)
    controller_error_received = Signal(dict, dict, float)
    status_changed = Signal(str)
    csv_loaded = Signal(list)
    monitor_event_received = Signal(dict)

    def __init__(self, joint_names, csv_file):
        super().__init__()
        self.joint_names = joint_names
        self.csv_file = os.path.abspath(os.path.expanduser(csv_file))
        self.node = None
        self._running = False
        self._thread = None
        self._joint_limits = {}
        self._joint_effort_limits = {}
        self.csv_waypoints = []
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = None
        self.base_frame = 'world'
        self.tcp_link = 'openarmx_left_hand_tcp'
        self._tf_ready = False
        self._tf_fail_count = 0

    def _load_csv(self):
        self.csv_waypoints = []
        try:
            if not os.path.isfile(self.csv_file):
                self.status_changed.emit(f'CSV not found: {self.csv_file}')
                return

            required_columns = {'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'group_id'}
            loaded = 0
            skipped = 0

            with open(self.csv_file, 'r', newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    self.status_changed.emit('CSV file has no header.')
                    return

                missing = [c for c in required_columns if c not in reader.fieldnames]
                if missing:
                    self.status_changed.emit(
                        f'CSV missing required columns: {", ".join(missing)}'
                    )
                    return

                for row_num, row in enumerate(reader, start=2):
                    try:
                        group_id = (row.get('group_id') or '').strip()
                        x = float((row.get('x') or '').strip())
                        y = float((row.get('y') or '').strip())
                        z = float((row.get('z') or '').strip())
                        qx = float((row.get('qx') or '').strip())
                        qy = float((row.get('qy') or '').strip())
                        qz = float((row.get('qz') or '').strip())
                        qw = float((row.get('qw') or '').strip())
                    except (TypeError, ValueError) as e:
                        skipped += 1
                        if skipped <= 3:
                            self.status_changed.emit(
                                f'CSV row {row_num} parse error: {e}'
                            )
                        continue

                    if not all(math.isfinite(v) for v in (x, y, z, qx, qy, qz, qw)):
                        skipped += 1
                        continue

                    self.csv_waypoints.append((group_id, x, y, z, qx, qy, qz, qw))
                    loaded += 1

            if loaded > 0:
                msg = f'CSV Loaded: {loaded} points from {os.path.basename(self.csv_file)}'
                if skipped > 0:
                    msg += f' ({skipped} rows skipped)'
                self.status_changed.emit(msg)
                self.csv_loaded.emit(list(self.csv_waypoints))
            else:
                self.status_changed.emit(
                    f'CSV loaded but no valid waypoints: {self.csv_file}'
                )

        except Exception as e:
            self.status_changed.emit(f'Failed to load CSV: {e}')

    def start(self):
        if self._running:
            return
        self._load_csv()
        self._running = True
        self._thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop this node's spin loop without shutting down the rclpy context."""
        self._running = False
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
            self.tf_listener = None

    def _spin_loop(self):
        try:
            self.node = rclpy.create_node('arm_monitor_ui')
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)
            self._load_joint_limits_via_param()

            joint_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                                   reliability=ReliabilityPolicy.BEST_EFFORT)
            self.node.create_subscription(
                JointState, '/joint_states', self._joint_state_callback, joint_qos)
            self.node.create_subscription(
                JointTrajectoryControllerState,
                '/left_joint_trajectory_controller/controller_state',
                self._controller_state_callback,
                joint_qos,
            )
            self.node.create_subscription(
                String, '/monitor_status',
                self._monitor_status_callback,
                QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                           reliability=ReliabilityPolicy.RELIABLE),
            )

            self.status_changed.emit('ROS node started, waiting for TF...')

            while self._running and rclpy.ok():
                rclpy.spin_once(self.node, timeout_sec=0.05)
        except Exception as e:
            self.status_changed.emit(f'ROS node error: {e}')
        # NOTE: Do NOT call node.destroy_node() or rclpy.shutdown() here.

    def _monitor_status_callback(self, msg):
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        self.monitor_event_received.emit(payload)

    def _load_joint_limits_via_param(self):
        try:
            client = self.node.create_client(
                GetParameters, '/robot_state_publisher/get_parameters')
            if not client.wait_for_service(timeout_sec=2.0):
                self.status_changed.emit('Failed to find param service.')
                return

            req = GetParameters.Request()
            req.names = ['robot_description']
            future = client.call_async(req)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=3.0)

            if not future.done() or not future.result() or not future.result().values:
                return

            urdf_string = future.result().values[0].string_value
            root = ET.fromstring(urdf_string)
            for joint in root.findall('joint'):
                name = joint.get('name')
                if name in self.joint_names:
                    limit = joint.find('limit')
                    if limit is not None:
                        lower = limit.get('lower')
                        upper = limit.get('upper')
                        effort = limit.get('effort')
                        if lower is not None and upper is not None:
                            self._joint_limits[name] = (float(lower), float(upper))
                        else:
                            self._joint_limits[name] = ('CONT', 'CONT')
                        self._joint_effort_limits[name] = float(effort) if effort else 10.0
                    else:
                        self._joint_limits[name] = ('N/A', 'N/A')
                        self._joint_effort_limits[name] = 10.0

            if self._joint_limits:
                self.status_changed.emit(
                    f'Joint limits loaded for {len(self._joint_limits)} joints.')
        except Exception as e:
            self.status_changed.emit(f'Error loading limits: {e}')

    def get_joint_limits(self):
        return dict(self._joint_limits)

    def get_joint_effort_limits(self):
        return dict(self._joint_effort_limits)

    def _joint_state_callback(self, msg):
        positions = {}
        efforts = {}
        for i, name in enumerate(msg.name):
            if name in self.joint_names:
                positions[name] = msg.position[i]
                efforts[name] = msg.effort[i] if len(msg.effort) > i else 0.0

        if positions:
            self.joint_state_received.emit(0.0, positions, efforts)
        self._track_tcp_waypoint()

    def _track_tcp_waypoint(self):
        if not self.csv_waypoints:
            return

        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.base_frame, self.tcp_link, Time(),
                timeout=Duration(seconds=0.05),
            )
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            self._tf_fail_count += 1
            if self._tf_fail_count in (1, 50, 200, 500):
                self.status_changed.emit(
                    f'TF fail #{self._tf_fail_count}: {type(e).__name__}'
                )
            return
        except Exception as e:
            self._tf_fail_count += 1
            if self._tf_fail_count in (1, 50, 200):
                self.status_changed.emit(f'TF error: {type(e).__name__}: {e}')
            return

        if not self._tf_ready:
            self._tf_ready = True
            self.status_changed.emit(
                f'TCP tracker ACTIVE: {self.base_frame} -> {self.tcp_link}'
            )
        self._tf_fail_count = 0

        act_x = tf_msg.transform.translation.x
        act_y = tf_msg.transform.translation.y
        act_z = tf_msg.transform.translation.z

        min_dist = float('inf')
        nearest_idx = -1
        for i, (_, wx, wy, wz, *_rest) in enumerate(self.csv_waypoints):
            dist = math.sqrt((wx - act_x) ** 2 + (wy - act_y) ** 2 + (wz - act_z) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        total = len(self.csv_waypoints)
        progress = (nearest_idx / (total - 1)) * 100 if total > 1 else 0

        self.waypoint_tracker_received.emit({
            'nearest_idx': nearest_idx,
            'distance': min_dist * 1000.0,
            'total_waypoints': total,
            'progress': progress,
        })

    def _controller_state_callback(self, msg):
        if not msg.joint_names or not msg.error.positions:
            return
        errors = {}
        references = {}
        for name, err, ref in zip(msg.joint_names, msg.error.positions,
                                  msg.reference.positions):
            if name in self.joint_names:
                errors[name] = abs(err)
                references[name] = ref
        if errors:
            stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.controller_error_received.emit(errors, references, stamp_sec)


class SettingsDialog(QDialog):
    def __init__(self, current_limit_rad, current_freq_hz,
                 current_retention_sec, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Monitor Settings')
        self.setMinimumWidth(350)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.error_spin = QDoubleSpinBox()
        self.error_spin.setRange(0.1, 90.0)
        self.error_spin.setDecimals(2)
        self.error_spin.setSingleStep(0.5)
        self.error_spin.setValue(math.degrees(current_limit_rad))
        self.error_spin.setSuffix(' deg')
        form.addRow('Max Joint Error:', self.error_spin)

        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(1.0, 500.0)
        self.freq_spin.setDecimals(1)
        self.freq_spin.setSingleStep(10.0)
        self.freq_spin.setValue(current_freq_hz)
        self.freq_spin.setSuffix(' Hz')
        form.addRow('Control Frequency:', self.freq_spin)

        self.retention_spin = QDoubleSpinBox()
        self.retention_spin.setRange(5.0, 300.0)
        self.retention_spin.setDecimals(0)
        self.retention_spin.setSingleStep(10.0)
        self.retention_spin.setValue(current_retention_sec)
        self.retention_spin.setSuffix(' sec')
        form.addRow('Data Retention:', self.retention_spin)

        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return (math.radians(self.error_spin.value()),
                self.freq_spin.value(),
                self.retention_spin.value())


class MonitorWindow(QMainWindow):
    ros_stop_finished = Signal(str)

    JOINT_NAMES = [
        'openarmx_left_joint1', 'openarmx_left_joint2',
        'openarmx_left_joint3', 'openarmx_left_joint4',
        'openarmx_left_joint5', 'openarmx_left_joint6',
        'openarmx_left_joint7',
    ]

    DEFAULT_ERROR_LIMIT = 0.05
    DEFAULT_FREQ_HZ = 100.0
    DEFAULT_RETENTION_SEC = 50.0

    TABLE_VISIBLE_ROWS = 5
    ACTIVE_ROW_CENTER = 2
    BLINK_INTERVAL_MS = 400
    ROW_HEIGHT = 22

    def __init__(self):
        super().__init__()
        self.ros_stop_finished.connect(
            self._on_ros_stop_finished, Qt.QueuedConnection)
        self.setWindowTitle('OpenArmX | Joint Monitor HUD')
        self.setMinimumSize(1500, 980)

        self._shutdown_in_progress = False
        self._shutdown_steps_total = 5
        self._shutdown_step = 0
        self._shutdown_continue = None
        self._shutdown_warning = ''

        self.error_threshold = self._load_setting(
            'monitor/error_limit', self.DEFAULT_ERROR_LIMIT)
        self.control_freq_hz = self._load_setting(
            'monitor/control_freq', self.DEFAULT_FREQ_HZ)
        self.retention_sec = self._load_setting(
            'monitor/retention_sec', self.DEFAULT_RETENTION_SEC)

        self._joint_limits = {}
        self._joint_effort_limits = {}

        self.history_buffer = []
        self.is_replay_mode = False
        self.is_recording = False

        self._waypoint_rows = []
        self._active_wp_idx = -1
        self._blink_on = False
        self._has_live_data = False

        self._last_wp_data = {
            'nearest_idx': -1,
            'distance': 0.0,
            'total_waypoints': 0,
            'progress': 0.0,
        }

        self._trajectory_timeline = None
        self._timeline_start_time = 0.0
        self._timeline_durations = []
        self._timeline_arrival = []
        self._timeline_group_start_wp = 0
        self._timeline_total_waypoints = 0
        self._controller_wp_idx = -1
        self._has_controller_wp = False

        csv_file = '~/openarmx_ws/src/openarmx-painting-robot/scene/scripts/84.csv'

        self.ros_node = MonitorRosNode(self.JOINT_NAMES, csv_file)
        self.ros_node.waypoint_tracker_received.connect(self.on_waypoint_tracker)
        self.ros_node.joint_state_received.connect(self.on_joint_state)
        self.ros_node.controller_error_received.connect(self.on_controller_error)
        self.ros_node.status_changed.connect(self.on_status)
        self.ros_node.csv_loaded.connect(self.on_csv_loaded)
        self.ros_node.monitor_event_received.connect(self.on_monitor_event)

        self.position_labels = {}
        self.reference_labels = {}
        self.error_labels = {}
        self.error_bars = {}
        self.limit_lower_labels = {}
        self.limit_upper_labels = {}
        self.limit_actual_labels = {}
        self.limit_lower_margin_labels = {}
        self.limit_upper_margin_labels = {}
        self.limit_leds = {}
        self.torque_bars = {}
        self.torque_labels = {}

        self._build_ui()
        self.record_btn.setText('Start Recording')
        self.ros_node.start()

        QTimer.singleShot(500, self._report_csv_status)

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(self.BLINK_INTERVAL_MS)
        self._blink_timer.timeout.connect(self._toggle_blink)

        self._timeline_timer = QTimer(self)
        self._timeline_timer.setInterval(100)
        self._timeline_timer.timeout.connect(self._update_from_timeline)
        self._timeline_timer.start()

        self._limit_poll_timer = QTimer(self)
        self._limit_poll_timer.setInterval(500)
        self._limit_poll_timer.timeout.connect(self._poll_joint_limits)
        self._limit_poll_timer.start()

        QTimer.singleShot(0, self._reset_all_displays)

    def eventFilter(self, obj, event):
        if obj is self.centralWidget() and event.type() == QEvent.Resize:
            if hasattr(self, '_position_overlay'):
                self._position_overlay()
        return super().eventFilter(obj, event)

    def _reset_all_displays(self):
        self.nearest_wp_label.setText('Nearest WP: --')
        self.distance_label.setText('Distance: -- mm')
        self.source_label.setText('Source: --')
        self.progress_bar.setValue(0)
        self._active_wp_idx = -1
        self._blink_on = False
        self._apply_active_row_style()

        for name in self.JOINT_NAMES:
            if name in self.position_labels:
                self.position_labels[name].setText('--')
            if name in self.reference_labels:
                self.reference_labels[name].setText('--')
            if name in self.error_labels:
                self.error_labels[name].setText('--')
            if name in self.error_bars:
                self.error_bars[name].setValue(0)
            if name in self.limit_actual_labels:
                self.limit_actual_labels[name].setText('--')
            if name in self.limit_lower_margin_labels:
                self.limit_lower_margin_labels[name].setText('--')
            if name in self.limit_upper_margin_labels:
                self.limit_upper_margin_labels[name].setText('--')
            if name in self.limit_leds:
                self.limit_leds[name].set_color(QColor("#2a3a4a"))
            if name in self.torque_labels:
                self.torque_labels[name].setText('0.0 Nm')
            if name in self.torque_bars:
                self.torque_bars[name].setValue(0)

        self.history_buffer.clear()
        self.replay_slider.blockSignals(True)
        self.replay_slider.setRange(0, 0)
        self.replay_slider.setValue(0)
        self.replay_slider.setEnabled(False)
        self.replay_slider.blockSignals(False)
        self.replay_info_label.setText('Recorded: 0 frames (0.0s)')
        self.replay_btn.setEnabled(False)
        self.status_label.setText(
            'Waiting for control program (PROGRAM_START)...')

    @Slot(list)
    def on_csv_loaded(self, waypoints):
        self._waypoint_rows = list(waypoints)
        self._populate_waypoint_table()

    def _populate_waypoint_table(self):
        table = self.wp_table
        table.setRowCount(0)
        table.setRowCount(len(self._waypoint_rows))

        for i, w in enumerate(self._waypoint_rows):
            group_id, x, y, z, qx, qy, qz, qw = w
            vals = [
                f'{i + 1}',
                str(group_id),
                f'{x:+.4f}',
                f'{y:+.4f}',
                f'{z:+.4f}',
                f'{qx:+.4f}',
                f'{qy:+.4f}',
                f'{qz:+.4f}',
                f'{qw:+.4f}',
            ]
            for c, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if c in (0, 1):
                    item.setTextAlignment(Qt.AlignCenter)
                else:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setBackground(QBrush(QColor('#0d131c')))
                item.setForeground(QBrush(QColor('#c8d6e5')))
                table.setItem(i, c, item)

        self._active_wp_idx = -1
        self._blink_on = False
        self._apply_active_row_style()

    def _set_active_waypoint(self, idx):
        if idx < 0 or idx >= self.wp_table.rowCount():
            return
        if idx == self._active_wp_idx:
            return
        self._active_wp_idx = idx
        self._scroll_active_to_center()
        self._apply_active_row_style(force_visible=True)

    def _scroll_active_to_center(self):
        table = self.wp_table
        if self._active_wp_idx < 0:
            return
        item = table.item(self._active_wp_idx, 0)
        if item is None:
            return
        table.scrollToItem(item, QAbstractItemView.PositionAtCenter)
        bar = table.verticalScrollBar()
        target_top_row = self._active_wp_idx - self.ACTIVE_ROW_CENTER
        target_top_row = max(
            0,
            min(target_top_row,
                max(0, table.rowCount() - self.TABLE_VISIBLE_ROWS)),
        )
        bar.setValue(target_top_row)

    def _apply_active_row_style(self, force_visible=False):
        table = self.wp_table
        nrows = table.rowCount()
        ncols = table.columnCount()
        if nrows == 0:
            return

        normal_bg = QBrush(QColor('#0d131c'))
        normal_fg = QBrush(QColor('#c8d6e5'))
        active_on_bg = QBrush(QColor('#00e5ff'))
        active_off_bg = QBrush(QColor('#0d3a45'))
        active_fg = QBrush(QColor('#0a0e14'))
        group_fg = QBrush(QColor('#ffd166'))

        for r in range(nrows):
            if r == self._active_wp_idx:
                if force_visible:
                    self._blink_on = True
                bg = active_on_bg if self._blink_on else active_off_bg
                for c in range(ncols):
                    it = table.item(r, c)
                    if it is None:
                        continue
                    it.setBackground(bg)
                    it.setForeground(active_fg)
            else:
                for c in range(ncols):
                    it = table.item(r, c)
                    if it is None:
                        continue
                    it.setBackground(normal_bg)
                    if c == 1:
                        it.setForeground(group_fg)
                    else:
                        it.setForeground(normal_fg)

    def _toggle_blink(self):
        if self._active_wp_idx < 0:
            return
        self._blink_on = not self._blink_on
        self._apply_active_row_style()

    def _report_csv_status(self):
        n = len(self.ros_node.csv_waypoints)
        path = self.ros_node.csv_file
        if n == 0:
            self.status_label.setText(f'WARNING: CSV EMPTY: {path}')
            self.status_label.setStyleSheet('color: #ff6b6b;')
        else:
            self.status_label.setText(
                f'CSV OK: {n} waypoints loaded. '
                f'Waiting for control program (PROGRAM_START)...')
            self.status_label.setStyleSheet('color: #7bed9f;')

    def _load_setting(self, key, default):
        settings = QSettings()
        val = settings.value(key, default, type=float)
        return val if val is not None and val > 0 else default

    def _save_settings(self):
        settings = QSettings()
        settings.setValue('monitor/error_limit', self.error_threshold)
        settings.setValue('monitor/control_freq', self.control_freq_hz)
        settings.setValue('monitor/retention_sec', self.retention_sec)
        settings.sync()

    def _poll_joint_limits(self):
        limits = self.ros_node.get_joint_limits()
        effort_limits = self.ros_node.get_joint_effort_limits()
        if limits and not self._joint_limits:
            self._joint_limits = limits
            self._joint_effort_limits = effort_limits
            self._populate_limit_table_defaults()
            self._limit_poll_timer.stop()

    def _populate_limit_table_defaults(self):
        for name in self.JOINT_NAMES:
            if name in self._joint_limits:
                lower, upper = self._joint_limits[name]
                if lower == 'CONT':
                    self.limit_lower_labels[name].setText('Continuous')
                    self.limit_upper_labels[name].setText('Continuous')
                elif lower == 'N/A':
                    self.limit_lower_labels[name].setText('N/A')
                    self.limit_upper_labels[name].setText('N/A')
                else:
                    self.limit_lower_labels[name].setText(
                        f'{lower:+.3f} ({math.degrees(lower):+.1f} deg)')
                    self.limit_upper_labels[name].setText(
                        f'{upper:+.3f} ({math.degrees(upper):+.1f} deg)')

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        left_panel = QWidget()
        main_layout = QVBoxLayout(left_panel)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(12)

        header_row = QHBoxLayout()
        header = QLabel('ROBOT ARM MONITOR')
        header.setObjectName('header')
        header_row.addWidget(header)
        header_row.addStretch()
        self.settings_btn = QPushButton('Settings')
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        header_row.addWidget(self.settings_btn)
        main_layout.addLayout(header_row)

        self.status_label = QLabel('Initializing...')
        self.status_label.setObjectName('status')
        main_layout.addWidget(self.status_label)

        self.limit_label = QLabel(
            f'Max |Error|: {math.degrees(self.error_threshold):.2f} deg | '
            f'Freq: {self.control_freq_hz:.1f} Hz | '
            f'Retention: {self.retention_sec:.0f}s'
        )
        main_layout.addWidget(self.limit_label)

        sep = QFrame()
        sep.setObjectName('separator')
        sep.setFrameShape(QFrame.HLine)
        main_layout.addWidget(sep)

        tracker_group = QGroupBox('TCP-CSV Waypoint Tracker (Live)')
        tracker_layout = QVBoxLayout(tracker_group)

        info_row = QHBoxLayout()
        self.nearest_wp_label = QLabel('Nearest WP: --')
        self.distance_label = QLabel('Distance: -- mm')
        self.source_label = QLabel('Source: --')
        info_row.addWidget(self.nearest_wp_label)
        info_row.addStretch()
        info_row.addWidget(self.distance_label)
        info_row.addWidget(self.source_label)
        tracker_layout.addLayout(info_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat('%p%')
        tracker_layout.addWidget(self.progress_bar)

        headers = ['ID', 'Group', 'X (m)', 'Y (m)', 'Z (m)',
                   'qx', 'qy', 'qz', 'qw']
        self.wp_table = QTableWidget(0, len(headers))
        self.wp_table.setHorizontalHeaderLabels(headers)
        self.wp_table.verticalHeader().setVisible(False)
        self.wp_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.wp_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.wp_table.setFocusPolicy(Qt.NoFocus)
        self.wp_table.setShowGrid(True)
        self.wp_table.setAlternatingRowColors(False)
        self.wp_table.setWordWrap(False)

        hh = self.wp_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        for c in range(2, len(headers)):
            hh.setSectionResizeMode(c, QHeaderView.Stretch)
        hh.setHighlightSections(False)
        hh.setFixedHeight(24)

        vh = self.wp_table.verticalHeader()
        vh.setDefaultSectionSize(self.ROW_HEIGHT)
        vh.setSectionResizeMode(QHeaderView.Fixed)

        self.wp_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.wp_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.wp_table.setFixedHeight(
            self.TABLE_VISIBLE_ROWS * self.ROW_HEIGHT + hh.height() + 4
        )

        tracker_layout.addWidget(self.wp_table)
        main_layout.addWidget(tracker_group)

        joint_group = QGroupBox('JOINT TRACKING (reference vs actual) [deg]')
        joint_layout = QGridLayout(joint_group)
        joint_layout.setHorizontalSpacing(18)
        joint_layout.setVerticalSpacing(8)

        jheaders = ['Joint', 'Actual (deg)', 'Reference (deg)',
                    '|Error| (deg)', 'Error Bar']
        for col, text in enumerate(jheaders):
            joint_layout.addWidget(QLabel(text), 0, col)

        for i, name in enumerate(self.JOINT_NAMES, start=1):
            joint_layout.addWidget(
                QLabel(name.replace('openarmx_left_joint', 'J')), i, 0)
            pos_label = QLabel('--'); pos_label.setMinimumWidth(85)
            joint_layout.addWidget(pos_label, i, 1)
            self.position_labels[name] = pos_label
            ref_label = QLabel('--'); ref_label.setMinimumWidth(85)
            joint_layout.addWidget(ref_label, i, 2)
            self.reference_labels[name] = ref_label
            err_label = QLabel('--'); err_label.setMinimumWidth(85)
            joint_layout.addWidget(err_label, i, 3)
            self.error_labels[name] = err_label
            bar = QProgressBar(); bar.setRange(0, 100)
            bar.setTextVisible(False); bar.setMaximumWidth(140)
            joint_layout.addWidget(bar, i, 4)
            self.error_bars[name] = bar
        main_layout.addWidget(joint_group)

        limit_group = QGroupBox('JOINT LIMITS vs ACTUAL (real-time feasibility)')
        limit_layout = QGridLayout(limit_group)
        limit_layout.setHorizontalSpacing(14)
        limit_layout.setVerticalSpacing(8)

        lheaders = [
            'Joint', 'Lower (rad / deg)', 'Upper (rad / deg)',
            'Actual (deg)', 'Lower Margin (deg)', 'Upper Margin (deg)',
            'Status',
        ]
        for col, text in enumerate(lheaders):
            limit_layout.addWidget(QLabel(text), 0, col)

        for i, name in enumerate(self.JOINT_NAMES, start=1):
            limit_layout.addWidget(
                QLabel(name.replace('openarmx_left_joint', 'J')), i, 0)
            lower_label = QLabel('--'); lower_label.setMinimumWidth(120)
            limit_layout.addWidget(lower_label, i, 1)
            self.limit_lower_labels[name] = lower_label
            upper_label = QLabel('--'); upper_label.setMinimumWidth(120)
            limit_layout.addWidget(upper_label, i, 2)
            self.limit_upper_labels[name] = upper_label
            actual_label = QLabel('--'); actual_label.setMinimumWidth(85)
            limit_layout.addWidget(actual_label, i, 3)
            self.limit_actual_labels[name] = actual_label
            lower_margin_label = QLabel('--'); lower_margin_label.setMinimumWidth(85)
            limit_layout.addWidget(lower_margin_label, i, 4)
            self.limit_lower_margin_labels[name] = lower_margin_label
            upper_margin_label = QLabel('--'); upper_margin_label.setMinimumWidth(85)
            limit_layout.addWidget(upper_margin_label, i, 5)
            self.limit_upper_margin_labels[name] = upper_margin_label
            led = LEDIndicator(size=16)
            led_container = QWidget()
            led_layout = QHBoxLayout(led_container)
            led_layout.setContentsMargins(0, 0, 0, 0)
            led_layout.addWidget(led); led_layout.addStretch()
            limit_layout.addWidget(led_container, i, 6)
            self.limit_leds[name] = led
        main_layout.addWidget(limit_group)

        replay_group = QGroupBox('HISTORY REPLAY (Black Box)')
        replay_layout = QVBoxLayout(replay_group)

        replay_row = QHBoxLayout()
        self.replay_slider = QSlider(Qt.Horizontal)
        self.replay_slider.setRange(0, 0)
        self.replay_slider.setEnabled(False)
        self.replay_slider.valueChanged.connect(self.on_replay_slider_moved)

        self.replay_info_label = QLabel('Recorded: 0 frames (0.0s)')

        self.record_btn = QPushButton('Start Recording')
        self.record_btn.clicked.connect(self.on_toggle_recording)

        self.replay_btn = QPushButton('Go Live')
        self.replay_btn.clicked.connect(self.on_go_live)
        self.replay_btn.setEnabled(False)

        replay_row.addWidget(QLabel('Start'))
        replay_row.addWidget(self.replay_slider)
        replay_row.addWidget(QLabel('End'))
        replay_row.addWidget(self.replay_info_label)
        replay_row.addWidget(self.record_btn)
        replay_row.addWidget(self.replay_btn)

        replay_layout.addLayout(replay_row)
        main_layout.addWidget(replay_group)
        main_layout.addStretch()

        root_layout.addWidget(left_panel, stretch=4)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        torque_group = QGroupBox('TORQUE SIDEBAR (Load %)')
        torque_group_layout = QVBoxLayout(torque_group)
        torque_group_layout.setAlignment(Qt.AlignTop)
        torque_grid = QGridLayout()
        torque_grid.setHorizontalSpacing(10)
        torque_grid.setVerticalSpacing(8)

        for i, name in enumerate(self.JOINT_NAMES):
            label = QLabel(name.replace('openarmx_left_joint', 'J'))
            label.setStyleSheet("font-weight: bold;")
            torque_grid.addWidget(label, i, 0)
            val_label = QLabel('0.0 Nm')
            val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_label.setMinimumWidth(60)
            torque_grid.addWidget(val_label, i, 1)
            self.torque_labels[name] = val_label
            bar = QProgressBar()
            bar.setOrientation(Qt.Vertical); bar.setRange(0, 100)
            bar.setMinimumHeight(80); bar.setMaximumWidth(20)
            bar_container = QWidget()
            bar_layout = QHBoxLayout(bar_container)
            bar_layout.setContentsMargins(0, 0, 0, 0)
            bar_layout.setAlignment(Qt.AlignCenter)
            bar_layout.addWidget(bar)
            torque_grid.addWidget(bar_container, i, 2)
            self.torque_bars[name] = bar
        torque_group_layout.addLayout(torque_grid)
        right_layout.addWidget(torque_group)

        event_group = QGroupBox('EVENT LOG (Control Program)')
        event_layout = QVBoxLayout(event_group)
        self.event_log = QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumBlockCount(500)
        self.event_log.setStyleSheet("""
            QPlainTextEdit {
                background-color: #0d131c;
                border: 1px solid #1e2a3a;
                color: #7bed9f;
                font-size: 11px;
            }
        """)
        self.event_log.setMinimumHeight(200)
        event_layout.addWidget(self.event_log)
        right_layout.addWidget(event_group)
        right_layout.addStretch()
        root_layout.addWidget(right_panel, stretch=1)

        self.shutdown_overlay = QFrame(central)
        self.shutdown_overlay.setStyleSheet(
            "QFrame { background-color: rgba(10, 14, 20, 230); "
            "border: 1px solid #00e5ff; border-radius: 8px; }"
        )
        self.shutdown_overlay.setVisible(False)

        overlay_layout = QVBoxLayout(self.shutdown_overlay)
        overlay_layout.setContentsMargins(24, 24, 24, 24)
        overlay_layout.setSpacing(16)

        self.shutdown_label = QLabel('Shutting down...')
        self.shutdown_label.setAlignment(Qt.AlignCenter)
        self.shutdown_label.setStyleSheet(
            "color: #00e5ff; font-size: 16px; font-weight: bold;"
        )
        overlay_layout.addWidget(self.shutdown_label)

        self.shutdown_status = QLabel('Preparing to close...')
        self.shutdown_status.setAlignment(Qt.AlignCenter)
        self.shutdown_status.setStyleSheet("color: #c8d6e5; font-size: 12px;")
        overlay_layout.addWidget(self.shutdown_status)

        self.shutdown_progress = QProgressBar()
        self.shutdown_progress.setRange(0, 100)
        self.shutdown_progress.setValue(0)
        self.shutdown_progress.setTextVisible(True)
        self.shutdown_progress.setFormat('%p%')
        self.shutdown_progress.setFixedHeight(20)
        overlay_layout.addWidget(self.shutdown_progress)

        def _position_overlay():
            if not self.shutdown_overlay.isVisible():
                return
            parent_size = central.size()
            ow, oh = 420, 140
            x = max(0, (parent_size.width() - ow) // 2)
            y = max(0, (parent_size.height() - oh) // 2)
            self.shutdown_overlay.setGeometry(x, y, ow, oh)
        self._position_overlay = _position_overlay
        central.installEventFilter(self)

    @Slot(dict)
    def on_waypoint_tracker(self, data):
        self._last_wp_data = dict(data)
        if self.is_replay_mode:
            return
        if not self._has_controller_wp:
            return
        self.distance_label.setText(f"Distance: {data['distance']:.1f} mm")

    def _update_from_timeline(self):
        if self.is_replay_mode:
            return
        if not self._trajectory_timeline:
            return
        if not self._timeline_arrival:
            return

        node = self.ros_node.node
        if node is None:
            return
        now = node.get_clock().now().nanoseconds * 1e-9

        elapsed = now - self._timeline_start_time
        if elapsed < 0:
            return

        local_idx = 0
        for i, t in enumerate(self._timeline_arrival):
            if elapsed >= t:
                local_idx = i
            else:
                break

        wp_global = self._timeline_group_start_wp + local_idx
        total = self._timeline_total_waypoints
        if total <= 0:
            total = len(self._waypoint_rows)
        if total <= 0:
            return

        self._controller_wp_idx = wp_global
        self._has_controller_wp = True

        progress = (wp_global / (total - 1)) * 100 if total > 1 else 0
        self.progress_bar.setValue(int(progress))
        self.nearest_wp_label.setText(
            f'Nearest WP: {wp_global + 1} / {total}')
        self.source_label.setText(
            f'Source: Controller (t={elapsed:.2f}s)')

        if not self._has_live_data:
            self._has_live_data = True
            self._blink_timer.start()

        if 0 <= wp_global < self.wp_table.rowCount():
            self._set_active_waypoint(wp_global)

    @Slot(float, dict, dict)
    def on_joint_state(self, elapsed_sec, positions, efforts):
        if self.is_replay_mode:
            return
        self.update_joint_state_ui(positions, efforts)
        if self.is_recording:
            self._record_history(positions, efforts)

    @Slot(dict, dict, float)
    def on_controller_error(self, errors, references, stamp_sec):
        if self.is_replay_mode:
            return
        self.update_controller_error_ui(errors, references)
        if self.is_recording and self.history_buffer:
            self.history_buffer[-1]['errors'] = dict(errors)
            self.history_buffer[-1]['references'] = dict(references)

    def _record_history(self, positions, efforts):
        wp_snapshot = dict(self._last_wp_data)
        wp_snapshot['controller_idx'] = self._controller_wp_idx
        wp_snapshot['controller_active'] = self._has_controller_wp

        frame_data = {
            'positions': dict(positions),
            'efforts': dict(efforts),
            'errors': {},
            'references': {},
            'wp': wp_snapshot,
        }
        self.history_buffer.append(frame_data)
        max_frames = int(self.retention_sec * self.control_freq_hz)
        while len(self.history_buffer) > max_frames:
            self.history_buffer.pop(0)

        self.replay_slider.blockSignals(True)
        self.replay_slider.setRange(0, max(0, len(self.history_buffer) - 1))
        if not self.is_replay_mode:
            self.replay_slider.setValue(self.replay_slider.maximum())
        self.replay_slider.setEnabled(True)
        self.replay_slider.blockSignals(False)

        duration = len(self.history_buffer) / self.control_freq_hz
        self.replay_info_label.setText(
            f'Recorded: {len(self.history_buffer)} frames ({duration:.1f}s)')

    @Slot()
    def on_toggle_recording(self):
        self.is_recording = not self.is_recording
        if self.is_recording:
            self.record_btn.setText('Stop Recording')
            self.status_label.setText('Recording started manually.')
        else:
            self.record_btn.setText('Start Recording')
            self.status_label.setText(
                f'Recording stopped. Use slider to replay '
                f'{len(self.history_buffer)} frames.')
            if self.history_buffer:
                self.replay_slider.blockSignals(True)
                self.replay_slider.setRange(0, len(self.history_buffer) - 1)
                self.replay_slider.setValue(len(self.history_buffer) - 1)
                self.replay_slider.setEnabled(True)
                self.replay_slider.blockSignals(False)

    @Slot(int)
    def on_replay_slider_moved(self, index):
        if not self.history_buffer:
            self.status_label.setText('REPLAY: no frames recorded yet.')
            return
        if index < 0 or index >= len(self.history_buffer):
            return

        self.is_replay_mode = True
        self.replay_btn.setEnabled(True)
        self._blink_timer.stop()
        self._blink_on = True

        frame = self.history_buffer[index]
        self.status_label.setText(
            f'REPLAY MODE: Frame {index} / {len(self.history_buffer) - 1}')

        self.update_joint_state_ui(frame['positions'], frame['efforts'])

        if frame['errors'] and frame['references']:
            self.update_controller_error_ui(frame['errors'], frame['references'])
        else:
            for name in self.JOINT_NAMES:
                if name in self.error_labels:
                    self.error_labels[name].setText('--')
                if name in self.reference_labels:
                    self.reference_labels[name].setText('--')
                if name in self.error_bars:
                    self.error_bars[name].setValue(0)

        wp = frame.get('wp') or {}
        nearest_idx = wp.get('nearest_idx', -1)
        controller_idx = wp.get('controller_idx', -1)
        total = wp.get('total_waypoints', 0)
        dist = wp.get('distance', 0.0)
        prog = wp.get('progress', 0.0)
        use_controller = wp.get('controller_active', False) and controller_idx >= 0

        if use_controller:
            idx_to_use = controller_idx
            self.source_label.setText('Source: Controller (replay)')
        else:
            idx_to_use = nearest_idx
            self.source_label.setText('Source: TF (replay)')

        if total > 0 and idx_to_use >= 0:
            self.nearest_wp_label.setText(
                f'Nearest WP: {idx_to_use + 1} / {total}')
            prog = (idx_to_use / (total - 1)) * 100 if total > 1 else 0.0
        else:
            self.nearest_wp_label.setText('Nearest WP: --')
        self.distance_label.setText(f'Distance: {dist:.1f} mm')
        self.progress_bar.setValue(int(prog))

        if 0 <= idx_to_use < self.wp_table.rowCount():
            self._active_wp_idx = idx_to_use
            self._scroll_active_to_center()
            self._apply_active_row_style(force_visible=True)
        else:
            self._active_wp_idx = -1
            self._apply_active_row_style()

    def on_go_live(self):
        self.is_replay_mode = False
        self.replay_slider.blockSignals(True)
        self.replay_slider.setValue(self.replay_slider.maximum())
        self.replay_slider.blockSignals(False)
        self.status_label.setText('LIVE MODE')
        self.replay_btn.setEnabled(False)
        if self._has_live_data:
            self._blink_timer.start()

    @Slot(dict)
    def on_monitor_event(self, ev):
        event = ev.get('event', '')
        message = ev.get('message', '')
        stamp = ev.get('stamp', 0.0)
        extra = ev.get('extra', '')

        if event == 'TRAJECTORY_PUBLISHED' and extra:
            try:
                timeline = json.loads(extra)
                self._trajectory_timeline = timeline
                self._timeline_start_time = timeline.get('start_time', 0.0)
                self._timeline_arrival = timeline.get(
                    'waypoint_arrival_times', [])
                self._timeline_group_start_wp = timeline.get(
                    'group_start_wp', 0)
                self._timeline_total_waypoints = timeline.get(
                    'total_waypoints', 0)
                if not self._timeline_total_waypoints:
                    self._timeline_total_waypoints = len(self._waypoint_rows)
                self._has_controller_wp = False
            except Exception:
                pass

        label = f'[{event}] {message}'
        if event in ('ERROR', 'ROBOT_STOP', 'PLAN_FAIL',
                     'EXEC_FAIL', 'VERIFY_FAIL'):
            self.status_label.setStyleSheet('color: #ff6b6b;')
        elif event in ('PROGRAM_END', 'RECORD_STOP'):
            self.status_label.setStyleSheet('color: #7bed9f;')
        else:
            self.status_label.setStyleSheet('color: #00e5ff;')
        self.status_label.setText(label)

        self._append_event_log(stamp, event, message)

        if event in ('PROGRAM_START', 'RECORD_START'):
            if event == 'PROGRAM_START':
                self.history_buffer.clear()
                self.replay_slider.blockSignals(True)
                self.replay_slider.setRange(0, 0)
                self.replay_slider.setValue(0)
                self.replay_slider.setEnabled(False)
                self.replay_slider.blockSignals(False)
                self.replay_info_label.setText('Recorded: 0 frames (0.0s)')
                self.replay_btn.setEnabled(False)
                self._has_controller_wp = False
                self._controller_wp_idx = -1
                self._trajectory_timeline = None
                self._timeline_arrival = []
                self._timeline_group_start_wp = 0
                self._timeline_total_waypoints = 0
                self.nearest_wp_label.setText('Nearest WP: --')
                self.distance_label.setText('Distance: -- mm')
                self.source_label.setText('Source: --')
                self.progress_bar.setValue(0)
                self._active_wp_idx = -1
                self._blink_on = False
                self._apply_active_row_style()

            if not self.is_recording:
                self.is_recording = True
                self.record_btn.setText('Stop Recording')
            self.status_label.setText(
                f'[PROGRAM START] Recording... ({message})')

        elif event in ('RECORD_STOP', 'PROGRAM_END'):
            if self.is_recording:
                self.is_recording = False
                self.record_btn.setText('Start Recording')
                if self.history_buffer:
                    self.replay_slider.blockSignals(True)
                    self.replay_slider.setRange(0, len(self.history_buffer) - 1)
                    self.replay_slider.setValue(len(self.history_buffer) - 1)
                    self.replay_slider.setEnabled(True)
                    self.replay_slider.blockSignals(False)
                self.status_label.setText(
                    f'[PROGRAM END] Recording stopped. '
                    f'{len(self.history_buffer)} frames ready for replay.')

        elif event in ('ROBOT_STOP', 'ERROR', 'PLAN_FAIL',
                       'EXEC_FAIL', 'VERIFY_FAIL'):
            if self.is_recording:
                self.is_recording = False
                self.record_btn.setText('Start Recording')
                if self.history_buffer:
                    self.replay_slider.blockSignals(True)
                    self.replay_slider.setRange(0, len(self.history_buffer) - 1)
                    self.replay_slider.setValue(len(self.history_buffer) - 1)
                    self.replay_slider.setEnabled(True)
                    self.replay_slider.blockSignals(False)
            self.status_label.setText(f'[{event}] {message}')
            self.status_label.setStyleSheet('color: #ff6b6b;')

    def _append_event_log(self, stamp, event, message):
        color_map = {
            'PROGRAM_START': '#00e5ff',
            'PROGRAM_END': '#7bed9f',
            'RECORD_START': '#00e5ff',
            'RECORD_STOP': '#7bed9f',
            'GROUP_START': '#c8d6e5',
            'GROUP_END': '#7bed9f',
            'PLAN_FAIL': '#ff6b6b',
            'EXEC_FAIL': '#ff6b6b',
            'VERIFY_FAIL': '#ff6b6b',
            'ERROR': '#ff6b6b',
            'ROBOT_STOP': '#ff9f43',
            'TRAJECTORY_PUBLISHED': '#c8d6e5',
        }
        color = color_map.get(event, '#c8d6e5')
        ts = f'{stamp:10.3f}'
        line = (f'<span style="color:#5a6a7a">[{ts}]</span> '
                f'<span style="color:{color}; font-weight:bold">'
                f'{event:20s}</span> '
                f'<span style="color:#c8d6e5">{message}</span>')
        self.event_log.appendHtml(line)

    def update_joint_state_ui(self, positions, efforts):
        for name, pos in positions.items():
            if name in self.position_labels:
                self.position_labels[name].setText(
                    f'{math.degrees(pos):+.2f} deg')
        self._update_limit_table(positions)
        for name, effort in efforts.items():
            if name in self.torque_bars and name in self._joint_effort_limits:
                max_effort = self._joint_effort_limits[name]
                if max_effort <= 0:
                    max_effort = 1.0
                ratio = min(abs(effort) / max_effort, 1.0)
                self.torque_labels[name].setText(f'{effort:+.2f} Nm')
                bar = self.torque_bars[name]
                bar.setValue(int(ratio * 100))
                if ratio < 0.5:
                    t = ratio / 0.5
                    r = int(255 * t); g = int(255 * t); b = 255
                else:
                    t = (ratio - 0.5) / 0.5
                    r = 255; g = int(255 * (1 - t)); b = 0
                color = QColor(r, g, b)
                bar.setStyleSheet(
                    f"QProgressBar::chunk {{ background-color: {color.name()}; border-radius: 2px; }}")

    def update_controller_error_ui(self, errors, references):
        for name, err in errors.items():
            if name in self.error_labels:
                self.error_labels[name].setText(f'{math.degrees(err):.2f}')
            if name in self.reference_labels:
                ref_val = references.get(name)
                if ref_val is not None:
                    self.reference_labels[name].setText(
                        f'{math.degrees(ref_val):+.2f} deg')
            if name in self.error_bars:
                bar = self.error_bars[name]
                normalized = int(min((err / self.error_threshold) * 100, 100))
                bar.setValue(normalized)
                if err > self.error_threshold:
                    bar.setStyleSheet(
                        "QProgressBar::chunk { background-color: #ff6b6b; }")
                    self.error_labels[name].setStyleSheet('color: #ff6b6b;')
                else:
                    bar.setStyleSheet(
                        "QProgressBar::chunk { background-color: #00e5ff; }")
                    self.error_labels[name].setStyleSheet('color: #c8d6e5;')

    def _update_limit_table(self, positions):
        if not self._joint_limits:
            return
        for name in self.JOINT_NAMES:
            if name not in positions or name not in self._joint_limits:
                continue
            actual_rad = positions[name]
            lower, upper = self._joint_limits[name]
            self.limit_actual_labels[name].setText(
                f'{math.degrees(actual_rad):+.2f} deg')
            if lower == 'CONT' or lower == 'N/A':
                self.limit_lower_margin_labels[name].setText('--')
                self.limit_upper_margin_labels[name].setText('--')
                self.limit_leds[name].set_color(QColor("#2a3a4a"))
                continue
            lower_margin = actual_rad - lower
            upper_margin = upper - actual_rad
            lower_margin_deg = math.degrees(lower_margin)
            upper_margin_deg = math.degrees(upper_margin)
            self.limit_lower_margin_labels[name].setText(
                f'{lower_margin_deg:+.2f} deg')
            self.limit_upper_margin_labels[name].setText(
                f'{upper_margin_deg:+.2f} deg')
            lower_color = self._get_margin_color(lower_margin_deg)
            upper_color = self._get_margin_color(upper_margin_deg)
            self.limit_lower_margin_labels[name].setStyleSheet(
                f'color: {lower_color.name()};')
            self.limit_upper_margin_labels[name].setStyleSheet(
                f'color: {upper_color.name()};')
            min_margin = min(lower_margin_deg, upper_margin_deg)
            led_color = self._get_margin_color(min_margin)
            self.limit_leds[name].set_color(led_color)

    def _get_margin_color(self, margin_deg: float) -> QColor:
        if margin_deg < 1.0:
            return QColor(255, 0, 0)
        elif margin_deg < 5.0:
            return QColor(255, 165, 0)
        else:
            return QColor(0, 255, 0)

    def open_settings_dialog(self):
        dialog = SettingsDialog(
            self.error_threshold, self.control_freq_hz,
            self.retention_sec, self)
        if dialog.exec() == QDialog.Accepted:
            (self.error_threshold,
             self.control_freq_hz,
             self.retention_sec) = dialog.values()
            self._save_settings()
            self.limit_label.setText(
                f'Max |Error|: {math.degrees(self.error_threshold):.2f} deg | '
                f'Freq: {self.control_freq_hz:.1f} Hz | '
                f'Retention: {self.retention_sec:.0f}s'
            )
            self.status_label.setText('Settings updated.')

    @Slot(str)
    def on_status(self, text):
        if not self.is_replay_mode:
            if not text.startswith('TCP tracker ACTIVE'):
                pass

    def _shutdown_step_update(self, status_text):
        self._shutdown_step += 1
        pct = int(self._shutdown_step / max(1, self._shutdown_steps_total) * 100)
        self.shutdown_progress.setValue(min(pct, 100))
        self.shutdown_status.setText(status_text)
        QApplication.processEvents()

    @Slot(str)
    def _on_ros_stop_finished(self, error):
        self._shutdown_warning = error
        continuation = self._shutdown_continue
        self._shutdown_continue = None
        if continuation is not None:
            continuation()

    def _cleanup_all_buffers(self):
        self.history_buffer.clear()
        self._waypoint_rows.clear()
        self._last_wp_data = {
            'nearest_idx': -1,
            'distance': 0.0,
            'total_waypoints': 0,
            'progress': 0.0,
        }
        self._trajectory_timeline = None
        self._timeline_start_time = 0.0
        self._timeline_durations.clear()
        self._timeline_arrival.clear()
        self._timeline_group_start_wp = 0
        self._timeline_total_waypoints = 0
        self._controller_wp_idx = -1
        self._has_controller_wp = False
        self._active_wp_idx = -1
        self._blink_on = False
        self._has_live_data = False
        self.is_replay_mode = False
        self.is_recording = False

        self.wp_table.setRowCount(0)
        self.event_log.clear()
        self.nearest_wp_label.setText('Nearest WP: --')
        self.distance_label.setText('Distance: -- mm')
        self.source_label.setText('Source: --')
        self.progress_bar.setValue(0)
        self.replay_info_label.setText('Recorded: 0 frames (0.0s)')
        self.replay_slider.blockSignals(True)
        self.replay_slider.setRange(0, 0)
        self.replay_slider.setValue(0)
        self.replay_slider.setEnabled(False)
        self.replay_slider.blockSignals(False)
        self.replay_btn.setEnabled(False)

        for name in self.JOINT_NAMES:
            if name in self.position_labels:
                self.position_labels[name].setText('--')
            if name in self.reference_labels:
                self.reference_labels[name].setText('--')
            if name in self.error_labels:
                self.error_labels[name].setText('--')
            if name in self.error_bars:
                self.error_bars[name].setValue(0)
            if name in self.limit_actual_labels:
                self.limit_actual_labels[name].setText('--')
            if name in self.limit_lower_margin_labels:
                self.limit_lower_margin_labels[name].setText('--')
            if name in self.limit_upper_margin_labels:
                self.limit_upper_margin_labels[name].setText('--')
            if name in self.limit_leds:
                self.limit_leds[name].set_color(QColor("#2a3a4a"))
            if name in self.torque_labels:
                self.torque_labels[name].setText('0.0 Nm')
            if name in self.torque_bars:
                self.torque_bars[name].setValue(0)

        self.wp_table.viewport().update()
        QApplication.processEvents()

    def closeEvent(self, event):
        if self._shutdown_in_progress:
            event.accept()
            return

        self._shutdown_in_progress = True
        event.ignore()

        self.shutdown_overlay.setVisible(True)
        self.shutdown_overlay.raise_()
        self._position_overlay()
        self.shutdown_progress.setValue(0)
        self.shutdown_status.setText('Preparing to close...')
        self.shutdown_label.setText('Shutting down...')
        QApplication.processEvents()

        self.setEnabled(False)

        def step1_stop_timers():
            self._shutdown_step_update('Stopping UI timers...')
            self._blink_timer.stop()
            self._timeline_timer.stop()
            self._limit_poll_timer.stop()
            QTimer.singleShot(30, step2_stop_spin_thread)

        def step2_stop_spin_thread():
            self._shutdown_step_update('Stopping monitor spin thread...')
            self._shutdown_continue = step3_clear_buffers

            def _stop_thread():
                try:
                    self.ros_node.stop()
                except Exception as e:
                    self.ros_stop_finished.emit(str(e))
                else:
                    self.ros_stop_finished.emit('')

            threading.Thread(target=_stop_thread, daemon=True).start()

        def step3_clear_buffers():
            self._shutdown_step_update('Clearing buffers...')
            try:
                self._cleanup_all_buffers()
            except Exception as e:
                self.shutdown_status.setText(f'Cleanup warning: {e}')
            QTimer.singleShot(30, step4_finalize_ui)

        def step4_finalize_ui():
            self._shutdown_step_update('Finalizing UI...')
            try:
                self.event_log.clear()
                self.wp_table.setRowCount(0)
                self.wp_table.viewport().update()
            except Exception:
                pass
            QTimer.singleShot(30, step5_finish)

        def step5_finish():
            self._shutdown_step_update('Closing window...')
            if self._shutdown_warning:
                self.shutdown_status.setText(
                    f'Monitor shutdown warning: {self._shutdown_warning}')
            self.shutdown_label.setText('Closed.')
            QTimer.singleShot(120, self.close)

        QTimer.singleShot(30, step1_stop_timers)


def main():
    if not rclpy.ok():
        rclpy.init()

    app = QApplication(sys.argv)
    app.setOrganizationName('OpenArmX')
    app.setApplicationName('ArmMonitor')
    app.setStyleSheet(HUD_STYLE)
    window = MonitorWindow()
    window.show()
    exit_code = app.exec()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()