"""Minimal GUI for isolated AUBO SDK state monitoring and CSV preview."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from .services.aubo_sdk_adapter import AuboSdkWorker, JOINT_NAMES, probe_sdk
from .services.csv_trajectory import load_trajectory
from .services.rviz_manager import RvizManager


class AuboTestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Test AUBO Station")
        self.resize(1180, 900)
        self.trajectory = None
        self.rviz = RvizManager()
        self.sdk_worker = None
        self._latest_state = None
        self._rclpy = None
        self._ros_node = None
        self._joint_state_publisher = None
        self._joint_state_message_type = None
        self._owns_ros_context = False

        root = QWidget(self)
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)

        title = QLabel("AUBO-i5 / CB-M(L) TEST STATION")
        title.setStyleSheet("font-size:22px;font-weight:700;padding:8px;")
        layout.addWidget(title)

        self.sdk_status = QLabel()
        self.sdk_status.setWordWrap(True)
        layout.addWidget(self.sdk_status)
        self._refresh_sdk_status()

        connection_group = QGridLayout()
        self.host_input = QLineEdit("127.0.0.1")
        self.port_input = QLineEdit("30004")
        self.robot_input = QLineEdit("rob1")
        self.username_input = QLineEdit("aubo")
        self.password_input = QLineEdit("123456")
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)

        connection_group.addWidget(QLabel("Controller IP"), 0, 0)
        connection_group.addWidget(self.host_input, 0, 1)
        connection_group.addWidget(QLabel("RPC Port"), 0, 2)
        connection_group.addWidget(self.port_input, 0, 3)
        connection_group.addWidget(QLabel("Robot name"), 1, 0)
        connection_group.addWidget(self.robot_input, 1, 1)
        connection_group.addWidget(QLabel("Username"), 1, 2)
        connection_group.addWidget(self.username_input, 1, 3)
        connection_group.addWidget(QLabel("Password"), 2, 0)
        connection_group.addWidget(self.password_input, 2, 1)

        self.sdk_connect_button = QPushButton("CONNECT AUBO SDK")
        self.sdk_connect_button.clicked.connect(self._toggle_sdk_connection)
        connection_group.addWidget(self.sdk_connect_button, 2, 3)
        layout.addLayout(connection_group)

        self.connection_status = QLabel("SDK disconnected.")
        self.connection_status.setWordWrap(True)
        layout.addWidget(self.connection_status)

        self.joint_table = QTableWidget(6, 3)
        self.joint_table.setHorizontalHeaderLabels([
            "Joint", "Position (rad)", "Velocity (rad/s)"
        ])
        self.joint_table.verticalHeader().setVisible(False)
        self.joint_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.joint_table.setMaximumHeight(220)
        for row, joint_name in enumerate(JOINT_NAMES):
            self.joint_table.setItem(row, 0, QTableWidgetItem(joint_name))
            self.joint_table.setItem(row, 1, QTableWidgetItem("—"))
            self.joint_table.setItem(row, 2, QTableWidgetItem("—"))
        self.joint_table.resizeColumnsToContents()
        layout.addWidget(self.joint_table)

        self.robot_state_status = QLabel(
            "Robot mode: — | Safety: — | Power: — | Steady: — | Collision: —"
        )
        self.robot_state_status.setWordWrap(True)
        layout.addWidget(self.robot_state_status)

        self.tcp_status = QLabel("TCP pose: —")
        self.tcp_status.setWordWrap(True)
        layout.addWidget(self.tcp_status)

        controls = QHBoxLayout()
        self.load_button = QPushButton("LOAD TCP TRAJECTORY CSV")
        self.load_button.clicked.connect(self._load_csv)
        controls.addWidget(self.load_button)

        self.rviz_button = QPushButton("START SDK-DRIVEN AUBO RVIZ2")
        self.rviz_button.setEnabled(self.rviz.is_description_available())
        self.rviz_button.setToolTip(
            "Starts robot_state_publisher and RViz without a fake joint-state "
            "publisher. The AUBO SDK bridge supplies /joint_states."
        )
        self.rviz_button.clicked.connect(self._toggle_rviz)
        controls.addWidget(self.rviz_button)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.file_status = QLabel(
            "No trajectory loaded. CSV loading is preview-only."
        )
        self.file_status.setWordWrap(True)
        layout.addWidget(self.file_status)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "t (s)", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id"
        ])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        warning = QLabel(
            "READ-ONLY TEST MODE: AUBO SDK state monitoring and RViz display "
            "are enabled. No power, brake, or motion command is implemented. "
            "CSV loading remains preview-only."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "color:#9B4A00;background:#FFF0D5;padding:10px;font-weight:600;"
        )
        layout.addWidget(warning)

        self._rviz_timer = QTimer(self)
        self._rviz_timer.setInterval(500)
        self._rviz_timer.timeout.connect(self._refresh_rviz_button)
        self._rviz_timer.start()

        self._publish_timer = QTimer(self)
        self._publish_timer.setInterval(50)
        self._publish_timer.timeout.connect(self._publish_joint_state)

    def _refresh_sdk_status(self):
        probe = probe_sdk()
        state = "DETECTED" if probe.available else "NOT INSTALLED"
        self.sdk_status.setText(f"AUBO Python SDK: {state}\n{probe.message}")

    def _ensure_ros_publisher(self):
        if self._joint_state_publisher is not None:
            return
        try:
            import rclpy
            from sensor_msgs.msg import JointState
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 Python modules are unavailable. Launch the station "
                "with the supplied run_test_aubo_station.sh script."
            ) from exc

        self._rclpy = rclpy
        self._joint_state_message_type = JointState
        if not rclpy.ok():
            rclpy.init(args=None)
            self._owns_ros_context = True
        self._ros_node = rclpy.create_node("test_aubo_station_sdk_bridge")
        self._joint_state_publisher = self._ros_node.create_publisher(
            JointState, "/joint_states", 10
        )

    def _toggle_sdk_connection(self):
        if self.sdk_worker is not None and self.sdk_worker.isRunning():
            self.sdk_connect_button.setEnabled(False)
            self.connection_status.setText("Disconnecting from controller...")
            self.sdk_worker.stop()
            return

        try:
            port = int(self.port_input.text().strip())
            if not 1 <= port <= 65535:
                raise ValueError("RPC port must be between 1 and 65535.")
            if not self.host_input.text().strip():
                raise ValueError("Controller IP/host is required.")
            if not self.username_input.text():
                raise ValueError("Username is required.")
            self._ensure_ros_publisher()
        except Exception as exc:
            QMessageBox.warning(self, "AUBO SDK", str(exc))
            return

        self.sdk_connect_button.setEnabled(False)
        self.connection_status.setText("Connecting to AUBO controller...")
        self.sdk_worker = AuboSdkWorker(
            host=self.host_input.text().strip(),
            port=port,
            username=self.username_input.text(),
            password=self.password_input.text(),
            robot_name=self.robot_input.text(),
            poll_interval_ms=100,
            parent=self,
        )
        self.sdk_worker.connection_changed.connect(
            self._on_sdk_connection_changed
        )
        self.sdk_worker.state_updated.connect(self._on_sdk_state)
        self.sdk_worker.error_occurred.connect(self._on_sdk_error)
        self.sdk_worker.finished.connect(self._on_sdk_worker_finished)
        self.sdk_worker.start()

    def _on_sdk_connection_changed(self, connected, message):
        self.connection_status.setText(message)
        if connected:
            self.sdk_connect_button.setText("DISCONNECT AUBO SDK")
            self.sdk_connect_button.setEnabled(True)
            self._publish_timer.start()
        else:
            self._publish_timer.stop()
            self._latest_state = None
            self.sdk_connect_button.setEnabled(False)

    def _on_sdk_worker_finished(self):
        self.sdk_worker = None
        self.sdk_connect_button.setText("CONNECT AUBO SDK")
        self.sdk_connect_button.setEnabled(True)

    def _on_sdk_error(self, message):
        self.connection_status.setText(f"SDK error: {message}")

    def _on_sdk_state(self, state):
        self._latest_state = state
        positions = state["joint_positions"]
        speeds = state["joint_speeds"]
        for index, position in enumerate(positions):
            self.joint_table.item(index, 1).setText(f"{position:.6f}")
            speed = speeds[index] if index < len(speeds) else 0.0
            self.joint_table.item(index, 2).setText(f"{speed:.6f}")

        self.robot_state_status.setText(
            f"Robot: {state['robot_name']} | "
            f"Mode: {state['robot_mode']} | "
            f"Safety: {state['safety_mode']} | "
            f"Power: {state['power_on']} | "
            f"Steady: {state['steady']} | "
            f"Collision: {state['collision']} | "
            f"Within safety limits: {state['within_safety_limits']}"
        )
        tcp = state["tcp_pose"]
        self.tcp_status.setText(
            "TCP pose [x, y, z, rx, ry, rz]: "
            + ", ".join(f"{value:.5f}" for value in tcp)
        )

    def _publish_joint_state(self):
        if (
            self._latest_state is None
            or self._joint_state_publisher is None
            or self._rclpy is None
            or not self._rclpy.ok()
        ):
            return

        message = self._joint_state_message_type()
        message.header.stamp = self._ros_node.get_clock().now().to_msg()
        message.name = list(JOINT_NAMES)
        message.position = list(self._latest_state["joint_positions"])
        message.velocity = list(self._latest_state["joint_speeds"])
        self._joint_state_publisher.publish(message)

    def _toggle_rviz(self):
        if self.rviz.is_running:
            self.rviz.stop()
            self._refresh_rviz_button()
            return
        ok, message = self.rviz.start()
        if not ok:
            QMessageBox.warning(self, "AUBO RViz2", message)
        self._refresh_rviz_button()

    def _refresh_rviz_button(self):
        if self.rviz.is_running:
            self.rviz_button.setText("STOP AUBO-i5 RVIZ2")
            self.rviz_button.setEnabled(True)
        else:
            available = self.rviz.is_description_available()
            self.rviz_button.setText(
                "START SDK-DRIVEN AUBO RVIZ2" if available
                else "AUBO URDF PACKAGE NOT FOUND"
            )
            self.rviz_button.setEnabled(available)

    def _load_csv(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select generated TCP trajectory",
            "",
            "CSV files (*.csv);;All files (*)",
        )
        if not filename:
            return

        try:
            trajectory = load_trajectory(filename)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid trajectory CSV", str(exc))
            return

        self.trajectory = trajectory
        self.table.setRowCount(len(trajectory.points))
        for row_index, point in enumerate(trajectory.points):
            values = (
                point.t, point.x, point.y, point.z,
                point.qx, point.qy, point.qz, point.qw, point.group_id,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_index, column, item)

        groups = len(set(point.group_id for point in trajectory.points))
        self.file_status.setText(
            f"Loaded: {trajectory.path}\n"
            f"Points: {len(trajectory.points)} | "
            f"Time span: {trajectory.duration:.6f} s | "
            f"Groups: {groups} | Preview only — no robot command was sent."
        )
        self.table.resizeColumnsToContents()

    def closeEvent(self, event):
        self._rviz_timer.stop()
        self._publish_timer.stop()
        worker = self.sdk_worker
        if worker is not None and worker.isRunning():
            worker.stop()
            worker.wait(4000)
        self.rviz.stop()

        if self._ros_node is not None:
            self._ros_node.destroy_node()
            self._ros_node = None
        if (
            self._owns_ros_context
            and self._rclpy is not None
            and self._rclpy.ok()
        ):
            self._rclpy.shutdown()
        super().closeEvent(event)
