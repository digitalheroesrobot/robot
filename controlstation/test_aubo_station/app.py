"""Minimal GUI for isolated AUBO SDK and CSV trajectory experiments."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .services.aubo_sdk_adapter import probe_sdk
from .services.csv_trajectory import load_trajectory
from .services.rviz_manager import RvizManager


class AuboTestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Test AUBO Station")
        self.resize(1180, 760)
        self.trajectory = None
        self.rviz = RvizManager()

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

        controls = QHBoxLayout()
        self.load_button = QPushButton("LOAD TCP TRAJECTORY CSV")
        self.load_button.clicked.connect(self._load_csv)
        controls.addWidget(self.load_button)

        self.rviz_button = QPushButton("START AUBO-i5 RVIZ2")
        self.rviz_button.setEnabled(self.rviz.is_description_available())
        self.rviz_button.setToolTip(
            "Uses the official aubo_description viewer in a separate RViz2 window."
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
            "SAFE TEST MODE: CSV preview and RViz visualization only. "
            "No controller connection or robot motion command is enabled."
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

    def _refresh_sdk_status(self):
        probe = probe_sdk()
        state = "DETECTED" if probe.available else "NOT INSTALLED"
        self.sdk_status.setText(
            f"AUBO Python SDK: {state}\n{probe.message}"
        )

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
                "START AUBO-i5 RVIZ2" if available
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
        self.rviz.stop()
        super().closeEvent(event)
