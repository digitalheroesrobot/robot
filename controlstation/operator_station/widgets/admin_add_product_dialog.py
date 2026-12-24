"""Dialog for registering a product and optionally capturing its MegaPose pose."""

from pathlib import Path
import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QMessageBox, QWidget, QFrame,
)

from .product_select_dialog import STLPreview


class AdminAddProductDialog(QDialog):
    def __init__(self, megapose_widget=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ADD PRODUCT")
        self.setModal(True)
        self.resize(1100, 550)
        self.megapose_widget = megapose_widget
        self.pose_data = None
        self.path_value = None
        self._capture_pose_pending = False
        self._camera_host = None
        self._camera_original_height = (
            self.megapose_widget.height() if self.megapose_widget is not None else None
        )

        self.setObjectName("AdminAddProductDialog")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(8)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        left_panel = QVBoxLayout()
        left_panel.setSpacing(4)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Product name")
        self.name_edit.setMinimumHeight(40)
        self.name_edit.setMaximumWidth(350)
        name_label = QLabel("NAME")
        name_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        name_label.setContentsMargins(0, 4, 0, 0)
        form.addRow(name_label, self.name_edit)
        stl_row = QHBoxLayout()
        stl_row.setContentsMargins(0, 0, 0, 0)
        stl_row.setSpacing(8)
        self.stl_edit = QLineEdit()
        self.stl_edit.setReadOnly(True)
        self.stl_edit.setPlaceholderText("Select an STL file")
        self.stl_edit.setMinimumHeight(40)
        self.stl_edit.setMaximumWidth(255)
        browse = QPushButton("SELECT")
        browse.setFixedSize(94, 40)
        browse.clicked.connect(self._choose_stl)
        stl_row.addWidget(self.stl_edit, 1)
        stl_row.addWidget(browse)
        stl_label = QLabel("STL")
        stl_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        stl_label.setContentsMargins(0, 4, 0, 0)
        form.addRow(stl_label, stl_row)
        left_panel.addLayout(form)

        self.preview_frame = QFrame()
        self.preview_frame.setObjectName("AdminPreviewFrame")
        self.preview_frame.setFixedSize(369, 224)
        self.preview_frame.setStyleSheet(
            "QFrame#AdminPreviewFrame { background:#07121A; border:1px solid #31515E; }"
        )
        preview_layout = QVBoxLayout(self.preview_frame)
        preview_layout.setContentsMargins(2, 2, 2, 2)
        self.preview = STLPreview(interactive=False)
        self.preview.setMinimumSize(0, 0)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.preview.setStyleSheet("background:#07121A; border:0;")
        preview_layout.addWidget(self.preview)
        preview_row = QHBoxLayout()
        preview_row.setContentsMargins(54, 0, 0, 0)
        preview_row.setSpacing(0)
        preview_row.addWidget(self.preview_frame, 0, Qt.AlignmentFlag.AlignLeft)
        left_panel.addLayout(preview_row, 0)

        lower_form = QFormLayout()
        lower_form.setContentsMargins(0, 0, 0, 0)
        lower_form.setHorizontalSpacing(14)
        lower_form.setVerticalSpacing(8)
        lower_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lower_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("Select a path")
        self.path_edit.setMinimumHeight(40)
        self.path_edit.setMaximumWidth(255)
        path_button = QPushButton("SELECT")
        path_button.setFixedSize(94, 40)
        path_button.clicked.connect(self._choose_path)
        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(8)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(path_button)
        path_label = QLabel("PATH")
        path_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        path_label.setContentsMargins(0, 4, 0, 0)
        lower_form.addRow(path_label, path_row)

        self.pose_edit = QLineEdit()
        self.pose_edit.setReadOnly(True)
        self.pose_edit.setPlaceholderText("No reference pose")
        self.pose_edit.setMinimumHeight(40)
        self.pose_edit.setMaximumWidth(350)
        pose_label = QLabel("POSE")
        pose_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        pose_label.setContentsMargins(0, 4, 0, 0)
        lower_form.addRow(pose_label, self.pose_edit)
        left_panel.addLayout(lower_form)
        body.addLayout(left_panel, 0)

        right_panel = QVBoxLayout()
        right_panel.setSpacing(2)
        self.camera_frame = QFrame()
        self.camera_frame.setObjectName("AdminCameraFrame")
        self.camera_frame.setFixedSize(560, 420)
        self.camera_frame.setStyleSheet(
            'QFrame#AdminCameraFrame { background:#07121A; border:1px solid #31515E; }'
        )
        self.camera_layout = QVBoxLayout(self.camera_frame)
        self.camera_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_layout.setSpacing(0)
        if self.megapose_widget is not None:
            self._camera_host = self.megapose_widget.parentWidget()
            self._camera_layout = self._camera_host.layout() if self._camera_host is not None else None
            self.megapose_widget.setParent(self.camera_frame)
            self.megapose_widget.setProperty('admin_fill_camera', True)
            self.megapose_widget.setMinimumSize(558, 418)
            self.megapose_widget.setMaximumSize(558, 418)
            self.megapose_widget.setFixedSize(558, 418)
            self.megapose_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.camera_layout.addWidget(self.megapose_widget)
            self.megapose_widget.show()
            self.megapose_widget.pose_updated.connect(self._on_pose)
        else:
            unavailable = QLabel("MEGAPOSE CAMERA IS NOT AVAILABLE")
            unavailable.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.camera_layout.addWidget(unavailable)
        right_panel.addWidget(self.camera_frame, 0, Qt.AlignmentFlag.AlignHCenter)
        controls_host = QWidget()
        controls_host.setFixedWidth(560)
        controls = QHBoxLayout(controls_host)
        controls.setContentsMargins(0, 6, 0, 0)
        controls.setSpacing(8)
        self.select_button = QPushButton("SELECT")
        self.enter_button = QPushButton("ENTER")
        self.reset_button = QPushButton("RESET")
        for button in (self.select_button, self.enter_button, self.reset_button):
            button.setMinimumHeight(42)
        self.select_button.clicked.connect(self._begin_selection)
        self.enter_button.clicked.connect(self._confirm_selection)
        self.reset_button.clicked.connect(self._reset_selection)
        controls.addWidget(self.select_button)
        controls.addWidget(self.enter_button)
        controls.addWidget(self.reset_button)
        right_panel.addWidget(controls_host, 0, Qt.AlignmentFlag.AlignHCenter)
        body.addLayout(right_panel, 0)
        root.addLayout(body, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        footer.addStretch(1)
        cancel = QPushButton("CANCEL")
        ok = QPushButton("OK")
        cancel.setFixedSize(112, 40)
        ok.setFixedSize(88, 40)
        cancel.clicked.connect(self.reject)
        ok.clicked.connect(self.accept)
        footer.addWidget(cancel)
        footer.addWidget(ok)
        root.addLayout(footer)
        self.adjustSize()
        self.resize(self.sizeHint().width(), 550)

    def _choose_stl(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select STL", str(Path.home()), "STL files (*.stl *.STL)"
        )
        if filename:
            self.stl_edit.setText(filename)
            try:
                self.preview.set_path(filename)
            except Exception as exc:
                QMessageBox.warning(self, "STL PREVIEW", str(exc))

    def _choose_path(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select Path", str(Path.home()),
            "Path files (*.csv *.json);;All files (*)"
        )
        if filename:
            self.path_value = filename
            self.path_edit.setText(filename)
            self._load_pose_from_path(filename)

    def _load_pose_from_path(self, filename):
        pose = None
        try:
            path = Path(filename)
            if path.suffix.lower() == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    pose = data.get("pose", data)
                    for key in ("waypoints", "trajectory", "points"):
                        if isinstance(data.get(key), list) and data[key]:
                            pose = data[key][0]
                            break
                elif isinstance(data, list) and data:
                    pose = data[0]
            else:
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    row = next(csv.DictReader(stream), None)
                if row:
                    numeric = {}
                    for key, value in row.items():
                        if value is None or key is None:
                            continue
                        try:
                            numeric[key.strip()] = float(value)
                        except (TypeError, ValueError):
                            continue
                    if all(key in numeric for key in ("x", "y", "z")):
                        pose = {
                            "x": numeric["x"], "y": numeric["y"], "z": numeric["z"]
                        }
                        if all(key in numeric for key in ("qx", "qy", "qz", "qw")):
                            pose["quaternion"] = [
                                numeric["qx"], numeric["qy"], numeric["qz"], numeric["qw"]
                            ]
            if isinstance(pose, dict):
                self.pose_data = pose
                self._display_pose(pose)
        except (OSError, ValueError, TypeError, json.JSONDecodeError, StopIteration):
            self.pose_data = None
            self._display_pose(None)

    def _display_pose(self, pose):
        if not isinstance(pose, dict):
            self.pose_edit.clear()
            self.pose_edit.setPlaceholderText("No reference pose")
            return
        values = []
        for key in ("x", "y", "z"):
            if key in pose:
                try:
                    values.append(f"{key.upper()}={float(pose[key]):.4f}")
                except (TypeError, ValueError):
                    pass
        quaternion = pose.get("quaternion")
        if isinstance(quaternion, (list, tuple)) and len(quaternion) == 4:
            try:
                values.append("Q=" + ", ".join(f"{float(value):.3f}" for value in quaternion))
            except (TypeError, ValueError):
                pass
        self.pose_edit.setText("   ".join(values) if values else "Reference pose loaded")

    def _begin_selection(self):
        if self.megapose_widget is not None:
            self.megapose_widget.begin_selection()

    def _confirm_selection(self):
        if self.megapose_widget is not None:
            self._capture_pose_pending = bool(self.megapose_widget.confirm_selection())

    def _reset_selection(self):
        self.pose_data = None
        self._capture_pose_pending = False
        self._display_pose(None)
        if self.megapose_widget is not None:
            self.megapose_widget.reselect()

    def _on_pose(self, pose):
        if self._capture_pose_pending and isinstance(pose, dict):
            self.pose_data = dict(pose)
            self._capture_pose_pending = False
            self._display_pose(self.pose_data)

    def values(self):
        return {
            "name": self.name_edit.text().strip(),
            "stl_source": self.stl_edit.text().strip(),
            "path": self.path_value,
            "pose": self.pose_data,
        }

    def done(self, result):
        if self.megapose_widget is not None:
            try:
                self.megapose_widget.pose_updated.disconnect(self._on_pose)
            except (RuntimeError, TypeError):
                pass
            if self._camera_layout is not None:
                self._camera_layout.insertWidget(0, self.megapose_widget, 1)
            else:
                self.megapose_widget.setParent(self._camera_host)
            self.megapose_widget.setProperty('admin_fill_camera', False)
            if self._camera_original_height:
                self.megapose_widget.setFixedHeight(self._camera_original_height)
        super().done(result)
