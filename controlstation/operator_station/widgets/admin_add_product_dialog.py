"""Dialog for registering a product and optionally capturing its MegaPose pose."""

from pathlib import Path
import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QMessageBox, QWidget,
)

from .product_select_dialog import STLPreview


class AdminAddProductDialog(QDialog):
    def __init__(self, megapose_widget=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ADD PRODUCT")
        self.setModal(True)
        self.resize(1120, 680)
        self.megapose_widget = megapose_widget
        self.pose_data = None
        self.path_value = None
        self._capture_pose_pending = False
        self._camera_host = None
        self._camera_original_height = (
            self.megapose_widget.height() if self.megapose_widget is not None else None
        )

        self.setObjectName("AdminAddProductDialog")
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)
        body = QHBoxLayout()
        body.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(10)
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(12)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Product name")
        form.addRow("NAME", self.name_edit)

        stl_row = QHBoxLayout()
        self.stl_edit = QLineEdit()
        self.stl_edit.setReadOnly(True)
        self.stl_edit.setPlaceholderText("Select an STL file")
        browse = QPushButton("SELECT")
        browse.clicked.connect(self._choose_stl)
        stl_row.addWidget(self.stl_edit, 1)
        stl_row.addWidget(browse)
        form.addRow("STL", stl_row)
        left.addLayout(form)

        self.model_show_button = QPushButton("3D MODEL SHOW")
        model_row = QHBoxLayout()
        model_row.setContentsMargins(10, 0, 0, 0)
        model_row.addWidget(self.model_show_button if hasattr(self, "model_show_button") else QPushButton())
        model_row.addStretch(1)
        self.model_show_button = model_row.itemAt(0).widget()
        self.model_show_button.setText("3D MODEL SHOW")
        self.model_show_button.setMinimumHeight(42)
        self.model_show_button.setFixedWidth(180)
        self.model_show_button.clicked.connect(self._show_model)
        left.addLayout(model_row)
        self.preview = STLPreview(interactive=False)
        self.preview.setMinimumSize(300, 250)
        self.preview.hide()
        left.addWidget(self.preview, 1)

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("Optional — select a path")
        path_button = QPushButton("SELECT")
        path_button.clicked.connect(self._choose_path)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(path_button)
        left.addWidget(QLabel("PATH (OPTIONAL)"))
        left.addLayout(path_row)
        left.addWidget(QLabel("POSE (AUTOMATIC)"))
        self.pose_edit = QLineEdit()
        self.pose_edit.setReadOnly(True)
        self.pose_edit.setPlaceholderText("No reference pose")
        left.addWidget(self.pose_edit)

        body.addLayout(left, 4)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)
        self.camera_host = QWidget()
        self.camera_layout = QVBoxLayout(self.camera_host)
        self.camera_layout.setContentsMargins(0, 0, 0, 0)
        if self.megapose_widget is not None:
            self._camera_host = self.megapose_widget.parentWidget()
            self._camera_layout = (
                self._camera_host.layout() if self._camera_host is not None else None
            )
            self.megapose_widget.setParent(self.camera_host)
            self.megapose_widget.setMinimumHeight(0)
            self.megapose_widget.setMaximumHeight(248)
            self.megapose_widget.setFixedHeight(248)
            self.megapose_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.camera_layout.addWidget(self.megapose_widget, 0)
            self.megapose_widget.show()
            self.megapose_widget.pose_updated.connect(self._on_pose)
        else:
            unavailable = QLabel("MEGAPOSE CAMERA IS NOT AVAILABLE")
            unavailable.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.camera_layout.addWidget(unavailable)
        right.addWidget(self.camera_host, 0)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 4, 0, 0)
        controls.setSpacing(10)
        self.select_button = QPushButton("SELECT")
        self.enter_button = QPushButton("ENTER")
        self.reset_button = QPushButton("RESET")
        self.select_button.clicked.connect(self._begin_selection)
        self.enter_button.clicked.connect(self._confirm_selection)
        self.reset_button.clicked.connect(self._reset_selection)
        controls.addWidget(self.select_button)
        controls.addWidget(self.enter_button)
        controls.addWidget(self.reset_button)
        right.addLayout(controls)
        body.addLayout(right, 6)
        root.addLayout(body, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("CANCEL")
        ok = QPushButton("OK")
        cancel.clicked.connect(self.reject)
        ok.clicked.connect(self.accept)
        footer.addWidget(cancel)
        footer.addWidget(ok)
        root.addLayout(footer)

    def _show_model(self):
        if not self.stl_edit.text():
            QMessageBox.information(self, "3D MODEL", "Select an STL file first.")
            return
        self.model_show_button.hide()
        self.preview.show()

    def _choose_stl(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select STL", str(Path.home()), "STL files (*.stl *.STL)"
        )
        if filename:
            self.stl_edit.setText(filename)
            try:
                self.preview.set_path(filename)
                self.model_show_button.setText("3D MODEL SHOW")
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
            if self._camera_original_height:
                self.megapose_widget.setFixedHeight(self._camera_original_height)
        super().done(result)
