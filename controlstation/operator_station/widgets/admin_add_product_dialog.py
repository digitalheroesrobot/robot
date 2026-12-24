"""Dialog for registering a product and optionally capturing its MegaPose pose."""

from pathlib import Path

from PySide6.QtCore import Qt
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
        self._camera_host = None
        self._camera_original_height = (
            self.megapose_widget.height() if self.megapose_widget is not None else None
        )

        root = QVBoxLayout(self)
        body = QHBoxLayout()
        left = QVBoxLayout()
        form = QFormLayout()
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
        self.model_show_button.setMinimumHeight(92)
        self.model_show_button.clicked.connect(self._show_model)
        left.addWidget(self.model_show_button)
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

        body.addLayout(left, 4)
        right = QVBoxLayout()
        self.camera_host = QWidget()
        self.camera_layout = QVBoxLayout(self.camera_host)
        self.camera_layout.setContentsMargins(0, 0, 0, 0)
        if self.megapose_widget is not None:
            self._camera_host = self.megapose_widget.parentWidget()
            self._camera_layout = (
                self._camera_host.layout() if self._camera_host is not None else None
            )
            self.megapose_widget.setParent(self.camera_host)
            self.megapose_widget.setMinimumHeight(360)
            self.megapose_widget.setMaximumHeight(16777215)
            self.camera_layout.addWidget(self.megapose_widget)
            self.megapose_widget.show()
            self.megapose_widget.pose_updated.connect(self._on_pose)
        else:
            unavailable = QLabel("MEGAPOSE CAMERA IS NOT AVAILABLE")
            unavailable.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.camera_layout.addWidget(unavailable)
        right.addWidget(self.camera_host, 1)

        controls = QHBoxLayout()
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

    def _begin_selection(self):
        if self.megapose_widget is not None:
            self.megapose_widget.begin_selection()

    def _confirm_selection(self):
        if self.megapose_widget is not None:
            self.megapose_widget.confirm_selection()

    def _reset_selection(self):
        self.pose_data = None
        if self.megapose_widget is not None:
            self.megapose_widget.reselect()

    def _on_pose(self, pose):
        if isinstance(pose, dict):
            self.pose_data = dict(pose)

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
