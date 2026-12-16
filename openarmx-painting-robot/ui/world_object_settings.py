from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout,
)


class WorldObjectSettingsDialog(QDialog):
    """Edit an auxiliary STL object's absolute World-frame pose."""

    def __init__(self, position=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), parent=None):
        super().__init__(parent)
        self.setWindowTitle("ROBOT SETTING — STL WORLD POSE")
        self.setMinimumWidth(430)
        self.position_fields = []
        self.rpy_fields = []
        root = QVBoxLayout(self)
        title = QLabel("STL OBJECT WORLD POSITION AND ORIENTATION")
        title.setStyleSheet("font-size: 13pt; font-weight: bold; color: #00E5FF;")
        root.addWidget(title)
        note = QLabel(
            "Enter the STL origin position in the same coordinate units as the STL vertices. "
            "Roll, Pitch and Yaw are absolute World-frame angles (R = Rz · Ry · Rx). "
            "The STL source geometry is not scaled, recentered, or modified."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #9FB3C1;")
        root.addWidget(note)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.pose_form = form
        self.world_x_label = None
        for label, value in zip(("World X", "World Y", "World Z"), position):
            field = QDoubleSpinBox()
            field.setRange(-100000000.0, 100000000.0)
            field.setDecimals(4)
            field.setSingleStep(0.01 if label == "World X" else 1.0)
            field.setValue(float(value))
            self.position_fields.append(field)
            if label == "World X":
                self.world_x_label = QLabel(label)
                form.addRow(self.world_x_label, field)
            else:
                form.addRow(label, field)
        for label, value in zip(("Roll", "Pitch", "Yaw"), rpy):
            field = QDoubleSpinBox()
            field.setRange(-36000.0, 36000.0)
            field.setDecimals(3)
            field.setSingleStep(1.0)
            field.setSuffix(" °")
            field.setValue(float(value))
            self.rpy_fields.append(field)
            form.addRow(label, field)
        root.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("CANCEL")
        cancel.setDefault(False)
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        save = QPushButton("APPLY")
        save.setDefault(False)
        save.setAutoDefault(False)
        save.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        root.addLayout(buttons)

    def get_pose(self):
        return (
            tuple(float(field.value()) for field in self.position_fields),
            tuple(float(field.value()) for field in self.rpy_fields),
        )
