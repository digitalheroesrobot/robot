#!/usr/bin/env python3
"""Standalone operator HMI shell for the OpenArmX painting cell."""

import sys
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QListWidget, QLineEdit, QMainWindow, QMessageBox, QPushButton, QVBoxLayout,
    QWidget,
)


class Panel(QFrame):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(12, 10, 12, 10)
        self.layout.setSpacing(8)
        if title:
            heading = QLabel(title.upper())
            heading.setObjectName("PanelTitle")
            self.layout.addWidget(heading)


class ObjectSelectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SELECT OBJECT")
        self.setMinimumSize(520, 420)
        root = QVBoxLayout(self)
        title = QLabel("SELECT PRODUCT")
        title.setObjectName("DialogTitle")
        root.addWidget(title)
        self.products = QListWidget()
        self.products.setObjectName("ProductList")
        root.addWidget(self.products, 1)
        self.product_number = QLineEdit()
        self.product_number.setPlaceholderText("Enter product number (temporary)")
        root.addWidget(self.product_number)
        note = QLabel("Manual entry is temporary; product catalogue will be connected later.")
        note.setObjectName("Muted")
        root.addWidget(note)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("CANCEL")
        cancel.clicked.connect(self.reject)
        select = QPushButton("SELECT")
        select.clicked.connect(self.accept)
        actions.addWidget(cancel)
        actions.addWidget(select)
        root.addLayout(actions)


class OperatorHMI(QMainWindow):
    MENU = ("REAL", "SIMULATION", "ANALYSIS", "ADMIN", "GUIDE")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Painting Robot Control System")
        self.setMinimumSize(1280, 720)
        self.selected_product = ""
        self.active_page = "REAL"
        self.page_placeholder = None
        self._build_ui()
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._update_clock)
        self._clock.start(500)
        self._update_clock()

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QFrame()
        header.setObjectName("Header")
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(18, 8, 18, 8)
        brand = QLabel("PAINTING ROBOT CONTROL SYSTEM")
        brand.setObjectName("Brand")
        header_row.addWidget(brand)
        header_row.addStretch()
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("Clock")
        header_row.addWidget(self.clock_label)
        language = QLabel("EN (US)")
        language.setObjectName("Language")
        header_row.addWidget(language)
        self.object_button = QPushButton("OBJECT SELECT")
        self.object_button.setObjectName("ObjectSelect")
        self.object_button.clicked.connect(self._select_object)
        header_row.addWidget(self.object_button)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(8)
        menu_panel = QFrame()
        menu_panel.setObjectName("MenuPanel")
        menu_layout = QVBoxLayout(menu_panel)
        menu_layout.setContentsMargins(5, 10, 5, 10)
        menu_layout.setSpacing(8)
        self.menu_buttons = {}
        for name in self.MENU:
            button = QPushButton(name)
            button.setObjectName("MenuButton")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, page=name: self._select_page(page))
            menu_layout.addWidget(button)
            self.menu_buttons[name] = button
        menu_layout.addStretch()
        menu_panel.setFixedWidth(142)
        body.addWidget(menu_panel)

        self.content = QWidget()
        self.content_layout = QGridLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)
        body.addWidget(self.content, 1)
        root.addLayout(body, 1)

        self._build_real_page()
        self._select_page("REAL")

    def _build_real_page(self):
        self.content_layout.setColumnStretch(0, 4)
        self.content_layout.setColumnStretch(1, 4)
        self.content_layout.setColumnStretch(2, 2)
        self.content_layout.setRowStretch(0, 1)
        self.content_layout.setRowStretch(1, 0)

        self.camera_panel = Panel("REAL CAMERA")
        self.camera_view = self._placeholder("LIVE CAMERA VIEW\nNOT CONNECTED")
        self.camera_panel.layout.addWidget(self.camera_view, 1)
        self.content_layout.addWidget(self.camera_panel, 0, 0)

        self.trajectory_panel = Panel("REAL PAINTING TRAJECTORY")
        self.rviz_view = self._placeholder("RVIZ VIEW\nEMBEDDING SLOT")
        self.trajectory_panel.layout.addWidget(self.rviz_view, 1)
        self.content_layout.addWidget(self.trajectory_panel, 0, 1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        megapose = Panel("MEGAPOSE SCREEN")
        self.megapose_view = self._placeholder("MEGAPOSE CAMERA VIEW\nEMBEDDING SLOT")
        megapose.layout.addWidget(self.megapose_view, 1)
        right_layout.addWidget(megapose, 5)

        robot_panel = Panel("ROBOT STATUS")
        robot_row = QHBoxLayout()
        self.robot_lamps = []
        for number in (1, 2, 3):
            item = QVBoxLayout()
            lamp = QLabel()
            lamp.setObjectName("LampUnknown")
            lamp.setFixedSize(30, 30)
            lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            item.addWidget(lamp, alignment=Qt.AlignmentFlag.AlignHCenter)
            label = QLabel(f"ROBOT {number}")
            label.setObjectName("RobotLabel")
            item.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
            state = QLabel("N/C")
            state.setObjectName("Muted")
            item.addWidget(state, alignment=Qt.AlignmentFlag.AlignHCenter)
            robot_row.addLayout(item)
            self.robot_lamps.append(lamp)
        robot_panel.layout.addLayout(robot_row)
        right_layout.addWidget(robot_panel, 0)

        metrics = Panel("PRODUCTION DATA")
        self.metric_labels = {}
        for caption, key, value in (
            ("PAINTING TIME", "time", "--:--:--"),
            ("PAINTING SPEED", "paint_speed", "--- mm/s"),
            ("OBJECT SPEED", "object_speed", "--- mm/s"),
            ("PAINTED COUNT", "count", "---"),
        ):
            row = QHBoxLayout()
            name = QLabel(caption)
            name.setObjectName("MetricName")
            val = QLabel(value)
            val.setObjectName("MetricValue")
            row.addWidget(name)
            row.addStretch()
            row.addWidget(val)
            metrics.layout.addLayout(row)
            self.metric_labels[key] = val
        right_layout.addWidget(metrics, 0)
        self.content_layout.addWidget(right, 0, 2)

        controls = Panel("")
        control_row = QHBoxLayout()
        control_row.addStretch()
        for text, obj in (("START", "StartButton"), ("STOP", "StopButton"), ("RESET", "ResetButton")):
            button = QPushButton(text)
            button.setObjectName(obj)
            button.setMinimumSize(150, 62)
            button.setEnabled(False)
            button.setToolTip("Control function will be connected in a later stage.")
            control_row.addWidget(button)
        control_row.addStretch()
        controls.layout.addLayout(control_row)
        self.content_layout.addWidget(controls, 1, 0, 1, 2)
        self.content_layout.setRowMinimumHeight(1, 88)

    def _placeholder(self, text):
        label = QLabel(text)
        label.setObjectName("ViewPlaceholder")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        return label

    def _select_object(self):
        dialog = ObjectSelectDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected = dialog.products.currentItem()
            product_number = selected.text() if selected else dialog.product_number.text().strip()
            if product_number:
                self.selected_product = product_number
                self.object_button.setText(self.selected_product)

    def _select_page(self, page):
        if self.page_placeholder is not None:
            self.content_layout.removeWidget(self.page_placeholder)
            self.page_placeholder.deleteLater()
            self.page_placeholder = None
        self.active_page = page
        for name, button in self.menu_buttons.items():
            button.setChecked(name == page)
        if page == "REAL":
            self.camera_panel.show()
            self.trajectory_panel.show()
            self.content_layout.itemAtPosition(0, 2).widget().show()
            self.content_layout.itemAtPosition(1, 0).widget().show()
            return
        for index in range(self.content_layout.count()):
            item = self.content_layout.itemAt(index)
            if item.widget():
                item.widget().hide()
        self.page_placeholder = QLabel(f"{page}\n\nTHIS WORKSPACE WILL BE DESIGNED IN THE NEXT STAGE")
        self.page_placeholder.setObjectName("PagePlaceholder")
        self.page_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.content_layout.addWidget(self.page_placeholder, 0, 0, 2, 3)

    def _update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color: #E8F0F5; font-family: 'DejaVu Sans'; font-size: 14px; }
        #Root { background: #0B141D; }
        #Header, #Panel, #MenuPanel { background: #142431; border: 1px solid #294354; border-radius: 12px; }
        #Brand { font-size: 22px; font-weight: 800; letter-spacing: 1px; color: #F3F8FB; }
        #Clock { font-family: 'DejaVu Sans Mono'; font-size: 25px; font-weight: 700; color: #55D6F2; padding: 0 12px; }
        #Language { color: #9FB2C0; font-weight: 700; padding: 0 8px; }
        #ObjectSelect { background: #1D3D52; border: 1px solid #4B8BA8; border-radius: 9px; padding: 13px 18px; font-weight: 800; }
        #PanelTitle { color: #74CBE4; font-size: 13px; font-weight: 800; letter-spacing: 1.2px; }
        #MenuButton { min-height: 68px; background: #1A2D3B; border: 1px solid #304B5D; border-radius: 9px; font-size: 15px; font-weight: 800; }
        #MenuButton:checked { background: #17627A; border: 2px solid #58D6F2; color: white; }
        #ViewPlaceholder { background: #0D1923; border: 1px dashed #426173; border-radius: 8px; color: #7893A4; font-size: 17px; font-weight: 700; }
        #RobotLabel { font-size: 11px; font-weight: 800; }
        #LampUnknown { background: #65717B; border: 3px solid #9BA8B1; border-radius: 15px; }
        #MetricName { color: #A9BAC5; font-size: 12px; font-weight: 700; }
        #MetricValue { color: #F2F7FA; font-family: 'DejaVu Sans Mono'; font-size: 16px; font-weight: 800; }
        #StartButton { background: #167B55; border: 1px solid #39C88B; border-radius: 10px; font-size: 19px; font-weight: 900; }
        #StopButton { background: #853B40; border: 1px solid #D76A70; border-radius: 10px; font-size: 19px; font-weight: 900; }
        #ResetButton { background: #34495A; border: 1px solid #7892A4; border-radius: 10px; font-size: 19px; font-weight: 900; }
        #Muted { color: #8197A5; font-size: 11px; }
        #PagePlaceholder { background: #0D1923; border: 1px dashed #426173; border-radius: 10px; color: #91A7B5; font-size: 24px; font-weight: 800; }
        #DialogTitle { font-size: 22px; font-weight: 900; color: #66D1EB; }
        #ProductList { background: #0D1923; border: 1px solid #355064; border-radius: 8px; padding: 8px; }
        QPushButton { padding: 8px; }
        QPushButton:disabled { color: #82909A; }
    """)
    window = OperatorHMI()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
