#!/usr/bin/env python3
"""Standalone operator HMI shell for the OpenArmX painting cell."""

import sys
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QListWidget, QLineEdit, QMainWindow, QPushButton, QToolButton, QStyle, QVBoxLayout, QWidget,
)


class ObjectSelectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SELECT OBJECT")
        self.setMinimumSize(560, 440)
        root = QVBoxLayout(self)
        title = QLabel("SELECT PRODUCT")
        title.setObjectName("DialogTitle")
        root.addWidget(title)
        self.products = QListWidget()
        root.addWidget(self.products, 1)
        self.product_number = QLineEdit()
        self.product_number.setPlaceholderText("Enter product number")
        root.addWidget(self.product_number)
        note = QLabel("Product catalogue will be connected in the next stage.")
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


class ViewPane(QFrame):
    def __init__(self, title, placeholder, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewPane")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 5, 8, 5)
        name = QLabel(title)
        name.setObjectName("ViewTitle")
        bar.addWidget(name)
        bar.addStretch()
        self.expand_button = QPushButton("EXPAND")
        self.expand_button.setObjectName("ExpandButton")
        self.expand_button.setFixedSize(100, 34)
        bar.addWidget(self.expand_button)
        layout.addLayout(bar)
        self.view = QLabel(placeholder)
        self.view.setObjectName("ViewPlaceholder")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.view, 1)


class OperatorHMI(QMainWindow):
    MENU = (("REAL", "📷"), ("SIMULATION", "🎮"), ("ANALYSIS", "📊"),
            ("ADMIN", "🛠️"), ("GUIDE", "📘"))

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Painting Robot Control System")
        self.setMinimumSize(1280, 720)
        self.selected_product = ""
        self.active_page = "REAL"
        self.expanded_view = None
        self._build_ui()
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._update_clock)
        self._clock.start(500)
        self._update_clock()

    def _build_ui(self):
        root_widget = QWidget()
        root_widget.setObjectName("Root")
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(10, 2, 10, 9)
        brand = QLabel("PAINTING ROBOT CONTROL SYSTEM")
        brand.setObjectName("Brand")
        header.addWidget(brand)
        header.addStretch()
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("Clock")
        header.addWidget(self.clock_label)
        language = QLabel("EN (US)")
        language.setObjectName("Language")
        header.addWidget(language)
        self.object_button = QPushButton("OBJECT SELECT")
        self.object_button.setObjectName("ObjectSelect")
        self.object_button.clicked.connect(self._select_object)
        header.addWidget(self.object_button)
        root.addLayout(header)
        root.addWidget(self._line())

        body = QHBoxLayout()
        body.setSpacing(0)
        self.menu_widget = QWidget()
        self.menu_widget.setObjectName("Menu")
        self.menu_widget.setFixedWidth(126)
        menu_layout = QVBoxLayout(self.menu_widget)
        menu_layout.setContentsMargins(0, 10, 8, 8)
        menu_layout.setSpacing(7)
        self.menu_buttons = {}
        for name, glyph in self.MENU:
            button = QToolButton()
            button.setObjectName("MenuButton")
            button.setText(name)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(54, 54))
            icon_names = {
                "REAL": QStyle.StandardPixmap.SP_ComputerIcon,
                "SIMULATION": QStyle.StandardPixmap.SP_MediaPlay,
                "ANALYSIS": QStyle.StandardPixmap.SP_FileDialogDetailedView,
                "ADMIN": QStyle.StandardPixmap.SP_ComputerIcon,
                "GUIDE": QStyle.StandardPixmap.SP_DialogHelpButton,
            }
            button.setIcon(self.style().standardIcon(icon_names[name]))
            button.setCheckable(True)
            button.setMinimumHeight(104)
            button.clicked.connect(lambda checked=False, page=name: self._select_page(page))
            menu_layout.addWidget(button)
            self.menu_buttons[name] = button
        menu_layout.addStretch()
        body.addWidget(self.menu_widget)
        body.addWidget(self._vline())

        self.page_host = QWidget()
        self.page_host.setObjectName("PageHost")
        self.page_layout = QVBoxLayout(self.page_host)
        self.page_layout.setContentsMargins(0, 0, 0, 0)
        self.page_layout.setSpacing(0)
        body.addWidget(self.page_host, 1)
        root.addLayout(body, 1)

        self._build_real_page()
        self._select_page("REAL")

    def _build_real_page(self):
        self.work_area = QWidget()
        work = QHBoxLayout(self.work_area)
        work.setContentsMargins(0, 0, 0, 0)
        work.setSpacing(0)

        self.camera_pane = ViewPane("REAL CAMERA", "LIVE CAMERA FEED")
        self.trajectory_pane = ViewPane("REAL PAINTING TRAJECTORY", "RVIZ EMBEDDING AREA")
        self.camera_pane.expand_button.clicked.connect(lambda: self._toggle_expand("camera"))
        self.trajectory_pane.expand_button.clicked.connect(lambda: self._toggle_expand("trajectory"))
        work.addWidget(self.camera_pane, 1)
        work.addWidget(self._vline())
        work.addWidget(self.trajectory_pane, 1)

        self.center_column = QWidget()
        center_layout = QVBoxLayout(self.center_column)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.work_area, 1)
        center_layout.addWidget(self._line())
        controls = QHBoxLayout()
        controls.setContentsMargins(22, 10, 22, 10)
        controls.setSpacing(20)
        controls.addStretch()
        self.control_buttons = []
        for label, name in (("START", "StartButton"), ("STOP", "StopButton"), ("RESET", "ResetButton")):
            button = QPushButton(label)
            button.setObjectName(name)
            button.setMinimumSize(230, 68)
            button.setEnabled(False)
            button.setToolTip("Control function will be connected in a later stage.")
            controls.addWidget(button)
            self.control_buttons.append(button)
        controls.addStretch()
        center_layout.addLayout(controls)

        self.right_rail = QWidget()
        self.right_rail.setObjectName("RightRail")
        self.right_rail.setFixedWidth(340)
        rail = QVBoxLayout(self.right_rail)
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(0)

        self.megapose_frame = QFrame()
        self.megapose_frame.setObjectName("RightSection")
        mp = QVBoxLayout(self.megapose_frame)
        mp.setContentsMargins(0, 0, 0, 0)
        mp.setSpacing(0)
        self.megapose_view = QLabel("MEGAPOSE SCREEN\nCAMERA VIEW")
        self.megapose_view.setObjectName("MegaPoseView")
        self.megapose_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.megapose_view.setFixedHeight(255)
        mp.addWidget(self.megapose_view, 0)
        rail.addWidget(self.megapose_frame, 3)

        self.robot_frame = QFrame()
        self.robot_frame.setObjectName("RightSection")
        robot_layout = QVBoxLayout(self.robot_frame)
        robot_layout.setContentsMargins(10, 8, 10, 10)
        robot_title = QLabel("ROBOT STATUS")
        robot_title.setObjectName("SectionHeader")
        robot_layout.addWidget(robot_title)
        lamp_row = QHBoxLayout()
        lamp_row.setSpacing(4)
        self.robot_lamps = []
        self.robot_states = []
        for number in (1, 2, 3):
            unit = QVBoxLayout()
            unit.setSpacing(5)
            lamp = QLabel()
            lamp.setObjectName("LampUnknown")
            lamp.setFixedSize(48, 48)
            lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label = QLabel(f"ROBOT {number}")
            label.setObjectName("RobotLabel")
            state = QLabel("NOT CONNECTED")
            state.setObjectName("RobotState")
            state.setAlignment(Qt.AlignmentFlag.AlignCenter)
            unit.addWidget(lamp, alignment=Qt.AlignmentFlag.AlignHCenter)
            unit.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
            unit.addWidget(state, alignment=Qt.AlignmentFlag.AlignHCenter)
            lamp_row.addLayout(unit, 1)
            self.robot_lamps.append(lamp)
            self.robot_states.append(state)
        robot_layout.addLayout(lamp_row)
        rail.addWidget(self.robot_frame, 0)

        self.data_frame = QFrame()
        self.data_frame.setObjectName("RightSection")
        data_layout = QVBoxLayout(self.data_frame)
        data_layout.setContentsMargins(10, 8, 10, 10)
        data_title = QLabel("PRODUCTION DATA")
        data_title.setObjectName("SectionHeader")
        data_layout.addWidget(data_title)
        grid = QGridLayout()
        grid.setContentsMargins(0, 5, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.metric_labels = {}
        metrics = (
            ("PAINTING TIME", "time", "--:--:--"),
            ("PAINTING SPEED", "paint_speed", "--- mm/s"),
            ("OBJECT SPEED", "object_speed", "--- mm/s"),
            ("PAINTED COUNT", "count", "---"),
        )
        for index, (caption, key, value) in enumerate(metrics):
            tile = QFrame()
            tile.setObjectName("MetricTile")
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(8, 9, 8, 9)
            tile_layout.setSpacing(5)
            name = QLabel(caption)
            name.setObjectName("MetricName")
            val = QLabel(value)
            val.setObjectName("MetricValue")
            tile_layout.addWidget(name)
            tile_layout.addWidget(val)
            grid.addWidget(tile, index // 2, index % 2)
            self.metric_labels[key] = val
        data_layout.addLayout(grid, 1)
        rail.addWidget(self.data_frame, 1)

        self.workspace_row = QWidget()
        workspace_layout = QHBoxLayout(self.workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.center_column, 1)
        workspace_layout.addWidget(self._vline())
        workspace_layout.addWidget(self.right_rail)
        self.page_layout.addWidget(self.workspace_row, 1)

        self.bottom_line = self._line()
        self.page_layout.addWidget(self.bottom_line)

    def _line(self):
        line = QFrame()
        line.setObjectName("Boundary")
        line.setFixedHeight(2)
        return line

    def _vline(self):
        line = QFrame()
        line.setObjectName("Boundary")
        line.setFixedWidth(2)
        return line

    def _toggle_expand(self, view_name):
        if self.expanded_view == view_name:
            self.expanded_view = None
        else:
            self.expanded_view = view_name
        if self.expanded_view == "camera":
            self.trajectory_pane.hide()
            self.camera_pane.expand_button.setText("RESTORE BOTH")
        elif self.expanded_view == "trajectory":
            self.camera_pane.hide()
            self.trajectory_pane.expand_button.setText("RESTORE BOTH")
        else:
            self.camera_pane.show()
            self.trajectory_pane.show()
            self.camera_pane.expand_button.setText("EXPAND")
            self.trajectory_pane.expand_button.setText("EXPAND")

    def _select_object(self):
        dialog = ObjectSelectDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected = dialog.products.currentItem()
            number = selected.text() if selected else dialog.product_number.text().strip()
            if number:
                self.selected_product = number
                self.object_button.setText(number)

    def _select_page(self, page):
        self.active_page = page
        for name, button in self.menu_buttons.items():
            button.setChecked(name == page)
        if page == "REAL":
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.workspace_row.show()
            self.bottom_line.show()
            for button in self.control_buttons:
                button.show()
            return
        self.workspace_row.hide()
        self.bottom_line.hide()
        for button in self.control_buttons:
            button.hide()
        if not hasattr(self, "other_page"):
            self.other_page = QLabel()
            self.other_page.setObjectName("OtherPage")
            self.other_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.page_layout.insertWidget(0, self.other_page, 1)
        self.other_page.setText(f"{page}\n\nWORKSPACE TO BE DESIGNED")
        self.other_page.show()

    def _update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color:#D8E2EA; font-family:'DejaVu Sans'; font-size:14px; }
        #Root { background:#0B1118; }
        #Brand { color:#E6F1F7; font-size:22px; font-weight:700; letter-spacing:1px; }
        #Clock { color:#42C7F5; font-family:monospace; font-size:28px; font-weight:700; padding:0 12px; }
        #Language { color:#AAB4BE; font-weight:700; padding:0 10px; }
        #ObjectSelect { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:4px; padding:13px 22px; font-size:15px; font-weight:700; min-width:165px; }
        #Menu { background:#0B1118; }
        #MenuButton { color:#D2E0E8; background:transparent; border:0; border-bottom:1px solid #263B48; border-radius:0; font-size:12px; font-weight:800; padding:5px 1px; }
        #MenuButton:checked { color:#55E6D2; background:#10202A; border:0; border-left:4px solid #36D9D0; }
        #PageHost { background:#0B1118; }
        #Boundary { background:#24404C; border:0; }
        #ViewPane { background:#050A10; border:1px solid #00AFC8; }
        #ViewTitle { color:#55E6D2; background:#0B1C26; font-size:13px; font-weight:700; letter-spacing:1px; }
        #ExpandButton { color:#55E6D2; background:#0B1C26; border:1px solid #286071; border-radius:3px; font-size:11px; font-weight:700; }
        #ViewPlaceholder { color:#526C7A; background:#050A10; font-size:20px; font-weight:700; }
        #RightRail { background:#0B1118; border:0; }
        #RightSection { background:#07121A; border:1px solid #24404C; }
        #SectionHeader { color:#55E6D2; background:#0B1C26; border-bottom:1px solid #24404C; font-size:13px; font-weight:700; letter-spacing:1px; }
        #MegaPoseView { color:#8199A5; background:#050A10; border:1px solid #24404C; font-size:14px; font-weight:700; }
        #LampUnknown { background:#65717B; border:3px solid #A3ADB5; border-radius:24px; }
        #RobotLabel { color:#E5F7FA; font-size:12px; font-weight:700; }
        #RobotState { color:#8199A5; font-size:9px; font-weight:600; }
        #MetricTile { background:#0B1C26; border:1px solid #1D3945; border-left:2px solid #36D9D0; border-radius:3px; }
        #MetricName { color:#8199A5; font-size:10px; font-weight:700; letter-spacing:0.5px; }
        #MetricValue { color:#55E6D2; font-family:monospace; font-size:21px; font-weight:700; }
        #StartButton { color:#55E6D2; background:#10202A; border:2px solid #36D9D0; border-radius:4px; font-size:21px; font-weight:700; }
        #StopButton { color:#F07A82; background:#24151A; border:2px solid #A84450; border-radius:4px; font-size:21px; font-weight:700; }
        #ResetButton { color:#42C7F5; background:#101B26; border:2px solid #286071; border-radius:4px; font-size:21px; font-weight:700; }
        #OtherPage { color:#55E6D2; background:#0B1118; font-size:26px; font-weight:700; }
        #DialogTitle { color:#55E6D2; font-size:24px; font-weight:700; }
        #Muted { color:#8199A5; }
        QLineEdit, QListWidget { color:#E5F7FA; background:#0B1C26; border:1px solid #24404C; padding:10px; font-size:17px; }
        QPushButton:disabled { color:#77818B; background:#171D23; border:1px solid #39434D; }
    """)
    window = OperatorHMI()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
