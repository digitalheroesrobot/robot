#!/usr/bin/env python3
"""Standalone operator HMI shell for the OpenArmX painting cell."""

import sys
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QListWidget, QLineEdit,
    QMainWindow, QPushButton, QVBoxLayout, QWidget, QStackedWidget,
)


class ObjectSelectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SELECT OBJECT")
        self.setMinimumSize(560, 440)
        self.setStyleSheet("""
            QDialog { background: #101D28; color: #EAF2F7; }
            QLabel { color: #DCE8EF; }
            QLineEdit, QListWidget { background: #172B3A; border: 1px solid #426174;
                padding: 12px; color: white; font-size: 18px; }
            QPushButton { min-width: 130px; min-height: 52px; background: #1C6079;
                border: 0; color: white; font-size: 16px; font-weight: bold; }
        """)
        root = QVBoxLayout(self)
        title = QLabel("SELECT PRODUCT")
        title.setStyleSheet("font-size: 24px; font-weight: 800; color: #61D4F2;")
        root.addWidget(title)
        self.products = QListWidget()
        root.addWidget(self.products, 1)
        self.product_number = QLineEdit()
        self.product_number.setPlaceholderText("Enter product number")
        root.addWidget(self.product_number)
        note = QLabel("Product catalogue will be connected in the next stage.")
        note.setStyleSheet("color: #8299A8;")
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
    MENU = (
        ("REAL", "◉"),
        ("SIMULATION", "▣"),
        ("ANALYSIS", "▥"),
        ("ADMIN", "⚙"),
        ("GUIDE", "?"),
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Painting Robot Control System")
        self.setMinimumSize(1280, 720)
        self.selected_product = ""
        self.active_page = "REAL"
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
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(12, 4, 12, 12)
        brand = QLabel("PAINTING ROBOT CONTROL SYSTEM")
        brand.setObjectName("Brand")
        header.addWidget(brand)
        header.addStretch(1)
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

        separator = QWidget()
        separator.setFixedHeight(2)
        separator.setStyleSheet("background:#365064;")
        root.addWidget(separator)

        body = QHBoxLayout()
        body.setSpacing(0)
        self.menu_widget = QWidget()
        self.menu_widget.setObjectName("Menu")
        self.menu_widget.setFixedWidth(132)
        menu_layout = QVBoxLayout(self.menu_widget)
        menu_layout.setContentsMargins(0, 18, 12, 12)
        menu_layout.setSpacing(8)
        self.menu_buttons = {}
        for name, glyph in self.MENU:
            button = QPushButton(f"{glyph}\n{name}")
            button.setObjectName("MenuButton")
            button.setCheckable(True)
            button.setMinimumHeight(104)
            button.clicked.connect(lambda checked=False, page=name: self._select_page(page))
            menu_layout.addWidget(button)
            self.menu_buttons[name] = button
        menu_layout.addStretch(1)
        body.addWidget(self.menu_widget)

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
        top = QHBoxLayout()
        top.setSpacing(0)

        # One shared viewing surface; switch between camera and trajectory.
        self.main_view_area = QWidget()
        self.main_view_area.setObjectName("MainViewArea")
        view_layout = QVBoxLayout(self.main_view_area)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.setSpacing(0)

        view_switch = QHBoxLayout()
        view_switch.setContentsMargins(12, 8, 12, 0)
        view_switch.addStretch(1)
        self.camera_tab = QPushButton("REAL CAMERA")
        self.trajectory_tab = QPushButton("REAL PAINTING TRAJECTORY")
        for tab in (self.camera_tab, self.trajectory_tab):
            tab.setObjectName("ViewTab")
            tab.setCheckable(True)
            tab.setMinimumHeight(44)
        self.camera_tab.clicked.connect(lambda: self._show_main_view(0))
        self.trajectory_tab.clicked.connect(lambda: self._show_main_view(1))
        view_switch.addWidget(self.camera_tab)
        view_switch.addWidget(self.trajectory_tab)
        view_layout.addLayout(view_switch)

        self.main_views = QStackedWidget()
        self.main_views.setObjectName("MainViews")
        self.camera_view = self._placeholder("LIVE CAMERA FEED")
        self.rviz_view = self._placeholder("RVIZ EMBEDDING AREA")
        self.main_views.addWidget(self.camera_view)
        self.main_views.addWidget(self.rviz_view)
        view_layout.addWidget(self.main_views, 1)
        top.addWidget(self.main_view_area, 1)

        right = QWidget()
        right.setObjectName("RightRail")
        right.setFixedWidth(330)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 8, 0, 0)
        right_layout.setSpacing(10)

        self.megapose_view = self._placeholder("MEGAPOSE CAMERA VIEW")
        self.megapose_view.setObjectName("MegaPoseView")
        self.megapose_view.setMinimumHeight(135)
        self.megapose_view.setMaximumHeight(190)
        right_layout.addWidget(self.megapose_view, 0)

        robot_title = QLabel("ROBOT STATUS")
        robot_title.setObjectName("SectionTitle")
        right_layout.addWidget(robot_title)
        lamps = QHBoxLayout()
        lamps.setSpacing(8)
        self.robot_lamps = []
        for number in (1, 2, 3):
            unit = QVBoxLayout()
            unit.setSpacing(5)
            lamp = QLabel()
            lamp.setObjectName("LampUnknown")
            lamp.setFixedSize(48, 48)
            lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            unit.addWidget(lamp, alignment=Qt.AlignmentFlag.AlignHCenter)
            label = QLabel(f"ROBOT {number}")
            label.setObjectName("RobotLabel")
            unit.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
            state = QLabel("N/C")
            state.setObjectName("RobotState")
            unit.addWidget(state, alignment=Qt.AlignmentFlag.AlignHCenter)
            lamps.addLayout(unit, 1)
            self.robot_lamps.append(lamp)
        right_layout.addLayout(lamps)

        data_title = QLabel("PRODUCTION DATA")
        data_title.setObjectName("SectionTitle")
        right_layout.addWidget(data_title)
        self.metric_labels = {}
        for caption, key, value in (
            ("PAINTING TIME", "time", "--:--:--"),
            ("PAINTING SPEED", "paint_speed", "--- mm/s"),
            ("OBJECT SPEED", "object_speed", "--- mm/s"),
            ("PAINTED COUNT", "count", "---"),
        ):
            block = QVBoxLayout()
            block.setSpacing(1)
            name = QLabel(caption)
            name.setObjectName("MetricName")
            val = QLabel(value)
            val.setObjectName("MetricValue")
            block.addWidget(name)
            block.addWidget(val)
            right_layout.addLayout(block)
            self.metric_labels[key] = val
        right_layout.addStretch(1)
        top.addWidget(right)
        self.page_layout.addLayout(top, 1)

        line = QWidget()
        line.setFixedHeight(2)
        line.setStyleSheet("background:#365064;")
        self.page_layout.addWidget(line)

        controls = QHBoxLayout()
        controls.setContentsMargins(24, 12, 24, 8)
        controls.setSpacing(22)
        controls.addStretch(1)
        for text, obj in (("START", "StartButton"), ("STOP", "StopButton"), ("RESET", "ResetButton")):
            button = QPushButton(text)
            button.setObjectName(obj)
            button.setMinimumSize(230, 72)
            button.setEnabled(False)
            button.setToolTip("Control function will be connected in a later stage.")
            controls.addWidget(button)
        controls.addStretch(1)
        self.page_layout.addLayout(controls)

    def _placeholder(self, text):
        label = QLabel(text)
        label.setObjectName("ViewPlaceholder")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        return label

    def _show_main_view(self, index):
        self.main_views.setCurrentIndex(index)
        self.camera_tab.setChecked(index == 0)
        self.trajectory_tab.setChecked(index == 1)

    def _select_object(self):
        dialog = ObjectSelectDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected = dialog.products.currentItem()
            product_number = selected.text() if selected else dialog.product_number.text().strip()
            if product_number:
                self.selected_product = product_number
                self.object_button.setText(product_number)

    def _select_page(self, page):
        self.active_page = page
        for name, button in self.menu_buttons.items():
            button.setChecked(name == page)
        if page == "REAL":
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.main_view_area.show()
            self.page_host.findChild(QWidget, "RightRail").show()
            return
        self.main_view_area.hide()
        self.page_host.findChild(QWidget, "RightRail").hide()
        if not hasattr(self, "other_page"):
            self.other_page = QLabel()
            self.other_page.setObjectName("OtherPage")
            self.page_layout.insertWidget(0, self.other_page, 1)
        self.other_page.setText(f"{page}\n\nWORKSPACE TO BE DESIGNED")
        self.other_page.show()

    def _update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { color:#EAF1F5; font-family:'DejaVu Sans'; font-size:15px; }
        #Root { background:#0B151E; }
        #Brand { color:#F3F7FA; font-size:23px; font-weight:900; letter-spacing:1px; }
        #Clock { color:#59D5F2; font-family:'DejaVu Sans Mono'; font-size:29px; font-weight:800; padding:0 12px; }
        #Language { color:#A9BAC5; font-size:14px; font-weight:700; padding:0 10px; }
        #ObjectSelect { background:#1D5269; border:1px solid #3C8AA8; border-radius:8px; padding:14px 22px; font-size:16px; font-weight:900; min-width:160px; }
        #Menu { border-right:2px solid #365064; }
        #MenuButton { background:transparent; border:0; border-bottom:1px solid #263C4C; color:#AFC0CA; font-size:14px; font-weight:800; padding:10px 3px; }
        #MenuButton:checked { background:#153B4D; color:#65D8F3; border-left:4px solid #59D5F2; }
        #MainViewArea { background:#0D1B26; }
        #MainViews { background:#0D1B26; }
        #ViewTab { background:transparent; border:0; border-bottom:3px solid transparent; color:#8FA5B3; padding:8px 18px; font-size:13px; font-weight:900; }
        #ViewTab:checked { color:#65D8F3; border-bottom:3px solid #59D5F2; }
        #ViewPlaceholder { background:#0D1B26; color:#526F80; font-size:22px; font-weight:800; }
        #MegaPoseView { background:#132633; color:#8299A8; font-size:14px; border-bottom:1px solid #365064; }
        #RightRail { background:#101F2A; }
        #SectionTitle { color:#68CFEA; font-size:14px; font-weight:900; letter-spacing:1.4px; padding-top:5px; }
        #LampUnknown { background:#65717B; border:4px solid #A3B0B8; border-radius:24px; }
        #RobotLabel { color:#E5EDF2; font-size:12px; font-weight:900; }
        #RobotState { color:#8299A8; font-size:11px; font-weight:800; }
        #MetricName { color:#91A9B8; font-size:12px; font-weight:800; letter-spacing:1px; }
        #MetricValue { color:#F4F8FA; font-family:'DejaVu Sans Mono'; font-size:23px; font-weight:900; padding-bottom:7px; }
        #StartButton { background:#137B55; border:1px solid #39C88B; border-radius:8px; color:white; font-size:22px; font-weight:900; }
        #StopButton { background:#8A353B; border:1px solid #D66B70; border-radius:8px; color:white; font-size:22px; font-weight:900; }
        #ResetButton { background:#344B5D; border:1px solid #7892A4; border-radius:8px; color:white; font-size:22px; font-weight:900; }
        #OtherPage { color:#91A7B5; font-size:28px; font-weight:900; background:#0D1B26; }
        QPushButton:disabled { color:#82909A; }
    """)
    window = OperatorHMI()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
