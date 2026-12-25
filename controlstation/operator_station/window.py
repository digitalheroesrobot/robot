#!/usr/bin/env python3
"""Standalone operator HMI shell for the OpenArmX painting cell."""

import math
import sys
import time
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QSize, QByteArray, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap, QPalette, QColor
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QLCDNumber, QMainWindow, QPushButton,
    QToolButton, QVBoxLayout, QWidget, QSizePolicy, QScrollArea, QProgressBar,
    QMessageBox, QGraphicsBlurEffect,
)

from .config import HOOK_CORRECTION_LIMIT_DEG, ADMIN_PASSWORD
from .widgets.pose_status_overlay import PoseStatusOverlay, ViewContent
from .widgets.product_select_dialog import ObjectSelectDialog
from .pages.analysis_dashboard import AnalysisDashboard
from .widgets.admin_password_dialog import AdminPasswordDialog
from .pages.admin_page import AdminPage


class ViewPane(QFrame):
    def __init__(self, title, placeholder, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewPane")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 5, 8, 5)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("ViewTitle")
        bar.addWidget(self.title_label)
        bar.addStretch()
        self.expand_button = QPushButton("EXPAND")
        self.expand_button.setObjectName("ExpandButton")
        self.expand_button.setFixedSize(142, 40)
        bar.addWidget(self.expand_button)
        layout.addLayout(bar)

        self.content = ViewContent()
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        self.view = QLabel(placeholder)
        self.view.setObjectName("ViewPlaceholder")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setWordWrap(True)
        self.view.setMargin(22)
        self.view.setMinimumWidth(0)
        content_layout.addWidget(self.view, 1)

        retry_row = QHBoxLayout()
        retry_row.addStretch(1)
        self.retry_button = QPushButton("RETRY")
        self.retry_button.setObjectName("ExpandButton")
        self.retry_button.setFixedSize(220, 76)
        self.retry_button.hide()
        retry_row.addWidget(self.retry_button)
        retry_row.addStretch(1)
        self.retry_container = QWidget()
        self.retry_container.setLayout(retry_row)
        self.retry_container.hide()
        content_layout.addWidget(self.retry_container, 1)
        layout.addWidget(self.content, 1)


class OperatorHMI(QMainWindow):
    page_selected = Signal(str)
    product_selected = Signal(object)
    start_requested = Signal(object)
    pause_resume_requested = Signal()
    reset_requested = Signal()
    retry_environment = Signal()
    MENU = (("REAL", "📷"), ("SIMULATION", "🎮"), ("ANALYSIS", "📊"),
            ("ADMIN", "🛠️"), ("GUIDE", "📘"))

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Painting Robot Control System")
        self.setMinimumSize(1280, 720)
        self.selected_product = ""
        self._environment_ready = False
        self._operation_state = "READY"
        self._operation_safety_check = None
        self._operation_elapsed_seconds = 0.0
        self._operation_timer_started_at = None
        self._last_robot_mode = "REAL"
        self.active_page = "REAL"
        self.expanded_view = None
        self._shutdown_callback = None
        self._shutdown_guard = None
        self._shutdown_started = False
        self._build_ui()
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._update_clock)
        self._clock.start(500)
        self._update_clock()

    def _build_ui(self):
        root_widget = QWidget()
        root_widget.setObjectName("Root")
        self.root_widget = root_widget
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(20, 9, 20, 9)
        brand = QLabel("PAINTING ROBOT CONTROL SYSTEM")
        brand.setObjectName("Brand")
        brand.setMinimumHeight(58)
        header.addWidget(brand)
        header.addStretch()
        self.clock_label = QLCDNumber()
        self.clock_label.setObjectName("Clock")
        self.clock_label.setDigitCount(8)
        self.clock_label.setSegmentStyle(QLCDNumber.SegmentStyle.Filled)
        self.clock_label.setSmallDecimalPoint(True)
        clock_palette = self.clock_label.palette()
        clock_palette.setColor(QPalette.ColorRole.WindowText, QColor("#83E9F4"))
        clock_palette.setColor(QPalette.ColorRole.Light, QColor("#D8FCFF"))
        clock_palette.setColor(QPalette.ColorRole.Dark, QColor("#2C7180"))
        self.clock_label.setPalette(clock_palette)
        self.clock_label.setFrameShape(QFrame.Shape.NoFrame)
        self.clock_label.setFixedSize(252, 54)
        self.clock_label.setStyleSheet("background:transparent; border:0;")
        header.addWidget(self.clock_label)
        language = QLabel("EN (US)")
        language.setObjectName("Language")
        language.setMinimumHeight(54)
        header.addWidget(language)
        self.object_button = QPushButton("PRODUCT SELECT")
        self.object_button.setObjectName("ObjectSelect")
        self.object_button.setIcon(self._draw_action_icon("product", "#55E6D2"))
        self.object_button.setIconSize(QSize(24, 24))
        self.object_button.setFixedHeight(52)
        self.object_button.clicked.connect(self._select_object)
        header.addWidget(self.object_button)

        # Place the selected product preview to the right of the selector at matching height.
        self.product_preview = QLabel()
        self.product_preview.setObjectName("ProductThumbnail")
        self.product_preview.setFixedSize(68, 52)
        self.product_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.product_preview.hide()
        header.addWidget(self.product_preview)
        root.addLayout(header)
        root.addWidget(self._line())

        body = QHBoxLayout()
        body.setSpacing(0)
        self.menu_widget = QWidget()
        self.menu_widget.setObjectName("Menu")
        self.menu_widget.setFixedWidth(124)
        menu_layout = QVBoxLayout(self.menu_widget)
        menu_layout.setContentsMargins(5, 7, 5, 0)
        menu_layout.setSpacing(0)
        self.menu_buttons = {}
        for name, glyph in self.MENU:
            button = QToolButton()
            button.setObjectName("MenuButton")
            button.setText(name)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(58, 58))
            button.setIcon(self._draw_menu_icon(name))
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(108)
            button.setAutoRaise(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCheckable(True)
            button.setMinimumHeight(98)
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
        self.analysis_page = AnalysisDashboard(self.page_host)
        self.page_layout.addWidget(self.analysis_page, 1)
        self.analysis_page.hide()
        self.admin_page = None
        self._select_page("REAL")

    def _draw_action_icon(self, name, color):
        paths = {
            "start": '<path d="M28 18 76 48 28 78Z" fill="{color}" stroke="none"/>',
            "stop": '<rect x="23" y="23" width="50" height="50" rx="7" fill="{color}" stroke="none"/>',
            "reset": '<path d="M76 34A31 31 0 1 0 79 52"/><path d="M76 14v22H54"/>',
            "product": '<path d="m48 10 31 18v39L48 85 17 67V28Z"/><path d="m17 28 31 19 31-19M48 47v38M32 19l32 19"/>',
            "expand": '<path d="M14 36V14h22M60 14h22v22M82 60v22H60M36 82H14V60"/>',
            "retry": '<path d="M17 34a34 34 0 1 1-2 25"/><path d="M17 14v22h22"/>',
        }
        body = paths.get(name, paths["product"]).format(color=color)
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">'
            f'<g fill="none" stroke="{color}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round">{body}</g>'
            '</svg>'
        )
        pixmap = QPixmap(96, 96)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter)
        painter.end()
        return QIcon(pixmap)

    def _draw_menu_icon(self, name):
        # Render consistent, scalable HUD icons from SVG line artwork.
        icons = {
            "REAL": '<rect x="13" y="21" width="70" height="52" rx="10"/><path d="M28 21l6-9h22l6 9"/><circle cx="48" cy="47" r="17"/><circle cx="48" cy="47" r="7"/><path d="M70 31h3"/>',
            "SIMULATION": '<path d="M48 9 83 28 48 47 13 28 48 9Z"/><path d="M13 28v39l35 20 35-20V28M48 47v40"/><path d="m39 35 20 12-20 12V35Z" fill="#55E6D2" stroke="none"/><path d="m24 34 15 9M72 34 57 43" opacity=".65"/>',
            "ANALYSIS": '<rect x="15" y="13" width="66" height="70" rx="8"/><path d="M25 70V55h12v15M45 70V39h12v31M65 70V25h7v45"/><path d="m24 46 17-12 13 5 18-18M65 21h7v7" stroke="#BBD5EC"/>',
            "ADMIN": '<path d="M48 9 76 20v22c0 19-12 31-28 40C32 73 20 61 20 42V20L48 9Z"/><path d="m35 47 9 9 19-21"/><path d="M48 9v12" opacity=".65"/>',
            "GUIDE": '<path d="M48 23c-10-9-22-10-34-7v55c13-3 25-2 34 7 9-9 21-10 34-7V16c-12-3-24-2-34 7Z"/><path d="M48 23v55M24 32c7-1 13 0 18 4M24 45c7-1 13 0 18 4M72 32c-7-1-13 0-18 4M72 45c-7-1-13 0-18 4"/>',
        }
        # Keep all navigation icons in the same vivid cyan as the REAL icon.
        color = "#55E6D2"
        artwork = icons.get(name, icons["GUIDE"])
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">'
            f'<g fill="none" stroke="{color}" stroke-width="7" stroke-linecap="round" '
            f'stroke-linejoin="round" opacity="0.14">{artwork}</g>'
            f'<g fill="none" stroke="{color}" stroke-width="3.5" stroke-linecap="round" '
            f'stroke-linejoin="round">{artwork}</g></svg>'
        )
        pixmap = QPixmap(96, 96)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        renderer.render(painter)
        painter.end()
        return QIcon(pixmap)
    def _build_real_page(self):
        self.work_area = QWidget()
        work = QHBoxLayout(self.work_area)
        work.setContentsMargins(0, 0, 0, 0)
        work.setSpacing(0)
        self.work_layout = work

        self.camera_pane = ViewPane("REAL CAMERA", "LIVE CAMERA FEED")
        self.trajectory_pane = ViewPane("REAL PAINTING TRAJECTORY", "SELECT REAL OR SIMULATION TO START THE ROBOT ENVIRONMENT.")
        self.megapose_status_overlay = PoseStatusOverlay()
        self.trajectory_pane.content.set_corner_overlay(self.megapose_status_overlay)
        self.camera_pane.expand_button.setIcon(self._draw_action_icon("expand", "#55E6D2"))
        self.trajectory_pane.expand_button.setIcon(self._draw_action_icon("expand", "#55E6D2"))
        self.camera_pane.expand_button.setIconSize(QSize(18, 18))
        self.trajectory_pane.expand_button.setIconSize(QSize(18, 18))
        self.trajectory_pane.retry_button.setIcon(self._draw_action_icon("retry", "#55E6D2"))
        self.trajectory_pane.retry_button.setIconSize(QSize(30, 30))
        self.trajectory_pane.retry_button.clicked.connect(self.retry_environment.emit)
        self.camera_pane.expand_button.clicked.connect(lambda: self._toggle_expand("camera"))
        self.trajectory_pane.expand_button.clicked.connect(lambda: self._toggle_expand("trajectory"))
        work.addWidget(self.camera_pane, 1)
        self.work_divider = self._vline()
        work.addWidget(self.work_divider)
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
        controls.addStretch(1)
        self.control_buttons = []
        for label, name, icon_name, icon_color in (
            ("START", "StartButton", "start", "#55E6D2"),
            ("STOP", "StopButton", "stop", "#F07A82"),
        ):
            button = QPushButton(label)
            button.setObjectName(name)
            button.setIcon(self._draw_action_icon(icon_name, icon_color))
            button.setIconSize(QSize(30, 30))
            button.setMinimumSize(230, 68)
            button.setEnabled(False)
            button.setToolTip("Select a product and wait for the robot environment to be ready.")
            controls.addWidget(button)
            self.control_buttons.append(button)
        controls.addStretch(1)
        reset_button = QPushButton("RESET")
        reset_button.setObjectName("ResetButton")
        reset_button.setIcon(self._draw_action_icon("reset", "#42C7F5"))
        reset_button.setIconSize(QSize(30, 30))
        reset_button.setMinimumSize(230, 68)
        reset_button.setEnabled(False)
        reset_button.setToolTip("RESET is available after all robots are paused.")
        controls.addWidget(reset_button)
        self.control_buttons.append(reset_button)
        self.start_button, self.stop_button, self.reset_button = self.control_buttons
        self.start_button.clicked.connect(lambda: self.start_requested.emit(self.selected_product))
        self.stop_button.clicked.connect(self.pause_resume_requested.emit)
        self.reset_button.clicked.connect(self.reset_requested.emit)
        center_layout.addLayout(controls)

        self.right_rail = QWidget()
        self.right_rail.setObjectName("RightRail")
        self.right_rail.setFixedWidth(360)
        rail = QVBoxLayout(self.right_rail)
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(0)

        self.megapose_frame = QFrame()
        self.megapose_frame.setObjectName("RightSection")
        mp = QVBoxLayout(self.megapose_frame)
        self.megapose_layout = mp
        mp.setContentsMargins(0, 0, 0, 0)
        mp.setSpacing(0)
        self.megapose_view = QLabel("MEGAPOSE SCREEN\nCAMERA VIEW")
        self.megapose_view.setObjectName("MegaPoseView")
        self.megapose_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.megapose_view.setFixedHeight(270)
        mp.addWidget(self.megapose_view, 1)
        rail.addWidget(self.megapose_frame, 0)

        self.robot_frame = QFrame()
        self.robot_frame.setObjectName("RightSection")
        robot_layout = QVBoxLayout(self.robot_frame)
        robot_layout.setContentsMargins(8, 8, 8, 8)
        robot_layout.setSpacing(6)
        self.robot_frame.setMinimumHeight(160)
        robot_title = QLabel("ROBOT STATUS")
        robot_title.setObjectName("SectionHeader")
        robot_layout.addWidget(robot_title)
        lamp_row = QHBoxLayout()
        lamp_row.setContentsMargins(0, 4, 0, 0)
        lamp_row.setSpacing(10)
        self.robot_lamps = []
        self.robot_lamp_housings = []
        for number in (1, 2, 3):
            unit = QVBoxLayout()
            unit.setSpacing(8)
            housing = QFrame()
            housing.setObjectName("LampHousing")
            housing.setFixedSize(76, 76)
            housing_layout = QVBoxLayout(housing)
            housing_layout.setContentsMargins(9, 9, 9, 9)
            housing_layout.setSpacing(0)
            lamp = QLabel()
            lamp.setObjectName("LampUnknown")
            lamp.setFixedSize(54, 54)
            lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            housing_layout.addWidget(lamp, alignment=Qt.AlignmentFlag.AlignCenter)
            label = QLabel(f"ROBOT {number}")
            label.setObjectName("RobotLabel")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            unit.addWidget(housing, alignment=Qt.AlignmentFlag.AlignHCenter)
            unit.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
            lamp_row.addLayout(unit, 1)
            self.robot_lamps.append(lamp)
            self.robot_lamp_housings.append(housing)
        robot_layout.addLayout(lamp_row)
        rail.addWidget(self.robot_frame, 0)

        self.data_frame = QFrame()
        self.data_frame.setObjectName("RightSection")
        data_layout = QVBoxLayout(self.data_frame)
        data_layout.setContentsMargins(8, 8, 8, 8)
        data_title = QLabel("PRODUCTION DATA")
        data_title.setObjectName("SectionHeader")
        data_layout.addWidget(data_title)
        self.data_scroll = QScrollArea()
        self.data_scroll.setObjectName("ProductionScroll")
        self.data_scroll.setWidgetResizable(True)
        self.data_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.data_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.data_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.data_scroll.setStyleSheet(
            "QScrollArea { background:transparent; border:0; }"
            "QScrollArea > QWidget > QWidget { background:transparent; }"
            "QScrollBar:vertical { background:transparent; width:7px; margin:2px 0; border:0; }"
            "QScrollBar::handle:vertical { background:#315C68; min-height:30px; border-radius:3px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }"
        )
        self.data_scroll.viewport().setStyleSheet("background:transparent;")
        data_content = QWidget()
        data_content.setObjectName("ProductionContent")
        data_content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        data_content.setStyleSheet("background:transparent;")
        data_rows = QVBoxLayout(data_content)
        data_rows.setContentsMargins(0, 5, 4, 5)
        data_rows.setSpacing(8)
        self.metric_labels = {}
        time_tile, time_digits = self._create_numeric_metric_tile("OPERATING TIME", 9, "000:00:00")
        self.metric_labels["time"] = time_digits
        data_rows.addWidget(time_tile)

        paint_tile = QFrame()
        paint_tile.setObjectName("PaintingSpeedTile")
        paint_tile.setFixedHeight(136)
        paint_tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        paint_layout = QVBoxLayout(paint_tile)
        paint_layout.setContentsMargins(11, 8, 11, 8)
        paint_layout.setSpacing(3)
        paint_title = QLabel("PAINTING SPEED")
        paint_title.setObjectName("PaintingSpeedTitle")
        paint_layout.addWidget(paint_title)
        paint_values = QHBoxLayout()
        paint_values.setContentsMargins(0, 0, 0, 0)
        paint_values.setSpacing(3)
        self.paint_speed_labels = {}
        for robot in (1, 2, 3):
            robot_column = QVBoxLayout()
            robot_column.setContentsMargins(0, 0, 0, 0)
            robot_column.setSpacing(0)
            robot_name = QLabel(f"ROBOT {robot}")
            robot_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            robot_name.setStyleSheet("color:#9FB6C9;font-size:10px;font-weight:800;letter-spacing:0.7px;")
            speed = QLCDNumber()
            speed.setObjectName("PaintingSpeedDigits")
            self._configure_lcd(speed, 3, "#438FF0")
            speed.setFixedHeight(48)
            speed.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            speed.display("--.-")
            unit = QLabel("mm/s")
            unit.setAlignment(Qt.AlignmentFlag.AlignCenter)
            unit.setStyleSheet("color:#91A9BC;font-size:10px;font-weight:700;letter-spacing:0.5px;")
            robot_column.addWidget(robot_name)
            robot_column.addWidget(speed)
            robot_column.addWidget(unit)
            robot_column.insertStretch(0, 1)
            robot_column.addStretch(1)
            paint_values.addLayout(robot_column, 1)
            self.paint_speed_labels[robot] = speed
        paint_layout.addLayout(paint_values)
        data_rows.addWidget(paint_tile)

        speed_tile, speed_digits = self._create_numeric_metric_tile(
            "OBJECT SPEED", 3, "--.-", "mm/s", "#25C4B5"
        )
        self.metric_labels["object_speed"] = speed_digits
        data_rows.addWidget(speed_tile)

        count_tile = self._create_count_metric_tile()
        self.metric_labels["entry_count"] = count_tile[0]
        self.metric_labels["painted_count"] = count_tile[1]
        data_rows.addWidget(count_tile[2])
        data_rows.addStretch(1)
        self.data_scroll.setWidget(data_content)
        data_layout.addWidget(self.data_scroll, 1)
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

    @staticmethod
    def _configure_lcd(display, digits, color):
        if not display.objectName():
            display.setObjectName("MetricDigits")
        display.setDigitCount(digits)
        display.setSmallDecimalPoint(True)
        display.setSegmentStyle(QLCDNumber.SegmentStyle.Filled)
        display.setFrameShape(QFrame.Shape.NoFrame)
        palette = display.palette()
        palette.setColor(QPalette.ColorRole.WindowText, QColor(color))
        palette.setColor(QPalette.ColorRole.Light, QColor("#D8FCFF"))
        palette.setColor(QPalette.ColorRole.Dark, QColor("#2C7180"))
        display.setPalette(palette)
        display.setStyleSheet("background:transparent; border:0;")

    @staticmethod
    def _create_numeric_metric_tile(caption, digits, initial, unit=None, digit_color="#438FF0"):
        tile = QFrame()
        tile.setObjectName("MetricTile")
        tile.setMinimumHeight(84)
        tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(tile)
        layout.setContentsMargins(11, 7, 11, 7)
        layout.setSpacing(2)
        name = QLabel(caption)
        name.setObjectName("MetricName")
        name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        value_row = QHBoxLayout()
        value_row.setContentsMargins(0, 0, 0, 0)
        value_row.setSpacing(5)
        value = QLCDNumber()
        OperatorHMI._configure_lcd(value, digits, digit_color)
        value.setFixedHeight(48)
        value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        value.display(initial)
        value_row.addWidget(value, 1)
        if unit:
            unit_label = QLabel(unit)
            unit_label.setObjectName("MetricUnit")
            unit_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
            value_row.addWidget(unit_label, 0)
        layout.addWidget(name)
        layout.addLayout(value_row, 1)
        return tile, value

    @staticmethod
    def _create_count_metric_tile():
        tile = QFrame()
        tile.setObjectName("MetricTile")
        tile.setMinimumHeight(84)
        tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(tile)
        layout.setContentsMargins(11, 7, 11, 7)
        layout.setSpacing(2)
        name = QLabel("OBJECT COUNT")
        name.setObjectName("MetricName")
        values = QHBoxLayout()
        values.setContentsMargins(0, 0, 0, 0)
        values.setSpacing(4)
        entry = QLCDNumber()
        painted = QLCDNumber()
        for display in (entry, painted):
            OperatorHMI._configure_lcd(
                display, 4, "#438FF0" if display is entry else "#25C4B5"
            )
            display.setFixedHeight(48)
            display.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            display.display("0000")
        separator = QLabel("/")
        separator.setObjectName("MetricSeparator")
        separator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        separator.setFixedWidth(36)
        separator.setStyleSheet(
            "color:#83E9F4;font-size:29px;font-weight:900;"
            "background:transparent;padding-bottom:3px;"
        )
        values.addWidget(entry, 1)
        values.addWidget(separator, 0)
        values.addWidget(painted, 1)
        layout.addWidget(name)
        layout.addLayout(values, 1)
        return entry, painted, tile

    @staticmethod
    def _create_metric_tile(caption):
        tile = QFrame()
        tile.setObjectName("MetricTile")
        tile.setMinimumHeight(88)
        tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(tile)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(1)
        name = QLabel(caption)
        name.setObjectName("MetricName")
        value = QLabel("--")
        value.setObjectName("MetricValue")
        value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value.setMinimumHeight(43)
        layout.addWidget(name)
        layout.addWidget(value, 1)
        return tile

    @staticmethod
    def _metric_value_label(tile):
        return tile.layout().itemAt(1).widget()

    def set_painting_speed(self, robot, speed_mm_s):
        label = self.paint_speed_labels.get(int(robot))
        if label is None:
            return
        if speed_mm_s is None:
            label.setDigitCount(3)
            label.display("--.-")
            return
        speed_value = float(speed_mm_s)
        if abs(speed_value) < 100.0:
            label.setDigitCount(3)
            display_value = f"{speed_value:.1f}"
        elif abs(speed_value) < 1000.0:
            label.setDigitCount(4)
            display_value = f"{speed_value:.1f}"
        elif abs(speed_value) < 100000.0:
            label.setDigitCount(5)
            display_value = f"{speed_value:.0f}"
        else:
            label.setDigitCount(3)
            display_value = "OVR"
        label.display(display_value)

    def set_production_metrics(self, object_speed_mm_s, entry_count, fully_painted_count):
        speed_label = self.metric_labels.get("object_speed")
        if speed_label is not None:
            if object_speed_mm_s is None:
                speed_label.setDigitCount(3)
                speed_label.display("--.-")
            else:
                speed_value = float(object_speed_mm_s)
                if abs(speed_value) < 100.0:
                    speed_label.setDigitCount(3)
                    display_value = f"{speed_value:.1f}"
                elif abs(speed_value) < 1000.0:
                    speed_label.setDigitCount(4)
                    display_value = f"{speed_value:.1f}"
                elif abs(speed_value) < 100000.0:
                    speed_label.setDigitCount(5)
                    display_value = f"{speed_value:.0f}"
                else:
                    speed_label.setDigitCount(3)
                    display_value = "OVR"
                speed_label.display(display_value)
        entry_label = self.metric_labels.get("entry_count")
        if entry_label is not None:
            entry_value = max(0, int(entry_count))
            entry_label.setDigitCount(max(4, len(str(entry_value))))
            entry_label.display(str(entry_value))
        painted_label = self.metric_labels.get("painted_count")
        if painted_label is not None:
            painted_value = max(0, int(fully_painted_count))
            painted_label.setDigitCount(max(4, len(str(painted_value))))
            painted_label.display(str(painted_value))

    def set_robot_status(self, robot, status, message):
        index = int(robot) - 1
        if index < 0 or index >= len(self.robot_lamps):
            return
        lamp = self.robot_lamps[index]
        housing = self.robot_lamp_housings[index]
        normalized_status = str(status).strip().lower()
        object_name = {
            "green": "LampGreen",
            "red": "LampRed",
        }.get(normalized_status, "LampUnknown")
        housing_name = {
            "green": "LampHousingGreen",
            "red": "LampHousingRed",
        }.get(normalized_status, "LampHousing")
        lamp.setObjectName(object_name)
        housing.setObjectName(housing_name)
        for widget in (lamp, housing):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()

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
            self.work_divider.hide()
            self.camera_pane.show()
            self.work_layout.setStretch(0, 1)
            self.camera_pane.expand_button.setText("RESTORE BOTH")
            self.trajectory_pane.expand_button.setText("EXPAND")
        elif self.expanded_view == "trajectory":
            self.camera_pane.hide()
            self.work_divider.hide()
            self.trajectory_pane.show()
            self.work_layout.setStretch(2, 1)
            self.trajectory_pane.expand_button.setText("RESTORE BOTH")
            self.camera_pane.expand_button.setText("EXPAND")
        else:
            self.camera_pane.show()
            self.trajectory_pane.show()
            self.work_divider.show()
            self.work_layout.setStretch(0, 1)
            self.work_layout.setStretch(2, 1)
            self.camera_pane.expand_button.setText("EXPAND")
            self.trajectory_pane.expand_button.setText("EXPAND")

    def _select_object(self):
        from pathlib import Path
        products_dir = Path(__file__).resolve().parent / "products"
        dialog = ObjectSelectDialog(products_dir, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.selected_product = dialog.selected_product_data()
            self.object_button.setText(self.selected_product["name"])

            # Reuse the preview rendered in the selection dialog; do not load the STL again.
            preview = dialog.selected_preview_pixmap
            if preview is not None and not preview.isNull():
                self.product_preview.setPixmap(
                    preview.scaled(
                        self.product_preview.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                self.product_preview.show()

            # Notify the visualization service after the dialog has validated all product files.
            self.product_selected.emit(self.selected_product)
            self._refresh_start_enabled()

    def set_megapose_widget(self, widget):
        """Replace the fake-data text view with the isolated live camera widget."""
        self.megapose_view.hide()
        self.megapose_layout.insertWidget(0, widget, 1)
        widget.setFixedHeight(248)
        widget.setProperty("admin_fill_camera", True)
        widget.set_pose_alert_active(False)
        self.megapose_camera_widget = widget
        self.megapose_status_overlay.hide()
        if self.admin_page is not None:
            self.admin_page.product_tab.megapose_widget = widget
        widget.show()

    def update_megapose_status(self, pose):
        """Show the live hook correction and alert when it exceeds the configured limit."""
        if not isinstance(pose, dict):
            return
        object_id = pose.get("object_id")
        object_text = f"OBJECT ID  {object_id if object_id is not None else '--'}"
        correction = pose.get("hook_correction_deg")
        try:
            correction = float(correction) if correction is not None else None
        except (TypeError, ValueError, OverflowError):
            correction = None

        if correction is None or not math.isfinite(correction):
            angle_text = "HOOK CORRECTION  --"
            color = "#D8E2EA"
            alert = False
        else:
            alert = abs(correction) > float(HOOK_CORRECTION_LIMIT_DEG)
            color = "#FF4057" if alert else "#20F477"
            angle_text = f"HOOK CORRECTION  {correction:+.1f}°"

        self.megapose_status_overlay.set_status(object_text, angle_text, color)
        self.megapose_status_overlay.show()
        camera_widget = getattr(self, "megapose_camera_widget", None)
        if camera_widget is not None:
            camera_widget.set_pose_alert_active(alert)

    def set_environment_widget(self, widget):
        self._environment_widget = widget
        self.trajectory_pane.content.layout().addWidget(widget, 1)
        widget.hide()

    def set_environment_state(self, state, message, retry=False, show_rviz=False):
        self._environment_ready = str(state).upper() == "READY"
        self._refresh_start_enabled()
        self.trajectory_pane.view.setText(message)
        self.trajectory_pane.retry_button.setVisible(bool(retry) and not show_rviz)
        widget = getattr(self, "_environment_widget", None)
        if widget is not None:
            widget.setVisible(bool(show_rviz))
        self.trajectory_pane.view.setVisible(not show_rviz and not retry)
        self.trajectory_pane.retry_container.setVisible(bool(retry) and not show_rviz)

    def _refresh_start_enabled(self):
        if not hasattr(self, "start_button"):
            return
        has_product = isinstance(self.selected_product, dict) and bool(self.selected_product)
        environment_ready = has_product and self._environment_ready
        state = self._operation_state

        operation_safe = (
            self._operation_safety_check is None or self._operation_safety_check()
        )
        self.start_button.setEnabled(
            environment_ready and state == "READY" and operation_safe
        )
        self.stop_button.setEnabled(state in ("RUNNING", "PAUSED", "PAUSE_FAILED"))
        self.reset_button.setEnabled(state in ("PAUSED", "PAUSE_FAILED", "RESET_FAILED"))

        self.start_button.setText("START")
        if state == "PAUSING":
            self.stop_button.setText("PAUSING...")
        elif state == "PAUSED":
            self.stop_button.setText("RESUME")
        elif state == "PAUSE_FAILED":
            self.stop_button.setText("RETRY PAUSE")
        else:
            self.stop_button.setText("PAUSE")
        if state == "RESETTING":
            self.reset_button.setText("RESETTING...")
        elif state == "RESET_FAILED":
            self.reset_button.setText("RETRY RESET")
        else:
            self.reset_button.setText("RESET")

        if not has_product:
            start_reason = "Select a product first."
        elif not self._environment_ready:
            start_reason = "Waiting for active robot MoveIt nodes to be ready."
        elif state != "READY":
            start_reason = f"START is locked while the operation state is {state}."
        else:
            start_reason = "Ready to start painting."
        self.start_button.setToolTip(start_reason)
        self.stop_button.setToolTip(
            "Resume the saved integrated trajectory from the nearest waypoint."
            if state == "PAUSED"
            else "Retry PAUSE for robots without a confirmed standstill."
            if state == "PAUSE_FAILED"
            else "Wait until all active robots confirm their stopped positions."
            if state == "PAUSING"
            else "Pause active robot motion and preserve all queued work."
            if state == "RUNNING"
            else "PAUSE is available only while painting is active."
        )
        self.reset_button.setToolTip(
            "Return all active robots to HOME, then clear the saved task state." if state in ("PAUSED", "PAUSE_FAILED", "RESET_FAILED")
            else "RESET is available after all robots are paused."
        )

    def set_operation_state(self, state, message=""):
        normalized = str(state).upper()
        previous = self._operation_state
        if normalized in (
            "READY", "RUNNING", "PAUSING", "PAUSED", "PAUSE_FAILED",
            "RESETTING", "RESET_FAILED",
        ):
            self._operation_state = normalized
        if normalized == "RUNNING":
            if self._operation_timer_started_at is None:
                self._operation_timer_started_at = time.monotonic()
        elif normalized == "READY" and previous == "RESETTING":
            if self._operation_timer_started_at is not None:
                self._operation_elapsed_seconds += max(0.0, time.monotonic() - self._operation_timer_started_at)
                self._operation_timer_started_at = None
        self._refresh_start_enabled()
        if message:
            self.start_button.setToolTip(message)
            if self._operation_state in ("STOPPING", "STOP_FAILED", "STOPPED"):
                self.stop_button.setToolTip(message)
            if self._operation_state in ("RESETTING", "RESET_FAILED"):
                self.reset_button.setToolTip(message)

    def set_trajectory_process_state(self, state, message=""):
        self.set_operation_state(state, message)

    def set_reset_process_state(self, state, message=""):
        self.set_operation_state(state, message)

    def _ensure_admin_page(self):
        if self.admin_page is not None:
            return
        from pathlib import Path
        products_dir = Path(__file__).resolve().parent / "products"
        megapose_widget = getattr(self, "megapose_camera_widget", None)
        self.admin_page = AdminPage(products_dir, megapose_widget, self.page_host)
        self.page_layout.addWidget(self.admin_page, 1)
        self.admin_page.hide()

    def _authenticate_admin(self):
        dialog = AdminPasswordDialog(self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        password = dialog.value()
        if not accepted:
            return False
        if password != ADMIN_PASSWORD:
            QMessageBox.warning(self, "ADMIN ACCESS", "Incorrect password.")
            return False
        return True

    def _select_page(self, page):
        if page == "ADMIN":
            if not self._authenticate_admin():
                for name, button in self.menu_buttons.items():
                    button.setChecked(name == self.active_page)
                return
            self._ensure_admin_page()
            self.active_page = "ADMIN"
            # Admin is an observer/management page; do not stop the active robot environment.
            for name, button in self.menu_buttons.items():
                button.setChecked(name == page)
            self.workspace_row.hide()
            self.bottom_line.hide()
            for button in self.control_buttons:
                button.hide()
            self.analysis_page.hide()
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.admin_page.show()
            return

        if page in ("REAL", "SIMULATION") and page != self._last_robot_mode:
            if (
                self._operation_state != "READY"
                or (
                    self._operation_safety_check is not None
                    and not self._operation_safety_check()
                )
            ):
                for name, button in self.menu_buttons.items():
                    button.setChecked(name == self.active_page)
                QMessageBox.warning(
                    self,
                    "MODE SWITCH BLOCKED",
                    "REAL and SIMULATION cannot be switched after START until "
                    "RESET has successfully returned every active robot to HOME.",
                )
                return
            self._last_robot_mode = page

        self.active_page = page
        # Analysis is an observer page; keep the active Real/Simulation environment running.
        if page != "ANALYSIS":
            self.page_selected.emit(page)
        for name, button in self.menu_buttons.items():
            button.setChecked(name == page)
        if self.admin_page is not None:
            self.admin_page.hide()
        if page == "ANALYSIS":
            self.workspace_row.hide()
            self.bottom_line.hide()
            for button in self.control_buttons:
                button.hide()
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.analysis_page.show()
            return
        self.analysis_page.hide()
        if page in ("REAL", "SIMULATION"):
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.trajectory_pane.title_label.setText(
                f"{page} PAINTING TRAJECTORY"
            )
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
        self.other_page.setText(f"{page}\\n\\nWORKSPACE TO BE DESIGNED")
        self.other_page.show()

    def _update_clock(self):
        self.clock_label.display(datetime.now().strftime("%H:%M:%S"))
        elapsed = self._operation_elapsed_seconds
        if self._operation_timer_started_at is not None:
            elapsed += max(0.0, time.monotonic() - self._operation_timer_started_at)
        total_seconds = int(elapsed)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.metric_labels["time"].display(
            f"{hours:03d}:{minutes:02d}:{seconds:02d}"
        )

    def set_shutdown_callback(self, callback):
        self._shutdown_callback = callback

    def set_shutdown_guard(self, callback):
        self._shutdown_guard = callback

    def set_operation_safety_check(self, callback):
        self._operation_safety_check = callback
        self._refresh_start_enabled()

    def update_shutdown_progress(self, message):
        if not hasattr(self, "_shutdown_dialog"):
            dialog = QDialog(self)
            dialog.setWindowTitle("SHUTTING DOWN")
            dialog.setModal(True)
            dialog.setFixedWidth(520)
            layout = QVBoxLayout(dialog)
            title = QLabel("SHUTTING DOWN ROBOT SYSTEM")
            title.setStyleSheet("color:#55E6D2; font-size:20px; font-weight:800;")
            layout.addWidget(title)
            self._shutdown_status = QLabel(message)
            self._shutdown_status.setWordWrap(True)
            self._shutdown_status.setStyleSheet("color:#D8E2EA; font-size:15px; padding:12px 2px;")
            layout.addWidget(self._shutdown_status)
            self._shutdown_progress = QProgressBar()
            self._shutdown_progress.setRange(0, 0)
            self._shutdown_progress.setTextVisible(False)
            layout.addWidget(self._shutdown_progress)
            dialog.setStyleSheet("""
                QDialog { background:#0B1118; border:1px solid #286071; }
                QProgressBar { background:#07121A; border:1px solid #24404C;
                    border-radius:4px; min-height:14px; }
                QProgressBar::chunk { background:#39CFC3; border-radius:3px; }
            """)
            self._shutdown_dialog = dialog
        self._shutdown_status.setText(message)
        self._shutdown_dialog.show()
        self._shutdown_dialog.raise_()
        self._shutdown_dialog.activateWindow()

    def finish_shutdown(self):
        self._shutdown_started = True
        if hasattr(self, "_shutdown_dialog"):
            self._shutdown_dialog.close()
        self.close()

    def closeEvent(self, event):
        if self._shutdown_started:
            event.accept()
            return
        if self._operation_state != "READY":
            event.ignore()
            QMessageBox.warning(
                self,
                "RESET REQUIRED",
                "The Operator Station can close only after RESET has successfully "
                "returned every active robot to HOME.",
            )
            return
        if self._shutdown_guard is not None and not self._shutdown_guard():
            event.ignore()
            QMessageBox.warning(
                self,
                "ROBOT PROCESS STILL ACTIVE",
                "The Operator Station cannot close while a painting or HOME process "
                "is still running. Verify that RESET has completed.",
            )
            return
        self._shutdown_started = True
        event.ignore()
        self.update_shutdown_progress("Preparing to stop RViz and MoveIt...")
        try:
            if self._shutdown_callback is not None:
                self._shutdown_callback()
            else:
                self.finish_shutdown()
        except Exception as exc:
            self._shutdown_started = False
            print(f"Operator HMI shutdown failed: {exc}", file=sys.stderr, flush=True)
