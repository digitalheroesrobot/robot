"""Static, lightweight Analysis dashboard and history dialogs."""

from pathlib import Path
from datetime import datetime

from ..config import LOG_DIRECTORY
from ..services.log_manager import read_production_sessions

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QProgressBar, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)


COLORS = {
    "background": "#0B1118",
    "panel": "#07121A",
    "panel_alt": "#0C202A",
    "border": "#24404C",
    "text": "#E5F0F4",
    "muted": "#91A9B5",
    "cyan": "#16C7D9",
    "green": "#20C878",
    "yellow": "#E0AD35",
    "red": "#E04452",
}


ROBOT_SAMPLE_DATA = (
    {
        "name": "ROBOT 1",
        "status": "Running",
        "joints": (
            ("J1", "35.5°", "34.5°", 48),
            ("J2", "-12.4°", "34.5°", 34),
            ("J3", "42.0°", "38.0°", 99),
            ("J4", "15.2°", "41.0°", 43),
            ("J5", "-8.1°", "37.0°", 27),
            ("J6", "21.6°", "39.0°", 55),
            ("J7", "5.0°", "36.0°", 38),
        ),
    },
    {
        "name": "ROBOT 2",
        "status": "Idle",
        "joints": (
            ("J1", "12.0°", "33.0°", 42),
            ("J2", "8.5°", "34.0°", 51),
            ("J3", "-22.0°", "35.0°", 29),
            ("J4", "18.0°", "36.0°", 46),
            ("J5", "4.0°", "35.0°", 36),
            ("J6", "-9.0°", "34.0°", 57),
            ("J7", "2.0°", "33.0°", 31),
        ),
    },
    {
        "name": "ROBOT 3",
        "status": "Faulted",
        "joints": (
            ("J1", "18.0°", "38.0°", 45),
            ("J2", "-5.0°", "61.0°", 32),
            ("J3", "31.0°", "66.0°", 61),
            ("J4", "11.0°", "40.0°", 49),
            ("J5", "-3.0°", "39.0°", 35),
            ("J6", "15.0°", "37.0°", 54),
            ("J7", "7.0°", "36.0°", 39),
        ),
    },
)


PRODUCTION_SAMPLE = {
    "painted_today": "3,812",
    "today_time": "14 h",
    "week_time": "86 h",
    "month_time": "380 h",
}


DAILY_SAMPLE_ROWS = [
    ("Dec 23", "04:00–06:00", "120"),
    ("", "08:00–12:00", "350"),
    ("", "13:00–18:00", "420"),
    ("", "18:00–22:00", "180"),
    ("Dec 24", "04:00–06:00", "100"),
    ("", "08:00–12:00", "310"),
]
WEEKLY_SAMPLE_ROWS = [
    ("Dec 02–08", "1,820", "62 h 15 min"),
    ("Dec 09–15", "2,140", "71 h 40 min"),
    ("Dec 16–22", "2,360", "78 h 05 min"),
    ("Dec 23–29", "1,480", "49 h 20 min"),
]
MONTHLY_SAMPLE_ROWS = [
    ("September", "7,820", "246 h 10 min"),
    ("October", "8,410", "271 h 35 min"),
    ("November", "8,960", "294 h 50 min"),
    ("December", "7,900", "260 h 15 min"),
]
ALARM_SAMPLE_ROWS = [
    ("15:32:10", "Robot 1", "J3", "Joint angle limit reached", "Active", "—"),
    ("15:28:42", "Robot 2", "J5", "Motor temperature warning", "Active", "—"),
    ("15:21:05", "Robot 3", "—", "Motor communication lost", "Resolved", "15:22:14"),
    ("14:58:31", "Robot 1", "J2", "Motor temperature warning", "Resolved", "15:01:08"),
    ("14:42:16", "Robot 3", "J3", "Motor temperature exceeded limit", "Resolved", "14:45:52"),
]


def _robot_svg():
    return b"""<svg xmlns="http://www.w3.org/2000/svg" width="220" height="260" viewBox="0 0 220 260">
      <defs>
        <linearGradient id="metal" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#DDE8EC"/><stop offset=".35" stop-color="#8299A5"/>
          <stop offset=".7" stop-color="#405967"/><stop offset="1" stop-color="#B6C7CD"/>
        </linearGradient>
        <linearGradient id="dark" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#53717F"/><stop offset="1" stop-color="#172B36"/>
        </linearGradient>
      </defs>
      <ellipse cx="112" cy="238" rx="73" ry="10" fill="#02070B" opacity=".7"/>
      <path d="M58 211h105l13 20H45Z" fill="url(#dark)" stroke="#78909B" stroke-width="2"/>
      <path d="M75 210v-29h70v29Z" fill="url(#metal)" stroke="#D2E0E5" stroke-width="2"/>
      <path d="M85 181 79 154l23-13 28 12-7 28Z" fill="url(#dark)" stroke="#AFC1C8" stroke-width="2"/>
      <circle cx="111" cy="151" r="19" fill="#1A303B" stroke="#AFC1C8" stroke-width="5"/>
      <circle cx="111" cy="151" r="7" fill="#16C7D9"/>
      <path d="m96 137-26-38 17-13 37 37-4 20Z" fill="url(#metal)" stroke="#C5D5DB" stroke-width="2"/>
      <path d="m70 99-17-30 17-14 26 32-7 19Z" fill="url(#dark)" stroke="#AFC1C8" stroke-width="2"/>
      <circle cx="61" cy="65" r="16" fill="#1B303A" stroke="#AFC1C8" stroke-width="5"/>
      <circle cx="61" cy="65" r="6" fill="#16C7D9"/>
      <path d="m57 52-21-24 13-13 28 22-3 21Z" fill="url(#metal)" stroke="#C5D5DB" stroke-width="2"/>
      <circle cx="43" cy="25" r="12" fill="#203945" stroke="#AFC1C8" stroke-width="4"/>
      <path d="m39 14-10-8 7-5 15 9Z" fill="#DDE8EC"/>
      <path d="M32 5 23 1M38 11 31 2" stroke="#DDE8EC" stroke-width="3" stroke-linecap="round"/>
      <path d="M81 157 98 166M125 139l12-7" stroke="#DDE8EC" stroke-width="3" opacity=".7"/>
    </svg>"""


def _panel(title, parent=None):
    frame = QFrame(parent)
    frame.setObjectName("AnalysisPanel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 15, 18, 16)
    layout.setSpacing(12)
    heading = QHBoxLayout()
    label = QLabel(title.upper())
    label.setObjectName("AnalysisSectionTitle")
    heading.addWidget(label)
    heading.addStretch(1)
    layout.addLayout(heading)
    return frame, layout


def _format_table(table):
    table.setAlternatingRowColors(True)
    table.setShowGrid(True)
    table.setGridStyle(Qt.PenStyle.SolidLine)
    table.setWordWrap(False)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().setDefaultSectionSize(46)
    table.horizontalHeader().setMinimumHeight(46)
    table.setStyleSheet(
        "QTableWidget { color:#D8E6EB; background:#07121A; alternate-background-color:#0C202A; "
        "border:1px solid #24404C; gridline-color:#24404C; font-size:16px; }"
        "QHeaderView::section { color:#83E9F4; background:#10232D; border:0; "
        "border-bottom:1px solid #31515E; padding:12px 10px; font-size:16px; font-weight:800; }"
        "QTableWidget::item { padding:10px; }"
        "QTableWidget::item:selected { background:#174454; color:#FFFFFF; }"
    )


def _fill_table(table, headers, rows):
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            if column_index == len(row) - 1:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row_index, column_index, item)
    _format_table(table)


def _load_all_production_records():
    records = []
    if not LOG_DIRECTORY.is_dir():
        return records
    for day_directory in sorted(LOG_DIRECTORY.iterdir()):
        if not day_directory.is_dir():
            continue
        records.extend(read_production_sessions(day_directory.name))
    return sorted(records, key=lambda item: item.get("start_time", ""))


def _format_duration(seconds):
    if seconds is None:
        return "—"
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} sec"
    return f"{secs} sec"


class ProductionHistoryDialog(QDialog):
    """Production session history read from date-based JSONL records."""

    def __init__(self, records=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PRODUCTION HISTORY")
        self.resize(1120, 760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)

        title = QLabel("PRODUCTION HISTORY")
        title.setObjectName("AnalysisDialogTitle")
        layout.addWidget(title)

        records = list(records if records is not None else _load_all_production_records())
        tabs = QTabWidget()
        tabs.setObjectName("HistoryTabs")
        sessions = QTableWidget()
        session_rows = [
            (
                item.get("date", ""),
                item.get("start_time", ""),
                item.get("end_time", ""),
                item.get("entry_crossing_count", 0),
                item.get("fully_painted_count", 0),
                _format_duration(item.get("expected_runtime_sec")),
                _format_duration(item.get("actual_runtime_sec")),
            )
            for item in records
        ]
        _fill_table(
            sessions,
            ("Date", "Start", "End", "Entry", "Painted", "Expected", "Actual"),
            session_rows,
        )
        sessions.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        tabs.addTab(sessions, "Sessions")

        daily_totals = {}
        for item in records:
            day = item.get("date", "")
            totals = daily_totals.setdefault(day, {"entry": 0, "painted": 0, "runtime": 0.0})
            totals["entry"] += int(item.get("entry_crossing_count") or 0)
            totals["painted"] += int(item.get("fully_painted_count") or 0)
            totals["runtime"] += float(item.get("actual_runtime_sec") or 0.0)
        daily_table = QTableWidget()
        daily_rows = [
            (day, values["entry"], values["painted"], _format_duration(values["runtime"]))
            for day, values in sorted(daily_totals.items())
        ]
        _fill_table(daily_table, ("Date", "Entry Crossings", "Fully Painted", "Actual Time"), daily_rows)
        tabs.addTab(daily_table, "Daily Totals")
        layout.addWidget(tabs, 1)
        footer = QHBoxLayout()
        note = QLabel(f"{len(records)} production session(s) loaded from daily logs")
        note.setObjectName("AnalysisMuted")
        footer.addWidget(note)
        footer.addStretch(1)
        close = QPushButton("CLOSE")
        close.setObjectName("AnalysisSecondaryButton")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.setStyleSheet(_dialog_stylesheet())


class AlarmHistoryDialog(QDialog):
    """Full alarm/event history table."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ALARM HISTORY")
        self.resize(1280, 760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)

        title = QLabel("ALARM HISTORY")
        title.setObjectName("AnalysisDialogTitle")
        layout.addWidget(title)

        table = QTableWidget()
        _fill_table(
            table,
            ("Time", "Robot", "Joint", "Alarm Description", "Status", "Cleared At"),
            ALARM_SAMPLE_ROWS,
        )
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table, 1)

        footer = QHBoxLayout()
        note = QLabel("Illustrative data · live alarm records will be connected later")
        note.setObjectName("AnalysisMuted")
        footer.addWidget(note)
        footer.addStretch(1)
        close = QPushButton("CLOSE")
        close.setObjectName("AnalysisSecondaryButton")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.setStyleSheet(_dialog_stylesheet())


def _dialog_stylesheet():
    return """
        QDialog { background:#0B1118; color:#E5F0F4; }
        QLabel#AnalysisDialogTitle { color:#55E6D2; font-size:28px; font-weight:900; letter-spacing:1px; }
        QLabel#AnalysisMuted { color:#8199A5; font-size:14px; }
        QTabWidget::pane { border:1px solid #24404C; background:#07121A; }
        QTabBar::tab { color:#AFC2CD; background:#10202A; padding:14px 24px; margin-right:4px; font-size:16px; font-weight:700; }
        QTabBar::tab:selected { color:#55E6D2; background:#173744; border-bottom:2px solid #16C7D9; }
        QPushButton#AnalysisSecondaryButton { color:#55E6D2; background:#10202A; border:1px solid #286071;
            border-radius:6px; padding:11px 28px; font-size:15px; font-weight:800; }
        QPushButton#AnalysisSecondaryButton:hover { background:#173744; }
    """


class RobotStatusCard(QFrame):
    """One lightweight static robot illustration and seven live-style joint rows."""

    def __init__(self, robot_data, parent=None):
        super().__init__(parent)
        self.setObjectName("RobotStatusCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(11)

        header = QHBoxLayout()
        name = QLabel(robot_data["name"])
        name.setObjectName("RobotCardTitle")
        header.addWidget(name)
        header.addStretch(1)
        status_color = {
            "Running": COLORS["green"],
            "Idle": "#8799A3",
            "Stopped": COLORS["yellow"],
            "Faulted": COLORS["red"],
        }.get(robot_data["status"], "#8799A3")
        status_widget = QWidget()
        status_layout = QHBoxLayout(status_widget)
        status_layout.setContentsMargins(10, 6, 10, 6)
        status_layout.setSpacing(9)
        lamp = QLabel()
        lamp.setObjectName("RobotStatusLamp")
        lamp.setFixedSize(16, 16)
        lamp.setStyleSheet(
            f"background:{status_color}; border:2px solid #D7E3E8; border-radius:8px;"
        )
        status_layout.addWidget(lamp)
        self.status_label = QLabel(robot_data["status"].upper())
        self.status_label.setObjectName("RobotState")
        self.status_label.setStyleSheet(f"color:{status_color};")
        status_layout.addWidget(self.status_label)
        header.addWidget(status_widget)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)

        model = QLabel()
        model.setObjectName("RobotIllustration")
        model.setAlignment(Qt.AlignmentFlag.AlignCenter)
        model.setFixedWidth(150)
        model.setFixedHeight(260)
        model.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        image_path = Path(__file__).resolve().parent / "assets" / "industrial_robot.svg"
        renderer = QSvgRenderer(str(image_path))
        image = QPixmap(150, 240)
        image.fill(Qt.GlobalColor.transparent)
        if renderer.isValid():
            from PySide6.QtGui import QPainter
            painter = QPainter(image)
            renderer.render(painter)
            painter.end()
            model.setPixmap(image)
        else:
            model.setText("ROBOT IMAGE\nNOT FOUND")
            model.setStyleSheet("color:#91A9B5; font-size:13px; font-weight:800;")
        body.addWidget(model)

        joint_panel = QWidget()
        joint_layout = QVBoxLayout(joint_panel)
        joint_layout.setContentsMargins(0, 0, 0, 0)
        joint_layout.setSpacing(4)

        column_header = QHBoxLayout()
        column_header.setSpacing(6)
        column_header.addSpacing(38)

        angle_header = QLabel("ANGLE")
        angle_header.setObjectName("JointColumnHeader")
        angle_header.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        column_header.addWidget(angle_header, 1)

        temp_header = QLabel("TEMP")
        temp_header.setObjectName("JointColumnHeader")
        temp_header.setFixedWidth(72)
        temp_header.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        column_header.addWidget(temp_header)
        joint_layout.addLayout(column_header)

        for joint, angle, temperature, bar_value in robot_data["joints"]:
            row = QHBoxLayout()
            row.setSpacing(6)
            joint_label = QLabel(joint)
            joint_label.setObjectName("JointName")
            joint_label.setFixedWidth(38)
            row.addWidget(joint_label)

            angle_cell = QWidget()
            angle_layout = QHBoxLayout(angle_cell)
            angle_layout.setContentsMargins(0, 0, 0, 0)
            angle_layout.setSpacing(6)

            bar = QProgressBar()
            bar.setObjectName("JointRangeBar")
            bar.setRange(0, 100)
            bar.setValue(bar_value)
            bar.setTextVisible(False)
            bar.setFixedHeight(21)
            bar.setMinimumWidth(120)
            bar.setStyleSheet(
                "QProgressBar { background:#172630; border:1px solid #304955; border-radius:4px; }"
                f"QProgressBar::chunk {{ background:{COLORS['red'] if bar_value >= 98 else COLORS['cyan']}; border-radius:3px; }}"
            )
            angle_layout.addWidget(bar, 1)

            angle_label = QLabel(angle)
            angle_label.setObjectName("JointAngle")
            angle_label.setMinimumWidth(70)
            angle_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            angle_layout.addWidget(angle_label)
            row.addWidget(angle_cell, 1)

            try:
                temp_value = float(temperature.replace("°", ""))
            except ValueError:
                temp_value = 0.0
            temp_color = (
                COLORS["red"] if temp_value >= 65.0
                else COLORS["yellow"] if temp_value >= 60.0
                else COLORS["green"]
            )
            temp_label = QLabel(temperature)
            temp_label.setObjectName("JointTemperature")
            temp_label.setStyleSheet(f"color:{temp_color}; font-weight:800;")
            temp_label.setFixedWidth(72)
            temp_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(temp_label)
            joint_layout.addLayout(row)

        body.addWidget(joint_panel, 1)
        layout.addLayout(body, 1)


class AnalysisDashboard(QWidget):
    """Analysis page matching the operator's three-robot / production / alarm sketch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AnalysisDashboard")
        self.production_records = _load_all_production_records()
        today = datetime.now().astimezone().date().isoformat()
        today_records = [item for item in self.production_records if item.get("date") == today]
        today_entry = sum(int(item.get("entry_crossing_count") or 0) for item in today_records)
        today_painted = sum(int(item.get("fully_painted_count") or 0) for item in today_records)
        today_runtime = sum(float(item.get("actual_runtime_sec") or 0.0) for item in today_records)
        self.setStyleSheet("""
            QWidget#AnalysisDashboard { background:#0B1118; }
            QFrame#RobotStatusCard, QFrame#AnalysisPanel {
                background:#07121A; border:1px solid #31515E; border-radius:15px;
            }
            QLabel#RobotCardTitle { color:#F0F6FA; font-size:19px; font-weight:900; letter-spacing:1px; }
            QLabel#RobotState { color:#F0F6FA; background:transparent; border:0; padding:0; font-size:15px; font-weight:900; }
            QLabel#RobotIllustration { background:#091720; border:1px solid #203A46; border-radius:9px; }
            QLabel#JointColumnHeader { color:#9BB4C0; font-size:17px; font-weight:900; letter-spacing:.5px; }
            QLabel#JointName { color:#D7E5EA; font-size:16px; font-weight:900; }
            QLabel#JointAngle { color:#F0F7FA; font-size:19px; font-weight:900; font-family:monospace; }
            QLabel#JointTemperature { font-size:18px; font-weight:900; font-family:monospace; }
            QLabel#RobotStatusText { font-size:15px; font-weight:900; letter-spacing:1px; }
            QLabel#AnalysisSectionTitle { color:#C4F4F0; font-size:20px; font-weight:900; letter-spacing:1px; }
            QLabel#ProductionMetricLabel { color:#9FB6C9; font-size:15px; font-weight:700; }
            QLabel#ProductionMetricValue { color:#83E9F4; font-size:34px; font-weight:900; font-family:monospace; }
            QLabel#ProductionMetricUnit { color:#8199A5; font-size:13px; }
            QLabel#AlarmText { color:#D8E6EB; font-size:15px; font-weight:700; }
            QLabel#AlarmTime { color:#8199A5; font-size:13px; font-family:monospace; }
            QPushButton#AnalysisViewAll { color:#55E6D2; background:#0B1C26; border:1px solid #286071;
                border-radius:5px; padding:9px 17px; font-size:14px; font-weight:900; }
            QPushButton#AnalysisViewAll:hover { background:#173744; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 9, 10, 10)
        root.setSpacing(9)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        for robot_data in ROBOT_SAMPLE_DATA:
            card = RobotStatusCard(robot_data)
            top_row.addWidget(card, 1)
        root.addLayout(top_row, 3)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(12)

        production_panel, production_layout = _panel("Production Summary")
        production_header = production_layout.itemAt(0).layout()
        view_production = QPushButton("VIEW ALL")
        view_production.setObjectName("AnalysisViewAll")
        view_production.clicked.connect(self._show_production_history)
        production_header.addWidget(view_production)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(22)
        metrics.setVerticalSpacing(12)
        self._add_metric(metrics, 0, 0, "TODAY'S ENTRY CROSSINGS", f"{today_entry:,}", "")
        self._add_metric(metrics, 0, 1, "TODAY'S FULLY PAINTED", f"{today_painted:,}", "")
        self._add_metric(metrics, 1, 0, "TODAY'S ACTUAL RUN TIME", _format_duration(today_runtime), "")
        self._add_metric(metrics, 1, 1, "TODAY'S RUN SESSIONS", str(len(today_records)), "")
        production_layout.addLayout(metrics, 1)
        bottom_row.addWidget(production_panel, 1)

        alarms_panel, alarms_layout = _panel("Recent Alarms")
        alarm_header = alarms_layout.itemAt(0).layout()
        view_alarms = QPushButton("VIEW ALL")
        view_alarms.setObjectName("AnalysisViewAll")
        view_alarms.clicked.connect(self._show_alarm_history)
        alarm_header.addWidget(view_alarms)

        for time_text, robot, joint, description, status, _cleared in ALARM_SAMPLE_ROWS[:3]:
            alarm_row = QHBoxLayout()
            alarm_row.setSpacing(9)
            symbol = QLabel("!")
            symbol.setAlignment(Qt.AlignmentFlag.AlignCenter)
            symbol.setFixedSize(21, 21)
            symbol.setStyleSheet(
                "color:#FF6B72; background:#351A20; border:1px solid #A84450; "
                "border-radius:10px; font-size:14px; font-weight:900;"
            )
            alarm_row.addWidget(symbol)
            detail = QVBoxLayout()
            detail.setSpacing(1)
            alarm_title = QLabel(f"{robot}  ·  {joint}  ·  {description}")
            alarm_title.setObjectName("AlarmText")
            alarm_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            detail.addWidget(alarm_title)
            alarm_time = QLabel(f"{time_text}  ·  {status.upper()}")
            alarm_time.setObjectName("AlarmTime")
            detail.addWidget(alarm_time)
            alarm_row.addLayout(detail, 1)
            alarms_layout.addLayout(alarm_row)
            if time_text != ALARM_SAMPLE_ROWS[2][0]:
                separator = QFrame()
                separator.setFixedHeight(1)
                separator.setStyleSheet("background:#24404C; border:0;")
                alarms_layout.addWidget(separator)

        alarms_layout.addStretch(1)
        bottom_row.addWidget(alarms_panel, 1)
        root.addLayout(bottom_row, 2)

    @staticmethod
    def _add_metric(layout, row, column, caption, value, unit):
        cell = QWidget()
        cell_layout = QVBoxLayout(cell)
        cell_layout.setContentsMargins(0, 0, 0, 0)
        cell_layout.setSpacing(2)
        name = QLabel(caption)
        name.setObjectName("ProductionMetricLabel")
        number = QLabel(value)
        number.setObjectName("ProductionMetricValue")
        value_row = QHBoxLayout()
        value_row.setContentsMargins(0, 0, 0, 0)
        value_row.addWidget(number)
        if unit:
            unit_label = QLabel(unit)
            unit_label.setObjectName("ProductionMetricUnit")
            value_row.addWidget(unit_label, 0, Qt.AlignmentFlag.AlignBottom)
        value_row.addStretch(1)
        cell_layout.addWidget(name)
        cell_layout.addLayout(value_row)
        layout.addWidget(cell, row, column)

    def _show_production_history(self):
        ProductionHistoryDialog(self.production_records, self).exec()

    def _show_alarm_history(self):
        AlarmHistoryDialog(self).exec()
