"""Shared widgets, styling, imports, and process-management utilities."""
# ruff: noqa: F401

#!/usr/bin/env python3
# ============================================================
# OPENARMX ROBOT CONTROL STATION
#
# VERSION: 1.1 - DEVICE CONNECTION / CAN SETUP
# FRAMEWORK: PySide6
# PLATFORM: Ubuntu 22.04 / ROS2 Humble
#
# PURPOSE:
#   Four-page control-station foundation.
#   DEVICE CONNECTION provides PEAK USB detection and
#   classic-CAN interface setup for the left-arm can1 interface.
#
# SAFETY:
#   This page configures Linux CAN network interfaces only.
#   A blue indicator means the interface is configured and UP;
#   it does NOT prove motor communication or robot readiness.
# ============================================================

import csv
import json
import math
import os
import queue
import re
import shlex
import time

# Clear inherited ROS network overrides once at application startup so every
# child process launched by any page uses the user's normal ROS 2 defaults.
os.environ.pop("ROS_DOMAIN_ID", None)
os.environ.pop("ROS_LOCALHOST_ONLY", None)

# Do not force ROS_DOMAIN_ID or ROS_LOCALHOST_ONLY.
# ROS 2 processes inherit the user's normal ROS environment.

import signal
import shutil
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import QScrollArea

from PySide6.QtCore import Qt, QTimer, QProcess, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QTextCursor
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QPlainTextEdit,
    QDoubleSpinBox,
    QComboBox as _QComboBox,
    QFileDialog as _QFileDialog,
    QProgressBar,
    QTableWidget as _QTableWidget,
    QTableWidgetItem as _QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QDialog as _QDialog,
    QDialogButtonBox as _QDialogButtonBox,
    QFormLayout as _QFormLayout,
    QSpinBox,
    QProgressDialog as _QProgressDialog,
    QLabel as _QLabel,
    QPushButton as _QPushButton,
    QTabWidget as _QTabWidget,
    QMessageBox as _QMessageBox,
)



from .i18n import register_widget, translate


class QLabel(_QLabel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_source = _QLabel.text(self)
        register_widget(self)
        self.retranslate()

    def setText(self, text):
        self._i18n_source = str(text)
        _QLabel.setText(self, translate(self._i18n_source))

    def retranslate(self):
        _QLabel.setText(self, translate(self._i18n_source))


class QPushButton(_QPushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_source = _QPushButton.text(self)
        register_widget(self)
        self.retranslate()

    def setText(self, text):
        self._i18n_source = str(text)
        _QPushButton.setText(self, translate(self._i18n_source))

    def retranslate(self):
        _QPushButton.setText(self, translate(self._i18n_source))


class QTabWidget(_QTabWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_tabs = {}
        register_widget(self)

    def addTab(self, widget, label):
        index = super().addTab(widget, translate(label))
        self._i18n_tabs[index] = str(label)
        return index

    def setTabText(self, index, text):
        self._i18n_tabs[index] = str(text)
        super().setTabText(index, translate(text))

    def retranslate(self):
        for index, source in self._i18n_tabs.items():
            if index < self.count():
                _QTabWidget.setTabText(self, index, translate(source))


class QComboBox(_QComboBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_items = {}
        register_widget(self)

    def addItem(self, *args):
        if args and isinstance(args[0], str):
            source = args[0]
            result = super().addItem(translate(source), *args[1:])
            self._i18n_items[self.count() - 1] = source
            return result
        return super().addItem(*args)

    def addItems(self, texts):
        for source in texts:
            self.addItem(source)

    def clear(self):
        super().clear()
        if hasattr(self, "_i18n_items"):
            self._i18n_items.clear()

    def setItemText(self, index, text):
        self._i18n_items[index] = str(text)
        super().setItemText(index, translate(text))

    def retranslate(self):
        for index, source in self._i18n_items.items():
            if index < self.count():
                _QComboBox.setItemText(self, index, translate(source))



class QFormLayout(_QFormLayout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        register_widget(self)

    def addRow(self, *args):
        if len(args) == 2 and isinstance(args[0], str):
            label = QLabel(args[0])
            return super().addRow(label, args[1])
        return super().addRow(*args)

    def retranslate(self):
        for index in range(self.rowCount()):
            label_item = self.itemAt(index, QFormLayout.ItemRole.LabelRole)
            if label_item and label_item.widget() is not None:
                label = label_item.widget()
                if hasattr(label, "retranslate"):
                    label.retranslate()


class QTableWidget(_QTableWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_headers = []
        self._i18n_items = []
        register_widget(self)

    def setItem(self, row, column, item):
        super().setItem(row, column, item)
        if hasattr(item, "retranslate") and item not in self._i18n_items:
            self._i18n_items.append(item)

    def setHorizontalHeaderLabels(self, labels):
        self._i18n_headers = [str(label) for label in labels]
        super().setHorizontalHeaderLabels([translate(label) for label in self._i18n_headers])

    def retranslate(self):
        if self._i18n_headers:
            _QTableWidget.setHorizontalHeaderLabels(
                self, [translate(label) for label in self._i18n_headers]
            )
        for item in self._i18n_items:
            item.retranslate()


class QTableWidgetItem(_QTableWidgetItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_source = _QTableWidgetItem.text(self)
        self.retranslate()

    def setText(self, text):
        self._i18n_source = str(text)
        _QTableWidgetItem.setText(self, translate(self._i18n_source))

    def retranslate(self):
        _QTableWidgetItem.setText(self, translate(self._i18n_source))


class QFileDialog(_QFileDialog):
    @staticmethod
    def getOpenFileName(parent=None, caption="", directory="", filter="", *args, **kwargs):
        return _QFileDialog.getOpenFileName(
            parent, translate(caption), directory, translate(filter), *args, **kwargs
        )


class QDialogButtonBox(_QDialogButtonBox):
    _BUTTON_TEXT = {
        _QDialogButtonBox.StandardButton.Ok: "OK",
        _QDialogButtonBox.StandardButton.Save: "Save",
        _QDialogButtonBox.StandardButton.Cancel: "Cancel",
        _QDialogButtonBox.StandardButton.Close: "Close",
        _QDialogButtonBox.StandardButton.Yes: "Yes",
        _QDialogButtonBox.StandardButton.No: "No",
        _QDialogButtonBox.StandardButton.Apply: "Apply",
        _QDialogButtonBox.StandardButton.Reset: "Reset",
        _QDialogButtonBox.StandardButton.Discard: "Discard",
        _QDialogButtonBox.StandardButton.RestoreDefaults: "Restore Defaults",
    }

    def __init__(self, buttons, *args, **kwargs):
        super().__init__(buttons, *args, **kwargs)
        register_widget(self)
        self.retranslate()

    def retranslate(self):
        for standard, source in self._BUTTON_TEXT.items():
            button = self.button(standard)
            if button is not None:
                button.setText(translate(source))


class QDialog(_QDialog):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._i18n_title = ""
        register_widget(self)

    def setWindowTitle(self, title):
        self._i18n_title = str(title)
        super().setWindowTitle(translate(title))

    def retranslate(self):
        if self._i18n_title:
            _QDialog.setWindowTitle(self, translate(self._i18n_title))


class QProgressDialog(_QProgressDialog):
    def __init__(self, labelText, *args, **kwargs):
        super().__init__(translate(labelText), *args, **kwargs)
        self._i18n_label = str(labelText)
        self._i18n_title = ""
        register_widget(self)

    def retranslate(self):
        _QProgressDialog.setLabelText(self, translate(self._i18n_label))
        if self._i18n_title:
            _QProgressDialog.setWindowTitle(self, translate(self._i18n_title))

    def setLabelText(self, text):
        self._i18n_label = str(text)
        super().setLabelText(translate(text))

    def setWindowTitle(self, title):
        self._i18n_title = str(title)
        super().setWindowTitle(translate(title))


class QMessageBox(_QMessageBox):
    @staticmethod
    def _show(icon, parent, title, text, *args, **kwargs):
        buttons = args[0] if args else kwargs.pop("buttons", _QMessageBox.StandardButton.Ok)
        default = args[1] if len(args) > 1 else kwargs.pop(
            "defaultButton", _QMessageBox.StandardButton.NoButton
        )
        box = _QMessageBox(icon, translate(title), translate(text), buttons, parent)
        if default != _QMessageBox.StandardButton.NoButton:
            box.setDefaultButton(default)
        button_names = {
            _QMessageBox.StandardButton.Ok: "OK",
            _QMessageBox.StandardButton.Save: "Save",
            _QMessageBox.StandardButton.Cancel: "Cancel",
            _QMessageBox.StandardButton.Close: "Close",
            _QMessageBox.StandardButton.Yes: "Yes",
            _QMessageBox.StandardButton.No: "No",
            _QMessageBox.StandardButton.Apply: "Apply",
            _QMessageBox.StandardButton.Discard: "Discard",
            _QMessageBox.StandardButton.RestoreDefaults: "Restore Defaults",
        }
        for standard, source in button_names.items():
            button = box.button(standard)
            if button is not None:
                button.setText(translate(source))
        return box.exec()

    @staticmethod
    def critical(parent, title, text, *args, **kwargs):
        return QMessageBox._show(_QMessageBox.Icon.Critical, parent, title, text, *args, **kwargs)

    @staticmethod
    def warning(parent, title, text, *args, **kwargs):
        return QMessageBox._show(_QMessageBox.Icon.Warning, parent, title, text, *args, **kwargs)

    @staticmethod
    def information(parent, title, text, *args, **kwargs):
        return QMessageBox._show(_QMessageBox.Icon.Information, parent, title, text, *args, **kwargs)

    @staticmethod
    def question(parent, title, text, *args, **kwargs):
        return QMessageBox._show(_QMessageBox.Icon.Question, parent, title, text, *args, **kwargs)


# ============================================================
# GLOBAL COLOR SYSTEM
# ============================================================

COLORS = {
    "bg": "#070B10",
    "panel": "#0D141C",
    "panel2": "#111B25",
    "border": "#20303D",
    "cyan": "#00E5FF",
    "green": "#00FF9C",
    "blue": "#258BFF",
    "orange": "#FF9F1C",
    "red": "#FF3B5C",
    "yellow": "#FFD166",
    "dead": "#59616A",
    "text": "#DCEAF2",
    "dim": "#718895",
}


# ============================================================
# GLOBAL STYLE
# ============================================================

STYLE = f"""
QMainWindow, QWidget {{
    background-color: {COLORS['bg']};
    color: {COLORS['text']};
    font-family: "DejaVu Sans";
    font-size: 14px;
}}

QFrame#Panel {{
    background-color: {COLORS['panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 5px;
}}

QFrame#SubPanel {{
    background-color: {COLORS['panel2']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
}}

QLabel#Brand {{
    color: {COLORS['cyan']};
    font-size: 21px;
    font-weight: bold;
}}

QLabel#BrandSub {{
    color: {COLORS['text']};
    font-size: 10px;
    font-weight: bold;
}}

QLabel#Section {{
    color: {COLORS['cyan']};
    font-size: 16px;
    font-weight: bold;
}}

QLabel#Dim {{
    color: {COLORS['dim']};
}}

QLabel#Value {{
    color: {COLORS['green']};
    font-size: 20px;
    font-weight: bold;
}}

QPushButton {{
    background-color: {COLORS['panel2']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 9px;
    font-size: 15px;
    font-weight: bold;
}}

QPushButton:hover {{
    border: 1px solid {COLORS['cyan']};
    color: {COLORS['cyan']};
}}

QPushButton:disabled {{
    color: {COLORS['dim']};
    border-color: {COLORS['border']};
}}

QTabWidget::pane {{
    border: 1px solid {COLORS['border']};
    background-color: {COLORS['bg']};
}}

QTabBar::tab {{
    background-color: {COLORS['panel']};
    color: {COLORS['dim']};
    padding: 13px 22px;
    margin-right: 3px;
    border: 1px solid {COLORS['border']};
    border-bottom: none;
    font-weight: bold;
}}

QTabBar::tab:selected {{
    background-color: {COLORS['panel2']};
    color: {COLORS['cyan']};
    border-top: 2px solid {COLORS['cyan']};
}}

QPlainTextEdit {{
    background-color: #080E13;
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 7px;
    font-family: "DejaVu Sans Mono";
    font-size: 12px;
}}
"""


# ============================================================
# REUSABLE HUD PANEL
# ============================================================

class HUDPanel(QFrame):

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(12, 12, 12, 12)
        self.layout.setSpacing(10)

        heading = QLabel(title)
        heading.setObjectName("Section")
        self.heading = heading
        self.layout.addWidget(heading)

    def add_widget(self, widget):
        self.layout.addWidget(widget)

    def add_layout(self, layout):
        self.layout.addLayout(layout)


# ============================================================
# COMMON PLACEHOLDER
# ============================================================

class EmbeddedTerminal(QPlainTextEdit):
    """Bounded terminal output with live language switching for readable messages."""

    def __init__(self, parent=None, max_blocks=3000):
        super().__init__(parent)
        self._max_blocks = max_blocks
        self._raw_lines = deque(maxlen=max_blocks)
        self._pending_text = ""
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_blocks)
        self.setObjectName("EmbeddedTerminal")
        self._placeholder_source = "Process output will appear here..."
        self.setPlaceholderText(translate(self._placeholder_source))
        self.setStyleSheet(
            "QPlainTextEdit { background:#05080C; color:#B9D4DF; "
            "border:1px solid #20303D; font-family:monospace; font-size:11px; }"
        )
        register_widget(self)

    def append_output(self, text):
        if not text or not isValid(self):
            return
        combined = self._pending_text + str(text)
        lines = combined.splitlines(keepends=True)
        self._pending_text = ""
        if lines and not lines[-1].endswith(("\\n", "\\r")):
            self._pending_text = lines.pop()
        for line in lines:
            self._raw_lines.append(line)
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.insertPlainText(translate(line))
        self.moveCursor(QTextCursor.MoveOperation.End)

    def retranslate(self):
        self.setPlaceholderText(translate(self._placeholder_source))
        raw = "".join(self._raw_lines) + self._pending_text
        self.setPlainText(translate(raw))
        self.moveCursor(QTextCursor.MoveOperation.End)


def start_embedded_command(
    parent, command, working_directory, terminal, title, output_callback=None
):
    """Start a command in its own process group and stream output into the UI."""
    process = QProcess(parent)
    process.setWorkingDirectory(str(Path(working_directory).expanduser()))
    process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

    def handle_output():
        output = bytes(process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if not output:
            return
        terminal.append_output(f"\n[{title}] " + output)
        if output_callback is not None:
            output_callback(output)

    process.readyReadStandardOutput.connect(handle_output)
    process.started.connect(lambda t=terminal, n=title: t.append_output(f"\n===== {n}: STARTED (PID {process.processId()}) =====\n"))
    process.finished.connect(
        lambda code, status, t=terminal, n=title:
            t.append_output(f"\n===== {n}: EXIT {code} / {status} =====\n")
    )
    process.errorOccurred.connect(
        lambda error, t=terminal, n=title:
            t.append_output(f"\n===== {n}: PROCESS ERROR {error} =====\n")
    )
    return process


class PlaceholderPage(QWidget):

    def __init__(self, title, description):
        super().__init__()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        heading = QLabel(title)
        heading.setObjectName("Section")
        layout.addWidget(heading)

        desc = QLabel(description)
        desc.setObjectName("Dim")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        layout.addStretch()


# ============================================================
# PROCESS GROUP / LEGACY SESSION CLEANUP HELPERS
# ============================================================

def read_terminal_pid(pid_path):
    try:
        pid = int(Path(pid_path).read_text(encoding="utf-8").strip())
        return pid if pid > 1 else None
    except (OSError, ValueError, TypeError):
        return None


def read_terminal_wrapper_pid(pid_path):
    if not pid_path:
        return None
    path = Path(pid_path)
    wrapper_path = path.with_name(path.stem + ".wrapper.pid")
    wrapper_pid = read_terminal_pid(wrapper_path)
    if wrapper_pid is None:
        return None

    # Refuse to signal a stale/reused PID unless /proc confirms that it is
    # still running this exact generated wrapper script.
    runner_path = path.with_suffix(".sh")
    try:
        command_line = Path(f"/proc/{wrapper_pid}/cmdline").read_bytes()
    except OSError:
        return None
    if str(runner_path).encode("utf-8") not in command_line:
        return None
    return wrapper_pid


def stop_terminal_wrapper(wrapper_pid, graceful_seconds=7.0):
    """Ask the terminal wrapper to exit; its EXIT trap stops its child group."""
    if wrapper_pid is None or int(wrapper_pid) <= 1:
        return True
    try:
        os.kill(int(wrapper_pid), signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.monotonic() + graceful_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(int(wrapper_pid), 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    # Last resort for a stuck wrapper. The caller should have signalled the
    # command PGID first whenever it was available.
    try:
        os.kill(int(wrapper_pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    return False


def terminal_process_group_exists(pgid):
    if pgid is None or int(pgid) <= 1:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_terminal_process_group(pgid, graceful_seconds=5.0):
    if pgid is None or int(pgid) <= 1:
        return True
    try:
        os.killpg(int(pgid), signal.SIGINT)
    except ProcessLookupError:
        return True
    deadline = time.monotonic() + graceful_seconds
    while time.monotonic() < deadline:
        if not terminal_process_group_exists(pgid):
            return True
        time.sleep(0.05)
    try:
        os.killpg(int(pgid), signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not terminal_process_group_exists(pgid):
            return True
        time.sleep(0.05)
    try:
        os.killpg(int(pgid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    return not terminal_process_group_exists(pgid)




# ============================================================
# ROS 2 / RViz STARTUP SESSION CLEANUP
# ============================================================

def _current_process_ancestors():
    """Return PIDs in this Control Station's own parent chain."""
    protected = {os.getpid()}
    pid = os.getpid()
    while pid > 1:
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
            match = re.search(r"^PPid:\s+(\d+)", status, re.MULTILINE)
            if not match:
                break
            pid = int(match.group(1))
            protected.add(pid)
        except (OSError, ValueError):
            break
    return protected


def _is_ros_or_rviz_process(pid, protected_pids):
    """Identify active ROS 2/RViz processes for startup cleanup."""
    if pid in protected_pids:
        return False

    proc = Path(f"/proc/{pid}")
    try:
        raw_cmd = (proc / "cmdline").read_bytes()
        cmd = raw_cmd.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
        if not cmd:
            return False

        exe = Path(f"/proc/{pid}/comm").read_text(
            encoding="utf-8"
        ).strip().lower()

        # A shell/terminal may have ROS environment variables simply because
        # the user sourced ROS in that terminal. Do not kill the terminal
        # unless its actual command line is explicitly running ROS/RViz.
        shell_or_terminal = {
            "bash", "sh", "zsh", "fish", "gnome-terminal-",
            "gnome-terminal", "konsole", "xterm", "ptyxis",
            "code", "gnome-shell",
        }
        cmd_lower = cmd.lower()
        explicit_ros_command = any(
            token in cmd_lower
            for token in (
                "ros2 ",
                "/ros2",
                "rviz",
                "move_group",
                "robot_state_publisher",
                "joint_state_publisher",
                "component_container",
                "rosbag",
            )
        )
        if exe in shell_or_terminal and not explicit_ros_command:
            return False

        env = (proc / "environ").read_bytes().split(b"\0")
        env_map = {}
        for item in env:
            if b"=" in item:
                key, value = item.split(b"=", 1)
                env_map[key] = value

        ros_env = (
            env_map.get(b"ROS_VERSION") == b"2"
            or b"AMENT_PREFIX_PATH" in env_map
            or b"RMW_IMPLEMENTATION" in env_map
        )
        return ros_env or explicit_ros_command

    except (OSError, PermissionError):
        return False


def cleanup_all_ros_rviz_processes():
    """
    Stop ROS 2/RViz processes before starting a new Control Station session.

    The Control Station is the exclusive ROS 2/RViz session on the robot PC
    while it is being launched. Therefore startup cleanup intentionally keeps
    the existing behavior of removing stale ROS/RViz sessions left by prior
    terminals, launches, or crashed Control Station instances.
    """
    protected = _current_process_ancestors()
    targets = []

    try:
        proc_entries = list(Path("/proc").iterdir())
    except OSError as exc:
        return False, [f"Cannot inspect /proc for ROS startup cleanup: {exc}"]

    for entry in proc_entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if _is_ros_or_rviz_process(pid, protected):
            targets.append(pid)

    stopped = []
    failed = []

    # Give ROS nodes a chance to shut down their child processes cleanly.
    for pid in targets:
        try:
            os.kill(pid, signal.SIGINT)
            stopped.append(pid)
        except ProcessLookupError:
            pass
        except PermissionError:
            failed.append(pid)

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        alive = []
        for pid in stopped:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                alive.append(pid)
        stopped = alive
        if not stopped:
            break
        time.sleep(0.1)

    for pid in list(stopped):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            stopped.remove(pid)
        except PermissionError:
            failed.append(pid)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        alive = []
        for pid in stopped:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                alive.append(pid)
        stopped = alive
        if not stopped:
            break
        time.sleep(0.1)

    # Last resort, but only for the ROS/RViz PIDs identified above.
    for pid in list(stopped):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            stopped.remove(pid)
        except PermissionError:
            failed.append(pid)

    if stopped:
        time.sleep(0.2)

    # The ROS 2 CLI daemon is separate from application launch processes and
    # must also be stopped so the new session starts with a clean graph cache.
    daemon_result = "ROS 2 CLI daemon stop command was unavailable."
    ros2_cli = shutil.which("ros2")
    if ros2_cli:
        try:
            result = subprocess.run(
                [ros2_cli, "daemon", "stop"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=8,
                check=False,
            )
            daemon_result = (
                "ROS 2 CLI daemon stopped."
                if result.returncode == 0
                else (
                    f"ROS 2 CLI daemon stop returned {result.returncode}: "
                    f"{result.stdout.strip()}"
                )
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            daemon_result = f"ROS 2 CLI daemon stop failed: {exc}"

    remaining = []
    for pid in stopped:
        try:
            os.kill(pid, 0)
            remaining.append(pid)
        except ProcessLookupError:
            pass
        except PermissionError:
            remaining.append(pid)

    failed.extend(remaining)
    details = [
        f"Stopped {len(targets) - len(failed)} ROS/RViz process(es).",
        daemon_result,
    ]

    if failed:
        details.append(
            "Could not stop process PID(s): "
            + ", ".join(map(str, sorted(set(failed))))
        )
        return False, details

    return True, details
