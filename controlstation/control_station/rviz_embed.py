"""X11 foreign-window host for the Qt5 RViz RenderPanel process."""

import os
import re
import signal
import subprocess
import time

from PySide6.QtCore import QTimer, Signal, Qt
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class RvizRenderPanelWidget(QWidget):
    """Launch and embed the isolated Qt5 RViz host into the Qt6 application."""

    embedded = Signal()
    failed = Signal(str)

    WINDOW_TITLE = "OpenArmX RViz RenderPanel Test"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RvizRenderPanelWidget")
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setStyleSheet(
            "QWidget#RvizRenderPanelWidget { background:#070B10; }"
        )
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._placeholder = QLabel(
            "3D VIEW WILL APPEAR WHEN THE ROBOT ENVIRONMENT IS READY."
        )
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._placeholder.setStyleSheet(
            "background:#070B10; color:#71808A; border:1px dashed #20303D;"
        )
        self._layout.addWidget(self._placeholder)
        self._process = None
        self._log_file = None
        self._foreign_window = None
        self._container = None
        self._window_id = None
        self._container_window_id = None
        self._viewport_window_id = None
        self._verified_embedded = False
        self._embed_attempts = 0
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._try_embed)
        self._deadline = 0.0

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    @property
    def is_embedded(self):
        return self._verified_embedded

    def start(self):
        if self.is_running:
            return
        if os.environ.get("XDG_SESSION_TYPE", "x11").lower() != "x11":
            self.failed.emit("RViz embedding requires an X11 desktop session.")
            return

        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            "unset GTK_PATH LD_PRELOAD LD_AUDIT && "
            "export LD_LIBRARY_PATH=\"$(printf '%s' \"$LD_LIBRARY_PATH\" "
            "| tr ':' '\\n' | grep -v '^/snap/' | paste -sd ':' -)\" && "
            "exec ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host"
        )
        log_path = "/tmp/openarmx_rviz_renderpanel_host.log"
        try:
            self._log_file = open(log_path, "ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self.failed.emit(f"Could not start the RViz RenderPanel host: {exc}")
            return

        self._placeholder.setText("STARTING 3D RENDERER...")
        self._deadline = time.monotonic() + 30.0
        self._poll_timer.start()

    @staticmethod
    def _run_x11_command(arguments):
        try:
            return subprocess.run(
                arguments,
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _find_host_window(self):
        result = self._run_x11_command(
            ["xdotool", "search", "--onlyvisible", "--name", self.WINDOW_TITLE]
        )
        if result is None or result.returncode != 0:
            return None
        window_ids = [
            value.strip() for value in result.stdout.splitlines()
            if value.strip().isdigit()
        ]
        return int(window_ids[-1]) if window_ids else None

    def _get_parent_window_id(self, window_id):
        result = self._run_x11_command(
            ["xwininfo", "-id", hex(window_id)]
        )
        if result is None or result.returncode != 0:
            return None
        match = re.search(
            r"Parent window id:\s*(0x[0-9a-fA-F]+)",
            result.stdout,
        )
        return int(match.group(1), 16) if match else None

    def _is_descendant_of_viewport(self, window_id):
        target_ids = {
            value for value in (
                self._container_window_id,
                self._viewport_window_id,
            )
            if value is not None
        }
        current_id = window_id
        visited = set()
        for _ in range(16):
            if current_id in target_ids:
                return True
            if current_id in visited:
                return False
            visited.add(current_id)
            parent_id = self._get_parent_window_id(current_id)
            if parent_id is None or parent_id == current_id:
                return False
            current_id = parent_id
        return False

    def _create_container(self, window_id):
        foreign_window = QWindow.fromWinId(window_id)
        if foreign_window is None:
            return False

        self._viewport_window_id = int(self.winId())
        container = QWidget.createWindowContainer(foreign_window, self)
        container.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        container.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        container.setMinimumSize(1, 1)

        if self._placeholder is not None:
            self._layout.removeWidget(self._placeholder)
            self._placeholder.deleteLater()
            self._placeholder = None

        self._foreign_window = foreign_window
        self._container = container
        self._window_id = window_id
        self._layout.addWidget(container, 1)
        container.show()

        self._container_window_id = int(container.winId())
        self.winId()
        self._embed_attempts = 0
        self._reparent_attempted = False
        return True

    def _try_embed(self):
        if not self.is_running:
            self._poll_timer.stop()
            self._placeholder.setText(
                "3D RENDERER FAILED TO START. CHECK /tmp/openarmx_rviz_renderpanel_host.log."
            )
            self.failed.emit("The RViz RenderPanel host exited before embedding.")
            self._close_log()
            return

        if self._container is None:
            window_id = self._find_host_window()
            if window_id is not None and not self._create_container(window_id):
                return

        if self._container is not None:
            self._embed_attempts += 1
            if not self._is_descendant_of_viewport(self._window_id):
                if not self._reparent_attempted:
                    self._reparent_attempted = True
                    self._run_x11_command([
                        "xdotool", "windowreparent",
                        hex(self._window_id), hex(self._container_window_id),
                    ])
                    self._run_x11_command([
                        "xdotool", "windowmap", hex(self._window_id),
                    ])

            if self._is_descendant_of_viewport(self._window_id):
                self._verified_embedded = True
                self._poll_timer.stop()
                self.embedded.emit()
                return

        if time.monotonic() >= self._deadline:
            self._poll_timer.stop()
            message = (
                "X11 reparent verification failed: the RViz window is not a "
                "child of the Control Station 3D viewport."
            )
            if self._placeholder is not None:
                self._placeholder.setText(
                    "3D RENDERER COULD NOT BE EMBEDDED. CHECK THE CONTROL STATION LOG."
                )
            self.failed.emit(message)

    def stop(self):
        self._poll_timer.stop()
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=1.0)

        if self._container is not None:
            self._layout.removeWidget(self._container)
            self._container.hide()
            self._container.deleteLater()
            self._container = None
            self._foreign_window = None
            self._window_id = None
            self._container_window_id = None
            self._viewport_window_id = None
        self._verified_embedded = False
        self._embed_attempts = 0

        self._close_log()
        if self._placeholder is None:
            self._placeholder = QLabel(
                "3D VIEW WILL APPEAR WHEN THE ROBOT ENVIRONMENT IS READY."
            )
            self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._placeholder.setStyleSheet(
                "background:#070B10; color:#71808A; border:1px dashed #20303D;"
            )
            self._layout.addWidget(self._placeholder)

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
