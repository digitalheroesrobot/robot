"""X11 foreign-window host for the Qt5 RViz RenderPanel process."""

import os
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
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._try_embed)
        self._deadline = 0.0

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    @property
    def is_embedded(self):
        return self._container is not None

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

    def _try_embed(self):
        if not self.is_running:
            self._poll_timer.stop()
            self._placeholder.setText(
                "3D RENDERER FAILED TO START. CHECK /tmp/openarmx_rviz_renderpanel_host.log."
            )
            self.failed.emit("The RViz RenderPanel host exited before embedding.")
            self._close_log()
            return

        try:
            result = subprocess.run(
                ["xdotool", "search", "--onlyvisible", "--name", self.WINDOW_TITLE],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            window_ids = [
                value.strip() for value in result.stdout.splitlines()
                if value.strip().isdigit()
            ]
        except (OSError, subprocess.TimeoutExpired):
            window_ids = []

        if window_ids:
            window_id = int(window_ids[-1])
            if window_id == self._window_id:
                return
            foreign_window = QWindow.fromWinId(window_id)
            if foreign_window is None:
                return
            container = QWidget.createWindowContainer(foreign_window, self)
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
            self.embedded.emit()
            self._poll_timer.stop()
            return

        if time.monotonic() >= self._deadline:
            self._poll_timer.stop()
            self._placeholder.setText(
                "3D RENDERER WINDOW NOT FOUND. CHECK /tmp/openarmx_rviz_renderpanel_host.log."
            )
            self.failed.emit("Timed out waiting for the RViz RenderPanel native window.")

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
