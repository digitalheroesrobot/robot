"""Direct X11 child-window embedding for the isolated Qt5 RViz host."""

import os
import re
import signal
import subprocess
import time

from PySide6.QtCore import QTimer, Signal, Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class RvizRenderPanelWidget(QWidget):
    """Embed the Qt5 RViz host as a native X11 child of this Qt6 widget."""

    embedded = Signal()
    failed = Signal(str)

    WINDOW_TITLE = "OpenArmX RViz RenderPanel Test"
    WINDOW_ID_FILE = "/tmp/openarmx_rviz_renderpanel_host.window_id"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RvizRenderPanelWidget")
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "QWidget#RvizRenderPanelWidget { background:#050A10; "
            "border:0px; padding:0px; margin:0px; }"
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
            "background:#050A10; color:#00AFC8; "
            "border:1px solid #173A48; font-weight:600;"
        )
        self._layout.addWidget(self._placeholder)

        self._process = None
        self._log_file = None
        self._window_id = None
        self._viewport_window_id = None
        self._verified_embedded = False
        self._embed_attempts = 0
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._try_embed)
        self._parent_sync_timer = QTimer(self)
        self._parent_sync_timer.setInterval(500)
        self._parent_sync_timer.timeout.connect(self._sync_viewport_parent)
        self._deadline = 0.0

    @staticmethod
    def _process_group_exists(pgid):
        if pgid is None or int(pgid) <= 1:
            return False
        try:
            os.killpg(int(pgid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    @property
    def is_running(self):
        if self._process is None:
            return False
        return (
            self._process.poll() is None
            or self._process_group_exists(self._process.pid)
        )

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
            "export OPENARMX_RVIZ_WINDOW_ID_FILE=/tmp/openarmx_rviz_renderpanel_host.window_id && "
            f"export OPENARMX_RVIZ_WIDTH={max(1, round(self.width() * self.devicePixelRatioF()))} && "
            f"export OPENARMX_RVIZ_HEIGHT={max(1, round(self.height() * self.devicePixelRatioF()))} && "
            "export LD_LIBRARY_PATH=\"$(printf '%s' \"$LD_LIBRARY_PATH\" "
            "| tr ':' '\\n' | grep -v '^/snap/' | paste -sd ':' -)\" && "
            "exec ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host"
        )
        log_path = "/tmp/openarmx_rviz_renderpanel_host.log"
        try:
            os.unlink(self.WINDOW_ID_FILE)
        except FileNotFoundError:
            pass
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

        self._viewport_window_id = int(self.winId())
        self._placeholder.setText("STARTING 3D RENDERER...")
        self._deadline = time.monotonic() + 12.0
        self._poll_timer.start()

    @staticmethod
    def _run_x11_command(arguments):
        try:
            return subprocess.run(
                arguments,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _find_host_window(self):
        try:
            value = open(self.WINDOW_ID_FILE, "r", encoding="ascii").read().strip()
            if value.isdigit():
                return int(value)
        except (OSError, ValueError):
            pass

        result = self._run_x11_command(
            ["xdotool", "search", "--name", self.WINDOW_TITLE]
        )
        if result is None or result.returncode != 0:
            return None
        window_ids = [
            value.strip() for value in result.stdout.splitlines()
            if value.strip().isdigit()
        ]
        return int(window_ids[-1]) if window_ids else None

    def _window_info(self, window_id):
        result = self._run_x11_command(
            ["xwininfo", "-id", hex(window_id)]
        )
        if result is None or result.returncode != 0:
            return None
        parent = re.search(
            r"Parent window id:\s*(0x[0-9a-fA-F]+)", result.stdout
        )
        width = re.search(r"Width:\s*(\d+)", result.stdout)
        height = re.search(r"Height:\s*(\d+)", result.stdout)
        mapped = "Map State: IsViewable" in result.stdout
        if parent is None or width is None or height is None:
            return None
        return {
            "parent": int(parent.group(1), 16),
            "width": int(width.group(1)),
            "height": int(height.group(1)),
            "mapped": mapped,
        }

    def _fit_host_window(self):
        if self._window_id is None:
            return
        scale = max(1.0, float(self.devicePixelRatioF()))
        width = max(1, round(self.width() * scale))
        height = max(1, round(self.height() * scale))
        self._run_x11_command([
            "xdotool", "windowsize", hex(self._window_id),
            str(width), str(height),
        ])
        self._run_x11_command([
            "xdotool", "windowmove", hex(self._window_id), "0", "0",
        ])

    def _try_embed(self):
        if not self.is_running:
            self._poll_timer.stop()
            if self._placeholder is not None:
                self._placeholder.setText(
                    "3D RENDERER FAILED TO START. CHECK /tmp/openarmx_rviz_renderpanel_host.log."
                )
            self.failed.emit("The RViz RenderPanel host exited before embedding.")
            self._close_log()
            return

        self._viewport_window_id = int(self.winId())
        if self._window_id is None:
            self._window_id = self._find_host_window()
        if self._window_id is not None:
            info = self._window_info(self._window_id)
            if info is not None and info["parent"] != self._viewport_window_id:
                result = self._run_x11_command([
                    "xdotool", "windowreparent",
                    hex(self._window_id), hex(self._viewport_window_id),
                ])
                if result is None or result.returncode != 0:
                    return
                self._run_x11_command([
                    "xdotool", "windowmap", hex(self._window_id),
                ])

        if self._window_id is not None:
            self._fit_host_window()
            info = self._window_info(self._window_id)
            self._embed_attempts += 1
            if (
                info is not None
                and info["parent"] == self._viewport_window_id
                and info["mapped"]
                and info["width"] >= max(1, round(self.width() * self.devicePixelRatioF()) - 4)
                and info["height"] >= max(1, round(self.height() * self.devicePixelRatioF()) - 4)
            ):
                self._verified_embedded = True
                self._poll_timer.stop()
                if self._placeholder is not None:
                    self._layout.removeWidget(self._placeholder)
                    self._placeholder.hide()
                    self._placeholder.deleteLater()
                    self._placeholder = None
                self._run_x11_command(["xdotool", "windowraise", hex(self._window_id)])
                self.embedded.emit()
                return

        if time.monotonic() >= self._deadline:
            self._poll_timer.stop()
            info = (
                self._window_info(self._window_id)
                if self._window_id is not None else None
            )
            detail = (
                f"parent={hex(info['parent'])}, expected={hex(self._viewport_window_id)}"
                if info is not None else "RViz X11 window was not found"
            )
            message = (
                "Direct X11 child embedding could not be verified: " + detail
            )
            if self._placeholder is not None:
                self._placeholder.setText(
                    "3D RENDERER COULD NOT BE EMBEDDED. CHECK /tmp/openarmx_rviz_renderpanel_host.log."
                )
            self.failed.emit(message)

    def _sync_viewport_parent(self):
        if not self.isVisible() or self._window_id is None or not self.is_running:
            return
        viewport_id = int(self.winId())
        info = self._window_info(self._window_id)
        if info is None:
            return
        if info["parent"] != viewport_id:
            result = self._run_x11_command([
                "xdotool", "windowreparent",
                hex(self._window_id), hex(viewport_id),
            ])
            if result is None or result.returncode != 0:
                return
            info = self._window_info(self._window_id)
            if info is None:
                return
        if not info["mapped"]:
            self._run_x11_command(["xdotool", "windowmap", hex(self._window_id)])
        self._viewport_window_id = viewport_id
        self._fit_host_window()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_viewport_parent()

    def hideEvent(self, event):
        self._parent_sync_timer.stop()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._parent_sync_timer.start()
        QTimer.singleShot(50, self._sync_viewport_parent)

    def stop_async(self):
        """Stop the RViz host without blocking the Control Station UI."""
        self._poll_timer.stop()
        self._parent_sync_timer.stop()
        if getattr(self, "_async_stop_timer", None) is not None:
            if self._async_stop_timer.isActive():
                return
        process = self._process
        if process is None:
            self._finish_async_stop()
            return
        process.poll()
        if not self._process_group_exists(process.pid):
            self._finish_async_stop()
            return

        self._async_stop_started = time.monotonic()
        self._async_stop_stage = 0
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass

        if getattr(self, "_async_stop_timer", None) is None:
            self._async_stop_timer = QTimer(self)
            self._async_stop_timer.setInterval(100)
            self._async_stop_timer.timeout.connect(self._poll_async_stop)
        self._async_stop_timer.start()

    def _poll_async_stop(self):
        process = self._process
        if process is None:
            self._async_stop_timer.stop()
            self._finish_async_stop()
            return

        process.poll()
        group_alive = self._process_group_exists(process.pid)
        if not group_alive:
            self._async_stop_timer.stop()
            self._finish_async_stop()
            return

        elapsed = time.monotonic() - self._async_stop_started
        if elapsed >= 6.0 and self._async_stop_stage < 2:
            self._async_stop_stage = 2
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif elapsed >= 4.0 and self._async_stop_stage < 1:
            self._async_stop_stage = 1
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def _finish_async_stop(self):
        process = self._process
        self._process = None
        if process is not None:
            try:
                process.poll()
            except Exception:
                pass
        if self._window_id is not None:
            self._run_x11_command([
                "xdotool", "windowunmap", hex(self._window_id),
            ])
        self._window_id = None
        self._viewport_window_id = None
        self._verified_embedded = False
        self._embed_attempts = 0
        try:
            os.unlink(self.WINDOW_ID_FILE)
        except FileNotFoundError:
            pass
        self._close_log()
        if self._placeholder is None:
            self._placeholder = QLabel(
                "3D VIEW WILL APPEAR WHEN THE ROBOT ENVIRONMENT IS READY."
            )
            self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._placeholder.setStyleSheet(
                "background:#050A10; color:#00AFC8; "
                "border:1px solid #173A48; font-weight:600;"
            )
            self._layout.addWidget(self._placeholder)

    def stop(self):
        """Synchronous shutdown for final application teardown only."""
        self._poll_timer.stop()
        self._parent_sync_timer.stop()
        if getattr(self, "_async_stop_timer", None) is not None:
            self._async_stop_timer.stop()
        process = self._process
        if process is not None:
            pgid = process.pid
            for sig, timeout in (
                (signal.SIGINT, 4.0),
                (signal.SIGTERM, 2.0),
                (signal.SIGKILL, 1.0),
            ):
                if not self._process_group_exists(pgid):
                    break
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    process.poll()
                    if not self._process_group_exists(pgid):
                        break
                    time.sleep(0.05)
            process.poll()
            if self._process_group_exists(pgid):
                raise RuntimeError(
                    f"RViz RenderPanel process group {pgid} is still running."
                )
        self._finish_async_stop()

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
