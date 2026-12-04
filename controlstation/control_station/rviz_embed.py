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

    WINDOW_TITLE = "OpenArmX RViz RenderPanel"
    WINDOW_ID_FILE = "/tmp/openarmx_rviz_renderpanel_host.window_id"
    EMBED_READY_FILE = "/tmp/openarmx_rviz_renderpanel_host.embed_ready"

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
        self._deadline = 0.0

    @property
    def is_running(self):
        return self._process is not None and self._process_group_has_live_members(
            self._process.pid
        )

    @property
    def is_embedded(self):
        return self._verified_embedded

    @staticmethod
    def _process_group_has_live_members(process_group_id):
        if process_group_id is None:
            return False
        try:
            result = subprocess.run(
                ["ps", "-eo", "pgid=,stat="],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(process_group_id, 0)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
        if result.returncode != 0:
            return False
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0].isdigit():
                if int(fields[0]) == process_group_id and not fields[1].startswith("Z"):
                    return True
        return False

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
            "export OPENARMX_RVIZ_EMBED_READY_FILE=/tmp/openarmx_rviz_renderpanel_host.embed_ready && "
            f"export OPENARMX_RVIZ_WIDTH={max(1, round(self.width() * self.devicePixelRatioF()))} && "
            f"export OPENARMX_RVIZ_HEIGHT={max(1, round(self.height() * self.devicePixelRatioF()))} && "
            "export LD_LIBRARY_PATH=\"$(printf '%s' \"$LD_LIBRARY_PATH\" "
            "| tr ':' '\\n' | grep -v '^/snap/' | paste -sd ':' -)\" && "
            "exec ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host"
        )
        log_path = "/tmp/openarmx_rviz_renderpanel_host.log"
        for handshake_path in (self.WINDOW_ID_FILE, self.EMBED_READY_FILE):
            try:
                os.unlink(handshake_path)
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
            self._finish_async_stop()
            return

        if self._window_id is None:
            self._window_id = self._find_host_window()
            if self._window_id is not None:
                result = self._run_x11_command([
                    "xdotool", "windowreparent",
                    hex(self._window_id), hex(self._viewport_window_id),
                ])
                if result is None or result.returncode != 0:
                    self._window_id = None
                    return
                try:
                    with open(self.EMBED_READY_FILE, "w", encoding="ascii") as ready_file:
                        ready_file.write("ready\n")
                except OSError as exc:
                    self.failed.emit(
                        f"Could not complete the RViz embedding handshake: {exc}"
                    )
                    self.stop_async()
                    return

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
                    "3D RENDERER COULD NOT BE EMBEDDED. CHECK THE CONTROL STATION LOG."
                )
            self.failed.emit(message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._window_id is not None:
            self._fit_host_window()

    def stop_async(self):
        """Stop the RViz host without blocking the Control Station UI."""
        self._poll_timer.stop()
        if getattr(self, "_async_stop_timer", None) is not None:
            if self._async_stop_timer.isActive():
                return
        process = self._process
        if process is None:
            self._finish_async_stop()
            return

        self._async_stop_started = time.monotonic()
        self._async_stop_stage = 0
        if self._process_group_has_live_members(process.pid):
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        else:
            self._finish_async_stop()
            return

        if getattr(self, "_async_stop_timer", None) is None:
            self._async_stop_timer = QTimer(self)
            self._async_stop_timer.setInterval(100)
            self._async_stop_timer.timeout.connect(self._poll_async_stop)
        self._async_stop_timer.start()

    def _poll_async_stop(self):
        process = self._process
        if process is None or not self._process_group_has_live_members(process.pid):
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
        for handshake_path in (self.WINDOW_ID_FILE, self.EMBED_READY_FILE):
            try:
                os.unlink(handshake_path)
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
        """Synchronously stop and verify the complete RViz host process group."""
        self._poll_timer.stop()
        if getattr(self, "_async_stop_timer", None) is not None:
            self._async_stop_timer.stop()

        process = self._process
        if process is not None:
            process_group_id = process.pid
            stages = (
                (signal.SIGINT, 4.0),
                (signal.SIGTERM, 2.0),
                (signal.SIGKILL, 2.0),
            )
            for stop_signal, wait_seconds in stages:
                if not self._process_group_has_live_members(process_group_id):
                    break
                try:
                    os.killpg(process_group_id, stop_signal)
                except ProcessLookupError:
                    break

                deadline = time.monotonic() + wait_seconds
                while time.monotonic() < deadline:
                    if process.poll() is None:
                        try:
                            process.wait(timeout=0.05)
                        except subprocess.TimeoutExpired:
                            pass
                    if not self._process_group_has_live_members(process_group_id):
                        break
                    time.sleep(0.05)

            if process.poll() is None:
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass

            if self._process_group_has_live_members(process_group_id):
                raise RuntimeError(
                    "The RViz RenderPanel process group is still running "
                    f"(PGID {process_group_id})."
                )
            if process.poll() is None:
                raise RuntimeError(
                    "The RViz RenderPanel launcher did not exit after group shutdown."
                )

        self._finish_async_stop()

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
