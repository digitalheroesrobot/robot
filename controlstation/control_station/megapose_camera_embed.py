"""Embed the isolated MegaPose OpenCV window into the Control Station camera tab."""

import os
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal, Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class MegaPoseCameraWidget(QWidget):
    """Run MegaPose in its Python 3.9 Conda environment and embed its X11 window."""

    embedded = Signal()
    failed = Signal(str)
    stopped = Signal()

    WINDOW_TITLE = "RealSense D435 - SIFT + MegaPose"
    LOG_PATH = Path("/tmp/openarmx_megapose_camera.log")
    EMBED_DEBUG_PATH = Path("/tmp/openarmx_megapose_embed_debug.log")
    CONDA_ENV = os.environ.get("OPENARMX_MEGAPOSE_CONDA_ENV", "megapose")

    @classmethod
    def _debug(cls, message):
        try:
            with cls.EMBED_DEBUG_PATH.open("a", encoding="utf-8") as stream:
                stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
        except OSError:
            pass

    def __init__(self, camera_root, parent=None):
        super().__init__(parent)
        self.camera_root = Path(camera_root).expanduser()
        self.setObjectName("MegaPoseCameraWidget")
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(
            "QWidget#MegaPoseCameraWidget { background:#050A10; "
            "border:0px; padding:0px; margin:0px; }"
        )

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._placeholder = QLabel(
            "PREPARING MEGAPOSE CAMERA..."
        )
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._placeholder.setStyleSheet(
            "background:#050A10; color:#42C7F5; "
            "border:1px solid #173A48; font-weight:600; padding:12px;"
        )
        self._layout.addWidget(self._placeholder)

        self._process = None
        self._log_file = None
        self._window_id = None
        self._viewport_window_id = None
        self._verified_embedded = False
        self._deadline = 0.0
        self._stop_started = 0.0
        self._stop_stage = 0

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._try_embed)

        self._health_timer = QTimer(self)
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._check_process)

        self._stop_timer = QTimer(self)
        self._stop_timer.setInterval(100)
        self._stop_timer.timeout.connect(self._poll_stop)

    @property
    def is_embedded(self):
        return self._verified_embedded

    @property
    def is_running(self):
        process = self._process
        if process is None:
            return False
        return process.poll() is None or self._process_group_exists(process.pid)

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

    def _find_camera_window(self):
        """Find the HighGUI window by its X11 title, as the RViz embedder does."""
        result = self._run_x11_command(
            ["xdotool", "search", "--name", self.WINDOW_TITLE]
        )
        if result is None or result.returncode != 0:
            return None

        # Prefer the newest matching window in case an old window is closing.
        for value in reversed(result.stdout.splitlines()):
            value = value.strip()
            if not value.isdigit():
                continue
            window_id = int(value)
            name = self._run_x11_command(
                ["xdotool", "getwindowname", hex(window_id)]
            )
            if (
                name is not None
                and name.returncode == 0
                and self.WINDOW_TITLE in name.stdout.strip()
            ):
                return window_id
        return None

    def _window_info(self, window_id):
        result = self._run_x11_command(
            ["xwininfo", "-id", hex(window_id)]
        )
        if result is None or result.returncode != 0:
            return None
        import re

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

    def start(self):
        if self.is_running:
            return
        if not self.isVisible() or self.width() <= 100 or self.height() <= 60:
            self._debug(
                f"START_DEFERRED visible={self.isVisible()} "
                f"size={self.width()}x{self.height()}"
            )
            return
        if os.environ.get("XDG_SESSION_TYPE", "x11").lower() != "x11":
            self._fail("MegaPose camera embedding requires an X11 desktop session.")
            return
        if not self.camera_root.is_dir():
            self._fail(f"MegaPose directory not found: {self.camera_root}")
            return

        script_path = self.camera_root / "megapose_realsense_integrated.py"
        if not script_path.is_file():
            self._fail(f"MegaPose entry point not found: {script_path}")
            return

        missing_tools = [
            name for name in ("xdotool", "xwininfo")
            if shutil.which(name) is None
        ]
        if missing_tools:
            self._fail(
                "Missing X11 utilities required for camera embedding: "
                + ", ".join(missing_tools)
            )
            return

        command = (
            "unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH CMAKE_PREFIX_PATH "
            "COLCON_PREFIX_PATH ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION "
            "RMW_IMPLEMENTATION CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL "
            "CONDA_PROMPT_MODIFIER LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH "
            "QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH QT_QPA_FONTDIR GTK_PATH; "
            "if ! command -v conda >/dev/null 2>&1; then "
            "for conda_base in \"${OPENARMX_CONDA_BASE:-}\" "
            "\"$HOME/miniconda3\" \"$HOME/anaconda3\" "
            "\"$HOME/miniforge3\" \"$HOME/mambaforge\" "
            "\"$HOME/.miniconda3\" \"$HOME/.miniforge3\" \"/opt/conda\"; do "
            "if [ -n \"$conda_base\" ] "
            "&& [ -f \"$conda_base/etc/profile.d/conda.sh\" ]; then "
            ". \"$conda_base/etc/profile.d/conda.sh\"; break; fi; done; fi; "
            "if ! command -v conda >/dev/null 2>&1; then "
            "echo '[ERROR] Conda was not found; set OPENARMX_CONDA_BASE.' >&2; "
            "exit 127; fi; "
            f"conda run -n {shlex.quote(self.CONDA_ENV)} --no-capture-output "
            f"python -u {shlex.quote(str(script_path))} --source live"
        )
        try:
            self._log_file = open(self.LOG_PATH, "ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=str(self.camera_root),
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self._fail(f"Could not start the MegaPose process: {exc}")
            return

        self._viewport_window_id = int(self.winId())
        self._debug(
            f"START viewport={hex(self._viewport_window_id)} "
            f"visible={self.isVisible()} size={self.width()}x{self.height()} "
            f"dpr={self.devicePixelRatioF():.2f}"
        )
        viewport_info = self._run_x11_command([
            "xwininfo", "-id", hex(self._viewport_window_id),
        ])
        if viewport_info is None or viewport_info.returncode != 0:
            self._debug(
                "VIEWPORT_INVALID "
                + (viewport_info.stderr.strip() if viewport_info else "xwininfo unavailable")
            )
        else:
            self._debug("VIEWPORT_INFO " + " | ".join(
                line.strip() for line in viewport_info.stdout.splitlines()
                if any(key in line for key in (
                    "Window id:", "Parent window id:", "Width:", "Height:",
                ))
            ))
        self._window_id = None
        self._verified_embedded = False
        self._deadline = time.monotonic() + 300.0
        self._set_placeholder(
            "STARTING MEGAPOSE IN THE 'megapose' CONDA ENVIRONMENT...\n"
            "The camera window will appear here when initialization is complete."
        )
        self._poll_timer.start()

    def _set_placeholder(self, message):
        if self._placeholder is None:
            self._placeholder = QLabel()
            self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._placeholder.setWordWrap(True)
            self._placeholder.setStyleSheet(
                "background:#050A10; color:#42C7F5; "
                "border:1px solid #173A48; font-weight:600; padding:12px;"
            )
            self._layout.addWidget(self._placeholder)
        self._placeholder.setText(message)

    def _check_process(self):
        if self.is_running:
            return
        self._health_timer.stop()
        self._verified_embedded = False
        self._window_id = None
        self._close_log()
        self._set_placeholder(
            "MEGAPOSE CAMERA STOPPED.\n"
            "Press RESTART CAMERA to initialize the camera again."
        )
        self.stopped.emit()

    def _fail(self, message):
        self._poll_timer.stop()
        self._set_placeholder(
            "MEGAPOSE CAMERA UNAVAILABLE\n"
            + message
            + f"\nLog: {self.LOG_PATH}"
        )
        self.failed.emit(message)

    def _fit_camera_window(self):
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
            self._close_log()
            self._fail(
                "MegaPose exited before its camera window became available."
            )
            return

        if self._window_id is None:
            self._window_id = self._find_camera_window()

        if self._window_id is not None:
            info = self._window_info(self._window_id)
            if info is None:
                # The window may have been recreated during OpenCV initialization.
                self._window_id = None
            else:
                # Reparent on every poll until the X11 parent is verified. This
                # mirrors the proven RViz embedding sequence and recovers from
                # transient window-manager reparenting during HighGUI startup.
                current_viewport = int(self.winId())
                if current_viewport != self._viewport_window_id:
                    self._debug(
                        f"VIEWPORT_CHANGED old={hex(self._viewport_window_id)} "
                        f"new={hex(current_viewport)}"
                    )
                    self._viewport_window_id = current_viewport

                if info["parent"] != self._viewport_window_id:
                    # Unmap before reparenting so the window manager cannot keep
                    # the HighGUI top-level window inside its decoration frame.
                    unmap = self._run_x11_command([
                        "xdotool", "windowunmap", hex(self._window_id),
                    ])
                    reparent = self._run_x11_command([
                        "xdotool", "windowreparent",
                        hex(self._window_id), hex(self._viewport_window_id),
                    ])
                    mapped = self._run_x11_command([
                        "xdotool", "windowmap", hex(self._window_id),
                    ])
                    if (
                        unmap is None or unmap.returncode != 0
                        or reparent is None or reparent.returncode != 0
                        or mapped is None or mapped.returncode != 0
                    ):
                        self._debug(
                            f"REPARENT_FAILED window={hex(self._window_id)} "
                            f"viewport={hex(self._viewport_window_id)} "
                            f"unmap={None if unmap is None else (unmap.returncode, unmap.stderr.strip())} "
                            f"reparent={None if reparent is None else (reparent.returncode, reparent.stderr.strip())} "
                            f"map={None if mapped is None else (mapped.returncode, mapped.stderr.strip())}"
                        )
                    else:
                        self._debug(
                            f"REPARENT_SENT window={hex(self._window_id)} "
                            f"viewport={hex(self._viewport_window_id)} "
                            f"previous_parent={hex(info['parent'])}"
                        )

                self._fit_camera_window()
                info = self._window_info(self._window_id)
                expected_width = max(
                    1, round(self.width() * self.devicePixelRatioF()) - 4
                )
                expected_height = max(
                    1, round(self.height() * self.devicePixelRatioF()) - 4
                )
                if (
                    info is not None
                    and info["parent"] == self._viewport_window_id
                    and info["width"] >= expected_width
                    and info["height"] >= expected_height
                ):
                    self._debug(
                        f"EMBED_VERIFIED window={hex(self._window_id)} "
                        f"parent={hex(info['parent'])} "
                        f"size={info['width']}x{info['height']}"
                    )
                    self._verified_embedded = True
                    self._poll_timer.stop()
                    if self._placeholder is not None:
                        self._layout.removeWidget(self._placeholder)
                        self._placeholder.hide()
                        self._placeholder.deleteLater()
                        self._placeholder = None
                    self._run_x11_command([
                        "xdotool", "windowraise", hex(self._window_id)
                    ])
                    self._health_timer.start()
                    if self.isVisible():
                        self._run_x11_command([
                            "xdotool", "windowfocus", hex(self._window_id)
                        ])
                        self.setFocus(Qt.FocusReason.OtherFocusReason)
                    self.embedded.emit()
                    return

        if time.monotonic() >= self._deadline:
            self._poll_timer.stop()
            info = (
                self._window_info(self._window_id)
                if self._window_id is not None else None
            )
            detail = (
                f"window={hex(self._window_id)}, "
                f"parent={hex(info['parent'])}, "
                f"expected={hex(self._viewport_window_id)}"
                if info is not None and self._window_id is not None
                else "the titled MegaPose X11 window was not found"
            )
            self._debug(f"EMBED_TIMEOUT {detail}")
            self._fail(
                "The MegaPose OpenCV window could not be embedded in the "
                f"Control Station camera view ({detail})."
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._window_id is not None:
            self._fit_camera_window()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.is_running:
            QTimer.singleShot(150, self.start)
        if self._window_id is not None:
            QTimer.singleShot(50, self._fit_camera_window)
            QTimer.singleShot(
                80,
                lambda: self._run_x11_command([
                    "xdotool", "windowfocus", hex(self._window_id)
                ]) if self._window_id is not None else None,
            )

    def stop(self):
        """Stop only the MegaPose process group; never signal ROS or robot processes."""
        self._poll_timer.stop()
        self._health_timer.stop()
        self._stop_timer.stop()
        process = self._process
        if process is None:
            self._close_log()
            return

        process.poll()
        if self._process_group_exists(process.pid):
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass

            deadline = time.monotonic() + 2.0
            while self._process_group_exists(process.pid) and time.monotonic() < deadline:
                time.sleep(0.05)

            if self._process_group_exists(process.pid):
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 1.0
                while self._process_group_exists(process.pid) and time.monotonic() < deadline:
                    time.sleep(0.05)

            if self._process_group_exists(process.pid):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        self._finish_stop()

    def stop_async(self):
        """Request a non-blocking stop while the UI is still running."""
        self._poll_timer.stop()
        self._health_timer.stop()
        process = self._process
        if process is None:
            self._finish_stop()
            return
        if not self._process_group_exists(process.pid):
            self._finish_stop()
            return
        self._stop_started = time.monotonic()
        self._stop_stage = 0
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        self._stop_timer.start()

    def _poll_stop(self):
        process = self._process
        if process is None or not self._process_group_exists(process.pid):
            self._stop_timer.stop()
            self._finish_stop()
            return

        elapsed = time.monotonic() - self._stop_started
        if elapsed >= 5.0 and self._stop_stage < 2:
            self._stop_stage = 2
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif elapsed >= 3.0 and self._stop_stage < 1:
            self._stop_stage = 1
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def _finish_stop(self):
        self._stop_timer.stop()
        self._health_timer.stop()
        self._close_log()
        self._verified_embedded = False
        self._window_id = None
        self.stopped.emit()

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
