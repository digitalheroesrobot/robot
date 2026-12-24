"""Native Qt camera view for the isolated MegaPose processing process."""
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal, Qt, QRect
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget, QPushButton


class MegaPoseCameraWidget(QWidget):
    """Render shared camera frames in Qt and send ROI/control commands to MegaPose."""
    embedded = Signal()
    failed = Signal(str)
    stopped = Signal()
    log_output = Signal(str)
    pose_updated = Signal(dict)
    LOG_PATH = Path("/tmp/openarmx_megapose_camera.log")
    FRAME_PATH = Path("/tmp/openarmx_megapose_frame.jpg")
    POSE_PATH = Path("/tmp/openarmx_megapose_pose.json")
    LOCK_PATH = Path("/tmp/openarmx_megapose_camera.lock")
    CONDA_ENV = os.environ.get("OPENARMX_MEGAPOSE_CONDA_ENV", "megapose")

    def __init__(self, camera_root, parent=None):
        super().__init__(parent)
        self.camera_root = Path(camera_root).expanduser()
        self.setObjectName("MegaPoseCameraWidget")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(240, 180)
        self.setStyleSheet("QWidget#MegaPoseCameraWidget { background:#050A10; border:0; }")
        self._process = None
        self._log_file = None
        self._camera_lock_file = None
        self._pixmap = QPixmap()
        self._mtime = 0
        self._pose = None
        self._pose_alert_active = False
        self._pose_alert_visible = False
        self._pose_alert_blink = QTimer(self)
        self._pose_alert_blink.setInterval(100)
        self._pose_alert_blink.timeout.connect(self._toggle_pose_alert_visibility)
        self._pose_mtime = 0
        self._last_pose_terminal_time = 0.0
        self._announced = False
        self._drag_start = None
        self._drag_end = None
        self._pending_bbox = None
        self._selection_active = False
        self._message = ""
        self._poll = QTimer(self)
        self._poll.setInterval(33)
        self._poll.timeout.connect(self._poll_frame)
        self._health = QTimer(self)
        self._health.setInterval(250)
        self._health.timeout.connect(self._check_process)
        self._stop_deadline = 0.0
        self._stop_stage = 0
        self._log_start_offset = 0
        self._log_read_offset = None
        self.last_stop_was_camera_disconnect = False
        self.last_stop_was_unexpected = False
        self._stop_requested = False
        self.retry_button = QPushButton("↻", self)
        self.retry_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_button.setFixedSize(76, 76)
        self.retry_button.setToolTip("Reconnect camera")
        self.retry_button.setStyleSheet(
            "QPushButton { color:#55E6D2; background:rgba(5, 18, 26, 175); "
            "border:1px solid rgba(85, 230, 210, 150); border-radius:38px; "
            "font-size:54px; font-weight:400; padding:0; }"
            "QPushButton:hover { background:rgba(15, 55, 65, 210); "
            "border:2px solid #55E6D2; }"
            "QPushButton:pressed { background:rgba(25, 75, 80, 225); }"
        )
        self.retry_button.clicked.connect(self._retry_camera)
        self.retry_button.hide()

    @property
    def is_embedded(self):
        return self._announced

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    def _write_history(self, message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}\\n"
        try:
            with self.LOG_PATH.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
        except OSError:
            pass
        self.log_output.emit(line)

    def _center_retry_button(self):
        self.retry_button.move(
            (self.width() - self.retry_button.width()) // 2,
            (self.height() - self.retry_button.height()) // 2,
        )

    def _retry_camera(self):
        self._write_history("RETRY BUTTON PRESSED; attempting camera and MegaPose restart.")
        self.retry_button.hide()
        self._message = "STARTING REALSENSE AND MEGAPOSE..."
        self._pixmap = QPixmap()
        self.update()
        QTimer.singleShot(0, self.start)

    def _send(self, action, **values):
        if not self.is_running or self._process.stdin is None:
            return False
        try:
            self._process.stdin.write((json.dumps({"action": action, **values}) + "\n").encode())
            self._process.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def begin_selection(self):
        """Start ROI selection, equivalent to the Space key."""
        if not self._selection_active:
            self._selection_active = True
            self._pending_bbox = None
            self._drag_start = self._drag_end = None
            sent = self._send("begin_select")
            self._message = "DRAG TO SELECT THE TARGET, THEN PRESS ENTER."
            self.setFocus()
            self.update()
            return sent
        return True

    def confirm_selection(self):
        """Confirm the pending ROI, equivalent to the Enter key."""
        if not self._selection_active or self._pending_bbox is None:
            self._message = "DRAG A TARGET REGION BEFORE PRESSING ENTER."
            self.update()
            return False
        sent = self._send("select", bbox=self._pending_bbox)
        if sent:
            self._selection_active = False
            self._pending_bbox = None
            self._message = "TARGET POSITION CONFIRMED. INITIALIZING SIFT / MEGAPOSE."
            self.update()
        return sent

    def reselect(self):
        """Reset the ROI and request a new target, equivalent to the R key."""
        self._selection_active = True
        self._pending_bbox = None
        self._drag_start = self._drag_end = None
        sent = self._send("reselect")
        self._message = "DRAG A NEW TARGET REGION, THEN PRESS ENTER."
        self.setFocus()
        self.update()
        return sent

    def _acquire_camera_lock(self):
        if self._camera_lock_file is not None:
            return True
        lock_file = None
        try:
            lock_file = self.LOCK_PATH.open("a+")
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if lock_file is not None:
                lock_file.close()
            self._fail("Another Control Station instance already owns the MegaPose camera.")
            return False
        except OSError as exc:
            if lock_file is not None:
                lock_file.close()
            self._fail("Could not acquire the MegaPose camera lock: " + str(exc))
            return False
        self._camera_lock_file = lock_file
        return True

    def _release_camera_lock(self):
        lock_file = self._camera_lock_file
        self._camera_lock_file = None
        if lock_file is not None:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                lock_file.close()
            except OSError:
                pass

    def start(self):
        if self.is_running:
            self._write_history("START SKIPPED: MegaPose process is already running.")
            return
        if not self.isVisible() or self.width() <= 100 or self.height() <= 60:
            self._write_history(
                f"START DEFERRED: widget not ready (visible={self.isVisible()}, "
                f"size={self.width()}x{self.height()})."
            )
            return
        self._write_history(
            f"START REQUESTED: camera_root={self.camera_root}, "
            f"python={os.environ.get('OPENARMX_MEGAPOSE_PYTHON', 'default')}"
        )
        script = self.camera_root / "megapose_realsense_integrated.py"
        if not script.is_file():
            self._fail("MegaPose entry point not found: " + str(script))
            return
        python_path = Path(os.environ.get(
            "OPENARMX_MEGAPOSE_PYTHON",
            str(Path.home() / "miniconda3" / "envs" / self.CONDA_ENV / "bin" / "python"),
        )).expanduser()
        if not python_path.is_file() or not os.access(python_path, os.X_OK):
            self._fail(
                "MegaPose Python interpreter not found or not executable: "
                + str(python_path)
                + ". Set OPENARMX_MEGAPOSE_PYTHON to the environment interpreter."
            )
            return
        if not self._acquire_camera_lock():
            return
        try:
            self.FRAME_PATH.unlink(missing_ok=True)
            self.POSE_PATH.unlink(missing_ok=True)
            self._pose = None
            self._pose_mtime = 0
            self._last_pose_terminal_time = 0.0
            self._mtime = 0
            self._pixmap = QPixmap()
            self._stop_deadline = 0.0
            self._stop_stage = 0
            self._log_file = open(self.LOG_PATH, "ab", buffering=0)
            self._log_start_offset = self._log_file.tell()
            self._log_read_offset = self._log_start_offset
            self.last_stop_was_camera_disconnect = False
            self.last_stop_was_unexpected = False
            self._stop_requested = False
            # Panda3D requires an explicit CUDA device selection. Preserve an
            # existing selection, and default to the first visible GPU.
            megapose_env = os.environ.copy()
            if not megapose_env.get("CUDA_VISIBLE_DEVICES"):
                megapose_env["CUDA_VISIBLE_DEVICES"] = "0"

            # The installed MegaPose package may be imported from the colcon
            # build tree, so its inferred PROJECT_ROOT is not the source data
            # directory. Point it explicitly at the workspace-local dataset.
            data_dir = Path(
                megapose_env.get(
                    "MEGAPOSE_DATA_DIR",
                    str(self.camera_root / "local_data"),
                )
            ).expanduser().resolve()
            if not data_dir.is_dir():
                self._log_read_offset = None
                self._close_log()
                self._release_camera_lock()
                self._fail(
                    "MegaPose data directory not found: "
                    + str(data_dir)
                    + ". Check the local_data directory."
                )
                return
            megapose_env["MEGAPOSE_DATA_DIR"] = str(data_dir)
            megapose_env["CONDA_PREFIX"] = str(python_path.parent.parent)

            self._process = subprocess.Popen(
                [
                    str(python_path), "-u", str(script),
                    "--source", "live", "--control-station",
                ],
                cwd=str(self.camera_root),
                env=megapose_env,
                stdin=subprocess.PIPE,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(self._camera_lock_file.fileno(),),
            )
        except OSError as exc:
            self._log_read_offset = None
            self._close_log()
            self._release_camera_lock()
            self._fail("Could not start MegaPose: " + str(exc))
            return
        self.log_output.emit(
            f"===== MEGAPOSE STARTED (PID {self._process.pid}) =====\n"
        )
        self._message = ""
        self.retry_button.hide()
        self._announced = False
        self._poll.start()
        self._health.start()
        self.update()

    def _poll_frame(self):
        try:
            stat = self.FRAME_PATH.stat()
            if stat.st_mtime_ns != self._mtime:
                image = QImage(str(self.FRAME_PATH))
                if not image.isNull():
                    self._mtime = stat.st_mtime_ns
                    self._pixmap = QPixmap.fromImage(image)
                    if self._message.startswith("STARTING "):
                        self._message = ""
                    if not self._announced:
                        self._announced = True
                        self._write_history(
                            f"FIRST CAMERA FRAME DISPLAYED: {image.width()}x{image.height()}."
                        )
                        self.embedded.emit()
                    self.update()
        except FileNotFoundError:
            if self.is_running and not self._announced:
                pass
        except OSError as exc:
            self._write_history("FRAME READ ERROR: " + str(exc))
        try:
            pose_stat = self.POSE_PATH.stat()
            if pose_stat.st_mtime_ns != self._pose_mtime:
                with self.POSE_PATH.open("r", encoding="utf-8") as stream:
                    pose = json.load(stream)
                required = ("x", "y", "z", "roll", "pitch", "yaw")
                if all(key in pose for key in required):
                    self._pose = {key: float(pose[key]) for key in required}
                    self._pose["sequence"] = pose.get("sequence")
                    self._pose["object_id"] = pose.get("object_id")
                    hook_correction = pose.get("hook_correction_deg")
                    self._pose["hook_correction_deg"] = (
                        float(hook_correction)
                        if hook_correction is not None else None
                    )
                    self._pose["quaternion"] = pose.get("quaternion")
                    self._pose["delta_roll"] = pose.get("delta_roll")
                    self._pose["delta_pitch"] = pose.get("delta_pitch")
                    self._pose["delta_yaw"] = pose.get("delta_yaw")
                    self._pose["orientation_ready"] = (
                        pose.get("orientation_ready") is True
                    )
                    self._pose_mtime = pose_stat.st_mtime_ns
                    now = time.monotonic()
                    position = [float(pose[key]) for key in ("x", "y", "z")]
                    quaternion = [float(value) for value in pose["quaternion"]]
                    if len(quaternion) == 4:
                        self._pose["timestamp"] = float(pose["timestamp"])
                        self._pose["monotonic_timestamp"] = float(
                            pose["monotonic_timestamp"]
                        )
                        # Remove the startup banner after the first valid pose arrives.
                        # The banner occupies the bottom of the camera image and hides dRPY.
                        if self._message.startswith("TARGET POSITION CONFIRMED."):
                            self._message = ""
                        velocity = pose.get("velocity")
                        if isinstance(velocity, (list, tuple)) and len(velocity) == 3:
                            velocity = [float(value) for value in velocity]
                            self._pose["velocity"] = velocity
                            self._pose["velocity_valid"] = (
                                pose.get("velocity_valid") is True
                            )
                        self.pose_updated.emit(dict(self._pose))
                        if (
                            isinstance(velocity, (list, tuple))
                            and len(velocity) == 3
                            and now - self._last_pose_terminal_time >= 0.5
                        ):
                            self.log_output.emit(
                                "POSE "
                                f"sequence={pose.get('sequence')} "
                                f"position_m=({position[0]:+.5f}, {position[1]:+.5f}, {position[2]:+.5f}) "
                                f"quaternion_xyzw=({quaternion[0]:+.6f}, {quaternion[1]:+.6f}, "
                                f"{quaternion[2]:+.6f}, {quaternion[3]:+.6f}) "
                                f"velocity_mps=({velocity[0]:+.5f}, {velocity[1]:+.5f}, "
                                f"{velocity[2]:+.5f}) "
                                f"velocity_valid={bool(pose.get('velocity_valid'))}\n"
                            )
                            self._last_pose_terminal_time = now
                    self.update()
        except (FileNotFoundError, OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass

    def _forward_log_output(self):
        """Forward newly written MegaPose log bytes to the dedicated UI terminal."""
        if self._log_read_offset is None:
            return
        try:
            with self.LOG_PATH.open("rb") as stream:
                stream.seek(self._log_read_offset)
                chunk = stream.read(65536)
                if not chunk:
                    return
                self._log_read_offset += len(chunk)
            self.log_output.emit(chunk.decode("utf-8", errors="replace"))
        except OSError:
            return

    def _check_process(self):
        self._forward_log_output()
        process = self._process
        if process is None:
            self._poll.stop()
            self._health.stop()
            return
        if process.poll() is not None:
            exit_code = process.returncode
            self.last_stop_was_unexpected = not self._stop_requested
            self.last_stop_was_camera_disconnect = self._detect_camera_disconnect()
            self._write_history(
                f"MEGAPOSE PROCESS EXITED: exit_code={exit_code}; "
                f"unexpected={self.last_stop_was_unexpected}; "
                f"camera_disconnect_signature={self.last_stop_was_camera_disconnect}."
            )
            self._finish_stop()
            self._message = ""
            self._pixmap = QPixmap()
            if self.last_stop_was_unexpected:
                self.retry_button.show()
                self.retry_button.raise_()
                self._center_retry_button()
            else:
                self.retry_button.hide()
            self.update()
            return
        if self._stop_deadline and time.monotonic() >= self._stop_deadline:
            try:
                if self._stop_stage == 0:
                    os.killpg(process.pid, signal.SIGTERM)
                    self._stop_stage = 1
                    self._stop_deadline = time.monotonic() + 2.0
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                    self._stop_deadline = 0.0
            except ProcessLookupError:
                self._stop_deadline = time.monotonic() + 0.1

    def _detect_camera_disconnect(self):
        if self._stop_requested:
            return False
        try:
            with self.LOG_PATH.open("rb") as stream:
                stream.seek(self._log_start_offset)
                recent_log = stream.read().decode("utf-8", errors="replace").lower()
        except OSError:
            return False
        camera_errors = (
            "frame didn't arrive",
            "no device connected",
            "uvc control",
            "uvcioc_ctrl_query",
            "failed to set uvc",
            "failed to query (set_cur) uvc",
            "frame didn't arrive within",
            "frame did not arrive",
            "failed to set power state",
            "no device connected",
            "device disconnected",
            "xioctl",
        )
        return any(error in recent_log for error in camera_errors)

    def _fail(self, message):
        self._write_history("STARTUP / CAMERA ERROR: " + str(message))
        self._message = ""
        self._pixmap = QPixmap()
        self.retry_button.show()
        self.retry_button.raise_()
        self._center_retry_button()
        self.update()
        self.failed.emit(message)

    def set_pose_alert_active(self, active):
        active = bool(active)
        if self._pose_alert_active == active:
            return
        self._pose_alert_active = active
        if active:
            self._pose_alert_visible = True
            self._pose_alert_blink.start()
        else:
            self._pose_alert_blink.stop()
            self._pose_alert_visible = False
        self.update()

    def _toggle_pose_alert_visibility(self):
        if not self._pose_alert_active:
            self._pose_alert_blink.stop()
            self._pose_alert_visible = False
            return
        self._pose_alert_visible = not self._pose_alert_visible
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self._pixmap.isNull():
            aspect_mode = (
                Qt.AspectRatioMode.KeepAspectRatioByExpanding
                if self.property("admin_fill_camera")
                else Qt.AspectRatioMode.KeepAspectRatio
            )
            pix = self._pixmap.scaled(
                self.size(), aspect_mode, Qt.TransformationMode.SmoothTransformation
            )
            if self.property("admin_fill_camera"):
                source_x = max(0, (pix.width() - self.width()) // 2)
                source_y = max(0, (pix.height() - self.height()) // 2)
                painter.drawPixmap(
                    self.rect(), pix,
                    QRect(source_x, source_y, self.width(), self.height())
                )
                ox = oy = 0
            else:
                ox, oy = (self.width()-pix.width())//2, (self.height()-pix.height())//2
                painter.drawPixmap(ox, oy, pix)
            if self._message:
                banner = QRect(
                    8,
                    max(0, self.height() - 42),
                    max(0, self.width() - 16),
                    34,
                )
                painter.fillRect(banner, Qt.GlobalColor.black)
                painter.setPen(Qt.GlobalColor.cyan)
                painter.drawText(banner.adjusted(8, 0, -8, 0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    self._message)
            if self._pending_bbox is not None:
                scaled_pixmap, source_x, source_y = self._display_geometry()
                if not scaled_pixmap.isNull():
                    sx = scaled_pixmap.width() / self._pixmap.width()
                    sy = scaled_pixmap.height() / self._pixmap.height()
                    x, y, w, h = self._pending_bbox
                    preview_rect = QRect(
                        round(x * sx - source_x),
                        round(y * sy - source_y),
                        round(w * sx),
                        round(h * sy),
                    ).intersected(self.rect())
                    painter.setPen(QPen(Qt.GlobalColor.green, 2))
                    painter.drawRect(preview_rect)
            if self._drag_start is not None and self._drag_end is not None:
                painter.setPen(QPen(Qt.GlobalColor.green, 2))
                painter.drawRect(QRect(self._drag_start, self._drag_end).normalized())
        if self._pose_alert_active and self._pose_alert_visible:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#B00020"), 5))
            painter.drawRect(self.rect().adjusted(2, 2, -3, -3))

    def _display_geometry(self):
        if self._pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
            return QPixmap(), 0, 0
        pix = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        source_x = max(0, (pix.width() - self.width()) // 2)
        source_y = max(0, (pix.height() - self.height()) // 2)
        return pix, source_x, source_y

    def _image_rect(self):
        if self._pixmap.isNull():
            return QRect()
        return self.rect()

    def mousePressEvent(self, event):
        self.setFocus()
        if event.button() == Qt.MouseButton.LeftButton and self._selection_active and not self._pixmap.isNull():
            self._drag_start = event.position().toPoint()
            self._drag_end = self._drag_start
            self.update()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            self._drag_end = event.position().toPoint()
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            rect = QRect(self._drag_start, event.position().toPoint()).normalized()
            area = self._image_rect()
            rect = rect.intersected(area)
            if rect.width() >= 5 and rect.height() >= 5 and not area.isEmpty():
                scaled_pixmap, source_x, source_y = self._display_geometry()
                if scaled_pixmap.isNull():
                    return
                sx = self._pixmap.width() / scaled_pixmap.width()
                sy = self._pixmap.height() / scaled_pixmap.height()
                self._pending_bbox = [
                    max(0, round((rect.x() + source_x) * sx)),
                    max(0, round((rect.y() + source_y) * sy)),
                    round(rect.width() * sx),
                    round(rect.height() * sy),
                ]
                self._message = "ROI READY. Press ENTER to confirm or ESC to cancel."
            self._drag_start = self._drag_end = None
            self.update()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.begin_selection()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.confirm_selection()
        elif event.key() == Qt.Key.Key_R:
            self.reselect()
        elif event.key() == Qt.Key.Key_P:
            self._send("pause")
        elif event.key() == Qt.Key.Key_Escape:
            if self._selection_active:
                self._send("cancel_select")
                self._selection_active = False
                self._pending_bbox = None
                self._drag_start = self._drag_end = None
                self._message = "SELECTION CANCELED."
                self.update()
        elif event.key() == Qt.Key.Key_Q:
            self.stop_async()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._center_retry_button()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.is_running:
            QTimer.singleShot(150, self.start)

    def stop(self):
        self.stop_async()
        process = self._process
        if process is not None:
            try:
                process.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self._finish_stop()

    def stop_async(self):
        process = self._process
        if process is None or process.poll() is not None:
            self._finish_stop()
            return
        if self._stop_deadline:
            return
        self._stop_requested = True
        self._send("quit")
        self._stop_stage = 0
        self._stop_deadline = time.monotonic() + 6.0
        if not self._health.isActive():
            self._health.start()

    def _finish_stop(self):
        self._forward_log_output()
        self._log_read_offset = None
        self.log_output.emit("===== MEGAPOSE PROCESS STOPPED =====\n")
        self._poll.stop()
        self._health.stop()
        self._stop_deadline = 0.0
        self._stop_stage = 0
        self._close_log()
        self._release_camera_lock()
        self._process = None
        self._announced = False
        self._drag_start = None
        self._drag_end = None
        self.stopped.emit()

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
