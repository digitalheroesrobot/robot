"""Native Qt camera view for the isolated MegaPose processing process."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal, Qt, QRect
from PySide6.QtGui import QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


class MegaPoseCameraWidget(QWidget):
    """Render shared camera frames in Qt and send ROI/control commands to MegaPose."""
    embedded = Signal()
    failed = Signal(str)
    stopped = Signal()
    LOG_PATH = Path("/tmp/openarmx_megapose_camera.log")
    FRAME_PATH = Path("/tmp/openarmx_megapose_frame.jpg")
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
        self._pixmap = QPixmap()
        self._mtime = 0
        self._announced = False
        self._drag_start = None
        self._drag_end = None
        self._message = "PREPARING MEGAPOSE CAMERA..."
        self._poll = QTimer(self)
        self._poll.setInterval(33)
        self._poll.timeout.connect(self._poll_frame)
        self._health = QTimer(self)
        self._health.setInterval(250)
        self._health.timeout.connect(self._check_process)
        self._stop_deadline = 0.0
        self._stop_stage = 0

    @property
    def is_embedded(self):
        return self._announced

    @property
    def is_running(self):
        return self._process is not None and self._process.poll() is None

    def _send(self, action, **values):
        if not self.is_running or self._process.stdin is None:
            return False
        try:
            self._process.stdin.write((json.dumps({"action": action, **values}) + "\n").encode())
            self._process.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def start(self):
        if self.is_running or not self.isVisible() or self.width() <= 100 or self.height() <= 60:
            return
        script = self.camera_root / "megapose_realsense_integrated.py"
        if not script.is_file():
            self._fail("MegaPose entry point not found: " + str(script))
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
            "echo '[ERROR] Conda was not found; set OPENARMX_CONDA_BASE.' >&2; exit 127; fi; "
            "conda run -n " + self.CONDA_ENV + " --no-capture-output python -u \"" +
            str(script) + "\" --source live --control-station"
        )
        try:
            self.FRAME_PATH.unlink(missing_ok=True)
            self._mtime = 0
            self._pixmap = QPixmap()
            self._stop_deadline = 0.0
            self._stop_stage = 0
            self._log_file = open(self.LOG_PATH, "ab", buffering=0)
            self._process = subprocess.Popen(
                ["/bin/bash", "-lc", command], cwd=str(self.camera_root),
                stdin=subprocess.PIPE, stdout=self._log_file,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self._fail("Could not start MegaPose: " + str(exc))
            return
        self._message = "STARTING REALSENSE AND MEGAPOSE..."
        self._announced = False
        self._poll.start()
        self._health.start()
        self.update()

    def _poll_frame(self):
        try:
            stat = self.FRAME_PATH.stat()
            if stat.st_mtime_ns == self._mtime:
                return
            image = QImage(str(self.FRAME_PATH))
            if image.isNull():
                return
            self._mtime = stat.st_mtime_ns
            self._pixmap = QPixmap.fromImage(image)
            self._message = ""
            if not self._announced:
                self._announced = True
                self.embedded.emit()
            self.update()
        except FileNotFoundError:
            pass

    def _check_process(self):
        process = self._process
        if process is None:
            self._poll.stop()
            self._health.stop()
            return
        if process.poll() is not None:
            self._finish_stop()
            self._message = "MEGAPOSE STOPPED. Press RESTART CAMERA to start again."
            self._pixmap = QPixmap()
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

    def _fail(self, message):
        self._message = "MEGAPOSE CAMERA UNAVAILABLE\n" + message
        self.update()
        self.failed.emit(message)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self._pixmap.isNull():
            pix = self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation)
            ox, oy = (self.width()-pix.width())//2, (self.height()-pix.height())//2
            painter.drawPixmap(ox, oy, pix)
            if self._drag_start is not None and self._drag_end is not None:
                painter.setPen(QPen(Qt.GlobalColor.green, 2))
                painter.drawRect(QRect(self._drag_start, self._drag_end).normalized())
        else:
            painter.setPen(Qt.GlobalColor.cyan)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             self._message or "WAITING FOR CAMERA FRAME...")

    def _image_rect(self):
        if self._pixmap.isNull():
            return QRect()
        scale = min(self.width()/self._pixmap.width(), self.height()/self._pixmap.height())
        w, h = int(self._pixmap.width()*scale), int(self._pixmap.height()*scale)
        return QRect((self.width()-w)//2, (self.height()-h)//2, w, h)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self._pixmap.isNull():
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
                sx, sy = self._pixmap.width()/area.width(), self._pixmap.height()/area.height()
                bbox = [round((rect.x()-area.x())*sx), round((rect.y()-area.y())*sy),
                        round(rect.width()*sx), round(rect.height()*sy)]
                self._send("select", bbox=bbox)
            self._drag_start = self._drag_end = None
            self.update()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_R:
            self._send("reselect")
            self._message = "DRAG A NEW BOUNDING BOX IN THE CAMERA VIEW"
            self.update()
        elif event.key() == Qt.Key.Key_P:
            self._send("pause")
        elif event.key() in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.stop_async()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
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
        self._send("quit")
        self._stop_stage = 0
        self._stop_deadline = time.monotonic() + 6.0
        if not self._health.isActive():
            self._health.start()

    def _finish_stop(self):
        self._poll.stop()
        self._health.stop()
        self._stop_deadline = 0.0
        self._stop_stage = 0
        self._close_log()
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
