"""Isolated three-robot RViz simulation tab for the painting application."""

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ThreeRobotSimulationWidget(QWidget):
    """Run the existing three-robot simulation in a private ROS domain."""

    failed = Signal(str)
    rviz_ready = Signal()
    simulation_started = Signal()

    WINDOW_TITLE = "OpenArmX RViz RenderPanel Test"

    def __init__(self, workspace_root: Path, parent=None):
        super().__init__(parent)
        self.workspace_root = Path(workspace_root).resolve()
        self.simulation_script = (
            self.workspace_root
            / "openarmx_ros2"
            / "openarmx_bimanual_moveit_config"
            / "run_bimanual_moveit_sim.sh"
        )

        self._simulation_process = None
        self._rviz_process = None
        self._world_stl_bridge_process = None
        self._reachability_map_process = None
        self._robot_base_tf_monitor_process = None
        self._robot_base_tf_path = None
        self._bridge_log_file = None
        self._log_terminal_process = None
        self._log_file = None
        self._runtime_dir = None
        self._simulation_log_path = None
        self._rviz_log_path = None
        self._window_id = None
        self._viewport_window_id = None
        self._domain_id = None
        self._embed_deadline = 0.0
        self._host_start_timer = QTimer(self)
        self._host_start_timer.setSingleShot(True)
        self._host_start_timer.timeout.connect(self._start_rviz_host)
        self._embed_timer = QTimer(self)
        self._embed_timer.setInterval(250)
        self._embed_timer.timeout.connect(self._try_embed)
        self._reachability_start_timer = QTimer(self)
        self._reachability_start_timer.setSingleShot(True)
        self._reachability_start_timer.timeout.connect(
            self._start_reachability_map_publisher
        )

        self.setObjectName("ThreeRobotSimulationWidget")
        self.setStyleSheet(
            "QWidget#ThreeRobotSimulationWidget { background:#07111A; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        toolbar = QFrame()
        toolbar.setStyleSheet(
            "QFrame { background:#10212C; border-bottom:1px solid #294555; }"
            "QLabel { color:#D8E5ED; font-weight:700; }"
            "QPushButton { background:#183849; color:#EAF7FC; "
            "border:1px solid #376276; border-radius:5px; "
            "padding:7px 14px; font-weight:800; min-height:30px; }"
            "QPushButton:hover { border-color:#00DDF5; }"
            "QPushButton:disabled { color:#60717D; background:#17232C; }"
        )
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(12, 8, 12, 8)
        toolbar_layout.setSpacing(10)
        self._toolbar_layout = toolbar_layout

        self.start_button = QPushButton("START 3-ROBOT SIMULATION")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("STOP")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.status_label = QLabel("SIMULATION STOPPED")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        toolbar_layout.addWidget(self.start_button)
        toolbar_layout.addWidget(self.stop_button)
        toolbar_layout.addStretch(1)
        toolbar_layout.addWidget(self.status_label)
        root.addWidget(toolbar)

        self.viewport = QWidget()
        self.viewport.setObjectName("ThreeRobotRvizViewport")
        self.viewport.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.viewport.setStyleSheet(
            "QWidget#ThreeRobotRvizViewport { background:#050A10; }"
        )
        root.addWidget(self.viewport, 1)

        self._show_placeholder(
            "START THE SIMULATION TO DISPLAY ROBOT 1, ROBOT 2 AND ROBOT 3."
        )


    def add_world_x_control(self, label, field):
        """Place the original World-X editor in this simulation toolbar."""
        self._toolbar_layout.insertWidget(2, label)
        self._toolbar_layout.insertWidget(3, field)
        label.setStyleSheet("color:#D8E5ED; font-weight:700;")
        field.setMinimumWidth(130)
        field.setToolTip("Move the loaded STL object along the World X axis.")

    @staticmethod
    def _process_group_exists(process):
        if process is None:
            return False
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    @property
    def is_running(self):
        return (
            self._simulation_process is not None
            and self._simulation_process.poll() is None
        )

    def _set_status(self, message):
        self.status_label.setText(message)

    def _show_placeholder(self, message):
        if not hasattr(self, "_placeholder") or self._placeholder is None:
            self._placeholder = QLabel()
            self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._placeholder.setWordWrap(True)
            self._placeholder.setStyleSheet(
                "background:#050A10; color:#00AFC8; "
                "border:1px solid #173A48; font-weight:700; padding:20px;"
            )
            self._placeholder.setParent(self.viewport)
            layout = self.viewport.layout()
            if layout is None:
                layout = QVBoxLayout(self.viewport)
                layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self._placeholder)
        self._placeholder.setText(message)
        self._placeholder.show()

    def start(self):
        if self.is_running or self._process_group_exists(self._simulation_process):
            return
        if os.environ.get("XDG_SESSION_TYPE", "x11").lower() != "x11":
            self.failed.emit("RViz window embedding requires an X11 desktop session.")
            self._set_status("X11 SESSION REQUIRED")
            return
        if not shutil.which("xdotool") or not shutil.which("xwininfo"):
            self.failed.emit("Install xdotool and x11-utils before starting the simulation.")
            self._set_status("X11 TOOLS MISSING")
            return

        ros_setup = Path("/opt/ros/humble/setup.bash")
        workspace_setup = self.workspace_root / "install" / "setup.bash"
        if not ros_setup.is_file() or not workspace_setup.is_file():
            self.failed.emit(
                "ROS 2 Humble or the workspace install/setup.bash was not found."
            )
            self._set_status("ROS WORKSPACE NOT READY")
            return
        if not self.simulation_script.is_file():
            self.failed.emit(
                f"Three-robot simulation script not found: {self.simulation_script}"
            )
            self._set_status("SIMULATION SCRIPT NOT FOUND")
            return

        self._runtime_dir = Path(
            tempfile.mkdtemp(prefix="openarmx-painting-three-robot-")
        )
        self._window_id_file = self._runtime_dir / "rviz-window-id"
        self._simulation_log_path = self._runtime_dir / "simulation.log"
        self._robot_base_tf_path = self._runtime_dir / "robot_base_transforms.json"
        self._rviz_log_path = self._runtime_dir / "rviz.log"
        self._rviz_log_path.touch()
        self._domain_id = 136

        command = (
            f"source {self._quote(ros_setup)} && "
            f"source {self._quote(workspace_setup)} && "
            f"export ROS_DOMAIN_ID={self._domain_id} && "
            "export OPENARMX_EMBEDDED_RVIZ=1 && "
            f"cd {self._quote(self.simulation_script.parent)} && "
            f"exec bash {self._quote(self.simulation_script)}"
        )

        try:
            self._log_file = open(self._simulation_log_path, "ab", buffering=0)
            self._open_log_terminal()
            self._simulation_process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            self._cleanup_runtime_dir()
            self.failed.emit(f"Could not start the three-robot simulation: {exc}")
            self._set_status("SIMULATION START FAILED")
            return

        # Start TF monitoring as soon as the simulation process exists.
        # Do not couple the 3D Object View data feed to successful RViz/X11
        # embedding: the World STL bridge can be used independently of that UI.
        # The monitor waits for the three TF frames while the robot stack starts.
        self._start_robot_base_tf_monitor()
        self.simulation_started.emit()

        self._viewport_window_id = int(self.viewport.winId())
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._set_status(f"STARTING ROBOT 1 / 2 / 3  |  ROS DOMAIN {self._domain_id}")
        self._show_placeholder(
            "STARTING THE THREE INDEPENDENT ROBOT SIMULATION STACKS..."
        )
        # The existing launch script starts Robot 2 and Robot 3 first, then Robot 1.
        self._host_start_timer.start(9000)

    def _open_log_terminal(self):
        """Open a dedicated terminal that follows all three-robot diagnostics."""
        terminal = shutil.which("gnome-terminal")
        if terminal is None:
            terminal = shutil.which("xterm")
        if terminal is None:
            terminal = shutil.which("x-terminal-emulator")
        if terminal is None:
            self.failed.emit(
                "No terminal emulator found. Install xterm or gnome-terminal "
                "to view three-robot diagnostics."
            )
            return
        log_path = self._simulation_log_path
        rviz_log_path = self._rviz_log_path
        tail_command = (
            "printf '\\n=== 3-ROBOT SIMULATION + RVIZ + WORLD STL DIAGNOSTICS ===\\n'; "
            f"printf 'Simulation log: %s\\nRViz log: %s\\n\\n' "
            f"{self._quote(log_path)} {self._quote(rviz_log_path)}; "
            f"tail -n 100 -F {self._quote(log_path)} {self._quote(rviz_log_path)}"
        )
        try:
            if Path(terminal).name == "gnome-terminal":
                args = [terminal, "--title=3-ROBOT SIMULATION LOG",
                        "--", "bash", "-lc", tail_command]
            elif Path(terminal).name == "xterm":
                args = [terminal, "-T", "3-ROBOT SIMULATION LOG",
                        "-e", "bash", "-lc", tail_command]
            elif Path(terminal).name == "x-terminal-emulator":
                args = [terminal, "-T", "3-ROBOT SIMULATION LOG",
                        "-e", "bash", "-lc", tail_command]
            else:
                args = [terminal, "-T", "3-ROBOT SIMULATION LOG",
                        "-e", "bash", "-lc", tail_command]
            self._log_terminal_process = subprocess.Popen(
                args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        except OSError as exc:
            self._log_terminal_process = None
            self.failed.emit(f"Could not open the simulation log terminal: {exc}")

    def log_event(self, message):
        """Append a GUI-side diagnostic to the live three-robot log."""
        path = getattr(self, "_simulation_log_path", None)
        if path is None:
            return
        try:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(f"[PAINTING GUI] {message}\n")
                stream.flush()
        except OSError:
            pass

    @staticmethod
    def _quote(path):
        import shlex
        return shlex.quote(str(path))

    def _start_rviz_host(self):
        if not self._process_group_exists(self._simulation_process):
            self._simulation_failed(
                "The three-robot simulation exited before RViz could start. "
                "Check the simulation log."
            )
            return

        ros_setup = Path("/opt/ros/humble/setup.bash")
        workspace_setup = self.workspace_root / "install" / "setup.bash"
        command = (
            f"source {self._quote(ros_setup)} && "
            f"source {self._quote(workspace_setup)} && "
            "unset GTK_PATH LD_PRELOAD LD_AUDIT && "
            f"export ROS_DOMAIN_ID={self._domain_id} && "
            f"export OPENARMX_RVIZ_WINDOW_ID_FILE={self._quote(self._window_id_file)} && "
            f"export OPENARMX_RVIZ_WIDTH={max(1, round(self.viewport.width() * self.viewport.devicePixelRatioF()))} && "
            f"export OPENARMX_RVIZ_HEIGHT={max(1, round(self.viewport.height() * self.viewport.devicePixelRatioF()))} && "
            "export LD_LIBRARY_PATH=\"$(printf '%s' \"$LD_LIBRARY_PATH\" "
            "| tr ':' '\\n' | grep -v '^/snap/' | paste -sd ':' -)\" && "
            "exec ros2 run openarmx_rviz_renderpanel_host rviz_renderpanel_host"
        )
        try:
            rviz_log = open(self._rviz_log_path, "ab", buffering=0)
            self._rviz_log_file = rviz_log
            self._rviz_process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.DEVNULL,
                stdout=rviz_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self._simulation_failed(f"Could not start the RViz host: {exc}")
            return

        # Start the map publisher after the RViz host has had time to create
        # its MarkerArray subscription. The embed-success path also starts it
        # immediately and cancels this fallback timer.
        self._reachability_start_timer.start(5000)
        self._embed_deadline = time.monotonic() + 30.0
        self._embed_timer.start()
        self._set_status("WAITING FOR RVIZ RENDER PANEL...")

    def _run_x11(self, arguments):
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

    def _window_info(self, window_id):
        result = self._run_x11(["xwininfo", "-id", hex(window_id)])
        if result is None or result.returncode != 0:
            return None
        import re
        parent = re.search(r"Parent window id:\s*(0x[0-9a-fA-F]+)", result.stdout)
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
        scale = max(1.0, float(self.viewport.devicePixelRatioF()))
        width = max(1, round(self.viewport.width() * scale))
        height = max(1, round(self.viewport.height() * scale))
        self._run_x11([
            "xdotool", "windowsize", hex(self._window_id), str(width), str(height)
        ])
        self._run_x11([
            "xdotool", "windowmove", hex(self._window_id), "0", "0"
        ])

    def _try_embed(self):
        if not self._process_group_exists(self._rviz_process):
            self._embed_timer.stop()
            self._simulation_failed(
                "The RViz RenderPanel host exited. Check the RViz log."
            )
            return

        if self._window_id is None:
            try:
                value = self._window_id_file.read_text(encoding="ascii").strip()
                if value.isdigit():
                    self._window_id = int(value)
            except (OSError, ValueError):
                pass
            if self._window_id is not None:
                result = self._run_x11([
                    "xdotool", "windowreparent",
                    hex(self._window_id), hex(self._viewport_window_id),
                ])
                if result is None or result.returncode != 0:
                    self._window_id = None
                    return
                self._run_x11(["xdotool", "windowmap", hex(self._window_id)])

        if self._window_id is not None:
            self._fit_host_window()
            info = self._window_info(self._window_id)
            if (
                info is not None
                and info["parent"] == self._viewport_window_id
                and info["mapped"]
                and info["width"] >= max(
                    1, round(self.viewport.width() * self.viewport.devicePixelRatioF()) - 4
                )
                and info["height"] >= max(
                    1, round(self.viewport.height() * self.viewport.devicePixelRatioF()) - 4
                )
            ):
                self._embed_timer.stop()
                if self._placeholder is not None:
                    self._placeholder.hide()
                    self._placeholder.deleteLater()
                    self._placeholder = None
                self._run_x11(["xdotool", "windowraise", hex(self._window_id)])
                self._set_status("ROBOT 1  |  ROBOT 2  |  ROBOT 3  —  RVIZ CONNECTED")
                self._start_world_stl_bridge()
                self._reachability_start_timer.stop()
                self._start_reachability_map_publisher()
                self._start_robot_base_tf_monitor()
                self.rviz_ready.emit()
                return

        if time.monotonic() >= self._embed_deadline:
            self._embed_timer.stop()
            self._simulation_failed(
                "RViz could not be embedded into this tab. "
                "Check the RViz log and X11 session."
            )

    def _start_world_stl_bridge(self):
        """Start a visualization-only ROS bridge in this simulation's ROS domain."""
        process = self._world_stl_bridge_process
        if process is not None and process.poll() is None:
            self.log_event(f"World STL bridge already running: pid={process.pid}")
            return
        self.log_event("World STL bridge startup requested.")
        log_path = getattr(self, "_simulation_log_path", None)
        domain_id = getattr(self, "_domain_id", None)
        simulation_process = getattr(self, "_simulation_process", None)
        if log_path is None or domain_id is None or not self._process_group_exists(simulation_process):
            message = (
                "World STL RViz bridge cannot start: the three-robot simulation "
                "runtime is not active. Start the three-robot simulation first."
            )
            self.log_event(message)
            self.failed.emit(message)
            return
        ros_setup = Path("/opt/ros/humble/setup.bash")
        workspace_setup = self.workspace_root / "install" / "setup.bash"
        bridge_script = self.workspace_root / "openarmx-painting-robot" / "ros" / "rviz_world_stl_bridge.py"
        self.log_event(
            f"World STL bridge paths: ros_setup_exists={ros_setup.is_file()}, "
            f"workspace_setup_exists={workspace_setup.is_file()}, "
            f"script_exists={bridge_script.is_file()}, domain={domain_id}"
        )
        if not ros_setup.is_file() or not workspace_setup.is_file() or not bridge_script.is_file():
            message = f"World STL RViz bridge prerequisites missing: {bridge_script}"
            self.log_event(message)
            self.failed.emit(message)
            return
        command = (
            f"source {self._quote(ros_setup)} && "
            f"source {self._quote(workspace_setup)} && "
            f"export ROS_DOMAIN_ID={self._domain_id} && "
            f"exec python3 {self._quote(bridge_script)}"
        )
        try:
            self._bridge_log_file = open(log_path, "ab", buffering=0)
            self._world_stl_bridge_process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.PIPE, stdout=self._bridge_log_file,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            self.log_event(
                f"World STL bridge process launched: pid={self._world_stl_bridge_process.pid}"
            )
        except OSError as exc:
            self._world_stl_bridge_process = None
            self.log_event(f"World STL bridge launch failed: {exc}")
            self.failed.emit(f"Could not start the World STL RViz bridge: {exc}")

    def _start_reachability_map_publisher(self):
        """Publish saved reachability voxels to the dedicated RViz MarkerArray display."""
        process = self._reachability_map_process
        if process is not None and process.poll() is None:
            return
        if not self._process_group_exists(self._simulation_process):
            self.log_event("Reachability map publisher not started; simulation is not running.")
            return
        if not self._process_group_exists(self._rviz_process):
            self.log_event("Reachability map publisher not started; RViz host is not running.")
            return

        ros_setup = Path("/opt/ros/humble/setup.bash")
        workspace_setup = self.workspace_root / "install" / "setup.bash"
        publisher_script = (
            self.workspace_root
            / "openarmx-painting-robot"
            / "reachability"
            / "publish_position_maps.py"
        )
        map_dir = (
            Path.home()
            / ".local"
            / "share"
            / "OpenArmXControlStation"
            / "reachability_maps_5mm"
        )
        expected_maps = [
            map_dir / f"robot{index}_position_map.npz"
            for index in range(1, 4)
        ]
        missing = [str(path) for path in expected_maps if not path.is_file()]
        if missing:
            self.log_event(
                "Reachability map publisher not started; missing 5 mm map files: "
                + ", ".join(missing)
            )
            return
        if not ros_setup.is_file() or not workspace_setup.is_file() or not publisher_script.is_file():
            self.log_event(
                "Reachability map publisher prerequisites missing: "
                f"ros_setup={ros_setup.is_file()}, "
                f"workspace_setup={workspace_setup.is_file()}, "
                f"script={publisher_script.is_file()}"
            )
            return

        command = (
            f"source {self._quote(ros_setup)} && "
            f"source {self._quote(workspace_setup)} && "
            f"export ROS_DOMAIN_ID={self._domain_id} && "
            f"exec python3 {self._quote(publisher_script)} "
            f"--map-dir {self._quote(map_dir)} --point-size 0.005"
        )
        try:
            self._reachability_map_process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.DEVNULL,
                stdout=self._log_file or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.log_event(
                "5 mm reachability map publisher started: "
                f"pid={self._reachability_map_process.pid}, "
                f"topic=/reachability/position_map, map_dir={map_dir}"
            )
        except OSError as exc:
            self._reachability_map_process = None
            self.log_event(f"Reachability map publisher launch failed: {exc}")

    def _start_robot_base_tf_monitor(self):
        """Continuously expose the live robot-base transforms to the 3D Object View."""
        process = self._robot_base_tf_monitor_process
        if process is not None and process.poll() is None:
            return
        if not self._process_group_exists(self._simulation_process):
            self.log_event("Robot base TF monitor not started; simulation is not running.")
            return
        ros_setup = Path("/opt/ros/humble/setup.bash")
        workspace_setup = self.workspace_root / "install" / "setup.bash"
        monitor_script = (
            self.workspace_root
            / "openarmx-painting-robot"
            / "reachability"
            / "robot_base_tf_monitor.py"
        )
        output_path = self._robot_base_tf_path
        if (
            output_path is None
            or not ros_setup.is_file()
            or not workspace_setup.is_file()
            or not monitor_script.is_file()
        ):
            self.log_event(
                "Robot base TF monitor prerequisites missing: "
                f"ros_setup={ros_setup.is_file()}, "
                f"workspace_setup={workspace_setup.is_file()}, "
                f"script={monitor_script.is_file()}, output={output_path}"
            )
            return
        command = (
            f"source {self._quote(ros_setup)} && "
            f"source {self._quote(workspace_setup)} && "
            f"export ROS_DOMAIN_ID={self._domain_id} && "
            f"exec python3 {self._quote(monitor_script)} "
            f"--output {self._quote(output_path)}"
        )
        try:
            self._robot_base_tf_monitor_process = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                stdin=subprocess.DEVNULL,
                stdout=self._log_file or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.log_event(
                "Robot base TF monitor started: "
                f"pid={self._robot_base_tf_monitor_process.pid}, "
                f"output={output_path}"
            )
        except OSError as exc:
            self._robot_base_tf_monitor_process = None
            self.log_event(f"Robot base TF monitor launch failed: {exc}")

    def _stop_robot_base_tf_monitor(self):
        process = self._robot_base_tf_monitor_process
        self._robot_base_tf_monitor_process = None
        if process is None:
            return
        try:
            self._stop_process_group(process)
        except RuntimeError as exc:
            self.log_event(f"Robot base TF monitor shutdown warning: {exc}")
        output_path = self._robot_base_tf_path
        if output_path is not None:
            try:
                Path(output_path).unlink(missing_ok=True)
            except OSError:
                pass
        self.log_event("Robot base TF monitor stopped.")

    def _stop_reachability_map_publisher(self):
        process = self._reachability_map_process
        self._reachability_map_process = None
        if process is None:
            return
        self._stop_process_group(process)
        self.log_event("Reachability map publisher stopped.")

    def publish_world_stl(self, stl_path, transform):
        """Send the STL mesh URI and World transform to the RViz bridge."""
        process = self._world_stl_bridge_process
        if process is None or process.poll() is not None:
            exit_code = process.poll() if process is not None else None
            self.log_event(
                f"World STL bridge unavailable before publish: "
                f"process_missing={process is None}, exit_code={exit_code}; retrying startup."
            )
            self._start_world_stl_bridge()
            process = self._world_stl_bridge_process
        if process is None or process.poll() is not None:
            exit_code = process.poll() if process is not None else None
            self.log_event(
                f"World STL bridge startup did not produce a live process: exit_code={exit_code}"
            )
            return False
        if process.stdin is None:
            self.log_event("World STL bridge process has no stdin pipe.")
            return False
        import json
        import numpy as np
        matrix = np.asarray(transform, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("World STL transform must be a finite 4x4 matrix.")
        payload = {
            "mesh_resource": Path(stl_path).resolve().as_uri(),
            "position": matrix[:3, 3].tolist(),
            "rotation": matrix[:3, :3].tolist(),
        }
        try:
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError) as exc:
            self.failed.emit(f"World STL RViz bridge is not available: {exc}")
            return False

    def _stop_world_stl_bridge(self):
        process = self._world_stl_bridge_process
        self._world_stl_bridge_process = None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
            process.terminate()
            process.wait(timeout=2.0)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=1.0)
            except Exception:
                pass
        if self._bridge_log_file is not None:
            try:
                self._bridge_log_file.close()
            except OSError:
                pass
            self._bridge_log_file = None

    def _simulation_failed(self, message):
        self._host_start_timer.stop()
        self._embed_timer.stop()
        # An RViz host/embedding failure must not stop the independent TF feed
        # while the three-robot simulation process is still alive.
        if not self._process_group_exists(self._simulation_process):
            self._stop_robot_base_tf_monitor()
        self._reachability_start_timer.stop()
        self._set_status("SIMULATION ERROR")
        self._show_placeholder(message)
        self.failed.emit(message)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(
            self._process_group_exists(self._simulation_process)
            or self._process_group_exists(self._rviz_process)
        )

    def _stop_process_group(self, process):
        if process is None:
            return
        process.poll()
        for sig, timeout in (
            (signal.SIGINT, 4.0),
            (signal.SIGTERM, 2.0),
            (signal.SIGKILL, 1.0),
        ):
            if not self._process_group_exists(process):
                break
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                process.poll()
                if not self._process_group_exists(process):
                    break
                time.sleep(0.05)
        process.poll()
        if self._process_group_exists(process):
            raise RuntimeError(
                f"Simulation process group {process.pid} did not stop."
            )

    def stop(self):
        self._host_start_timer.stop()
        self._stop_world_stl_bridge()
        self._stop_robot_base_tf_monitor()
        self._robot_base_tf_path = None
        self._embed_timer.stop()
        self._reachability_start_timer.stop()
        try:
            self._stop_reachability_map_publisher()
            self._stop_process_group(self._rviz_process)
            self._stop_process_group(self._simulation_process)
        except RuntimeError as exc:
            self._set_status("SHUTDOWN INCOMPLETE")
            self.failed.emit(str(exc))
            return

        if self._window_id is not None:
            self._run_x11(["xdotool", "windowunmap", hex(self._window_id)])
        self._window_id = None
        self._viewport_window_id = None
        self._rviz_process = None
        self._simulation_process = None
        if getattr(self, "_rviz_log_file", None) is not None:
            self._rviz_log_file.close()
            self._rviz_log_file = None
        if self._log_terminal_process is not None:
            try:
                self._log_terminal_process.terminate()
                self._log_terminal_process.wait(timeout=1.0)
            except Exception:
                try:
                    self._log_terminal_process.kill()
                except Exception:
                    pass
            self._log_terminal_process = None
        self._close_log()
        self._cleanup_runtime_dir()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self._set_status("SIMULATION STOPPED")
        self._show_placeholder(
            "START THE SIMULATION TO DISPLAY ROBOT 1, ROBOT 2 AND ROBOT 3."
        )

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def _cleanup_runtime_dir(self):
        if self._runtime_dir is not None:
            shutil.rmtree(self._runtime_dir, ignore_errors=True)
            self._runtime_dir = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._window_id is not None:
            self._fit_host_window()

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)
