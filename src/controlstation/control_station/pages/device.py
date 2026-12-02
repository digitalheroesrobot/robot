"""Device discovery and CAN interface configuration page."""

from ..common import (
    json,
    os,
    re,
    shlex,
    signal,
    shutil,
    subprocess,
    sys,
    Path,
    QScrollArea,
    QTimer,
    QProcess,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QPushButton,
    QMessageBox,
    COLORS,
    HUDPanel,
    EmbeddedTerminal,
    start_embedded_command,
    stop_terminal_process_group,
)

# PAGE 01 - DEVICE CONNECTION
# ============================================================

class DevicePage(QWidget):
    PEAK_USB_ID = "0c72:0012"
    REQUIRED_USB_COUNT = 2
    CAN_BITRATE = 1000000

    def __init__(self, log_callback=None):
        super().__init__()
        self.log_callback = log_callback or (lambda message: None)
        self.can_process = None
        self.can_pid_file = None
        self.can_exit_file = None
        self.can_widgets = {}
        self.motor_process = None
        self.motor_pid_file = None
        self.motor_manager_process = None
        self.motor_manager_pid_file = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        main = QVBoxLayout(content)
        main.setContentsMargins(12, 12, 12, 12)
        main.setSpacing(10)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        heading = QLabel("DEVICE CONNECTION")
        heading.setObjectName("Section")
        main.addWidget(heading)

        description = QLabel(
            "DUAL PEAK PCAN-USB FD  /  CLASSIC CAN 1 Mbps  /  CAN0 RIGHT · CAN1 LEFT"
        )
        description.setObjectName("Dim")
        main.addWidget(description)

        usb_panel = HUDPanel("USB HARDWARE CHECK")
        usb_row = QHBoxLayout()
        self.usb_summary = QLabel("WAITING FOR CONNECTION COMMAND")
        self.usb_summary.setObjectName("Value")
        usb_row.addWidget(self.usb_summary, 1)
        usb_panel.add_layout(usb_row)
        self.usb_detail = QLabel(
            "Required: 2 × PEAK PCAN-USB FD (USB ID 0c72:0012)"
        )
        self.usb_detail.setObjectName("Dim")
        usb_panel.add_widget(self.usb_detail)
        main.addWidget(usb_panel)

        can_grid = QGridLayout()
        can_grid.setSpacing(12)
        can_grid.addWidget(self.create_can_panel("can0", "RIGHT ARM"), 0, 0)
        can_grid.addWidget(self.create_can_panel("can1", "LEFT ARM"), 0, 1)
        main.addLayout(can_grid)

        action_panel = HUDPanel("CONNECTION CONTROL")
        self.connect_button = QPushButton("CONNECT BOTH CAN INTERFACES")
        self.connect_button.setMinimumHeight(48)
        self.connect_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px;"
        )
        self.connect_button.clicked.connect(self.connect_both_can)
        action_panel.add_widget(self.connect_button)

        self.connection_message = QLabel("STANDBY — PRESS CONNECT")
        self.connection_message.setObjectName("Dim")
        action_panel.add_widget(self.connection_message)
        main.addWidget(action_panel)

        # Launch the original motor dashboard as a separate application.
        self.motor_button = QPushButton("OPEN MOTOR CALIBRATION")
        self.motor_button.setMinimumHeight(46)
        self.motor_button.setStyleSheet(
            f"color: {COLORS['cyan']}; border: 1px solid {COLORS['cyan']};"
            "font-size: 12px;"
        )
        self.motor_button.clicked.connect(self.open_motor_calibration)

        # Launch the standalone OpenArmX Motor Manager using its dedicated
        # Miniconda environment, with PYTHONPATH explicitly removed.
        self.motor_manager_button = QPushButton("MOTOR MANAGER")
        self.motor_manager_button.setMinimumHeight(46)
        self.motor_manager_button.setStyleSheet(
            f"color: {COLORS['green']}; border: 1px solid {COLORS['green']};"
            "font-size: 12px;"
        )
        self.motor_manager_button.clicked.connect(self.open_motor_manager)

        # Keep both launcher buttons on the same horizontal row.
        motor_button_row = QHBoxLayout()
        motor_button_row.setSpacing(10)
        motor_button_row.addWidget(self.motor_button, 1)
        motor_button_row.addWidget(self.motor_manager_button, 1)
        main.addLayout(motor_button_row)

        device_terminal_panel = HUDPanel("INTEGRATED DEVICE TERMINAL")
        self.terminal_output = EmbeddedTerminal(self)
        self.terminal_output.setMinimumHeight(150)
        device_terminal_panel.add_widget(self.terminal_output)
        main.addWidget(device_terminal_panel)

        # USB presence is polled continuously: green = both adapters detected.
        # Blue = Linux CAN interfaces configured as classic CAN at 1 Mbps and UP.
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh_status)
        self.refresh_timer.start(2000)
        self.refresh_status()

    def write_terminal(self, message):
        self.log_callback(str(message))
        self.terminal_output.append_output(f"[DEVICE CONNECTION] {message}\n")
        print(f"[DEVICE CONNECTION] {message}", flush=True)

    def open_motor_calibration(self):
        workspace = Path.home() / "openarmx_ws"
        script_path = workspace / "src" / "controlstation" / "motor_calibration.py"
        if not script_path.is_file():
            QMessageBox.critical(
                self,
                "Motor Calibration Not Found",
                f"Cannot find the dashboard file:\n{script_path}"
            )
            self.write_terminal("ERROR: motor_calibration.py was not found.")
            return

        if self.motor_process is not None and self.motor_process.state() != QProcess.ProcessState.NotRunning:
            self.write_terminal("Motor calibration dashboard is already running.")
            return

        try:
            command = (
                "source /opt/ros/humble/setup.bash && "
                f"source {shlex.quote(str(workspace / 'install' / 'setup.bash'))} && "
                f"cd {shlex.quote(str(workspace / 'src' / 'controlstation'))} && "
                f"exec python3 {shlex.quote(str(script_path))}"
            )
            self.motor_process = start_embedded_command(
                self, command, workspace / "src" / "controlstation",
                self.terminal_output, "MOTOR CALIBRATION"
            )
            self.motor_process.start("setsid", ["bash", "-lc", command])
            self.write_terminal(
                f"Motor calibration dashboard launched as a managed child process (PID {self.motor_process.processId()})."
            )
        except Exception as exc:
            self.write_terminal(f"ERROR launching motor calibration dashboard: {exc}")
            QMessageBox.critical(
                self,
                "Motor Calibration Launch Error",
                str(exc)
            )

    def open_motor_manager(self):
        workspace = Path.home() / "openarmx_ws"
        manager_dir = workspace / "src" / "openarmx_motor_manager"
        script_path = manager_dir / "GUI_MultiRobot.py"

        if not script_path.is_file():
            QMessageBox.critical(
                self,
                "Motor Manager Not Found",
                f"Cannot find the Motor Manager script:\n{script_path}"
            )
            self.write_terminal(f"ERROR: GUI_MultiRobot.py not found: {script_path}")
            return

        if self.motor_manager_process is not None and self.motor_manager_process.state() != QProcess.ProcessState.NotRunning:
            self.write_terminal("Motor Manager is already running.")
            return

        try:
            command = (
                "source /opt/ros/humble/setup.bash && "
                f"source {shlex.quote(str(workspace / 'install' / 'setup.bash'))} && "
                f"cd {shlex.quote(str(manager_dir))} && "
                f"exec python3 {shlex.quote(str(script_path))}"
            )
            self.motor_manager_process = start_embedded_command(
                self, command, manager_dir, self.terminal_output, "MOTOR MANAGER"
            )
            self.motor_manager_process.start("setsid", ["bash", "-lc", command])
            self.write_terminal(
                f"Motor Manager launched as a managed child process (PID {self.motor_manager_process.processId()})."
            )
        except Exception as exc:
            self.write_terminal(f"ERROR launching Motor Manager: {exc}")
            QMessageBox.critical(
                self,
                "Motor Manager Launch Error",
                str(exc)
            )

    @staticmethod
    def create_led(color):
        led = QLabel()
        led.setFixedSize(18, 18)
        led.setStyleSheet(
            f"background-color: {color};"
            "border: 1px solid #AAB7C4; border-radius: 9px;"
        )
        return led

    def set_led(self, led, color):
        led.setStyleSheet(
            f"background-color: {color};"
            "border: 1px solid #AAB7C4; border-radius: 9px;"
        )

    def create_can_panel(self, interface, arm):
        panel = HUDPanel(f"{interface.upper()}  /  {arm}")
        row = QHBoxLayout()
        led = self.create_led(COLORS["dead"])
        row.addWidget(led)

        status = QLabel("NOT CONNECTED")
        status.setStyleSheet(
            f"color: {COLORS['dim']}; font-size: 16px; font-weight: bold;"
        )
        row.addWidget(status, 1)
        panel.add_layout(row)

        detail = QLabel("WAITING FOR CONNECTION")
        detail.setObjectName("Dim")
        panel.add_widget(detail)

        self.can_widgets[interface] = {
            "led": led,
            "status": status,
            "detail": detail,
        }
        return panel

    def detect_peak_usb(self):
        lsusb_path = shutil.which("lsusb")
        if not lsusb_path:
            return None, "lsusb command not found (install usbutils)"

        try:
            result = subprocess.run(
                [lsusb_path], capture_output=True, text=True,
                timeout=3.0, check=False
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return None, str(exc)

        if result.returncode != 0:
            return None, result.stderr.strip() or "lsusb failed"

        matches = [
            line.strip() for line in result.stdout.splitlines()
            if self.PEAK_USB_ID.lower() in line.lower()
        ]
        return len(matches), matches

    @staticmethod
    def inspect_can_interface(interface):
        """Inspect CAN state with JSON parsing and iproute2 text fallback."""
        ip_path = shutil.which("ip")
        if not ip_path:
            return {"exists": False, "up": False, "lower_up": False,
                    "kind": None, "bitrate": None, "can_state": None,
                    "tx_errors": None, "rx_errors": None,
                    "error": "ip command not found"}
        try:
            result = subprocess.run(
                [ip_path, "-details", "-json", "link", "show", "dev", interface],
                capture_output=True, text=True, timeout=3.0, check=False
            )
            if result.returncode != 0:
                return {"exists": False, "up": False, "lower_up": False,
                        "kind": None, "bitrate": None, "can_state": None,
                        "tx_errors": None, "rx_errors": None,
                        "error": result.stderr.strip() or "interface not found"}

            items = json.loads(result.stdout)
            if not items:
                raise ValueError("empty ip link JSON response")
            item = items[0]
            linkinfo = item.get("linkinfo", {}) or {}
            info_data = linkinfo.get("info_data", {}) or {}
            kind = linkinfo.get("info_kind")
            flags = item.get("flags", []) or []
            operstate = str(item.get("operstate", "")).upper()
            bitrate = info_data.get("bitrate")
            can_state = info_data.get("state") or info_data.get("can_state")
            berr = info_data.get("berr_counter", {}) or {}
            tx_errors, rx_errors = berr.get("tx"), berr.get("rx")
            is_up = "UP" in flags or operstate == "UP"
            lower_up = "LOWER_UP" in flags

            if kind == "can" and (bitrate is None or can_state is None):
                text_result = subprocess.run(
                    [ip_path, "-details", "link", "show", "dev", interface],
                    capture_output=True, text=True, timeout=3.0, check=False
                )
                if text_result.returncode == 0:
                    output = text_result.stdout
                    m = re.search(r"\bbitrate\s+(\d+)", output)
                    if bitrate is None and m:
                        bitrate = int(m.group(1))
                    m = re.search(r"\bcan state\s+([A-Z-]+)", output, re.IGNORECASE)
                    if can_state is None and m:
                        can_state = m.group(1).upper()
                    m = re.search(
                        r"berr-counter\s+tx\s+(\d+)\s+rx\s+(\d+)",
                        output, re.IGNORECASE
                    )
                    if m:
                        tx_errors, rx_errors = int(m.group(1)), int(m.group(2))
                    if not lower_up and output.splitlines():
                        lower_up = "LOWER_UP" in output.splitlines()[0]

            return {
                "exists": True, "up": is_up and kind == "can",
                "lower_up": lower_up, "kind": kind,
                "bitrate": int(bitrate) if bitrate is not None else None,
                "can_state": can_state, "tx_errors": tx_errors,
                "rx_errors": rx_errors, "error": None
            }
        except (ValueError, TypeError, json.JSONDecodeError,
                subprocess.TimeoutExpired, OSError) as exc:
            return {"exists": False, "up": False, "lower_up": False,
                    "kind": None, "bitrate": None, "can_state": None,
                    "tx_errors": None, "rx_errors": None,
                    "error": f"cannot inspect CAN interface: {exc}"}

    def set_can_display(self, interface, connected, detail, usb_present=False):
        widgets = self.can_widgets[interface]
        if connected:
            color = COLORS["blue"]
            status_text = f"{interface.upper()} CAN LINK UP"
        elif usb_present:
            color = COLORS["green"]
            status_text = "USB DETECTED — CAN NOT CONFIGURED"
        else:
            color = COLORS["dead"]
            status_text = f"{interface.upper()} NOT CONNECTED"

        self.set_led(widgets["led"], color)
        widgets["status"].setText(status_text)
        widgets["status"].setStyleSheet(
            f"color: {color}; font-size: 14px; font-weight: bold;"
        )
        widgets["detail"].setText(detail)

    def refresh_status(self):
        usb_count, usb_info = self.detect_peak_usb()
        if usb_count is None:
            self.usb_summary.setText("USB CHECK ERROR")
            self.usb_summary.setStyleSheet(f"color: {COLORS['orange']};")
            self.usb_detail.setText(str(usb_info))
            for interface in ("can0", "can1"):
                self.set_can_display(
                    interface, False, "USB DETECTION ERROR", usb_present=False
                )
            return

        usb_present = usb_count >= self.REQUIRED_USB_COUNT
        if usb_present:
            self.usb_summary.setText(
                f"USB CHECK PASSED — {usb_count} PEAK ADAPTERS DETECTED"
            )
            self.usb_summary.setStyleSheet(f"color: {COLORS['green']};")
            self.usb_detail.setText(" | ".join(usb_info))
        else:
            self.usb_summary.setText(
                f"USB NOT READY — FOUND {usb_count} / REQUIRED {self.REQUIRED_USB_COUNT}"
            )
            self.usb_summary.setStyleSheet(f"color: {COLORS['orange']};")
            self.usb_detail.setText(
                "Detected: " + (" | ".join(usb_info) if usb_info else "No PEAK adapter found")
            )

        for interface in ("can0", "can1"):
            info = self.inspect_can_interface(interface)
            can_link_up = (
                usb_present and info["exists"] and info["up"] and
                info["kind"] == "can" and
                info["bitrate"] == self.CAN_BITRATE
            )
            if can_link_up:
                detail = "CLASSIC CAN  |  1,000,000 bit/s  |  LINK UP"
            elif usb_present:
                detail = info["error"] or (
                    f"KIND={info['kind']}  UP={info['up']}  "
                    f"BITRATE={info['bitrate']}"
                )
            else:
                detail = "BOTH PEAK USB ADAPTERS REQUIRED"
            self.set_can_display(
                interface, can_link_up, detail, usb_present=usb_present
            )

    def connect_both_can(self):
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            return

        self.set_can_display("can0", False, "CONNECTION SEQUENCE IN PROGRESS", usb_present=True)
        self.set_can_display("can1", False, "CONNECTION SEQUENCE IN PROGRESS", usb_present=True)

        usb_count, usb_info = self.detect_peak_usb()
        if usb_count is None:
            self.usb_summary.setText("USB CHECK ERROR")
            self.usb_summary.setStyleSheet(f"color: {COLORS['red']};")
            self.usb_detail.setText(str(usb_info))
            QMessageBox.warning(self, "USB CHECK ERROR", str(usb_info))
            return

        self.usb_summary.setText(f"USB ADAPTERS DETECTED: {usb_count}")
        self.usb_summary.setStyleSheet(f"color: {COLORS['green'] if usb_count >= 2 else COLORS['red']};")
        self.usb_detail.setText(" | ".join(usb_info) if usb_info else "No PEAK adapters found.")

        if usb_count < self.REQUIRED_USB_COUNT:
            message = (
                f"USB CHECK FAILED: found {usb_count}, "
                f"but {self.REQUIRED_USB_COUNT} PEAK adapters are required."
            )
            self.usb_detail.setText(message)
            self.connection_message.setText("USB CHECK FAILED — CAN COMMANDS NOT RUN")
            self.connection_message.setStyleSheet(f"color: {COLORS['red']};")
            self.set_can_display("can0", False, "USB CHECK FAILED", usb_present=False)
            self.set_can_display("can1", False, "USB CHECK FAILED", usb_present=False)
            QMessageBox.warning(self, "PEAK USB CHECK FAILED", message)
            return

        script = r"""
set +e
echo "=== CONFIGURE CAN0 (RIGHT ARM) ==="
sudo -v || exit 90
echo "$ sudo ip link set can0 down"
sudo ip link set can0 down
c00=$?
echo "exit_code=$c00"
echo "$ sudo ip link set can0 type can bitrate 1000000"
sudo ip link set can0 type can bitrate 1000000
c01=$?
echo "exit_code=$c01"
echo "$ sudo ip link set can0 up"
sudo ip link set can0 up
c02=$?
echo "exit_code=$c02"

echo "=== CONFIGURE CAN1 (LEFT ARM) ==="
echo "$ sudo ip link set can1 down"
sudo ip link set can1 down
c10=$?
echo "exit_code=$c10"
echo "$ sudo ip link set can1 type can bitrate 1000000"
sudo ip link set can1 type can bitrate 1000000
c11=$?
echo "exit_code=$c11"
echo "$ sudo ip link set can1 up"
sudo ip link set can1 up
c12=$?
echo "exit_code=$c12"

echo "CAN0_RESULTS=$c00,$c01,$c02"
echo "CAN1_RESULTS=$c10,$c11,$c12"
if [ "$c00" -ne 0 ] || [ "$c01" -ne 0 ] || [ "$c02" -ne 0 ] || \
   [ "$c10" -ne 0 ] || [ "$c11" -ne 0 ] || [ "$c12" -ne 0 ]; then
    exit 1
fi
exit 0
"""

        try:
            pkexec = shutil.which("pkexec")
            if not pkexec:
                raise RuntimeError("pkexec is required for the graphical administrator authorization dialog.")
            privileged_script = script.replace("sudo -v || exit 90", "true")
            privileged_script = privileged_script.replace("sudo ip link", "ip link")
            command = f"{shlex.quote(pkexec)} bash -lc {shlex.quote(privileged_script)}"

            self.connect_button.setEnabled(False)
            self.connect_button.setText("CAN SETUP RUNNING...")
            self.connection_message.setText("WAITING FOR ADMINISTRATOR AUTHORIZATION")
            self.connection_message.setStyleSheet(f"color: {COLORS['orange']};")
            self.can_process = start_embedded_command(
                self, command, Path.home(), self.terminal_output, "CAN INTERFACE SETUP"
            )
            self.can_process.finished.connect(self.on_can_process_finished)
            self.can_process.errorOccurred.connect(self.on_can_process_error)
            self.can_process.start("setsid", ["bash", "-lc", command])
        except Exception as exc:
            self.connect_button.setEnabled(True)
            self.connect_button.setText("CONNECT BOTH CAN INTERFACES")
            self.connection_message.setText(f"TERMINAL LAUNCH FAILED: {exc}")
            self.connection_message.setStyleSheet(f"color: {COLORS['red']};")
            self.can_process = None
            QMessageBox.critical(self, "CAN Terminal Launch Failed", str(exc))

    def on_can_process_finished(self, terminal_exit_code, exit_status):
        self.connect_button.setEnabled(True)
        self.connect_button.setText("CONNECT BOTH CAN INTERFACES")

        command_exit_code = None
        if self.can_exit_file is not None:
            try:
                command_exit_code = int(
                    Path(self.can_exit_file).read_text(encoding="utf-8").strip()
                )
            except (OSError, ValueError):
                command_exit_code = None
        if command_exit_code is None:
            command_exit_code = terminal_exit_code if exit_status == QProcess.ExitStatus.NormalExit else 130

        usb_count, _ = self.detect_peak_usb()
        results = {
            interface: self.inspect_can_interface(interface)
            for interface in ("can0", "can1")
        }
        all_connected = usb_count is not None and usb_count >= self.REQUIRED_USB_COUNT
        for interface, info in results.items():
            connected = (
                all_connected and info["exists"] and info["up"] and
                info["kind"] == "can" and
                info["bitrate"] == self.CAN_BITRATE
            )
            detail = (
                f"CLASSIC CAN  |  {info['bitrate']:,} bit/s  |  "
                f"LOWER_UP={info['lower_up']}  |  STATE={info['can_state'] or 'UNKNOWN'}"
                if connected else
                (info["error"] or
                 f"KIND={info['kind']}  UP={info['up']}  "
                 f"LOWER_UP={info['lower_up']}  BITRATE={info['bitrate']}")
            )
            self.set_can_display(interface, connected, detail, usb_present=all_connected)

        success = (
            command_exit_code == 0 and all_connected and
            all(
                info["exists"] and info["up"] and
                info["kind"] == "can" and
                info["bitrate"] == self.CAN_BITRATE
                for info in results.values()
            )
        )

        if success:
            self.connection_message.setText(
                "BOTH CAN INTERFACES UP — MOTOR COMMUNICATION NOT VERIFIED"
            )
            self.connection_message.setStyleSheet(
                f"color: {COLORS['green']}; font-weight: bold;"
            )
        else:
            self.connection_message.setText(
                f"CONNECTION INCOMPLETE — COMMAND EXIT CODE {command_exit_code}"
            )
            self.connection_message.setStyleSheet(
                f"color: {COLORS['red']}; font-weight: bold;"
            )
        self.can_process = None

    def on_can_process_error(self, error):
        self.connect_button.setEnabled(True)
        self.connect_button.setText("CONNECT BOTH CAN INTERFACES")
        self.connection_message.setText(f"TERMINAL PROCESS ERROR: {error}")
        self.connection_message.setStyleSheet(f"color: {COLORS['red']};")
        self.can_process = None

    def shutdown_all(self):
        """Stop every child application/terminal launched from this page."""
        can_pid = (
            int(self.can_process.processId())
            if self.can_process is not None
            and self.can_process.state() != QProcess.ProcessState.NotRunning else None
        )
        if can_pid and can_pid > 1:
            stop_terminal_process_group(can_pid, graceful_seconds=2.0)
        if self.can_process is not None and self.can_process.state() != QProcess.ProcessState.NotRunning:
            self.can_process.waitForFinished(4000)
            if self.can_process.state() != QProcess.ProcessState.NotRunning:
                self.can_process.kill()
                self.can_process.waitForFinished(1500)

        for process in (self.motor_process, self.motor_manager_process):
            if process is None or process.state() == QProcess.ProcessState.NotRunning:
                continue
            pgid = int(process.processId())
            if pgid > 1:
                try:
                    os.killpg(pgid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            if not process.waitForFinished(5000):
                if pgid > 1:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if not process.waitForFinished(1500):
                    if pgid > 1:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.waitForFinished(1000)




# ============================================================
