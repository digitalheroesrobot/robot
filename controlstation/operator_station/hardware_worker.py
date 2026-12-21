"""Background startup cleanup and three-robot hardware initialization."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal

ROBOT_CAN = ((1, "can1"), (2, "can0"), (3, "can2"))
USB_VENDOR_PRODUCT = "0c72:0012"
BITRATE = 1000000


def _process_cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", errors="replace"
        )
    except OSError:
        return ""


def cleanup_ros_processes():
    protected = {os.getpid()}
    pid = os.getpid()
    while pid > 1:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            match = re.search(r"^PPid:\s+(\d+)", status, re.MULTILINE)
            if not match:
                break
            pid = int(match.group(1))
            protected.add(pid)
        except (OSError, ValueError):
            break

    targets = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in protected:
            continue
        command = _process_cmdline(int(entry.name)).lower()
        if any(token in command for token in (
            "ros2 ", "/ros2", "rviz", "move_group",
            "robot_state_publisher", "joint_state_publisher",
            "component_container", "rosbag",
        )):
            targets.append(int(entry.name))

    for sig, wait_time in ((signal.SIGINT, 3.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 0.5)):
        for target in targets:
            try:
                os.kill(target, sig)
            except ProcessLookupError:
                pass
            except PermissionError as exc:
                raise RuntimeError(f"Cannot stop ROS/RViz process {target}: {exc}")
        deadline = time.monotonic() + wait_time
        while time.monotonic() < deadline:
            alive = []
            for target in targets:
                try:
                    os.kill(target, 0)
                    alive.append(target)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    alive.append(target)
            targets = alive
            if not targets:
                break
            time.sleep(0.05)
        if not targets:
            break
    if targets:
        raise RuntimeError("ROS/RViz processes remain: " + ", ".join(map(str, targets)))

    ros2 = os.environ.get("ROS2_CLI", "ros2")
    result = subprocess.run([ros2, "daemon", "stop"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=10, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ROS 2 daemon stop failed: {result.stdout.strip()}")


def verify_usb_can_adapter():
    result = subprocess.run(["lsusb"], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=5, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Cannot inspect USB devices: {result.stdout.strip()}")
    matches = [line for line in result.stdout.splitlines() if USB_VENDOR_PRODUCT in line.lower()]
    if not matches:
        raise RuntimeError(f"USB-CAN adapter {USB_VENDOR_PRODUCT} not detected")
    return matches


def configure_can_interfaces():
    helper = "/usr/local/sbin/openarmx-configure-all-can"
    if not os.path.isfile(helper):
        raise RuntimeError(
            "CAN setup helper is not installed. Run: sudo bash "
            "~/openarmx_ws/controlstation/operator_station/install_can_helper.sh"
        )
    result = subprocess.run(["sudo", "-n", helper], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=20, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"CAN interface setup failed: {result.stdout.strip()}")
    for _, interface in ROBOT_CAN:
        check = subprocess.run(["ip", "-details", "-json", "link", "show", "dev", interface],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=5, check=False)
        if check.returncode != 0:
            raise RuntimeError(f"{interface}: interface not available ({check.stdout.strip()})")
        try:
            item = json.loads(check.stdout)[0]
        except (ValueError, IndexError, TypeError):
            raise RuntimeError(f"{interface}: invalid link status response")
        if "UP" not in item.get("flags", []):
            raise RuntimeError(f"{interface}: interface is not UP")
        info = item.get("linkinfo", {}).get("info_data", {})
        # iproute2 reports CAN nominal bitrate under info_data.bittiming.bitrate.
        bitrate = info.get("bittiming", {}).get("bitrate", -1)
        if int(bitrate) != BITRATE:
            raise RuntimeError(
                f"{interface}: bitrate is {bitrate}, expected {BITRATE}"
            )
    return True


def check_robot_motor_communication(robot, interface):
    from openarmx_arm_driver.robot import Arm
    arm = None
    try:
        arm = Arm(can_channel=interface, side="left", motor_ids=list(range(1, 8)),
                  auto_enable_can=False, bitrate=BITRATE)
        if list(arm.motor_ids) != list(range(1, 8)):
            raise RuntimeError("Unexpected motor ID list")
        for motor_id in range(1, 8):
            status = arm.get_status(motor_id, timeout=0.7)
            if not status or "angle" not in status:
                raise RuntimeError(f"motor {motor_id} feedback timeout")
            angle = float(status["angle"])
            if not __import__("math").isfinite(angle):
                raise RuntimeError(f"motor {motor_id} returned invalid angle")
    finally:
        if arm is not None:
            arm.close()


class HardwareInitializationWorker(QThread):
    progress = Signal(str, str)
    completed = Signal(bool, str)

    def __init__(self, workspace, parent=None):
        super().__init__(parent)
        self.workspace = Path(workspace)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def _check_cancelled(self):
        if self._cancelled:
            raise RuntimeError("Startup initialization cancelled")

    def run(self):
        try:
            self.progress.emit("cleanup", "running")
            cleanup_ros_processes()
            self.progress.emit("cleanup", "complete")

            self.progress.emit("adapter", "running")
            verify_usb_can_adapter()
            configure_can_interfaces()
            self.progress.emit("adapter", "complete")

            script = Path(__file__).with_name("motor_zero_calibration.py")
            for robot, interface in ROBOT_CAN:
                self._check_cancelled()
                self.progress.emit(f"robot{robot}", "running")
                check_robot_motor_communication(robot, interface)
                self._check_cancelled()
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                command = [
                    sys.executable, str(script), "--robot", str(robot),
                    "--can", interface, "--duration", "5.0",
                ]
                result = subprocess.run(
                    command, cwd=str(self.workspace), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=90, check=False,
                )
                if result.stdout:
                    print(result.stdout.rstrip(), flush=True)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"Robot {robot} ({interface}) initialization failed: "
                        f"{result.stdout.strip()}"
                    )
                self.progress.emit(f"robot{robot}", "complete")
            self.completed.emit(True, "All three robots initialized successfully.")
        except Exception as exc:
            print(f"OPERATOR STARTUP FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self.completed.emit(False, f"{type(exc).__name__}: {exc}")
