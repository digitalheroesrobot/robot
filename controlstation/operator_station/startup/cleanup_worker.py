"""Process cleanup used before hardware initialization."""

import os
import re
import signal
import subprocess
import time
from pathlib import Path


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
