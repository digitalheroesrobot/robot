"""Verified ROS 2 and RViz shutdown helpers."""

import os
import signal
import subprocess
import time
from pathlib import Path

from .common import _current_process_ancestors, _is_ros_or_rviz_process
from .ros_process_scope import owns_process


def _process_snapshot():
    """Return detected ROS/RViz processes, excluding this app's ancestors."""
    protected = _current_process_ancestors()
    found = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError as exc:
        return [], [f"Cannot inspect /proc: {exc}"]

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if not _is_ros_or_rviz_process(pid, protected):
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            state = stat[stat.rfind(")") + 2:][:1]
            if state == "Z":  # A zombie has exited and cannot provide ROS services.
                continue
        except OSError:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            ).strip()
            comm = (entry / "comm").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        lowered = f"{comm} {cmd}".lower()
        category = "rviz" if "rviz" in lowered else "ros"
        found.append({
            "pid": pid,
            "name": comm or cmd[:100] or "unknown",
            "command": cmd[:240],
            "category": category,
        })
    return found, []


def _alive(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        if stat[stat.rfind(")") + 2:][:1] == "Z":
            return False
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def stop_process_category(category, graceful_seconds=3.0):
    """Stop one detected process category and report remaining process details."""
    processes, errors = _process_snapshot()
    if errors:
        return False, [], errors
    targets = [p for p in processes if p["category"] == category and owns_process(p["pid"])]

    for sig, wait_seconds in (
        (signal.SIGINT, graceful_seconds),
        (signal.SIGTERM, 2.0),
        (signal.SIGKILL, 1.0),
    ):
        for proc in targets:
            if _alive(proc["pid"]) and owns_process(proc["pid"]):
                try:
                    os.kill(proc["pid"], sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    pass

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if not any(_alive(p["pid"]) for p in targets):
                break
            time.sleep(0.05)

    remaining = [p for p in targets if _alive(p["pid"])]
    return not remaining, targets, remaining


def stop_ros2_daemon():
    """Stop the ROS 2 CLI daemon and return a readable result."""
    import shutil

    ros2 = shutil.which("ros2")
    if not ros2:
        return True, "ROS 2 CLI daemon: NOT RUNNING (ros2 command not found)."
    try:
        result = subprocess.run(
            [ros2, "daemon", "stop"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"ROS 2 CLI daemon stop failed: {exc}"

    if result.returncode == 0:
        return True, "ROS 2 CLI daemon: STOPPED."
    output = (result.stdout or "").strip()
    if "not running" in output.lower():
        return True, "ROS 2 CLI daemon: NOT RUNNING."
    return False, f"ROS 2 CLI daemon stop failed (exit {result.returncode}): {output}"


def verify_ros_rviz_stopped():
    """Verify no detected ROS 2 or RViz process remains in this domain."""
    processes, errors = _process_snapshot()
    if errors:
        return False, errors
    if not processes:
        return True, []
    return False, [
        f'{p["category"].upper()} process still running: {p["name"]} (PID {p["pid"]})'
        for p in processes
    ]
