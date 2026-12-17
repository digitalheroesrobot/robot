#!/usr/bin/env python3
"""Manage the dedicated Robot1 reachability MoveIt runtime."""

import os
from pathlib import Path
import signal
import subprocess
import threading


class Robot1ReachabilityRuntime:
    """Start the Robot1 reachability launch once and stop only our own process."""

    REQUIRED_SERVICES = ("/compute_ik", "/check_state_validity")

    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.ros_setup = Path("/opt/ros/humble/setup.bash")
        self.install_setup = self.workspace_root / "install" / "setup.bash"
        self.log_path = Path("/tmp/openarmx_robot1_reachability.log")
        self._process = None
        self._log_file = None
        self._lock = threading.Lock()

    def _shell_prefix(self):
        return (
            "set -e; "
            f"source {subprocess.list2cmdline([str(self.ros_setup)])}; "
            f"source {subprocess.list2cmdline([str(self.install_setup)])}; "
        )

    def _services_available(self):
        command = (
            self._shell_prefix()
            + "ros2 service list"
        )
        try:
            result = subprocess.run(
                ["bash", "-lc", command],
                cwd=str(self.workspace_root),
                env=os.environ.copy(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

        if result.returncode != 0:
            return False
        available = set(result.stdout.splitlines())
        return all(service in available for service in self.REQUIRED_SERVICES)

    def start(self):
        """Start the launch unless a compatible Robot1 MoveIt runtime exists."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return "already_started"

            if self._services_available():
                print(
                    "[REACHABILITY] Robot1 MoveIt services are already available; "
                    "leaving the existing runtime untouched.",
                    flush=True,
                )
                return "already_available"

            if not self.ros_setup.is_file():
                raise FileNotFoundError(
                    f"ROS setup file not found: {self.ros_setup}"
                )
            if not self.install_setup.is_file():
                raise FileNotFoundError(
                    f"Workspace setup file not found: {self.install_setup}"
                )

            command = (
                self._shell_prefix()
                + "exec ros2 launch "
                "openarmx_bimanual_moveit_config "
                "robot1_reachability.launch.py"
            )
            self._log_file = self.log_path.open("a", encoding="utf-8")
            self._log_file.write(
                "\n[REACHABILITY] Starting Robot1 reachability MoveIt runtime.\n"
            )
            self._log_file.flush()

            try:
                self._process = subprocess.Popen(
                    ["bash", "-lc", command],
                    cwd=str(self.workspace_root),
                    env=os.environ.copy(),
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            except Exception:
                self._log_file.close()
                self._log_file = None
                raise

            print(
                "[REACHABILITY] Robot1 MoveIt startup requested. "
                f"Launch log: {self.log_path}",
                flush=True,
            )
            return "started"

    def stop(self):
        """Stop the launch process started by this application only."""
        with self._lock:
            process = self._process
            self._process = None
            if process is None:
                return

            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3.0)
                except ProcessLookupError:
                    pass

            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

            print(
                "[REACHABILITY] Robot1 MoveIt runtime stopped.",
                flush=True,
            )
