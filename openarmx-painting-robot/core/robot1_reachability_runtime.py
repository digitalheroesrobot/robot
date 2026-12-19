#!/usr/bin/env python3
"""Manage the dedicated Robot1 reachability MoveIt runtime."""

import os
import json
import shlex
from pathlib import Path
import signal
import subprocess
import threading


class Robot1ReachabilityRuntime:
    """Start the Robot1 reachability launch once and stop only our own process."""

    # Any one of these at the global namespace indicates an existing
    # (possibly still starting) runtime. Do not start a duplicate.
    REQUIRED_SERVICES = ("/compute_ik", "/check_state_validity", "/move_group/get_parameters",
                         "/get_planning_scene", "/compute_cartesian_path", "/plan_kinematic_path")

    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.ros_setup = Path("/opt/ros/humble/setup.bash")
        self.install_setup = self.workspace_root / "install" / "setup.bash"
        self.log_path = Path("/tmp/openarmx_robot1_reachability.log")
        self.probe_path = self.workspace_root / "reachability" / "Robot1_Readiness.py"
        self._process = None
        self._log_file = None
        self._lock = threading.Lock()

    def _shell_prefix(self):
        return (
            "set -e; "
            f"source {subprocess.list2cmdline([str(self.ros_setup)])}; "
            f"source {subprocess.list2cmdline([str(self.install_setup)])}; "
        )

    def _existing_runtime(self):
        """Inspect the live graph directly instead of trusting cached CLI services."""
        command = self._shell_prefix() + "exec python3 " + shlex.quote(str(self.probe_path)) + " --discover"
        try:
            result = subprocess.run(
                ["bash","-lc",command], cwd=str(self.workspace_root),
                env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=12., check=False)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime.") from exc
        prefix="ROBOT1_READINESS_JSON="
        records=[line[len(prefix):] for line in result.stdout.splitlines() if line.startswith(prefix)]
        if result.returncode!=0 or not records:
            raise RuntimeError("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime. "
                               + result.stderr[-500:])
        graph=json.loads(records[-1])
        if graph["move_group_count"]>1:
            raise RuntimeError("Multiple global /move_group nodes found. Resolve duplicates before analysis.")
        return graph["move_group_count"]==1 or bool(set(graph["services"])&set(self.REQUIRED_SERVICES))

    def start(self):
        """Start the launch unless a compatible Robot1 MoveIt runtime exists."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return "already_started"

            if not self.ros_setup.is_file():
                raise FileNotFoundError(f"ROS setup file not found: {self.ros_setup}")
            if not self.install_setup.is_file():
                raise FileNotFoundError(f"Workspace setup file not found: {self.install_setup}")
            if self._existing_runtime():
                print(
                    "[REACHABILITY] Existing Robot1 MoveIt runtime discovered; "
                    "leaving the existing runtime untouched.",
                    flush=True,
                )
                return "already_available"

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
