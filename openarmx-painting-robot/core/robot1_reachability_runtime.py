#!/usr/bin/env python3
"""Manage the dedicated Robot1 reachability MoveIt runtime."""

import os
import json
import shlex
from pathlib import Path
import signal
import subprocess
import threading
import time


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
            f"source {shlex.quote(str(self.ros_setup))}; "
            f"source {shlex.quote(str(self.install_setup))}; "
        )

    def probe_command(self, *, discover=False):
        command = self._shell_prefix() + "exec python3 " + shlex.quote(str(self.probe_path))
        return command + (" --discover" if discover else "")

    def _probe(self, *, discover=False):
        """Run a fresh DDS probe in the same sourced ROS environment as launch."""
        command = self.probe_command(discover=discover)
        try:
            result = subprocess.run(
                ["bash","-lc",command], cwd=str(self.workspace_root),
                env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=12. if discover else 30., check=False)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime."
                               if discover else "MoveIt readiness probe failed or timed out.") from exc
        prefix="ROBOT1_READINESS_JSON="
        records=[line[len(prefix):] for line in result.stdout.splitlines() if line.startswith(prefix)]
        if result.returncode!=0 or not records:
            message=("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime."
                     if discover else "MoveIt readiness probe failed.")
            raise RuntimeError(message+" "+result.stderr[-500:])
        return json.loads(records[-1])

    def _existing_runtime(self):
        """Inspect the live graph directly instead of trusting cached CLI services."""
        graph=self._probe(discover=True)
        if graph["move_group_count"]>1:
            raise RuntimeError("Multiple global /move_group nodes found. Resolve duplicates before analysis.")
        return graph["move_group_count"]==1 or bool(set(graph["services"])&set(self.REQUIRED_SERVICES))

    def owns_running_runtime(self):
        with self._lock:
            return self._process is not None and self._process.poll() is None

    @staticmethod
    def blocked(reason):
        return dict(trajectory_ready=False, workspace_ready=False,
                    trajectory_reason=reason, workspace_reason=reason)

    def readiness(self):
        try:
            result=self._probe()
            for key in ("trajectory_ready","workspace_ready"):
                if type(result[key]) is not bool:
                    raise ValueError("Invalid readiness flags")
            for key in ("trajectory_reason","workspace_reason"):
                if not isinstance(result[key],str):
                    raise ValueError("Invalid readiness reason")
            return result
        except (OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
            return self.blocked(str(exc))

    def retry(self, *, allow_restart=False, cancel_event=None, attempts=3):
        """Recheck, recover our dedicated runtime once, and verify readiness.

        No external launch is stopped, no hardware/controller commands are
        issued, and start() always performs duplicate-safe DDS discovery.
        Call from a worker, only when the operator confirms the robot is idle.
        """
        cancelled=lambda: cancel_event is not None and cancel_event.is_set()
        result=self.blocked("MoveIt retry cancelled.")
        if cancelled():
            return result
        result=self.readiness()
        if result["trajectory_ready"] and result["workspace_ready"]:
            return result
        if cancelled():
            return self.blocked("MoveIt retry cancelled.")
        if self.owns_running_runtime():
            if not allow_restart:
                return result
            # Restart only the app-owned launch. A remaining external runtime
            # may now become the unique /move_group; start() will reuse it.
            self.stop()
        for attempt in range(attempts):
            if cancelled():
                return self.blocked("MoveIt retry cancelled.")
            startup_error = None
            try:
                self.start()
            except (OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
                # DDS may still show recently stopped nodes. Never launch on
                # ambiguous graph data; try fresh discovery after a short wait.
                startup_error=str(exc)
            if cancelled():
                return self.blocked("MoveIt retry cancelled.")
            result=self.readiness()
            if result["trajectory_ready"] and result["workspace_ready"]:
                return result
            if startup_error:
                for ready_key,reason_key in (("trajectory_ready","trajectory_reason"),
                                             ("workspace_ready","workspace_reason")):
                    if not result[ready_key]:
                        result[reason_key] += " Startup: "+startup_error
            if attempt+1<attempts:
                if cancel_event is not None:
                    if cancel_event.wait(1.):
                        return self.blocked("MoveIt retry cancelled.")
                else:
                    time.sleep(1.)
        if not self.owns_running_runtime() and "duplicate" in result["trajectory_reason"].lower():
            for key in ("trajectory_reason","workspace_reason"):
                result[key] += " External ROS nodes were left untouched; stop the duplicate launch and retry."
        return result

    def start(self):
        """Start the launch unless a compatible Robot1 MoveIt runtime exists."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return "already_started"

            if self._process is not None:
                self._process = None
                if self._log_file is not None:
                    self._log_file.close()
                    self._log_file = None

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
