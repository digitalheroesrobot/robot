#!/usr/bin/env python3
"""Manage the dedicated Robot1 reachability MoveIt runtime."""

import os
import fcntl
import tempfile
import json
import shlex
from pathlib import Path
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class AbandonedLaunch:
    pid: int
    parent: int
    start_ticks: int


class Robot1ReachabilityRuntime:
    """Supervise the hardware-free Robot1 runtime without touching external launches."""

    # Any one of these at the global namespace indicates an existing
    # (possibly still starting) runtime. Do not start a duplicate.
    # Allow slow DDS startup and avoid restarting a newly orphaned process.
    ORPHAN_MIN_AGE_S = 60.
    ORPHAN_SHUTDOWN_WAIT_S = 12.
    REQUIRED_SERVICES = ("/compute_ik", "/check_state_validity", "/move_group/get_parameters",
                         "/get_planning_scene", "/compute_cartesian_path", "/plan_kinematic_path")

    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.ros_setup = Path("/opt/ros/humble/setup.bash")
        self.install_setup = self.workspace_root / "install" / "setup.bash"
        self.log_path = Path("/tmp/openarmx_robot1_reachability.log")
        self.probe_path = self.workspace_root / "reachability" / "Robot1_Readiness.py"
        self._process = None
        # All app instances of this user/domain share an advisory launch lock.
        # Never unlink it: a competing process may still hold its inode.
        domain = int(os.environ.get("ROS_DOMAIN_ID", "0"))
        self.launch_lock_path = Path(tempfile.gettempdir()) / f"openarmx-robot1-{os.getuid()}-domain-{domain}.lock"
        self._proc_root = Path("/proc")
        self._log_file = None
        self._lock = threading.Lock()
        self._launch_log_offset = 0
        self._last_startup_failure = ""

    def _shell_prefix(self):
        # A setup hook must not silently move the launcher and probe to a
        # different domain than the application's configured ROS environment.
        domain = os.environ.get("ROS_DOMAIN_ID")
        domain_export = (f"export ROS_DOMAIN_ID={shlex.quote(domain)}; "
                         if domain is not None else "")
        # Preserve localhost isolation across setup hooks for private AT3
        # workers (and any existing explicitly localhost-only runtime).
        localhost=os.environ.get("ROS_LOCALHOST_ONLY")
        localhost_export=(f"export ROS_LOCALHOST_ONLY={shlex.quote(localhost)}; "
                          if localhost is not None else "")
        return (
            "set -e; "
            f"source {shlex.quote(str(self.ros_setup))}; "
            f"source {shlex.quote(str(self.install_setup))}; "
            + domain_export + localhost_export
            + "export PYTHONUTF8=1 PYTHONIOENCODING=utf-8; "
        )

    def sourced_command(self, command):
        """Run a ROS client with the same setup and domain as the runtime."""
        return ["bash", "-c", self._shell_prefix() + 'exec "$@"',
                "openarmx-ros", *map(str, command)]

    def probe_command(self, *, discover=False):
        command = self._shell_prefix() + "exec /usr/bin/python3 " + shlex.quote(str(self.probe_path))
        return command + (" --discover" if discover else "")

    def _probe(self, *, discover=False):
        """Run a fresh DDS probe in the same sourced ROS environment as launch."""
        command = self.probe_command(discover=discover)
        try:
            result = subprocess.run(
                ["bash","-c",command], cwd=str(self.workspace_root),
                env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=15. if discover else 45., check=False)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime."
                               if discover else "MoveIt readiness probe failed or timed out.") from exc
        prefix=b"ROBOT1_READINESS_JSON="
        records=[line[len(prefix):] for line in result.stdout.splitlines() if line.startswith(prefix)]
        if result.returncode!=0 or not records:
            message=("ROS graph discovery failed; not starting a possible duplicate MoveIt runtime."
                     if discover else "MoveIt readiness probe failed.")
            raise RuntimeError(message+" "+result.stderr.decode("utf-8",errors="replace")[-500:])
        # Diagnostic output may contain arbitrary bytes, but never accept a
        # damaged structured readiness response.
        try:
            return json.loads(records[-1].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise RuntimeError("Invalid UTF-8 in MoveIt readiness response") from exc

    def _existing_runtime(self):
        """Inspect the live graph directly instead of trusting cached CLI services."""
        graph=self._probe(discover=True)
        count, services = graph["move_group_count"], graph["services"]
        if (type(count) is not int or count < 0 or not isinstance(services, list)
                or any(not isinstance(service, str) for service in services)):
            raise RuntimeError("Invalid ROS graph discovery; refusing to launch or recover MoveIt.")
        if count>1:
            raise RuntimeError("Multiple global /move_group nodes found. Resolve duplicates before analysis.")
        return count==1 or bool(set(services)&set(self.REQUIRED_SERVICES))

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

    def _current_launch_lines(self, offset):
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                end = stream.tell()
                stream.seek(min(end, max(offset, end - 12000)))
                return stream.read().decode("utf-8", errors="replace").splitlines()
        except OSError:
            return []

    def move_group_child_failed(self):
        """ros2 launch may stay alive even after its critical child exits."""
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                return False
            offset = self._launch_log_offset
        return any("move_group" in line.lower() and "process has died" in line.lower()
                   for line in self._current_launch_lines(offset))

    def launch_diagnostic(self):
        """Report the latest owned launch's exit and useful log tail, not old errors."""
        with self._lock:
            process = self._process
            if process is None:
                return self._last_startup_failure
            exit_code = process.poll()
            offset = self._launch_log_offset
        lines = self._current_launch_lines(offset)
        errors = [line.strip() for line in lines
                  if any(token in line.lower() for token in
                         ("[error]", "process has died", "exception:", "traceback",
                          "failed to", "fatal", "terminate called"))]
        last = (errors[-1] if errors else (lines[-1].strip() if lines else "No launch output."))
        if (exit_code is None and any("you can start planning now" in line.lower() for line in lines)
                and not any("move_group" in line.lower() and "process has died" in line.lower() for line in lines)):
            last = "MoveIt reported planning readiness; checking DDS/service connectivity"
        state = f"exit code {exit_code}" if exit_code is not None else "launch still running"
        return (f"Robot1 MoveIt {state}; {last[-350:]}. "
                f"Log: {self.log_path}")

    def with_launch_diagnostic(self, result):
        if result["trajectory_ready"] or result["workspace_ready"]:
            return result
        # Preserve duplicate-node reporting and do not confuse it with
        # a crashed local launch.
        if "duplicate" in result["trajectory_reason"].lower():
            return result
        detail = self._last_startup_failure
        if not detail:
            return result
        return {**result, **{key: result[key] if detail in result[key] else result[key]+" "+detail
                             for key in ("trajectory_reason", "workspace_reason")}}

    @staticmethod
    def _proc_args(proc):
        return [os.fsdecode(arg) for arg in (proc / "cmdline").read_bytes().split(b"\0") if arg]

    def _is_reaper(self, pid):
        # An orphan may be adopted by PID 1 or the user's systemd subreaper.
        # A living application parent is never considered abandoned.
        if pid == 1:
            return True
        parent = self._proc_root / str(pid)
        try:
            args = self._proc_args(parent)
            return (parent.stat().st_uid == os.getuid() and len(args) >= 2
                    and Path(args[0]).name == "systemd" and "--user" in args[1:]
                    and (parent / "exe").resolve(strict=True)
                    == Path("/usr/lib/systemd/systemd").resolve(strict=True))
        except (OSError, ValueError):
            return False

    @staticmethod
    def _holds_launch_lock(proc, lock_stat):
        # Match the actual inode AND the write flock in fdinfo. An open file
        # by itself, or a filename matching the lock, is not sufficient.
        for fd in (proc / "fd").iterdir():
            try:
                st = fd.stat()
                if (st.st_dev, st.st_ino) != (lock_stat.st_dev, lock_stat.st_ino):
                    continue
                for line in (proc / "fdinfo" / fd.name).read_text().splitlines():
                    if (line.startswith("lock:") and
                            "FLOCK" in line.split() and "WRITE" in line.split()):
                        return True
            except (OSError, ValueError):
                continue
        return False

    def _abandoned_launch(self, proc, lock_stat):
        """Prove the identity of an old, detached, app-owned launch (Linux)."""
        try:
            pid = int(proc.name)
            if proc.stat().st_uid != os.getuid():
                return None
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            state, parent, group, session = fields[:4]
            parent, group, session = map(int, (parent, group, session))
            start_ticks = int(fields[19])
            age = (float((self._proc_root / "uptime").read_text().split()[0])
                   - start_ticks / os.sysconf("SC_CLK_TCK"))
            if (state in ("Z", "X") or group != pid or session != pid
                    or age < self.ORPHAN_MIN_AGE_S or not self._is_reaper(parent)):
                return None
            args = self._proc_args(proc)
            if (len(args) != 5
                    or Path(args[0]).resolve() != Path("/usr/bin/python3").resolve()
                    or args[1:] != [str(self.ros_setup.parent / "bin" / "ros2"), "launch",
                                    "openarmx_bimanual_moveit_config",
                                    "robot1_reachability.launch.py"]):
                return None
            if (proc / "cwd").resolve(strict=True) != self.workspace_root:
                return None
            env = dict(item.split(b"=", 1) for item in
                       (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
            if (env.get(b"OPENARMX_ROS_OWNER") != os.fsencode(str(self.workspace_root) + ":painting")
                    or env.get(b"ROS_DOMAIN_ID", b"0") != os.fsencode(os.environ.get("ROS_DOMAIN_ID", "0"))
                    or env.get(b"ROS_LOCALHOST_ONLY", b"0") != os.fsencode(os.environ.get("ROS_LOCALHOST_ONLY", "0"))):
                return None
            for key in ("RMW_IMPLEMENTATION", "CYCLONEDDS_URI", "ROS_DISCOVERY_SERVER",
                        "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE",
                        "ROS_SECURITY_ENABLE", "ROS_SECURITY_STRATEGY", "ROS_SECURITY_KEYSTORE"):
                if env.get(os.fsencode(key), b"") != os.fsencode(os.environ.get(key, "")):
                    return None
            if not self._holds_launch_lock(proc, lock_stat):
                return None
            return AbandonedLaunch(pid, parent, start_ticks)
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            # Inaccessible /proc, raced process exit or missing owner marker:
            # never guess its identity, never send a signal.
            return None

    def _find_abandoned_launch(self, lock_stat):
        candidates = [candidate for proc in self._proc_root.iterdir()
                      if proc.name.isdigit()
                      for candidate in (self._abandoned_launch(proc, lock_stat),)
                      if candidate is not None]
        return candidates[0] if len(candidates) == 1 else None

    def _recover_abandoned_launch(self, cancel_event=None):
        """Recover a verified detached analysis launch, never a live owner.

        Serialize competing recovery attempts. Only graceful SIGINT through
        a pidfd is permitted; PID reuse cannot redirect a signal. A complete
        empty DDS discovery and fresh identity proof are required immediately
        before shutdown. If anything is ambiguous, keep the old runtime.
        """
        cancelled = lambda: cancel_event is not None and cancel_event.is_set()
        if (cancelled() or os.environ.get("OPENARMX_ROS_OWNER") != str(self.workspace_root) + ":painting"
                or not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal")):
            return False
        recovery_guard = lock_fd = pidfd = None
        try:
            recovery_guard = os.open(str(self.launch_lock_path) + ".recovery",
                                     os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            recovery_stat = os.fstat(recovery_guard)
            if (not stat.S_ISREG(recovery_stat.st_mode) or recovery_stat.st_uid != os.getuid()
                    or recovery_stat.st_nlink != 1):
                return False
            fcntl.flock(recovery_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fd = os.open(self.launch_lock_path, os.O_RDWR | os.O_NOFOLLOW)
            lock_stat = os.fstat(lock_fd)
            if (not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != os.getuid()
                    or lock_stat.st_nlink != 1):
                return False
            def slot_released():
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except BlockingIOError:
                    return False
            if slot_released():
                return True
            candidate = self._find_abandoned_launch(lock_stat)
            if candidate is None or cancelled():
                return False
            pidfd = os.pidfd_open(candidate.pid)
            proc = self._proc_root / str(candidate.pid)
            if self._abandoned_launch(proc, lock_stat) != candidate:
                return False
            # The earlier readiness failure could have been transient.
            if self._existing_runtime() or cancelled():
                return False
            if self._abandoned_launch(proc, lock_stat) != candidate:
                return False
            # Persist a single shutdown request per process identity and boot.
            # Multiple GUI instances or repeated retries must not send repeated
            # SIGINTs (which a launcher may interpret as escalation).
            identity = {"boot": (self._proc_root / "sys/kernel/random/boot_id").read_text().strip(),
                        "pid": candidate.pid, "start_ticks": candidate.start_ticks}
            previous = os.read(recovery_guard, 4096)
            if previous and json.loads(previous) == identity:
                return False
            os.lseek(recovery_guard, 0, os.SEEK_SET)
            os.ftruncate(recovery_guard, 0)
            payload = json.dumps(identity).encode("utf-8")
            if os.write(recovery_guard, payload) != len(payload):
                return False
            os.fsync(recovery_guard)
            if cancelled() or self._abandoned_launch(proc, lock_stat) != candidate:
                return False
            print(f"[REACHABILITY] Verified abandoned Robot1 analysis launch PID {candidate.pid}; "
                  "requesting graceful shutdown before automatic restart.", flush=True)
            signal.pidfd_send_signal(pidfd, signal.SIGINT)
            deadline = time.monotonic() + self.ORPHAN_SHUTDOWN_WAIT_S
            while not cancelled():
                if slot_released():
                    print("[REACHABILITY] Abandoned launch slot released.", flush=True)
                    return True
                if time.monotonic() >= deadline:
                    break
                if cancel_event is not None:
                    cancel_event.wait(.25)
                else:
                    time.sleep(.25)
            # Never SIGKILL or bypass a lock still held by a child.
            return False
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return False
        finally:
            for fd in (pidfd, lock_fd, recovery_guard):
                if fd is not None:
                    os.close(fd)

    @property
    def waiting_for_launch_slot(self):
        """Allow the GUI health monitor to retry a contended slot later."""
        return self._last_startup_failure.startswith("MoveIt launch slot still occupied")

    def ensure_ready(self, *, target="trajectory", cancel_event=None,
                     startup_timeout_s=35., attempts=2, poll_interval_s=1.):
        """Supervisor for the application-owned hardware-free planning runtime.

        Wait for genuine service/model readiness, including slow DDS startup.
        Only a confirmed crashed owned launch or a verified abandoned,
        undiscoverable app-owned analysis launch may be restarted.
        A contended launch slot is retried until discovery succeeds or the
        slot becomes available. External runtimes are never stopped.
        No robot motion commands are sent.
        """
        if target not in ("trajectory", "workspace"):
            raise ValueError("Unknown readiness target")
        cancelled = lambda: cancel_event is not None and cancel_event.is_set()
        cancelled_result = lambda: self.blocked("MoveIt startup cancelled.")
        def pause():
            if cancel_event is not None:
                return cancel_event.wait(poll_interval_s)
            time.sleep(poll_interval_s)
            return False
        def ready(value):
            return bool(value[target+"_ready"])
        def duplicate(value):
            return "duplicate" in value["trajectory_reason"].lower()

        self._last_startup_failure = ""
        if cancelled():
            return cancelled_result()
        result = self.readiness()
        if ready(result):
            return result
        # If a healthy trajectory runtime lacks stricter workspace parameters,
        # restarting it will not repair configuration; retain it untouched.
        if target == "workspace" and result["trajectory_ready"]:
            return result

        for attempt in range(max(1, attempts)):
            if cancelled():
                return cancelled_result()
            if duplicate(result):
                # A duplicate graph is not proof that our process has crashed.
                # Keep both processes untouched and require fresh unambiguous
                # discovery before analysis, rather than disrupting a healthy launch.
                result = {**result}
                for key in ("trajectory_reason", "workspace_reason"):
                    result[key] += " External ROS nodes were left untouched; live launches were not restarted."
                return result
            if cancelled():
                return cancelled_result()
            try:
                status = self.start()
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                self._last_startup_failure = "Startup: " + str(exc)
                result = self.readiness()
                if ready(result):
                    self._last_startup_failure = ""
                    return result
                if attempt+1 == attempts:
                    return self.with_launch_diagnostic(result)
                if pause():
                    return cancelled_result()
                continue

            deadline = time.monotonic() + startup_timeout_s
            while not cancelled():
                result = self.readiness()
                if ready(result) or (target == "workspace" and result["trajectory_ready"]):
                    self._last_startup_failure = ""
                    return result
                if duplicate(result):
                    break
                if status not in ("already_available", "launch_slot_busy") and (
                        not self.owns_running_runtime() or self.move_group_child_failed()):
                    break  # Parent or critical child exited; retry immediately.
                if time.monotonic() >= deadline:
                    break
                if pause() or cancelled():
                    return cancelled_result()
                if status == "launch_slot_busy" and time.monotonic() < deadline:
                    try:
                        next_status = self.start(report_busy=False)
                    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                        # Inconclusive discovery cannot authorize a launch.
                        # Continue polling within this bounded window.
                        continue
                    if next_status in ("started", "already_started"):
                        # Give the newly acquired runtime its own startup budget.
                        deadline = time.monotonic() + startup_timeout_s
                    status = next_status
            if cancelled():
                return cancelled_result()

            # A transient discovery/service timeout is NOT a crash. Preserve
            # a live parent and child. The monitor will continue probing, and
            # the operator can request a new verification at any time.
            if status in ("already_available", "launch_slot_busy") and not self.owns_running_runtime():
                if duplicate(result):
                    return {**result, "trajectory_reason":result["trajectory_reason"]+
                            " External ROS nodes were left untouched."}
                if status == "launch_slot_busy":
                    if (attempt+1 < max(1, attempts)
                            and "no global /move_group" in result["trajectory_reason"].lower()
                            and self._recover_abandoned_launch(cancel_event)):
                        # The old launch released its lock. start() must still
                        # perform duplicate-safe discovery and acquire the slot.
                        continue
                    if cancelled():
                        return cancelled_result()
                    self._last_startup_failure = (
                        "MoveIt launch slot still occupied by another local process; "
                        "automatic discovery/retry will continue. No safely recoverable "
                        "abandoned analysis launch was verified, or shutdown is pending. "
                        "Close a stuck older launch from its original application or terminal. "
                        f"Log: {self.log_path}")
                    return self.with_launch_diagnostic(result)
                # A previously discovered external runtime may have exited.
                # Only fresh discovery + lock acquisition can authorize a launch.
                if ("no global /move_group" in result["trajectory_reason"].lower()
                        and attempt+1 < max(1, attempts)):
                    if pause():
                        return cancelled_result()
                    continue
                return result
            self._last_startup_failure = self.launch_diagnostic()
            if self.owns_running_runtime():
                if not self.move_group_child_failed():
                    self._last_startup_failure = (
                        "Owned MoveIt launch retained; readiness was not verified. "
                        + self._last_startup_failure)
                    return self.with_launch_diagnostic(result)
                self.stop()  # Parent is alive, but the critical child died.
            if attempt+1 < attempts and pause():
                return cancelled_result()

        return self.with_launch_diagnostic(result)

    def start(self, *, report_busy=True):
        """Reuse a discovered runtime; serialize app-owned launches per local ROS domain."""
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

            # Discover first to reuse an already visible runtime, including one
            # launched manually. Discovery failures never authorize a launch.
            if self._existing_runtime():
                print("[REACHABILITY] Existing Robot1 MoveIt runtime discovered; leaving it untouched.", flush=True)
                return "already_available"

            guard = os.open(self.launch_lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if report_busy:
                        print("[REACHABILITY] MoveIt launch slot occupied; waiting for discovery or automatic acquisition.", flush=True)
                    return "launch_slot_busy"
                # Recheck after acquiring the lock; another app or external
                # runtime may have appeared between discovery and acquisition.
                if self._existing_runtime():
                    return "already_available"

                command = (
                    self._shell_prefix()
                    + "exec ros2 launch "
                    "openarmx_bimanual_moveit_config "
                    "robot1_reachability.launch.py"
                )
                self._launch_log_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
                self._log_file = self.log_path.open("a", encoding="utf-8")
                self._log_file.write(
                    f"\n[REACHABILITY] Starting Robot1 reachability MoveIt runtime. "
                    f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}\n"
                )
                self._log_file.flush()
                try:
                    self._process = subprocess.Popen(
                        ["bash", "-c", command],
                        cwd=str(self.workspace_root),
                        env=os.environ.copy(),
                        stdin=subprocess.DEVNULL,
                        stdout=self._log_file,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                        # Retain the lock if the app exits unexpectedly while
                        # its launch parent is still alive.
                        pass_fds=(guard,),
                    )
                except Exception:
                    self._log_file.close()
                    self._log_file = None
                    raise
                # The child inherited this open file description. Closing the
                # GUI's copy in finally leaves the lock with the launch and any
                # inheriting children, rather than with a surviving GUI.
                print(
                    "[REACHABILITY] Robot1 MoveIt startup requested. "
                    f"Launch log: {self.log_path}", flush=True,
                )
                return "started"
            finally:
                if guard is not None:
                    os.close(guard)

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

