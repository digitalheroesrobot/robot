
#!/usr/bin/env python3

from pathlib import Path
import json
import runpy
import sys
import threading

# Set the same domain for all ROS subprocesses before loading the application.
runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "ros_network.py"))["bootstrap"]("painting")

from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import QObject, QProcess, QTimer, QThread

from app.main_window import MainWindow
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from ui.hud import load_local_fonts, apply_hud_style


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RuntimeRetryWorker(QThread):
    """Bounded runtime recovery outside the GUI thread."""
    def __init__(self, runtime, allow_restart, parent=None):
        super().__init__(parent)
        self.runtime=runtime
        self.allow_restart=allow_restart
        self.cancel_event=threading.Event()
        self.result=runtime.blocked("MoveIt retry did not complete.")

    def run(self):
        try:
            self.result=self.runtime.retry(allow_restart=self.allow_restart,
                                           cancel_event=self.cancel_event)
        except Exception as exc:
            self.result=self.runtime.blocked(f"MoveIt retry failed: {exc}")


class RuntimeReadinessMonitor(QObject):
    """Run the read-only health check asynchronously in the app's ROS environment."""
    def __init__(self, window, runtime):
        super().__init__(window)
        self.window=window
        self.runtime=runtime
        self.retry_worker=None
        self.stopping=False
        self.window.runtime_retry_button.clicked.connect(self.retry)
        self.process=QProcess(self)
        self.process.setProgram("bash")
        self.process.setArguments(["-c",runtime.probe_command()])
        self.process.setWorkingDirectory(str(runtime.workspace_root))
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.timer=QTimer(self)
        self.timer.setInterval(8000)
        self.timer.timeout.connect(self.check)
        self.watchdog=QTimer(self)
        self.watchdog.setSingleShot(True)
        self.watchdog.setInterval(30000)
        self.watchdog.timeout.connect(self._timeout)

    def start(self):
        self.timer.start()
        self.check()

    def check(self):
        if self.stopping or self.retry_worker is not None or self.window._operation_running or self.process.state()!=QProcess.ProcessState.NotRunning:
            return
        self.process.start()
        self.watchdog.start()

    def _publish(self, result):
        self.window.set_runtime_readiness(
            result["trajectory_ready"] is True,result["workspace_ready"] is True,
            str(result["trajectory_reason"]),str(result["workspace_reason"]))

    def retry(self):
        if self.stopping or self.retry_worker is not None or self.window._operation_running:
            return
        allow_restart=self.runtime.owns_running_runtime()
        if allow_restart:
            answer=QMessageBox.question(
                self.window,"Retry ROS / MoveIt",
                "Retry may restart the application-owned Robot 1 reachability launch. "
                "Only continue when the robot is idle and you are using the simulation runtime. "
                "External ROS nodes, including other robots, will not be stopped.\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,QMessageBox.No)
            if answer!=QMessageBox.Yes or self.window._operation_running:
                return
        self.retry_worker=RuntimeRetryWorker(self.runtime,allow_restart,self)
        self.window.set_runtime_retry_busy(True)
        self.window.set_runtime_readiness(False,False,"Retrying ROS / MoveIt…","Retrying ROS / MoveIt…")
        self.watchdog.stop()
        # Suppress any stale probe result while recovery is in progress.
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.kill()
        self.retry_worker.finished.connect(self._retry_finished)
        self.retry_worker.start()

    def _retry_finished(self):
        worker=self.retry_worker
        if worker is None:
            return
        self.retry_worker=None
        if not self.stopping:
            self._publish(worker.result)
            self.window.set_runtime_retry_busy(False)
        worker.deleteLater()

    def _blocked(self, reason):
        if not self.stopping and self.retry_worker is None:
            self.window.set_runtime_readiness(False,False,reason,reason)

    def _timeout(self):
        self._blocked("Read-only MoveIt readiness probe timed out.")
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.kill()

    def _error(self, _):
        self.watchdog.stop()
        self._blocked("Cannot run MoveIt readiness probe: "+self.process.errorString())

    def _finished(self, code, _):
        self.watchdog.stop()
        stdout=bytes(self.process.readAllStandardOutput()).decode("utf-8","replace")
        stderr=bytes(self.process.readAllStandardError()).decode("utf-8","replace")
        if self.stopping or self.retry_worker is not None:
            return
        prefix="ROBOT1_READINESS_JSON="
        rows=[line[len(prefix):] for line in stdout.splitlines() if line.startswith(prefix)]
        if code!=0 or not rows:
            self._blocked("MoveIt readiness check failed. "+(stderr.strip().splitlines()[-1] if stderr.strip() else f"Exit code {code}"))
            return
        try:
            result=json.loads(rows[-1])
            self._publish(result)
        except (ValueError,KeyError,TypeError):
            self._blocked("Invalid MoveIt readiness response.")

    def stop(self):
        self.stopping=True
        self.timer.stop()
        self.watchdog.stop()
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(2000)
        worker=self.retry_worker
        if worker is not None:
            worker.cancel_event.set()
            # The ROS subprocess calls have finite timeouts. Do not destroy a
            # running QThread or race application shutdown with a new launch.
            worker.wait()
            self.retry_worker=None
            worker.deleteLater()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OpenArmX Painting Control System")

    reachability_runtime = Robot1ReachabilityRuntime(PROJECT_ROOT.parent)
    try:
        reachability_runtime.start()
    except Exception as exc:
        print(
            f"[REACHABILITY] Automatic Robot1 MoveIt startup failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        print(
            f"[REACHABILITY] Check launch log: {reachability_runtime.log_path}",
            file=sys.stderr,
            flush=True,
        )

    fonts = load_local_fonts(PROJECT_ROOT)
    apply_hud_style(app, fonts)

    window = MainWindow(
        project_root=PROJECT_ROOT,
        fonts=fonts,
    )

    monitor=RuntimeReadinessMonitor(window,reachability_runtime)
    app.aboutToQuit.connect(monitor.stop)
    app.aboutToQuit.connect(reachability_runtime.stop)
    window.show()
    monitor.start()

    try:
        return app.exec()
    finally:
        monitor.stop()
        reachability_runtime.stop()


if __name__ == "__main__":
    sys.exit(main())
