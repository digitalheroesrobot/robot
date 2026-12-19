
#!/usr/bin/env python3

from pathlib import Path
import json
import sys

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QObject, QProcess, QTimer

from app.main_window import MainWindow
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from ui.hud import load_local_fonts, apply_hud_style


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RuntimeReadinessMonitor(QObject):
    """Run the read-only health check asynchronously in the app's ROS environment."""
    def __init__(self, window, probe_path):
        super().__init__(window)
        self.window=window
        self.stopping=False
        self.process=QProcess(self)
        self.process.setProgram(sys.executable)
        self.process.setArguments([str(probe_path)])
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
        if self.stopping or self.window._operation_running or self.process.state()!=QProcess.ProcessState.NotRunning:
            return
        self.process.start()
        self.watchdog.start()

    def _blocked(self, reason):
        if not self.stopping:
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
        if self.stopping:
            return
        prefix="ROBOT1_READINESS_JSON="
        rows=[line[len(prefix):] for line in stdout.splitlines() if line.startswith(prefix)]
        if code!=0 or not rows:
            self._blocked("MoveIt readiness check failed. "+(stderr.strip().splitlines()[-1] if stderr.strip() else f"Exit code {code}"))
            return
        try:
            result=json.loads(rows[-1])
            self.window.set_runtime_readiness(
                result["trajectory_ready"] is True,result["workspace_ready"] is True,
                str(result["trajectory_reason"]),str(result["workspace_reason"]))
        except (ValueError,KeyError,TypeError):
            self._blocked("Invalid MoveIt readiness response.")

    def stop(self):
        self.stopping=True
        self.timer.stop()
        self.watchdog.stop()
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(2000)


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

    monitor=RuntimeReadinessMonitor(window,reachability_runtime.probe_path)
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
