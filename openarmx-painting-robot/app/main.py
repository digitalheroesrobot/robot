
#!/usr/bin/env python3

from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
from ui.hud import load_local_fonts, apply_hud_style


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OpenArmX Painting Control System")

    reachability_runtime = Robot1ReachabilityRuntime(PROJECT_ROOT.parent)
    app.aboutToQuit.connect(reachability_runtime.stop)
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

    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
