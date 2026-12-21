#!/usr/bin/env python3
"""Launch the standalone Operator Station."""

import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .startup_splash import StartupSplash


def main():
    workspace = Path.home() / "openarmx_ws"
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    splash = StartupSplash(workspace)
    if splash.exec() != splash.DialogCode.Accepted:
        return 1

    from .hmi import main as run_hmi
    return run_hmi()


if __name__ == "__main__":
    raise SystemExit(main())
