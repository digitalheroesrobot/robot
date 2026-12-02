"""Application bootstrap."""

import sys

from PySide6.QtWidgets import QApplication

from .common import STYLE
from .startup import StartupGateDialog
from .window import MainWindow


def main() -> int:
    """Verify the previous ROS session before creating the main interface."""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    startup_gate = StartupGateDialog()
    if startup_gate.exec() != StartupGateDialog.DialogCode.Accepted:
        return 0

    window = MainWindow()
    window.show()
    return app.exec()
