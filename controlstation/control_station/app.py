"""Application bootstrap."""

import sys

from PySide6.QtWidgets import QApplication

from .common import STYLE
from .i18n import get_language, set_language
from .startup import StartupGateDialog
from .window import MainWindow


def main() -> int:
    """Verify the previous ROS session before creating the main interface."""
    app = QApplication(sys.argv)
    set_language(get_language(), persist=False)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    startup_gate = StartupGateDialog()
    if startup_gate.exec() != StartupGateDialog.DialogCode.Accepted:
        return 0

    window = MainWindow()
    # Use the full display area for the operator's work surface.
    window.showFullScreen()
    return app.exec()
