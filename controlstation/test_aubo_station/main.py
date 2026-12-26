#!/usr/bin/env python3
"""Launch the isolated AUBO test station."""

import sys
from PySide6.QtWidgets import QApplication

from .app import AuboTestWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Test AUBO Station")
    app.setStyle("Fusion")
    window = AuboTestWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
