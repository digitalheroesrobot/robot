"""Bounded, scrollable stationary analysis results; no long QMessageBox label."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton


class FixedXResultsDialog(QDialog):
    RESTORE = 2

    def __init__(self, summary, details, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Analyse trajectory 2 — stationary product")
        layout = QVBoxLayout(self)
        heading = QLabel("\n".join(summary))
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        layout.addWidget(heading)
        report = QPlainTextEdit()
        report.setObjectName("fixedXResultsReport")
        report.setReadOnly(True)
        report.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        report.setPlainText("\n".join(details))
        report.setMinimumSize(0, 0)
        layout.addWidget(report, 1)
        buttons = QHBoxLayout()
        restore = QPushButton("Restore original route")
        restore.clicked.connect(lambda: self.done(self.RESTORE))
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        buttons.addWidget(restore)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        screen = parent.screen() if parent is not None else self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(820, max(320, available.width()-80)),
                        min(680, max(220, available.height()-100)))
        else:
            self.resize(760, 540)
