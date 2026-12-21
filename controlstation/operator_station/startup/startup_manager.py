"""Coordinates the startup hardware worker lifecycle."""

from .hardware_worker import HardwareInitializationWorker


class StartupManager:
    def __init__(self, workspace, parent=None):
        self.worker = HardwareInitializationWorker(workspace, parent)

    def start(self):
        self.worker.start()

    def cancel(self):
        self.worker.cancel()
