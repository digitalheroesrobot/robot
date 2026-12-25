"""Observe Qt mouse gestures without interfering with the VTK camera controls."""
from PySide6.QtCore import QEvent, QObject, Qt, QTimer


def framebuffer_position(position, widget_size, render_size):
    """Convert top-left logical Qt pixels to bottom-left VTK framebuffer pixels."""
    x, y = position
    width, height = widget_size
    rw, rh = render_size
    if min(width, height, rw, rh) <= 0 or not (0 <= x < width and 0 <= y < height):
        return None
    return min(rw-1, int(x*rw/width)), rh-1-min(rh-1, int(y*rh/height))


class SurfaceClickObserver(QObject):
    """Recognize a click even when VTK grabs its own interactor event focus."""

    def __init__(self, widget, callback, drag_threshold=5, *, with_modifiers=False):
        super().__init__(widget)
        self.widget = widget
        self.callback = callback
        self.threshold = drag_threshold
        self.with_modifiers = with_modifiers
        self.shift_pressed = False
        self.press = None
        self.dragged = False
        self.pending = []
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._deliver)
        widget.installEventFilter(self)

    @staticmethod
    def _position(event):
        p = event.position() if hasattr(event, "position") else event.localPos()
        return p.x(), p.y()

    def _moved(self, position):
        return max(abs(a-b) for a,b in zip(self.press, position)) > self.threshold

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick) and event.button() == Qt.LeftButton:
            self.press = self._position(event)
            if self.with_modifiers:
                self.shift_pressed = bool(event.modifiers() & Qt.ShiftModifier)
            self.dragged = False
        elif kind == QEvent.MouseMove and self.press is not None:
            self.dragged |= self._moved(self._position(event))
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            position = self._position(event)
            if self.press is not None and not self.dragged and not self._moved(position):
                self.pending.append((position, self.shift_pressed) if self.with_modifiers else position)
                # Pick after VTK has finished handling the release.
                self.timer.start(0)
            self.press = None
        elif kind in (QEvent.Leave, QEvent.Hide, QEvent.UngrabMouse):
            self.press = None
        return False  # always preserve native orbit, pan and zoom

    def _deliver(self):
        pending, self.pending = self.pending, []
        for position in pending:
            if self.with_modifiers:
                self.callback(position[0], shift=position[1])
            else:
                self.callback(position)

    def close(self):
        self.widget.removeEventFilter(self)
        self.timer.stop()
        self.pending.clear()
        self.press = None

