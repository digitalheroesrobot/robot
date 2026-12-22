"""AT4-only observability. The heartbeat never calls ROS or alters validation."""
from contextlib import contextmanager, nullcontext
import threading
import time


class NullProgress:
    """Keep numerical and other callers unchanged unless reporting is requested."""
    def stage(self, name, total=None, unit="samples"):
        return nullcontext()
    def advance(self):
        pass
    def surface_checked(self):
        pass
    def detail(self, message):
        pass
    def collision_started(self):
        pass
    def collision_finished(self, valid):
        pass
    def collision_failed(self):
        pass


class ValidationProgress:
    """Stage-local counters and cumulative completed collision sample checks.

    One reporting thread takes snapshots even while the main thread waits
    for a synchronous MoveIt response. It does not access the robot or scene.
    """
    def __init__(self, log, interval=5.):
        self.log = log
        self.interval = interval
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.started = time.monotonic()
        self.current = self._stage("initializing AT4", None, "samples")
        self.attempted = self.completed = self.valid = self.rejected = self.aborted = 0
        self.in_flight_since = None
        self.thread = threading.Thread(target=self._heartbeat, name="at4-progress", daemon=True)

    @staticmethod
    def _stage(name, total, unit):
        return dict(name=name, total=total, unit=unit, start=time.monotonic(),
                    count=0, surface=0, detail="")

    def _emit_locked(self, status):
        s = self.current
        now = time.monotonic()
        count = ""
        if s["total"] is not None:
            percent = 100.*s["count"]/s["total"] if s["total"] else 100.
            count = f"; {s['unit']}={s['count']}/{s['total']} ({percent:.1f}%)"
        surface = f"; surface checks={s['surface']}" if s["surface"] else ""
        detail = f"; {s['detail']}" if s["detail"] else ""
        wait = f" ({now-self.in_flight_since:.1f}s)" if self.in_flight_since is not None else ""
        self.log(f"[AT4 PROGRESS] {s['name']} | {status}; elapsed={now-self.started:.1f}s; "
                 f"stage={now-s['start']:.1f}s{count}{surface}; "
                 f"collision checks completed={self.completed}, attempted={self.attempted}, "
                 f"valid={self.valid}, rejected={self.rejected}, interrupted={self.aborted}, "
                 f"in-flight={self.attempted-self.completed-self.aborted}{wait}"
                 f"{detail}")

    def _heartbeat(self):
        while not self.done.wait(self.interval):
            with self.lock:
                self._emit_locked("running")

    def __enter__(self):
        with self.lock:
            self._emit_locked("started")
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self.done.set()
        self.thread.join()
        with self.lock:
            self.current = self._stage("AT4 validation run", None, "samples")
            self._emit_locked("finished" if exc_type is None else "interrupted")

    @contextmanager
    def stage(self, name, total=None, unit="samples"):
        with self.lock:
            previous = self.current
            self.current = self._stage(name, total, unit)
            self._emit_locked("started")
        status = "complete"
        try:
            yield
        except BaseException:
            status = "interrupted"
            raise
        finally:
            with self.lock:
                self._emit_locked(status)
                self.current = previous

    def advance(self):
        with self.lock:
            self.current["count"] += 1

    def surface_checked(self):
        with self.lock:
            self.current["surface"] += 1

    def detail(self, message):
        with self.lock:
            self.current["detail"] = message

    def collision_started(self):
        with self.lock:
            self.attempted += 1
            self.in_flight_since = time.monotonic()

    def collision_finished(self, valid):
        with self.lock:
            self.completed += 1
            self.in_flight_since = None
            self.valid += int(bool(valid))
            self.rejected += int(not valid)
            self.current["count"] += 1
            self.current["detail"] = ""

    def collision_failed(self):
        with self.lock:
            self.aborted += 1
            self.in_flight_since = None
