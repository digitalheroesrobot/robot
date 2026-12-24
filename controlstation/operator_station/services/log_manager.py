"""Central date-based logging and production-session storage for Operator Station."""

import json
import threading
from datetime import datetime
from pathlib import Path

from ..config import LOG_DIRECTORY, LOG_FILENAMES


def log_path(log_key, now=None):
    if log_key not in LOG_FILENAMES:
        raise KeyError(f"Unknown Operator Station log key: {log_key}")
    timestamp = now or datetime.now()
    directory = LOG_DIRECTORY / timestamp.strftime("%Y-%m-%d")
    directory.mkdir(parents=True, exist_ok=True)
    return directory / LOG_FILENAMES[log_key]


def write_log(log_key, event, message="", level="INFO", source="operator_station"):
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    line = f"{timestamp} [{level}] [{source}] {event}"
    if message:
        line += f" {message}"
    try:
        path = log_path(log_key)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
    except OSError:
        pass


def append_production_session(record):
    day = str(record.get("date") or datetime.now().astimezone().strftime("%Y-%m-%d"))
    directory = LOG_DIRECTORY / day
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOG_FILENAMES["production_summary"]
    payload = dict(record)
    payload.setdefault("schema_version", 1)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


def read_production_sessions(day=None):
    day = day or datetime.now().astimezone().strftime("%Y-%m-%d")
    path = LOG_DIRECTORY / day / LOG_FILENAMES["production_summary"]
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if isinstance(record, dict):
                    records.append(record)
            except json.JSONDecodeError:
                write_log(
                    "work_orchestrator",
                    "PRODUCTION_RECORD_INVALID",
                    f"file={path.name} line={line_number}",
                    level="WARNING",
                )
    return records


def _infer_process_log_level(line):
    """Preserve the severity reported by ROS, Python logging, and shell processes."""
    import re

    match = re.search(
        r"(?:^|\\s|\\[)(FATAL|CRITICAL|ERROR|WARN(?:ING)?|INFO|DEBUG|TRACE)(?:\\]|\\s|:)",
        line[:240],
        flags=re.IGNORECASE,
    )
    if not match:
        return "INFO"
    level = match.group(1).upper()
    if level == "WARN":
        return "WARNING"
    if level == "CRITICAL":
        return "FATAL"
    return level


def start_timestamped_reader(pipe, log_key, source, on_line=None):
    """Copy subprocess output to its daily log, timestamping each received line."""
    def consume():
        try:
            while True:
                raw = pipe.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip(chr(13) + chr(10))
                write_log(
                    log_key, "PROCESS_OUTPUT", line,
                    level=_infer_process_log_level(line), source=source,
                )
                if on_line is not None:
                    on_line(line)
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    thread = threading.Thread(target=consume, name=f"{source}-log-reader", daemon=True)
    thread.start()
    return thread
