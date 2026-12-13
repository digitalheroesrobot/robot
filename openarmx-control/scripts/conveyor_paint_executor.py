#!/usr/bin/env python3
"""Camera-independent conveyor painting coordinator.

The selected source CSV is preserved. A temporary CSV is generated with the
conveyor translation superimposed on the 50 mm/s product-relative TCP path.
The existing MoveIt executor performs its normal full-job preflight and
execution for both simulation and the real robot.
"""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SNAPSHOT_PATH = Path("/tmp/openarmx_paint_visualization_snapshot.json")
STOP_REQUESTED = False
CHILD = None
EVENT_LOG_PATH = None


def record_event(event, **details):
    if not EVENT_LOG_PATH:
        return
    payload = {
        "event": str(event),
        "wall_time_unix": time.time(),
        "monotonic_seconds": time.monotonic(),
        **details,
    }
    with open(EVENT_LOG_PATH, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    if CHILD is not None and CHILD.poll() is None:
        try:
            CHILD.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass


def write_snapshot(csv_path, x, y, z, rpy, sequence):
    payload = {
        "frame_id": "world",
        "sequence": int(sequence),
        "csv_path": str(Path(csv_path).resolve()),
        "position": [float(x), float(y), float(z)],
        "rpy": [float(value) for value in rpy],
    }
    temporary = SNAPSHOT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, SNAPSHOT_PATH)


def load_and_transform_csv(source, destination, conveyor_m_s, world_direction, relative_m_s, base_yaw_deg):
    with source.open("r", newline="", encoding="utf-8-sig") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        if not reader.fieldnames:
            raise ValueError("CSV header is missing.")
        fieldnames = list(reader.fieldnames)
        normalized = {name.strip().lower(): name for name in fieldnames}
        required = {"x", "y", "z", "qx", "qy", "qz", "qw", "group_id"}
        missing = required - set(normalized)
        if missing:
            raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))
        rows = list(reader)

    if not rows:
        raise ValueError("CSV contains no trajectory points.")

    previous = None
    cumulative_distance = 0.0
    transformed = []
    yaw = math.radians(float(base_yaw_deg))
    local_x_per_world_x = math.cos(yaw)
    local_y_per_world_x = -math.sin(yaw)
    for index, row in enumerate(rows):
        try:
            point = tuple(float(row[normalized[key]]) for key in ("x", "y", "z"))
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid XYZ at CSV waypoint {index + 1}: {error}") from error
        if not all(math.isfinite(value) for value in point):
            raise ValueError(f"Non-finite XYZ at CSV waypoint {index + 1}.")
        if previous is not None:
            cumulative_distance += math.dist(previous, point)
        previous = point
        world_shift = world_direction * conveyor_m_s * cumulative_distance / relative_m_s
        row_copy = dict(row)
        row_copy[normalized["x"]] = f"{point[0] + local_x_per_world_x * world_shift:.9f}"
        row_copy[normalized["y"]] = f"{point[1] + local_y_per_world_x * world_shift:.9f}"
        transformed.append(row_copy)

    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, dialect=dialect)
        writer.writeheader()
        writer.writerows(transformed)
    return cumulative_distance


def animate_wait(initial_x, target_x, speed_m_s, y, z, rpy, source_csv):
    distance = abs(target_x - initial_x)
    direction = 1.0 if target_x >= initial_x else -1.0
    duration = distance / speed_m_s if speed_m_s > 0.0 else 0.0
    started = time.monotonic()
    sequence = 0
    while True:
        if STOP_REQUESTED:
            return False, direction
        elapsed = min(time.monotonic() - started, duration)
        x = initial_x + direction * speed_m_s * elapsed
        write_snapshot(source_csv, x, y, z, rpy, sequence)
        sequence += 1
        if elapsed >= duration:
            break
        time.sleep(0.02)
    write_snapshot(source_csv, target_x, y, z, rpy, sequence)
    return True, direction


def measure_csv_path(source):
    with source.open("r", newline="", encoding="utf-8-sig") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        if not reader.fieldnames:
            raise ValueError(f"CSV header is missing: {source}")
        normalized = {name.strip().lower(): name for name in reader.fieldnames}
        if not {"x", "y", "z"}.issubset(normalized):
            raise ValueError(f"CSV is missing XYZ columns: {source}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no trajectory points: {source}")
    previous = None
    length = 0.0
    for index, row in enumerate(rows):
        try:
            point = tuple(float(row[normalized[key]]) for key in ("x", "y", "z"))
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid XYZ at waypoint {index + 1} in {source}: {error}") from error
        if not all(math.isfinite(value) for value in point):
            raise ValueError(f"Non-finite XYZ at waypoint {index + 1} in {source}.")
        if previous is not None:
            length += math.dist(previous, point)
        previous = point
    return length


def stop_children(children):
    for job in children.values():
        process = job.get("process")
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 8.0
    for job in children.values():
        process = job.get("process")
        if process is None or process.poll() is not None:
            continue
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.terminate()
    for job in children.values():
        process = job.get("process")
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    global EVENT_LOG_PATH, STOP_REQUESTED
    parser = argparse.ArgumentParser(description="Run independent robot CSV jobs at World X conveyor triggers.")
    parser.add_argument("--initial-x", required=True, type=float)
    parser.add_argument("--target-x", required=True, type=float)
    parser.add_argument("--product-y", required=True, type=float)
    parser.add_argument("--product-z", required=True, type=float)
    parser.add_argument("--product-rpy", nargs=3, required=True, type=float)
    parser.add_argument("--conveyor-speed-mm-s", required=True, type=float)
    parser.add_argument("--relative-tcp-speed-mm-s", type=float, default=50.0)
    for robot in (1, 2, 3):
        parser.add_argument(f"--robot{robot}-csv", required=True)
        parser.add_argument(f"--robot{robot}-executor", required=True)
        parser.add_argument(f"--robot{robot}-start-x", required=True, type=float)
        parser.add_argument(f"--robot{robot}-velocity-scale", type=float, default=1.0)
        parser.add_argument(f"--robot{robot}-acceleration-scale", type=float, default=0.8)
        parser.add_argument(f"--robot{robot}-position-tolerance-mm", type=float, default=10.0)
        parser.add_argument(f"--robot{robot}-orientation-tolerance-deg", type=float, default=3.0)
    args = parser.parse_args()

    numeric = [args.initial_x, args.target_x, args.product_y, args.product_z,
               args.conveyor_speed_mm_s, args.relative_tcp_speed_mm_s, *args.product_rpy]
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Conveyor job contains non-finite parameters.")
    if not 0.0 < args.conveyor_speed_mm_s <= 30.0:
        raise ValueError("Conveyor speed must be greater than 0 and no more than 30 mm/s.")
    if args.relative_tcp_speed_mm_s != 50.0:
        raise ValueError("The product-relative TCP speed is fixed at 50 mm/s.")
    direction = 1.0 if args.target_x > args.initial_x else -1.0
    if abs(args.target_x - args.initial_x) <= 1e-6:
        raise ValueError("Target X must differ from the initial product X.")
    speed_m_s = args.conveyor_speed_mm_s / 1000.0
    relative_m_s = args.relative_tcp_speed_mm_s / 1000.0
    jobs = []
    for robot in (1, 2, 3):
        source = Path(getattr(args, f"robot{robot}_csv")).expanduser().resolve()
        executor = Path(getattr(args, f"robot{robot}_executor")).expanduser().resolve()
        trigger_x = float(getattr(args, f"robot{robot}_start_x"))
        velocity = float(getattr(args, f"robot{robot}_velocity_scale"))
        acceleration = float(getattr(args, f"robot{robot}_acceleration_scale"))
        position_tolerance = float(getattr(args, f"robot{robot}_position_tolerance_mm"))
        orientation_tolerance = float(getattr(args, f"robot{robot}_orientation_tolerance_deg"))
        if not source.is_file() or not executor.is_file():
            raise FileNotFoundError(f"Robot {robot} CSV or executor is unavailable.")
        if not math.isfinite(trigger_x) or not min(args.initial_x, args.target_x) <= trigger_x <= max(args.initial_x, args.target_x):
            raise ValueError(f"Robot {robot} World CSV start X is outside the conveyor travel range.")
        if not 0.0 < velocity <= 1.0 or not 0.01 <= acceleration <= 3.0:
            raise ValueError(f"Robot {robot} motion scales are invalid.")
        if not 0.1 <= position_tolerance <= 50.0 or not 0.1 <= orientation_tolerance <= 180.0:
            raise ValueError(f"Robot {robot} TCP verification tolerances are invalid.")
        path_length = measure_csv_path(source)
        duration = path_length / relative_m_s
        remaining = abs(args.target_x - trigger_x) / speed_m_s
        if duration > remaining:
            raise ValueError(
                f"Robot {robot} CSV needs {duration:.1f}s but only {remaining:.1f}s of conveyor travel remains after its trigger."
            )
        jobs.append({
            "robot": robot, "source": source, "executor": executor,
            "trigger_x": trigger_x, "velocity": velocity,
            "acceleration": acceleration, "position_tolerance": position_tolerance,
            "orientation_tolerance": orientation_tolerance, "path_length": path_length,
            "duration": duration, "started": False, "process": None, "temporary": None,
        })

    EVENT_LOG_PATH = f"/tmp/openarmx_conveyor_measurement_{os.getpid()}.jsonl"
    Path(EVENT_LOG_PATH).unlink(missing_ok=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    for job in jobs:
        print(
            f"ROBOT {job['robot']} AUTO CSV TRIGGER: WORLD X={job['trigger_x']:.3f} m; "
            f"CSV={job['source'].name}; estimated path={job['path_length']:.3f} m.",
            flush=True,
        )
    print("CONVEYOR AUTO-START: ROBOT 1, ROBOT 2, AND ROBOT 3 ARE ARMED.", flush=True)
    record_event("AUTO_START_ARMED", triggers={str(job['robot']): job['trigger_x'] for job in jobs})

    children = {}
    temporary_files = []
    gate_files = []
    sequence = 0
    failure = None
    completed_successfully = False
    try:
        write_snapshot(jobs[0]["source"], args.initial_x, args.product_y, args.product_z, args.product_rpy, sequence)
        sequence += 1
        for job in jobs:
            fd, temporary_name = tempfile.mkstemp(prefix=f"openarmx_robot{job['robot']}_conveyor_", suffix=".csv")
            os.close(fd)
            transformed_csv = Path(temporary_name)
            base_yaw = {1: 180.0, 2: 60.0, 3: 90.0}[job["robot"]]
            load_and_transform_csv(
                job["source"], transformed_csv, speed_m_s,
                direction, relative_m_s, base_yaw,
            )
            temporary_files.append(transformed_csv)
            ready_file = Path(f"/tmp/openarmx_conveyor_{os.getpid()}_robot{job['robot']}.ready")
            trigger_file = Path(f"/tmp/openarmx_conveyor_{os.getpid()}_robot{job['robot']}.trigger")
            ready_file.unlink(missing_ok=True)
            trigger_file.unlink(missing_ok=True)
            gate_files.extend((ready_file, trigger_file))
            child_log = f"{EVENT_LOG_PATH}.robot{job['robot']}"
            child_environment = os.environ.copy()
            child_environment["OPENARMX_CONVEYOR_EVENT_LOG"] = child_log
            command = [
                sys.executable, str(job["executor"]), "--csv", str(transformed_csv),
                "--velocity-scale", f"{job['velocity']:.2f}",
                "--acceleration-scale", f"{job['acceleration']:.2f}",
                "--verify-position-tolerance-mm", f"{job['position_tolerance']:.1f}",
                "--verify-orientation-tolerance-deg", f"{job['orientation_tolerance']:.1f}",
                "--ready-file", str(ready_file),
                "--trigger-file", str(trigger_file),
            ]
            job["temporary"] = transformed_csv
            job["ready_file"] = ready_file
            job["trigger_file"] = trigger_file
            job["process"] = subprocess.Popen(command, env=child_environment, start_new_session=True)
            children[job["robot"]] = job
            record_event("ROBOT_PREFLIGHT_LAUNCHED", robot=job["robot"], csv=str(job["source"]), pid=job["process"].pid)
            print(f"ROBOT {job['robot']} CSV PREFLIGHT STARTED; WAITING FOR FULL-JOB PLAN.", flush=True)

        preflight_started = time.monotonic()
        print("WAITING FOR ALL THREE ROBOT FULL-JOB PREFLIGHTS; CONVEYOR REMAINS STOPPED.", flush=True)
        while not STOP_REQUESTED and not all(job["ready_file"].is_file() for job in jobs):
            write_snapshot(jobs[0]["source"], args.initial_x, args.product_y, args.product_z, args.product_rpy, sequence)
            sequence += 1
            for job in jobs:
                exit_code = job["process"].poll()
                if exit_code is not None and not job["ready_file"].is_file():
                    failure = f"Robot {job['robot']} full-job preflight failed with exit code {exit_code}."
                    record_event("ROBOT_PREFLIGHT_FAILED", robot=job["robot"], exit_code=exit_code)
                    STOP_REQUESTED = True
                    break
            if time.monotonic() - preflight_started > 300.0:
                failure = "Timed out waiting for all three robot full-job preflights."
                STOP_REQUESTED = True
                break
            if not STOP_REQUESTED:
                time.sleep(0.05)
        if STOP_REQUESTED:
            stop_children(children)
            print(f"AUTO CSV START ABORTED BEFORE CONVEYOR MOTION: {failure or 'STOP requested'}", file=sys.stderr, flush=True)
            return 1 if failure else 130

        record_event("ALL_ROBOT_PREFLIGHTS_READY")
        print("ALL THREE ROBOT FULL-JOB PREFLIGHTS PASSED. CONVEYOR STARTING.", flush=True)
        started_at = time.monotonic()
        previous_x = args.initial_x
        total_distance = abs(args.target_x - args.initial_x)
        while not STOP_REQUESTED:
            elapsed = time.monotonic() - started_at
            travelled = min(elapsed * speed_m_s, total_distance)
            current_x = args.target_x if travelled >= total_distance else args.initial_x + direction * travelled
            write_snapshot(jobs[0]["source"], current_x, args.product_y, args.product_z, args.product_rpy, sequence)
            sequence += 1
            for job in jobs:
                if job["started"]:
                    continue
                trigger = job["trigger_x"]
                crossed = (previous_x <= trigger <= current_x) if direction > 0 else (previous_x >= trigger >= current_x)
                if not crossed:
                    continue
                job["trigger_file"].write_text("START\\n", encoding="utf-8")
                job["started"] = True
                job["trigger_time"] = time.monotonic()
                record_event("ROBOT_CSV_TRIGGERED", robot=job["robot"], trigger_x_m=trigger, csv=str(job["source"]), pid=job["process"].pid)
                print(f"ROBOT {job['robot']} CSV AUTO-STARTED AT WORLD X={current_x:.3f} m.", flush=True)
            previous_x = current_x
            for robot, job in children.items():
                exit_code = job["process"].poll()
                if exit_code is None:
                    continue
                if exit_code != 0:
                    failure = f"Robot {robot} CSV executor failed with exit code {exit_code}."
                    record_event("ROBOT_CSV_FAILED", robot=robot, exit_code=exit_code)
                    print(f"{failure} Stopping all robot CSV jobs and the conveyor.", file=sys.stderr, flush=True)
                    STOP_REQUESTED = True
                    break
                if not job["started"]:
                    failure = f"Robot {robot} CSV executor exited before its World X trigger."
                    STOP_REQUESTED = True
                    break
                if not job.get("completed"):
                    job["completed"] = True
                    record_event("ROBOT_CSV_COMPLETED", robot=robot, exit_code=exit_code)
                    print(f"ROBOT {robot} CSV COMPLETED.", flush=True)
            if travelled >= total_distance:
                break
            time.sleep(0.02)

        if STOP_REQUESTED:
            stop_children(children)
            record_event("CONVEYOR_AUTO_START_STOPPED", product_x_m=previous_x, failure=failure)
            return 1 if failure else 130

        missing = [job["robot"] for job in jobs if not job["started"]]
        if missing:
            raise RuntimeError("No trigger crossing occurred for robots: " + ", ".join(map(str, missing)))
        write_snapshot(jobs[0]["source"], args.target_x, args.product_y, args.product_z, args.product_rpy, sequence)
        print(f"CONVEYOR REACHED END X={args.target_x:.3f} m; WAITING FOR ACTIVE CSV JOBS.", flush=True)
        while any(job["process"].poll() is None for job in children.values()) and not STOP_REQUESTED:
            for job in children.values():
                code = job["process"].poll()
                if code is not None and code != 0:
                    failure = f"Robot {job['robot']} CSV executor failed with exit code {code}."
                    STOP_REQUESTED = True
                    break
                if code == 0 and not job.get("completed"):
                    job["completed"] = True
                    record_event("ROBOT_CSV_COMPLETED", robot=job["robot"], exit_code=code)
                    print(f"ROBOT {job['robot']} CSV COMPLETED.", flush=True)
            if not STOP_REQUESTED:
                time.sleep(0.05)
        if STOP_REQUESTED:
            stop_children(children)
            return 1 if failure else 130
        record_event("CONVEYOR_AUTO_START_COMPLETED", product_x_m=args.target_x)
        print("ALL THREE ROBOT CSV JOBS COMPLETED; CONVEYOR AUTO-START CYCLE FINISHED.", flush=True)
        print("PROGRAM_END: CSV TCP PATH COMPLETED", flush=True)
        completed_successfully = True
        return 0
    finally:
        if not completed_successfully:
            stop_children(children)
        for temporary in temporary_files:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        for gate_file in gate_files:
            try:
                gate_file.unlink(missing_ok=True)
            except OSError:
                pass

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"CONVEYOR PAINTING ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
