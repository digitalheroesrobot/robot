#!/usr/bin/env python3
"""Camera-independent conveyor painting coordinator.

The selected source CSV is preserved. Temporary CSVs compensate conveyor motion
using each robot velocity scale. Simulation robot executors disable collision
checking and must plan every CSV waypoint before any partial job can execute.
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
    return int(sequence)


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
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--preview-csv", default=None)
    parser.add_argument("--initial-x", required=True, type=float)
    parser.add_argument("--target-x", required=True, type=float)
    parser.add_argument("--product-y", required=True, type=float)
    parser.add_argument("--product-z", required=True, type=float)
    parser.add_argument("--product-rpy", nargs=3, required=True, type=float)
    parser.add_argument("--conveyor-speed-mm-s", required=True, type=float)
    parser.add_argument("--relative-tcp-speed-mm-s", type=float, default=50.0)
    for robot in (1, 2, 3):
        parser.add_argument(f"--robot{robot}-csv", default=None)
        parser.add_argument(f"--robot{robot}-executor", default=None)
        parser.add_argument(f"--robot{robot}-start-x", type=float, default=None)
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
    direction = 1.0 if args.target_x > args.initial_x else -1.0
    if abs(args.target_x - args.initial_x) <= 1e-6:
        raise ValueError("Target X must differ from the initial product X.")
    speed_m_s = args.conveyor_speed_mm_s / 1000.0
    relative_m_s = args.relative_tcp_speed_mm_s / 1000.0

    if args.preview_only:
        preview_csv = Path(args.preview_csv or "").expanduser().resolve()
        if not preview_csv.is_file():
            raise FileNotFoundError("The merged three-robot preview CSV is unavailable.")
        EVENT_LOG_PATH = f"/tmp/openarmx_conveyor_preview_{os.getpid()}.jsonl"
        Path(EVENT_LOG_PATH).unlink(missing_ok=True)
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        print(
            "CONVEYOR PATH PREVIEW STARTED: no robot executors or collision checks will run.",
            flush=True,
        )
        record_event("CONVEYOR_PATH_PREVIEW_STARTED", preview_csv=str(preview_csv))
        completed, _direction = animate_wait(
            args.initial_x, args.target_x, speed_m_s,
            args.product_y, args.product_z, args.product_rpy, preview_csv,
        )
        if completed:
            record_event("CONVEYOR_PATH_PREVIEW_FINISHED", final_x_m=args.target_x)
            print(
                f"CONVEYOR PREVIEW FINISHED AT WORLD X={args.target_x:.3f} m.",
                flush=True,
            )
            return 0
        record_event("CONVEYOR_PATH_PREVIEW_STOPPED")
        print(
            f"CONVEYOR PREVIEW STOPPED; PRODUCT RESET TO X={args.initial_x:.3f} m.",
            flush=True,
        )
        return 130

    jobs = []
    for robot in (1, 2, 3):
        raw_source = getattr(args, f"robot{robot}_csv")
        raw_executor = getattr(args, f"robot{robot}_executor")
        raw_trigger = getattr(args, f"robot{robot}_start_x")
        if not raw_source or not raw_executor or raw_trigger is None:
            raise ValueError(f"Robot {robot} CSV, executor, and start X are required for robot execution.")
        source = Path(raw_source).expanduser().resolve()
        executor = Path(raw_executor).expanduser().resolve()
        trigger_x = float(raw_trigger)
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
        effective_relative_m_s = relative_m_s * velocity
        duration = path_length / effective_relative_m_s
        jobs.append({
            "robot": robot, "source": source, "executor": executor,
            "trigger_x": trigger_x, "velocity": velocity,
            "acceleration": acceleration, "position_tolerance": position_tolerance,
            "orientation_tolerance": orientation_tolerance, "path_length": path_length,
            "duration": duration, "effective_relative_m_s": effective_relative_m_s,
            "started": False, "process": None, "temporary": None,
        })

    EVENT_LOG_PATH = f"/tmp/openarmx_conveyor_measurement_{os.getpid()}.jsonl"
    Path(EVENT_LOG_PATH).unlink(missing_ok=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    for job in jobs:
        print(
            f"ROBOT {job['robot']} AUTO CSV TRIGGER: WORLD X={job['trigger_x']:.3f} m; "
            f"CSV={job['source'].name}; estimated path={job['path_length']:.3f} m; "
            f"estimated product-relative TCP speed={job['effective_relative_m_s'] * 1000.0:.1f} mm/s.",
            flush=True,
        )
    print("CONVEYOR AUTO-START: ROBOT 1, ROBOT 2, AND ROBOT 3 ARE ARMED.", flush=True)
    record_event("AUTO_START_ARMED", triggers={str(job['robot']): job['trigger_x'] for job in jobs})

    children = {}
    temporary_files = []
    sequence = 0
    failures = []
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
                direction, job["effective_relative_m_s"], base_yaw,
            )
            temporary_files.append(transformed_csv)
            job["transformed_csv"] = transformed_csv

        print(
            "CONVEYOR STARTING IMMEDIATELY; ROBOT CSV PLANNING WILL NOT DELAY OR CONTROL CONVEYOR MOTION.",
            flush=True,
        )
        record_event("CONVEYOR_STARTED_INDEPENDENTLY")
        started_at = time.monotonic()
        last_progress_log = started_at
        previous_x = args.initial_x
        total_distance = abs(args.target_x - args.initial_x)

        while not STOP_REQUESTED:
            elapsed = time.monotonic() - started_at
            travelled = min(elapsed * speed_m_s, total_distance)
            current_x = args.target_x if travelled >= total_distance else args.initial_x + direction * travelled
            write_snapshot(jobs[0]["source"], current_x, args.product_y, args.product_z, args.product_rpy, sequence)
            sequence += 1
            if elapsed - last_progress_log >= 1.0:
                print(
                    f"CONVEYOR PRODUCT MOVING: WORLD X={current_x:.4f} m; "
                    f"speed={args.conveyor_speed_mm_s:.1f} mm/s; "
                    f"progress={100.0 * travelled / total_distance:.1f}%.",
                    flush=True,
                )
                last_progress_log = elapsed

            for job in jobs:
                if job["started"]:
                    continue
                trigger = job["trigger_x"]
                crossed = (previous_x <= trigger <= current_x) if direction > 0 else (previous_x >= trigger >= current_x)
                if not crossed:
                    continue

                child_log = f"{EVENT_LOG_PATH}.robot{job['robot']}"
                child_environment = os.environ.copy()
                child_environment["OPENARMX_CONVEYOR_EVENT_LOG"] = child_log
                child_environment["OPENARMX_SIMULATION_MODE"] = "1"
                command = [
                    sys.executable, str(job["executor"]),
                    "--csv", str(job["transformed_csv"]),
                    "--velocity-scale", f"{job['velocity']:.2f}",
                    "--acceleration-scale", f"{job['acceleration']:.2f}",
                    "--disable-collision-checking",
                    "--verify-position-tolerance-mm", f"{job['position_tolerance']:.1f}",
                    "--verify-orientation-tolerance-deg", f"{job['orientation_tolerance']:.1f}",
                ]
                job["process"] = subprocess.Popen(
                    command, env=child_environment, start_new_session=True
                )
                job["started"] = True
                children[job["robot"]] = job
                record_event(
                    "ROBOT_CSV_TRIGGERED", robot=job["robot"],
                    trigger_x_m=trigger, csv=str(job["source"]),
                    product_snapshot_sequence=sequence - 1,
                    collision_checking_enabled=False,
                    effective_tcp_speed_mm_s=job["effective_relative_m_s"] * 1000.0,
                    pid=job["process"].pid,
                )
                print(
                    f"ROBOT {job['robot']} CSV STARTED INDEPENDENTLY AT WORLD X={current_x:.3f} m; "
                    "CONVEYOR CONTINUES; SIMULATION COLLISION CHECKING IS DISABLED.",
                    flush=True,
                )

            for robot, job in children.items():
                if job.get("completed"):
                    continue
                exit_code = job["process"].poll()
                if exit_code is None:
                    continue
                job["completed"] = True
                record_event(
                    "ROBOT_CSV_COMPLETED" if exit_code == 0 else "ROBOT_CSV_FAILED",
                    robot=robot, exit_code=exit_code,
                )
                if exit_code == 0:
                    print(f"ROBOT {robot} CSV JOB FINISHED.", flush=True)
                else:
                    failures.append(robot)
                    print(
                        f"ROBOT {robot} CSV JOB FAILED WITH EXIT CODE {exit_code}; "
                        "OTHER ROBOTS AND CONVEYOR CONTINUE.",
                        file=sys.stderr, flush=True,
                    )

            previous_x = current_x
            if travelled >= total_distance:
                break
            time.sleep(0.02)

        if STOP_REQUESTED:
            stop_children(children)
            write_snapshot(
                jobs[0]["source"], args.initial_x, args.product_y,
                args.product_z, args.product_rpy, sequence + 1,
            )
            record_event(
                "CONVEYOR_STOPPED_AND_RESET",
                stopped_at_x_m=previous_x,
                reset_to_x_m=args.initial_x,
            )
            print(
                f"CONVEYOR STOPPED; PRODUCT RETURNED TO START X={args.initial_x:.3f} m.",
                flush=True,
            )
            return 130

        write_snapshot(jobs[0]["source"], args.target_x, args.product_y, args.product_z, args.product_rpy, sequence)
        print(
            f"CONVEYOR REACHED END X={args.target_x:.3f} m; "
            "WAITING FOR EACH ALREADY-TRIGGERED ROBOT JOB INDEPENDENTLY.",
            flush=True,
        )
        while any(
            job["process"].poll() is None for job in children.values()
        ) and not STOP_REQUESTED:
            for robot, job in children.items():
                if job.get("completed"):
                    continue
                code = job["process"].poll()
                if code is None:
                    continue
                job["completed"] = True
                record_event(
                    "ROBOT_CSV_COMPLETED" if code == 0 else "ROBOT_CSV_FAILED",
                    robot=robot, exit_code=code,
                )
                if code == 0:
                    print(f"ROBOT {robot} CSV JOB FINISHED.", flush=True)
                else:
                    failures.append(robot)
                    print(
                        f"ROBOT {robot} CSV JOB FAILED WITH EXIT CODE {code}; "
                        "CONVEYOR REMAINS AT ITS END POSITION.",
                        file=sys.stderr, flush=True,
                    )
            time.sleep(0.05)

        if STOP_REQUESTED:
            stop_children(children)
            write_snapshot(
                jobs[0]["source"], args.initial_x, args.product_y,
                args.product_z, args.product_rpy, sequence + 1,
            )
            record_event(
                "CONVEYOR_STOPPED_AND_RESET",
                stopped_at_x_m=args.target_x,
                reset_to_x_m=args.initial_x,
            )
            print(
                f"CONVEYOR STOPPED; PRODUCT RETURNED TO START X={args.initial_x:.3f} m.",
                flush=True,
            )
            return 130

        untriggered = [job["robot"] for job in jobs if not job["started"]]
        if untriggered:
            failures.extend(untriggered)
            print(
                "NO CSV TRIGGER OCCURRED FOR ROBOT(S): " + ", ".join(map(str, untriggered)),
                file=sys.stderr, flush=True,
            )

        record_event(
            "CONVEYOR_AUTO_START_COMPLETED",
            product_x_m=args.target_x,
            failed_robots=sorted(set(failures)),
        )
        if failures:
            print(
                "CONVEYOR REACHED END; ROBOT CYCLE FAILED. "
                "FAILED OR UNTRIGGERED ROBOTS: " + ", ".join(map(str, sorted(set(failures)))),
                file=sys.stderr, flush=True,
            )
            record_event("CONVEYOR_AUTO_START_FAILED", failed_robots=sorted(set(failures)))
            completed_successfully = True
            return 1

        print("CONVEYOR AND ALL THREE ROBOT CSV JOBS COMPLETED.", flush=True)
        print("PROGRAM_END: CSV TCP PATH COMPLETED", flush=True)
        completed_successfully = True
        return 0
    finally:
        if not completed_successfully and STOP_REQUESTED:
            stop_children(children)
        for temporary in temporary_files:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"CONVEYOR PAINTING ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
