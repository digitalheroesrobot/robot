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
        "frame_id": "openarmx_body_link0",
        "sequence": int(sequence),
        "csv_path": str(Path(csv_path).resolve()),
        "position": [float(x), float(y), float(z)],
        "rpy": [float(value) for value in rpy],
    }
    temporary = SNAPSHOT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, SNAPSHOT_PATH)


def load_and_transform_csv(source, destination, conveyor_m_s, direction, relative_m_s):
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
        conveyor_shift = direction * conveyor_m_s * cumulative_distance / relative_m_s
        row_copy = dict(row)
        row_copy[normalized["x"]] = f"{point[0] + conveyor_shift:.9f}"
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


def main():
    parser = argparse.ArgumentParser(description="Run camera-independent conveyor painting.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--executor", required=True)
    parser.add_argument("--initial-x", required=True, type=float)
    parser.add_argument("--target-x", required=True, type=float)
    parser.add_argument("--product-y", required=True, type=float)
    parser.add_argument("--product-z", required=True, type=float)
    parser.add_argument("--product-rpy", nargs=3, required=True, type=float)
    parser.add_argument("--conveyor-speed-mm-s", required=True, type=float)
    parser.add_argument("--relative-tcp-speed-mm-s", type=float, default=50.0)
    parser.add_argument("--velocity-scale", type=float, default=1.0)
    parser.add_argument("--acceleration-scale", type=float, default=0.8)
    parser.add_argument("--verify-position-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--verify-orientation-tolerance-deg", type=float, default=3.0)
    args = parser.parse_args()

    source = Path(args.csv).expanduser().resolve()
    executor = Path(args.executor).expanduser().resolve()
    if not source.is_file() or not executor.is_file():
        raise FileNotFoundError("The source CSV or selected robot executor is unavailable.")
    numeric = [args.initial_x, args.target_x, args.product_y, args.product_z,
               args.conveyor_speed_mm_s, args.relative_tcp_speed_mm_s, *args.product_rpy]
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Conveyor job contains non-finite parameters.")
    if not 0.0 <= args.conveyor_speed_mm_s <= 30.0:
        raise ValueError("Conveyor speed must be between 0 and 30 mm/s.")
    if args.relative_tcp_speed_mm_s != 50.0:
        raise ValueError("The product-relative TCP speed is fixed at 50 mm/s.")
    if args.conveyor_speed_mm_s <= 0.0 and abs(args.target_x - args.initial_x) > 1e-6:
        raise ValueError("A positive conveyor speed is required to reach the target X.")
    if not 0.0 < args.velocity_scale <= 1.0:
        raise ValueError("Velocity scale must be greater than 0 and no more than 1.0.")

    global EVENT_LOG_PATH
    EVENT_LOG_PATH = str(Path(
        f"/tmp/openarmx_conveyor_measurement_{os.getpid()}.jsonl"
    ))
    try:
        Path(EVENT_LOG_PATH).unlink(missing_ok=True)
    except OSError:
        pass

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    speed_m_s = args.conveyor_speed_mm_s / 1000.0
    relative_m_s = args.relative_tcp_speed_mm_s / 1000.0
    direction = 1.0 if args.target_x >= args.initial_x else -1.0

    print("CONVEYOR MODE: configured speed is open-loop; encoder feedback is not connected.", flush=True)
    print("PRODUCT RELATIVE TCP SPEED: 50.00 mm/s.", flush=True)
    print("WAITING FOR PRODUCT TO REACH PUMP PRODUCT POSE X.", flush=True)
    record_event(
        "CONVEYOR_MOVE_START",
        initial_product_x_m=args.initial_x,
        pump_product_pose_x_m=args.target_x,
        conveyor_speed_mm_s=args.conveyor_speed_mm_s,
        relative_tcp_speed_mm_s=args.relative_tcp_speed_mm_s,
    )

    arrived, direction = animate_wait(
        args.initial_x, args.target_x, speed_m_s,
        args.product_y, args.product_z, args.product_rpy, source,
    )
    if not arrived:
        record_event("CONVEYOR_WAIT_CANCELLED")
        print("CONVEYOR WAIT CANCELLED; NO ROBOT MOTION WAS ISSUED.", flush=True)
        return 130

    target_arrival_monotonic = time.monotonic()
    record_event(
        "PUMP_PRODUCT_POSE_REACHED",
        product_x_m=args.target_x,
        distance_from_initial_mm=(args.target_x - args.initial_x) * 1000.0,
        travel_seconds=(abs(args.target_x - args.initial_x) / speed_m_s) if speed_m_s > 0.0 else 0.0,
    )
    fd, temporary_name = tempfile.mkstemp(prefix="openarmx_conveyor_", suffix=".csv")
    os.close(fd)
    transformed_csv = Path(temporary_name)
    try:
        path_length = load_and_transform_csv(
            source, transformed_csv, speed_m_s, direction, relative_m_s
        )
        estimated_paint_seconds = path_length / relative_m_s
        record_event(
            "CONVEYOR_TCP_PATH_GENERATED",
            relative_path_length_m=path_length,
            estimated_paint_duration_s=estimated_paint_seconds,
            generated_product_x_m=args.target_x,
        )
        print(
            f"CONVEYOR TCP PATH GENERATED: {path_length:.4f} m relative path; "
            f"estimated paint duration={estimated_paint_seconds:.2f} s.",
            flush=True,
        )
        record_event("MOVEIT_PREFLIGHT_START")
        print("MOVEIT FULL-JOB PREFLIGHT STARTING; NO MOTION BEFORE PREFLIGHT PASSES.", flush=True)
        write_snapshot(transformed_csv, args.target_x, args.product_y, args.product_z, args.product_rpy, 0)

        child_environment = os.environ.copy()
        child_environment["OPENARMX_CONVEYOR_EVENT_LOG"] = EVENT_LOG_PATH
        command = [
            sys.executable, str(executor), "--csv", str(transformed_csv),
            "--velocity-scale", f"{args.velocity_scale:.2f}",
            "--acceleration-scale", f"{args.acceleration_scale:.2f}",
            "--verify-position-tolerance-mm", f"{args.verify_position_tolerance_mm:.1f}",
            "--verify-orientation-tolerance-deg", f"{args.verify_orientation_tolerance_deg:.1f}",
        ]
        global CHILD
        CHILD = subprocess.Popen(command, env=child_environment)
        conveyor_motion_started = time.monotonic()
        record_event(
            "CONVEYOR_POST_ARRIVAL_MOTION_START",
            product_x_m=args.target_x,
            conveyor_speed_mm_s=args.conveyor_speed_mm_s,
        )
        sequence = 1
        child_failure_reported = False
        print(
            "CONVEYOR CONTINUES MOVING DURING MOVEIT PREFLIGHT AND PAINTING; "
            "a failed job does not freeze the product. Use STOP to halt the cycle.",
            flush=True,
        )
        while not STOP_REQUESTED:
            child_exit = CHILD.poll()
            elapsed = time.monotonic() - conveyor_motion_started
            product_x = args.target_x + direction * speed_m_s * elapsed
            write_snapshot(
                transformed_csv, product_x, args.product_y, args.product_z,
                args.product_rpy, sequence,
            )
            sequence += 1

            if child_exit is not None:
                if child_exit == 0:
                    break
                if not child_failure_reported:
                    print(
                        f"CONVEYOR PAINTING EXECUTOR FAILED: exit={child_exit}. "
                        "Conveyor visualization will continue until STOP is requested.",
                        flush=True,
                    )
                    child_failure_reported = True
                time.sleep(0.02)
                continue

            time.sleep(0.02)

        if STOP_REQUESTED and CHILD.poll() is None:
            request_stop(signal.SIGINT, None)
        exit_code = CHILD.wait()
        cycle_end_monotonic = time.monotonic()
        record_event(
            "CONVEYOR_CYCLE_END",
            exit_code=int(exit_code),
            stopped=bool(STOP_REQUESTED),
            product_x_m=args.target_x + direction * speed_m_s * (
                cycle_end_monotonic - conveyor_motion_started
            ),
        )
        events = []
        try:
            with open(EVENT_LOG_PATH, "r", encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream if line.strip()]
        except (OSError, ValueError):
            events = []
        pump_arrival = next(
            (item for item in events if item.get("event") == "PUMP_PRODUCT_POSE_REACHED"),
            None,
        )
        conveyor_motion_event = next(
            (item for item in events
             if item.get("event") == "CONVEYOR_POST_ARRIVAL_MOTION_START"),
            None,
        )
        paint_start = next(
            (item for item in events if item.get("event") == "PAINTING_START"
             and item.get("tcp_pose_verified") is True),
            None,
        )
        paint_end = next(
            (item for item in events if item.get("event") == "PAINTING_END"
             and item.get("tcp_pose_verified") is True),
            None,
        )
        if paint_start is None:
            preflight_elapsed = cycle_end_monotonic - conveyor_motion_started
            product_x_at_failure = args.target_x + direction * speed_m_s * preflight_elapsed
            print(
                "MEASUREMENT: NO VERIFIED TCP ARRIVAL AT THE FIRST CSV PAINTING WAYPOINT. "
                "The MoveIt acceptance timestamp is not used as the painting start.",
                flush=True,
            )
            print(
                f"elapsed_until_cycle_end={preflight_elapsed:.3f} s; "
                f"estimated_product_x_at_cycle_end={product_x_at_failure:.6f} m; "
                f"distance_from_pump_pose={abs(product_x_at_failure - args.target_x) * 1000.0:.2f} mm.",
                flush=True,
            )
        else:
            paint_start_time = float(paint_start["monotonic_seconds"])
            position_origin_time = (
                float(conveyor_motion_event["monotonic_seconds"])
                if conveyor_motion_event is not None else conveyor_motion_started
            )
            pump_arrival_time = (
                float(pump_arrival["monotonic_seconds"])
                if pump_arrival is not None else position_origin_time
            )
            paint_start_x = args.target_x + direction * speed_m_s * (
                paint_start_time - position_origin_time
            )
            print(
                "MEASUREMENT: VERIFIED_FIRST_CSV_TCP_WAYPOINT "
                f"elapsed_after_pump_pose={paint_start_time - pump_arrival_time:.3f} s; "
                f"estimated_product_x={paint_start_x:.6f} m; "
                f"distance_from_pump_pose={abs(paint_start_x - args.target_x) * 1000.0:.2f} mm; "
                f"tcp_position_error={float(paint_start.get('position_error_mm', float('nan'))):.2f} mm; "
                f"tcp_orientation_error={float(paint_start.get('orientation_error_deg', float('nan'))):.3f} deg.",
                flush=True,
            )
            if paint_end is not None:
                paint_end_time = float(paint_end["monotonic_seconds"])
                paint_end_x = args.target_x + direction * speed_m_s * (
                    paint_end_time - position_origin_time
                )
                paint_duration = paint_end_time - paint_start_time
                paint_distance_mm = abs(paint_end_x - paint_start_x) * 1000.0
                speed_distance_mm = args.conveyor_speed_mm_s * paint_duration
                distance_difference_mm = abs(paint_distance_mm - speed_distance_mm)
                if distance_difference_mm > max(1.0, speed_distance_mm * 0.02):
                    print(
                        "MEASUREMENT WARNING: position-derived and time-derived "
                        f"conveyor travel differ by {distance_difference_mm:.2f} mm. "
                        "Check conveyor direction, timestamps, and configured speed.",
                        flush=True,
                    )
                print(
                    "MEASUREMENT: VERIFIED_LAST_CSV_TCP_WAYPOINT "
                    f"painting_duration={paint_duration:.3f} s; "
                    f"estimated_product_x={paint_end_x:.6f} m; "
                    f"product_travel_during_painting={paint_distance_mm:.2f} mm; "
                    f"time_derived_product_travel={speed_distance_mm:.2f} mm; "
                    f"tcp_position_error={float(paint_end.get('position_error_mm', float('nan'))):.2f} mm; "
                    f"tcp_orientation_error={float(paint_end.get('orientation_error_deg', float('nan'))):.3f} deg.",
                    flush=True,
                )
            else:
                print(
                    "MEASUREMENT: PAINTING_END_NOT_VERIFIED; no complete painting travel distance is reported.",
                    flush=True,
                )
        print(f"MEASUREMENT LOG: {EVENT_LOG_PATH}", flush=True)
        if STOP_REQUESTED and exit_code == 0:
            return 130
        if exit_code == 0:
            print("CONVEYOR PAINTING EXECUTOR COMPLETED.", flush=True)
        elif not child_failure_reported:
            print(f"CONVEYOR PAINTING EXECUTOR FAILED: exit={exit_code}.", flush=True)
        return int(exit_code)
    finally:
        try:
            transformed_csv.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"CONVEYOR PAINTING ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
