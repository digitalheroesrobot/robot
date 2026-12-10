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
import threading
import time
from pathlib import Path

SNAPSHOT_PATH = Path("/tmp/openarmx_paint_visualization_snapshot.json")
STOP_REQUESTED = False
CHILD = None
PAINTING_STARTED = threading.Event()
ROS_NODE = None
ROS_THREAD = None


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

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from std_msgs.msg import String

        rclpy.init(args=None)
        global ROS_NODE, ROS_THREAD
        ROS_NODE = rclpy.create_node("conveyor_painting_status_bridge")

        def monitor_callback(message):
            try:
                event = json.loads(message.data).get("event", "")
            except (TypeError, ValueError, AttributeError):
                return
            if event == "PAINTING_START":
                PAINTING_STARTED.set()

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        ROS_NODE.create_subscription(String, "/monitor_status", monitor_callback, qos)
        ROS_THREAD = threading.Thread(
            target=lambda: rclpy.spin(ROS_NODE),
            name="conveyor-monitor-status",
            daemon=True,
        )
        ROS_THREAD.start()
    except Exception as error:
        raise RuntimeError(f"Cannot subscribe to the executor painting-start event: {error}") from error

    speed_m_s = args.conveyor_speed_mm_s / 1000.0
    relative_m_s = args.relative_tcp_speed_mm_s / 1000.0
    direction = 1.0 if args.target_x >= args.initial_x else -1.0

    print("CONVEYOR MODE: configured speed is open-loop; encoder feedback is not connected.", flush=True)
    print("PRODUCT RELATIVE TCP SPEED: 50.00 mm/s.", flush=True)
    print("WAITING FOR PRODUCT TO REACH PUMP PRODUCT POSE X.", flush=True)

    arrived, direction = animate_wait(
        args.initial_x, args.target_x, speed_m_s,
        args.product_y, args.product_z, args.product_rpy, source,
    )
    if not arrived:
        print("CONVEYOR WAIT CANCELLED; NO ROBOT MOTION WAS ISSUED.", flush=True)
        return 130

    fd, temporary_name = tempfile.mkstemp(prefix="openarmx_conveyor_", suffix=".csv")
    os.close(fd)
    transformed_csv = Path(temporary_name)
    try:
        path_length = load_and_transform_csv(
            source, transformed_csv, speed_m_s, direction, relative_m_s
        )
        estimated_paint_seconds = path_length / relative_m_s
        print(
            f"CONVEYOR TCP PATH GENERATED: {path_length:.4f} m relative path; "
            f"estimated paint duration={estimated_paint_seconds:.2f} s.",
            flush=True,
        )
        print("MOVEIT FULL-JOB PREFLIGHT STARTING; NO MOTION BEFORE PREFLIGHT PASSES.", flush=True)
        write_snapshot(transformed_csv, args.target_x, args.product_y, args.product_z, args.product_rpy, 0)

        command = [
            sys.executable, str(executor), "--csv", str(transformed_csv),
            "--velocity-scale", f"{args.velocity_scale:.2f}",
            "--acceleration-scale", f"{args.acceleration_scale:.2f}",
            "--verify-position-tolerance-mm", f"{args.verify_position_tolerance_mm:.1f}",
            "--verify-orientation-tolerance-deg", f"{args.verify_orientation_tolerance_deg:.1f}",
        ]
        global CHILD
        CHILD = subprocess.Popen(command)
        paint_started = None
        sequence = 1
        while CHILD.poll() is None and not STOP_REQUESTED:
            if paint_started is None and PAINTING_STARTED.is_set():
                paint_started = time.monotonic()
                print("PAINTING START CONFIRMED; CONVEYOR VISUAL AND COLLISION POSE FOLLOWING.", flush=True)
            if paint_started is not None:
                elapsed = time.monotonic() - paint_started
                product_x = args.target_x + direction * speed_m_s * elapsed
                write_snapshot(
                    transformed_csv, product_x, args.product_y, args.product_z,
                    args.product_rpy, sequence,
                )
                sequence += 1
            time.sleep(0.02)
        if STOP_REQUESTED and CHILD.poll() is None:
            request_stop(signal.SIGINT, None)
        exit_code = CHILD.wait()
        if exit_code == 0:
            print("CONVEYOR PAINTING EXECUTOR COMPLETED.", flush=True)
        else:
            print(f"CONVEYOR PAINTING EXECUTOR FAILED: exit={exit_code}.", flush=True)
        return int(exit_code)
    finally:
        if ROS_NODE is not None:
            try:
                ROS_NODE.destroy_node()
            except Exception:
                pass
        try:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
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
