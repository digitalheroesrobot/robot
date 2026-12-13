#!/usr/bin/env python3
"""Camera-independent conveyor painting coordinator.

The selected source CSV is preserved. Temporary CSVs compensate conveyor motion
using each robot velocity scale. All three robots require verified MoveIt collision geometry before CSV execution.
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

SNAPSHOT_PATHS = (
    Path("/tmp/openarmx_paint_visualization_snapshot.json"),
    Path("/tmp/openarmx_stl_visualization_snapshot.json"),
)
ROBOT2_SNAPSHOT_PATH = Path("/tmp/openarmx_robot2_paint_visualization_snapshot.json")
ROBOT2_WORLD_POSE = None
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


def load_robot2_world_pose():
    defaults = {
        "x": 0.3945, "y": -0.5000, "z": 0.5000,
        "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
    }
    pose_path = (
        Path.home() / ".local" / "share" / "OpenArmXControlStation"
        / "robot2_world_pose.json"
    )
    if pose_path.is_file():
        saved = json.loads(pose_path.read_text(encoding="utf-8"))
        for key in defaults:
            defaults[key] = float(saved[key])
    return defaults


def quaternion_from_rpy_degrees(rpy):
    roll, pitch, yaw = (math.radians(float(value)) * 0.5 for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rotate_vector(quaternion, vector):
    qx, qy, qz, qw = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def rpy_degrees_from_quaternion(q):
    x, y, z, w = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [math.degrees(value) for value in (roll, pitch, yaw)]


def write_snapshot(csv_path, x, y, z, rpy, sequence):
    global ROBOT2_WORLD_POSE
    source_csv = str(Path(csv_path).resolve())
    payload = {
        "frame_id": "world",
        "sequence": int(sequence),
        "csv_path": source_csv,
        "position": [float(x), float(y), float(z)],
        "rpy": [float(value) for value in rpy],
    }
    serialized = json.dumps(payload)
    for snapshot_path in SNAPSHOT_PATHS:
        temporary = snapshot_path.with_suffix(".json.tmp")
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, snapshot_path)

    if ROBOT2_WORLD_POSE is None:
        ROBOT2_WORLD_POSE = load_robot2_world_pose()
    base = ROBOT2_WORLD_POSE
    base_position = (base["x"], base["y"], base["z"])
    base_quaternion = quaternion_from_rpy_degrees(
        (base["roll"], base["pitch"], base["yaw"])
    )
    inverse_base = (
        -base_quaternion[0], -base_quaternion[1],
        -base_quaternion[2], base_quaternion[3],
    )
    world_delta = tuple(
        float(value) - origin for value, origin in zip((x, y, z), base_position)
    )
    local_position = rotate_vector(inverse_base, world_delta)
    world_quaternion = quaternion_from_rpy_degrees(rpy)
    local_quaternion = quaternion_multiply(inverse_base, world_quaternion)
    robot2_payload = {
        "frame_id": "openarmx_robot2_body_link0",
        "sequence": int(sequence),
        "csv_path": None,
        "position": list(local_position),
        "rpy": rpy_degrees_from_quaternion(local_quaternion),
    }
    temporary = ROBOT2_SNAPSHOT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(robot2_payload), encoding="utf-8")
    os.replace(temporary, ROBOT2_SNAPSHOT_PATH)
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
    parser.add_argument(
        "--product-stl",
        default=str(Path(__file__).resolve().parents[2] / "pump_paint_sim" / "meshes" / "pump_A.STL"),
    )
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

    ordered_jobs = sorted(jobs, key=lambda job: direction * job["trigger_x"])
    if any(
        direction * (ordered_jobs[index + 1]["trigger_x"] - ordered_jobs[index]["trigger_x"]) <= 0.0
        for index in range(len(ordered_jobs) - 1)
    ):
        raise ValueError("Robot station X positions must be distinct and ordered along conveyor travel.")
    expected_order = [2, 1, 3]
    actual_order = [job["robot"] for job in ordered_jobs]
    if actual_order != expected_order:
        raise ValueError(
            "Automatic CSV Start Position must define Robot 2, Robot 1, Robot 3 "
            f"in conveyor travel order; configured order is {actual_order}."
        )

    EVENT_LOG_PATH = f"/tmp/openarmx_conveyor_measurement_{os.getpid()}.jsonl"
    Path(EVENT_LOG_PATH).unlink(missing_ok=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    for job in ordered_jobs:
        print(
            f"ROBOT {job['robot']} STATION: WORLD X={job['trigger_x']:.3f} m; "
            f"CSV={job['source'].name}; estimated path={job['path_length']:.3f} m.",
            flush=True,
        )
    print("CONVEYOR SEQUENCE: ROBOT 2 -> ROBOT 1 -> ROBOT 3.", flush=True)
    record_event(
        "AUTO_START_ARMED",
        order=[job["robot"] for job in ordered_jobs],
        triggers={str(job["robot"]): job["trigger_x"] for job in ordered_jobs},
    )

    children = {}
    temporary_files = []
    sequence = 0
    completed_successfully = False
    current_x = args.initial_x

    def move_conveyor_segment(destination_x):
        nonlocal current_x, sequence
        distance = abs(destination_x - current_x)
        if distance <= 1e-9:
            current_x = destination_x
            write_snapshot(
                ordered_jobs[0]["source"], current_x,
                args.product_y, args.product_z, args.product_rpy, sequence,
            )
            sequence += 1
            return not STOP_REQUESTED
        segment_direction = 1.0 if destination_x > current_x else -1.0
        duration = distance / speed_m_s
        segment_started = time.monotonic()
        segment_start_x = current_x
        last_log = segment_started
        while not STOP_REQUESTED:
            elapsed = min(time.monotonic() - segment_started, duration)
            current_x = (
                destination_x if elapsed >= duration
                else segment_start_x + segment_direction * speed_m_s * elapsed
            )
            write_snapshot(
                ordered_jobs[0]["source"], current_x,
                args.product_y, args.product_z, args.product_rpy, sequence,
            )
            sequence += 1
            if time.monotonic() - last_log >= 1.0:
                print(
                    f"CONVEYOR MOVING: WORLD X={current_x:.4f} m; "
                    f"speed={args.conveyor_speed_mm_s:.1f} mm/s.",
                    flush=True,
                )
                last_log = time.monotonic()
            if elapsed >= duration:
                current_x = destination_x
                print(
                    f"CONVEYOR STOPPED AT STATION X={current_x:.3f} m.",
                    flush=True,
                )
                return True
            time.sleep(0.02)
        return False

    def wait_for_robot(job):
        robot = job["robot"]
        child_log = f"{EVENT_LOG_PATH}.robot{robot}"
        child_environment = os.environ.copy()
        child_environment["OPENARMX_CONVEYOR_EVENT_LOG"] = child_log
        child_environment["OPENARMX_SIMULATION_MODE"] = "1"
        command = [
            sys.executable, str(job["executor"]),
            "--csv", str(job["transformed_csv"]),
            "--velocity-scale", f"{job['velocity']:.2f}",
            "--acceleration-scale", f"{job['acceleration']:.2f}",
        ]
        command.extend([
            "--verify-position-tolerance-mm", f"{job['position_tolerance']:.1f}",
            "--verify-orientation-tolerance-deg", f"{job['orientation_tolerance']:.1f}",
        ])
        collision_service = {
            1: "/apply_planning_scene",
            2: "/robot2/apply_planning_scene",
            3: "/robot3/apply_planning_scene",
        }[robot]
        updater = (
            Path(__file__).resolve().parents[2]
            / "pump_paint_sim" / "scripts"
            / "update_shared_product_collision_pose.py"
        )
        update_result = subprocess.run(
            [
                sys.executable, str(updater),
                "--snapshot-file", str(SNAPSHOT_PATHS[1]),
                "--service", collision_service,
                "--mesh", str(Path(args.product_stl).expanduser().resolve()),
                "--expected-world-x", f"{job['trigger_x']:.6f}",
            ],
            check=False,
            timeout=10.0,
        )
        if update_result.returncode != 0:
            job["collision_registration_failed"] = True
            record_event(
                f"ROBOT_{robot}_COLLISION_POSE_UPDATE_FAILED",
                robot=robot,
                trigger_x_m=job["trigger_x"],
                required_scene_service=collision_service,
            )
            print(
                f"ROBOT {robot} CSV NOT STARTED: product collision pose update failed.",
                file=sys.stderr,
                flush=True,
            )
            return False
        process = subprocess.Popen(
            command, env=child_environment, start_new_session=True
        )
        job["process"] = process
        job["started"] = True
        children[robot] = job
        record_event(
            "ROBOT_CSV_TRIGGERED",
            robot=robot,
            trigger_x_m=job["trigger_x"],
            csv=str(job["source"]),
            collision_checking_enabled=True,
            collision_scene_verified=True,
            pid=process.pid,
        )
        print(
            f"ROBOT {robot} CSV STARTED AT WORLD X={current_x:.3f} m. "
            "CONVEYOR IS STOPPED UNTIL THIS CSV FINISHES.",
            flush=True,
        )
        while not STOP_REQUESTED:
            exit_code = process.poll()
            if exit_code is not None:
                record_event(
                    "ROBOT_CSV_COMPLETED" if exit_code == 0 else "ROBOT_CSV_FAILED",
                    robot=robot,
                    exit_code=exit_code,
                )
                if exit_code == 0:
                    job["completed"] = True
                    print(
                        f"ROBOT {robot} CSV COMPLETED; CONVEYOR MAY MOVE TO THE NEXT STATION.",
                        flush=True,
                    )
                    return True
                print(
                    f"ROBOT {robot} CSV FAILED WITH EXIT CODE {exit_code}; "
                    "FAILURE RECORDED. CONVEYOR WILL ADVANCE TO THE NEXT STATION.",
                    file=sys.stderr,
                    flush=True,
                )
                return False
            time.sleep(0.05)
        stop_children({robot: job})
        return False

    try:
        write_snapshot(
            ordered_jobs[0]["source"], args.initial_x,
            args.product_y, args.product_z, args.product_rpy, sequence,
        )
        sequence += 1

        for job in ordered_jobs:
            fd, temporary_name = tempfile.mkstemp(
                prefix=f"openarmx_robot{job['robot']}_conveyor_", suffix=".csv"
            )
            os.close(fd)
            transformed_csv = Path(temporary_name)
            base_yaw = {1: 180.0, 2: 60.0, 3: 90.0}[job["robot"]]
            # The conveyor is stationary during painting, so preserve the original
            # product-relative CSV path without moving-conveyor compensation.
            load_and_transform_csv(
                job["source"], transformed_csv, 0.0,
                direction, job["effective_relative_m_s"], base_yaw,
            )
            temporary_files.append(transformed_csv)
            job["transformed_csv"] = transformed_csv

        print(
            "SEQUENTIAL CONVEYOR PAINTING STARTED: conveyor moves only between stations.",
            flush=True,
        )
        record_event("SEQUENTIAL_CONVEYOR_STARTED")

        failed_robots = []
        collision_scene_failure = False
        for job in ordered_jobs:
            if STOP_REQUESTED:
                break
            if not move_conveyor_segment(job["trigger_x"]):
                break
            record_event(
                "CONVEYOR_AT_ROBOT_STATION",
                robot=job["robot"],
                world_x_m=job["trigger_x"],
            )
            if not wait_for_robot(job):
                if STOP_REQUESTED:
                    break
                failed_robots.append(job["robot"])
                if job.get("collision_registration_failed"):
                    collision_scene_failure = True
                    record_event(
                        "SEQUENCE_ABORTED_COLLISION_SCENE_NOT_READY",
                        robot=job["robot"],
                        world_x_m=current_x,
                    )
                    print(
                        f"SEQUENCE STOPPED: ROBOT {job['robot']} collision geometry "
                        "was not verified; conveyor will not advance.",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                record_event(
                    "ROBOT_STATION_FAILED_CONTINUE",
                    robot=job["robot"],
                    world_x_m=current_x,
                    next_action="advance_conveyor_to_next_station",
                )
                print(
                    f"ROBOT {job['robot']} FAILED; FAILURE RECORDED. "
                    "CONTINUING THE THREE-ROBOT SEQUENCE.",
                    file=sys.stderr,
                    flush=True,
                )

        if collision_scene_failure:
            return 1

        if STOP_REQUESTED:
            record_event("SEQUENTIAL_CONVEYOR_STOPPED", world_x_m=current_x)
            print(
                f"SEQUENTIAL PAINTING STOPPED AT WORLD X={current_x:.3f} m.",
                file=sys.stderr,
                flush=True,
            )
            return 130

        if not move_conveyor_segment(args.target_x):
            record_event("SEQUENTIAL_CONVEYOR_STOPPED", world_x_m=current_x)
            return 130

        record_event(
            "CONVEYOR_AUTO_START_COMPLETED",
            product_x_m=args.target_x,
            order=[job["robot"] for job in ordered_jobs],
            completed_robots=[
                job["robot"] for job in ordered_jobs
                if job.get("completed", False)
            ],
            failed_robots=failed_robots,
        )
        if failed_robots:
            record_event(
                "SEQUENTIAL_CONVEYOR_COMPLETED_WITH_FAILURES",
                failed_robots=failed_robots,
                final_product_x_m=args.target_x,
            )
            print(
                "CONVEYOR REACHED FINAL POSITION AFTER ALL THREE ROBOT STATIONS. "
                "FAILED ROBOTS: " + ", ".join(map(str, failed_robots)),
                file=sys.stderr,
                flush=True,
            )
            print("PROGRAM_END: SEQUENTIAL PAINTING COMPLETED WITH FAILURES", flush=True)
            completed_successfully = True
            return 1

        print(
            "CONVEYOR AND ROBOT 2 -> ROBOT 1 -> ROBOT 3 CSV JOBS COMPLETED.",
            flush=True,
        )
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
