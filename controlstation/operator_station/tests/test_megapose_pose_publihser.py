#!/usr/bin/env python3
"""Publish synthetic MegaPose records through the existing Control Station file bridge."""

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path


POSE_PATH = Path("/tmp/openarmx_megapose_pose.json")
RUNNING = True


def stop_publisher(_signum, _frame):
    global RUNNING
    RUNNING = False


def quaternion_from_rpy(roll_deg, pitch_deg, yaw_deg):
    roll, pitch, yaw = (
        math.radians(roll_deg) * 0.5,
        math.radians(pitch_deg) * 0.5,
        math.radians(yaw_deg) * 0.5,
    )
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def publish_pose(args, sequence, x, velocity):
    monotonic_timestamp = time.monotonic()
    record = {
        "object_id": args.object_id,
        "x": float(x),
        "y": float(args.y),
        "z": float(args.z),
        "roll": float(args.roll),
        "pitch": float(args.pitch),
        "yaw": float(args.yaw),
        "sequence": int(sequence),
        "timestamp": time.time(),
        "monotonic_timestamp": monotonic_timestamp,
        "quaternion": quaternion_from_rpy(args.roll, args.pitch, args.yaw),
        "velocity": [float(velocity), 0.0, 0.0],
        "velocity_valid": True,
        "delta_roll": 0.0,
        "delta_pitch": 0.0,
        "delta_yaw": 0.0,
        "orientation_ready": True,
    }

    temporary_path = POSE_PATH.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, POSE_PATH)
    return monotonic_timestamp


def main():
    parser = argparse.ArgumentParser(
        description="Write synthetic MegaPose poses to the live Control Station pose bridge."
    )
    parser.add_argument("--start-x", type=float, default=-0.2)
    parser.add_argument("--end-x", type=float, default=2.0)
    parser.add_argument("--speed", type=float, default=0.03,
                        help="Conveyor velocity in m/s.")
    parser.add_argument("--rate", type=float, default=5.0,
                        help="Pose update rate in Hz.")
    parser.add_argument("--object-id", type=int, default=1)
    parser.add_argument("--y", type=float, default=0.005)
    parser.add_argument("--z", type=float, default=1.2)
    parser.add_argument("--roll", type=float, default=126.2)
    parser.add_argument("--pitch", type=float, default=17.0)
    parser.add_argument("--yaw", type=float, default=107.0)
    args = parser.parse_args()

    if args.speed <= 0.0 or args.rate <= 0.0:
        parser.error("--speed and --rate must be greater than zero.")
    if args.end_x <= args.start_x:
        parser.error("--end-x must be greater than --start-x.")

    signal.signal(signal.SIGINT, stop_publisher)
    signal.signal(signal.SIGTERM, stop_publisher)

    print(f"[FAKE MEGAPOSE] Writing {POSE_PATH}", flush=True)
    print(
        f"[FAKE MEGAPOSE] object_id={args.object_id}, "
        f"X={args.start_x:.3f}->{args.end_x:.3f} m, "
        f"speed={args.speed:.3f} m/s, rate={args.rate:.1f} Hz",
        flush=True,
    )

    sequence = 0
    object_id = args.object_id
    x = args.start_x
    interval = 1.0 / args.rate
    next_publish = time.monotonic()
    previous_sample_time = None

    while RUNNING:
        now = time.monotonic()
        if previous_sample_time is not None:
            elapsed = max(0.0, now - previous_sample_time)
            x += args.speed * elapsed
        previous_sample_time = now
        if x >= args.end_x:
            object_id += 1
            x = args.start_x

        publish_args = argparse.Namespace(**vars(args))
        publish_args.object_id = object_id
        publish_pose(publish_args, sequence, x, args.speed)
        print(
            f"[FAKE MEGAPOSE] seq={sequence} object_id={object_id} "
            f"x={x:.4f} m velocity={args.speed:.3f} m/s",
            flush=True,
        )
        sequence += 1

        next_publish += interval
        delay = next_publish - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)
        else:
            next_publish = time.monotonic()

    print("[FAKE MEGAPOSE] Publisher stopped.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
