#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
REAL-TIME INTEL REALSENSE D435 CAPTURE
======================================================================

PURPOSE
-------
1. Continuously capture aligned RGB-D frames.
2. Read actual D435 depth scale and camera intrinsics.
3. Convert depth into millimeters.
4. Publish the latest frame atomically.
5. Allow another process to consume the latest frame safely.

OUTPUT
------
~/megapose6d/live_data/live_frame.npz

======================================================================
"""

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


# ================================================================
# CONFIGURATION
# ================================================================

ROOT = Path.home() / "megapose6d_cpu"

LIVE_DIR = ROOT / "live_data"

FRAME_PATH = LIVE_DIR / "live_frame.npz"

TEMP_PATH = LIVE_DIR / "live_frame.tmp"

WIDTH = 640
HEIGHT = 480
FPS = 30

CAPTURE_HZ = 10.0

WARMUP_FRAMES = 30

CAMERA_SERIAL = None


# ================================================================
# DIRECTORY
# ================================================================

LIVE_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# CAMERA INITIALIZATION
# ================================================================

pipeline = rs.pipeline()
config = rs.config()

if CAMERA_SERIAL is not None:
    config.enable_device(CAMERA_SERIAL)

config.enable_stream(
    rs.stream.color,
    WIDTH,
    HEIGHT,
    rs.format.bgr8,
    FPS
)

config.enable_stream(
    rs.stream.depth,
    WIDTH,
    HEIGHT,
    rs.format.z16,
    FPS
)

align = rs.align(rs.stream.color)

print("=" * 70)
print("REAL-TIME REALSENSE CAPTURE")
print("=" * 70)

profile = pipeline.start(config)

try:

    device = profile.get_device()

    print("Camera:", device.get_info(rs.camera_info.name))
    print("Serial:", device.get_info(rs.camera_info.serial_number))

    depth_sensor = device.first_depth_sensor()

    sensor_depth_scale = depth_sensor.get_depth_scale()

    print("Depth scale:", sensor_depth_scale)

    color_profile = (
        profile.get_stream(rs.stream.color)
        .as_video_stream_profile()
    )

    intrinsics = color_profile.get_intrinsics()

    K = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.ppx],
            [0.0, intrinsics.fy, intrinsics.ppy],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float32
    )

    print("\nCamera matrix:")
    print(K)

    print("\nWarming up...")

    for _ in range(WARMUP_FRAMES):
        pipeline.wait_for_frames()

    print("\nStarting continuous capture.")
    print("Capture rate:", CAPTURE_HZ, "Hz")
    print("Press Ctrl+C to stop.")

    sequence = 0

    capture_interval = 1.0 / CAPTURE_HZ

    next_capture_time = time.monotonic()

    while True:

        frames = pipeline.wait_for_frames(
            timeout_ms=10000
        )

        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        now = time.monotonic()

        # Limit disk publication rate.
        if now < next_capture_time:
            continue

        next_capture_time = now + capture_interval

        color_bgr = np.asanyarray(
            color_frame.get_data()
        )

        depth_raw = np.asanyarray(
            depth_frame.get_data()
        )

        if color_bgr.shape[:2] != depth_raw.shape:
            print("WARNING: RGB-depth resolution mismatch.")
            continue

        # MegaPose expects RGB channel order.
        rgb = cv2.cvtColor(
            color_bgr,
            cv2.COLOR_BGR2RGB
        )

        # Convert sensor units into millimeters.
        depth_m = (
            depth_raw.astype(np.float32)
            * sensor_depth_scale
        )

        depth_mm = np.rint(
            depth_m * 1000.0
        )

        depth_mm = np.clip(
            depth_mm,
            0,
            65535
        ).astype(np.uint16)

        sequence += 1

        timestamp = time.time()

        # Write to a temporary file first.
        # os.replace() publishes a complete frame atomically.
        with open(TEMP_PATH, "wb") as f:

            np.savez(
                f,
                rgb=rgb,
                depth_mm=depth_mm,
                K=K,
                sequence=np.int64(sequence),
                timestamp=np.float64(timestamp),
                sensor_depth_scale=np.float64(
                    sensor_depth_scale
                )
            )

            f.flush()
            os.fsync(f.fileno())

        os.replace(
            TEMP_PATH,
            FRAME_PATH
        )

        if sequence % 20 == 0:

            valid = depth_m[depth_raw > 0]

            if valid.size > 0:
                median_depth = float(
                    np.median(valid)
                )
            else:
                median_depth = 0.0

            print(
                f"Published frame={sequence}, "
                f"median_depth={median_depth:.3f}m"
            )

except KeyboardInterrupt:

    print("\nCapture stopped by user.")

finally:

    pipeline.stop()

    if TEMP_PATH.exists():
        TEMP_PATH.unlink()

    print("RealSense pipeline stopped.")
