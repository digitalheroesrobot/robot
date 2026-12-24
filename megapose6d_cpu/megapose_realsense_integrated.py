#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Integrated Intel RealSense D435 + hybrid SIFT/LK ROI tracker + MegaPose inference.
SIFT anchor matching is used for initialization/recovery; LK tracks normal motion.
The inference path exchanges immutable in-memory (frame, ROI) snapshots.
"""


import os

# Limit CPU math-library thread pools before importing NumPy/OpenCV/PyTorch.
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import json
import time
import threading
import traceback
import queue
import argparse

import numpy as np
import pyrealsense2 as rs

from pathlib import Path
from collections import deque

from replay_rgbd_dataset import RGBDReplaySource, find_latest_session


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.home() / "openarmx_ws" / "megapose6d_cpu"

# Make the vendored BOP Toolkit importable in the active Python environment.
import sys

BOP_TOOLKIT_DIR = ROOT / "deps" / "bop_toolkit_challenge"
if not (BOP_TOOLKIT_DIR / "bop_toolkit_lib" / "__init__.py").is_file():
    raise RuntimeError("BOP Toolkit package is missing: " + str(BOP_TOOLKIT_DIR))
if str(BOP_TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(BOP_TOOLKIT_DIR))
print("[MEGAPOSE] BOP_TOOLKIT_DIR=" + str(BOP_TOOLKIT_DIR), flush=True)

# Resolve MegaPose datasets from the source workspace, not from the installed
# or colcon build-tree package location.
MEGAPOSE_DATA_DIR = Path(
    os.environ.get("MEGAPOSE_DATA_DIR", str(ROOT / "local_data"))
).expanduser().resolve()
if not MEGAPOSE_DATA_DIR.is_dir():
    raise RuntimeError(
        "MegaPose data directory does not exist: "
        + str(MEGAPOSE_DATA_DIR)
    )
os.environ["MEGAPOSE_DATA_DIR"] = str(MEGAPOSE_DATA_DIR)
print("[MEGAPOSE] MEGAPOSE_DATA_DIR=" + str(MEGAPOSE_DATA_DIR), flush=True)

# Control Station file bridge. The estimator and filtering pipeline remain unchanged.
CONTROL_STATION_FRAME_PATH = Path("/tmp/openarmx_megapose_frame.jpg")
CONTROL_STATION_POSE_PATH = Path("/tmp/openarmx_megapose_pose.json")
CONTROL_STATION_COMMAND_QUEUE = queue.Queue()
CONTROL_STATION_ENABLED = False
CONTROL_STATION_FRAME_LAST_PUBLISH = 0.0
CONTROL_STATION_FRAME_PUBLISH_INTERVAL = 1.0 / 15.0


def _publish_control_station_frame(frame_bgr, force=False):
    """Publish a camera/overlay frame for the Qt view at a bounded rate."""
    global CONTROL_STATION_FRAME_LAST_PUBLISH
    if not CONTROL_STATION_ENABLED or frame_bgr is None:
        return False
    now = time.monotonic()
    if not force and now - CONTROL_STATION_FRAME_LAST_PUBLISH < CONTROL_STATION_FRAME_PUBLISH_INTERVAL:
        return False
    temporary_path = CONTROL_STATION_FRAME_PATH.with_suffix(".tmp.jpg")
    try:
        if not cv2.imwrite(str(temporary_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82]):
            print("[CONTROL_STATION] Frame encoding failed.", flush=True)
            return False
        os.replace(temporary_path, CONTROL_STATION_FRAME_PATH)
        CONTROL_STATION_FRAME_LAST_PUBLISH = now
        return True
    except (OSError, cv2.error) as exc:
        print("[CONTROL_STATION] Frame publish failed:", exc, flush=True)
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _control_station_stdin_worker():
    while not stop_event.is_set():
        line = __import__("sys").stdin.readline()
        if not line:
            return
        try:
            command = json.loads(line)
            if isinstance(command, dict):
                CONTROL_STATION_COMMAND_QUEUE.put(command)
        except (ValueError, TypeError):
            print("[CONTROL_STATION] Ignored malformed command.", flush=True)


def _next_control_station_command():
    try:
        return CONTROL_STATION_COMMAND_QUEUE.get_nowait()
    except queue.Empty:
        return None

LIVE_DIR = ROOT / "live_data"
INITIAL_STANDARD_POSE_RPY_PATH = LIVE_DIR / "initial_standard_pose_rpy.json"
ROI_OUTPUT_DIR = ROOT / "roi_tracking"

FRAME_PATH = LIVE_DIR / "live_frame.npz"
TEMP_FRAME_PATH = LIVE_DIR / "live_frame.tmp"

ROI_JSON = ROI_OUTPUT_DIR / "live_roi.json"
ROI_OVERLAY_PATH = ROI_OUTPUT_DIR / "live_roi_overlay.jpg"
ANCHOR_PATH = ROI_OUTPUT_DIR / "anchor_roi.jpg"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# SIFT processing rate
PROCESS_HZ = 10.0

# 3D constant-velocity Kalman filter (world coordinates, meters).
# These noise values are initial tuning parameters; adjust from measured MegaPose
# position jitter and actual conveyor acceleration during commissioning.
KALMAN_POSITION_MEASUREMENT_STD_M = 0.10
KALMAN_ACCELERATION_STD_MPS2 = 0.010
KALMAN_INITIAL_VELOCITY_STD_MPS = 0.20

# Object identity switch thresholds (world-frame Euclidean distance).
OBJECT_SWITCH_DISTANCE_M = 0.20

# Quaternion orientation and angular-velocity filter noise parameters.
KALMAN_ORIENTATION_MEASUREMENT_STD_DEG = 10.0
KALMAN_ANGULAR_ACCELERATION_STD_DEGPS2 = 10.0
KALMAN_INITIAL_ANGULAR_VELOCITY_STD_DEGPS = 90.0

# RealSense warm-up frames
WARMUP_FRAMES = 30

# Set serial number if multiple cameras are connected.
# None means use the default camera.
CAMERA_SERIAL = None


# ============================================================
# 2. SIFT CONFIGURATION
# ============================================================

SIFT_NFEATURES = 3000

LOWE_RATIO = 0.72

MIN_GOOD_MATCHES = 12
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.30

RANSAC_REPROJECTION_THRESHOLD = 4.0
RANSAC_MAX_ITERS = 5000
RANSAC_CONFIDENCE = 0.995

MAX_MEDIAN_REPROJECTION_ERROR = 3.5
MAX_P90_REPROJECTION_ERROR = 7.0

# LK optical-flow tracking configuration
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    30,
    0.01,
)
FB_MAX_ERROR = 1.5
MIN_LK_POINTS = 10
TARGET_LK_POINTS = 150
REPLENISH_BELOW = 60
MIN_RANSAC_POINTS = 8
MAX_VERTICAL_SHIFT = 8.0
MAX_HORIZONTAL_STEP = 80.0
LK_RANSAC_REPROJECTION = 3.0
LK_MAX_ROTATION_DEG = 4.0
LK_MIN_SCALE = 0.95
LK_MAX_SCALE = 1.05
LK_REPLENISH_MIN_DISTANCE = 8.0


MIN_POLYGON_AREA = 100.0

MIN_AREA_RATIO = 0.15
MAX_AREA_RATIO = 6.0

MIN_BBOX_WIDTH = 20
MIN_BBOX_HEIGHT = 20

# Depth valid range (millimeters)
MIN_VALID_DEPTH_MM = 100
MAX_VALID_DEPTH_MM = 10000


# ============================================================
# 3. GLOBAL STATE
# ============================================================

stop_event = threading.Event()

frame_lock = threading.Lock()

latest_frame = None

capture_error = None

capture_fps_history = deque(maxlen=30)

# Replay end-of-stream coordination.
replay_eof = threading.Event()
replay_pause_event = threading.Event()
replay_paused_event = threading.Event()
sift_finished = threading.Event()
replay_final_sequence = -1


# ============================================================
# 4. DIRECTORY INITIALIZATION
# ============================================================

def create_directories():

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    ROI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



# ============================================================
# 5. ATOMIC NPZ PUBLISHER
# ============================================================

def publish_frame_atomic(frame):

    """
    Write NPZ to temporary file and atomically replace
    the previous live_frame.npz.

    This prevents another process from reading a partially
    written NPZ file.
    """

    try:

        with open(TEMP_FRAME_PATH, "wb") as f:

            np.savez(
                f,

                rgb=frame["rgb"],

                depth_mm=frame["depth_mm"],

                K=frame["K"],

                sequence=np.int64(frame["sequence"]),

                timestamp=np.float64(frame["timestamp"]),

                sensor_depth_scale=np.float64(
                    frame["sensor_depth_scale"]
                ),

            )

            f.flush()
            os.fsync(f.fileno())

        os.replace(TEMP_FRAME_PATH, FRAME_PATH)

        return True

    except Exception as e:

        print("[ERROR] NPZ publish failed:", e)

        try:
            if TEMP_FRAME_PATH.exists():
                TEMP_FRAME_PATH.unlink()
        except Exception:
            pass

        return False


# ============================================================
# 6. REALSENSE INITIALIZATION
# ============================================================

def initialize_realsense():

    pipeline = rs.pipeline()

    config = rs.config()

    if CAMERA_SERIAL:

        config.enable_device(CAMERA_SERIAL)

    config.enable_stream(
        rs.stream.color,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        rs.format.bgr8,
        CAMERA_FPS
    )

    config.enable_stream(
        rs.stream.depth,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        rs.format.z16,
        CAMERA_FPS
    )


    profile = pipeline.start(config)

    # Depth -> Color alignment
    align = rs.align(rs.stream.color)

    # Actual depth sensor scale
    depth_sensor = profile.get_device().first_depth_sensor()

    depth_scale = depth_sensor.get_depth_scale()

    # Color camera intrinsics
    color_profile = profile.get_stream(
        rs.stream.color
    ).as_video_stream_profile()

    intrinsics = color_profile.get_intrinsics()

    fx = intrinsics.fx
    fy = intrinsics.fy

    cx = intrinsics.ppx
    cy = intrinsics.ppy

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float64
    )


    return pipeline, align, depth_scale, K


# ============================================================
# 7. REALSENSE CAPTURE THREAD
# ============================================================

def capture_worker(pipeline, align, depth_scale, K):

    """
    Continuously capture camera frames.

    Only the newest frame is kept in memory.
    This avoids an unbounded frame queue when SIFT processing
    is slower than camera capture.
    """

    global latest_frame
    global capture_error

    sequence = 0

    last_time = time.monotonic()

    try:

        # Warm-up

        for _ in range(WARMUP_FRAMES):

            if stop_event.is_set():
                return

            pipeline.wait_for_frames(timeout_ms=5000)


        while not stop_event.is_set():

            frames = pipeline.wait_for_frames(timeout_ms=5000)
            capture_monotonic = time.monotonic()

            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # BGR image from RealSense
            color_bgr = np.asanyarray(
                color_frame.get_data()
            )

            # Convert to RGB
            rgb = cv2.cvtColor(
                color_bgr,
                cv2.COLOR_BGR2RGB
            )

            # Aligned raw depth
            depth_raw = np.asanyarray(
                depth_frame.get_data()
            )

            # Convert raw depth to millimeters
            depth_mm_float = (
                depth_raw.astype(np.float32)
                * depth_scale
                * 1000.0
            )

            depth_mm = np.clip(
                depth_mm_float,
                0,
                65535
            ).astype(np.uint16)

            if rgb.shape[:2] != depth_mm.shape[:2]:
                continue

            sequence += 1

            now = time.time()

            frame_number = color_frame.get_frame_number()

            frame = {

                "rgb": rgb.copy(),

                "depth_mm": depth_mm.copy(),

                "K": K.copy(),

                "sequence": int(sequence),

                "camera_frame_number": int(frame_number),

                "timestamp": float(now),

                "monotonic_timestamp": float(capture_monotonic),

                "sensor_depth_scale": float(depth_scale),

            }

            # Calculate camera capture FPS
            current_time = time.monotonic()

            dt = current_time - last_time

            if dt > 0:

                capture_fps_history.append(1.0 / dt)

            last_time = current_time

            # Replace latest frame
            with frame_lock:

                latest_frame = frame

    except Exception as e:

        capture_error = str(e)

        print("[ERROR] RealSense capture thread:", e)

        traceback.print_exc()

        stop_event.set()


# ============================================================
# 8. GET LATEST FRAME
# ============================================================

def replay_capture_worker(session_dir, replay_speed):
    """Publish recorded RGB-D frames through the same latest_frame interface."""
    global latest_frame, capture_error, replay_final_sequence

    try:
        source = RGBDReplaySource(session_dir)
        replay_final_sequence = int(source.records[-1]["sequence"])

        print(
            f"[REPLAY] Session: {source.session_dir} | "
            f"Frames: {len(source)} | Speed: {replay_speed:.2f}x",
            flush=True,
        )

        previous_monotonic = None

        for index, record in enumerate(source.records):
            if stop_event.is_set():
                return
            while replay_pause_event.is_set() and not stop_event.is_set():
                replay_paused_event.set()
                time.sleep(0.005)
            replay_paused_event.clear()

            recorded_monotonic = float(record["host_monotonic"])

            if previous_monotonic is not None:
                delay = (recorded_monotonic - previous_monotonic) / replay_speed
                if delay > 0 and stop_event.wait(delay):
                    return

            while replay_pause_event.is_set() and not stop_event.is_set():
                replay_paused_event.set()
                time.sleep(0.005)
            replay_paused_event.clear()
            if stop_event.is_set():
                return
            frame = source.read_frame(index)
            if frame is None:
                raise RuntimeError(f"Replay frame {index} could not be read.")

            # Use replay delivery time for filtering; it follows replay-speed scaling
            # and is monotonic even if the recording's wall clock is discontinuous.
            frame["monotonic_timestamp"] = float(time.monotonic())
            with frame_lock:
                latest_frame = frame

            previous_monotonic = recorded_monotonic

        print(
            f"[REPLAY] End of recording. Final sequence: "
            f"{replay_final_sequence}",
            flush=True,
        )
        replay_eof.set()

    except Exception as exc:
        capture_error = str(exc)
        print("\n[ERROR] RGB-D replay worker:", exc, flush=True)
        traceback.print_exc()
        stop_event.set()


def get_latest_frame():

    with frame_lock:

        if latest_frame is None:
            return None

        return {

            "rgb": latest_frame["rgb"].copy(),

            "depth_mm": latest_frame["depth_mm"].copy(),

            "K": latest_frame["K"].copy(),

            "sequence": latest_frame["sequence"],

            "camera_frame_number": latest_frame[
                "camera_frame_number"
            ],

            "timestamp": latest_frame["timestamp"],

            "sensor_depth_scale": latest_frame[
                "sensor_depth_scale"
            ],

        }


# ============================================================
# 9. SIFT CREATION
# ============================================================

def create_sift():

    if not hasattr(cv2, "SIFT_create"):

        raise RuntimeError(
            "cv2.SIFT_create() is unavailable. "
            "Install a compatible OpenCV version."
        )

    return cv2.SIFT_create(
        nfeatures=SIFT_NFEATURES
    )


# ============================================================
# 10. ROI GEOMETRY
# ============================================================

def bbox_corners_from_size(bbox):

    x, y, w, h = bbox

    corners = np.array(
        [
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h]
        ],
        dtype=np.float32
    )

    return corners.reshape(-1, 1, 2)


def polygon_area(points):

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(-1, 2)

    return float(
        abs(cv2.contourArea(points))
    )


def polygon_to_bbox(points, image_width, image_height):

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(-1, 2)

    x_min = int(np.floor(np.min(points[:, 0])))
    y_min = int(np.floor(np.min(points[:, 1])))

    x_max = int(np.ceil(np.max(points[:, 0])))
    y_max = int(np.ceil(np.max(points[:, 1])))

    x_min = max(0, min(x_min, image_width - 1))
    y_min = max(0, min(y_min, image_height - 1))

    x_max = max(0, min(x_max, image_width))
    y_max = max(0, min(y_max, image_height))

    w = x_max - x_min
    h = y_max - y_min

    return (
        int(x_min),
        int(y_min),
        int(w),
        int(h)
    )


# ============================================================
# 11. INITIALIZE ANCHOR
# ============================================================

def build_anchor_from_bbox(frame, bbox, sift):
    """Build a fresh SIFT/LK anchor from a known ROI without opening a GUI."""
    rgb = frame["rgb"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    image_height, image_width = rgb.shape[:2]

    x, y, w, h = [int(v) for v in bbox]
    if w <= 0 or h <= 0:
        raise RuntimeError("Invalid ROI dimensions.")

    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))
    w = min(w, image_width - x)
    h = min(h, image_height - y)
    if w <= 0 or h <= 0:
        raise RuntimeError("ROI is outside the current image.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[y:y + h, x:x + w] = 255
    keypoints, descriptors = sift.detectAndCompute(gray, mask)

    # Estimate the selected target depth from valid depth samples around SIFT features.
    # This reference is used only to reject background matches during SIFT recovery.
    reference_depth_m = None
    depth_mm = frame.get("depth_mm")
    if depth_mm is not None and keypoints:
        depth_h, depth_w = depth_mm.shape[:2]
        depth_samples = []
        for kp in keypoints:
            px = int(round(kp.pt[0]))
            py = int(round(kp.pt[1]))
            if 0 <= px < depth_w and 0 <= py < depth_h:
                patch = depth_mm[
                    max(0, py - 1):min(depth_h, py + 2),
                    max(0, px - 1):min(depth_w, px + 2)
                ].astype(np.float32)
                valid = patch[
                    (patch >= MIN_VALID_DEPTH_MM)
                    & (patch <= MAX_VALID_DEPTH_MM)
                ]
                if valid.size:
                    depth_samples.extend((valid / 1000.0).tolist())
        if len(depth_samples) >= 8:
            reference_depth_m = float(np.median(depth_samples))

    if descriptors is None or len(keypoints) < MIN_GOOD_MATCHES:
        raise RuntimeError(
            "Not enough SIFT features in ROI. "
            "Select a larger or more textured ROI."
        )

    anchor_image = bgr[y:y + h, x:x + w].copy()
    cv2.imwrite(str(ANCHOR_PATH), anchor_image)

    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "bbox": (x, y, w, h),
        "corners": bbox_corners_from_size((x, y, w, h)),
        "width": w,
        "height": h,
        "feature_count": len(keypoints),
        "points": np.float32([kp.pt for kp in keypoints]).reshape(-1, 1, 2),
        "gray": gray.copy(),
        "reference_depth_m": reference_depth_m,
        "sequence": int(frame["sequence"]),
    }


def initialize_anchor(frame, sift):
    """Select the first ROI manually and create its fixed SIFT anchor."""
    bgr = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
    roi = cv2.selectROI(
        "Select Target ROI", bgr, showCrosshair=True, fromCenter=False
    )
    cv2.destroyWindow("Select Target ROI")
    x, y, w, h = [int(v) for v in roi]
    if w <= 0 or h <= 0:
        raise RuntimeError("No valid ROI selected.")
    return build_anchor_from_bbox(frame, (x, y, w, h), sift)


# ============================================================
# 12. FEATURE MATCHING
# ============================================================

def match_anchor_to_current(anchor, current_gray, sift):

    keypoints_current, descriptors_current = (
        sift.detectAndCompute(
            current_gray,
            None
        )
    )

    if descriptors_current is None:

        return None, None, None, {
            "reason": "NO_CURRENT_DESCRIPTORS"
        }

    matcher = cv2.BFMatcher(
        cv2.NORM_L2,
        crossCheck=False
    )

    knn_matches = matcher.knnMatch(
        anchor["descriptors"],
        descriptors_current,
        k=2
    )

    good_matches = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < LOWE_RATIO * n.distance:

            good_matches.append(m)

    # Diagnostic only: count Lowe matches before duplicate removal.
    raw_good_match_count = len(good_matches)

    # Remove duplicate current-frame feature assignments
    good_matches.sort(
        key=lambda match: match.distance
    )

    unique_matches = []

    used_train_indices = set()

    for match in good_matches:

        if match.trainIdx in used_train_indices:
            continue

        used_train_indices.add(
            match.trainIdx
        )

        unique_matches.append(match)

    good_matches = unique_matches

    if len(good_matches) < MIN_GOOD_MATCHES:

        return (
            keypoints_current,
            good_matches,
            None,
            {
                "reason": "INSUFFICIENT_MATCHES",
                "current_keypoints": len(keypoints_current),
                "raw_good_matches": raw_good_match_count,
                "good_matches": len(good_matches)
            }
        )

    src_points = np.float32(
        [
            anchor["keypoints"][m.queryIdx].pt
            for m in good_matches
        ]
    ).reshape(-1, 1, 2)

    dst_points = np.float32(
        [
            keypoints_current[m.trainIdx].pt
            for m in good_matches
        ]
    ).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(

        src_points,

        dst_points,

        cv2.RANSAC,

        RANSAC_REPROJECTION_THRESHOLD,

        maxIters=RANSAC_MAX_ITERS,

        confidence=RANSAC_CONFIDENCE

    )

    if H is None or inlier_mask is None:

        return (
            keypoints_current,
            good_matches,
            None,
            {
                "reason": "HOMOGRAPHY_FAILED",
                "good_matches": len(good_matches)
            }
        )

    inlier_mask = inlier_mask.ravel().astype(bool)

    inlier_count = int(
        np.sum(inlier_mask)
    )

    inlier_ratio = (
        inlier_count / max(len(good_matches), 1)
    )

    projected = cv2.perspectiveTransform(
        src_points,
        H
    )

    projected = projected.reshape(-1, 2)

    target = dst_points.reshape(-1, 2)

    errors = np.linalg.norm(
        projected - target,
        axis=1
    )

    inlier_errors = errors[inlier_mask]

    if len(inlier_errors) > 0:

        median_error = float(
            np.median(inlier_errors)
        )

        p90_error = float(
            np.percentile(inlier_errors, 90)
        )

    else:

        median_error = float("inf")
        p90_error = float("inf")

    info = {

        "current_keypoints": len(keypoints_current),

        "raw_good_matches": raw_good_match_count,

        "good_matches": len(good_matches),

        "inliers": inlier_count,

        "inlier_ratio": float(inlier_ratio),

        "median_reprojection_error": median_error,

        "p90_reprojection_error": p90_error,

    }

    return (
        keypoints_current,
        good_matches,
        (H, inlier_mask),
        info
    )


# ============================================================
# 13. SIFT TRACKING
# ============================================================

def track_sift(frame, anchor, sift):

    rgb = frame["rgb"]

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    gray = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2GRAY
    )

    image_height, image_width = gray.shape[:2]

    (
        keypoints_current,
        matches,
        homography_result,
        info
    ) = match_anchor_to_current(
        anchor,
        gray,
        sift
    )

    if homography_result is None:

        return {

            "accepted": False,

            "bbox": anchor["bbox"],

            "polygon": None,

            "info": info

        }

    H, inlier_mask = homography_result

    if info["good_matches"] < MIN_GOOD_MATCHES:

        info["reason"] = "INSUFFICIENT_MATCHES"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    if info["inliers"] < MIN_INLIERS:

        info["reason"] = "INSUFFICIENT_INLIERS"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    if info["inlier_ratio"] < MIN_INLIER_RATIO:

        info["reason"] = "LOW_INLIER_RATIO"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    if (
        info["median_reprojection_error"]
        > MAX_MEDIAN_REPROJECTION_ERROR
    ):

        info["reason"] = "HIGH_MEDIAN_ERROR"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    if (
        info["p90_reprojection_error"]
        > MAX_P90_REPROJECTION_ERROR
    ):

        info["reason"] = "HIGH_P90_ERROR"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    # Project original anchor ROI corners
    polygon = cv2.perspectiveTransform(
        anchor["corners"],
        H
    )

    polygon = polygon.reshape(-1, 2)

    if not np.all(np.isfinite(polygon)):

        info["reason"] = "INVALID_POLYGON"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    # Convex polygon validation
    polygon_int = np.round(
        polygon
    ).astype(np.int32)

    if not cv2.isContourConvex(
        polygon_int.reshape(-1, 1, 2)
    ):

        info["reason"] = "NON_CONVEX_POLYGON"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    area = polygon_area(polygon)

    if area < MIN_POLYGON_AREA:

        info["reason"] = "POLYGON_TOO_SMALL"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    original_area = (
        anchor["width"] * anchor["height"]
    )

    area_ratio = area / max(original_area, 1.0)

    if not (
        MIN_AREA_RATIO
        <= area_ratio
        <= MAX_AREA_RATIO
    ):

        info["reason"] = "AREA_RATIO_OUT_OF_RANGE"

        info["area_ratio"] = float(area_ratio)

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    bbox = polygon_to_bbox(
        polygon,
        image_width,
        image_height
    )

    x, y, w, h = bbox

    if w < MIN_BBOX_WIDTH or h < MIN_BBOX_HEIGHT:

        info["reason"] = "BBOX_TOO_SMALL"

        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": info
        }

    info["reason"] = "OK"

    info["area_ratio"] = float(area_ratio)

    info["polygon_area"] = float(area)

    return {

        "accepted": True,

        "bbox": bbox,

        "polygon": polygon,

        "homography": H,

        "info": info

    }



# ============================================================
# 13-A. SHARED TRANSLATION SIFT REACQUISITION
# ============================================================


def show_sift_restart_diagnostic(frame, anchor, match_result):
    """
    Save a visual comparison of the saved anchor crop and current RGB frame.
    This function is diagnostic-only and does not modify tracking results.
    """
    try:
        diagnostic = match_result.get("_diagnostic")
        if diagnostic is None:
            print("[SIFT DIAGNOSTIC] No matching details are available.", flush=True)
            return False

        anchor_image = cv2.imread(str(ANCHOR_PATH), cv2.IMREAD_COLOR)
        if anchor_image is None:
            print(
                f"[SIFT DIAGNOSTIC] Failed to read anchor image: {ANCHOR_PATH}",
                flush=True,
            )
            return False

        current_rgb = frame["rgb"]
        current_bgr = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2BGR)

        ax, ay, _, _ = anchor["bbox"]
        reference_keypoints = diagnostic["reference_keypoints"]
        current_keypoints = diagnostic["current_keypoints"]
        candidates = diagnostic["candidates"]
        selected = diagnostic["selected"]

        ref_h, ref_w = anchor_image.shape[:2]
        cur_h, cur_w = current_bgr.shape[:2]

        canvas = np.zeros(
            (max(ref_h, cur_h), ref_w + cur_w, 3),
            dtype=np.uint8,
        )
        canvas[:ref_h, :ref_w] = anchor_image
        canvas[:cur_h, ref_w:ref_w + cur_w] = current_bgr

        selected_pairs = {
            (item["query"], item["train"])
            for item in selected
        }

        # Draw candidate matches. Limit visual clutter.
        ranked = sorted(
            candidates,
            key=lambda item: item["distance"]
        )[:200]

        for item in ranked:
            q = item["query"]
            t = item["train"]

            if q >= len(reference_keypoints):
                continue
            if t >= len(current_keypoints):
                continue

            ref_pt = reference_keypoints[q].pt
            cur_pt = current_keypoints[t].pt

            p1 = (
                int(round(ref_pt[0] - ax)),
                int(round(ref_pt[1] - ay)),
            )
            p2 = (
                int(round(cur_pt[0] + ref_w)),
                int(round(cur_pt[1])),
            )

            is_selected = (q, t) in selected_pairs
            color = (0, 255, 0) if is_selected else (0, 0, 255)
            thickness = 2 if is_selected else 1

            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)

        info = match_result.get("info", {})
        header_height = 110
        header = np.zeros((header_height, canvas.shape[1], 3), dtype=np.uint8)

        lines = [
            "SIFT RESTART MATCH DIAGNOSTIC",
            f"Sequence: {frame.get('sequence', -1)}",
            f"Reason: {info.get('reason', 'UNKNOWN')}",
            f"Candidates: {len(candidates)} | Selected inliers: {len(selected)}",
            "GREEN = selected inlier | RED = other descriptor candidate",
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                header,
                line,
                (12, 23 + i * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        result = np.vstack([header, canvas])

        cv2.imshow("SIFT Restart Diagnostic", result)
        cv2.waitKey(1)
        return True

    except Exception as exc:
        print(
            f"[SIFT DIAGNOSTIC] Error: {exc}",
            flush=True,
        )
        return False


def reacquire_sift_translation(frame, anchor, sift):
    """
    Shared SIFT reacquisition for translation-dominant motion.
    Used during both restart and runtime LK-failure recovery.
    """

    rgb = frame["rgb"]
    gray = cv2.cvtColor(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        cv2.COLOR_BGR2GRAY
    )

    image_height, image_width = gray.shape[:2]

    keypoints_current, descriptors_current = (
        sift.detectAndCompute(gray, None)
    )

    if descriptors_current is None or len(descriptors_current) < 3:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "NO_CURRENT_DESCRIPTORS"
            }
        }

    anchor_descriptors = np.asarray(
        anchor["descriptors"],
        dtype=np.float32
    )

    matcher = cv2.BFMatcher(
        cv2.NORM_L2,
        crossCheck=False
    )

    knn_matches = matcher.knnMatch(
        anchor_descriptors,
        descriptors_current,
        k=3
    )

    # Collect the three nearest candidates for each anchor feature.
    # The absolute descriptor-distance limit retains the experimentally
    # verified correspondences, including the third-ranked candidate.
    MAX_DESCRIPTOR_DISTANCE = 450.0
    TRANSLATION_TOLERANCE_PX = 8.0
    MIN_TRANSLATION_INLIERS = 10

    candidates = []

    for query_idx, pair in enumerate(knn_matches):

        anchor_x, anchor_y = anchor["keypoints"][query_idx].pt

        for rank, match in enumerate(pair):

            if match.distance > MAX_DESCRIPTOR_DISTANCE:
                continue

            current_x, current_y = (
                keypoints_current[match.trainIdx].pt
            )

            candidates.append({
                "query": query_idx,
                "train": match.trainIdx,
                "rank": rank + 1,
                "dx": float(current_x - anchor_x),
                "dy": float(current_y - anchor_y),
                "distance": float(match.distance),
                "anchor_x": float(anchor_x),
                "anchor_y": float(anchor_y),
                "current_x": float(current_x),
                "current_y": float(current_y),
            })

    if not candidates:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "NO_TRANSLATION_CANDIDATES",
                "current_keypoints": len(keypoints_current),
            }
        }

    def select_unique_inliers(dx_center, dy_center):
        nearby = [
            item for item in candidates
            if abs(item["dx"] - dx_center)
                <= TRANSLATION_TOLERANCE_PX
            and abs(item["dy"] - dy_center)
                <= TRANSLATION_TOLERANCE_PX
        ]

        # One anchor feature and one current feature may be used only once.
        nearby.sort(key=lambda item: item["distance"])

        selected = []
        used_queries = set()
        used_trains = set()

        for item in nearby:

            if item["query"] in used_queries:
                continue

            if item["train"] in used_trains:
                continue

            selected.append(item)
            used_queries.add(item["query"])
            used_trains.add(item["train"])

        return selected

    # Translation hypotheses are generated from all candidate matches.
    best_selected = []
    best_score = None

    for seed in candidates:

        selected = select_unique_inliers(
            seed["dx"],
            seed["dy"]
        )

        if len(selected) < MIN_TRANSLATION_INLIERS:
            continue

        median_distance = float(np.median([
            item["distance"] for item in selected
        ]))

        median_residual = float(np.median([
            np.hypot(
                item["dx"] - seed["dx"],
                item["dy"] - seed["dy"]
            )
            for item in selected
        ]))

        score = (
            len(selected),
            -median_distance,
            -median_residual
        )

        if best_score is None or score > best_score:
            best_score = score
            best_selected = selected

    if len(best_selected) < MIN_TRANSLATION_INLIERS:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "INSUFFICIENT_TRANSLATION_INLIERS",
                "candidate_count": len(candidates),
                "current_keypoints": len(keypoints_current),
                "best_inliers": len(best_selected),
            },
            "_diagnostic": {
                "reference_keypoints": anchor["keypoints"],
                "current_keypoints": keypoints_current,
                "candidates": candidates,
                "selected": best_selected,
            },
        }

    # Refine the translation estimate and reselect unique correspondences.
    for _ in range(2):

        dx = float(np.median([
            item["dx"] for item in best_selected
        ]))

        dy = float(np.median([
            item["dy"] for item in best_selected
        ]))

        best_selected = select_unique_inliers(dx, dy)

        if len(best_selected) < MIN_TRANSLATION_INLIERS:
            break

    if len(best_selected) < MIN_TRANSLATION_INLIERS:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "TRANSLATION_REFINEMENT_FAILED",
                "candidate_count": len(candidates),
                "best_inliers": len(best_selected),
            }
        }

    dx = float(np.median([
        item["dx"] for item in best_selected
    ]))

    dy = float(np.median([
        item["dy"] for item in best_selected
    ]))

    residuals = [
        float(np.hypot(
            item["dx"] - dx,
            item["dy"] - dy
        ))
        for item in best_selected
    ]

    median_residual = float(np.median(residuals))
    max_residual = float(np.max(residuals))

    # Require spatial distribution in both image axes.
    source_x = [item["anchor_x"] for item in best_selected]
    source_y = [item["anchor_y"] for item in best_selected]

    spread_x = float(max(source_x) - min(source_x))
    spread_y = float(max(source_y) - min(source_y))

    if spread_x < 15.0 or spread_y < 15.0:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "INSUFFICIENT_FEATURE_SPREAD",
                "inliers": len(best_selected),
                "spread_x": spread_x,
                "spread_y": spread_y,
            }
        }

    if max_residual > TRANSLATION_TOLERANCE_PX:
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "TRANSLATION_RESIDUAL_TOO_HIGH",
                "inliers": len(best_selected),
                "median_residual": median_residual,
                "max_residual": max_residual,
            }
        }

    # Translate the original anchor polygon without rotation or scaling.
    polygon = (
        anchor["corners"].reshape(-1, 2).astype(np.float32)
        + np.array([dx, dy], dtype=np.float32)
    )

    if not np.all(np.isfinite(polygon)):
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "INVALID_TRANSLATED_POLYGON"
            }
        }

    polygon_int = np.round(polygon).astype(np.int32)

    if not cv2.isContourConvex(
        polygon_int.reshape(-1, 1, 2)
    ):
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "NON_CONVEX_TRANSLATED_POLYGON"
            }
        }

    bbox = polygon_to_bbox(
        polygon,
        image_width,
        image_height
    )

    x, y, w, h = bbox

    if (
        w < MIN_BBOX_WIDTH
        or h < MIN_BBOX_HEIGHT
        or w <= 0
        or h <= 0
    ):
        return {
            "accepted": False,
            "bbox": anchor["bbox"],
            "polygon": None,
            "info": {
                "reason": "TRANSLATED_BBOX_TOO_SMALL",
                "bbox": bbox,
            }
        }

    # Reject SIFT matches that geometrically fit the target but lie on a
    # differently distanced background surface.
    reference_depth_m = anchor.get("reference_depth_m")
    if reference_depth_m is not None:
        depth_mm = frame.get("depth_mm")
        if depth_mm is None or depth_mm.shape[:2] != (image_height, image_width):
            return {
                "accepted": False,
                "bbox": anchor["bbox"],
                "polygon": None,
                "info": {
                    "reason": "REACQUIRE_DEPTH_UNAVAILABLE",
                    "reference_depth_m": float(reference_depth_m),
                },
            }

        feature_depths = []
        for item in best_selected:
            px = int(round(item["current_x"]))
            py = int(round(item["current_y"]))
            if 0 <= px < image_width and 0 <= py < image_height:
                patch = depth_mm[
                    max(0, py - 1):min(image_height, py + 2),
                    max(0, px - 1):min(image_width, px + 2)
                ].astype(np.float32)
                valid = patch[
                    (patch >= MIN_VALID_DEPTH_MM)
                    & (patch <= MAX_VALID_DEPTH_MM)
                ]
                if valid.size:
                    feature_depths.append(float(np.median(valid) / 1000.0))

        required_depth_features = max(
            6, int(np.ceil(0.60 * len(best_selected)))
        )
        if len(feature_depths) < required_depth_features:
            return {
                "accepted": False,
                "bbox": anchor["bbox"],
                "polygon": None,
                "info": {
                    "reason": "REACQUIRE_INSUFFICIENT_FEATURE_DEPTH",
                    "valid_depth_features": len(feature_depths),
                    "required_depth_features": required_depth_features,
                },
            }

        candidate_median_depth = float(np.median(feature_depths))
        depth_tolerance_m = max(0.20, 0.10 * float(reference_depth_m))
        depth_error_m = abs(candidate_median_depth - float(reference_depth_m))
        if depth_error_m > depth_tolerance_m:
            return {
                "accepted": False,
                "bbox": anchor["bbox"],
                "polygon": None,
                "info": {
                    "reason": "REACQUIRE_BACKGROUND_DEPTH_MISMATCH",
                    "reference_depth_m": float(reference_depth_m),
                    "candidate_depth_m": candidate_median_depth,
                    "depth_error_m": depth_error_m,
                    "depth_tolerance_m": depth_tolerance_m,
                },
            }

    info = {
        "reason": "OK_TRANSLATION",
        "current_keypoints": len(keypoints_current),
        "candidate_count": len(candidates),
        "good_matches": len(best_selected),
        "inliers": len(best_selected),
        "dx": dx,
        "dy": dy,
        "median_residual": median_residual,
        "max_residual": max_residual,
        "median_descriptor_distance": float(np.median([
            item["distance"] for item in best_selected
        ])),
        "feature_spread_x": spread_x,
        "feature_spread_y": spread_y,
        "bbox": bbox,
    }

    return {
        "accepted": True,
        "bbox": bbox,
        "polygon": polygon,
        "info": info,
    }


# ============================================================
# 14. DEPTH INFORMATION
# ============================================================

def get_depth_info(depth_mm, bbox):

    image_height, image_width = depth_mm.shape[:2]

    x, y, w, h = bbox

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(image_width, x + w)
    y2 = min(image_height, y + h)

    if x2 <= x1 or y2 <= y1:

        return {
            "valid": False,
            "reason": "INVALID_BBOX"
        }

    roi_depth = depth_mm[
        y1:y2,
        x1:x2
    ]

    valid = roi_depth[
        (roi_depth >= MIN_VALID_DEPTH_MM)
        &
        (roi_depth <= MAX_VALID_DEPTH_MM)
    ]

    if valid.size == 0:

        return {
            "valid": False,
            "reason": "NO_VALID_DEPTH"
        }

    return {

        "valid": True,

        "median_mm": float(
            np.median(valid)
        ),

        "mean_mm": float(
            np.mean(valid)
        ),

        "min_mm": int(
            np.min(valid)
        ),

        "max_mm": int(
            np.max(valid)
        ),

        "valid_pixels": int(
            valid.size
        ),

    }


# ============================================================
# 15. OVERLAY DRAWING
# ============================================================

def draw_overlay(
    frame,
    bbox,
    polygon,
    status,
    tracking_info,
    depth_info,
    fps
):

    rgb = frame["rgb"]

    image = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    x, y, w, h = bbox

    if polygon is not None:

        polygon_int = np.round(
            polygon
        ).astype(np.int32)

        cv2.polylines(

            image,

            [polygon_int],

            True,

            (0, 255, 0),

            2

        )

    # BBox is shown even when tracking is lost.
    # It represents the last accepted position.
    color = (
        (0, 255, 0)
        if status == "TRACKING"
        else (0, 165, 255)
    )

    cv2.rectangle(

        image,

        (x, y),

        (x + w, y + h),

        color,

        2

    )

    cv2.putText(

        image,

        f"STATUS: {status}",

        (10, 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        color,

        2

    )

    cv2.putText(

        image,

        f"FPS: {fps:.1f}",

        (10, 52),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 0),

        2

    )

    cv2.putText(

        image,

        f"SEQ: {frame['sequence']}",

        (10, 78),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 0),

        2

    )

    if tracking_info:

        good = tracking_info.get(
            "good_matches", 0
        )

        inliers = tracking_info.get(
            "inliers", 0
        )

        ratio = tracking_info.get(
            "inlier_ratio", 0.0
        )

        cv2.putText(

            image,

            f"Matches: {good}  Inliers: {inliers}",

            (10, 105),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            (255, 255, 0),

            1

        )

        cv2.putText(

            image,

            f"Inlier ratio: {ratio:.2f}",

            (10, 130),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            (255, 255, 0),

            1

        )

        reason = tracking_info.get(
            "reason", ""
        )

        cv2.putText(

            image,

            f"Result: {reason}",

            (10, 155),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            (255, 255, 0),

            1

        )

        mode = tracking_info.get("mode", "")
        lk_count = tracking_info.get("lk_points", tracking_info.get("lk_points_reinitialized", 0))
        step_dx = tracking_info.get("step_dx_px", 0.0)
        step_dy = tracking_info.get("step_dy_px", 0.0)
        cv2.putText(
            image,
            f"Mode: {mode}  LK: {lk_count}  dXY: ({step_dx:.1f}, {step_dy:.1f}) px",
            (10, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
        )

    if depth_info and depth_info.get("valid"):

        distance = depth_info["median_mm"]

        cv2.putText(

            image,

            f"Depth median: {distance:.0f} mm",

            (10, 210),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (0, 255, 255),

            2

        )

    cv2.putText(

        image,

        "Q: Quit | R: Reset ROI | P: Pause",

        (10, image.shape[0] - 15),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (255, 255, 255),

        1

    )

    return image


# ============================================================
# 16. ATOMIC JSON RESULT
# ============================================================

def save_result(
    frame,
    bbox,
    polygon,
    status,
    tracking_info,
    depth_info,
    motion_info=None,
    selection_id=None,
    selection_bbox=None,
):

    x, y, w, h = bbox

    result = {

        "timestamp": float(frame["timestamp"]),

        "sequence": int(frame["sequence"]),

        "camera_frame_number": int(
            frame["camera_frame_number"]
        ),

        "status": status,

        "bbox": {

            "x": int(x),

            "y": int(y),

            "width": int(w),

            "height": int(h)

        },

        "polygon": (
            np.asarray(
                polygon,
                dtype=float
            ).tolist()
            if polygon is not None
            else None
        ),

        "tracking": tracking_info,

        "motion": motion_info or {"valid": False, "source": "NONE"},

        "selection_id": int(selection_id) if selection_id is not None else None,

        "selection_bbox": (
            {
                "x": int(selection_bbox[0]),
                "y": int(selection_bbox[1]),
                "width": int(selection_bbox[2]),
                "height": int(selection_bbox[3]),
            }
            if selection_bbox is not None else None
        ),

        "depth": depth_info,

        "camera": {

            "model": "Intel RealSense D435",

            "width": int(
                frame["rgb"].shape[1]
            ),

            "height": int(
                frame["rgb"].shape[0]
            ),

            "K": frame["K"].tolist(),

            "sensor_depth_scale": float(
                frame["sensor_depth_scale"]
            ),

            "depth_unit": "millimeter"

        }

    }

    temp_path = ROI_JSON.with_suffix(".json.tmp")

    try:

        with open(
            temp_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                result,
                f,
                indent=2,
                ensure_ascii=False
            )

            f.flush()
            os.fsync(f.fileno())

        os.replace(
            temp_path,
            ROI_JSON
        )

    except Exception as e:

        print("[ERROR] JSON save failed:", e)

        try:
            if temp_path.exists():
                temp_path.unlink()
        except Exception:
            pass


# ============================================================
# 17. INITIALIZATION DISPLAY
# ============================================================

def wait_for_first_frame():


    while not stop_event.is_set():

        frame = get_latest_frame()

        if frame is not None:
            return frame

        if capture_error:
            raise RuntimeError(capture_error)

        key = cv2.waitKey(10) & 0xFF

        if key == ord("q"):
            stop_event.set()
            return None

    return None



# MegaPose dependencies
import csv
from datetime import datetime
import torch
from pose_transform import camera_pose_to_world_pose, load_calibration
import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")
from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
from megapose.datasets.scene_dataset import ObjectData
from megapose.inference.types import ObservationTensor
from megapose.inference.utils import make_detections_from_object_data
from megapose.lib3d.transform import Transform
from megapose.utils.load_model import NAMED_MODELS, load_named_model

# CPU inference thread limits. Keep these consistent with the environment above.
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

# ================================================================
# CONFIGURATION
# ================================================================

DATA = ROOT / "local_data/examples/industrial-part"

LIVE_DIR = ROOT / "live_data"

FRAME_PATH = LIVE_DIR / "live_frame.npz"  # Legacy debug path; inference uses memory

ROI_JSON = ROOT / "roi_tracking/live_roi.json"

OUTPUT_DIR = DATA / "outputs"

MESH_DIR = DATA / "meshes/industrial-part"

MESH_PATH = MESH_DIR / "model.ply"

POSE_JSON = OUTPUT_DIR / "live_object_data.json"

FILTERED_MOTION_CSV = OUTPUT_DIR / "live_filtered_motion_log.csv"
FILTERED_MOTION_JSON = OUTPUT_DIR / "live_filtered_motion.json"

# Last accepted MegaPose TensorCollection + ROI motion reference.
RESTART_STATE_PATH = OUTPUT_DIR / "restart_pose_state.pt"

OVERLAY_PATH = LIVE_DIR / "live_overlay.jpg"

LABEL = "industrial-part"

MODEL_NAME = (
    "megapose-1.0-RGB-multi-hypothesis-icp"
)


# ------------------------------------------------
# Display
# ------------------------------------------------

SHOW_WINDOW = True

# 0 = continuous inference
# 1 = stop after the first successfully processed pose

WINDOW_NAME = "MegaPose Live 6D Pose"

POLL_INTERVAL = 0.01


# ------------------------------------------------
# Frame / ROI synchronization
# ------------------------------------------------

# Maximum time to wait for the corresponding ROI.
ROI_SYNC_TIMEOUT = 0.75

# Time between synchronization attempts.
ROI_SYNC_POLL_INTERVAL = 0.01


# ------------------------------------------------
# ROI validation
# ------------------------------------------------

# Minimum allowed ROI dimensions.
MIN_ROI_WIDTH = 16

MIN_ROI_HEIGHT = 16

# Minimum number of valid depth pixels.
MIN_VALID_DEPTH_PIXELS = 20

# Minimum valid depth ratio inside the ROI.
MIN_DEPTH_VALID_RATIO = 0.20

# Broad physical depth range for input validation.
# These are not object-specific scene constraints.
MIN_VALID_DEPTH_M = 0.10

MAX_VALID_DEPTH_M = 5.00


# ------------------------------------------------
# Temporal pose selection
# ------------------------------------------------

POSE_SCORE_MARGIN = 0.5

MAX_TEMPORAL_ROTATION_DEG = 60.0

MAX_ICP_CORRECTION_DEG = 30.0

MAX_POST_ICP_ROTATION_DEG = 12.0



# ================================================================
# DEVICE INITIALIZATION
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)






# MegaPose model initialization is performed inside main().
# Keeping renderer startup out of module import is required by multiprocessing spawn.


def rotation_difference_deg(
    rotation_a,
    rotation_b
):
    """
    Calculate the angular difference between two rotations.
    """

    relative_rotation = (
        rotation_a.T @ rotation_b
    )

    cosine = (
        np.trace(relative_rotation) - 1.0
    ) / 2.0

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def quaternion_to_euler_xyz(
    qx,
    qy,
    qz,
    qw
):
    """
    Convert quaternion (x, y, z, w) to Euler angles.

    Returns:
        roll, pitch, yaw in degrees.

    Convention:
        Roll  = rotation around X
        Pitch = rotation around Y
        Yaw   = rotation around Z

        Rotation composition:
        Rz(yaw) * Ry(pitch) * Rx(roll)
    """

    norm = np.sqrt(
        qx * qx
        + qy * qy
        + qz * qz
        + qw * qw
    )

    if norm < 1e-12:

        raise ValueError(
            "Invalid zero-length quaternion."
        )

    qx /= norm
    qy /= norm
    qz /= norm
    qw /= norm

    sin_roll = 2.0 * (
        qw * qx + qy * qz
    )

    cos_roll = 1.0 - 2.0 * (
        qx * qx + qy * qy
    )

    roll = np.arctan2(
        sin_roll,
        cos_roll
    )

    sin_pitch = 2.0 * (
        qw * qy - qz * qx
    )

    sin_pitch = np.clip(
        sin_pitch,
        -1.0,
        1.0
    )

    pitch = np.arcsin(
        sin_pitch
    )

    sin_yaw = 2.0 * (
        qw * qz + qx * qy
    )

    cos_yaw = 1.0 - 2.0 * (
        qy * qy + qz * qz
    )

    yaw = np.arctan2(
        sin_yaw,
        cos_yaw
    )

    return np.degrees([
        roll,
        pitch,
        yaw
    ])


def publish_initial_standard_pose_rpy(reference_world_quaternion):
    """Publish the calibrated world-frame reference quaternion as RPY degrees."""
    world_quaternion = np.asarray(
        reference_world_quaternion, dtype=np.float64
    ).reshape(-1)
    if world_quaternion.shape != (4,) or not np.all(np.isfinite(world_quaternion)):
        raise ValueError("Calibrated world quaternion must contain four finite values.")
    quaternion_norm = float(np.linalg.norm(world_quaternion))
    if not np.isfinite(quaternion_norm) or quaternion_norm < 1e-8:
        raise ValueError("Calibrated world quaternion has an invalid norm.")
    world_quaternion = world_quaternion / quaternion_norm

    roll, pitch, yaw = quaternion_to_euler_xyz(*world_quaternion)
    payload = {
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
        "timestamp": float(time.time()),
        "source": "megapose_30_sample_calibrated_reference",
        "frame": "world",
    }
    temporary_path = INITIAL_STANDARD_POSE_RPY_PATH.with_suffix(".tmp")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, allow_nan=False)
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary_path, INITIAL_STANDARD_POSE_RPY_PATH)
    print(
        "[INITIAL POSE] World-frame RPY published to Control Station: "
        f"({roll:+.3f}, {pitch:+.3f}, {yaw:+.3f}) deg",
        flush=True,
    )
    return payload


# ================================================================
# INPUT FILE READING
# ================================================================


def validate_frame(frame):

    rgb = frame["rgb"]

    depth_mm = frame["depth_mm"]

    K = frame["K"]

    if rgb.ndim != 3:

        return False, "RGB_DIMENSION_ERROR"

    if rgb.shape[2] != 3:

        return False, "RGB_CHANNEL_ERROR"

    if depth_mm.shape != rgb.shape[:2]:

        return False, "DEPTH_SHAPE_ERROR"

    if K.shape != (3, 3):

        return False, "CAMERA_MATRIX_ERROR"

    if not np.all(
        np.isfinite(K)
    ):

        return False, "CAMERA_MATRIX_NONFINITE"

    if K[0, 0] <= 0 or K[1, 1] <= 0:

        return False, "INVALID_FOCAL_LENGTH"

    return True, "PASS"


# ================================================================
# ROI VALIDATION
# ================================================================

def validate_roi(
    frame,
    roi
):
    """
    Validate SIFT ROI using the actual live_roi.json schema.

    Supports:
      status: "TRACKING"
      bbox: {x, y, width, height}

    Also supports the previous bbox_xyxy schema.
    """

    frame_sequence = frame["sequence"]
    rgb = frame["rgb"]
    depth_mm = frame["depth_mm"]

    height, width = rgb.shape[:2]

    # ------------------------------------------------------------
    # Sequence validation
    # ------------------------------------------------------------

    try:
        roi_sequence = int(roi["sequence"])
    except (KeyError, TypeError, ValueError):
        return None, "INVALID_ROI_SEQUENCE"

    if roi_sequence != frame_sequence:
        return None, "SEQUENCE_MISMATCH"

    # ------------------------------------------------------------
    # Tracking status validation
    # ------------------------------------------------------------

    tracking = roi.get("tracking", {})

    tracking_status = roi.get(
        "status",
        tracking.get("status")
    )

    if tracking_status != "TRACKING":
        return None, f"TRACKING_STATUS_{tracking_status}"

    # ------------------------------------------------------------
    # BBox extraction
    # ------------------------------------------------------------

    try:
        if "bbox_xyxy" in roi:
            bbox = np.asarray(
                roi["bbox_xyxy"],
                dtype=np.float64
            )

        else:
            bbox_data = roi["bbox"]

            x = float(bbox_data["x"])
            y = float(bbox_data["y"])
            bbox_width = float(bbox_data["width"])
            bbox_height = float(bbox_data["height"])

            bbox = np.asarray(
                [
                    x,
                    y,
                    x + bbox_width,
                    y + bbox_height
                ],
                dtype=np.float64
            )

    except (KeyError, TypeError, ValueError):
        return None, "INVALID_BBOX"

    if bbox.shape != (4,):
        return None, "INVALID_BBOX_SHAPE"

    if not np.all(np.isfinite(bbox)):
        return None, "BBOX_NONFINITE"

    x1, y1, x2, y2 = bbox.tolist()

    if x2 <= x1 or y2 <= y1:
        return None, "INVALID_BBOX_GEOMETRY"

    # ------------------------------------------------------------
    # Image boundary validation
    # ------------------------------------------------------------

    if (
        x1 < 0
        or y1 < 0
        or x2 > width
        or y2 > height
    ):
        return None, "BBOX_OUTSIDE_IMAGE"

    roi_width = x2 - x1
    roi_height = y2 - y1

    if roi_width < MIN_ROI_WIDTH:
        return None, "ROI_TOO_NARROW"

    if roi_height < MIN_ROI_HEIGHT:
        return None, "ROI_TOO_SHORT"

    bbox_int = [
        int(np.floor(x1)),
        int(np.floor(y1)),
        int(np.ceil(x2)),
        int(np.ceil(y2))
    ]

    x1i, y1i, x2i, y2i = bbox_int

    # ------------------------------------------------------------
    # Depth validation inside ROI
    # ------------------------------------------------------------

    roi_depth_mm = depth_mm[
        y1i:y2i,
        x1i:x2i
    ]

    if roi_depth_mm.size == 0:
        return None, "EMPTY_DEPTH_ROI"

    roi_depth_m = (
        roi_depth_mm.astype(np.float32) / 1000.0
    )

    valid_depth_mask = (
        np.isfinite(roi_depth_m)
        & (roi_depth_m >= MIN_VALID_DEPTH_M)
        & (roi_depth_m <= MAX_VALID_DEPTH_M)
    )

    valid_depth_values = roi_depth_m[valid_depth_mask]

    total_pixels = roi_depth_mm.size
    valid_pixels = len(valid_depth_values)

    valid_ratio = (
        valid_pixels / total_pixels
        if total_pixels > 0
        else 0.0
    )

    if valid_pixels < MIN_VALID_DEPTH_PIXELS:
        return None, "INSUFFICIENT_DEPTH_PIXELS"

    if valid_ratio < MIN_DEPTH_VALID_RATIO:
        return None, "LOW_DEPTH_VALID_RATIO"

    median_depth = float(np.median(valid_depth_values))

    p10_depth = float(
        np.percentile(valid_depth_values, 10)
    )

    p90_depth = float(
        np.percentile(valid_depth_values, 90)
    )

    # ------------------------------------------------------------
    # SIFT depth diagnostic information
    # ------------------------------------------------------------

    roi_depth_info = roi.get("depth", {})

    tracker_median_depth = roi_depth_info.get(
        "median_depth"
    )

    if tracker_median_depth is None:
        tracker_median_mm = roi_depth_info.get("median_mm")

        if tracker_median_mm is not None:
            tracker_median_depth = (
                float(tracker_median_mm) / 1000.0
            )

    tracker_valid_ratio = roi_depth_info.get(
        "valid_ratio"
    )

    if tracker_valid_ratio is None:
        tracker_valid_pixels = roi_depth_info.get(
            "valid_pixels"
        )

        tracking_info = roi.get("tracking", {})
        polygon_area = tracking_info.get("polygon_area")

        if (
            tracker_valid_pixels is not None
            and polygon_area is not None
            and float(polygon_area) > 0
        ):
            tracker_valid_ratio = (
                float(tracker_valid_pixels)
                / float(polygon_area)
            )

    detection = {
        "bbox": bbox_int,
        "bbox_float": bbox.tolist(),
        "width": roi_width,
        "height": roi_height,
        "area": roi_width * roi_height,
        "median_depth": median_depth,
        "p10_depth": p10_depth,
        "p90_depth": p90_depth,
        "valid_depth_pixels": valid_pixels,
        "valid_depth_ratio": valid_ratio,
        "tracker_median_depth": tracker_median_depth,
        "tracker_valid_ratio": tracker_valid_ratio
    }

    return detection, "PASS"



# ================================================================
# SAVE POSE JSON
# ================================================================

def save_pose_json(
    label,
    pose
):
    """
    Save only one validated final pose.
    """

    object_data = ObjectData(
        label=label,
        TWO=Transform(pose)
    )

    result = [
        object_data.to_json()
    ]

    temp_path = POSE_JSON.with_suffix(
        ".tmp"
    )

    with open(
        temp_path,
        "w"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    os.replace(
        temp_path,
        POSE_JSON
    )


def _serialize_restart_anchor(anchor):
    if anchor is None:
        raise ValueError("SIFT anchor is unavailable")
    keypoints = np.asarray([
        [kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response,
         kp.octave, kp.class_id]
        for kp in anchor["keypoints"]
    ], dtype=np.float32)
    descriptors = np.asarray(anchor["descriptors"], dtype=np.float32)
    if len(keypoints) < MIN_GOOD_MATCHES or descriptors.shape[0] != len(keypoints):
        raise ValueError("SIFT anchor does not contain enough matching features")
    return {
        "bbox": tuple(int(v) for v in anchor["bbox"]),
        "keypoints": keypoints,
        "descriptors": descriptors,
        "reference_depth_m": anchor.get("reference_depth_m"),
    }


def _restore_restart_anchor(anchor_state, sift):
    bbox = tuple(int(v) for v in anchor_state["bbox"])
    keypoint_data = np.asarray(anchor_state["keypoints"], dtype=np.float32)
    descriptors = np.asarray(anchor_state["descriptors"], dtype=np.float32)
    if (len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0
            or keypoint_data.ndim != 2 or keypoint_data.shape[1] != 7
            or len(keypoint_data) < MIN_GOOD_MATCHES
            or descriptors.ndim != 2 or descriptors.shape[0] != len(keypoint_data)):
        raise ValueError("saved SIFT anchor is invalid")
    keypoints = [
        cv2.KeyPoint(
            float(row[0]), float(row[1]), float(row[2]), float(row[3]),
            float(row[4]), int(row[5]), int(row[6])
        )
        for row in keypoint_data
    ]
    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "bbox": bbox,
        "corners": bbox_corners_from_size(bbox),
        "width": bbox[2],
        "height": bbox[3],
        "feature_count": len(keypoints),
        "points": np.float32([kp.pt for kp in keypoints]).reshape(-1, 1, 2),
        "gray": None,
        "reference_depth_m": anchor_state.get("reference_depth_m"),
        "sequence": -1,
    }


def _restore_legacy_restart_anchor(sift):
    """Upgrade a version-1 checkpoint using the saved anchor crop and ROI JSON."""
    if not ANCHOR_PATH.is_file() or not ROI_JSON.is_file():
        raise ValueError("legacy checkpoint has no saved SIFT anchor files")
    with open(ROI_JSON, "r") as f:
        roi_record = json.load(f)
    selection_bbox = roi_record.get("selection_bbox")
    if not isinstance(selection_bbox, dict):
        raise ValueError("legacy ROI record has no selection_bbox")
    bbox = tuple(int(selection_bbox[k]) for k in ("x", "y", "width", "height"))
    crop = cv2.imread(str(ANCHOR_PATH), cv2.IMREAD_GRAYSCALE)
    if crop is None:
        raise ValueError("legacy anchor image cannot be read")
    keypoints, descriptors = sift.detectAndCompute(crop, None)
    if descriptors is None or len(keypoints) < MIN_GOOD_MATCHES:
        raise ValueError("legacy anchor image has insufficient SIFT features")
    x, y, _, _ = bbox
    translated = [
        cv2.KeyPoint(
            float(kp.pt[0] + x), float(kp.pt[1] + y), float(kp.size),
            float(kp.angle), float(kp.response), int(kp.octave), int(kp.class_id)
        )
        for kp in keypoints
    ]
    return _restore_restart_anchor({
        "bbox": bbox,
        "keypoints": np.asarray([
            [kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response,
             kp.octave, kp.class_id] for kp in translated
        ], dtype=np.float32),
        "descriptors": descriptors,
    }, sift)


def save_restart_pose_state(
    output, pose, center_u, depth_m, K, anchor,
    reference_world_quaternion=None,
):
    """Save the immutable first accepted pose, SIFT anchor, and optional calibrated orientation."""
    temp_path = RESTART_STATE_PATH.with_suffix(".tmp")
    try:
        state = {
            "version": 4 if reference_world_quaternion is not None else 3,
            "label": LABEL,
            "model_name": MODEL_NAME,
            "output": output.clone(),
            "pose_matrix": np.asarray(pose, dtype=np.float64),
            "center_u": float(center_u),
            "depth_m": float(depth_m),
            "K": np.asarray(K, dtype=np.float64),
            "T_CW": np.asarray(load_calibration(), dtype=np.float64),
            "anchor": _serialize_restart_anchor({
                **anchor,
                "reference_depth_m": (
                    anchor.get("reference_depth_m")
                    if anchor.get("reference_depth_m") is not None
                    else float(depth_m)
                ),
            }),
        }
        if reference_world_quaternion is not None:
            state["reference_world_quaternion"] = quaternion_normalize_xyzw(
                reference_world_quaternion
            )
        torch.save(state, temp_path)
        os.replace(temp_path, RESTART_STATE_PATH)
        print(f"[RESTART STATE]  Bounding box saved: {RESTART_STATE_PATH}", flush=True)
        return True
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"[RESTART STATE] Failed to save bounding box: {exc}", flush=True)
        return False


def load_restart_pose_state(current_K, sift):
    """Restore pose and SIFT anchor when camera/model calibration matches."""
    if not RESTART_STATE_PATH.is_file():
        print("[RESTART STATE] No saved pose found; using the full pipeline for the initial run.", flush=True)
        return None
    try:
        state = torch.load(
            RESTART_STATE_PATH, map_location=device, weights_only=False
        )
        state_version = state.get("version")
        if state_version not in (3, 4):
            raise ValueError("unsupported restart-state version")
        if state.get("label") != LABEL or state.get("model_name") != MODEL_NAME:
            raise ValueError("object label or MegaPose model does not match")
        saved_K = np.asarray(state["K"], dtype=np.float64)
        saved_T_CW = np.asarray(state["T_CW"], dtype=np.float64)
        current_T_CW = np.asarray(load_calibration(), dtype=np.float64)
        if saved_K.shape != np.asarray(current_K).shape or not np.allclose(
            saved_K, np.asarray(current_K, dtype=np.float64), rtol=1e-5, atol=1e-5
        ):
            raise ValueError("camera intrinsics changed")
        if saved_T_CW.shape != current_T_CW.shape or not np.allclose(
            saved_T_CW, current_T_CW, rtol=1e-6, atol=1e-6
        ):
            raise ValueError("camera-to-world calibration changed")
        output = state["output"]
        pose = np.asarray(state["pose_matrix"], dtype=np.float64)
        center_u = float(state["center_u"])
        depth_m = float(state["depth_m"])
        if (
            len(output.poses) != 1 or pose.shape != (4, 4)
            or not np.all(np.isfinite(pose)) or not np.isfinite(center_u)
            or not np.isfinite(depth_m) or depth_m <= 0.0
        ):
            raise ValueError("saved pose state is invalid")
        if state_version in (3, 4) and "anchor" in state:
            anchor = _restore_restart_anchor(state["anchor"], sift)
        else:
            anchor = _restore_legacy_restart_anchor(sift)
        reference_world_quaternion = None
        if state_version == 4:
            reference_world_quaternion = quaternion_normalize_xyzw(
                state["reference_world_quaternion"]
            )
        return {
            "output": output, "pose": pose, "center_u": center_u,
            "depth_m": depth_m, "anchor": anchor,
            "reference_world_quaternion": reference_world_quaternion,
        }
    except Exception as exc:
        print(f"[RESTART STATE] Failed to restore state: {exc}", flush=True)
        print("[RESTART STATE] Safely switching to the full pipeline.", flush=True)
        return None



class ConstantVelocityKalman3D:
    """Six-state constant-velocity Kalman filter in the world frame."""

    def __init__(self):
        self.x = None  # [X, Y, Z, VX, VY, VZ]^T
        self.P = None
        self.last_timestamp = None
        self.measurement_variance = KALMAN_POSITION_MEASUREMENT_STD_M ** 2
        self.acceleration_variance = KALMAN_ACCELERATION_STD_MPS2 ** 2

    @property
    def initialized(self):
        return self.x is not None

    def predict_to(self, timestamp):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            return
        if not self.initialized:
            self.last_timestamp = timestamp
            return
        if self.last_timestamp is None:
            self.last_timestamp = timestamp
            return
        dt = timestamp - self.last_timestamp
        if dt <= 0.0:
            return
        # Avoid an unstable one-step prediction after a long capture/inference gap.
        # Substeps preserve the constant-velocity model while limiting Q growth.
        remaining = dt
        while remaining > 1e-9:
            step = min(remaining, 0.25)
            F = np.eye(6, dtype=np.float64)
            F[0, 3] = step
            F[1, 4] = step
            F[2, 5] = step
            q = self.acceleration_variance
            Q = np.zeros((6, 6), dtype=np.float64)
            block = q * np.array([
                [step ** 4 / 4.0, step ** 3 / 2.0],
                [step ** 3 / 2.0, step ** 2],
            ], dtype=np.float64)
            for pos_i, vel_i in ((0, 3), (1, 4), (2, 5)):
                Q[pos_i, pos_i] = block[0, 0]
                Q[pos_i, vel_i] = block[0, 1]
                Q[vel_i, pos_i] = block[1, 0]
                Q[vel_i, vel_i] = block[1, 1]
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            remaining -= step
        self.last_timestamp = timestamp

    def update(self, position_xyz, timestamp):
        z = np.asarray(position_xyz, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(z)):
            return False
        self.predict_to(timestamp)
        if not self.initialized:
            self.x = np.zeros((6, 1), dtype=np.float64)
            self.x[:3, 0] = z
            self.P = np.diag([
                self.measurement_variance,
                self.measurement_variance,
                self.measurement_variance,
                KALMAN_INITIAL_VELOCITY_STD_MPS ** 2,
                KALMAN_INITIAL_VELOCITY_STD_MPS ** 2,
                KALMAN_INITIAL_VELOCITY_STD_MPS ** 2,
            ]).astype(np.float64)
            self.last_timestamp = float(timestamp)
            return True
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.eye(3, dtype=np.float64) * self.measurement_variance
        innovation = z.reshape(3, 1) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I = np.eye(6, dtype=np.float64)
        # Joseph form keeps covariance symmetric/positive under finite precision.
        A = I - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        return True

    def reinitialize_position_keep_velocity(self, position_xyz, timestamp):
        """Hard reset position after LK failure/SIFT reacquisition; retain velocity."""
        z = np.asarray(position_xyz, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(z)):
            return False
        if self.initialized:
            velocity = self.x[3:6, 0].copy()
            velocity_covariance = np.diag(self.P[3:6, 3:6]).copy()
        else:
            velocity = np.zeros(3, dtype=np.float64)
            velocity_covariance = np.full(
                3, KALMAN_INITIAL_VELOCITY_STD_MPS ** 2, dtype=np.float64
            )
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.x[:3, 0] = z
        self.x[3:6, 0] = velocity
        self.P = np.diag([
            self.measurement_variance,
            self.measurement_variance,
            self.measurement_variance,
            max(float(velocity_covariance[0]), 1e-8),
            max(float(velocity_covariance[1]), 1e-8),
            max(float(velocity_covariance[2]), 1e-8),
        ]).astype(np.float64)
        self.last_timestamp = float(timestamp)
        return True

    def position(self):
        return None if not self.initialized else self.x[:3, 0].copy()

    def velocity(self):
        return np.zeros(3, dtype=np.float64) if not self.initialized else self.x[3:6, 0].copy()


def quaternion_normalize_xyzw(quaternion):
    q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid quaternion.")
    return q / norm


def quaternion_multiply_xyzw(q_a, q_b):
    ax, ay, az, aw = quaternion_normalize_xyzw(q_a)
    bx, by, bz, bw = quaternion_normalize_xyzw(q_b)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def quaternion_conjugate_xyzw(quaternion):
    q = quaternion_normalize_xyzw(quaternion)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def rotation_vector_to_quaternion_xyzw(rotation_vector):
    vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return quaternion_normalize_xyzw([
            0.5 * vector[0], 0.5 * vector[1], 0.5 * vector[2], 1.0
        ])
    half_angle = 0.5 * angle
    scale = np.sin(half_angle) / angle
    return np.array([
        vector[0] * scale,
        vector[1] * scale,
        vector[2] * scale,
        np.cos(half_angle),
    ], dtype=np.float64)


def quaternion_to_rotation_vector_xyzw(quaternion):
    q = quaternion_normalize_xyzw(quaternion)
    if q[3] < 0.0:
        q = -q
    vector_norm = float(np.linalg.norm(q[:3]))
    if vector_norm < 1e-12:
        return 2.0 * q[:3]
    angle = 2.0 * np.arctan2(vector_norm, np.clip(q[3], -1.0, 1.0))
    return q[:3] * (angle / vector_norm)

def quaternion_to_rotation_matrix_xyzw(quaternion):
    qx, qy, qz, qw = quaternion_normalize_xyzw(quaternion)
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def hook_axis_correction_from_world_z_negative(
    reference_world_quaternion,
    current_world_quaternion,
):
    """Return the corrective angle about the fixed world -Z hook axis.

    The relative world rotation is q_current * conjugate(q_reference).
    Its shortest rotation vector is projected onto world -Z. The correction
    has the opposite sign because it rotates the current pose back toward
    the calibrated reference. The residual is the rotation-vector component
    not explained by rotation about the hook axis.
    """
    if reference_world_quaternion is None:
        return None, None

    q_relative_world = quaternion_multiply_xyzw(
        current_world_quaternion,
        quaternion_conjugate_xyzw(reference_world_quaternion),
    )
    rotation_vector_world = quaternion_to_rotation_vector_xyzw(
        q_relative_world
    )
    hook_axis_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    current_angle_about_hook_deg = float(
        np.degrees(np.dot(rotation_vector_world, hook_axis_world))
    )
    correction_deg = -current_angle_about_hook_deg
    off_axis_vector = (
        rotation_vector_world
        - np.dot(rotation_vector_world, hook_axis_world) * hook_axis_world
    )
    off_axis_deg = float(np.degrees(np.linalg.norm(off_axis_vector)))
    return correction_deg, off_axis_deg

def rotation_matrix_to_quaternion_xyzw(rotation_matrix):
    """Convert a valid 3x3 rotation matrix to a normalized XYZW quaternion."""
    matrix = np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Rotation matrix contains non-finite values")

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = [
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ]
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
        quaternion = [
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
        ]
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
        quaternion = [
            (matrix[0, 1] + matrix[1, 0]) / scale,
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
        ]
    else:
        scale = np.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
        quaternion = [
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            0.25 * scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ]
    return quaternion_normalize_xyzw(quaternion)


def relative_euler_xyz_from_reference(reference_world_quaternion, current_world_quaternion):
    """Return current world orientation relative to the calibrated reference."""
    reference_rotation_world = quaternion_to_rotation_matrix_xyzw(
        reference_world_quaternion
    )
    current_rotation_world = quaternion_to_rotation_matrix_xyzw(
        current_world_quaternion
    )
    relative_rotation = reference_rotation_world.T @ current_rotation_world

    sin_pitch = np.clip(-relative_rotation[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    if abs(np.cos(pitch)) > 1e-8:
        roll = np.arctan2(relative_rotation[2, 1], relative_rotation[2, 2])
        yaw = np.arctan2(relative_rotation[1, 0], relative_rotation[0, 0])
    else:
        roll = np.arctan2(-relative_rotation[1, 2], relative_rotation[1, 1])
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def relative_euler_xyz_from_initial_pose(initial_camera_pose, current_world_quaternion):
    """Return current orientation relative to the immutable initial pose in world coordinates."""
    if initial_camera_pose is None:
        return np.zeros(3, dtype=np.float64)

    T_CW = np.asarray(load_calibration(), dtype=np.float64)
    initial_rotation_world = T_CW[:3, :3].T @ np.asarray(
        initial_camera_pose[:3, :3], dtype=np.float64
    )
    current_rotation_world = quaternion_to_rotation_matrix_xyzw(
        current_world_quaternion
    )
    relative_rotation = initial_rotation_world.T @ current_rotation_world

    sin_pitch = np.clip(-relative_rotation[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    if abs(np.cos(pitch)) > 1e-8:
        roll = np.arctan2(relative_rotation[2, 1], relative_rotation[2, 2])
        yaw = np.arctan2(relative_rotation[1, 0], relative_rotation[0, 0])
    else:
        roll = np.arctan2(-relative_rotation[1, 2], relative_rotation[1, 1])
        yaw = 0.0

    return np.degrees([roll, pitch, yaw])


class QuaternionAngularVelocityKalman:
    """Error-state Kalman filter for world-frame orientation and angular velocity."""

    def __init__(self):
        self.q = None
        self.omega = np.zeros(3, dtype=np.float64)
        self.P = None
        self.last_timestamp = None
        self.orientation_variance = np.deg2rad(
            KALMAN_ORIENTATION_MEASUREMENT_STD_DEG
        ) ** 2
        self.angular_acceleration_variance = np.deg2rad(
            KALMAN_ANGULAR_ACCELERATION_STD_DEGPS2
        ) ** 2
        self.initial_angular_velocity_variance = np.deg2rad(
            KALMAN_INITIAL_ANGULAR_VELOCITY_STD_DEGPS
        ) ** 2

    @property
    def initialized(self):
        return self.q is not None

    def predict_to(self, timestamp):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            return
        if self.last_timestamp is None:
            self.last_timestamp = timestamp
            return
        dt = timestamp - self.last_timestamp
        if dt <= 0.0:
            return

        remaining = dt
        while remaining > 1e-9:
            step = min(remaining, 0.25)
            if self.initialized:
                delta_q = rotation_vector_to_quaternion_xyzw(
                    self.omega * step
                )
                # Angular velocity is expressed in the world frame.
                self.q = quaternion_normalize_xyzw(
                    quaternion_multiply_xyzw(delta_q, self.q)
                )

                F = np.eye(6, dtype=np.float64)
                F[0:3, 3:6] = np.eye(3, dtype=np.float64) * step
                q = self.angular_acceleration_variance
                block = q * np.array([
                    [step ** 4 / 4.0, step ** 3 / 2.0],
                    [step ** 3 / 2.0, step ** 2],
                ], dtype=np.float64)
                Q = np.zeros((6, 6), dtype=np.float64)
                Q[0:3, 0:3] = np.eye(3) * block[0, 0]
                Q[0:3, 3:6] = np.eye(3) * block[0, 1]
                Q[3:6, 0:3] = np.eye(3) * block[1, 0]
                Q[3:6, 3:6] = np.eye(3) * block[1, 1]
                self.P = F @ self.P @ F.T + Q
            remaining -= step
        self.last_timestamp = timestamp

    def update(self, measured_quaternion, timestamp):
        try:
            measured_q = quaternion_normalize_xyzw(measured_quaternion)
        except (TypeError, ValueError):
            return False
        if not np.all(np.isfinite(measured_q)):
            return False

        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            return False
        self.predict_to(timestamp)

        if not self.initialized:
            self.q = measured_q
            self.omega = np.zeros(3, dtype=np.float64)
            self.P = np.diag([
                self.orientation_variance,
                self.orientation_variance,
                self.orientation_variance,
                self.initial_angular_velocity_variance,
                self.initial_angular_velocity_variance,
                self.initial_angular_velocity_variance,
            ]).astype(np.float64)
            self.last_timestamp = timestamp
            return True

        if float(np.dot(measured_q, self.q)) < 0.0:
            measured_q = -measured_q

        # Left-multiplication gives the world-frame orientation innovation.
        innovation_q = quaternion_multiply_xyzw(
            measured_q,
            quaternion_conjugate_xyzw(self.q),
        )
        innovation = quaternion_to_rotation_vector_xyzw(innovation_q).reshape(3, 1)

        H = np.zeros((3, 6), dtype=np.float64)
        H[:, 0:3] = np.eye(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64) * self.orientation_variance
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        correction = K @ innovation

        delta_q = rotation_vector_to_quaternion_xyzw(correction[0:3, 0])
        self.q = quaternion_normalize_xyzw(
            quaternion_multiply_xyzw(delta_q, self.q)
        )
        self.omega = self.omega + correction[3:6, 0]

        I = np.eye(6, dtype=np.float64)
        A = I - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def orientation(self):
        return None if not self.initialized else self.q.copy()

    def angular_velocity(self):
        return self.omega.copy()


# ================================================================
# TEMPORAL POSE SELECTION STATE
# ================================================================

previous_pose_matrix = None

previous_data_TCO = None

# Immutable first accepted pose and its SIFT image/depth reference.
initial_pose_matrix = None
initial_data_TCO = None
initial_selection_center_u = None
initial_selection_depth_m = None
initial_K = None
initial_anchor_for_checkpoint = None
initial_checkpoint_saved = False
initial_pose_rpy_published = False

# Calibrate the world-frame orientation reference from 30 accepted filtered poses.
INITIAL_ORIENTATION_CALIBRATION_SAMPLES = 30
initial_orientation_quaternion = None
initial_orientation_samples = []
converged_initial_orientation_quaternion = None
calibrated_checkpoint_saved = False

# Restored at startup and consumed by megapose_worker().
restart_accepted_center_u = None
restart_accepted_depth_m = None
restart_accepted_K = None

selected_pre_icp_pose = None


class PoseOutlierError(Exception):

    """Raised when no candidate is temporally consistent."""


def select_temporally_consistent_pose(
    scored
):
    """
    Select one pose using score and temporal rotation continuity.
    """

    global previous_pose_matrix

    global selected_pre_icp_pose

    candidate_poses = (
        scored.poses.detach().cpu().numpy()
    )

    scores = scored.infos[
        "pose_logit"
    ].to_numpy(
        dtype=float
    )

    if len(candidate_poses) == 0:

        return scored

    best_index = int(
        np.argmax(scores)
    )

    selected_index = best_index

    # First accepted pose uses the highest score.
    if previous_pose_matrix is not None:

        best_score = scores[best_index]

        eligible_indices = np.flatnonzero(
            scores >= best_score - POSE_SCORE_MARGIN
        )

        previous_rotation = (
            previous_pose_matrix[:3, :3]
        )

        candidate_distances = {}

        for index in eligible_indices:

            candidate_rotation = (
                candidate_poses[index, :3, :3]
            )

            angle_deg = rotation_difference_deg(
                previous_rotation,
                candidate_rotation
            )

            candidate_distances[
                int(index)
            ] = angle_deg

        if not candidate_distances:

            raise PoseOutlierError(
                "No eligible pose candidates."
            )

        closest_index = min(
            candidate_distances,
            key=candidate_distances.get
        )

        closest_angle = candidate_distances[
            closest_index
        ]

        if closest_angle > MAX_TEMPORAL_ROTATION_DEG:

            raise PoseOutlierError(

                f"Closest candidate is "
                f"{closest_angle:.2f} degrees "
                f"from the previous pose "
                f"(limit={MAX_TEMPORAL_ROTATION_DEG:.2f})."

            )

        selected_index = closest_index

    selected_pre_icp_pose = (
        candidate_poses[selected_index].copy()
    )

    return scored[[selected_index]]



# ================================================================
# VISUALIZATION
# ================================================================

def draw_clean_tracking_overlay(
    rgb,
    bbox_xywh,
    status,
    pose_display=None,
    box_color=(0, 255, 0),
    text_color=(255, 255, 255),
    abnormal_pose_display=None,
):
    """
    Single camera view:
      - tracking status
      - bounding box
      - latest accepted pose at bottom-left
      - persistent abnormal pose at upper-right
    Colors use OpenCV BGR ordering.
    """
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]

    status_colors = {
        "TRACKING": (0, 255, 0),
        "INITIALIZED": (0, 255, 0),
        "LOST": (0, 0, 255),
        "PAUSED": (0, 255, 255),
    }
    status_color = status_colors.get(status, (255, 255, 255))

    if bbox_xywh is not None and status != "LOST":
        bx, by, bw, bh = [int(round(v)) for v in bbox_xywh]

        if bw > 0 and bh > 0:
            cv2.rectangle(
                image,
                (bx, by),
                (bx + bw, by + bh),
                box_color,
                2,
            )

    cv2.putText(
        image,
        str(status),
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        status_color,
        2,
        cv2.LINE_AA,
    )

    # Last accepted valid pose: bottom-left, white.
    if pose_display is not None:
        xyz_text = (
            f"XYZ: "
            f"{pose_display['x']:+.3f}, "
            f"{pose_display['y']:+.3f}, "
            f"{pose_display['z']:+.3f} m"
        )

        rpy_text = (
            f"RPY: "
            f"{pose_display['roll']:+.2f}, "
            f"{pose_display['pitch']:+.2f}, "
            f"{pose_display['yaw']:+.2f} deg"
        )
        if pose_display.get("orientation_ready", True):
            delta_rpy_text = (
                f"dRPY from calibrated initial: "
                f"{pose_display['delta_roll']:+.2f}, "
                f"{pose_display['delta_pitch']:+.2f}, "
                f"{pose_display['delta_yaw']:+.2f} deg"
            )
        else:
            delta_rpy_text = (
                "Initial orientation calibration: "
                f"{pose_display.get('calibration_count', 0)}/"
                f"{INITIAL_ORIENTATION_CALIBRATION_SAMPLES}"
            )

        if pose_display.get("orientation_ready", True):
            correction_value = pose_display.get("hook_correction_deg")
            off_axis_value = pose_display.get("off_axis_rotation_deg")
            hook_text = (
                f"Hook-axis correction (world Z-): {correction_value:+.2f} deg"
                if correction_value is not None
                else "Hook-axis correction: unavailable"
            )
            off_axis_text = (
                f"Off-axis rotation residual: {off_axis_value:.2f} deg"
                if off_axis_value is not None
                else "Off-axis rotation residual: unavailable"
            )
        else:
            hook_text = (
                "Hook-axis correction: calibrating "
                f"{pose_display.get('calibration_count', 0)}/"
                f"{INITIAL_ORIENTATION_CALIBRATION_SAMPLES}"
            )
            off_axis_text = "Off-axis rotation residual: calibrating"

        object_id_text = f"Object ID: {pose_display.get('object_id', 1)}"
        for text, y in (
            (object_id_text, height - 168),
            (off_axis_text, height - 138),
            (hook_text, height - 108),
            (xyz_text, height - 78),
            (rpy_text, height - 48),
            (delta_rpy_text, height - 18),
        ):
            # cv2.putText(
            #     image, text, (15, y),
            #     cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            #     (0, 0, 0), 3, cv2.LINE_AA,
            # )
            cv2.putText(
                image, text, (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                text_color, 1, cv2.LINE_AA,
            )

    # Last abnormal pose: top-right, red.
    if abnormal_pose_display is not None:
        if abnormal_pose_display.get("orientation_ready", False):
            abnormal_delta_text = (
                f"dRPY from calibrated initial: "
                f"{abnormal_pose_display['delta_roll']:+.2f}, "
                f"{abnormal_pose_display['delta_pitch']:+.2f}, "
                f"{abnormal_pose_display['delta_yaw']:+.2f} deg"
            )
        else:
            abnormal_delta_text = (
                "Initial orientation calibration: "
                f"{abnormal_pose_display.get('calibration_count', 0)}/"
                f"{INITIAL_ORIENTATION_CALIBRATION_SAMPLES}"
            )
        abnormal_lines = [
            "ABNORMAL POSE (>= 12 deg)",
            (
                f"XYZ: "
                f"{abnormal_pose_display['x']:+.3f}, "
                f"{abnormal_pose_display['y']:+.3f}, "
                f"{abnormal_pose_display['z']:+.3f} m"
            ),
            (
                f"RPY: "
                f"{abnormal_pose_display['roll']:+.2f}, "
                f"{abnormal_pose_display['pitch']:+.2f}, "
                f"{abnormal_pose_display['yaw']:+.2f} deg"
            ),
			(
                "Hook correction (world Z-): "
                f"{abnormal_pose_display['hook_correction_deg']:+.2f} deg"
                if abnormal_pose_display.get("hook_correction_deg") is not None
                else "Hook correction: reference not calibrated"
            ),
            (
                "Off-axis rotation residual: "
                f"{abnormal_pose_display['off_axis_rotation_deg']:.2f} deg"
                if abnormal_pose_display.get("off_axis_rotation_deg") is not None
                else "Off-axis rotation residual: unavailable"
            ),
            abnormal_delta_text,
        ]

        for index, text in enumerate(abnormal_lines):
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.48
            thickness = 1
            (text_width, text_height), _ = cv2.getTextSize(
                text, font, scale, thickness
            )

            x = max(10, width - text_width - 15)
            y = 65 + index * 29

            # cv2.putText(
            #     image, text, (x, y),
            #     font, scale, (0, 0, 0), 3, cv2.LINE_AA,
            # )
            cv2.putText(
                image, text, (x, y),
                font, scale, (0, 0, 255), thickness, cv2.LINE_AA,
            )

    return image


def create_overlay(
    rgb,
    bbox,
    x,
    y,
    z,
    inference_time,
    detection,
    sequence
):
    """
    Create an annotated image using the current RGB frame.
    """

    overlay = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    x1, y1, x2, y2 = bbox

    cv2.rectangle(

        overlay,

        (x1, y1),

        (x2, y2),

        (0, 255, 0),

        2

    )

    cv2.putText(

        overlay,

        LABEL,

        (x1, max(20, y1 - 10)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (0, 255, 0),

        2

    )

    cv2.putText(

        overlay,

        f"X:{x:.3f} Y:{y:.3f} Z:{z:.3f} m",

        (10, 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )

    cv2.putText(

        overlay,

        f"Inference: {inference_time:.3f}s",

        (10, 50),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )

    cv2.putText(

        overlay,

        f"Frame: {sequence}",

        (10, 75),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )

    cv2.putText(

        overlay,

        f"ROI Depth: {detection['median_depth']:.3f} m",

        (10, 100),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )

    cv2.putText(

        overlay,

        f"Depth Valid: {detection['valid_depth_ratio']:.2f}",

        (10, 125),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )

    return overlay


# ================================================================
# CSV OUTPUT
# ================================================================

def append_filtered_motion_csv(
    sequence,
    timestamp,
    raw_position,
    raw_quaternion,
    filtered_position,
    filtered_velocity,
    filtered_quaternion,
    filtered_angular_velocity,
    tracking_source,
    filter_action,
):
    FILTERED_MOTION_CSV.parent.mkdir(parents=True, exist_ok=True)
    needs_header = (
        not FILTERED_MOTION_CSV.exists()
        or FILTERED_MOTION_CSV.stat().st_size == 0
    )
    raw_p = np.asarray(raw_position, dtype=np.float64).reshape(3)
    raw_q = quaternion_normalize_xyzw(raw_quaternion)
    filtered_p = np.asarray(filtered_position, dtype=np.float64).reshape(3)
    filtered_v = np.asarray(filtered_velocity, dtype=np.float64).reshape(3)
    filtered_q = quaternion_normalize_xyzw(filtered_quaternion)
    filtered_w = np.asarray(filtered_angular_velocity, dtype=np.float64).reshape(3)
    filtered_rpy = quaternion_to_euler_xyz(*filtered_q)
    with open(FILTERED_MOTION_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if needs_header:
            writer.writerow([
                "frame_sequence", "monotonic_timestamp",
                "raw_x_world_m", "raw_y_world_m", "raw_z_world_m",
                "raw_qx", "raw_qy", "raw_qz", "raw_qw",
                "filtered_x_world_m", "filtered_y_world_m", "filtered_z_world_m",
                "filtered_vx_world_mps", "filtered_vy_world_mps", "filtered_vz_world_mps",
                "filtered_qx", "filtered_qy", "filtered_qz", "filtered_qw",
                "filtered_roll_deg", "filtered_pitch_deg", "filtered_yaw_deg",
                "filtered_wx_world_radps", "filtered_wy_world_radps", "filtered_wz_world_radps",
                "tracking_source", "filter_action",
            ])
        writer.writerow([
            int(sequence), f"{float(timestamp):.9f}",
            *[f"{value:.9f}" for value in raw_p],
            *[f"{value:.9f}" for value in raw_q],
            *[f"{value:.9f}" for value in filtered_p],
            *[f"{value:.9f}" for value in filtered_v],
            *[f"{value:.9f}" for value in filtered_q],
            *[f"{value:.6f}" for value in filtered_rpy],
            *[f"{value:.9f}" for value in filtered_w],
            str(tracking_source), str(filter_action),
        ])


def save_filtered_motion_json(
    sequence,
    timestamp,
    position_xyz,
    velocity_xyz,
    quaternion_xyzw,
    angular_velocity_radps,
	object_id=1,
    relative_rpy=None,
    orientation_ready=False,
    hook_correction_deg=None,
):
    position = np.asarray(position_xyz, dtype=np.float64).reshape(3)
    velocity = np.asarray(velocity_xyz, dtype=np.float64).reshape(3)
    quaternion = quaternion_normalize_xyzw(quaternion_xyzw)
    angular_velocity = np.asarray(
        angular_velocity_radps, dtype=np.float64
    ).reshape(3)
    roll, pitch, yaw = quaternion_to_euler_xyz(*quaternion)
    record = {
        "object_id": int(object_id),
        "frame_sequence": int(sequence),
        "monotonic_timestamp": float(timestamp),
        "coordinate_frame": "world",
        "position_m": [float(v) for v in position],
        "linear_velocity_mps": [float(v) for v in velocity],
        "orientation_quaternion_xyzw": [float(v) for v in quaternion],
        "orientation_euler_xyz_deg": [
            float(roll), float(pitch), float(yaw)
        ],
        "angular_velocity_radps": [float(v) for v in angular_velocity],
    }
    FILTERED_MOTION_JSON.parent.mkdir(parents=True, exist_ok=True)
    temp_path = FILTERED_MOTION_JSON.with_suffix(".tmp")
    with open(temp_path, "w") as f:
        json.dump(record, f, indent=4)
    os.replace(temp_path, FILTERED_MOTION_JSON)

    if CONTROL_STATION_ENABLED:
        bridge_record = {
            "object_id": int(object_id),
            "x": float(position[0]), "y": float(position[1]), "z": float(position[2]),
            "roll": float(roll), "pitch": float(pitch), "yaw": float(yaw),
            "sequence": int(sequence),
            "timestamp": float(time.time()),
            "monotonic_timestamp": float(timestamp),
            "quaternion": [float(v) for v in quaternion],
            "velocity": [float(v) for v in velocity],
            "velocity_valid": bool(np.all(np.isfinite(velocity))),
            "hook_correction_deg": (
                float(hook_correction_deg)
                if orientation_ready and hook_correction_deg is not None else None
            ),
            "delta_roll": (
                float(relative_rpy[0]) if orientation_ready else None
            ),
            "delta_pitch": (
                float(relative_rpy[1]) if orientation_ready else None
            ),
            "delta_yaw": (
                float(relative_rpy[2]) if orientation_ready else None
            ),
            "orientation_ready": bool(orientation_ready),
        }
        bridge_temp = CONTROL_STATION_POSE_PATH.with_suffix(".tmp")
        with open(bridge_temp, "w", encoding="utf-8") as stream:
            json.dump(bridge_record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(bridge_temp, CONTROL_STATION_POSE_PATH)



# ================================================================
# INTEGRATED THREAD STATE
# ================================================================

tracking_lock = threading.Lock()
latest_tracking = None
pose_overlay_lock = threading.Lock()
latest_pose_overlay = None
latest_sift_overlay = None

# Latest accepted MegaPose result.
latest_pose_display = None

# Display data for the latest abnormal MegaPose pose.
latest_abnormal_pose_display = None

# Blue frame to display once after successful inference.
pose_success_overlay = None
pose_success_pending = False

# SIFT display refresh counter.
tracking_display_version = 0

control_queue = queue.Queue()


def build_roi_record(
    frame, bbox, polygon, status, tracking_info, depth_info,
    selection_id, selection_bbox, motion_info=None
):
    x, y, w, h = bbox
    sx, sy, sw, sh = selection_bbox
    return {
        "selection_id": int(selection_id),
        "selection_bbox": {
            "x": int(sx),
            "y": int(sy),
            "width": int(sw),
            "height": int(sh),
        },
        "timestamp": float(frame["timestamp"]),
        "sequence": int(frame["sequence"]),
        "camera_frame_number": int(frame["camera_frame_number"]),
        "status": status,
        "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
        "polygon": np.asarray(polygon, dtype=float).tolist() if polygon is not None else None,
        "tracking": tracking_info,
        "motion": motion_info or {"valid": False, "source": "NONE"},
        "depth": depth_info,
        "camera": {
            "model": "Intel RealSense D435",
            "width": int(frame["rgb"].shape[1]),
            "height": int(frame["rgb"].shape[0]),
            "K": frame["K"].tolist(),
            "sensor_depth_scale": float(frame["sensor_depth_scale"]),
            "depth_unit": "millimeter",
        },
    }


def gray_from_rgb_frame(frame):
    """Convert one RGB frame to grayscale for LK/SIFT tracking."""
    return cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2GRAY)


def detect_lk_points(gray, bbox, sift, existing_points=None):
    """Use SIFT keypoint detection to initialize/replenish LK points in ROI."""
    image_height, image_width = gray.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    x1 = max(0, min(x, image_width - 1))
    y1 = max(0, min(y, image_height - 1))
    x2 = max(x1 + 1, min(x + w, image_width))
    y2 = max(y1 + 1, min(y + h, image_height))

    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    keypoints, _ = sift.detectAndCompute(gray, mask)
    keypoints = sorted(keypoints, key=lambda kp: kp.response, reverse=True)

    selected = []
    if existing_points is not None:
        existing = np.asarray(existing_points, dtype=np.float32).reshape(-1, 2)
        for point in existing:
            if (x1 <= point[0] < x2) and (y1 <= point[1] < y2):
                selected.append(point.copy())

    for kp in keypoints:
        point = np.asarray(kp.pt, dtype=np.float32)
        if selected:
            distances = np.linalg.norm(np.asarray(selected) - point[None, :], axis=1)
            if float(np.min(distances)) < LK_REPLENISH_MIN_DISTANCE:
                continue
        selected.append(point)
        if len(selected) >= TARGET_LK_POINTS:
            break

    if not selected:
        return None
    return np.asarray(selected[:TARGET_LK_POINTS], dtype=np.float32).reshape(-1, 1, 2)


def replenish_lk_points(gray, bbox, sift, existing_points):
    """Run SIFT detection only when the active LK set becomes sparse."""
    if existing_points is not None and len(existing_points) >= REPLENISH_BELOW:
        return np.asarray(existing_points, dtype=np.float32).reshape(-1, 1, 2)
    return detect_lk_points(gray, bbox, sift, existing_points)


def track_lk_step(previous_gray, current_gray, previous_points):
    """Track points with pyramidal LK, FB validation and robust RANSAC filtering."""
    if previous_points is None or len(previous_points) < MIN_LK_POINTS:
        return None, {"reason": "INSUFFICIENT_LK_POINTS"}

    p0 = np.asarray(previous_points, dtype=np.float32).reshape(-1, 1, 2)
    p1, status_forward, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, p0, None,
        winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA,
    )
    if p1 is None or status_forward is None:
        return None, {"reason": "LK_FORWARD_FAILED"}

    p0_back, status_backward, _ = cv2.calcOpticalFlowPyrLK(
        current_gray, previous_gray, p1, None,
        winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA,
    )
    if p0_back is None or status_backward is None:
        return None, {"reason": "LK_BACKWARD_FAILED"}

    old = p0.reshape(-1, 2)
    new = p1.reshape(-1, 2)
    back = p0_back.reshape(-1, 2)
    fb_error = np.linalg.norm(old - back, axis=1)
    valid = (
        status_forward.reshape(-1).astype(bool)
        & status_backward.reshape(-1).astype(bool)
        & np.isfinite(new).all(axis=1)
        & (fb_error <= FB_MAX_ERROR)
    )
    old_valid = old[valid]
    new_valid = new[valid]
    fb_valid = fb_error[valid]
    if len(old_valid) < MIN_RANSAC_POINTS:
        return None, {
            "reason": "INSUFFICIENT_FB_POINTS",
            "lk_points": int(len(old_valid)),
        }

    # Estimate an affine model robustly, then enforce the expected translation-only motion.
    affine, ransac_mask = cv2.estimateAffinePartial2D(
        old_valid,
        new_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=LK_RANSAC_REPROJECTION,
        maxIters=RANSAC_MAX_ITERS,
        confidence=RANSAC_CONFIDENCE,
        refineIters=10,
    )
    if affine is None or ransac_mask is None:
        return None, {"reason": "LK_RANSAC_FAILED", "lk_points": int(len(old_valid))}

    a, b = float(affine[0, 0]), float(affine[0, 1])
    scale = float(np.sqrt(a * a + b * b))
    rotation_deg = float(np.degrees(np.arctan2(b, a)))
    if abs(rotation_deg) > LK_MAX_ROTATION_DEG or not (LK_MIN_SCALE <= scale <= LK_MAX_SCALE):
        return None, {
            "reason": "NON_TRANSLATIONAL_LK_MOTION",
            "rotation_deg": rotation_deg,
            "scale": scale,
        }

    inliers = ransac_mask.reshape(-1).astype(bool)
    displacement = new_valid - old_valid
    if int(np.count_nonzero(inliers)) < MIN_RANSAC_POINTS:
        return None, {
            "reason": "INSUFFICIENT_RANSAC_INLIERS",
            "lk_inliers": int(np.count_nonzero(inliers)),
        }

    dx = float(np.median(displacement[inliers, 0]))
    dy = float(np.median(displacement[inliers, 1]))
    residual = np.linalg.norm(displacement - np.array([dx, dy]), axis=1)
    final_inliers = inliers & (residual <= LK_RANSAC_REPROJECTION)
    if int(np.count_nonzero(final_inliers)) < MIN_RANSAC_POINTS:
        return None, {
            "reason": "TRANSLATION_INLIERS_TOO_FEW",
            "lk_inliers": int(np.count_nonzero(final_inliers)),
        }

    dx = float(np.median(displacement[final_inliers, 0]))
    dy = float(np.median(displacement[final_inliers, 1]))
    if abs(dx) > MAX_HORIZONTAL_STEP:
        return None, {"reason": "LK_HORIZONTAL_STEP_TOO_LARGE", "step_dx_px": dx}
    if abs(dy) > MAX_VERTICAL_SHIFT:
        return None, {"reason": "LK_VERTICAL_SHIFT_TOO_LARGE", "step_dy_px": dy}

    tracked_points = new_valid[final_inliers].astype(np.float32).reshape(-1, 1, 2)
    info = {
        "reason": "OK",
        "good_matches": int(len(old_valid)),
        "inliers": int(len(tracked_points)),
        "inlier_ratio": float(len(tracked_points) / max(len(old_valid), 1)),
        "lk_points": int(len(old_valid)),
        "lk_inliers": int(len(tracked_points)),
        "fb_median_error": float(np.median(fb_valid[final_inliers])),
        "median_reprojection_error": float(np.median(residual[final_inliers])),
        "step_dx_px": dx,
        "step_dy_px": dy,
        "affine_rotation_deg": rotation_deg,
        "affine_scale": scale,
    }
    return {"points": tracked_points, "dx": dx, "dy": dy}, info


def translate_bbox_and_polygon(bbox, polygon, dx, dy, image_width, image_height):
    """Translate the last accepted ROI without introducing rotation/scale."""
    if polygon is None:
        polygon = bbox_corners_from_size(bbox).reshape(-1, 2)
    else:
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    translated_polygon = polygon + np.array([dx, dy], dtype=np.float32)
    if not np.all(np.isfinite(translated_polygon)):
        return None, None
    contour = np.round(translated_polygon).astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        return None, None
    area = polygon_area(translated_polygon)
    if area < MIN_POLYGON_AREA:
        return None, None
    new_bbox = polygon_to_bbox(translated_polygon, image_width, image_height)
    _, _, w, h = new_bbox
    if w < MIN_BBOX_WIDTH or h < MIN_BBOX_HEIGHT:
        return None, None
    return new_bbox, translated_polygon


def sift_reacquire(frame, anchor, sift):
    """Fallback/reacquisition using the fixed original SIFT anchor."""
    result = track_sift(frame, anchor, sift)
    if not result["accepted"]:
        return None, result["info"]

    bbox = result["bbox"]
    anchor_x, anchor_y, anchor_w, anchor_h = anchor["bbox"]
    current_x, current_y, current_w, current_h = bbox
    anchor_center = np.array(
        [anchor_x + anchor_w / 2.0, anchor_y + anchor_h / 2.0],
        dtype=np.float32,
    )
    current_center = np.array(
        [current_x + current_w / 2.0, current_y + current_h / 2.0],
        dtype=np.float32,
    )
    displacement = current_center - anchor_center
    info = dict(result["info"])
    info.update({
        "mode": "SIFT_RECOVERY",
        "step_dx_px": float(displacement[0]),
        "step_dy_px": float(displacement[1]),
    })
    return {
        "bbox": bbox,
        "polygon": result["polygon"],
        "dx_from_anchor": float(displacement[0]),
        "dy_from_anchor": float(displacement[1]),
        "info": info,
    }, info


def sift_worker(sift, initial_anchor):
    """Hybrid tracker: LK for normal frame-to-frame flow, SIFT for recovery."""
    global latest_tracking, latest_sift_overlay
    global latest_pose_display, latest_abnormal_pose_display
    global tracking_display_version

    anchor = initial_anchor
    bbox = anchor["bbox"]
    selection_id = 1
    selection_bbox = tuple(anchor["bbox"])
    polygon = bbox_corners_from_size(bbox).reshape(-1, 2)
    previous_gray = anchor["gray"].copy()
    lk_points = detect_lk_points(previous_gray, bbox, sift, anchor.get("points"))
    if lk_points is None or len(lk_points) < MIN_LK_POINTS:
        raise RuntimeError("Not enough SIFT features to initialize LK tracking.")

    cumulative_dx = 0.0
    cumulative_dy = 0.0
    force_sift_recovery = False
    status = "INITIALIZED"
    tracking_info = {
        "reason": "ANCHOR_INITIALIZED",
        "mode": "SIFT_INIT_LK",
        "good_matches": 0,
        "inliers": 0,
        "inlier_ratio": 0.0,
        "lk_points": int(len(lk_points)),
    }
    motion_info = {
        "valid": False,
        "source": "INITIALIZED",
        "step_dx_px": 0.0,
        "step_dy_px": 0.0,
        "anchor_dx_px": 0.0,
        "anchor_dy_px": 0.0,
    }

    paused = False
    process_interval = 1.0 / PROCESS_HZ
    last_process_time = 0.0
    last_processed_sequence = -1
    fps_history = deque(maxlen=20)
    last_fps_time = time.monotonic()
    process_fps = 0.0

    while not stop_event.is_set():
        if replay_eof.is_set() and last_processed_sequence >= replay_final_sequence:
            sift_finished.set()
            break

        loop_start = time.monotonic()
        reset_requested = False
        reset_anchor = None
        reset_frame = None
        while True:
            try:
                command = control_queue.get_nowait()
            except queue.Empty:
                break
            if command == "toggle_pause":
                paused = not paused
                if not paused:
                    force_sift_recovery = True
            elif (
                isinstance(command, tuple)
                and len(command) == 3
                and command[0] == "reset"
            ):
                reset_requested = True
                reset_anchor = command[1]
                reset_frame = command[2]

        if reset_requested:
            # A manual ROI reset must bypass normal duplicate-frame and
            # PROCESS_HZ checks. Replay may be paused on an already processed frame.
            frame = reset_frame
            if frame is None:
                print("[TRACKER RESET ERROR] Reset frame is missing.", flush=True)
                time.sleep(0.005)
                continue
            last_processed_sequence = int(frame["sequence"])
        else:
            frame = get_latest_frame()
            if frame is None:
                if capture_error:
                    stop_event.set()
                    break
                time.sleep(0.005)
                continue
            if frame["sequence"] == last_processed_sequence:
                time.sleep(0.002)
                continue
            now = time.monotonic()
            if now - last_process_time < process_interval:
                time.sleep(0.001)
                continue
            last_process_time = now
            last_processed_sequence = frame["sequence"]

        current_fps_time = time.monotonic()
        dt = current_fps_time - last_fps_time
        if dt > 0:
            fps_history.append(1.0 / dt)
            process_fps = float(np.mean(fps_history))
        last_fps_time = current_fps_time

        if reset_requested:
            try:
                if reset_anchor is None or reset_frame is None:
                    raise RuntimeError("ROI reset data was not received.")

                # Use the exact RGB-D frame on which the new ROI was selected.
                frame = reset_frame
                last_processed_sequence = int(frame["sequence"])
                anchor = reset_anchor
                bbox = anchor["bbox"]
                selection_id += 1
                selection_bbox = tuple(anchor["bbox"])
                polygon = bbox_corners_from_size(bbox).reshape(-1, 2)
                previous_gray = anchor["gray"].copy()
                lk_points = detect_lk_points(previous_gray, bbox, sift, anchor.get("points"))
                if lk_points is None or len(lk_points) < MIN_LK_POINTS:
                    raise RuntimeError("Not enough features after ROI reset.")
                cumulative_dx = 0.0
                cumulative_dy = 0.0
                force_sift_recovery = False
                status = "INITIALIZED"
                tracking_info = {
                    "reason": "ANCHOR_RESET",
                    "mode": "SIFT_INIT_LK",
                    "good_matches": 0,
                    "inliers": 0,
                    "inlier_ratio": 0.0,
                    "lk_points": int(len(lk_points)),
                }
            except Exception as exc:
                status = "LOST"
                force_sift_recovery = True
                tracking_info = {"reason": f"ANCHOR_RESET_FAILED: {exc}", "mode": "SIFT"}
            finally:
                replay_pause_event.clear()
                replay_paused_event.clear()

        was_lost_before_frame = (status == "LOST")
        reacquired_after_lost = False
        current_gray = gray_from_rgb_frame(frame)
        step_dx = 0.0
        step_dy = 0.0
        motion_valid = False
        motion_source = "NONE"

        if paused:
            status = "PAUSED"
            force_sift_recovery = True
            tracking_info = dict(tracking_info)
            tracking_info["reason"] = "PAUSED"
        else:
            lk_result = None
            lk_info = {"reason": "SIFT_REACQUIRE_REQUIRED"}
            if not force_sift_recovery and lk_points is not None:
                lk_result, lk_info = track_lk_step(previous_gray, current_gray, lk_points)

            if lk_result is not None:
                image_height, image_width = current_gray.shape[:2]
                new_bbox, new_polygon = translate_bbox_and_polygon(
                    bbox, polygon, lk_result["dx"], lk_result["dy"],
                    image_width, image_height,
                )
                if new_bbox is not None:
                    step_dx = float(lk_result["dx"])
                    step_dy = float(lk_result["dy"])
                    bbox = new_bbox
                    polygon = new_polygon
                    cumulative_dx += step_dx
                    cumulative_dy += step_dy
                    lk_points = replenish_lk_points(
                        current_gray, bbox, sift, lk_result["points"]
                    )
                    if lk_points is None or len(lk_points) < MIN_LK_POINTS:
                        lk_result = None
                    else:
                        previous_gray = current_gray.copy()
                        status = "TRACKING"
                        motion_valid = True
                        motion_source = "LK"
                        tracking_info = dict(lk_info)
                        tracking_info["mode"] = "LK"
                        tracking_info["lk_points"] = int(len(lk_points))
                        tracking_info["reason"] = "OK"
                else:
                    lk_result = None
                    lk_info = {"reason": "LK_ROI_GEOMETRY_INVALID"}

            if lk_result is None:
                # Use exactly the same translation-consensus SIFT search
                # used during restart reacquisition.
                translation_result = reacquire_sift_translation(
                    frame, anchor, sift
                )
                sift_info = dict(
                    translation_result.get("info", {})
                )

                if translation_result.get("accepted", False):
                    old_center = np.array(
                        [bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0],
                        dtype=np.float32,
                    )

                    bbox = translation_result["bbox"]
                    polygon = translation_result["polygon"]

                    step_dx = float(
                        bbox[0] + bbox[2] / 2.0 - old_center[0]
                    )
                    step_dy = float(
                        bbox[1] + bbox[3] / 2.0 - old_center[1]
                    )

                    # Keep cumulative displacement relative to the original
                    # fixed SIFT anchor, using the same BBox-center convention
                    # as the previous sift_reacquire() implementation.
                    anchor_x, anchor_y, anchor_w, anchor_h = anchor["bbox"]
                    anchor_center_x = anchor_x + anchor_w / 2.0
                    anchor_center_y = anchor_y + anchor_h / 2.0

                    recovered_center_x = bbox[0] + bbox[2] / 2.0
                    recovered_center_y = bbox[1] + bbox[3] / 2.0

                    cumulative_dx = float(
                        recovered_center_x - anchor_center_x
                    )
                    cumulative_dy = float(
                        recovered_center_y - anchor_center_y
                    )

                    lk_points = detect_lk_points(
                        current_gray, bbox, sift
                    )
                    previous_gray = current_gray.copy()

                    # Preserve the existing LK-failure recovery behavior:
                    # MegaPose measures the recovered position, then Kalman
                    # reinitializes position while retaining its old velocity.
                    motion_valid = True
                    motion_source = "SIFT_RECOVERY"
                    reacquired_after_lost = bool(was_lost_before_frame)
                    status = "TRACKING"

                    tracking_info = dict(sift_info)
                    tracking_info["mode"] = "SIFT_RECOVERY"
                    tracking_info["step_dx_px"] = step_dx
                    tracking_info["step_dy_px"] = step_dy

                    if lk_points is not None and len(lk_points) >= MIN_LK_POINTS:
                        force_sift_recovery = False
                        tracking_info["lk_points_reinitialized"] = int(
                            len(lk_points)
                        )
                        tracking_info["reason"] = (
                            "SIFT_RECOVERED_LK_REINITIALIZED"
                        )
                    else:
                        force_sift_recovery = True
                        lk_points = None
                        tracking_info["reason"] = (
                            "SIFT_RECOVERED_LK_INIT_PENDING"
                        )

                else:
                    previous_gray = current_gray.copy()
                    lk_points = None
                    force_sift_recovery = True
                    polygon = None
                    status = "LOST"
                    tracking_info = {
                        "reason": "LK_FAILED_SIFT_REACQUISITION_FAILED",
                        "lk_reason": lk_info.get("reason"),
                        "sift_reason": sift_info.get("reason"),
                        "mode": "LOST",
                    }

        depth_info = get_depth_info(frame["depth_mm"], bbox)
        motion_info = {
            "valid": bool(motion_valid),
            "source": motion_source,
            "step_dx_px": float(step_dx),
            "step_dy_px": float(step_dy),
            "anchor_dx_px": float(cumulative_dx),
            "anchor_dy_px": float(cumulative_dy),
            "reacquired_after_lost": bool(reacquired_after_lost),
        }

        roi = build_roi_record(
            frame, bbox, polygon, status, tracking_info, depth_info,
            selection_id, selection_bbox, motion_info,
        )
        publish_frame_atomic(frame)
        save_result(
            frame, bbox, polygon, status, tracking_info, depth_info,
            motion_info, selection_id, selection_bbox,
        )
        # Read the latest accepted MegaPose result.
        with pose_overlay_lock:
            pose_snapshot = (
                None if latest_pose_display is None
                else dict(latest_pose_display)
            )
            abnormal_snapshot = (
                None if latest_abnormal_pose_display is None
                else dict(latest_abnormal_pose_display)
            )

        # Always display a new SIFT frame with a green bounding box.
        overlay = draw_clean_tracking_overlay(
            frame["rgb"],
            bbox,
            status,
            pose_snapshot,
            box_color=(0, 255, 0),
            abnormal_pose_display=abnormal_snapshot,
        )

        cv2.imwrite(str(ROI_OVERLAY_PATH), overlay)

        with pose_overlay_lock:
            latest_sift_overlay = overlay.copy()
            tracking_display_version += 1

        with tracking_lock:
            latest_tracking = {"frame": frame, "roi": roi}

        if time.monotonic() - loop_start < 0.001:
            time.sleep(0.001)


def get_latest_tracking_after(last_sequence):
    with tracking_lock:
        if latest_tracking is None:
            return None
        pair = latest_tracking
        if int(pair["frame"]["sequence"]) <= last_sequence:
            return None
        # SIFT worker replaces its object each cycle; frame arrays are not mutated.
        return pair


def megapose_worker():
    global previous_pose_matrix, previous_data_TCO
    global initial_pose_matrix, initial_data_TCO
    global initial_selection_center_u, initial_selection_depth_m, initial_K
    global initial_anchor_for_checkpoint, initial_checkpoint_saved
    global initial_pose_rpy_published
    global initial_orientation_quaternion, initial_orientation_samples
    global converged_initial_orientation_quaternion, calibrated_checkpoint_saved
    global restart_accepted_center_u, restart_accepted_depth_m, restart_accepted_K
    global selected_pre_icp_pose
    global latest_pose_display, latest_abnormal_pose_display
    global pose_success_overlay, pose_success_pending
    processed_frames = 0
    failed_detections = 0
    failed_sync = 0
    rejected_poses = 0
    last_sequence = -1
    last_status_time = time.monotonic()
    velocity_filter = ConstantVelocityKalman3D()
    orientation_filter = QuaternionAngularVelocityKalman()
    last_velocity_report_time = 0.0

    # Object identity is session-local. A LOST -> SIFT reacquisition at least
    # 20 cm from the old prediction immediately starts a new object track.
    # The new position is initialized from the measurement while velocity is kept.
    active_object_id = 1

    # Image/depth reference belonging to the last accepted MegaPose result.
    # Failed inference frames never advance this reference.
    accepted_selection_center_u = restart_accepted_center_u
    accepted_selection_depth_m = restart_accepted_depth_m
    if previous_data_TCO is not None:
        print(
            "[RESTART] Previous pose restored. "
            "Run the Refiner five times starting with the first inference.",
            flush=True,
        )
    try:
        while not stop_event.is_set():
            if (replay_eof.is_set() and sift_finished.is_set()
                    and last_sequence >= replay_final_sequence):
                break
            pair = get_latest_tracking_after(last_sequence)
            if pair is None:
                if capture_error:
                    raise RuntimeError(capture_error)
                time.sleep(POLL_INTERVAL)
                continue

            # Deep-copy the selected snapshot so no later update can alter it.
            frame = pair["frame"]
            frame = {
                "rgb": frame["rgb"].copy(),
                "depth_mm": frame["depth_mm"].copy(),
                "K": frame["K"].copy(),
                "sequence": int(frame["sequence"]),
                "camera_frame_number": int(frame["camera_frame_number"]),
                "timestamp": float(frame["timestamp"]),
                "monotonic_timestamp": float(frame.get(
                    "monotonic_timestamp", time.monotonic()
                )),
                "sensor_depth_scale": float(frame["sensor_depth_scale"]),
            }
            roi = json.loads(json.dumps(pair["roi"]))
            sequence = frame["sequence"]
            last_sequence = sequence
            frame_start = time.perf_counter()
            measurement_timestamp = frame["monotonic_timestamp"]

            # Prediction continues even when LK and SIFT cannot provide a usable ROI.
            # No position measurement is applied on these frames.
            velocity_filter.predict_to(measurement_timestamp)
            orientation_filter.predict_to(measurement_timestamp)
            if velocity_filter.initialized:
                report_now = time.monotonic()
                if report_now - last_velocity_report_time >= 1.0:
                    predicted_v = velocity_filter.velocity()
                    predicted_p = velocity_filter.position()
                    print(
                        "[KALMAN PREDICT] "
                        f"XYZ=({predicted_p[0]:+.4f}, {predicted_p[1]:+.4f}, "
                        f"{predicted_p[2]:+.4f}) m | "
                        f"VX={predicted_v[0]:+.4f}, "
                        f"VY={predicted_v[1]:+.4f}, "
                        f"VZ={predicted_v[2]:+.4f} m/s "
                        f"({predicted_v[0]*1000:+.1f}, "
                        f"{predicted_v[1]*1000:+.1f}, "
                        f"{predicted_v[2]*1000:+.1f} mm/s)",
                        flush=True,
                    )
                    last_velocity_report_time = report_now

            valid_frame, frame_reason = validate_frame(frame)
            if not valid_frame:
                continue
            rgb = frame["rgb"]
            depth_mm = frame["depth_mm"]
            K = frame["K"]

            detection, roi_reason = validate_roi(frame, roi)
            if detection is None:
                failed_detections += 1
                now = time.monotonic()
                if now - last_status_time >= 1.0:
                    last_status_time = now
                continue


            try:
                selection_id = int(roi["selection_id"])

                # Manual ROI reselection does NOT reset the accepted pose.
                # Preserve the last accepted pose and its image/depth reference.
                # The existing SIFT/LK displacement calculation below will
                # transfer the new ROI position into the Refiner initialization.
                current_bbox = np.asarray(detection["bbox"], dtype=np.float64)
                current_center_u = float((current_bbox[0] + current_bbox[2]) / 2.0)
                current_center_v = float((current_bbox[1] + current_bbox[3]) / 2.0)
                motion_info = roi.get("motion", {})
                if not bool(motion_info.get("valid", False)):
                    rejected_poses += 1
                    continue
                current_depth_m = float(detection["median_depth"])
                if not np.isfinite(current_depth_m) or current_depth_m <= 0.0:
                    rejected_poses += 1
                    continue
            except (KeyError, TypeError, ValueError, IndexError):
                rejected_poses += 1
                continue

            depth_m = depth_mm.astype(np.float32) / 1000.0
            observation_depth = depth_m if model_info["requires_depth"] else None
            observation = ObservationTensor.from_numpy(rgb, observation_depth, K).to(device)
            object_data = ObjectData.from_json({"label": LABEL, "bbox_modal": detection["bbox"]})
            detections = make_detections_from_object_data([object_data]).to(device)

            inference_start = time.perf_counter()
            selected_pre_icp_pose = None
            try:
                with torch.inference_mode():
                    if previous_data_TCO is None:
                        # First accepted frame: full Coarse -> Refiner -> Scoring -> ICP.
                        output, pipeline_data = pose_estimator.run_inference_pipeline(
                            observation, detections=detections, cuda_timer=True,
                            pose_selection_fn=select_temporally_consistent_pose,
                            **model_info["inference_parameters"]
                        )
                    else:
                        # Normal LK: preserve the existing last-accepted-pose path.
                        # SIFT recovery: restart from the immutable first accepted pose.
                        is_sift_recovery = (
                            motion_info.get("source") == "SIFT_RECOVERY"
                        )

                        fx = float(K[0, 0])
                        cx = float(K[0, 2])

                        if (
                            fx <= 0.0
                            or not np.isfinite(fx)
                            or not np.isfinite(cx)
                        ):
                            rejected_poses += 1
                            continue

                        if is_sift_recovery:
                            if (
                                initial_data_TCO is None
                                or initial_selection_center_u is None
                                or initial_selection_depth_m is None
                            ):
                                print(
                                    "[SIFT RECOVERY] No initial accepted pose is available; "
                                    "the recovery Refiner cannot be run.",
                                    flush=True,
                                )
                                rejected_poses += 1
                                continue

                            refiner_init = initial_data_TCO.clone()
                            reference_center_u = initial_selection_center_u
                            reference_depth_m = initial_selection_depth_m

                            reference_name = "INITIAL_POSE"
                        else:
                            if (
                                previous_data_TCO is None
                                or accepted_selection_center_u is None
                                or accepted_selection_depth_m is None
                            ):
                                rejected_poses += 1
                                continue

                            refiner_init = previous_data_TCO.clone()
                            reference_center_u = accepted_selection_center_u
                            reference_depth_m = accepted_selection_depth_m

                            reference_name = "LAST_ACCEPTED_POSE"

                        reference_x_camera = (
                            (reference_center_u - cx)
                            * reference_depth_m / fx
                        )
                        current_x_camera = (
                            (current_center_u - cx) * current_depth_m / fx
                        )
                        delta_x_camera = current_x_camera - reference_x_camera

                        if not np.isfinite(delta_x_camera):
                            rejected_poses += 1
                            continue

                        refiner_init.poses[0, 0, 3] += float(delta_x_camera)

                        print(
                            "[TRACKING MOTION] "
                            f"frame={sequence}, "
                            f"source={motion_info.get('source', 'UNKNOWN')}, "
                            f"reference={reference_name}, "
                            f"selection_id={selection_id}, "
                            f"delta_x={delta_x_camera * 1000.0:.1f}mm, "
                            f"depth={current_depth_m * 1000.0:.1f}mm",
                            flush=True,
                        )

                        refiner_preds, pipeline_data = pose_estimator.forward_refiner(
                            observation,
                            refiner_init,
                            n_iterations=5,
                            cuda_timer=True,
                        )
                        output = refiner_preds["iteration=5"]
            except PoseOutlierError as exc:
                rejected_poses += 1
                continue

            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_time = time.perf_counter() - inference_start

            if len(output.poses) == 0:
                rejected_poses += 1
                continue
            labels = output.infos["label"]
            poses = output.poses.detach().cpu().numpy()
            pose = poses[0]
            if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                rejected_poses += 1
                continue

            # ------------------------------------------------
            # Refiner correction diagnostics (LOG ONLY)
            # ------------------------------------------------
            if previous_data_TCO is not None:
                refiner_input_pose = (
                    refiner_init.poses[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                refiner_delta_translation_m = float(
                    np.linalg.norm(
                        pose[:3, 3] - refiner_input_pose[:3, 3]
                    )
                )

                refiner_delta_rotation_deg = rotation_difference_deg(
                    refiner_input_pose[:3, :3],
                    pose[:3, :3],
                )

                print(
                    "[REFINER DELTA] "
                    f"frame={sequence}, "
                    f"translation={refiner_delta_translation_m * 1000.0:.2f}mm, "
                    f"rotation={refiner_delta_rotation_deg:.3f}deg",
                    flush=True,
                )

            if selected_pre_icp_pose is not None:
                icp_correction_deg = rotation_difference_deg(selected_pre_icp_pose[:3, :3], pose[:3, :3])
                if icp_correction_deg > MAX_ICP_CORRECTION_DEG:
                    rejected_poses += 1
                    continue
            else:
                pass

            final_rotation_change = None
            abnormal_rotation = False

            # The rotation gate is evaluated after world-position identity
            # association. A genuinely new object must not be rejected merely
            # because its orientation differs from the previous object's pose.

            pose_object = ObjectData(label=labels[0], TWO=Transform(pose))
            pose_record = pose_object.to_json()
            qx, qy, qz, qw = [float(v) for v in pose_record["TWO"][0]]
            x, y, z = [float(v) for v in pose_record["TWO"][1]]
            T_CW = load_calibration()
            result = camera_pose_to_world_pose(T_CW=T_CW, camera_position=[x, y, z], camera_quaternion=[qx, qy, qz, qw])
            qx, qy, qz, qw = [float(v) for v in result["quaternion"]]
            x, y, z = [float(v) for v in result["position"]]
            roll, pitch, yaw = quaternion_to_euler_xyz(qx, qy, qz, qw)
            if not np.all(np.isfinite([x, y, z, qx, qy, qz, qw])):
                rejected_poses += 1
                continue

            measured_world_position = np.asarray([x, y, z], dtype=np.float64)
            new_object_confirmed = False

            # Compare after a genuine LOST -> SIFT reacquisition. If the measured
            # position is at least 20 cm from the old track prediction, treat it
            # as the next physical item immediately: reset position to this
            # measurement while retaining the previous conveyor velocity.
            if (
                motion_info.get("reacquired_after_lost", False)
                and velocity_filter.initialized
            ):
                predicted_world_position = velocity_filter.position()
                prediction_distance = float(np.linalg.norm(
                    measured_world_position - predicted_world_position
                ))
                print(
                    "[OBJECT ID CHECK] "
                    f"frame={sequence}, id={active_object_id}, "
                    f"predicted_delta={prediction_distance * 1000.0:.1f}mm, "
                    f"threshold={OBJECT_SWITCH_DISTANCE_M * 1000.0:.0f}mm",
                    flush=True,
                )
                if prediction_distance >= OBJECT_SWITCH_DISTANCE_M:
                    previous_velocity = velocity_filter.velocity().copy()
                    velocity_filter.reinitialize_position_keep_velocity(
                        measured_world_position, measurement_timestamp
                    )
                    active_object_id += 1
                    new_object_confirmed = True

                    # The object is geometrically identical, but its orientation
                    # reference and pose-tracking anchors belong to this new item.
                    orientation_filter = QuaternionAngularVelocityKalman()
                    previous_pose_matrix = pose.copy()
                    previous_data_TCO = output.clone()
                    initial_pose_matrix = pose.copy()
                    initial_data_TCO = output.clone()
                    initial_selection_center_u = current_center_u
                    initial_selection_depth_m = current_depth_m
                    initial_K = np.asarray(K, dtype=np.float64).copy()
                    initial_orientation_quaternion = quaternion_normalize_xyzw(
                        [qx, qy, qz, qw]
                    )
                    initial_orientation_samples = []
                    converged_initial_orientation_quaternion = (
                        initial_orientation_quaternion.copy()
                    )
                    initial_checkpoint_saved = True
                    print(
                        "[OBJECT SWITCH CONFIRMED] "
                        f"new_object_id={active_object_id}, "
                        f"XYZ=({x:+.4f}, {y:+.4f}, {z:+.4f})m; "
                        f"velocity retained=({previous_velocity[0]:+.4f}, "
                        f"{previous_velocity[1]:+.4f}, "
                        f"{previous_velocity[2]:+.4f})m/s; position reset.",
                        flush=True,
                    )

            # For the same object, retain the existing orientation outlier gate.
            final_rotation_change = None
            abnormal_rotation = False
            if initial_pose_matrix is not None and not new_object_confirmed:
                final_rotation_change = rotation_difference_deg(
                    initial_pose_matrix[:3, :3], pose[:3, :3]
                )
                print(
                    "[INITIAL ROTATION CHECK] "
                    f"frame={sequence}, "
                    f"rotation_change={final_rotation_change:.3f}deg, "
                    f"limit={MAX_POST_ICP_ROTATION_DEG:.1f}deg",
                    flush=True,
                )
                abnormal_rotation = (
                    final_rotation_change >= MAX_POST_ICP_ROTATION_DEG
                )
                if abnormal_rotation:
                    print(
                        "[POSE ABNORMAL] Rotation difference exceeds the limit "
                        f"({final_rotation_change:.3f} deg >= "
                        f"{MAX_POST_ICP_ROTATION_DEG:.1f} deg)",
                        flush=True,
                    )

            # Do not accept frames with a rotation difference of 12 degrees or more.
            # Update only the abnormal-pose display data and retain the last accepted valid pose.
            if abnormal_rotation:
                abnormal_orientation_ready = (
                    converged_initial_orientation_quaternion is not None
                )
                if abnormal_orientation_ready:
                    abnormal_delta_rpy = relative_euler_xyz_from_reference(
                        converged_initial_orientation_quaternion,
                        [qx, qy, qz, qw],
                    )
                else:
                    abnormal_delta_rpy = relative_euler_xyz_from_initial_pose(
                        initial_pose_matrix, [qx, qy, qz, qw]
                    )
                    
                hook_correction_deg, off_axis_rotation_deg = (
                    hook_axis_correction_from_world_z_negative(
                        converged_initial_orientation_quaternion,
                        [qx, qy, qz, qw],
                    )
                )

                abnormal_pose_display = {
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                    "roll": float(roll),
                    "pitch": float(pitch),
                    "yaw": float(yaw),
                    "delta_roll": float(abnormal_delta_rpy[0]),
                    "delta_pitch": float(abnormal_delta_rpy[1]),
                    "delta_yaw": float(abnormal_delta_rpy[2]),
                    "orientation_ready": bool(abnormal_orientation_ready),
                    "calibration_count": len(initial_orientation_samples),
                    "hook_correction_deg": hook_correction_deg,
                    "off_axis_rotation_deg": off_axis_rotation_deg,
                }
                if hook_correction_deg is not None:
                    print(
                        "[HOOK AXIS CORRECTION] "
                        f"world_axis=(0, 0, -1), "
                        f"correction={hook_correction_deg:+.2f}deg, "
                        f"off_axis_residual={off_axis_rotation_deg:.2f}deg",
                        flush=True,
                    )
                else:
                    print(
                        "[HOOK AXIS CORRECTION] Waiting for initial orientation calibration.",
                        flush=True,
                    )

                # Detection bbox: xyxy -> xywh
                ax1, ay1, ax2, ay2 = [
                    int(round(v)) for v in detection["bbox"]
                ]

                abnormal_bbox_xywh = (
                    ax1,
                    ay1,
                    ax2 - ax1,
                    ay2 - ay1,
                )

                # Preserve the last accepted valid pose unchanged.
                with pose_overlay_lock:
                    latest_abnormal_pose_display = dict(
                        abnormal_pose_display
                    )
                    pose_snapshot = (
                        None if latest_pose_display is None
                        else dict(latest_pose_display)
                    )

                # Display the RGB frame used for inference.
                abnormal_overlay = draw_clean_tracking_overlay(
                    rgb,
                    abnormal_bbox_xywh,
                    "TRACKING",
                    pose_snapshot,
                    box_color=(0, 0, 255),
                    abnormal_pose_display=abnormal_pose_display,
                )

                cv2.imwrite(str(OVERLAY_PATH), abnormal_overlay)

                with pose_overlay_lock:
                    pose_success_overlay = abnormal_overlay.copy()
                    pose_success_pending = True

                rejected_poses += 1
                continue
            # The filter operates exclusively on MegaPose world-frame XYZ.
            # LK frames update the existing filter; a successful SIFT recovery
            # after LK failure rebuilds position while carrying forward velocity.
            world_position = np.asarray([x, y, z], dtype=np.float64)
            if motion_info.get("source") == "SIFT_RECOVERY":
                velocity_filter.reinitialize_position_keep_velocity(
                    world_position, measurement_timestamp
                )
                filter_action = "REINITIALIZED_AFTER_SIFT"
            else:
                velocity_filter.update(world_position, measurement_timestamp)
                filter_action = "UPDATED"
            orientation_filter.update(
                [qx, qy, qz, qw], measurement_timestamp
            )
            estimated_velocity = velocity_filter.velocity()
            estimated_position = velocity_filter.position()
            estimated_quaternion = orientation_filter.orientation()
            estimated_angular_velocity = orientation_filter.angular_velocity()
            estimated_roll, estimated_pitch, estimated_yaw = quaternion_to_euler_xyz(
                *estimated_quaternion
            )
            append_filtered_motion_csv(
                sequence,
                measurement_timestamp,
                world_position,
                [qx, qy, qz, qw],
                estimated_position,
                estimated_velocity,
                estimated_quaternion,
                estimated_angular_velocity,
                motion_info.get("source", "UNKNOWN"),
                filter_action,
            )
            bridge_orientation_ready = (
                converged_initial_orientation_quaternion is not None
            )
            bridge_relative_rpy = (
                relative_euler_xyz_from_reference(
                    converged_initial_orientation_quaternion,
                    estimated_quaternion,
                )
                if bridge_orientation_ready else None
            )
            bridge_hook_correction_deg = (
                hook_axis_correction_from_world_z_negative(
                    converged_initial_orientation_quaternion,
                    estimated_quaternion,
                )[0]
                if bridge_orientation_ready else None
            )
            save_filtered_motion_json(
                sequence,
                measurement_timestamp,
                estimated_position,
                estimated_velocity,
                estimated_quaternion,
                estimated_angular_velocity,
                active_object_id,
                bridge_relative_rpy,
                bridge_orientation_ready,
                bridge_hook_correction_deg,
            )

            save_pose_json(labels[0], pose)
            # Capture the first accepted pose exactly once.
            # Never replace this reference with later Refiner results.
            first_pose_captured = False
            if initial_data_TCO is None:
                initial_pose_matrix = pose.copy()
                initial_data_TCO = output.clone()
                initial_selection_center_u = current_center_u
                initial_selection_depth_m = current_depth_m
                initial_K = np.asarray(K, dtype=np.float64).copy()
                initial_orientation_quaternion = quaternion_normalize_xyzw(
                    estimated_quaternion
                )
                initial_orientation_samples = []
                first_pose_captured = True
                print(
                    "[INITIAL POSE] First accepted pose captured. "
                    "Collecting the next 30 accepted orientations for calibration.",
                    flush=True,
                )

            if (
                initial_orientation_quaternion is not None
                and converged_initial_orientation_quaternion is None
                and not first_pose_captured
            ):
                initial_q_conjugate = quaternion_conjugate_xyzw(
                    initial_orientation_quaternion
                )
                relative_q = quaternion_multiply_xyzw(
                    initial_q_conjugate, estimated_quaternion
                )
                relative_rotation_vector = quaternion_to_rotation_vector_xyzw(
                    relative_q
                )
                if np.all(np.isfinite(relative_rotation_vector)):
                    initial_orientation_samples.append(relative_rotation_vector)

                sample_count = len(initial_orientation_samples)
                print(
                    f"[ORIENTATION CALIBRATION] {sample_count}/"
                    f"{INITIAL_ORIENTATION_CALIBRATION_SAMPLES} samples",
                    flush=True,
                )

                if sample_count >= INITIAL_ORIENTATION_CALIBRATION_SAMPLES:
                    mean_relative_rotation_vector = np.mean(
                        np.asarray(initial_orientation_samples, dtype=np.float64),
                        axis=0,
                    )
                    mean_relative_quaternion = rotation_vector_to_quaternion_xyzw(
                        mean_relative_rotation_vector
                    )
                    converged_initial_orientation_quaternion = quaternion_normalize_xyzw(
                        quaternion_multiply_xyzw(
                            initial_orientation_quaternion,
                            mean_relative_quaternion,
                        )
                    )
                    print(
                        "[ORIENTATION CALIBRATION] Complete. "
                        f"Mean offset=({np.degrees(mean_relative_rotation_vector[0]):+.3f}, "
                        f"{np.degrees(mean_relative_rotation_vector[1]):+.3f}, "
                        f"{np.degrees(mean_relative_rotation_vector[2]):+.3f}) deg",
                        flush=True,
                    )

            # Retry checkpoint writing without changing the immutable initial pose.
            if not initial_checkpoint_saved:
                if initial_anchor_for_checkpoint is None:
                    print(
                        "[RESTART STATE] No initial SIFT anchor is available. Retry on the next accepted frame.",
                        flush=True,
                    )
                else:
                    initial_checkpoint_saved = save_restart_pose_state(
                        initial_data_TCO,
                        initial_pose_matrix,
                        initial_selection_center_u,
                        initial_selection_depth_m,
                        initial_K,
                        initial_anchor_for_checkpoint,
                    )
                    if initial_checkpoint_saved:
                        print(
                            "[INITIAL POSE] Initial pose checkpoint saved.",
                            flush=True,
                        )
                    else:
                        print(
                            "[INITIAL POSE] Failed to save checkpoint. Retry on the next accepted frame.",
                            flush=True,
                        )

            if (
                converged_initial_orientation_quaternion is not None
                and not calibrated_checkpoint_saved
            ):
                if initial_anchor_for_checkpoint is None:
                    print(
                        "[RESTART STATE] No initial SIFT anchor is available for the calibrated checkpoint. "
                        "Retry on the next accepted frame.",
                        flush=True,
                    )
                else:
                    calibrated_checkpoint_saved = save_restart_pose_state(
                        initial_data_TCO,
                        initial_pose_matrix,
                        initial_selection_center_u,
                        initial_selection_depth_m,
                        initial_K,
                        initial_anchor_for_checkpoint,
                        reference_world_quaternion=converged_initial_orientation_quaternion,
                    )
                    if calibrated_checkpoint_saved:
                        print(
                            "[INITIAL POSE] Calibrated 30-sample orientation checkpoint saved.",
                            flush=True,
                        )

            if calibrated_checkpoint_saved and not initial_pose_rpy_published:
                try:
                    publish_initial_standard_pose_rpy(
                        converged_initial_orientation_quaternion
                    )
                    initial_pose_rpy_published = True
                except Exception as exc:
                    print(
                        "[INITIAL POSE] Failed to publish calibrated 30-sample RPY: "
                        f"{exc}. Retrying on the next accepted frame.",
                        flush=True,
                    )

            previous_pose_matrix = pose.copy()
            previous_data_TCO = output.clone()
            # Advance the motion reference ONLY after the pose has been accepted.
            accepted_selection_center_u = current_center_u
            accepted_selection_depth_m = current_depth_m
            restart_accepted_center_u = current_center_u
            restart_accepted_depth_m = current_depth_m
            restart_accepted_K = np.asarray(K, dtype=np.float64).copy()
            # Position and orientation finally accepted by MegaPose.
            orientation_ready = (
                converged_initial_orientation_quaternion is not None
            )
            if orientation_ready:
                display_delta_rpy = relative_euler_xyz_from_reference(
                    converged_initial_orientation_quaternion,
                    estimated_quaternion,
                )
            else:
                display_delta_rpy = np.zeros(3, dtype=np.float64)
            pose_display = {
                "object_id": int(active_object_id),
                "x": float(estimated_position[0]),
                "y": float(estimated_position[1]),
                "z": float(estimated_position[2]),
                "roll": float(estimated_roll),
                "pitch": float(estimated_pitch),
                "yaw": float(estimated_yaw),
                "delta_roll": float(display_delta_rpy[0]),
                "delta_pitch": float(display_delta_rpy[1]),
                "delta_yaw": float(display_delta_rpy[2]),
                "orientation_ready": bool(orientation_ready),
                "calibration_count": (
                    INITIAL_ORIENTATION_CALIBRATION_SAMPLES
                    if orientation_ready else len(initial_orientation_samples)
                ),
				"hook_correction_deg": (
                    hook_axis_correction_from_world_z_negative(
                        converged_initial_orientation_quaternion,
                        estimated_quaternion,
                    )[0]
                    if orientation_ready else None
                ),
                "off_axis_rotation_deg": (
                    hook_axis_correction_from_world_z_negative(
                        converged_initial_orientation_quaternion,
                        estimated_quaternion,
                    )[1]
                    if orientation_ready else None
                ),
            }

            # The detection bounding box uses the xyxy format.
            x1, y1, x2, y2 = [
                int(round(v)) for v in detection["bbox"]
            ]
            pose_bbox_xywh = (
                x1,
                y1,
                x2 - x1,
                y2 - y1,
            )

            # Display the RGB frame used for MegaPose inference in blue.
            blue_overlay = draw_clean_tracking_overlay(
                rgb,
                pose_bbox_xywh,
                "TRACKING",
                pose_display,
                box_color=(255, 0, 0),
            )

            cv2.imwrite(str(OVERLAY_PATH), blue_overlay)

            with pose_overlay_lock:
                latest_pose_display = pose_display
                latest_abnormal_pose_display = None
                pose_success_overlay = blue_overlay.copy()
                pose_success_pending = True

            processed_frames += 1
            total_time = time.perf_counter() - frame_start
            effective_fps = 1.0 / total_time if total_time > 0 else 0.0
            rotation_report = f"{final_rotation_change:.2f}" if final_rotation_change is not None else "FIRST"
            print(
                f"[POSE] Object={active_object_id} | Frame {sequence} | "
                f"XYZ=({x:.4f}, {y:.4f}, {z:.4f}) m | "
                f"RPY=({roll:.2f}, {pitch:.2f}, {yaw:.2f}) deg | "
                f"Quaternion=({qx:.4f}, {qy:.4f}, {qz:.4f}, {qw:.4f}) | "
                f"RotationChange={rotation_report} deg | Inference={inference_time:.2f}s | FPS={effective_fps:.2f}",
                flush=True,
            )
            print(
                f"[VELOCITY {filter_action}] "
                f"VX={estimated_velocity[0]:+.5f}, "
                f"VY={estimated_velocity[1]:+.5f}, "
                f"VZ={estimated_velocity[2]:+.5f} m/s | "
                f"({estimated_velocity[0]*1000:+.2f}, "
                f"{estimated_velocity[1]*1000:+.2f}, "
                f"{estimated_velocity[2]*1000:+.2f}) mm/s",
                flush=True,
            )
    except Exception as exc:
        print("\n[ERROR] MegaPose worker:", exc, flush=True)
        traceback.print_exc()
    finally:
        stop_event.set()


def main():
    global pose_estimator, model_info, model_load_time
    global latest_sift_overlay, latest_pose_overlay
    global latest_pose_display, latest_abnormal_pose_display
    global pose_success_overlay
    global pose_success_pending, tracking_display_version
    global latest_frame, latest_tracking, capture_error
    global replay_final_sequence
    global CONTROL_STATION_FRAME_LAST_PUBLISH
    global previous_pose_matrix, previous_data_TCO
    global initial_pose_matrix, initial_data_TCO
    global initial_selection_center_u, initial_selection_depth_m, initial_K
    global initial_anchor_for_checkpoint, initial_checkpoint_saved
    global initial_pose_rpy_published
    global initial_orientation_quaternion, initial_orientation_samples
    global converged_initial_orientation_quaternion, calibrated_checkpoint_saved
    global restart_accepted_center_u, restart_accepted_depth_m, restart_accepted_K

    parser = argparse.ArgumentParser(
        description="RealSense RGB-D + SIFT + MegaPose integrated pipeline"
    )
    parser.add_argument(
        "--source", choices=("live", "replay"), default="live",
        help="Input source: live RealSense camera or recorded RGB-D session"
    )
    parser.add_argument(
        "--session", type=Path, default=None,
        help="Recorded session directory (replay mode; default: latest session)"
    )
    parser.add_argument(
        "--replay-speed", type=float, default=1.0,
        help="Replay speed multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--control-station", action="store_true",
        help="Publish camera frames and accepted world poses for Control Station."
    )
    args = parser.parse_args()
    global CONTROL_STATION_ENABLED
    CONTROL_STATION_ENABLED = bool(args.control_station and args.source == "live")
    if CONTROL_STATION_ENABLED:
        CONTROL_STATION_FRAME_PATH.unlink(missing_ok=True)
        CONTROL_STATION_POSE_PATH.unlink(missing_ok=True)
        CONTROL_STATION_FRAME_LAST_PUBLISH = 0.0
        threading.Thread(
            target=_control_station_stdin_worker,
            name="control-station-command-reader",
            daemon=True,
        ).start()

    if args.replay_speed <= 0:
        parser.error("--replay-speed must be greater than zero")

    pipeline = None
    capture_thread = None
    tracker_thread = None
    inference_thread = None
    active_anchor = None

    # Keep the blue frame visible in the main GUI until the next SIFT frame.
    blue_display_active = False
    blue_display_version = -1
    blue_display_image = None

    try:
        stop_event.clear()
        replay_eof.clear()
        sift_finished.clear()
        replay_final_sequence = -1
        capture_error = None

        with frame_lock:
            latest_frame = None
        with tracking_lock:
            latest_tracking = None

        with pose_overlay_lock:
            latest_pose_overlay = None
            latest_sift_overlay = None
            latest_pose_display = None
            latest_abnormal_pose_display = None
            pose_success_overlay = None
            pose_success_pending = False
            tracking_display_version = 0

        create_directories()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if not MESH_PATH.exists():
            raise FileNotFoundError(f"CAD mesh not found: {MESH_PATH}")

        if args.source == "live":
            print("[INPUT] Live RealSense camera", flush=True)
            pipeline, align, depth_scale, K = initialize_realsense()
            capture_thread = threading.Thread(
                target=capture_worker,
                args=(pipeline, align, depth_scale, K),
                daemon=True,
            )
        else:
            session_dir = args.session
            if session_dir is None:
                session_dir = find_latest_session(ROOT / "recordings")
            print(f"[INPUT] RGB-D replay: {session_dir}", flush=True)
            capture_thread = threading.Thread(
                target=replay_capture_worker,
                args=(session_dir, args.replay_speed),
                daemon=True,
            )

        capture_thread.start()

        sift = create_sift()
        first_frame = None
        initial_anchor_for_checkpoint = None

        # Wait for the first synchronized RGB-D frame before checking the checkpoint.
        while not stop_event.is_set():
            first_frame = get_latest_frame()
            if first_frame is not None:
                break
            if capture_error:
                raise RuntimeError(capture_error)
            time.sleep(0.005)

        if first_frame is None or stop_event.is_set():
            return
        if CONTROL_STATION_ENABLED:
            _publish_control_station_frame(
                cv2.cvtColor(first_frame["rgb"], cv2.COLOR_RGB2BGR), force=True
            )
            print("[CONTROL_STATION] Initial RealSense frame published.", flush=True)

        # Load the renderer only from the guarded application entry point.
        # Panda3D uses multiprocessing spawn; child imports must not recursively
        # initialize another MegaPose model or start nested renderer workers.
        if MODEL_NAME not in NAMED_MODELS:
            raise RuntimeError(f"Unknown MegaPose model: {MODEL_NAME}")

        rigid_object = RigidObject(
            label=LABEL,
            mesh_path=MESH_PATH,
            mesh_units="mm",
        )
        object_dataset = RigidObjectDataset([rigid_object])
        model_info = NAMED_MODELS[MODEL_NAME]
        model_start = time.perf_counter()
        print("[MODEL] Loading MegaPose model and Panda3D renderer.", flush=True)
        pose_estimator = load_named_model(
            MODEL_NAME,
            object_dataset,
            n_workers=1,
            bsz_images=16,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        model_load_time = time.perf_counter() - model_start
        print(
            f"[MODEL] MegaPose model ready in {model_load_time:.2f}s on {device}.",
            flush=True,
        )


        restored_state = load_restart_pose_state(first_frame["K"], sift)
        if restored_state is not None:
            initial_data_TCO = restored_state["output"].clone()
            initial_pose_matrix = restored_state["pose"].copy()
            converged_initial_orientation_quaternion = restored_state[
                "reference_world_quaternion"
            ]
            initial_orientation_samples = []
            calibrated_checkpoint_saved = (
                converged_initial_orientation_quaternion is not None
            )
            if calibrated_checkpoint_saved:
                initial_orientation_quaternion = None
                print(
                    "[ORIENTATION CALIBRATION] Restored the saved 30-sample reference.",
                    flush=True,
                )
            else:
                initial_rotation_world = (
                    np.asarray(load_calibration(), dtype=np.float64)[:3, :3].T
                    @ initial_pose_matrix[:3, :3]
                )
                initial_orientation_quaternion = rotation_matrix_to_quaternion_xyzw(
                    initial_rotation_world
                )
                print(
                    "[ORIENTATION CALIBRATION] Legacy checkpoint detected. "
                    "Collecting 30 accepted filtered orientations.",
                    flush=True,
                )
            initial_selection_center_u = restored_state["center_u"]
            initial_selection_depth_m = restored_state["depth_m"]
            initial_K = np.asarray(first_frame["K"], dtype=np.float64).copy()

            previous_data_TCO = initial_data_TCO.clone()
            previous_pose_matrix = initial_pose_matrix.copy()
            restart_accepted_center_u = restored_state["center_u"]
            restart_accepted_depth_m = restored_state["depth_m"]
            restart_accepted_K = np.asarray(
                first_frame["K"], dtype=np.float64
            ).copy()
            saved_anchor = restored_state["anchor"]
            initial_anchor_for_checkpoint = _restore_restart_anchor(
                _serialize_restart_anchor(saved_anchor), sift
            )
            initial_checkpoint_saved = True
            initial_pose_rpy_published = True

            print(
                "[RESTART] Previous pose restored. "
                "Starting automatic SIFT search in the current video.",
                flush=True,
            )

            restart_resolved = False

            # Repeat automatic search and manual bounding-box selection.
            # Continue until successful or an exit is requested.
            while not stop_event.is_set() and not restart_resolved:

                # -------------------------------------------------
                # 1) Retry automatic search for 30 seconds using the saved SIFT anchor.
                # -------------------------------------------------
                print(
                    "[RESTART] Searching automatically for 30 seconds using the saved SIFT anchor.",
                    flush=True,
                )

                reacquire_deadline = time.monotonic() + 30.0
                last_tested_sequence = -1

                while (
                    not stop_event.is_set()
                    and time.monotonic() < reacquire_deadline
                ):
                    candidate = get_latest_frame()

                    if (
                        candidate is None
                        or int(candidate["sequence"]) == last_tested_sequence
                    ):
                        time.sleep(0.01)
                        continue

                    last_tested_sequence = int(candidate["sequence"])
                    if CONTROL_STATION_ENABLED:
                        _publish_control_station_frame(
                            cv2.cvtColor(candidate["rgb"], cv2.COLOR_RGB2BGR)
                        )

                    match_result = reacquire_sift_translation(
                        candidate, saved_anchor, sift
                    )

                    if match_result.get("accepted", False):
                        first_frame = candidate
                        active_anchor = build_anchor_from_bbox(
                            first_frame, match_result["bbox"], sift
                        )

                        restart_resolved = True

                        try:
                            cv2.destroyWindow("SIFT Restart Diagnostic")
                            cv2.waitKey(1)
                        except cv2.error:
                            pass

                        info = match_result.get("info", {})

                        print(
                            "[RESTART] Automatic bounding-box selection succeeded: "
                            f"bbox={active_anchor['bbox']}, "
                            f"SIFT matches={info.get('good_matches', 0)}, "
                            f"inliers={info.get('inliers', 0)}",
                            flush=True,
                        )
                        break

                    if not CONTROL_STATION_ENABLED:
                        show_sift_restart_diagnostic(
                            candidate,
                            saved_anchor,
                            match_result,
                        )

                    if last_tested_sequence % 30 == 0:
                        print(
                            "[RESTART] SIFT diagnostics: "
                            f"{match_result.get('info', {})}",
                            flush=True,
                        )

                if restart_resolved or stop_event.is_set():
                    break

                # -------------------------------------------------
                # 2) Automatic search failed for 30 seconds: manual bounding-box selection
                # -------------------------------------------------
                print(
                    "[RESTART] Automatic search failed for 30 seconds. "
                    "Select the object bounding box manually.",
                    flush=True,
                )

                manual_selection_done = False

                while (
                    not stop_event.is_set()
                    and not manual_selection_done
                    and not restart_resolved
                ):
                    try:
                        # Pause the frame during selection when using replay input.
                        if (
                            args.source == "replay"
                            and not replay_eof.is_set()
                        ):
                            replay_pause_event.set()

                            while not replay_paused_event.wait(timeout=0.01):
                                if stop_event.is_set():
                                    break

                        if stop_event.is_set():
                            break

                        source_frame = get_latest_frame()

                        if source_frame is None:
                            if capture_error:
                                raise RuntimeError(capture_error)
                            time.sleep(0.05)
                            continue

                        # Freeze the RGB-D frame used for bounding-box selection.
                        selected_frame = {
                            "rgb": source_frame["rgb"].copy(),
                            "depth_mm": source_frame["depth_mm"].copy(),
                            "K": np.asarray(
                                source_frame["K"], dtype=np.float64
                            ).copy(),
                            "sequence": int(source_frame["sequence"]),
                            "camera_frame_number": source_frame.get(
                                "camera_frame_number"
                            ),
                            "timestamp": source_frame.get("timestamp"),
                            "monotonic_timestamp": source_frame.get(
                                "monotonic_timestamp"
                            ),
                            "sensor_depth_scale": source_frame.get(
                                "sensor_depth_scale"
                            ),
                        }

                        if CONTROL_STATION_ENABLED:
                            print(
                                "[CONTROL_STATION] Waiting for ROI selection in the embedded camera view.",
                                flush=True,
                            )
                            while not stop_event.is_set() and not manual_selection_done:
                                source_frame = get_latest_frame()
                                if source_frame is not None:
                                    _publish_control_station_frame(
                                        cv2.cvtColor(source_frame["rgb"], cv2.COLOR_RGB2BGR)
                                    )
                                command = _next_control_station_command()
                                if command:
                                    action = command.get("action")
                                    if action == "quit":
                                        stop_event.set()
                                        break
                                    if action == "select":
                                        bbox = command.get("bbox")
                                        if source_frame is None or not isinstance(bbox, list) or len(bbox) != 4:
                                            print(
                                                "[CONTROL_STATION] ROI selection ignored: no current frame or invalid bounding box.",
                                                flush=True,
                                            )
                                            continue
                                        try:
                                            x, y, w, h = [int(round(float(v))) for v in bbox]
                                            new_anchor = build_anchor_from_bbox(
                                                source_frame, (x, y, w, h), sift
                                            )
                                        except Exception as exc:
                                            print(
                                                "[CONTROL_STATION] ROI update failed: " + str(exc),
                                                flush=True,
                                            )
                                            continue
                                        first_frame = source_frame
                                        active_anchor = new_anchor
                                        restart_resolved = True
                                        manual_selection_done = True
                                        print(
                                            "[RESTART] Embedded manual bounding-box selection succeeded: "
                                            f"bbox={active_anchor['bbox']}, "
                                            f"features={active_anchor.get('feature_count', 0)}",
                                            flush=True,
                                        )
                                time.sleep(0.01)
                        else:
                            window_name = "Restart - Select Target ROI"
                            try:
                                selected_bgr = cv2.cvtColor(
                                    selected_frame["rgb"], cv2.COLOR_RGB2BGR
                                )
                                print(
                                    "[RESTART] Drag to select the object. "
                                    "ENTER/SPACE=confirm, C/ESC=cancel",
                                    flush=True,
                                )
                                roi = cv2.selectROI(
                                    window_name, selected_bgr,
                                    showCrosshair=True, fromCenter=False,
                                )
                                x, y, w, h = [int(v) for v in roi]
                                if w <= 0 or h <= 0:
                                    print(
                                        "[RESTART] Manual bounding-box selection was canceled. "
                                        "Restarting automatic search.",
                                        flush=True,
                                    )
                                    manual_selection_done = True
                                    continue
                                try:
                                    new_anchor = build_anchor_from_bbox(
                                        selected_frame, (x, y, w, h), sift
                                    )
                                except Exception as exc:
                                    print(
                                        "[RESTART] Failed to create a SIFT anchor from the selected bounding box: "
                                        + str(exc),
                                        flush=True,
                                    )
                                    print(
                                        "[RESTART] Select a larger region or one with more features. "
                                        "Select the region again.",
                                        flush=True,
                                    )
                                    continue
                                first_frame = selected_frame
                                active_anchor = new_anchor
                                restart_resolved = True
                                manual_selection_done = True
                                print(
                                    "[RESTART] Manual bounding-box selection succeeded: "
                                    f"bbox={active_anchor['bbox']}, "
                                    f"features={active_anchor.get('feature_count', 0)}",
                                    flush=True,
                                )
                            finally:
                                try:
                                    cv2.destroyWindow(window_name)
                                except Exception:
                                    pass
                    except Exception as exc:
                        print(
                            "[RESTART] An error occurred during manual bounding-box selection: "
                            f"Error: {exc}",
                            flush=True,
                        )
                        manual_selection_done = True

                    finally:
                        replay_pause_event.clear()
                        replay_paused_event.clear()

            if stop_event.is_set():
                return

        else:
            previous_data_TCO = None
            previous_pose_matrix = None
            initial_data_TCO = None
            initial_pose_matrix = None
            initial_selection_center_u = None
            initial_selection_depth_m = None
            initial_K = None
            initial_checkpoint_saved = False
            initial_pose_rpy_published = False
            initial_orientation_quaternion = None
            initial_orientation_samples = []
            converged_initial_orientation_quaternion = None
            calibrated_checkpoint_saved = False
            restart_accepted_center_u = None
            restart_accepted_depth_m = None
            restart_accepted_K = None

            print(
                "[SELECT] First run. Press SPACE in the video window to select the object bounding box.",
                flush=True,
            )
            while not stop_event.is_set():
                preview = get_latest_frame()
                if preview is not None:
                    preview_bgr = cv2.cvtColor(preview["rgb"], cv2.COLOR_RGB2BGR)
                    if CONTROL_STATION_ENABLED:
                        _publish_control_station_frame(preview_bgr)
                    else:
                        cv2.imshow("Replay - SPACE to select object", preview_bgr)
                if capture_error:
                    raise RuntimeError(capture_error)
                control_command = _next_control_station_command() if CONTROL_STATION_ENABLED else None
                if control_command and control_command.get("action") == "quit":
                    stop_event.set()
                    break
                if control_command and control_command.get("action") == "select":
                    first_frame = get_latest_frame()
                    bbox = control_command.get("bbox")
                    if first_frame is not None and isinstance(bbox, list) and len(bbox) == 4:
                        x, y, w, h = [int(round(float(v))) for v in bbox]
                        active_anchor = build_anchor_from_bbox(first_frame, (x, y, w, h), sift)
                        break
                key = (cv2.waitKey(1) & 0xFF) if not CONTROL_STATION_ENABLED else 255
                if key == ord("q"):
                    stop_event.set()
                    break
                if key == 32 and not CONTROL_STATION_ENABLED:
                    if args.source == "replay" and not replay_eof.is_set():
                        replay_pause_event.set()
                        while not replay_paused_event.wait(timeout=0.01):
                            if stop_event.is_set():
                                break
                    first_frame = get_latest_frame()
                    break
                time.sleep(0.002)

            if first_frame is None or stop_event.is_set():
                return
            if not CONTROL_STATION_ENABLED:
                try:
                    cv2.destroyWindow("Replay - SPACE to select object")
                except cv2.error:
                    pass
                active_anchor = initialize_anchor(first_frame, sift)
            elif active_anchor is None:
                raise RuntimeError("Control Station did not provide a valid target ROI.")
            initial_anchor_for_checkpoint = _restore_restart_anchor(
                _serialize_restart_anchor(active_anchor), sift
            )

        if active_anchor is None:
            raise RuntimeError("SIFT anchor initialization failed.")
        anchor = active_anchor
        replay_pause_event.clear()
        replay_paused_event.clear()
        tracker_thread = threading.Thread(
            target=sift_worker,
            args=(sift, anchor),
            daemon=True,
        )
        tracker_thread.start()

        # MegaPose algorithm and inference parameters remain unchanged.
        inference_thread = threading.Thread(
            target=megapose_worker,
            daemon=True,
        )
        inference_thread.start()

        while inference_thread.is_alive() and not stop_event.is_set():
            control_command = _next_control_station_command() if CONTROL_STATION_ENABLED else None
            if control_command:
                action = control_command.get("action")
                if action == "quit":
                    stop_event.set()
                    break
                if action == "pause":
                    control_queue.put("toggle_pause")
                elif action == "reselect":
                    control_command = {"action": "begin_select"}
                elif action == "select":
                    source_frame = get_latest_frame()
                    bbox = control_command.get("bbox")
                    if source_frame is not None and isinstance(bbox, list) and len(bbox) == 4:
                        x, y, w, h = [int(round(float(v))) for v in bbox]
                        try:
                            new_anchor = build_anchor_from_bbox(source_frame, (x, y, w, h), sift)
                            active_anchor = new_anchor
                            control_queue.put(("reset", new_anchor, source_frame))
                        except Exception as exc:
                            print("[CONTROL_STATION] ROI update failed:", exc, flush=True)
            key = (cv2.waitKey(1) & 0xFF) if not CONTROL_STATION_ENABLED else 255
            if key == ord("q"):
                stop_event.set()
                break
            elif key in (ord("r"), 32):
                if args.source == "replay" and not replay_eof.is_set():
                    replay_pause_event.set()
                    while not replay_paused_event.wait(timeout=0.01):
                        if stop_event.is_set():
                            break

                if not stop_event.is_set():
                    try:
                        source_frame = get_latest_frame()
                        if source_frame is None:
                            raise RuntimeError("No camera/replay frame is available.")

                        # Freeze a consistent RGB-D snapshot for ROI selection.
                        selected_frame = {
                            "rgb": source_frame["rgb"].copy(),
                            "depth_mm": source_frame["depth_mm"].copy(),
                            "K": source_frame["K"].copy(),
                            "sequence": int(source_frame["sequence"]),
                            "camera_frame_number": int(
                                source_frame["camera_frame_number"]
                            ),
                            "timestamp": float(source_frame["timestamp"]),
                            "monotonic_timestamp": float(source_frame.get(
                                "monotonic_timestamp", time.monotonic()
                            )),
                            "sensor_depth_scale": float(
                                source_frame["sensor_depth_scale"]
                            ),
                        }

                        print(
                            "[SELECT] Set a new bounding box. "
                            "In the selection window, ENTER/SPACE=confirm, ESC=cancel",
                            flush=True,
                        )

                        # initialize_anchor() and all OpenCV GUI calls stay
                        # in this main GUI thread.
                        new_anchor = initialize_anchor(selected_frame, sift)
                        active_anchor = new_anchor

                        control_queue.put((
                            "reset",
                            new_anchor,
                            selected_frame,
                        ))

                        print(
                            f"[SELECT] New bounding box: "
                            f"{new_anchor['bbox']}, "
                            f"frame={selected_frame['sequence']}",
                            flush=True,
                        )

                    except Exception as exc:
                        print(
                            f"[SELECT] Bounding-box reset canceled/failed: {exc}",
                            flush=True,
                        )
                    finally:
                        replay_pause_event.clear()
                        replay_paused_event.clear()
            elif key == ord("p"):
                control_queue.put("toggle_pause")

            with pose_overlay_lock:

                # Schedule the blue frame when a new MegaPose-accepted result arrives.
                if (
                    pose_success_pending
                    and pose_success_overlay is not None
                ):
                    blue_display_active = True
                    blue_display_version = tracking_display_version
                    blue_display_image = pose_success_overlay.copy()
                    pose_success_pending = False

                current_display_version = tracking_display_version

                sift_view = (
                    None if latest_sift_overlay is None
                    else latest_sift_overlay.copy()
                )

            # Keep the blue frame only until the next SIFT frame refresh.
            if (
                blue_display_active
                and current_display_version == blue_display_version
            ):
                display_view = blue_display_image
            else:
                blue_display_active = False
                display_view = sift_view

            # Display only one camera window.
            if display_view is not None:
                if CONTROL_STATION_ENABLED:
                    _publish_control_station_frame(display_view)
                else:
                    cv2.imshow(
                        "RealSense D435 - SIFT + MegaPose",
                        display_view,
                    )

            time.sleep(0.005)

        if inference_thread is not None:
            inference_thread.join(timeout=5.0)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("\n[ERROR] Integrated pipeline:", exc, flush=True)
        traceback.print_exc()
    finally:
        stop_event.set()

        # Wait for an in-flight MegaPose call to finish before taking the final snapshot.
        if inference_thread is not None:
            inference_thread.join()
        for thread in (tracker_thread, capture_thread):
            if thread is not None:
                thread.join(timeout=3.0)

        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        renderer_objects = []
        seen_renderer_ids = set()
        estimator = globals().get("pose_estimator")
        if estimator is not None:
            for model_name in ("coarse_model", "refiner_model"):
                model = getattr(estimator, model_name, None)
                renderer = getattr(model, "renderer", None) if model is not None else None
                if renderer is not None and id(renderer) not in seen_renderer_ids:
                    seen_renderer_ids.add(id(renderer))
                    renderer_objects.append((model_name, renderer))

        for model_name, renderer in renderer_objects:
            try:
                renderer.stop()
            except Exception:
                pass


if __name__ == "__main__":
    main()
