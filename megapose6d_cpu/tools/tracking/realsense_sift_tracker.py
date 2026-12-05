
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Intel RealSense D435 + SIFT ROI Tracker
---------------------------------------

Features:
1. Capture RGB and depth streams from an Intel RealSense D435 in real time
2. Align depth data to the color image coordinate system
3. Atomically save RGB, depth, and camera intrinsics to an NPZ file
4. Track the user-selected ROI using SIFT features
5. Match features with BFMatcher, Lowe's ratio test, and RANSAC homography
6. Save tracking results as JSON and overlay images
7. Run camera capture and SIFT processing in separate threads

Output paths:
~/megapose6d_cpu/live_data/live_frame.npz
~/megapose6d_cpu/roi_tracking/live_roi.json
~/megapose6d_cpu/roi_tracking/live_roi_overlay.jpg
~/megapose6d_cpu/roi_tracking/anchor_roi.jpg

Controls:
Q: Quit
R: Reselect the ROI and reset the anchor
P: Pause or resume SIFT tracking

Run:
python3 realsense_sift_tracker.py
"""

import os
import cv2
import json
import time
import threading
import traceback

import numpy as np
import pyrealsense2 as rs

from pathlib import Path
from collections import deque


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.home() / "openarmx_ws/megapose6d_cpu"

LIVE_DIR = ROOT / "live_data"
OUTPUT_DIR = ROOT / "roi_tracking"

FRAME_PATH = LIVE_DIR / "live_frame.npz"
TEMP_FRAME_PATH = LIVE_DIR / "live_frame.tmp"

ROI_JSON = OUTPUT_DIR / "live_roi.json"
OVERLAY_PATH = OUTPUT_DIR / "live_roi_overlay.jpg"
ANCHOR_PATH = OUTPUT_DIR / "anchor_roi.jpg"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# SIFT / NPZ processing rate
PROCESS_HZ = 10.0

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


# ============================================================
# 4. DIRECTORY INITIALIZATION
# ============================================================

def create_directories():

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] ROOT       :", ROOT)
    print("[INFO] LIVE_DIR   :", LIVE_DIR)
    print("[INFO] OUTPUT_DIR :", OUTPUT_DIR)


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

    print("[INFO] Starting RealSense D435...")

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

    print("[INFO] Camera initialized")
    print("[INFO] Resolution:", CAMERA_WIDTH, "x", CAMERA_HEIGHT)
    print("[INFO] FPS:", CAMERA_FPS)
    print("[INFO] Depth scale:", depth_scale)
    print("[INFO] Camera matrix:")
    print(K)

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
        print("[INFO] Camera warm-up...")

        for _ in range(WARMUP_FRAMES):

            if stop_event.is_set():
                return

            pipeline.wait_for_frames(timeout_ms=5000)

        print("[INFO] Camera capture thread started")

        while not stop_event.is_set():

            frames = pipeline.wait_for_frames(timeout_ms=5000)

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
                print("[WARNING] RGB / Depth size mismatch")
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

def initialize_anchor(frame, sift):

    """
    Select ROI manually and extract SIFT descriptors.

    Anchor descriptors remain fixed during normal tracking.
    """

    rgb = frame["rgb"]

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    print()
    print("[INFO] Select the target ROI.")
    print("[INFO] Press ENTER or SPACE to confirm.")
    print("[INFO] Press C to cancel.")

    roi = cv2.selectROI(
        "Select Target ROI",
        bgr,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow("Select Target ROI")

    x, y, w, h = [int(v) for v in roi]

    if w <= 0 or h <= 0:

        raise RuntimeError(
            "No valid ROI selected."
        )

    image_height, image_width = rgb.shape[:2]

    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))

    w = min(w, image_width - x)
    h = min(h, image_height - y)

    gray = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2GRAY
    )

    mask = np.zeros(
        gray.shape,
        dtype=np.uint8
    )

    mask[y:y+h, x:x+w] = 255

    keypoints, descriptors = sift.detectAndCompute(
        gray,
        mask
    )

    if descriptors is None or len(keypoints) < MIN_GOOD_MATCHES:

        raise RuntimeError(
            "Not enough SIFT features in selected ROI. "
            "Select a larger or more textured ROI."
        )

    anchor_image = bgr[y:y+h, x:x+w].copy()

    cv2.imwrite(
        str(ANCHOR_PATH),
        anchor_image
    )

    anchor = {

        "keypoints": keypoints,

        "descriptors": descriptors,

        "bbox": (x, y, w, h),

        "corners": bbox_corners_from_size(
            (x, y, w, h)
        ),

        "width": w,

        "height": h,

        "feature_count": len(keypoints),

    }

    print("[INFO] Anchor initialized")
    print("[INFO] ROI:", x, y, w, h)
    print("[INFO] SIFT features:", len(keypoints))

    return anchor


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

    if depth_info and depth_info.get("valid"):

        distance = depth_info["median_mm"]

        cv2.putText(

            image,

            f"Depth median: {distance:.0f} mm",

            (10, 185),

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
    depth_info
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

    print("[INFO] Waiting for first camera frame...")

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


# ============================================================
# 18. MAIN
# ============================================================

def main():

    global latest_frame

    pipeline = None

    capture_thread = None

    try:

        create_directories()

        sift = create_sift()

        # Start RealSense
        (
            pipeline,
            align,
            depth_scale,
            K
        ) = initialize_realsense()

        # Start continuous camera capture thread
        capture_thread = threading.Thread(

            target=capture_worker,

            args=(
                pipeline,
                align,
                depth_scale,
                K
            ),

            daemon=True

        )

        capture_thread.start()

        # Wait for first frame
        first_frame = wait_for_first_frame()

        if first_frame is None:
            return

        # Initial ROI selection
        anchor = initialize_anchor(
            first_frame,
            sift
        )

        bbox = anchor["bbox"]

        polygon = None

        status = "INITIALIZED"

        tracking_info = {
            "reason": "ANCHOR_INITIALIZED",
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0
        }

        paused = False

        process_interval = 1.0 / PROCESS_HZ

        last_process_time = 0.0

        last_processed_sequence = -1

        fps_history = deque(maxlen=20)

        last_fps_time = time.monotonic()

        process_fps = 0.0

        print()
        print("==========================================")
        print(" RealSense D435 + SIFT ROI Tracker")
        print("==========================================")
        print(" Q : Quit")
        print(" R : Reset ROI")
        print(" P : Pause / Resume")
        print("==========================================")
        print()

        while not stop_event.is_set():

            loop_start = time.monotonic()

            # Keyboard
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("[INFO] Quit requested")
                break

            if key == ord("p"):

                paused = not paused

                if paused:
                    print("[INFO] SIFT tracking PAUSED")
                else:
                    print("[INFO] SIFT tracking RESUMED")

            frame = get_latest_frame()

            if frame is None:

                if capture_error:
                    raise RuntimeError(capture_error)

                time.sleep(0.005)
                continue

            # Avoid processing the same camera frame repeatedly
            if frame["sequence"] == last_processed_sequence:

                time.sleep(0.002)
                continue

            now = time.monotonic()

            if now - last_process_time < process_interval:

                time.sleep(0.001)
                continue

            last_process_time = now

            last_processed_sequence = frame["sequence"]

            # Publish RGB / Depth / K
            publish_frame_atomic(frame)

            # Update processing FPS
            current_fps_time = time.monotonic()

            dt = current_fps_time - last_fps_time

            if dt > 0:

                fps_history.append(
                    1.0 / dt
                )

                process_fps = float(
                    np.mean(fps_history)
                )

            last_fps_time = current_fps_time

            # ------------------------------------------------
            # RESET ROI
            # ------------------------------------------------

            if key == ord("r"):

                print("[INFO] ROI reset requested")

                try:

                    new_anchor = initialize_anchor(
                        frame,
                        sift
                    )

                    anchor = new_anchor

                    bbox = anchor["bbox"]

                    polygon = None

                    status = "INITIALIZED"

                    tracking_info = {
                        "reason": "ANCHOR_RESET",
                        "good_matches": 0,
                        "inliers": 0,
                        "inlier_ratio": 0.0
                    }

                except Exception as e:

                    print("[WARNING] ROI reset cancelled:", e)

                    # Keep previous anchor and bbox

            # ------------------------------------------------
            # PAUSED MODE
            # ------------------------------------------------

            if paused:

                status = "PAUSED"

                depth_info = get_depth_info(
                    frame["depth_mm"],
                    bbox
                )

            # ------------------------------------------------
            # NORMAL SIFT TRACKING
            # ------------------------------------------------

            else:

                tracking_result = track_sift(
                    frame,
                    anchor,
                    sift
                )

                tracking_info = tracking_result["info"]

                if tracking_result["accepted"]:

                    bbox = tracking_result["bbox"]

                    polygon = tracking_result["polygon"]

                    status = "TRACKING"

                else:

                    # Freeze the last accepted bbox
                    # Do not display an old polygon as current
                    polygon = None

                    status = "LOST"

                depth_info = get_depth_info(
                    frame["depth_mm"],
                    bbox
                )

            # ------------------------------------------------
            # DRAW OVERLAY
            # ------------------------------------------------

            overlay = draw_overlay(

                frame,

                bbox,

                polygon,

                status,

                tracking_info,

                depth_info,

                process_fps

            )

            cv2.imshow(
                "RealSense D435 - SIFT ROI Tracker",
                overlay
            )

            # Save overlay
            cv2.imwrite(
                str(OVERLAY_PATH),
                overlay
            )

            # Save JSON
            save_result(

                frame,

                bbox,

                polygon,

                status,

                tracking_info,

                depth_info

            )

            # Console diagnostics
            print(

                f"[{frame['sequence']:06d}] "

                f"{status:12s} "

                f"bbox={bbox} "

                f"matches={tracking_info.get('good_matches', 0)} "

                f"inliers={tracking_info.get('inliers', 0)} "

                f"ratio={tracking_info.get('inlier_ratio', 0.0):.2f} "

                f"depth={depth_info.get('median_mm', 0):.0f}mm "

                f"FPS={process_fps:.1f}"

            )

            # Keep loop responsive
            elapsed = time.monotonic() - loop_start

            if elapsed < 0.001:
                time.sleep(0.001)

    except KeyboardInterrupt:

        print("\n[INFO] Keyboard interrupt")

    except Exception as e:

        print("\n[ERROR]", e)

        traceback.print_exc()

    finally:

        print("[INFO] Shutting down...")

        stop_event.set()

        if capture_thread is not None:

            capture_thread.join(timeout=3.0)

        if pipeline is not None:

            try:

                pipeline.stop()

            except Exception:
                pass

        try:

            if TEMP_FRAME_PATH.exists():
                TEMP_FRAME_PATH.unlink()

        except Exception:
            pass

        cv2.destroyAllWindows()

        print("[INFO] Shutdown complete")


# ============================================================
# 19. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
