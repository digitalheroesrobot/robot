#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Lossless RGB-D recorder for Intel RealSense D435.

Captures 640x480 color/depth at 30 FPS, aligns depth to color,
stores RGB pixels and aligned Z16 depth as lossless PNG files,
and records frame/timestamp/camera calibration metadata.
"""

import csv
import json
import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


# Keep these settings identical to megapose_realsense_integrated.py
ROOT = Path.home() / "megapose6d_cpu"
RECORDINGS_DIR = ROOT / "recordings"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
WARMUP_FRAMES = 30
CAMERA_SERIAL = None  # Set a serial string to select a specific camera.
QUEUE_CAPACITY = 300  # 10 seconds of queued frames at 30 FPS.


def write_json(path, data):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    temp_path.replace(path)


def device_info(device, key):
    try:
        info_key = getattr(rs.camera_info, key)
        if device.supports(info_key):
            return device.get_info(info_key)
    except Exception:
        pass
    return None


def make_session_dir():
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = RECORDINGS_DIR / f"session_{stamp}"
    session = base
    suffix = 1
    while session.exists():
        session = RECORDINGS_DIR / f"{base.name}_{suffix:02d}"
        suffix += 1
    (session / "rgb").mkdir(parents=True)
    (session / "depth").mkdir(parents=True)
    return session


def main():
    session_dir = make_session_dir()
    rgb_dir = session_dir / "rgb"
    depth_dir = session_dir / "depth"
    events_path = session_dir / "capture_events.jsonl"
    events_lock = threading.Lock()

    counts = {
        "frames_received": 0,
        "frames_saved": 0,
        "frames_dropped_queue_full": 0,
        "writer_errors": 0,
    }
    counts_lock = threading.Lock()
    frame_queue = queue.Queue(maxsize=QUEUE_CAPACITY)
    writer_stop = object()
    writer_fatal_errors = []

    def log_event(event):
        event["host_timestamp"] = time.time()
        with events_lock:
            with events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def writer_worker():
        csv_path = session_dir / "frame_index.csv"
        try:
            with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                fields = [
                    "sequence", "camera_frame_number", "depth_frame_number",
                    "host_timestamp", "host_monotonic", "camera_timestamp_ms",
                    "depth_camera_timestamp_ms", "camera_timestamp_domain",
                    "rgb_file", "depth_file", "depth_scale_m_per_unit",
                ]
                writer = csv.DictWriter(csv_file, fieldnames=fields)
                writer.writeheader()

                while True:
                    item = frame_queue.get()
                    try:
                        if item is writer_stop:
                            break

                        seq = item["sequence"]
                        filename = f"{seq:08d}.png"
                        rgb_path = rgb_dir / filename
                        depth_path = depth_dir / filename

                        # PNG stores the same RGB pixel values; OpenCV's
                        # encoder expects BGR input.
                        rgb_bgr = cv2.cvtColor(item["rgb"], cv2.COLOR_RGB2BGR)
                        ok_rgb = cv2.imwrite(str(rgb_path), rgb_bgr)
                        ok_depth = cv2.imwrite(str(depth_path), item["depth_raw"])
                        if not ok_rgb or not ok_depth:
                            raise IOError(f"PNG write failed for sequence {seq}")

                        writer.writerow({
                            "sequence": seq,
                            "camera_frame_number": item["camera_frame_number"],
                            "depth_frame_number": item["depth_frame_number"],
                            "host_timestamp": item["host_timestamp"],
                            "host_monotonic": item["host_monotonic"],
                            "camera_timestamp_ms": item["camera_timestamp_ms"],
                            "depth_camera_timestamp_ms": item["depth_camera_timestamp_ms"],
                            "camera_timestamp_domain": item["camera_timestamp_domain"],
                            "rgb_file": f"rgb/{filename}",
                            "depth_file": f"depth/{filename}",
                            "depth_scale_m_per_unit": item["depth_scale"],
                        })

                        with counts_lock:
                            counts["frames_saved"] += 1
                        if seq % 30 == 0:
                            csv_file.flush()

                    except Exception as exc:
                        with counts_lock:
                            counts["writer_errors"] += 1
                        log_event({
                            "event": "writer_error",
                            "sequence": item.get("sequence"),
                            "error": str(exc),
                        })
                    finally:
                        frame_queue.task_done()

                csv_file.flush()

        except Exception as exc:
            writer_fatal_errors.append(str(exc))
            log_event({
                "event": "writer_thread_fatal",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

    writer_thread = threading.Thread(
        target=writer_worker, name="rgbd-png-writer", daemon=True
    )
    writer_thread.start()

    pipeline = rs.pipeline()
    config = rs.config()
    if CAMERA_SERIAL:
        config.enable_device(CAMERA_SERIAL)
    config.enable_stream(
        rs.stream.color, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.bgr8, CAMERA_FPS
    )
    config.enable_stream(
        rs.stream.depth, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.z16, CAMERA_FPS
    )

    started = False
    received_sequence = 0
    started_host_time = time.time()

    print(f"[RECORDER] Session: {session_dir}")
    print("[RECORDER] Starting RealSense. Press Ctrl+C or q in the preview window to stop.")

    try:
        profile = pipeline.start(config)
        started = True

        align = rs.align(rs.stream.color)
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())

        color_profile = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile()
        intr = color_profile.get_intrinsics()

        K = np.array([
            [intr.fx, 0.0, intr.ppx],
            [0.0, intr.fy, intr.ppy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        camera_info = {
            "camera_name": device_info(device, "name"),
            "camera_serial": device_info(device, "serial_number"),
            "camera_firmware": device_info(device, "firmware_version"),
            "camera_product_line": device_info(device, "product_line"),
            "color": {
                "width": intr.width,
                "height": intr.height,
                "fps_requested": CAMERA_FPS,
                "sensor_format": "BGR8",
                "png_pixel_order": "RGB",
                "intrinsics_matrix_K": K.tolist(),
                "fx": intr.fx,
                "fy": intr.fy,
                "cx": intr.ppx,
                "cy": intr.ppy,
                "distortion_model": str(intr.model),
                "distortion_coefficients": list(intr.coeffs),
            },
            "depth": {
                "width": CAMERA_WIDTH,
                "height": CAMERA_HEIGHT,
                "fps_requested": CAMERA_FPS,
                "sensor_format": "Z16",
                "saved_format": "16-bit PNG, aligned to color",
                "depth_scale_m_per_unit": depth_scale,
            },
            "alignment": "depth aligned to color",
        }
        write_json(session_dir / "camera_info.json", camera_info)

        write_json(session_dir / "session_info.json", {
            "session_name": session_dir.name,
            "created_local": datetime.now().astimezone().isoformat(),
            "host_started_timestamp": started_host_time,
            "requested_width": CAMERA_WIDTH,
            "requested_height": CAMERA_HEIGHT,
            "requested_fps": CAMERA_FPS,
            "warmup_frames": WARMUP_FRAMES,
            "queue_capacity_frames": QUEUE_CAPACITY,
            "rgb_storage": "lossless PNG, RGB pixel values",
            "depth_storage": "lossless 16-bit PNG, aligned Z16 values",
            "timestamp_note": (
                "host_timestamp is time.time(); RealSense frame timestamps "
                "are stored separately in milliseconds with timestamp domain"
            ),
        })

        print(
            f"[RECORDER] Camera: {camera_info['camera_name']} / "
            f"serial {camera_info['camera_serial']}"
        )
        print(f"[RECORDER] Depth scale: {depth_scale} m/unit")
        print(f"[RECORDER] Warming up ({WARMUP_FRAMES} frames)...")
        for _ in range(WARMUP_FRAMES):
            pipeline.wait_for_frames(timeout_ms=5000)

        print("[RECORDER] Recording. RGB preview window is open; press q there or Ctrl+C to stop.")
        preview_name = "RealSense RGB Preview"
        cv2.namedWindow(preview_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_name, 960, 720)

        while True:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                log_event({"event": "invalid_aligned_frame"})
                continue

            color_bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())

            if color_bgr.shape[:2] != depth_raw.shape[:2]:
                log_event({
                    "event": "rgb_depth_shape_mismatch",
                    "rgb_shape": list(color_bgr.shape),
                    "depth_shape": list(depth_raw.shape),
                })
                continue

            received_sequence += 1
            host_timestamp = time.time()
            item = {
                "sequence": received_sequence,
                "camera_frame_number": int(color_frame.get_frame_number()),
                "depth_frame_number": int(depth_frame.get_frame_number()),
                "host_timestamp": host_timestamp,
                "host_monotonic": time.monotonic(),
                "camera_timestamp_ms": float(color_frame.get_timestamp()),
                "depth_camera_timestamp_ms": float(depth_frame.get_timestamp()),
                "camera_timestamp_domain": str(
                    color_frame.get_frame_timestamp_domain()
                ),
                "rgb": cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB),
                "depth_raw": depth_raw.copy(),
                "depth_scale": depth_scale,
            }

            with counts_lock:
                counts["frames_received"] += 1

            try:
                frame_queue.put_nowait(item)
            except queue.Full:
                with counts_lock:
                    counts["frames_dropped_queue_full"] += 1
                log_event({
                    "event": "frame_dropped_queue_full",
                    "sequence": received_sequence,
                    "camera_frame_number": item["camera_frame_number"],
                    "host_timestamp": host_timestamp,
                })

            # Display the live RGB stream in its own window. This uses the
            # already-captured frame; it does not open the camera again.
            cv2.imshow(preview_name, color_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("[RECORDER] Stop requested from RGB preview window.")
                break

            if received_sequence % 300 == 0:
                with counts_lock:
                    saved = counts["frames_saved"]
                    dropped = counts["frames_dropped_queue_full"]
                print(
                    f"[RECORDER] received={received_sequence}, "
                    f"saved={saved}, queue_dropped={dropped}"
                )

    except KeyboardInterrupt:
        print("\n[RECORDER] Stop requested by user.")

    except Exception as exc:
        log_event({
            "event": "capture_error",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        print(f"[ERROR] Capture failed: {exc}")
        traceback.print_exc()

    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        if started:
            try:
                pipeline.stop()
            except Exception:
                pass

        # Wait for queued frames to be written before stopping the writer.
        if writer_thread.is_alive():
            while True:
                try:
                    frame_queue.put(writer_stop, timeout=1.0)
                    break
                except queue.Full:
                    if not writer_thread.is_alive():
                        break

        writer_thread.join()

        with counts_lock:
            final_counts = dict(counts)

        summary = {
            "session_name": session_dir.name,
            "finished_local": datetime.now().astimezone().isoformat(),
            **final_counts,
            "frames_not_saved_total": (
                final_counts["frames_received"] - final_counts["frames_saved"]
            ),
            "writer_fatal_errors": writer_fatal_errors,
            "last_received_sequence": received_sequence,
        }
        write_json(session_dir / "summary.json", summary)

        print("[RECORDER] Finished.")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[RECORDER] Data directory: {session_dir}")


if __name__ == "__main__":
    main()
