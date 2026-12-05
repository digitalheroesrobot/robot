#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Replay a recorded RealSense RGB-D session.

The reusable RGBDReplaySource returns the same core frame dictionary as the
live get_latest_frame() path in megapose_realsense_integrated.py.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


class RGBDReplaySource:
    """Frame source for a recorded RGB-D session."""

    def __init__(self, session_dir):
        self.session_dir = Path(session_dir).expanduser().resolve()
        if not self.session_dir.is_dir():
            raise FileNotFoundError(f"Session directory not found: {self.session_dir}")

        camera_info_path = self.session_dir / "camera_info.json"
        index_path = self.session_dir / "frame_index.csv"
        if not camera_info_path.is_file():
            raise FileNotFoundError(f"Missing metadata: {camera_info_path}")
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing frame index: {index_path}")

        with camera_info_path.open("r", encoding="utf-8") as f:
            self.camera_info = json.load(f)

        self.K = np.asarray(
            self.camera_info["color"]["intrinsics_matrix_K"], dtype=np.float64
        )
        if self.K.shape != (3, 3):
            raise ValueError(f"Invalid camera matrix shape: {self.K.shape}")

        with index_path.open("r", newline="", encoding="utf-8") as f:
            self.records = list(csv.DictReader(f))

        if not self.records:
            raise ValueError("The recording contains no indexed frames.")

        self.index = 0
        self._last_frame = None

    def __len__(self):
        return len(self.records)

    def read_frame(self, index=None):
        """Read a frame by zero-based index; does not alter playback position."""
        if index is None:
            index = self.index
        if index < 0 or index >= len(self.records):
            return None

        record = self.records[index]
        rgb_path = self.session_dir / record["rgb_file"]
        depth_path = self.session_dir / record["depth_file"]

        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if rgb_bgr is None:
            raise IOError(f"Could not read RGB image: {rgb_path}")
        if depth_raw is None:
            raise IOError(f"Could not read Depth image: {depth_path}")
        if depth_raw.dtype != np.uint16 or depth_raw.ndim != 2:
            raise ValueError(
                f"Expected 16-bit single-channel Depth, got "
                f"{depth_raw.dtype} {depth_raw.shape} at {depth_path}"
            )
        if rgb_bgr.shape[:2] != depth_raw.shape[:2]:
            raise ValueError(
                f"RGB/Depth size mismatch at sequence {record['sequence']}: "
                f"{rgb_bgr.shape[:2]} vs {depth_raw.shape[:2]}"
            )

        depth_scale = float(record["depth_scale_m_per_unit"])
        depth_mm = np.clip(
            depth_raw.astype(np.float32) * depth_scale * 1000.0,
            0.0,
            65535.0,
        ).astype(np.uint16)

        frame = {
            "rgb": cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB),
            "depth_mm": depth_mm,
            "K": self.K.copy(),
            "sequence": int(record["sequence"]),
            "camera_frame_number": int(record["camera_frame_number"]),
            "timestamp": float(record["host_timestamp"]),
            "sensor_depth_scale": depth_scale,
        }
        self._last_frame = frame
        return frame

    def get_latest_frame(self):
        """Return the next recorded frame, then advance the read position."""
        frame = self.read_frame(self.index)
        if frame is not None:
            self.index += 1
        return frame

    def seek(self, index):
        """Set the next frame position using a zero-based index."""
        self.index = max(0, min(int(index), len(self.records) - 1))
        return self.index

    def seek_sequence(self, sequence):
        """Set the next frame position to the closest recorded sequence."""
        target = int(sequence)
        sequences = [int(row["sequence"]) for row in self.records]
        lo, hi = 0, len(sequences)
        while lo < hi:
            mid = (lo + hi) // 2
            if sequences[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        if lo >= len(sequences):
            lo = len(sequences) - 1
        elif lo > 0 and abs(sequences[lo - 1] - target) <= abs(sequences[lo] - target):
            lo -= 1
        return self.seek(lo)


def find_latest_session(recordings_dir):
    sessions = [
        p for p in Path(recordings_dir).expanduser().glob("session_*")
        if p.is_dir() and (p / "frame_index.csv").is_file()
    ]
    if not sessions:
        raise FileNotFoundError(f"No recorded sessions found in {recordings_dir}")
    return max(sessions, key=lambda p: p.stat().st_mtime)


def run_viewer(session_dir):
    source = RGBDReplaySource(session_dir)
    fps = 30.0
    speed = 1.0
    playing = True
    index = 0
    last_shown = None
    next_due = time.monotonic()
    window = "RGB-D Recording Replay (RGB preview)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)

    print(f"[REPLAY] Session: {source.session_dir}")
    print(f"[REPLAY] Frames: {len(source)}")
    print("[REPLAY] Keys: space=play/pause, n/right=next, b/left=previous,")
    print("               +/-=speed, home=first, end=last, q/ESC=quit")

    try:
        while True:
            now = time.monotonic()
            if playing and index < len(source) and now >= next_due:
                frame = source.read_frame(index)
                if frame is None:
                    break

                rgb = frame["rgb"]
                display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                state = "PLAY" if playing else "PAUSE"
                text = (
                    f"{state}  frame {index + 1}/{len(source)}"
                    f"  seq={frame['sequence']}  speed={speed:.2f}x"
                )
                cv2.putText(
                    display, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (0, 255, 0), 2, cv2.LINE_AA
                )
                cv2.imshow(window, display)
                last_shown = index

                if index + 1 < len(source):
                    current_ts = float(source.records[index]["host_timestamp"])
                    next_ts = float(source.records[index + 1]["host_timestamp"])
                    interval = next_ts - current_ts
                    if not np.isfinite(interval) or interval <= 0 or interval > 1.0:
                        interval = 1.0 / fps
                    interval = max(1.0 / 120.0, min(interval, 0.25))
                else:
                    interval = 1.0 / fps
                next_due = now + interval / speed
                index += 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                playing = not playing
                next_due = time.monotonic()
            elif key == ord("n"):
                # 'n' is the portable next-frame key; arrow-key codes vary by OS.
                playing = False
                index = min(index if last_shown is None else last_shown + 1, len(source) - 1)
                frame = source.read_frame(index)
                if frame is not None:
                    disp = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
                    cv2.putText(
                        disp, f"PAUSE  frame {index + 1}/{len(source)}"
                        f"  seq={frame['sequence']}  speed={speed:.2f}x",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (0, 255, 0), 2, cv2.LINE_AA
                    )
                    cv2.imshow(window, disp)
                    last_shown = index
                    index = min(index + 1, len(source) - 1)
            elif key in (ord("b"), 81):
                playing = False
                index = max(0, (last_shown if last_shown is not None else index) - 1)
                frame = source.read_frame(index)
                if frame is not None:
                    disp = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
                    cv2.putText(
                        disp, f"PAUSE  frame {index + 1}/{len(source)}"
                        f"  seq={frame['sequence']}  speed={speed:.2f}x",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (0, 255, 0), 2, cv2.LINE_AA
                    )
                    cv2.imshow(window, disp)
                    last_shown = index
            elif key in (ord("+"), ord("=")):
                speed = min(8.0, speed * 1.25)
                next_due = time.monotonic()
            elif key in (ord("-"), ord("_")):
                speed = max(0.1, speed / 1.25)
                next_due = time.monotonic()
            elif key == 36:  # Home on many OpenCV backends
                playing = False
                index = 0
                frame = source.read_frame(index)
                if frame is not None:
                    disp = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
                    cv2.imshow(window, disp)
                    last_shown = index
                    index = min(index + 1, len(source) - 1)
                next_due = time.monotonic()
            elif key == 35:  # End on many OpenCV backends
                playing = False
                index = len(source) - 1
                frame = source.read_frame(index)
                if frame is not None:
                    disp = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
                    cv2.imshow(window, disp)
                    last_shown = index
                index = len(source) - 1

            if index >= len(source) and playing:
                playing = False
                index = len(source) - 1

    finally:
        cv2.destroyAllWindows()

    print("[REPLAY] Viewer closed.")


def main():
    parser = argparse.ArgumentParser(
        description="Replay a recorded RGB-D session with frame controls."
    )
    parser.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Recording session directory. Defaults to the newest session.",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=Path.home() / "megapose6d_cpu" / "recordings",
        help="Directory containing session_* folders.",
    )
    args = parser.parse_args()

    session_dir = args.session or find_latest_session(args.recordings_dir)
    run_viewer(session_dir)


if __name__ == "__main__":
    main()
