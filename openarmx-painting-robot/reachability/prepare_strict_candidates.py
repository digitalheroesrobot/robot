#!/usr/bin/env python3
"""Build 10 cm Cartesian candidates and 24 spray-axis orientations from a legacy map.

The legacy map is used only as a conservative workspace prefilter. Every retained
candidate is subsequently re-tested by MoveIt; no legacy voxel is copied through.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROBOTS = ("robot1", "robot2", "robot3")


def quaternion_from_matrix(matrix: np.ndarray) -> list[float]:
    m = matrix
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [ (m[2, 1] - m[1, 2]) / s,
              (m[0, 2] - m[2, 0]) / s,
              (m[1, 0] - m[0, 1]) / s, 0.25 * s ]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s,
             (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s,
             (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
             0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return q.tolist()


def orientation_for_nozzle_axis(axis: np.ndarray) -> list[float]:
    """Return a rotation whose local -Z nozzle axis points along axis."""
    z_axis = -axis / np.linalg.norm(axis)
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, z_axis))) > 0.90:
        reference = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return quaternion_from_matrix(np.column_stack((x_axis, y_axis, z_axis)))


def make_orientations(count: int, max_tilt_rad: float) -> list[dict]:
    """Uniformly sample spray axes over the sphere; tilt is represented explicitly."""
    result = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        azimuth = golden * i
        axis = np.array([radius * math.cos(azimuth), radius * math.sin(azimuth), z])
        normal = -axis
        result.append({
            "orientation_xyzw": orientation_for_nozzle_axis(axis),
            "surface_normal": normal.tolist(),
        })
    return result


def load_map(path: Path, robot: str) -> tuple[np.ndarray, str]:
    with np.load(path, allow_pickle=False) as data:
        indices = np.asarray(data["voxel_indices"], dtype=np.int32)
        origin = np.asarray(data["origin"], dtype=np.float64)
        voxel_size = float(data["voxel_size"])
        metadata = json.loads(str(data["metadata_json"].item()))
    if metadata.get("robot") != robot or indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError(f"Invalid or mismatched legacy map: {path}")
    if origin.shape != (3,) or not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError(f"Invalid map origin/voxel size: {path}")
    centers = origin + (indices.astype(np.float64) + 0.5) * voxel_size
    return centers, str(metadata["base_frame"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--profile-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spacing", type=float, default=0.10)
    parser.add_argument("--prefilter-radius", type=float, default=0.10)
    parser.add_argument("--orientation-count", type=int, default=24)
    args = parser.parse_args()
    if args.spacing != 0.10 or args.orientation_count != 24:
        parser.error("Strict sampling requires exactly 0.10 m spacing and 24 orientations.")
    if args.prefilter_radius < args.spacing * 0.5:
        parser.error("--prefilter-radius must be at least half the grid spacing")

    profile = json.loads(args.profile_json.read_text(encoding="utf-8"))
    profiles = profile.get("profiles", [])
    active_name = str(profile.get("active_profile", ""))
    active = next((item for item in profiles if item.get("name") == active_name), None)
    if active is None:
        raise RuntimeError("Active sprayer profile was not found.")
    standoff = float(active.get("standoff_mm", 0.0)) / 1000.0
    if not math.isfinite(standoff) or standoff <= 0.0:
        raise RuntimeError("Active sprayer standoff must be a positive finite value.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "spacing_m": args.spacing,
              "orientation_count": 24, "sprayer_profile": active_name,
              "standoff_m": standoff, "robots": {}}
    for robot in ROBOTS:
        source = args.map_dir / f"{robot}_position_map.npz"
        centers, base_frame = load_map(source, robot)
        tree = cKDTree(centers)
        low = np.ceil(centers.min(axis=0) / args.spacing) * args.spacing
        high = np.floor(centers.max(axis=0) / args.spacing) * args.spacing
        axes = [np.arange(low[i], high[i] + args.spacing * 0.25, args.spacing) for i in range(3)]
        orientations = make_orientations(24, math.radians(15.0))
        candidates = []
        # Snake traversal minimizes artificial jumps between adjacent grid rows.
        for ix, x in enumerate(axes[0]):
            y_values = axes[1] if ix % 2 == 0 else axes[1][::-1]
            for iy, y in enumerate(y_values):
                z_values = axes[2] if (ix + iy) % 2 == 0 else axes[2][::-1]
                for z in z_values:
                    point = np.asarray([x, y, z], dtype=np.float64)
                    distance, _ = tree.query(point, k=1)
                    if float(distance) > args.prefilter_radius:
                        continue
                    poses = []
                    for item in orientations:
                        normal = np.asarray(item["surface_normal"], dtype=np.float64)
                        surface_point = point - normal * standoff
                        poses.append({
                            "orientation_xyzw": item["orientation_xyzw"],
                            "position_m": point.tolist(),
                        })
                    # surface normal and point are orientation-dependent; the
                    # validator merges these fields into each pose before IK.
                    per_pose = []
                    for pose, orientation in zip(poses, orientations):
                        normal = orientation["surface_normal"]
                        per_pose.append({
                            "orientation_xyzw": pose["orientation_xyzw"],
                            "surface_normal": normal,
                            "surface_point_m": (point - np.asarray(normal) * standoff).tolist(),
                        })
                    candidates.append({
                        "position_m": point.tolist(),
                        "orientations": per_pose,
                        "standoff_m": standoff,
                        "max_spray_axis_error_rad": math.radians(15.0),
                        "max_standoff_error_m": 0.005,
                    })
        if not candidates:
            raise RuntimeError(f"{robot}: 10 cm grid produced no candidates; no map will be replaced.")
        output = args.output_dir / f"{robot}_surface_candidates.json"
        output.write_text(json.dumps({
            "schema_version": 1, "robot": robot, "base_frame": base_frame,
            "source_map": str(source), "source_map_is_prefilter_only": True,
            "candidates": candidates,
        }, separators=(",", ":")), encoding="utf-8")
        report["robots"][robot] = {
            "candidate_count": len(candidates), "orientation_tests": len(candidates) * 24,
            "base_frame": base_frame, "candidate_file": str(output),
        }
    (args.output_dir / "candidate_generation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
