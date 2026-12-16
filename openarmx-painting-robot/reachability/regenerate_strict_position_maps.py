#!/usr/bin/env python3
"""Regenerate all three 5 mm position maps from geometric candidate filtering.

No MoveIt, ROS service, IK, FK, collision, Jacobian, or trajectory validation
is performed. Existing maps are used only as conservative spatial prefilters.
All three outputs are staged and verified before any active map is replaced.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROBOTS = ("robot1", "robot2", "robot3")
TCP_LINKS = {
    "robot1": "openarmx_left_hand_tcp",
    "robot2": "openarmx_robot2_left_hand_tcp",
    "robot3": "openarmx_robot3_left_hand_tcp",
}


def _load_candidate_map(candidate_path: Path, robot: str, voxel_size: float):
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    if payload.get("robot") != robot:
        raise RuntimeError(f"{robot}: candidate robot identity mismatch")
    base_frame = payload.get("base_frame")
    if not isinstance(base_frame, str) or not base_frame:
        raise RuntimeError(f"{robot}: missing base_frame")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError(f"{robot}: no geometric candidates were generated")
    points = []
    for index, candidate in enumerate(candidates):
        position = np.asarray(candidate.get("position_m"), dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise RuntimeError(f"{robot}: invalid position at candidate {index}")
        standoff = float(candidate.get("standoff_m", float("nan")))
        if not math.isfinite(standoff) or standoff <= 0.0:
            raise RuntimeError(f"{robot}: invalid standoff at candidate {index}")
        orientations = candidate.get("orientations")
        if not isinstance(orientations, list) or len(orientations) != 24:
            raise RuntimeError(f"{robot}: candidate {index} must contain 24 generated orientation samples")
        points.append(position)

    points = np.asarray(points, dtype=np.float64)
    origin = np.floor(points.min(axis=0) / voxel_size) * voxel_size
    indices = np.floor((points - origin) / voxel_size).astype(np.int32)
    occupied, counts = np.unique(indices, axis=0, return_counts=True)
    metadata = {
        "schema_version": 1,
        "robot": robot,
        "base_frame": base_frame,
        "tcp_link": TCP_LINKS[robot],
        "voxel_size_m": float(voxel_size),
        "sample_method": "10cm_cartesian_grid_prefiltered_by_existing_position_map",
        "candidate_position_count": int(len(points)),
        "orientation_samples_per_position": 24,
        "orientation_samples_generated_not_validated": True,
        "active_sprayer_profile": payload.get("sprayer_profile"),
        "standoff_m": float(payload.get("standoff_m", 0.0)),
        "source_map_is_prefilter_only": True,
        "position_only": True,
        "orientation_checked": False,
        "ik_checked": False,
        "fk_checked": False,
        "joint_limits_checked": False,
        "singularity_checked": False,
        "collision_checked": False,
        "path_continuity_checked": False,
        "moveit_validation_performed": False,
        "interpretation": (
            "Geometric candidate-position map only. Positions are sampled on a 0.10 m "
            "grid and retained when within the configured prefilter radius of an occupied "
            "voxel in the previous map. The 24 spray-axis orientations are generated as "
            "candidate directions but are not tested for robot reachability. This map is "
            "not proof of IK reachability or paintability."
        ),
    }
    return {
        "voxel_indices": occupied.astype(np.int32),
        "sample_counts": counts.astype(np.uint32),
        "origin": origin.astype(np.float64),
        "voxel_size": np.asarray(voxel_size, dtype=np.float64),
        "bounds_min": points.min(axis=0),
        "bounds_max": points.max(axis=0),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }, metadata


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-dir", type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps_5mm")
    parser.add_argument("--profile-json", type=Path, default=root / "config/sprayer_profiles.json")
    parser.add_argument("--candidate-dir", type=Path, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    args = parser.parse_args()
    if not math.isfinite(args.voxel_size) or not 0.002 <= args.voxel_size <= 0.10:
        parser.error("--voxel-size must be between 0.002 and 0.10 meters")

    map_dir = args.map_dir.expanduser().resolve()
    candidate_dir = (args.candidate_dir or map_dir / "strict_candidates").expanduser().resolve()
    candidate_dir.mkdir(parents=True, exist_ok=True)
    active_maps = {robot: map_dir / f"{robot}_position_map.npz" for robot in ROBOTS}
    missing = [str(path) for path in active_maps.values() if not path.is_file()]
    if missing:
        raise RuntimeError("All three existing maps are required as spatial prefilters: " + ", ".join(missing))
    profile_json = args.profile_json.expanduser().resolve()
    if not profile_json.is_file():
        raise FileNotFoundError(f"Active sprayer profile JSON not found: {profile_json}")

    # Generate geometric candidates only. This stage has no ROS or MoveIt dependency.
    import subprocess
    import sys
    prepare = root / "reachability/prepare_strict_candidates.py"
    subprocess.run([
        sys.executable, str(prepare),
        "--map-dir", str(map_dir),
        "--profile-json", str(profile_json),
        "--output-dir", str(candidate_dir),
        "--spacing", "0.10",
        "--orientation-count", "24",
    ], check=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staged = {}
    reports = {}
    for robot in ROBOTS:
        candidate_path = candidate_dir / f"{robot}_surface_candidates.json"
        arrays, metadata = _load_candidate_map(candidate_path, robot, args.voxel_size)
        temp_npz = map_dir / f".{robot}.{stamp}.staged.npz"
        np.savez_compressed(temp_npz, **arrays)
        with np.load(temp_npz, allow_pickle=False) as check:
            saved_metadata = json.loads(str(check["metadata_json"].item()))
            if saved_metadata.get("robot") != robot or saved_metadata.get("moveit_validation_performed") is not False:
                raise RuntimeError(f"{robot}: staged map metadata verification failed")
            voxel_count = int(len(check["voxel_indices"]))
            if voxel_count <= 0:
                raise RuntimeError(f"{robot}: staged map contains no occupied voxels")
        staged[robot] = temp_npz
        reports[robot] = {
            "candidate_positions": metadata["candidate_position_count"],
            "orientation_samples_generated": metadata["candidate_position_count"] * 24,
            "occupied_voxels": voxel_count,
            "candidate_file": str(candidate_path),
            "staged_npz": str(temp_npz),
        }

    # Back up every original map before replacing any active map.
    backup_dir = map_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backups = {}
    for robot, target in active_maps.items():
        backup = backup_dir / f"{target.name}.{stamp}.bak"
        shutil.copy2(target, backup)
        backups[robot] = backup

    replaced = []
    try:
        for robot in ROBOTS:
            os.replace(staged[robot], active_maps[robot])
            replaced.append(robot)
    except Exception:
        for robot in reversed(replaced):
            shutil.copy2(backups[robot], active_maps[robot])
        raise

    summary = {
        "schema_version": 1,
        "generated_at_utc": stamp,
        "map_dir": str(map_dir),
        "map_type": "geometric_position_candidates_only",
        "moveit_validation_performed": False,
        "grid_spacing_m": 0.10,
        "orientation_samples_per_position": 24,
        "orientation_samples_validated": False,
        "voxel_size_m": args.voxel_size,
        "backups": {robot: str(backups[robot]) for robot in ROBOTS},
        "robots": reports,
        "limitations": [
            "No MoveIt IK or FK validation",
            "No joint-limit or singularity validation",
            "No collision checking",
            "No trajectory continuity, velocity, or acceleration validation",
            "No proof that generated orientation samples are achievable",
        ],
    }
    report_path = map_dir / f"geometric_regeneration_report_{stamp}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
