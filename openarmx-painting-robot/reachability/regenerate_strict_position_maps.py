#!/usr/bin/env python3
"""Regenerate all three active 5 mm NPZ maps from strict MoveIt validation.

All three maps are staged and verified before any active map is replaced.
The legacy maps are used only to bound/filter 10 cm candidate positions.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROBOTS = ("robot1", "robot2", "robot3")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-dir", type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps_5mm")
    parser.add_argument("--profile-json", type=Path, default=root / "config/sprayer_profiles.json")
    parser.add_argument("--candidate-dir", type=Path, default=None)
    parser.add_argument("--sample-period", type=float, required=True,
        help="Seconds per 10 cm Cartesian sample, derived from the active painting speed.")
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--nozzle-axis-local", type=float, nargs=3, default=[0.0, 0.0, -1.0])
    parser.add_argument("--characteristic-length", type=float, default=0.10)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--acceleration-limit-fallback", type=float, default=1.0,
        help="Conservative validation-only cap in rad/s^2 when MoveIt acceleration limits are disabled; not a hardware specification.")
    args = parser.parse_args()
    if args.sample_period <= 0 or args.timeout <= 0 or args.voxel_size <= 0:
        parser.error("sample-period, timeout, and voxel-size must be positive")

    map_dir = args.map_dir.expanduser().resolve()
    candidate_dir = (args.candidate_dir or map_dir / "strict_candidates").expanduser().resolve()
    candidate_dir.mkdir(parents=True, exist_ok=True)
    active_maps = {robot: map_dir / f"{robot}_position_map.npz" for robot in ROBOTS}
    missing = [str(path) for path in active_maps.values() if not path.is_file()]
    if missing:
        raise RuntimeError("All three existing maps are required as candidate prefilters: " + ", ".join(missing))
    if not args.profile_json.is_file():
        raise FileNotFoundError(f"Active sprayer profile JSON not found: {args.profile_json}")

    prepare = root / "reachability/prepare_strict_candidates.py"
    validator = root / "reachability/moveit_paintability_validator.py"
    subprocess.run([
        sys.executable, str(prepare), "--map-dir", str(map_dir),
        "--profile-json", str(args.profile_json.expanduser().resolve()),
        "--output-dir", str(candidate_dir), "--spacing", "0.10",
        "--orientation-count", "24",
    ], check=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staged = {}
    reports = {}
    for robot in ROBOTS:
        temp_npz = map_dir / f".{robot}.{stamp}.staged.npz"
        result_json = candidate_dir / f"{robot}_strict_validation_{stamp}.json"
        candidate_json = candidate_dir / f"{robot}_surface_candidates.json"
        command = [
            sys.executable, str(validator),
            "--robot", robot,
            "--input-json", str(candidate_json),
            "--output-json", str(result_json),
            "--output-npz", str(temp_npz),
            "--voxel-size", str(args.voxel_size),
            "--timeout", str(args.timeout),
            "--characteristic-length", str(args.characteristic_length),
            "--sample-period", str(args.sample_period),
            "--acceleration-limit-fallback", str(args.acceleration_limit_fallback),
            "--nozzle-axis-local", *[str(value) for value in args.nozzle_axis_local],
        ]
        subprocess.run(command, check=True)
        if not temp_npz.is_file():
            raise RuntimeError(f"{robot}: validator did not create a staged NPZ")
        with np_load(temp_npz) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            if metadata.get("strict_validation") is not True or metadata.get("robot") != robot:
                raise RuntimeError(f"{robot}: staged NPZ failed strict metadata verification")
            voxel_count = int(len(data["voxel_indices"]))
            if voxel_count == 0:
                raise RuntimeError(f"{robot}: staged NPZ contains no voxels")
        result = json.loads(result_json.read_text(encoding="utf-8"))
        if int(result.get("accepted_count", 0)) <= 0:
            raise RuntimeError(f"{robot}: no candidate passed strict validation")
        staged[robot] = temp_npz
        reports[robot] = {
            "candidate_count": int(result["candidate_count"]),
            "accepted_count": int(result["accepted_count"]),
            "occupied_voxels": voxel_count,
            "result_json": str(result_json),
        }

    # Back up every original before replacing any active file.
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
        "strict_validation": True,
        "grid_spacing_m": 0.10,
        "orientation_samples_per_position": 24,
        "voxel_size_m": args.voxel_size,
        "acceleration_limit_fallback_rad_s2": args.acceleration_limit_fallback,
        "backups": {robot: str(backups[robot]) for robot in ROBOTS},
        "robots": reports,
    }
    report_path = map_dir / f"strict_regeneration_report_{stamp}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def np_load(path: Path):
    import numpy as np
    return np.load(path, allow_pickle=False)


if __name__ == "__main__":
    raise SystemExit(main())
