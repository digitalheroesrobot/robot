#!/usr/bin/env python3
"""Run coordinate transformation, then the existing ROS 2 / MoveIt script.

Run this from a terminal where ROS 2 and the OpenArmX workspace have
already been sourced. Extra arguments not recognized here are forwarded
to Reachability_Search.py.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from Config import (
    DEFAULT_FRAME,
    DEFAULT_INPUT_CSV,
    DEFAULT_POSITION,
    DEFAULT_REPORT_CSV,
    DEFAULT_RPY_DEG,
    DEFAULT_SEARCH_SCRIPT,
    DEFAULT_TRAJECTORY_CSV,
    DEFAULT_TRANSFORMED_CSV,
)
from Coordinate_Transform import coordinate_transform


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transform waypoint CSV and run OpenArmX reachability search."
    )
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT_CSV))
    parser.add_argument("--transformed-csv", default=str(DEFAULT_TRANSFORMED_CSV))
    parser.add_argument("--position", nargs=3, type=float, default=DEFAULT_POSITION,
                        metavar=("X", "Y", "Z"),
                        help="Product-frame origin expressed in the Robot1 base frame, meters.")
    parser.add_argument("--rpy-deg", nargs=3, type=float, default=DEFAULT_RPY_DEG,
                        metavar=("ROLL", "PITCH", "YAW"),
                        help="Product-frame orientation in the Robot1 base frame, degrees.")
    parser.add_argument("--frame", default=DEFAULT_FRAME,
                        help="MoveIt planning frame corresponding to Robot1 base (currently named 'world').")
    parser.add_argument("--search-script", default=str(DEFAULT_SEARCH_SCRIPT))
    parser.add_argument("--report-csv", default=str(DEFAULT_REPORT_CSV))
    parser.add_argument("--trajectory-csv", default=str(DEFAULT_TRAJECTORY_CSV))
    parser.add_argument("--resume", choices=("true", "false"), default="false")
    # Unknown options are passed through to the reachability script.
    return parser.parse_known_args()


def main():
    args, extra_search_args = parse_args()

    search_script = Path(args.search_script).expanduser().resolve()
    if not search_script.is_file():
        raise FileNotFoundError(
            f"Reachability script not found: {search_script}\n"
            "Save the second, original ROS 2 script as Reachability_Search.py "
            "in this project directory, or pass --search-script."
        )

    # Stage 1: transform. If this raises an exception, stage 2 is not started.
    transformed_csv = coordinate_transform(
        args.input_csv,
        args.transformed_csv,
        args.position,
        args.rpy_deg,
    )

    # Stage 2: run the existing ROS 2 program in a separate process.
    # The current environment is inherited, including sourced ROS variables.
    command = [
        sys.executable,
        str(search_script),
        "--input-csv", transformed_csv,
        "--frame", args.frame,
        "--report-csv", str(Path(args.report_csv).expanduser().resolve()),
        "--trajectory-csv", str(Path(args.trajectory_csv).expanduser().resolve()),
        "--resume", args.resume,
        *extra_search_args,
    ]

    print("\n" + "=" * 60)
    print("Starting OpenArmX reachability / path search")
    print("=" * 60)
    print("Command:", " ".join(command))

    completed = subprocess.run(command, check=False)
    print(f"\nReachability process exit code: {completed.returncode}")
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        raise SystemExit(130)
