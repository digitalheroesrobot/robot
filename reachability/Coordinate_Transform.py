#!/usr/bin/env python3
"""Transform TCP poses from the product frame into the Robot1 base frame.

The transform math is kept the same as the original standalone program.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from Config import DEFAULT_INPUT_CSV, DEFAULT_POSITION, DEFAULT_RPY_DEG, DEFAULT_TRANSFORMED_CSV


POSE_COLUMNS = ["x", "y", "z", "qx", "qy", "qz", "qw"]


def make_transform(position, rpy_deg):
    # Extrinsic XYZ Euler -> Rotation matrix; matches the existing CSV transform convention.
    rotation = Rotation.from_euler(
        "xyz", rpy_deg, degrees=True
    ).as_matrix()

    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def transform_pose(T_WT, position_TO, quaternion_TO):
    # Quaternion -> Rotation matrix (original calculation).
    R_TO = Rotation.from_quat(quaternion_TO).as_matrix()

    T_TO = np.eye(4)
    T_TO[:3, :3] = R_TO
    T_TO[:3, 3] = position_TO

    # Product frame -> Robot1 base frame (MoveIt frame ID: world).
    T_WO = T_WT @ T_TO

    position_WO = T_WO[:3, 3]
    quaternion_WO = Rotation.from_matrix(T_WO[:3, :3]).as_quat()
    return position_WO, quaternion_WO


def coordinate_transform(input_file, output_file, position, rpy_deg):
    input_file = Path(input_file).expanduser().resolve()
    output_file = Path(output_file).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_file}")
    if input_file == output_file:
        raise ValueError("Input and output CSV must be different files.")

    df = pd.read_csv(input_file)

    missing = [col for col in POSE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    T_WT = make_transform(
        np.asarray(position, dtype=float),
        np.asarray(rpy_deg, dtype=float),
    )

    # Preserve all other columns (including t and group_id) unchanged.
    for idx in df.index:
        position_TO = df.loc[idx, ["x", "y", "z"]].to_numpy(dtype=float)
        quaternion_TO = df.loc[idx, ["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)

        position_WO, quaternion_WO = transform_pose(
            T_WT, position_TO, quaternion_TO
        )

        df.loc[idx, ["x", "y", "z"]] = position_WO
        df.loc[idx, ["qx", "qy", "qz", "qw"]] = quaternion_WO

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print("=" * 60)
    print("Coordinate transformation completed!")
    print("=" * 60)
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")
    print("\nTransformation matrix T_WT:")
    print(T_WT)
    print("\nFirst 5 transformed poses:")
    print(df[POSE_COLUMNS].head())

    return str(output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Transform TCP poses from T to W frame.")
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT_CSV))
    parser.add_argument("--output-csv", default=str(DEFAULT_TRANSFORMED_CSV))
    parser.add_argument("--position", nargs=3, type=float, default=DEFAULT_POSITION,
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--rpy-deg", nargs=3, type=float, default=DEFAULT_RPY_DEG,
                        metavar=("ROLL", "PITCH", "YAW"))
    return parser.parse_args()


def main():
    args = parse_args()
    coordinate_transform(
        args.input_csv, args.output_csv, args.position, args.rpy_deg
    )


if __name__ == "__main__":
    main()
