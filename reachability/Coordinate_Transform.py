#!/usr/bin/env python3
"""Transform TCP poses from the product frame into the Robot1 base frame.

The Robot1 base frame is openarmx_body_link0. It is not the ROS world frame.
The transform math is kept the same as the original standalone program.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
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


def transform_pose(T_BT, position_TO, quaternion_TO):
    """Transform one product-frame XYZW pose into the Robot1 base frame."""
    rotation_BT = T_BT[:3, :3]
    rotation_TO = Rotation.from_quat(quaternion_TO).as_matrix()

    # Apply the rigid transform directly without allocating two 4x4 pose matrices.
    position_BO = rotation_BT @ position_TO + T_BT[:3, 3]
    rotation_BO = rotation_BT @ rotation_TO
    quaternion_BO = Rotation.from_matrix(rotation_BO).as_quat()
    return position_BO, quaternion_BO


def inverse_transform_pose(T_BT, position_BO, quaternion_BO):
    """Transform a Robot1-base XYZW pose back into the product frame."""
    transform = np.asarray(T_BT, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("T_BT must be a finite 4x4 transform.")

    position_robot = np.asarray(position_BO, dtype=np.float64)
    if position_robot.shape != (3,) or not np.all(np.isfinite(position_robot)):
        raise ValueError("Robot1-base position must contain three finite values.")

    rotation_robot = Rotation.from_quat(
        np.asarray(quaternion_BO, dtype=np.float64)
    ).as_matrix()
    rotation_product_to_robot = transform[:3, :3]
    rotation_robot_to_product = rotation_product_to_robot.T
    position_product = rotation_robot_to_product @ (
        position_robot - transform[:3, 3]
    )
    rotation_product = rotation_robot_to_product @ rotation_robot
    quaternion_product = Rotation.from_matrix(rotation_product).as_quat()
    return position_product, quaternion_product


def coordinate_transform(input_file, output_file, position, rpy_deg):
    input_file = Path(input_file).expanduser().resolve()
    output_file = Path(output_file).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_file}")
    if input_file == output_file:
        raise ValueError("Input and output CSV must be different files.")

    with input_file.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in POSE_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")
        rows = list(reader)

    T_BT = make_transform(
        np.asarray(position, dtype=float),
        np.asarray(rpy_deg, dtype=float),
    )

    # Preserve every non-pose field exactly as read (including t and group_id).
    transformed_preview = []
    for row_number, row in enumerate(rows, start=1):
        try:
            position_TO = np.asarray(
                [float(row[column]) for column in ("x", "y", "z")],
                dtype=float,
            )
            quaternion_TO = np.asarray(
                [float(row[column]) for column in ("qx", "qy", "qz", "qw")],
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid numeric pose in CSV row {row_number}: {exc}"
            ) from exc

        position_BO, quaternion_BO = transform_pose(
            T_BT, position_TO, quaternion_TO
        )
        for column, value in zip(("x", "y", "z"), position_BO):
            row[column] = f"{value:.12g}"
        for column, value in zip(("qx", "qy", "qz", "qw"), quaternion_BO):
            row[column] = f"{value:.12g}"
        if len(transformed_preview) < 5:
            transformed_preview.append({
                column: row[column] for column in POSE_COLUMNS
            })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("Robot1 base-frame coordinate transformation completed!")
    print("=" * 60)
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")
    print("\nProduct-to-Robot1-base transform T_BT:")
    print(T_BT)
    print("\nFirst 5 transformed poses:")
    for row in transformed_preview:
        print(row)

    return str(output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Transform product-frame TCP poses into Robot1 base coordinates.")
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
