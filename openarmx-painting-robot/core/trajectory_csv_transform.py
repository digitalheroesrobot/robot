"""Robot-base CSV pose conversion, available inside the painting application.

The selected product-to-robot transform is supplied by Robot Settings. This
module has no dependency on the ROS workspace's reachability CLI or its Config.
The numerical convention agrees with reachability/Coordinate_Transform.py.
"""
import numpy as np
from scipy.spatial.transform import Rotation

POSE_COLUMNS = ("x", "y", "z", "qx", "qy", "qz", "qw")


def _finite_transform(value):
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("T_BT must be a finite 4x4 transform.")
    return transform


def transform_csv_rows(rows, product_to_robot):
    """Convert poses to robot-base meters; retain all non-pose CSV fields."""
    transform = _finite_transform(product_to_robot)
    # Preserve the CLI's rotation convention and its .12g output precision.
    # The historical GUI passed the matrix through XYZ Euler angles before
    # calling the CLI; the equivalent rigid rotation needs no Euler detour.
    rotation = Rotation.from_matrix(transform[:3, :3]).as_matrix()
    for row_number, source in enumerate(rows, start=1):
        row = dict(source)
        try:
            pose = np.asarray([float(row[c]) for c in POSE_COLUMNS], dtype=float)
            if not np.all(np.isfinite(pose)):
                raise ValueError("Pose values must be finite.")
            position = rotation @ pose[:3] + transform[:3, 3]
            quaternion = Rotation.from_matrix(
                rotation @ Rotation.from_quat(pose[3:]).as_matrix()
            ).as_quat()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric pose in CSV row {row_number}: {exc}") from exc
        for column, value in zip(POSE_COLUMNS, np.r_[position, quaternion]):
            row[column] = f"{value:.12g}"
        yield row


def inverse_transform_pose(product_to_robot, position_robot, quaternion_robot):
    """Recover a product-frame pose from a selected robot-base XYZW pose."""
    transform = _finite_transform(product_to_robot)
    position = np.asarray(position_robot, dtype=np.float64)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("Selected-robot-base position must contain three finite values.")
    rotation_robot = Rotation.from_quat(np.asarray(quaternion_robot, dtype=np.float64)).as_matrix()
    inverse_rotation = transform[:3, :3].T
    return (inverse_rotation @ (position - transform[:3, 3]),
            Rotation.from_matrix(inverse_rotation @ rotation_robot).as_quat())
