
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# ============================================================
# 1. Coordinate frame configuration
# ============================================================

# Position of T origin expressed in W frame (meters)
P_WT = np.array([
    0.35, 0.65, 0.4
])

# Orientation of T frame expressed in W frame
# Extrinsic XYZ: [Roll, Pitch, Yaw] (degrees), matching Coordinate_Transform.py
RPY_WT = np.array([
     126.2, 17, -73
])


# ============================================================
# 2. File configuration
# ============================================================

INPUT_FILE = "1215.csv"
OUTPUT_FILE = "spray_trajectory1215__body.csv"


# ============================================================
# 3. Construct transformation matrix
# ============================================================

def make_transform(position, rpy_deg):

    rotation = Rotation.from_euler(
        "xyz",
        rpy_deg,
        degrees=True
    ).as_matrix()

    T = np.eye(4)

    T[:3, :3] = rotation
    T[:3, 3] = position

    return T


# ============================================================
# 4. Inverse transform: W frame -> T frame
# ============================================================

def inverse_transform_pose(T_WT, position_WO, quaternion_WO):

    # Quaternion -> Rotation matrix
    R_WO = Rotation.from_quat(
        quaternion_WO
    ).as_matrix()

    # Homogeneous transformation in W frame
    T_WO = np.eye(4)

    T_WO[:3, :3] = R_WO
    T_WO[:3, 3] = position_WO

    # W frame -> T frame
    T_TO = np.linalg.inv(T_WT) @ T_WO

    # Extract original position
    position_TO = T_TO[:3, 3]

    # Extract original quaternion [qx, qy, qz, qw]
    quaternion_TO = Rotation.from_matrix(
        T_TO[:3, :3]
    ).as_quat()

    return position_TO, quaternion_TO


# ============================================================
# 5. Main
# ============================================================

def main():

    # Read transformed CSV
    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "x", "y", "z",
        "qx", "qy", "qz", "qw"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    # Construct W_T transformation
    T_WT = make_transform(
        P_WT,
        RPY_WT
    )

    # Calculate inverse transformation
    T_TW = np.linalg.inv(T_WT)

    # Transform each row
    for idx in df.index:

        position_WO = df.loc[
            idx, ["x", "y", "z"]
        ].to_numpy(dtype=float)

        quaternion_WO = df.loc[
            idx, ["qx", "qy", "qz", "qw"]
        ].to_numpy(dtype=float)

        # Calculate pose in T frame
        position_TO, quaternion_TO = inverse_transform_pose(
            T_WT,
            position_WO,
            quaternion_WO
        )

        # Restore original position columns
        df.loc[idx, ["x", "y", "z"]] = position_TO

        # Restore original quaternion columns
        df.loc[idx, ["qx", "qy", "qz", "qw"]] = quaternion_TO

    # Save recovered data
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("=" * 60)
    print("Inverse coordinate transformation completed!")
    print("=" * 60)

    print(f"Input : {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nTransformation matrix T_WT:")
    print(T_WT)

    print("\nInverse transformation matrix T_TW:")
    print(T_TW)

    print("\nFirst 5 recovered poses:")
    print(df[required_columns].head())


if __name__ == "__main__":
    main()
