import numpy as np
from scipy.spatial.transform import Rotation


def camera_pose_to_world_pose(
    T_CW: np.ndarray,
    camera_position: np.ndarray,
    camera_quaternion: np.ndarray,
) -> dict:
    """
    Transform object 6-DoF pose from Camera frame to World frame.

    Input:
        T_CW:
            4x4 World -> Camera transformation matrix.

        camera_position:
            Object position in Camera frame [x, y, z], meters.

        camera_quaternion:
            Object orientation in Camera frame [qx, qy, qz, qw].

    Output:
        Dictionary containing:
            position:   [x, y, z] in World frame
            quaternion: [qx, qy, qz, qw] in World frame
            T_WO:       4x4 Object -> World transformation matrix

    Convention:
        T_WO = inverse(T_CW) @ T_CO
    """

    WORLD_ORIGIN_OFFSET = np.array(
        [0.9400, 0.6550, 0.8000],
        dtype=np.float64
    )
    
    T_CW = np.asarray(T_CW, dtype=np.float64)
    camera_position = np.asarray(
        camera_position, dtype=np.float64
    ).reshape(3)

    camera_quaternion = np.asarray(
        camera_quaternion, dtype=np.float64
    ).reshape(4)

    if T_CW.shape != (4, 4):
        raise ValueError("T_CW must have shape (4, 4)")

    if not np.allclose(T_CW[3], [0, 0, 0, 1]):
        raise ValueError("Invalid T_CW homogeneous matrix")

    if not np.all(np.isfinite(T_CW)):
        raise ValueError("T_CW contains non-finite values")

    if not np.all(np.isfinite(camera_position)):
        raise ValueError("camera_position contains non-finite values")

    if not np.all(np.isfinite(camera_quaternion)):
        raise ValueError("camera_quaternion contains non-finite values")

    # Normalize input quaternion
    q_norm = np.linalg.norm(camera_quaternion)

    if q_norm < 1e-12:
        raise ValueError("Invalid zero-length quaternion")

    camera_quaternion /= q_norm

    # Object -> Camera rotation
    R_CO = Rotation.from_quat(
        camera_quaternion
    ).as_matrix()

    # Object -> Camera transformation
    T_CO = np.eye(4, dtype=np.float64)
    T_CO[:3, :3] = R_CO
    T_CO[:3, 3] = camera_position

    # Camera -> World
    T_WC = np.linalg.inv(T_CW)

    # Object -> World
    T_WO = T_WC @ T_CO

    # Apply World origin translation correction.
    T_WO[:3, 3] += WORLD_ORIGIN_OFFSET

    # Extract World position
    world_position = T_WO[:3, 3].copy()

    # Extract World quaternion [qx, qy, qz, qw]
    world_quaternion = Rotation.from_matrix(
        T_WO[:3, :3]
    ).as_quat()

    return {
        "position": world_position,
        "quaternion": world_quaternion,
        "T_WO": T_WO,
    }


def load_calibration(
    path: str = "aruco_calibration/output/T_CW_calibration.npz",
) -> np.ndarray:
    """
    Load World -> Camera transformation from calibration file.
    """

    with np.load(path) as data:

        if "T_CW" not in data:
            raise KeyError("T_CW not found in calibration file")

        return data["T_CW"].copy()