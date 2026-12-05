import cv2
import numpy as np
import pyrealsense2 as rs

from world_config import T_WB


# ==========================================
# Configuration
# ==========================================

WIDTH = 1280
HEIGHT = 720
FPS = 30

MARKERS_X = 4
MARKERS_Y = 3

MARKER_LENGTH = 0.050
MARKER_SEPARATION = 0.010

SAVE_FILE = "output/T_CW_calibration.npz"


# ==========================================
# Create GridBoard
# ==========================================

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_5X5_100
)

board = aruco.GridBoard(
    (MARKERS_X, MARKERS_Y),
    MARKER_LENGTH,
    MARKER_SEPARATION,
    dictionary
)

parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(
    dictionary,
    parameters
)


# ==========================================
# Transformation utilities
# ==========================================

def make_transform(R, t):

    T = np.eye(4, dtype=np.float64)

    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)

    return T


# ==========================================
# Start RealSense D435
# ==========================================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color,
    WIDTH,
    HEIGHT,
    rs.format.bgr8,
    FPS
)

profile = pipeline.start(config)

try:

    color_profile = profile.get_stream(
        rs.stream.color
    ).as_video_stream_profile()

    intr = color_profile.get_intrinsics()

    camera_matrix = np.array([
        [intr.fx, 0, intr.ppx],
        [0, intr.fy, intr.ppy],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.array(
        intr.coeffs[:5],
        dtype=np.float64
    )

    print("D435 RGB camera intrinsics:")
    print(camera_matrix)

    print("\nCamera distortion:")
    print(dist_coeffs)

    print("\nPress C to calculate and save T_CW.")
    print("Press Q to quit.")

    while True:

        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            continue

        image = np.asanyarray(color_frame.get_data())

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        corners, ids, rejected = detector.detectMarkers(
            gray
        )

        display = image.copy()

        if ids is not None and len(ids) > 0:

            aruco.drawDetectedMarkers(
                display,
                corners,
                ids
            )

            # Match detected image corners with
            # their corresponding 3D board coordinates.
            object_points, image_points = board.matchImagePoints(
                corners,
                ids
            )

            if object_points is not None and len(object_points) >= 4:

                cv2.putText(
                    display,
                    f"Detected markers: {len(ids)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        else:

            object_points = None
            image_points = None

            cv2.putText(
                display,
                "No ArUco markers detected",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "D435 ArUco Calibration",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        # ======================================
        # Calculate T_CW
        # ======================================

        if key == ord('c'):

            if object_points is None:
                print("No valid GridBoard detected.")
                continue

            if len(object_points) < 12:
                print(
                    "Not enough board corners. "
                    "Show more markers to the camera."
                )
                continue

            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
                reprojectionError=3.0,
                iterationsCount=200
            )

            if not success:
                print("solvePnP failed.")
                continue

            # Refine pose using inlier points
            if inliers is not None and len(inliers) >= 6:

                idx = inliers.flatten()

                object_inliers = object_points[idx]
                image_inliers = image_points[idx]

                if hasattr(cv2, "solvePnPRefineLM"):

                    rvec, tvec = cv2.solvePnPRefineLM(
                        object_inliers,
                        image_inliers,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        tvec
                    )

                object_eval = object_inliers
                image_eval = image_inliers

            else:

                object_eval = object_points
                image_eval = image_points

            # Board -> Camera
            R_CB, _ = cv2.Rodrigues(rvec)

            T_CB = make_transform(
                R_CB,
                tvec
            )

            # Board-to-World -> World-to-Board
            T_BW = np.linalg.inv(T_WB)

            # World -> Camera
            T_CW = T_CB @ T_BW

            # Calculate reprojection error
            projected, _ = cv2.projectPoints(
                object_eval,
                rvec,
                tvec,
                camera_matrix,
                dist_coeffs
            )

            projected = projected.reshape(-1, 2)
            observed = image_eval.reshape(-1, 2)

            errors = np.linalg.norm(
                projected - observed,
                axis=1
            )

            mean_error = np.mean(errors)

            print("\n==============================")
            print("CALIBRATION RESULT")
            print("==============================")

            print("\nT_CB (Board -> Camera):")
            print(T_CB)

            print("\nT_CW (World -> Camera):")
            print(T_CW)

            print(f"\nMean reprojection error: {mean_error:.3f} pixels")

            np.savez(
                SAVE_FILE,
                T_CW=T_CW,
                T_CB=T_CB,
                T_WB=T_WB,
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
                reprojection_error=mean_error
            )

            print(f"\nSaved: {SAVE_FILE}")

        elif key == ord('q'):
            break

finally:

    pipeline.stop()
    cv2.destroyAllWindows()