"""Default settings for the integrated OpenArmX workflow."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_CSV = PROJECT_DIR / "spray_trajectory.csv"
DEFAULT_TRANSFORMED_CSV = PROJECT_DIR / "spray_trajectory_world.csv"

# Position of the product origin expressed in the Robot1 base frame (meters).
DEFAULT_POSITION = (0.35, 0.65, 0.4)

# XYZ [Roll, Pitch, Yaw] in degrees, using the Coordinate_Transform convention.
DEFAULT_RPY_DEG = (126.2, 17.0, -73.0)

DEFAULT_FRAME = "world"  # Existing MoveIt frame ID for the Robot1 base in the single-robot launch.
DEFAULT_SEARCH_SCRIPT = PROJECT_DIR / "Reachability_Search.py"
DEFAULT_REPORT_CSV = PROJECT_DIR / "openarmx_left_sequential_path_report.csv"
DEFAULT_TRAJECTORY_CSV = PROJECT_DIR / "openarmx_left_sequential_joint_trajectory.csv"
