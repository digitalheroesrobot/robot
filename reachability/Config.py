"""Default settings for the integrated OpenArmX workflow."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_CSV = PROJECT_DIR / "spray_trajectory.csv"
DEFAULT_TRANSFORMED_CSV = PROJECT_DIR / "spray_trajectory_robot1_base.csv"

# Legacy standalone Robot1 reference pose; the GUI always supplies Robot Settings values.
DEFAULT_POSITION = (0.35, 0.65, 0.4)

# Legacy standalone Robot1 orientation; not used by the selected-robot GUI analysis.
DEFAULT_RPY_DEG = (126.2, 17.0, -73.0)

# Local base link used by the existing single-arm MoveIt planning model.
DEFAULT_FRAME = "openarmx_body_link0"
DEFAULT_SEARCH_SCRIPT = PROJECT_DIR / "Reachability_Search.py"
DEFAULT_REPORT_CSV = PROJECT_DIR / "openarmx_left_sequential_path_report.csv"
DEFAULT_TRAJECTORY_CSV = PROJECT_DIR / "openarmx_left_sequential_joint_trajectory.csv"
