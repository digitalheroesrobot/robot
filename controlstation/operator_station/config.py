"""Global Operator Station painting-cell configuration."""

from pathlib import Path

OPERATOR_STATION_DIR = Path(__file__).resolve().parent
LOG_DIRECTORY = OPERATOR_STATION_DIR / "logs"

LOG_FILENAMES = {
    "robot1_painting": "robot1_painting.log",
    "robot2_painting": "robot2_painting.log",
    "robot3_painting": "robot3_painting.log",
    "robot1_home": "robot1_home.log",
    "robot2_home": "robot2_home.log",
    "robot3_home": "robot3_home.log",
    "real": "real.log",
    "simulation": "simulation.log",
    "robot1_fk_solver": "robot1_fk_solver.log",
    "robot2_fk_solver": "robot2_fk_solver.log",
    "robot3_fk_solver": "robot3_fk_solver.log",
    "work_orchestrator": "work_orchestrator.log",
    "hmi_diagnostics": "hmi_diagnostics.log",
    "megapose_camera": "megapose_camera.log",
    "production_summary": "production_summary.log",
}

ROBOT_PAINTING_LOG_KEYS = {
    1: "robot1_painting",
    2: "robot2_painting",
    3: "robot3_painting",
}
ROBOT_HOME_LOG_KEYS = {
    1: "robot1_home",
    2: "robot2_home",
    3: "robot3_home",
}


# Robots listed here are the only robots required and scheduled by the HMI.
# Robot 2 and 3 controller filenames are reserved for the planned scripts.
ACTIVE_ROBOTS = (1,2,3)

# Actual TCP speed sampling and display update frequency.
PAINTING_SPEED_UPDATE_HZ = 2.0

ROBOT_START_X = {
    1: 0.410,
    2: 0.010,
    3: 0.915,
}

PRODUCT_INFEED_X = -0.5
MEGAPOSE_ENTRY_X = PRODUCT_INFEED_X
CONVEYOR_MAX_X = 5.1

ROBOT_FRAMES = {
    1: "openarmx_body_link0",
    2: "openarmx_robot2_body_link0",
    3: "openarmx_robot3_body_link0",
}
ROBOT_TCP_FRAMES = {
    1: "openarmx_left_hand_tcp",
    2: "openarmx_robot2_left_hand_tcp",
    3: "openarmx_robot3_left_hand_tcp",
}
ROBOT_TOPICS = {
    1: "/paint_visualization",
    2: "/robot2/paint_visualization",
    3: "/robot3/paint_visualization",
}

INITIAL_PRODUCT_POSITION = (PRODUCT_INFEED_X, 0.005, 1.200)
INITIAL_PRODUCT_RPY = (126.2, 17.0, 107.0)

ROBOT_CONTROL_SCRIPTS = {
    1: "openarmx_csv_tcp_json_path.py",
    2: "openarmx_robot_2_csv_tcp_json_path.py",
    3: "openarmx_robot_3_csv_tcp_json_path.py",
}

# Robot-specific HOME scripts used by the STOP -> RESET workflow.
ROBOT_RESET_SCRIPTS = {
    1: "backhome.py",
    2: "backhome2.py",
    3: "backhome3.py",
}

# Robot 1 currently uses the shared product-selection CSV/JSON format.
ROBOT_LOG_FILES = {
    1: "/tmp/operator_station_robot1_painting.log",
    2: "/tmp/operator_station_robot2_painting.log",
    3: "/tmp/operator_station_robot3_painting.log",
}

# Separate logs for parallel HOME reset processes.
ROBOT_RESET_LOG_FILES = {
    1: "/tmp/operator_station_robot1_home.log",
    2: "/tmp/operator_station_robot2_home.log",
    3: "/tmp/operator_station_robot3_home.log",
}

# Hook-axis correction outside this absolute limit is shown as an operator warning.
HOOK_CORRECTION_LIMIT_DEG = 12.0

# Admin access password. Keep this in one configuration location.
ADMIN_PASSWORD = "JINCAI"

# 1: retain the synthetic MegaPose input; 0: use the live RealSense MegaPose process.
USE_FAKE_MEGAPOSE = 0
