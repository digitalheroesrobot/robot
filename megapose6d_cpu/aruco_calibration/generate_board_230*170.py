import cv2
import numpy as np
from pathlib import Path


# ============================================================
# GridBoard Configuration
# ============================================================

MARKERS_X = 4
MARKERS_Y = 3

MARKER_LENGTH = 0.050  # 50 mm
MARKER_SEPARATION = 0.010  # 10 mm

BOARD_WIDTH_MM = 230
BOARD_HEIGHT_MM = 170

PIXELS_PER_MM = 8

IMAGE_WIDTH = BOARD_WIDTH_MM * PIXELS_PER_MM
IMAGE_HEIGHT = BOARD_HEIGHT_MM * PIXELS_PER_MM

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "aruco_gridboard_230x170.png"


# ============================================================
# Create Dictionary
# ============================================================

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_5X5_100
)


# ============================================================
# Create GridBoard
# ============================================================

board = cv2.aruco.GridBoard(
    (MARKERS_X, MARKERS_Y),
    MARKER_LENGTH,
    MARKER_SEPARATION,
    dictionary
)


# ============================================================
# Generate Image
# ============================================================

board_image = board.generateImage(
    (IMAGE_WIDTH, IMAGE_HEIGHT),
    marginSize=0,
    borderBits=1
)


# ============================================================
# Save Image
# ============================================================

cv2.imwrite(str(OUTPUT_IMAGE), board_image)

print("=" * 60)
print("ArUco GridBoard generated successfully")
print("=" * 60)

print(f"Output file : {OUTPUT_IMAGE}")
print(f"Board size  : {BOARD_WIDTH_MM} x {BOARD_HEIGHT_MM} mm")
print(f"Markers     : {MARKERS_X} x {MARKERS_Y}")
print(f"Marker size : {MARKER_LENGTH * 1000:.1f} mm")
print(f"Gap         : {MARKER_SEPARATION * 1000:.1f} mm")
print(f"Resolution  : {IMAGE_WIDTH} x {IMAGE_HEIGHT}")

print("=" * 60)
