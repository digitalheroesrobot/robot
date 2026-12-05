import cv2
import os

# -----------------------------
# Board configuration
# -----------------------------
MARKERS_X = 4
MARKERS_Y = 3

MARKER_LENGTH = 0.100       # 100 mm = 0.1 m
MARKER_SEPARATION = 0.020   # 20 mm = 0.02 m

# 4 pixels per mm
PIXELS_PER_MM = 4

BOARD_WIDTH_MM = (
    MARKERS_X * 100 + (MARKERS_X - 1) * 20
)
BOARD_HEIGHT_MM = (
    MARKERS_Y * 100 + (MARKERS_Y - 1) * 20
)

WIDTH_PX = BOARD_WIDTH_MM * PIXELS_PER_MM
HEIGHT_PX = BOARD_HEIGHT_MM * PIXELS_PER_MM

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Create ArUco dictionary
# -----------------------------
aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_5X5_100
)

# -----------------------------
# Create GridBoard
# -----------------------------
if hasattr(aruco, "GridBoard"):
    board = aruco.GridBoard(
        (MARKERS_X, MARKERS_Y),
        MARKER_LENGTH,
        MARKER_SEPARATION,
        dictionary
    )
else:
    board = aruco.GridBoard_create(
        MARKERS_X,
        MARKERS_Y,
        MARKER_LENGTH,
        MARKER_SEPARATION,
        dictionary
    )

# -----------------------------
# Generate board image
# -----------------------------
if hasattr(board, "generateImage"):
    image = board.generateImage(
        (WIDTH_PX, HEIGHT_PX),
        marginSize=0,
        borderBits=1
    )
else:
    image = board.draw(
        (WIDTH_PX, HEIGHT_PX),
        marginSize=0,
        borderBits=1
    )

output_path = os.path.join(
    OUTPUT_DIR,
    "aruco_gridboard_4x3.png"
)

cv2.imwrite(output_path, image)

print("GridBoard generated.")
print(f"File: {output_path}")
print(f"Physical width:  {BOARD_WIDTH_MM} mm")
print(f"Physical height: {BOARD_HEIGHT_MM} mm")
print(f"Image size: {WIDTH_PX} x {HEIGHT_PX} pixels")
