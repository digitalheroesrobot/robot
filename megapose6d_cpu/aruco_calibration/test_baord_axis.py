import cv2
import numpy as np

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_5X5_100
)

board = cv2.aruco.GridBoard(
    (4, 3),
    0.050,
    0.010,
    dictionary
)

obj_points = board.getObjPoints()

print("Marker 0 corners:")
print(np.array(obj_points[0]))




0.40 0.24   0.93