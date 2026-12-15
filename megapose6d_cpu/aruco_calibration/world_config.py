import numpy as np

# Board origin position in World coordinates (meters)
t_WB = np.array([
    -0.306,
    -0.255,
    0.93
], dtype=np.float64)

# Board orientation in World coordinates
R_WB = np.array([
    [0,  -1,  0],
    [-1,  0, 0],
    [0,  0,  -1]
], dtype=np.float64)

# Board -> World
T_WB = np.eye(4, dtype=np.float64)

T_WB[:3, :3] = R_WB
T_WB[:3, 3] = t_WB

print("T_WB:")
print(T_WB)