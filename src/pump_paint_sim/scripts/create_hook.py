
#!/usr/bin/env python3
# create_hook.py

import trimesh
import numpy as np

def cylinder_between(p1, p2, radius=0.01):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)

    direction = p2 - p1
    length = np.linalg.norm(direction)

    mesh = trimesh.creation.cylinder(
        radius=radius,
        height=length,
        sections=32
    )

    mesh.apply_transform(
        trimesh.geometry.align_vectors(
            [0, 0, 1], direction / length
        )
    )

    mesh.apply_translation((p1 + p2) / 2)
    return mesh

# Centerline of the J-shaped hook
points = [
    [0.00, 0.00, 0.30],
    [0.00, 0.00, 0.05]
]

parts = []

# Vertical metal rod
parts.append(
    cylinder_between(points[0], points[1])
)

# Semicircular hook
angles = np.linspace(np.pi, 2*np.pi, 24)

arc = [
    [
        0.05 + 0.05*np.cos(a),
        0.00,
        0.05 + 0.05*np.sin(a)
    ]
    for a in angles
]

for i in range(len(arc)-1):
    parts.append(
        cylinder_between(arc[i], arc[i+1])
    )

# Tip of the hook
parts.append(
    cylinder_between(
        [0.10, 0.00, 0.05],
        [0.10, 0.00, 0.15]
    )
)

hook = trimesh.util.concatenate(parts)

hook.export(
    "../meshes/j_hook.stl"
)

print("J-shaped hook STL generated successfully")

