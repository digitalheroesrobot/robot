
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

# J형 갈고리 중심선
points = [
    [0.00, 0.00, 0.30],
    [0.00, 0.00, 0.05]
]

parts = []

# 수직 쇠봉
parts.append(
    cylinder_between(points[0], points[1])
)

# 반원형 갈고리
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

# 갈고리 끝부분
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

print("J형 갈고리 STL 생성 완료")

