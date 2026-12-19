"""Bind a fixed-X joint candidate to the exact exported Cartesian CSV and mesh."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


def write_plan(csv_path, output_rows, candidate, records, mesh, scale, transform, speed):
    if candidate.get("status") != "JOINT_GEOMETRY_ONLY":
        raise ValueError("No fixed-X joint candidate")
    if any(int(r.get("_repeat_count", 1)) != 1 or not bool(r.get("spray_on", True))
           for r in records):
        raise ValueError("Record repeat passes as separate analysed groups")
    sections = copy.deepcopy(candidate["sections"])
    ids = list(dict.fromkeys(str(r["group_id"]) for r in output_rows))
    if len(ids) != len(sections):
        raise ValueError("Exported group count differs from analysed sections")
    for export_id, section in zip(ids, sections):
        rows = [r for r in output_rows if str(r["group_id"]) == export_id]
        poses = np.array([[float(r[k]) for k in ("x","y","z","qx","qy","qz","qw")] for r in rows])
        selected = np.array(section["poses"], dtype=float)
        if len(rows) < 2 or poses.shape != selected.shape:
            raise ValueError("Exported waypoint count differs from analysed section")
        if (np.max(np.linalg.norm(poses[:,:3]-selected[:,:3],axis=1)) > 1e-6 or
                np.min(np.abs(np.sum(poses[:,3:]*selected[:,3:],axis=1))) < 1-1e-7):
            raise ValueError("Exported poses differ from selected joint path")
        section["group_id"] = export_id
    vertices = np.asarray(mesh.vertices, dtype=float)*float(scale)
    faces = np.asarray(mesh.faces)
    matrix = np.asarray(transform,dtype=float)
    vertices = vertices @ matrix[:3,:3].T + matrix[:3,3]
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or np.any(faces < 0) or np.any(faces >= len(vertices))
            or not bool(getattr(mesh,"is_watertight",False))):
        raise ValueError("Validated execution requires a closed, valid product collision mesh")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Invalid painting speed")
    payload = dict(candidate, sections=sections, painting_speed_mm_s=float(speed),
                   csv_sha256=hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
                   robot_product_transform=matrix.tolist(),
                   product_mesh={"vertices": vertices.tolist(),"triangles": faces.tolist()})
    path = Path(str(csv_path)+".plan.json")
    # Write atomically, never leave a truncated plan next to a valid CSV.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(payload,f,allow_nan=False,separators=(",",":"))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
