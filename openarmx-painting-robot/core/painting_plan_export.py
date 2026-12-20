"""Bind a fixed-X joint candidate to the exact exported Cartesian CSV and product pose."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

def write_plan(csv_path, output_rows, candidate, records, transform, speed):
    if candidate.get("status") != "JOINT_GEOMETRY_ONLY":
        raise ValueError("No fixed-X joint candidate")
    if any(int(r.get("_repeat_count", 1)) != 1 or not bool(r.get("spray_on", True))
           for r in records):
        raise ValueError("Record repeat passes as separate analysed groups")
    sections = copy.deepcopy(candidate["sections"])
    ids = list(dict.fromkeys(str(r["group_id"]) for r in output_rows))
    if len(ids) != len(sections):
        raise ValueError("Exported group count differs from analysed sections")
    for index, (export_id, section) in enumerate(zip(ids, sections)):
        rows = [r for r in output_rows if str(r["group_id"]) == export_id]
        poses = np.array([[float(r[k]) for k in ("x","y","z","qx","qy","qz","qw")] for r in rows])
        selected = np.array(section["poses"], dtype=float)
        if len(rows) < 2 or poses.shape != selected.shape:
            raise ValueError("Exported waypoint count differs from analysed section")
        if (np.max(np.linalg.norm(poses[:,:3]-selected[:,:3],axis=1)) > 1e-6 or
                np.min(np.abs(np.sum(poses[:,3:]*selected[:,3:],axis=1))) < 1-1e-7):
            raise ValueError("Exported poses differ from selected joint path")
        section["group_id"] = export_id
        # Keep the initial recorded approach, but never export a connector
        # between painting groups. It is a separate live spray-off plan.
        segments = section["segments"]
        if not segments or [s["kind"] for s in segments] != ["transfer"]*(len(segments)-1)+["paint"]:
            raise ValueError("Missing painting or invalid transfer sequence")
        if index:
            section["segments"] = [segments[-1]]
            section["entry_policy"] = "plan_at_runtime"
    matrix = np.asarray(transform,dtype=float)
    if (matrix.shape != (4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0,0,0,1], atol=1e-8)
            or not np.allclose(matrix[:3,:3].T @ matrix[:3,:3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3,:3]), 1., atol=1e-7)):
        raise ValueError("Invalid product pose transform")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Invalid painting speed")
    if "adaptive_min_paint_speed_mm_s" in candidate:
        minimum=candidate["adaptive_min_paint_speed_mm_s"]
        if isinstance(minimum,bool) or not isinstance(minimum,(int,float)) or minimum!=100. or speed!=150.:
            raise ValueError("Adaptive painting range changed; reanalyse at the requested speed")
    payload = dict(candidate, sections=sections, painting_speed_mm_s=float(speed),
                   csv_sha256=hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
                   robot_product_transform=matrix.tolist(),
                   collision_source="control_station_stl")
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
