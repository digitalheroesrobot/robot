"""Capture selected fixed-X joint geometry. No execution or timing claims."""
import hashlib
import json
from pathlib import Path

import numpy as np


def model_signature(model):
    """Compare the actual base-to-TCP chain, not unrelated robot URDF links."""
    data = {
        "names": model.names, "lower": model.lower.tolist(),
        "upper": model.upper.tolist(),
        "chain": [[p.tolist(), r.tolist(), i, None if a is None else a.tolist()]
                  for p, r, i, a in model.chain],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def capture_section(node, targets, result, section, method):
    if not result[1]:
        raise ValueError("Missing selected joint path")
    from Reachability_Search import LEFT_JOINTS, left_positions
    from Cartesian_Analysis import pose_with_roll
    segments = []
    for i, (start, trajectory, _) in enumerate(result[1]):
        jt = trajectory.joint_trajectory
        indices = [list(jt.joint_names).index(name) for name in LEFT_JOINTS]
        points = [left_positions(start)]
        for point in jt.points:
            points.append([float(point.positions[j]) for j in indices])
        segments.append({"kind": "paint" if i == len(result[1])-1 else "transfer",
                         "positions": points})
    if not segments:
        raise ValueError("Missing selected joint path")
    selected = result[4] if len(result)>4 else targets
    poses = []
    for target, roll in zip(selected, result[2]):
        p, q = pose_with_roll(target, roll)
        poses.append([*p, *q])
    captured={"section": section, "method": method, "poses": poses,
              "source_rows": [t.row_index for t in targets], "segments": segments}
    flags={t.row_index in getattr(node,"fixed_x_internal_rows",set()) for t in targets}
    if len(flags)>1:
        raise ValueError("Mixed internal/exterior painting section")
    speed=getattr(node.args,"fixed_x_paint_speed_mm_s",None)
    if speed is not None:
        captured.update(internal_bore=True in flags, painting_speed_mm_s=float(speed))
    if True in flags and hasattr(node,"fixed_x_bore_surface_distances"):
        distances=[node.fixed_x_bore_surface_distances[t.row_index] for t in targets]
        if not np.allclose(distances,distances[0],atol=1e-7,rtol=0):
            raise ValueError("Inconsistent internal bore axial standoff")
        captured["paint_surface_distance_m"]=float(distances[0])
    return captured


def write_candidate(node, sections, path):
    from Reachability_Search import LEFT_JOINTS, ANALYSIS_ROBOT
    data = {"schema": 1, "status": "JOINT_GEOMETRY_ONLY",
            "robot": ANALYSIS_ROBOT, "frame": node.args.frame, "joint_names": LEFT_JOINTS,
            "model_signature": model_signature(node.axial_model),
            "world_x_m": node.world_x_context.current_x, "sections": sections}
    if any(section.get("internal_bore") for section in sections):
        data["internal_bore_speed_policy"]="configured_first_v1"
    # Old companions remain strict; only newly analysed 150 mm/s jobs opt in.
    if getattr(node.args,"fixed_x_min_paint_speed_mm_s",None) is not None:
        data["at2_speed_range_mm_s"]=[node.args.fixed_x_min_paint_speed_mm_s,node.args.fixed_x_paint_speed_mm_s]
    elif getattr(node.args,"fixed_x_paint_speed_mm_s",None)==150.:
        data["adaptive_min_paint_speed_mm_s"]=100.
    Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

