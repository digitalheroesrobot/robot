"""Bind a fixed-X joint candidate to the exact exported Cartesian CSV and product pose."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from decimal import Decimal

import numpy as np


def invalidate_companions(csv_path):
    """Remove stale sidecars before overwriting a Cartesian CSV."""
    for suffix in (".plan.json", ".joints.json"):
        Path(str(csv_path)+suffix).unlink(missing_ok=True)


def spray_joint_groups(payload):
    """Export the selected painting knots only, with nominal TCP speed in m/s.

    This is a convenience copy of the joint geometry, not an independently
    executable or time-parameterized plan. Preserve every knot and its order.
    """
    expected_names=[f"openarmx_left_joint{i}" for i in range(1,8)]
    if payload.get("joint_names")!=expected_names:
        raise ValueError("Joint export requires Joint 1 through Joint 7 in order")
    groups=[]
    for section in payload["sections"]:
        paint=section["segments"][-1]
        if paint["kind"]!="paint":
            raise ValueError("Missing spray-on painting segment")
        points=paint["positions"]
        q=np.asarray(points,dtype=float)
        if q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or not np.isfinite(q).all():
            raise ValueError(f"Group {section['group_id']}: invalid seven-joint painting path")
        # Reject booleans and string values rather than silently coercing them.
        if any(isinstance(value,bool) or not isinstance(value,(int,float))
               for row in points for value in row):
            raise ValueError(f"Group {section['group_id']}: non-numeric joint position")
        speed=section.get("painting_speed_mm_s",payload["painting_speed_mm_s"])
        velocity=format((Decimal(str(speed))/Decimal(1000)).normalize(),"f")
        groups.append({"group_id":section["group_id"],"velocity":velocity,"joints":points})
    if not groups:
        raise ValueError("No spray-on groups to export")
    return groups


def _stage_json(path, payload, *, compact):
    """Write a complete temporary sidecar on the destination filesystem."""
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as f:
        tmp=Path(f.name)
        try:
            json.dump(payload,f,allow_nan=False,**({"separators":(",",":")} if compact else {"indent":2}))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return tmp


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
        flags={r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in rows}
        if len(flags)!=1:
            raise ValueError("Mixed internal/exterior CSV group; reanalyse separate groups")
        internal=True in flags
        selected=section.get("painting_speed_mm_s",speed)
        if (isinstance(selected,bool) or not isinstance(selected,(int,float))
                or not np.isfinite(selected) or not (min(float(speed),50.)<=selected<=float(speed))
                or (not internal and selected!=float(speed))):
            raise ValueError("Painting group speed outside approved range")
        if internal or "internal_bore" in section or "painting_speed_mm_s" in section:
            if section.get("internal_bore") is not internal or "painting_speed_mm_s" not in section:
                raise ValueError("Painting group bore provenance differs from analysis; reanalyse")
        if internal and candidate.get("internal_bore_speed_policy")!="configured_first_v1":
            raise ValueError("Old bore analysis; regenerate at configured speed first")
        if internal or any("painting_speed_mm_s" in row for row in rows):
            if any(float(row.get("painting_speed_mm_s","nan"))!=selected for row in rows):
                raise ValueError("CSV painting speed differs from analysed section")
        section["group_id"] = export_id
        # Keep the initial recorded approach, but never export a connector
        # between painting groups. It is a separate live spray-off plan.
        segments = section["segments"]
        if not segments or [s["kind"] for s in segments] != ["transfer"]*(len(segments)-1)+["paint"]:
            raise ValueError("Missing painting or invalid transfer sequence")
        if index:
            section["segments"] = [segments[-1]]
            section["entry_policy"] = "plan_at_runtime"
    if any(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in records) != any(
            s.get("internal_bore") is True for s in sections):
        raise ValueError("Internal bore provenance missing from exported groups; reanalyse")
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
    joint_path = Path(str(csv_path)+".joints.json")
    joint_payload = spray_joint_groups(payload)
    # Stage both files before publishing either. Preserve the existing plan
    # format and return value. If publication fails, remove the new sidecars.
    plan_tmp = joint_tmp = None
    published = []
    try:
        plan_tmp = _stage_json(path,payload,compact=True)
        joint_tmp = _stage_json(joint_path,joint_payload,compact=False)
        joint_tmp.replace(joint_path)
        published.append(joint_path)
        plan_tmp.replace(path)
        published.append(path)
    except BaseException:
        for sidecar in published:
            sidecar.unlink(missing_ok=True)
        raise
    finally:
        for tmp in (plan_tmp,joint_tmp):
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return path
