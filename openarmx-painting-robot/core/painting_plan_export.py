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
        group={"group_id":section["group_id"],"velocity":velocity,"joints":points}
        if "repeat_reset" in section:
            meta=section["repeat_reset"]
            # Mark boundaries needing continuous-seam certification. This
            # convenience file is not permission to interpolate across them.
            group["pass_start_indices"]=[i*meta["joint_points"] for i in range(meta["count"])]
        groups.append(group)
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


def expand_fixed_x_repeats(candidate, records):
    """Repeat the exact selected geometry within its original execution group.

    Seam-matched circles repeat continuously. Otherwise copy the original
    pass without modification and retain seam markers for continuous-path
    preflight. Open passes alternate with rest-to-rest reversal timing.
    """
    from core.conveyor_group_report import fixed_x_repeat_groups
    if candidate.get("status")!="JOINT_GEOMETRY_ONLY":
        raise ValueError("No fixed-X joint candidate")
    if any(not bool(r.get("spray_on",True)) for r in records):
        raise ValueError("Explicit spray-OFF rows are not supported")
    groups=fixed_x_repeat_groups(records)
    sections=candidate["sections"]
    if len(groups)!=len(sections):
        raise ValueError("Recorded group count differs from analysed sections")
    copies=[]; sequence=[]
    for (count,group),section in zip(groups,sections):
        if len(group)<2 or len(group)!=len(section["poses"]):
            raise ValueError("Recorded waypoint count differs from analysed section")
        segments=section["segments"]
        if not segments or [s["kind"] for s in segments]!=["transfer"]*(len(segments)-1)+["paint"]:
            raise ValueError("Missing painting or invalid transfer sequence")
        positions=np.asarray([r["nozzle_point_product"] for r in group],dtype=float)
        if positions.shape!=(len(group),3) or not np.isfinite(positions).all():
            raise ValueError("Invalid recorded CAD-frame spray points")
        # Preserve the editor's circle/open classification, but never
        # interpret proximity alone as permission to join two joint paths.
        lengths=np.linalg.norm(np.diff(positions,axis=0),axis=1)
        positive=lengths[lengths>1e-12]
        gap=np.linalg.norm(positions[-1]-positions[0])
        closed=(len(group)>=4 and len(positive)>0
                and gap<=max(float(np.median(positive))*1.5,1e-9)
                and gap<=max(float(np.sum(lengths))*.10,1e-9))
        item=copy.deepcopy(section)
        gid=len(copies)+1
        if copies:
            item["segments"]=[item["segments"][-1]]
            item["entry_policy"]="plan_at_runtime"
        item["group_id"]=str(gid)
        item["section"]=gid
        reset=False
        if count>1:
            poses=np.asarray(section["poses"],dtype=float)
            q=np.asarray(segments[-1]["positions"],dtype=float)
            if (poses.shape!=(len(group),7) or q.ndim!=2 or q.shape[1]!=7 or len(q)<2
                    or not np.isfinite(poses).all() or not np.isfinite(q).all()):
                raise ValueError("Invalid analysed repeat geometry")
            reset=bool(closed and (np.linalg.norm(poses[-1,:3]-poses[0,:3])>1e-9
                    or min(np.linalg.norm(poses[-1,3:]-poses[0,3:]),
                           np.linalg.norm(poses[-1,3:]+poses[0,3:]))>1e-8
                    or np.max(np.abs(q[-1]-q[0]))>1e-10))
            if reset:
                # Keep both boundary states: do not insert, drop or invent a
                # paint segment across an unvalidated joint discontinuity.
                item["repeat_reset"]={"count":count,"pose_points":len(poses),"joint_points":len(q)}
            # Deduplicate only genuinely shared junctions. Keep both
            # endpoints for reset seams, even if their Cartesian poses match.
            # Cartesian waypoint and dense joint-knot counts may differ.
            item["poses"]=copy.deepcopy(section["poses"])
            item["segments"][-1]["positions"]=copy.deepcopy(segments[-1]["positions"])
            if "source_rows" in item:
                if len(item["source_rows"])!=len(group):
                    raise ValueError("Repeat source-row count differs from analysed poses")
                item["source_rows"]=list(item["source_rows"])
            if not closed:
                item["repeat_reversal"]={"count":count,"pose_points":len(poses),"joint_points":len(q)}
        for index in range(count):
            reverse=not closed and index%2==1
            pass_records=list(reversed(group)) if reverse else group
            skip=int(index>0 and not reset)
            sequence.extend((record,gid) for record in pass_records[skip:])
            if index:
                pass_poses=section["poses"][::-1] if reverse else section["poses"]
                pass_joints=segments[-1]["positions"][::-1] if reverse else segments[-1]["positions"]
                item["poses"].extend(copy.deepcopy(pass_poses[skip:]))
                item["segments"][-1]["positions"].extend(copy.deepcopy(pass_joints[skip:]))
                if "source_rows" in item:
                    rows=section["source_rows"][::-1] if reverse else section["source_rows"]
                    item["source_rows"].extend(rows[skip:])
        copies.append(item)
    expanded=dict(candidate,sections=copies)
    if any("repeat_reset" in s for s in copies):
        # Older schema-1 controllers must reject rather than interpolate a
        # seam without the repeat metadata.
        expanded["schema"]=2
    return sequence,expanded


def write_plan(csv_path, output_rows, candidate, records, transform, speed, *, plain_csv=False):
    if candidate.get("status") != "JOINT_GEOMETRY_ONLY":
        raise ValueError("No fixed-X joint candidate")
    from core.conveyor_group_report import fixed_x_repeat_groups
    repeat_groups = fixed_x_repeat_groups(records)
    if any(not bool(r.get("spray_on", True)) for r in records):
        raise ValueError("Explicit spray-OFF rows are not supported")
    if any(count!=1 for count,_ in repeat_groups):
        _,candidate=expand_fixed_x_repeats(candidate,records)
    sections = copy.deepcopy(candidate["sections"])
    bounds=candidate.get("at2_speed_range_mm_s")
    if bounds is not None:
        if (not isinstance(bounds,list) or len(bounds)!=2 or
                any(isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) for x in bounds)
                or not (20<=bounds[0]<=bounds[1]<=350 or (0<bounds[0]==bounds[1]<=350 and candidate.get("atx_certified_speed_mm_s")==bounds[0]))
                or "adaptive_min_paint_speed_mm_s" in candidate):
            raise ValueError("Invalid certified AT2 speed range")
        if not plain_csv:
            raise ValueError("Adaptive AT2 export requires plain CSV and joint sidecar")
        speed=max(s["painting_speed_mm_s"] for s in sections)

    # New GUI exports are the original nine-column Cartesian CSV. Keep the
    # legacy augmented-CSV contract for older callers and imported fixtures.
    csv_columns={"t","x","y","z","qx","qy","qz","qw","group_id"}
    clean_csv=plain_csv
    if clean_csv and (not output_rows or not all(set(r)==csv_columns for r in output_rows)):
        raise ValueError("Plain CSV must contain exactly the nine Cartesian columns")
    if clean_csv and len(repeat_groups)!=len(sections):
        raise ValueError("Recorded group count differs from analysed sections")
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
        # For the nine-column format, independently compare the retained
        # editor records (before any repeats) to the analyzed group metadata.
        provenance_records=repeat_groups[index][1] if clean_csv else rows
        flags={r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in provenance_records}
        if len(flags)!=1:
            raise ValueError("Mixed internal/exterior CSV group; reanalyse separate groups")
        internal=True in flags
        selected=section.get("painting_speed_mm_s",speed)
        if (isinstance(selected,bool) or not isinstance(selected,(int,float))
                or not np.isfinite(selected) or not (min(float(speed),20.)<=selected<=float(speed))
                or (bounds is None and not internal and selected!=float(speed))
                or (bounds is not None and not bounds[0]<=selected<=bounds[1])):
            raise ValueError("Painting group speed outside approved range")
        if internal or "internal_bore" in section or "painting_speed_mm_s" in section:
            if section.get("internal_bore") is not internal or "painting_speed_mm_s" not in section:
                raise ValueError("Painting group bore provenance differs from analysis; reanalyse")
        if internal and candidate.get("internal_bore_speed_policy")!="configured_first_v1":
            raise ValueError("Old bore analysis; regenerate at configured speed first")
        if not clean_csv and (internal or any("painting_speed_mm_s" in row for row in rows)):
            if any(float(row.get("painting_speed_mm_s","nan"))!=selected for row in rows):
                raise ValueError("CSV painting speed differs from analysed section")
        reset=section.get("repeat_reset")
        expected=[str(int(reset is not None and i%reset["pose_points"]==0)) for i in range(len(rows))]
        if not clean_csv and (reset is not None or any("repeat_pass_start" in r for r in rows)):
            if [str(r.get("repeat_pass_start","")) for r in rows]!=expected:
                raise ValueError("CSV repeat pass markers differ from analysed sections")
        if clean_csv:
            # Make provenance and speed explicit in the mandatory sidecar.
            section["internal_bore"]=internal
            section["painting_speed_mm_s"]=float(selected)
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
    if clean_csv:
        # Older controllers must reject instead of inferring exterior/default
        # speed or interpolating a reset seam from a plain CSV.
        payload["schema"]=3
        payload.pop("plan_sha256",None)
        # Detect accidental edits to sidecar-only metadata as well as to the
        # CSV. This is an integrity checksum, not an authorization signature.
        payload["plan_sha256"]=hashlib.sha256(json.dumps(payload,sort_keys=True,
            separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()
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
