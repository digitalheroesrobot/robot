"""Group-level reporting and export freshness for the offline conveyor planner."""
from collections import OrderedDict
import hashlib
import json
import numpy as np


def _group_id(record):
    return str(int(record.get("group_id", int(record.get("stroke_id", 0))+1)))


def route_signature(records, *, include_repeats=True):
    """Fingerprint the edited route, including geometry and spray method/repeats."""
    def vector(record,key):
        value=record.get(key)
        return None if value is None else np.asarray(value,dtype=float).tolist()
    data=[dict(group_id=_group_id(r), stroke_id=int(r.get("stroke_id",0)),
               position=vector(r,"nozzle_point_product"),
               quaternion=vector(r,"quaternion_product_xyzw"),
               surface=vector(r,"surface_point_product"),
               surface_source=str(r.get("surface_point_source","")),
               hole=bool(r.get("_hole_route",False)),
               face_index=None if r.get("face_index") is None else int(r["face_index"]),
               spray_on=bool(r.get("spray_on",True)), repeats=int(r.get("_repeat_count",1)) if include_repeats else 1)
          for r in records]
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def fixed_x_repeat_groups(records):
    """Validate uniform 1..99 repeat counts on contiguous spray groups."""
    groups=OrderedDict()
    previous=None
    for record in records:
        group=_group_id(record)
        count=record.get("_repeat_count",1)
        if (isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer))
                or not 1<=count<=99):
            raise ValueError("Invalid fixed-X repeat count (expected integer 1–99)")
        if group!=previous:
            if group in groups:
                raise ValueError("Non-contiguous fixed-X spray group")
            groups[group]=(int(count),[])
        elif groups[group][0]!=count:
            raise ValueError("Inconsistent repeat count within a fixed-X spray group")
        groups[group][1].append(record)
        previous=group
    return list(groups.values())


def fixed_x_route_signature(records):
    """Fixed-X geometry freshness does not depend on the number of copies."""
    fixed_x_repeat_groups(records)
    return route_signature(records,include_repeats=False)


def unsupported_moving_route(records):
    """Never silently drop legacy OFF markers or unplanned repeat passes."""
    if any(not bool(r.get("spray_on",True)) for r in records):
        return "Legacy explicit spray-OFF rows are not supported by the moving planner. Use separate spray groups with implicit transfer boundaries."
    if any(int(r.get("_repeat_count",1)) != 1 for r in records):
        return "Moving analysis currently requires one pass per recorded group. Record each required pass as its own group before analysing."
    return None


def ordered_preview_groups(preview):
    """Order already timestamped groups by time; never retime poses.

    A positive conveyor makes X order equivalent to time order; zero requires constant X. Reject overlapping
    windows rather than reordering points or fabricating a new transfer.
    """
    speed=float(preview["conveyor_speed_mm_s"])
    if not np.isfinite(speed) or speed<0:
        raise ValueError("Invalid conveyor speed.")
    groups=list(preview.get("groups") or [])
    for group in groups:
        times=np.asarray(group["times_s"],dtype=float)
        xs=np.asarray(group["world_x_m"],dtype=float)
        if (not len(times) or times.ndim!=1 or xs.shape!=times.shape
                or not np.all(np.isfinite(times)) or not np.all(np.isfinite(xs))
                or np.any(np.diff(times)<=0) or (np.any(np.diff(xs)<=0) if speed else np.any(np.diff(xs)!=0))):
            raise ValueError("Invalid conveyor group window.")
    groups.sort(key=lambda group: float(group["times_s"][0]))
    previous_t, previous_x = -np.inf, -np.inf
    for group in groups:
        if (float(group["times_s"][0])<=previous_t
                or (float(group["world_x_m"][0])<=previous_x if speed else
                    np.isfinite(previous_x) and float(group["world_x_m"][0])!=previous_x)):
            raise ValueError("Conveyor group windows overlap or run backward.")
        previous_t=float(group["times_s"][-1]); previous_x=float(group["world_x_m"][-1])
    return groups


def _pose_corrected(original, selected, dx_robot):
    xyz=("x","y","z")
    quat=("qx","qy","qz","qw")
    old_p=np.asarray([original[k] for k in xyz],dtype=float)+dx_robot
    new_p=np.asarray([selected[k] for k in xyz],dtype=float)
    old_q=np.asarray([original[k] for k in quat],dtype=float)
    new_q=np.asarray([selected[k] for k in quat],dtype=float)
    n0,n1=np.linalg.norm(old_q),np.linalg.norm(new_q)
    if not np.all(np.isfinite(np.r_[old_p,new_p,old_q,new_q])) or min(n0,n1)<=1e-12:
        raise ValueError("Invalid original/selected waypoint in conveyor report.")
    # Do not count conveyor translation or quaternion representation sign
    # changes as an actual pose correction. Include genuine tool roll/tilt.
    return (np.linalg.norm(new_p-old_p)>1e-6 or
            abs(float((old_q/n0)@(new_q/n1)))<1.-1e-7)


def build_group_report(records, static_results, preview, reference_x_m, world_x_robot_direction):
    """Include every source group, including unplanned and stopped groups."""
    direction=np.asarray(world_x_robot_direction,dtype=float)
    if direction.shape!=(3,) or not np.all(np.isfinite(direction)) or not np.isclose(np.linalg.norm(direction),1.,atol=1e-8,rtol=0):
        raise ValueError("Invalid World X direction.")
    rows=OrderedDict()
    record_ids=[]
    for record in records:
        gid=_group_id(record); record_ids.append(gid)
        row=rows.setdefault(gid,dict(group_id=gid,total=0,static_pass=0,static_corrected=0,
            static_x_m=None,start_x_m=None,end_x_m=None,planned=0,corrected=0,status="NOT PLANNED"))
        row["total"]+=1
    for result in static_results:
        i=int(result["index"])
        if not 0<=i<len(record_ids) or str(result["group_id"])!=record_ids[i]:
            raise ValueError("Static analysis result does not match the source group.")
        row=rows[record_ids[i]]
        if result["status"]=="PASS":
            row["static_pass"]+=1
            row["static_corrected"]+=int(bool(result["corrected"]))
    for row in rows.values():
        if row["static_pass"]==row["total"]:
            row["static_x_m"]=float(reference_x_m)

    if preview is None:
        return list(rows.values())
    ref=float(preview.get("reference_world_x_m",reference_x_m))
    seen=set()
    for group in ordered_preview_groups(preview):
        speed=float(preview["conveyor_speed_mm_s"])
        entry=float(preview["entry_world_x_m"])
        if not np.isfinite(speed) or speed<0. or not np.allclose(group["world_x_m"],entry+np.asarray(group["times_s"])*speed/1000.,atol=1e-8,rtol=0):
            raise ValueError("Conveyor report disagrees with the configured conveyor clock.")
        gid=str(group["group_id"])
        if gid not in rows: raise ValueError("Unknown conveyor group.")
        row=rows[gid]
        indices=group["row_indices"]; xs=group["world_x_m"]
        selected=group["targets"]; original=group["original_targets"]
        if not len(indices)==len(xs)==len(selected)==len(original):
            raise ValueError("Incomplete conveyor group report.")
        for idx,x,p0,p1 in zip(indices,xs,original,selected):
            idx=int(idx)
            if not 1<=idx<=len(record_ids) or record_ids[idx-1]!=gid or idx in seen:
                raise ValueError("Conveyor group coverage does not match the original route.")
            seen.add(idx)
            row["planned"]+=1
            row["corrected"]+=int(_pose_corrected(p0,p1,(float(x)-ref)*direction))
        if row["start_x_m"] is None:
            row["start_x_m"]=float(xs[0])
        row["end_x_m"]=float(xs[-1])
        row["status"]="KINEMATIC PREVIEW" if row["planned"]==row["total"] else "PARTIAL PREVIEW"

    for failure in preview.get("failures") or []:
        gid=str(failure[0])
        if gid in rows:
            rows[gid]["status"]=str(failure[-1])
    if preview.get("status")=="TIMED_KINEMATIC_PREVIEW" and (len(seen)!=len(records) or preview.get("failures")):
        raise ValueError("A complete conveyor preview is missing source waypoints.")
    # Completed planned groups first in World X order, unresolved groups last
    # in original order; table reflects the same order as the CSV.
    return sorted(rows.values(),key=lambda r: (r["start_x_m"] is None,r["start_x_m"] or 0.))
