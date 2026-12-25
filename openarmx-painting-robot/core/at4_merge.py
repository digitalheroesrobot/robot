"""Merge existing AT4 painting-only exports; never plan a transfer or execute."""
import csv
from decimal import Decimal, InvalidOperation
import io
import json
import math
import os
from pathlib import Path
import tempfile

from core.trajectory_4 import AT4_WAYPOINT_COLUMNS


def _number(value, label):
    try:
        result=Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {label}") from exc
    if not result.is_finite() or not math.isfinite(float(result)):
        raise ValueError(f"Invalid {label}")
    return result


def _close(a,b, tolerance):
    return abs(a-b)<=Decimal(tolerance)


def _read_pair(path, speed, robot_name="robot1"):
    path=Path(path)
    if path.suffix.lower()!=".csv":
        raise ValueError(f"{path.name}: select compensated CSV files only")
    sidecar=Path(str(path)+".joints.json")
    if not sidecar.is_file():
        raise ValueError(f"{path.name}: matching {sidecar.name} is missing")
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=AT4_WAYPOINT_COLUMNS:
            raise ValueError(f"{path.name}: not an AT4 compensated waypoint CSV")
        rows=list(reader)
    with sidecar.open(encoding="utf-8") as f:
        groups=json.load(f)
    if len(rows)<2 or not isinstance(groups,list) or not groups:
        raise ValueError(f"{path.name}: missing complete painting groups")
    times=[]; positions=[]; by_group={}
    previous=None
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"{path.name}: malformed waypoint row")
        t=_number(row["t"],"CSV time")
        x=_number(row["world_x_m"],"CSV World X")
        if t<0 or (times and t<=times[-1]):
            raise ValueError(f"{path.name}: times must strictly increase")
        if times and not _close(x,positions[0]+(t-times[0])*speed,"0.000000003"):
            raise ValueError(f"{path.name}: conveyor speed/clock differs from configured speed")
        pose=[float(_number(row[k],k)) for k in ("x","y","z","qx","qy","qz","qw")]
        if abs(math.sqrt(sum(v*v for v in pose[3:]))-1)>1e-7:
            raise ValueError(f"{path.name}: invalid pose quaternion")
        gid=row["group_id"]
        if not gid or (gid!=previous and gid in by_group):
            raise ValueError(f"{path.name}: discontinuous or missing group ID")
        by_group.setdefault(gid,[]).append(len(times))
        previous=gid
        times.append(t); positions.append(x)
    if len(by_group)!=len(groups):
        raise ValueError(f"{path.name}: CSV/JSON group count mismatch")
    for (gid,indices),group in zip(by_group.items(),groups):
        if (not isinstance(group,dict) or str(group.get("group_id"))!=gid
                or group.get("validation_scope")!="PAINT_ONLY_SIMULATION"
                or group.get("execution_preflight_required") is not True
                or group.get("executable") is not False):
            raise ValueError(f"{path.name}: JSON is not a matching painting-only export")
        if group.get("robot_name","robot1")!=robot_name or (robot_name in ("robot2","robot3") and
                group.get("joint_names")!=[f"openarmx_{robot_name}_left_joint{i}" for i in range(1,8)]):
            raise ValueError(f"{path.name}: robot identity or joint order differs")
        velocity=_number(group.get("velocity"),"painting velocity")
        if not (Decimal(".03")<=velocity<=Decimal(".3") if robot_name=="robot1" else 0<velocity<=Decimal(".35")):
            raise ValueError(f"{path.name}: invalid painting velocity")
        joints=group.get("joints"); ts=group.get("time_s"); xs=group.get("world_x_m")
        if (len(indices)<2 or any(not isinstance(v,list) or len(v)!=len(indices)
                                 for v in (joints,ts,xs))):
            raise ValueError(f"{path.name}: CSV/JSON sample count mismatch in group {gid}")
        for index,joint,t,x in zip(indices,joints,ts,xs):
            if not _close(_number(t,"JSON time"),times[index],"0.000000001") or not _close(
                    _number(x,"JSON World X"),positions[index],"0.000000002"):
                raise ValueError(f"{path.name}: CSV/JSON time or World X mismatch")
            if not isinstance(joint,list) or len(joint)!=7:
                raise ValueError(f"{path.name}: invalid seven-joint sample")
            for value in joint:
                _number(value,"joint position")
    return dict(path=path,rows=rows,groups=groups,times=times,positions=positions,by_group=by_group)


def merge_at4_pairs(paths, conveyor_mm_s, robot_name="robot1"):
    """Return CSV/JSON payloads aligned to earliest World X at t=0.

    Input waypoints, joint samples, speeds, group durations and within-file gaps
    are unchanged. Only a single time offset per file and unique group IDs
    change. No transfer samples or motion/controller authorization are created.
    """
    if robot_name not in ("robot1","robot2","robot3"): raise ValueError("Unsupported robot")
    speed=_number(conveyor_mm_s,"conveyor speed")/1000
    if speed<=0:
        raise ValueError("Conveyor speed must be positive")
    paths=[Path(p) for p in paths]
    if len(paths)<2 or len({p.resolve() for p in paths})!=len(paths):
        raise ValueError("Select at least two different compensated CSV files")
    inputs=sorted((_read_pair(p,speed,robot_name) for p in paths),key=lambda d:d["positions"][0])
    origin=inputs[0]["positions"][0]
    rows=[]; groups=[]; gaps=[]; previous_t=None; previous_x=None; previous_path=None
    for item in inputs:
        first=(item["positions"][0]-origin)/speed
        offset=first-item["times"][0]
        if previous_t is not None:
            gap=first-previous_t
            if gap<=0 or item["positions"][0]<=previous_x:
                raise ValueError(f"Overlapping or touching painting windows: {previous_path.name} and {item['path'].name}; no positive transfer time")
            gaps.append(dict(before=previous_path.name,after=item["path"].name,
                             start_s=float(previous_t),end_s=float(first),duration_s=float(gap)))
        for (old_gid,indices),group in zip(item["by_group"].items(),item["groups"]):
            gid=str(len(groups)+1)
            shifted=[item["times"][i]+offset for i in indices]
            # The CSV and JSON share exactly the same numeric clock.
            if previous_t is not None and shifted[0]<=previous_t:
                raise ValueError("Merged trajectory contains overlapping groups")
            if any(float(b)<=float(a) for a,b in zip(shifted,shifted[1:])):
                raise ValueError("Merged time precision cannot preserve every sample")
            new_group=dict(group,group_id=gid,time_s=[float(t) for t in shifted])
            groups.append(new_group)
            for index,t in zip(indices,shifted):
                row=dict(item["rows"][index],t=format(t,"f"),group_id=gid)
                rows.append([row[k] for k in AT4_WAYPOINT_COLUMNS])
            previous_t=shifted[-1]
        previous_x=item["positions"][-1]
        previous_path=item["path"]
    stream=io.StringIO(newline="")
    writer=csv.writer(stream);writer.writerow(AT4_WAYPOINT_COLUMNS);writer.writerows(rows)
    return dict(csv=stream.getvalue().encode("utf-8"),
                joints=json.dumps(groups,allow_nan=False,indent=2).encode("utf-8"),
                files=len(inputs),groups=len(groups),samples=len(rows),gaps=gaps,
                conveyor_mm_s=float(speed*1000),duration_s=float(previous_t))


def save_merged_at4(path, result):
    """Publish matched pair exclusively; never overwrite or create .plan.json."""
    path=Path(path)
    if path.suffix.lower()!=".csv":
        raise ValueError("Select a CSV filename")
    joint=Path(str(path)+".joints.json")
    reserved=(path,joint,Path(str(path)+".plan.json"),
              path.with_name(path.stem+"_analysis.csv"))
    if any(p.exists() or p.is_symlink() for p in reserved):
        raise ValueError("Choose a new filename; existing CSV or JSON will not be overwritten")
    published=[]
    with tempfile.TemporaryDirectory(prefix=".at4-merge-",dir=path.parent) as tmp:
        staged=[Path(tmp)/"waypoints.csv",Path(tmp)/"joints.json"]
        staged[0].write_bytes(result["csv"]); staged[1].write_bytes(result["joints"])
        try:
            for src,dst in ((staged[1],joint),(staged[0],path)):
                os.link(src,dst); published.append(dst)
        except BaseException:
            for dst in published:
                dst.unlink(missing_ok=True)
            raise
    return path,joint
