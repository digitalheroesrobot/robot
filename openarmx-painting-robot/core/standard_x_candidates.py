"""Persistent geometric World X candidates. Never an execution certificate."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import uuid

import numpy as np


def select_positions(rows):
    """Keep every exact full sample or every tied best surface/retention sample.

    A range describes consecutive evaluated grid rows, not continuous proof.
    No rounding, interpolation or nearest-X tie-break is used for the archive.
    The existing recommendation/ranking in Standard_World_X is unchanged.
    """
    if not rows:
        return dict(status="NO_GENERATED_STROKES",positions_m=[],sampled_ranges=[],count=0,
                    surface_coverage_percent=None,retained_waypoint_percent=None)
    full=[bool(r[4]) and r[2]==100. and r[3]==100. for r in rows]
    if any(full):
        keep=full
        status="FULL_SAMPLE_COVERAGE_AND_RETENTION"
    else:
        def key(row):
            return bool(row[4]),100. if row[4] else float(row[1]),float(row[3])
        best=max(map(key,rows))
        keep=[key(row)==best for row in rows]
        status="BEST_AVAILABLE"
    selected=[r for r,k in zip(rows,keep) if k]
    ranges=[]
    start=None
    for i,k in enumerate(keep+[False]):
        if k and start is None:
            start=i
        if not k and start is not None:
            ranges.append(dict(start_m=float(rows[start][0]),end_m=float(rows[i-1][0]),
                               tested_position_count=i-start))
            start=None
    return dict(status=status,positions_m=[float(r[0]) for r in selected],
                sampled_ranges=ranges,count=len(selected),
                surface_coverage_percent=100. if selected[0][4] else float(selected[0][1]),
                retained_waypoint_percent=float(selected[0][3]),
                all_surface_samples_covered=bool(selected[0][4]))


def _array_hash(*arrays):
    h=hashlib.sha256()
    for array in arrays:
        a=np.ascontiguousarray(array)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def route_signature(strokes):
    """Identify the original generated geometry, not a modified/filtered route."""
    h=hashlib.sha256()
    for s in strokes:
        h.update(json.dumps([int(s["patch_id"]),str(s.get("pattern","")),len(s["points"])],
                            separators=(",",":")).encode())
        for p in s["points"]:
            h.update(np.asarray([*p["nozzle"],*p["surface"],*p["normal"],
                                 *p.get("surface_normal",p["normal"]),*p["quat"]],dtype="<f8").tobytes())
            h.update(np.asarray([p["face"]],dtype="<i8").tobytes())
    return h.hexdigest()


def make_archive(vertices,faces,labels,allowed,assignments,strokes,groups,world_product,
                 world_robot,settings,profile,spacing,tilt_deg,*,robot_name="robot1"):
    """Build only from the already verified complete grid, before pruning."""
    entries={}
    for gid in sorted(set(assignments.values())):
        key=str(gid)
        source=[s for s in strokes if int(s["surface_group_id"])==gid]
        info=groups.get(key)
        if source and info is None:
            raise ValueError("Missing verified World X group")
        data=select_positions(info["coverage_curve"] if info else [])
        data.update(surface_ids=sorted(int(p) for p,g in assignments.items() if g==gid),
                    source_route_sha256=route_signature(source),
                    source_waypoint_count=sum(len(s["points"]) for s in source),
                    recommended_world_x_m=float(info["world_x_m"]) if info else None,
                    tested_position_count=int(info["tested_positions"]) if info else 0)
        entries[key]=data
    return dict(schema_version=1,archive_id=uuid.uuid4().hex,
                created_utc=datetime.now(timezone.utc).isoformat(),
                status="GEOMETRIC_CANDIDATES_ONLY",robot=robot_name,
                candidate_policy="FULL_SURFACE_AND_RETENTION_ELSE_MAX_SURFACE_THEN_RETENTION",
                cad_sha256=_array_hash(np.asarray(vertices,dtype="<f8"),np.asarray(faces,dtype="<i8"),
                                       np.asarray(labels,dtype="<i8"),np.asarray(allowed,dtype=np.uint8)),
                world_product_m=np.asarray(world_product,float).tolist(),
                world_robot_m=np.asarray(world_robot,float).tolist(),
                search=dict(min_x_m=float(settings["workspace_x_min_m"]),
                            max_x_m=float(settings["workspace_x_max_m"]),
                            resolution_mm=float(settings["workspace_x_resolution_mm"])),
                profile=profile,waypoint_spacing_mm=float(spacing),geometry_tilt_deg=float(tilt_deg),
                groups=entries)


def finish_archive(archive,retained):
    """Record the actual post-filter route separately; never relabel the trace."""
    for gid,entry in archive["groups"].items():
        strokes=[s for s in retained if str(s["surface_group_id"])==gid]
        entry["retained_route_sha256"]=route_signature(strokes)
        entry["retained_waypoint_count"]=sum(len(s["points"]) for s in strokes)
        entry["source_route_unchanged"]=entry["retained_route_sha256"]==entry["source_route_sha256"]
        for s in strokes:
            s["world_x_candidate_archive_id"]=archive["archive_id"]


def save_archive(archive,directory=None):
    """Save one atomic, unique local file per completed generation."""
    if directory is None:
        base=Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share")
        directory=base/"openarmx-painting-robot"/"world_x_candidates"
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/(archive["archive_id"]+".json")
    temp=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=directory,delete=False) as f:
            temp=Path(f.name)
            json.dump(archive,f,indent=2,allow_nan=False)
            f.write("\n")
        os.replace(temp,target)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    return target
