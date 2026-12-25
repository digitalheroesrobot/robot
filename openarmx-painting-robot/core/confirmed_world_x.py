"""Confirmed per-surface-group stationary planning and separate fixed-X exports."""
import copy
import csv
from pathlib import Path
import tempfile
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

FIELD = "_standard_confirmed_world_x_m"
BATCH = "_standard_confirmed_x_batch_id"


def confirmed_x(rows, current):
    tagged = [r for r in rows if FIELD in r]
    if not tagged:
        return float(current)
    if len(tagged)!=len(rows):
        raise ValueError("Only some rows have confirmed World X; regenerate the group.")
    values=np.asarray([r[FIELD] for r in rows],float)
    if not np.isfinite(values).all() or np.max(abs(values-values[0]))>1e-9:
        raise ValueError("Inconsistent confirmed World X within a surface group.")
    return float(values[0])


def confirm_strokes(strokes, choices):
    """Retain product-local geometry and explicitly confirmed group positions."""
    batch=uuid.uuid4().hex
    for s in strokes:
        gid=str(s["surface_group_id"])
        if gid not in choices or not np.isfinite(choices[gid]):
            raise ValueError("Every generated surface group requires a confirmed X.")
        s["confirmed_world_x_m"]=float(choices[gid])
        s["confirmed_x_batch_id"]=batch


def confirmed_choices(result, strokes):
    """Offer only the recommendation and actually sampled archive positions."""
    groups=result.get("world_x_groups",{})
    archive=(result.get("world_x_candidate_archive") or {}).get("groups",{})
    ids=sorted({str(s["surface_group_id"]) for s in strokes},key=int)
    output={}
    for gid in ids:
        info=groups.get(gid)
        if info is None:
            raise ValueError(f"Group {gid} has no World X recommendation.")
        best=float(info["world_x_m"])
        values=[float(x) for x in archive.get(gid,{}).get("positions_m",[])]
        if not np.isfinite([best,*values]).all():
            raise ValueError("Invalid sampled World X")
        output[gid]=[best,*sorted({x for x in values if abs(x-best)>1e-9},key=lambda x:(abs(x-best),x))]
    return output


def group_records(rows, result):
    """Use exact corrected source poses from the complete authoritative AT2 report."""
    records=copy.deepcopy(rows)
    if len(records)!=len(result["results"]):
        raise ValueError("Incomplete group report")
    for i,(r,answer) in enumerate(zip(records,result["results"])):
        if answer["index"]!=i or answer["status"]!="PASS":
            raise ValueError("Incomplete group report")
        r["nozzle_point_product"]=np.asarray(answer["product_position_source_units"],float)
        quat=np.asarray(answer["product_quaternion_xyzw"],float)
        r["quaternion_product_xyzw"]=Rotation.from_quat(quat).as_quat()
        r["spray_direction_product"]=Rotation.from_quat(quat).as_matrix()[:,2]
        r["group_id"]=int(answer["group_id"])
        r["stroke_id"]=int(answer["group_id"])-1
        r["_reachability_status"]="CORRECTED_REACHABLE" if answer.get("corrected") else "ORIGINAL_REACHABLE"
        r["_fixed_x_dynamic_status"]="PREFLIGHT_PASSED"
        if i in result.get("fixed_x_hole_indices",[]):
            r["_hole_route"]=True
            r["surface_point_source"]="HOLE_INSERTION_PLANE"
    return records


def export_group_jobs(directory, report, source_unit, speed):
    """Publish separate CSV/plan pairs, never a cross-X execution plan."""
    from core.trajectory_reachability import _unit_scale_to_meters
    from core.trajectory_csv_transform import transform_csv_rows
    from core.painting_plan_export import expand_fixed_x_repeats,write_plan
    groups=report.get("groups",[])
    if report.get("stopped") or not groups or any(not g.get("validated_job") for g in groups):
        raise ValueError("All groups must pass full stationary preflight before export.")
    if any(g["validated_job"]["plan"].get("status")!="JOINT_GEOMETRY_ONLY" for g in groups):
        raise ValueError("Moving side pose preflight is not a stationary joint plan. Run AT4 for compensated export.")
    directory=Path(directory)
    scale=_unit_scale_to_meters(source_unit)
    # Stage the whole job set before publishing a new unique directory.
    with tempfile.TemporaryDirectory(prefix=".confirmed-x-",dir=directory) as tmp:
        stage=Path(tmp)/"jobs"; stage.mkdir()
        for i,g in enumerate(groups,1):
            job=g["validated_job"]; plan=job["plan"]; records=job["records"]
            if not np.isclose(plan["world_x_m"],g["selected_x_m"],atol=1e-9,rtol=0):
                raise ValueError("Plan X differs from validated X")
            sequence,_=expand_fixed_x_repeats(plan,records)
            output=[]
            for j,(r,gid) in enumerate(sequence):
                p=np.asarray(r["nozzle_point_product"])*scale
                q=r["quaternion_product_xyzw"]
                row=dict(zip(("x","y","z","qx","qy","qz","qw"),[f"{v:.9f}" for v in [*p,*q]]))
                output.append(dict(t=f"{j*.01:.2f}",**row,group_id=str(gid)))
            transform=np.asarray(job["robot_product_transform"])
            output=list(transform_csv_rows(output,transform))
            path=stage/f"group_{i:03d}_X_{g['selected_x_m']:.6f}.csv"
            with path.open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=["t","x","y","z","qx","qy","qz","qw","group_id"])
                writer.writeheader(); writer.writerows(output)
            write_plan(path,output,plan,records,transform,speed,plain_csv=True)
        dest=directory/("stationary_groups_"+uuid.uuid4().hex[:12])
        stage.rename(dest)
    return dest
