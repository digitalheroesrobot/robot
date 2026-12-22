#!/usr/bin/env python3
"""Replay failed AT4 paint-only numerical proposals, never scene or execution."""
import argparse
import json
import zipfile

import numpy as np

from AT4_Planner import prepare, paint_candidate, PlanRejected, full_pose_ik
from Axial_IK import AxialIK


def replay(archive, log=print):
    with zipfile.ZipFile(archive) as data:
        request=json.loads(data.read("request.json"))
        model_data=json.loads(data.read("kinematic_model.json"))
    if model_data.get("schema")!=1:
        raise ValueError("Unsupported diagnostic model schema")
    model=AxialIK(model_data["robot_description"],model_data["frame"],
                  model_data["tcp_link"],model_data["joint_names"])
    if not (np.array_equal(model.lower,model_data["position_lower"]) and
            np.array_equal(model.upper,model_data["position_upper"])):
        raise ValueError("Diagnostic model limits do not match URDF")
    limits=tuple(np.array([np.inf if x is None else x for x in model_data[key]],float)
                 for key in ("velocity","acceleration","jerk"))
    settings=request["settings"]
    stop=lambda:None
    groups=prepare(request["groups"],model,limits,settings,stop,log)
    axis=np.asarray(settings["axis"],float)
    velocity=axis*settings["conveyor"]
    failed=[]
    for item in groups:
        label=f"Group {item['group']} stroke {item['stroke']}"
        ref=item["ref"]
        ts=np.asarray(ref["_at4_ordered_source_times"],float)
        poses=np.asarray(item["poses"],float)
        from scipy.spatial.transform import Rotation
        changes=(Rotation.from_quat(poses[:-1,3:]).inv()*Rotation.from_quat(poses[1:,3:])).magnitude()
        log(f"{label}: {len(ts)} ordered source waypoints; smallest time interval {np.min(np.diff(ts))*1000:.6f} ms")
        for i in np.argsort(np.diff(ts))[:5]:
            log(f"  Source {i+1}->{i+2}: dt={np.diff(ts)[i]*1000:.5f} ms, "
                f"TCP distance={np.linalg.norm(poses[i+1,:3]-poses[i,:3])*1000:.5f} mm, "
                f"orientation change={np.degrees(changes[i]):.4f} deg")
        try:
            paint_candidate(ref,poses,item["check"],model,limits,
                axis*(item["start_x"]-item["x"]),velocity,stop,full_pose_ik,log)
            log(f"{label}: NUMERICAL PAINT PASS ONLY; NO COLLISION OR TRANSFER CHECKS. No motion export.")
        except PlanRejected as exc:
            failed.append(label)
            log(f"{label}: numerical paint rejected: {exc}")
    return not failed


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args=parser.parse_args()
    raise SystemExit(0 if replay(args.archive) else 1)
