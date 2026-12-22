"""ATX adaptive speed workflow: dense CAD generation and offline simulation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from core.atx_group_availability import group_availability
from core.standard_waypoints import generate
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime


def prepare_geometry(catalogue,vertices,faces,labels,allowed,profile,spacing,tilt,stop,progress):
    availability=group_availability(catalogue)
    groups=[]
    for gid,info in availability.items():
        windows=[w for w in info["fully_available_x_m"] if w[1]>w[0]+1e-9]
        if not windows:raise ValueError(f"Group {gid}: no full-availability ATX window of positive length. Rerun ATX with a larger budget.")
        groups.append(dict(group=gid,pose_count=info["total"],windows=windows,strokes=[]))
    selected=catalogue["selected_surface_ids"]
    assignments={int(k):int(v) for k,v in catalogue["surface_groups"].items()}
    methods={int(k):v for k,v in catalogue["surface_methods"].items()}
    # Only now generate the denser direct CAD controls. Every knot passes the
    # same full-mesh independent geometry checks as ATX. No across-gap joins.
    anchors={}
    for pose in catalogue["poses"]:
        anchors.setdefault(int(pose["surface_id"]),[]).append(pose)
    geometry=generate(vertices,faces,labels,allowed,selected,profile,spacing,
        methods=methods,geometry_tilt_deg=tilt,independent_poses=True,
        independent_spacing_mm=spacing,independent_anchors=anchors,cancel=stop,progress=progress)
    if geometry["rejected"] and sum(geometry["rejected"].values()):
        raise ValueError(f"Dense geometry contains rejected samples: {geometry['rejected']}. "
                         "No complete schedule will be exported; refine selected surfaces or regenerate.")
    by_group={g["group"]:g for g in groups}
    spatial={}; internal_patches=set()
    for i,raw in enumerate(geometry["strokes"],1):
        stop()
        patch=int(raw["patch_id"])
        points=[]
        for p in raw["points"]:
            if p["face"]<0:raise ValueError("Dense stroke contains a missing surface witness")
            data=dict(nozzle_mm=np.asarray(p["nozzle"]).tolist(),surface_mm=np.asarray(p["surface"]).tolist(),
                quat_xyzw=np.asarray(p["quat"]).tolist(),face=int(p["face"]))
            if points and np.linalg.norm(np.asarray(data["nozzle_mm"])-points[-1]["nozzle_mm"])<1e-6:continue
            points.append(data)
        if len(points)<2:raise ValueError(f"Surface {patch}: isolated control cannot form a paint stroke")
        local=np.asarray([p["nozzle_mm"] for p in points])
        length=float(np.linalg.norm(np.diff(local,axis=0),axis=1).sum())
        if length<=0:raise ValueError("Degenerate dense stroke")
        by_group[assignments[patch]]["strokes"].append(dict(id=i,group=assignments[patch],surface=patch,
            length_mm=length,points=points,internal=raw.get("pattern","").startswith("internal_")))
        spatial.setdefault(patch,[]).extend(points)
        if raw.get("pattern","").startswith("internal_"):internal_patches.add(patch)
    if set(spatial)!=set(selected):raise ValueError("Dense generation did not retain every selected surface")
    # Require every exterior anchor to survive CAD regeneration exactly,
    # including the target hit and spray axis (roll remains free in ATX).
    # Internal bore generation has its own entry/withdrawal lattice; keep
    # its existing nearest-sample acceptance bound, not a relaxed tolerance.
    trees={patch:cKDTree([p["nozzle_mm"] for p in pts]) for patch,pts in spatial.items()}
    for pose in catalogue["poses"]:
        stop()
        patch=pose["surface_id"]
        distance,index=trees[patch].query(pose["nozzle_mm"])
        if patch in internal_patches:
            matched=distance<=spacing*.55+.1
        else:
            axis=Rotation.from_quat(pose["quat_xyzw"]).as_matrix()[:,2]
            matched=False
            for j in trees[patch].query_ball_point(pose["nozzle_mm"],1e-4):
                p=spatial[patch][j]
                if (np.linalg.norm(np.asarray(p["surface_mm"])-pose["surface_mm"])<=1e-4
                    and np.linalg.norm(Rotation.from_quat(p["quat_xyzw"]).as_matrix()[:,2]-axis)<=1e-5):
                    matched=True;break
        if not matched:
            raise ValueError(f"Dense geometry lost ATX pose {pose['pose_id']} (surface {patch}, "
                f"group {pose['group_id']}, nearest TCP {distance:.4f} mm); no partial export")
    progress(f"[ATX SPEED] All {len(catalogue['poses'])} saved sparse poses retained or matched by checked CAD geometry.")
    return groups


def run_adaptive(catalogue,vertices,faces,labels,allowed,profile,spacing,product,robot,settings,
                 cancel_event,*,directory,progress_callback):
    def stop():
        if cancel_event.is_set():raise RuntimeError("ATX adaptive planning cancelled")
    groups=prepare_geometry(catalogue,vertices,faces,labels,allowed,profile,spacing,
        settings["tilt_deg"],stop,progress_callback)
    for g in groups:
        length=sum(s["length_mm"] for s in g["strokes"])
        for lo,hi in g["windows"]:
            seconds=(hi-lo)/settings["conveyor"]
            progress_callback(f"[ATX SPEED] Group {g['group']}: X={lo:.6f}–{hi:.6f}, "
                f"path={length:.2f} mm, window={seconds:.3f}s, minimum average={length/seconds:.2f} mm/s (before ramps/transfers)")
    base=np.linalg.inv(robot)@product
    request=dict(groups=groups,catalogue=catalogue,base=base.tolist(),settings=settings)
    directory=Path(directory)
    with tempfile.TemporaryDirectory(prefix="robot1_atx_adaptive_") as tmp:
        root=Path(tmp)
        (root/"request.json").write_text(json.dumps(request,allow_nan=False),encoding="utf-8")
        np.savez(root/"mesh.npz",vertices=vertices/1000.,faces=faces)
        cmd=Robot1ReachabilityRuntime(directory.parent).sourced_command(
            ["/usr/bin/python3","-u",directory/"ATX_Adaptive_Simulation.py",root])
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with open(root/"log","w",encoding="utf-8") as log,open(root/"log","r",encoding="utf-8",errors="replace") as reader:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            tail=[]
            try:
                while proc.poll() is None:
                    if cancel_event.is_set():(root/"stop").touch()
                    for line in reader.readlines():
                        tail.append(line);tail=tail[-30:];progress_callback(line.rstrip())
                    time.sleep(.1)
            finally:
                if proc.poll() is None:
                    (root/"stop").touch();proc.wait()
            for line in reader.readlines():tail.append(line);progress_callback(line.rstrip())
            stop()
            if proc.returncode or not (root/"result.json").exists() or not (root/"result.csv").exists():
                raise RuntimeError("ATX adaptive planning failed; no export:\n"+"".join(tail[-20:]))
        result=json.loads((root/"result.json").read_text(encoding="utf-8"))
        result["csv"]=(root/"result.csv").read_bytes()
    return result
