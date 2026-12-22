"""Generate independent CAD controls and run the verified offline ROS scan."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from core.standard_waypoints import generate,generate_standard_geometry
from core.standard_drafts import control_indices
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime


def _legacy_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,*,
                             surface_groups,methods,tilt_deg,stop,progress_callback):
    geometry=generate(vertices,faces,labels,allowed,selected,profile,spacing,
                      methods=methods,geometry_tilt_deg=tilt_deg,independent_poses=True,
                      cancel=stop,progress=progress_callback)
    poses=[]
    seen=set()
    for stroke in geometry["strokes"]:
        patch=int(stroke["patch_id"])
        points=stroke["points"]
        for i in control_indices(points,spacing,geometry["footprint_mm"]):
            p=points[i]
            if p["face"]<0: continue
            key=(patch,tuple(np.round(p["nozzle"],6)),tuple(np.round(p["normal"],8)))
            if key in seen: continue
            seen.add(key)
            poses.append(dict(pose_id=len(poses)+1,surface_id=patch,group_id=int(surface_groups[patch]),
                face=int(p["face"]),nozzle_mm=np.asarray(p["nozzle"]).tolist(),
                surface_mm=np.asarray(p["surface"]).tolist(),quat_xyzw=np.asarray(p["quat"]).tolist()))
    if not poses: raise ValueError("No independently geometry-checked sparse waypoints")
    return poses, geometry["rejected"]


def standard_controls(geometry,surface_groups):
    """Use the same control indices as the standard waypoint draft.

    Void-plane points are not independent CAD hits; retain those only in the
    verified standard guide. Keep original stroke/point identity for Finish.
    """
    poses=[]
    for si,stroke in enumerate(geometry["strokes"]):
        patch=int(stroke["patch_id"]);points=stroke["points"]
        real=[i for i,p in enumerate(points) if p["face"]>=0]
        if not real:continue
        indexes=sorted({real[0],real[-1],*(i for i in stroke["control_indices"] if points[i]["face"]>=0)})
        for i in indexes:
            p=points[i]
            poses.append(dict(pose_id=len(poses)+1,surface_id=patch,group_id=int(surface_groups[patch]),
                face=int(p["face"]),nozzle_mm=np.asarray(p["nozzle"]).tolist(),
                surface_mm=np.asarray(p["surface"]).tolist(),quat_xyzw=np.asarray(p["quat"]).tolist(),
                standard_stroke_index=si,standard_point_index=i))
    return poses


def generate_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,*,
                             surface_groups,methods,tilt_deg,stop,progress_callback,
                             geometry_callback=lambda _:None,legacy=False):
    if legacy:
        return _legacy_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,
            surface_groups=surface_groups,methods=methods,tilt_deg=tilt_deg,stop=stop,
            progress_callback=progress_callback)
    geometry,*_=generate_standard_geometry(vertices,faces,labels,allowed,selected,profile,spacing,
        cancel=stop,progress_callback=progress_callback,methods=methods,
        geometry_tilt_deg=tilt_deg,surface_groups=surface_groups)
    poses=standard_controls(geometry,surface_groups)
    if not poses:raise ValueError("Standard waypoint generation produced no checked surface controls.")
    geometry_callback(geometry)
    for patch in selected:
        count=sum(p["surface_id"]==patch for p in poses)
        progress_callback(f"[ATX] Surface {patch}: {count} standard sparse controls.")
    return poses,geometry["rejected"]


def generate_and_scan(vertices,faces,labels,allowed,selected,profile,spacing,product,robot,motion,
                      cancel_event, *, directory,surface_groups,methods,tilt_deg,progress_callback,preview_callback=lambda _:None):
    def stop():
        if cancel_event.is_set(): raise RuntimeError("ATX cancelled")
    standard_geometry=[]
    poses,rejected=generate_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,
        surface_groups=surface_groups,methods=methods,tilt_deg=tilt_deg,stop=stop,progress_callback=progress_callback,
        geometry_callback=standard_geometry.append)
    stop()
    # Emit exactly the sparse standard CAD poses that will be scanned.  The
    # GUI owns all rendering; this worker never touches Qt or VTK widgets.
    preview_callback(poses)
    progress_callback(f"[ATX] Standard waypoints generated ({len(poses)}); automatically starting independent X analysis.")
    stop()
    directory=Path(directory)
    request=dict(product=np.asarray(product).tolist(),robot=np.asarray(robot).tolist(),poses=poses,
        lo=float(motion["workspace_x_min_m"]),hi=float(motion["workspace_x_max_m"]),
        step=float(motion["workspace_x_resolution_mm"])/1000.,
        workers=min(8,max(1,int(os.environ.get("OPENARMX_ATX_WORKERS","4")))),
        budget_s=float(os.environ.get("OPENARMX_ATX_BUDGET_S","240")))
    if not np.isfinite(request["budget_s"]) or request["budget_s"]<=0:
        raise ValueError("ATX budget must be a positive finite number of seconds")
    progress_callback(f"[ATX] {len(poses)} sparse CAD controls; no trajectory interpolation")
    with tempfile.TemporaryDirectory(prefix="robot1_atx_") as tmp:
        root=Path(tmp)
        req=root/"request.json"; mesh=root/"mesh.npz"; output=root/"result.json"; cancel=root/"stop"
        req.write_text(json.dumps(request,allow_nan=False),encoding="utf-8")
        np.savez(mesh,vertices=vertices,faces=faces)
        cmd=Robot1ReachabilityRuntime(directory.parent).sourced_command(
            ["/usr/bin/python3","-u",directory/"ATX_Pose_Feasibility.py",req,mesh,output,cancel])
        env=os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with open(root/"log","w",encoding="utf-8") as log, open(root/"log","r",encoding="utf-8",errors="replace") as reader:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            tail=[]
            try:
                while proc.poll() is None:
                    if cancel_event.is_set(): cancel.touch()
                    for line in reader.readlines():
                        tail.append(line); tail=tail[-30:]
                        progress_callback(line.rstrip())
                    time.sleep(.1)
            finally:
                # Never kill while a temporary collision scene may be active.
                if proc.poll() is None:
                    cancel.touch(); proc.wait()
            for line in reader.readlines():
                tail.append(line); progress_callback(line.rstrip())
            stop()
            if proc.returncode or not output.is_file():
                raise RuntimeError("ATX failed; no feasibility result:\n"+"".join(tail[-20:]))
        result=json.loads(output.read_text(encoding="utf-8"))
    result["geometry_rejections"]=rejected
    result["selected_surface_ids"]=list(map(int,selected))
    result["selected_group_ids"]=sorted({int(surface_groups[p]) for p in selected})
    result["surface_groups"]={str(p):int(surface_groups[p]) for p in selected}
    result["surface_methods"]={str(p):methods[p] for p in selected}
    result["product_world_transform"]=request["product"]
    result["robot_world_transform"]=request["robot"]
    result["control_generation"]="Standard geometry and coverage repair; sparse control scan"
    if standard_geometry:
        result["_standard_geometry"]=standard_geometry[0]
        result["standard_geometry_coverage"]={str(p):100.*v["covered_mm2"]/v["area_mm2"]
            for p,v in standard_geometry[0]["coverage"]["patches"].items() if v["area_mm2"]>0}
    from core.atx_catalogue import context_signature
    result["reuse_context"]=context_signature(vertices,faces,labels,allowed,profile,spacing,tilt_deg)
    return result
