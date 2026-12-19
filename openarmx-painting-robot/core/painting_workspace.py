"""Read-only bridge from the current drawn poses to the standalone scanner."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from core.conveyor_preview import rigid_transform
from core.trajectory_reachability import (_unit_scale_to_meters, _normalized_quaternion,
    _recorded_axial_distance_m, _is_hole_record)


def workspace_request(records, source_unit, world_robot, world_product, motion,
                      paint_speed_mm_s, spacing_mm, *, x_limits=None):
    wr, wp = rigid_transform(world_robot), rigid_transform(world_product)
    transform = np.linalg.inv(wr) @ wp
    scale = _unit_scale_to_meters(source_unit)
    groups = []
    last = None
    for i, record in enumerate(records, 1):
        point = np.asarray(record["nozzle_point_product"],dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"Invalid waypoint {i}")
        quat = _normalized_quaternion(record["quaternion_product_xyzw"])
        if not _is_hole_record(record,point,scale):
            distance = _recorded_axial_distance_m(record,point,quat,scale)
            if distance is None or distance < .05-1e-8:
                raise ValueError(f"Waypoint {i}: cannot verify minimum 50 mm surface gap.")
        group_id = str(record.get("group_id",1))
        stroke = (group_id,str(record.get("stroke_id",group_id)))
        if stroke != last:
            groups.append([])
            last=stroke
        xyz=transform[:3,:3] @ (point*scale) + transform[:3,3]
        q=(Rotation.from_matrix(transform[:3,:3])*Rotation.from_quat(quat)).as_quat()
        groups[-1].append(dict(row_index=i,group_id=group_id,
            **dict(zip(("x","y","z","qx","qy","qz","qw"), map(float,[*xyz,*q])))))
    if not groups or any(len(g)<2 for g in groups):
        raise ValueError("Draw or import at least two points in every scanned group.")
    return dict(robot="robot1",reference_x=float(wp[0,3]),
                direction=(wr[:3,:3].T @ np.array([1.,0.,0.])).tolist(),
                world_robot=wr.tolist(),world_product=wp.tolist(),
                speed=float(motion["workspace_conveyor_speed_mm_s"])/1000.,
                step=float(motion["workspace_x_resolution_mm"])/1000.,
                paint_speed=float(paint_speed_mm_s)/1000.,spacing=float(spacing_mm)/1000.,
                x_limits=x_limits,groups=groups)


def run_workspace_scan(request, reachability_dir, *, progress_callback=None, stop_event=None):
    script=Path(reachability_dir)/"Painting_Workspace.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    with tempfile.TemporaryDirectory(prefix="openarmx_workspace_") as temporary:
        root=Path(temporary)
        source,output,log = root/"request.json",root/"output.json",root/"scan.log"
        source.write_text(json.dumps(request,allow_nan=False))
        with log.open("w") as stdout, log.open("r") as reader:
            from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
            command=Robot1ReachabilityRuntime(Path(reachability_dir).parent).sourced_command(
                [sys.executable,"-u",str(script),str(source),str(output)])
            process=subprocess.Popen(command, stdout=stdout,stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("Workspace scan cancelled. No result was published.")
                    for line in reader.readlines():
                        if progress_callback:
                            progress_callback(line.rstrip())
                    time.sleep(.1)
                for line in reader.readlines():
                    if progress_callback:
                        progress_callback(line.rstrip())
                if process.returncode != 0 or not output.is_file():
                    raise RuntimeError("Workspace scan failed: "+log.read_text()[-1500:])
                return json.loads(output.read_text())
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
