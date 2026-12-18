"""Private CAD mesh payload shared by startup and pre-analysis registration."""
from pathlib import Path
import sys
import numpy as np

SCALE_TO_METERS={"mm":.001,"cm":.01,"m":1.,"in":.0254,"ft":.3048}


def save_collision_payload(path,mesh,source_unit,world,robot,frame):
    scale=SCALE_TO_METERS.get(str(source_unit).lower())
    if scale is None:
        raise ValueError("Select the actual CAD coordinate unit before collision registration.")
    # Exact loaded STEP tessellation, not viewer actor geometry or a bounding box.
    np.savez(path,vertices=np.asarray(mesh.vertices,dtype=float),
             faces=np.asarray(mesh.faces,dtype=np.int64),scale=scale,
             world=np.asarray(world,dtype=float),robot=np.asarray(robot,dtype=float),frame=str(frame))


def collision_command(reachability_dir,payload):
    return [sys.executable,"-u",str(Path(reachability_dir)/"Product_Collision.py"),
            str(payload),"--idle-simulation"]
