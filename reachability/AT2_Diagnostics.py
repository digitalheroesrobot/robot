"""Local numerical failure evidence, never a controller plan or network upload."""
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np


def save_failure(node, targets, section, limits, seeds, alternate_seed,
                 speed, method, original_error, bore_detail, error, trace,
                 *, directory=None):
    model,v,a,j=limits
    context=getattr(node,"world_x_context",None)
    internal=getattr(node,"fixed_x_internal_rows",set())
    holes=getattr(node,"fixed_x_hole_rows",set())
    constraints=getattr(node,"alternative_constraints",{})
    windows=getattr(node,"fixed_x_side_windows",{})
    route_methods=getattr(node,"fixed_x_route_methods",{})
    def array(value):
        return None if value is None else np.asarray(value).tolist()
    def surface(i):
        c=constraints.get(i)
        if c is None:return None
        return {"tool_offset_m":array(c.tool_offset_m),"minimum_m":float(c.minimum_m),
                "maximum_m":float(c.maximum_m),"source":str(c.source)}
    payload={
        "schema":"at2_numerical_failure_v1",
        "world_x_m":getattr(context,"current_x",None),
        "world_x_robot_direction":array(getattr(context,"direction",None)),
        "speed_m_s":float(speed), "method":method,
        "roll_limit_deg":node.args.orientation_limit_deg,
        "tilt_limit_deg":node.args.fixed_x_max_tilt_deg,
        "model":{"names":list(model.names),"lower":array(model.lower),
                 "upper":array(model.upper),
                 "chain":[[array(p),array(r),i,array(axis)] for p,r,i,axis in model.chain]},
        "velocity":array(v),"acceleration":array(a),
        "jerk":[float(x) if np.isfinite(x) else None for x in j],
        "targets":[{"row":int(t.row_index),"group_id":str(getattr(t,"group_id","")),
                    "pose":[float(getattr(t,k)) for k in "x y z qx qy qz qw".split()],
                    "internal":t.row_index in internal,"hole":t.row_index in holes,
                    "route_method":route_methods.get(t.row_index,""),
                    "surface_constraint":t.row_index in constraints,
                    "surface_constraint_detail":surface(t.row_index),
                    "side_window_s":float(windows[t.row_index]) if t.row_index in windows else None}
                   for t in targets],
        "selected_poses":array(section["poses"]),
        "segments":[{"kind":str(s.get("kind","")),"positions":array(s["positions"])}
                    for s in section["segments"]],
        "source_seeds":array(seeds),"alternate_seed":array(alternate_seed),
        "original_error":original_error,"bore_detail":bore_detail,
        "optimizer_error":error,"bore_trace":list(trace)[-100:],
    }
    exterior=getattr(node,"fixed_x_exterior_windows",{})
    if exterior:
        payload["exterior_adaptive_windows"]={str(t.row_index):list(exterior[t.row_index])
            for t in targets if t.row_index in exterior}
    data=json.dumps(payload,allow_nan=False,separators=(",",":"))
    directory=Path(directory or Path.home()/".cache/openarmx/at2_failures")
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    fd,path=tempfile.mkstemp(prefix="at2_failure_"+time.strftime("%Y%m%dT%H%M%S")+"_",
                             suffix=".tmp",dir=directory)
    dest=Path(path).with_suffix(".zip")
    try:
        with os.fdopen(fd,"wb") as stream, zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("README.txt","Private numerical failure data, including robot kinematics and source poses. "
                       "No execution file, collision scene or credentials. Share only if authorized. "
                       "Disabled jerk limits are null. Numerical replay cannot certify live collision safety.\n")
            z.writestr("failure.json",data)
        os.replace(path,dest)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return str(dest)

