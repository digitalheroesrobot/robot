"""Subprocess entry point; intentionally unavailable outside scoped Robot 2/3 isolation."""
import json
import os
from pathlib import Path
import sys
import numpy as np

def main(robot_name="robot3"):
    if robot_name not in ("robot2","robot3"): raise ValueError("Unsupported scoped robot")
    if os.environ.get("OPENARMX_ANALYSIS_ROBOT")!=robot_name or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError(f"{robot_name} stationary worker requires isolated MoveIt")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
    from core.trajectory_x_search import search
    from core.robot3_stationary import json_default
    root=Path(sys.argv[1])
    req=json.loads((root/"request.json").read_text())
    context=req["search_context"]
    with np.load(root/"mesh.npz",allow_pickle=False) as mesh:
        context.update(vertices_m=mesh["vertices"],faces=mesh["faces"])
    for key in ("world_robot","world_product"):
        context[key]=np.asarray(context[key],float)
    class Stop:
        def is_set(self): return (root/"stop").exists()
    if req["kwargs"].get("robot_name")!=robot_name: raise ValueError("Wrong worker robot")
    result=search(req["records"],np.asarray(req["product_transform"],float),req["source_unit"],
        Path(__file__).resolve().parent,search_context=context,
        progress_callback=lambda line:print(line,flush=True),stop_event=Stop(),**req["kwargs"])
    (root/"result.json").write_text(json.dumps(result,default=json_default,allow_nan=False))

if __name__=="__main__":
    main()
