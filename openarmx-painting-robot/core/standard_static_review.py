"""Recheck private MoveIt candidates with the original CAD-process checks."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation


def corrected_strokes(original, trial, gid, spacing, footprint):
    from core.standard_drafts import control_indices
    result=[]; previous=-1
    for record in trial["strokes"]:
        i=record["stroke_index"]
        if type(i) is not int or not previous<i<len(original):
            raise ValueError("Invalid static stroke sequence")
        previous=i; stroke=copy.deepcopy(original[i])
        if str(stroke["surface_group_id"])!=gid:
            raise ValueError("Static stroke belongs to another group")
        poses=np.asarray(record["poses"],float)
        if poses.shape!=(len(stroke["points"]),7) or not np.isfinite(poses).all():
            raise ValueError("Invalid static pose sequence")
        for p,pose in zip(stroke["points"],poses):
            rot=Rotation.from_quat(pose[3:])
            p["nozzle"]=pose[:3].copy()
            p["quat"]=rot.as_quat()
            p["normal"]=-rot.as_matrix()[:,2]
        stroke["control_indices"]=control_indices(stroke["points"],spacing,footprint)
        stroke["recommended_world_x_m"]=float(trial["x"])
        stroke["static_path_method"]=record["method"]
        result.append(stroke)
    return result


def review_trials(original, groups, trial_groups, *, spacing, footprint, evaluate, cancel):
    """Rank actual checked coverage; keep untouched geometry if no trial passes.

    A failed process check invalidates the entire connected chain because
    later approach paths depend on the preceding accepted endpoint.
    """
    from Standard_Static_X import choose_trial
    chosen={}; traces={}
    for gid,info in groups.items():
        seen=set(); trials=[]
        grid={row[0] for row in info["coverage_curve"]}
        for trial in trial_groups.get(gid,[]):
            cancel()
            x=trial["x"]
            if x not in grid or x in seen:
                raise ValueError("Invalid static X trace")
            seen.add(x)
            strokes=corrected_strokes(original,trial,gid,spacing,footprint)
            if strokes:
                stats=evaluate(gid,strokes)
                blocked=bool(stats["blocked_stroke_indices"])
                percent=None if blocked else float(stats["after_percent"])
                complete=not blocked and bool(stats["all_samples_covered"])
            else:
                percent=0.; complete=False
            trials.append(dict(x=x,coverage_percent=percent,complete=complete,
                               finished=bool(trial["finished"]),strokes=strokes))
        best=choose_trial(trials,info["reference_x_m"])
        traces[gid]=[{k:v for k,v in t.items() if k!="strokes"} for t in trials]
        if best is not None and best["strokes"] and best["coverage_percent"]>0:
            chosen[gid]=best
    return chosen,traces
