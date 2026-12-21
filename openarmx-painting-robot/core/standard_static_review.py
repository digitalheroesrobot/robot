"""Recheck bounded numerical Cartesian candidates with original CAD checks."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation


def corrected_strokes(original, trial, gid, spacing, footprint):
    from core.standard_drafts import control_indices
    result=[]; previous=(-1,0)
    for record in trial["strokes"]:
        i=record["stroke_index"]
        if type(i) is not int or not 0<=i<len(original):
            raise ValueError("Invalid static stroke sequence")
        start=record.get("point_start",0); end=record.get("point_end",len(original[i]["points"]))
        if (type(start) is not int or type(end) is not int
                or not 0<=start<end<=len(original[i]["points"]) or end-start<2
                or i<previous[0] or (i==previous[0] and start<=previous[1])):
            raise ValueError("Invalid or overlapping static stroke range")
        previous=(i,end)
        stroke=copy.deepcopy(original[i])
        if stroke.get("pattern","").startswith("internal_") and (start!=0 or end!=len(stroke["points"])):
            raise ValueError("Internal pass cannot be split")
        stroke["points"]=stroke["points"][start:end]
        if str(stroke["surface_group_id"])!=gid:
            raise ValueError("Static stroke belongs to another group")
        poses=np.asarray(record["poses"],float)
        if poses.shape!=(len(stroke["points"]),7) or not np.isfinite(poses).all():
            raise ValueError("Invalid static pose sequence")
        for p,pose in zip(stroke["points"],poses):
            rot=Rotation.from_quat(pose[3:])
            axis=-rot.as_matrix()[:,2]
            if record["method"]=="KINEMATIC_CARTESIAN":
                # Nominal axial IK only changes roll. Preserve CAD points and
                # direction exactly so rechecking coverage cannot gain/lose
                # a boundary sample from a frame round-trip.
                if (not np.allclose(p["nozzle"],pose[:3],rtol=0,atol=1e-8)
                        or not np.allclose(p["normal"],axis,rtol=0,atol=1e-8)):
                    raise ValueError("Nominal kinematic path unexpectedly changed spray geometry")
            else:
                p["nozzle"]=pose[:3].copy()
                p["normal"]=axis
            p["quat"]=rot.as_quat()
        # Keep the original CAD nominal reference: the full analyser must not
        # apply another correction relative to an already tilted candidate.
        stroke["_analysis_nominal_points"]=copy.deepcopy(original[i]["points"][start:end])
        stroke["_analysis_nominal_control_indices"]=control_indices(stroke["_analysis_nominal_points"],spacing,footprint)
        stroke["control_indices"]=control_indices(stroke["points"],spacing,footprint)
        stroke["recommended_world_x_m"]=float(trial["x"])
        stroke["static_path_method"]=record["method"]
        result.append(stroke)
    return result


def review_trials(original, groups, trial_groups, *, spacing, footprint, evaluate, cancel):
    """Rank actual checked coverage; never recommend untouched geometry.

    A failed process check withholds the trial conservatively. Full robot
    collision and interstroke transfer checks are deferred to Analyse Trajectory 2.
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
                               finished=bool(trial["finished"]),strokes=strokes,
                               reason=trial.get("reason",""),geometry_rejected=trial.get("geometry_rejected",0)))
        best=choose_trial(trials,info["reference_x_m"])
        traces[gid]=[{k:v for k,v in t.items() if k!="strokes"} for t in trials]
        if best is not None and best["strokes"] and best["coverage_percent"]>0:
            chosen[gid]=best
    return chosen,traces


def select_static_routes(groups, chosen, traces):
    """No geometry-only recommendation or accepted candidate, even on total failure."""
    strokes=[]; statuses=[]
    for gid,info in groups.items():
        info["geometric_world_x_m"]=info["world_x_m"]
        info["static_curve"]=traces[gid]
        info["world_x_m"]=None
        info["static_recommended_world_x_m"]=None
        if gid not in chosen:
            continue
        best=chosen[gid]
        info["world_x_m"]=info["static_recommended_world_x_m"]=best["x"]
        row=next(row for row in info["coverage_curve"] if row[0]==best["x"])
        info["percent"],info["retained_percent"]=row[2],row[3]
        if "total" in info:
            info["geometric_count"]=round(row[2]*info["total"]/100.)
            info["retained_count"]=round(row[3]*info["total"]/100.)
        for stroke in best["strokes"]:
            strokes.append(stroke)
            statuses.append(["STATIC_PATH_VALIDATED"]*len(stroke["points"]))
    return strokes,{"robot1":statuses}
