"""Summarize the exact ATX sampled pose catalogue, without rerunning any IK."""
import numpy as np


def _runs(grid, indexes):
    runs=[]
    for i in indexes:
        if runs and i==runs[-1][-1]+1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return [[float(grid[r[0]]),float(grid[r[-1]])] for r in runs]


def surfaces_without_sparse_controls(result):
    """Selected CAD surfaces without generated poses; not proof of unreachable IK."""
    return sorted(set(result.get("selected_surface_ids",()))-
                  {p["surface_id"] for p in result["poses"] if "surface_id" in p})


def group_availability(result):
    """Count confirmed poses per group and X; unknown is never a failed pose.

    A fully available group has all its generated sparse poses confirmed at
    that same sampled X. This does not imply a continuous or paintable path.
    """
    grid=np.asarray(result["world_x_m"],float)
    poses=result["poses"]
    groups={int(gid):[] for gid in result.get("selected_group_ids",[])}
    for i,p in enumerate(poses):
        groups.setdefault(int(p["group_id"]),[]).append(i)
    # Optional metadata from new ATX reports. Old reports remain conservative.
    bounds=result.get("reach_bound_x_m")
    candidate_counts={}
    for gid,indices in groups.items():
        total=len(indices)
        if bounds is None:
            candidate_counts[gid]=None
            continue
        delta=np.zeros(len(grid)+1,dtype=int)
        for i in indices:
            interval=bounds[i]
            if interval is None: continue
            a,b=interval
            start=np.searchsorted(grid,a,side="left")
            end=np.searchsorted(grid,b,side="right")
            delta[start]+=1; delta[end]-=1
        candidate_counts[gid]=np.cumsum(delta[:-1])
    pose_group=[int(p["group_id"]) for p in poses]
    counts={gid:np.zeros((len(grid),2),dtype=int) for gid in groups}
    station_map={}
    for s in result["stations"]:
        i=s["index"]
        station_map[i]=s
        for j in set(s["checked_ids"]): counts[pose_group[j]][i,0]+=1
        for j in {r["pose_index"] for r in s["solutions"]}: counts[pose_group[j]][i,1]+=1
    output={}
    missing=surfaces_without_sparse_controls(result)
    surface_groups=result.get("surface_groups",{})
    for gid,indices in sorted(groups.items()):
        empty_surfaces=[s for s in missing if surface_groups.get(str(s))==gid]
        total=len(indices); rows=[]
        if not total:
            output[gid]=dict(total=0,rows=[],best_pass_count=0,best_x_m=[],
                fully_available_x_m=[],complete_positions=0,surfaces_without_sparse_controls=empty_surfaces)
            continue
        for i,x in enumerate(grid):
            tested,passed=map(int,counts[gid][i])
            station=station_map.get(i)
            if candidate_counts[gid] is not None:
                outside=total-int(candidate_counts[gid][i])
            elif result["reach_bound_counts"][i]==0:
                outside=total
            elif station and len(set(station["checked_ids"]))==station["reach_bound_count"]:
                outside=total-tested
            else:
                outside=0
            # A positive result never comes from the reach bound itself.
            unknown=max(0,total-tested-outside)
            rows.append(dict(x_m=float(x),passed=passed,tested=tested,outside_bound=outside,
                unknown=unknown,unresolved=tested-passed,total=total,
                state="complete" if not unknown else "partial" if tested else "untested",
                percent=100.*passed/total))
        peak=max(r["passed"] for r in rows)
        output[gid]=dict(total=total,rows=rows,best_pass_count=peak,
            best_x_m=[r["x_m"] for r in rows if peak and r["passed"]==peak],
            fully_available_x_m=_runs(grid,[i for i,r in enumerate(rows) if r["passed"]==total]),
            complete_positions=sum(r["state"]=="complete" for r in rows),
            surfaces_without_sparse_controls=empty_surfaces)
    return output


def selected_windows(result, raw=None):
    """Validate user-confirmed inclusive station indices against this catalogue."""
    if raw is None:raw=result.get("selected_x_windows",{})
    if not isinstance(raw,dict):
        raise ValueError("Invalid selected ATX X windows")
    gids=set(map(int,result.get("surface_groups",{}).values()))
    n=len(result["world_x_m"])
    windows={}
    for key,band in raw.items():
        if type(key) not in (int,str) or not str(key).isdigit():
            raise ValueError("Invalid ATX selected group")
        gid=int(key)
        if (gid not in gids or gid in windows or not isinstance(band,(list,tuple))
                or len(band)!=2 or any(type(i) is not int for i in band)
                or not 0<=band[0]<band[1]<n):
            raise ValueError("Invalid selected ATX X window")
        windows[gid]=tuple(band)
    return windows


def selected_pose_rows(result, windows=None):
    """CSV rows within explicit selected windows; unselected groups keep full scan."""
    windows=selected_windows(result,windows)
    for station in result["stations"]:
        for row in station["solutions"]:
            pose=result["poses"][row["pose_index"]]
            band=windows.get(pose["group_id"])
            if band is None or band[0]<=station["index"]<=band[1]:
                yield station,pose,row


def catalogue_filename(result, windows=None, *, csv=False):
    """Robot/group and longest highest-availability sampled X band.

    Full catalogue is saved regardless of the representative filename. Multiple
    groups each get their own band; a missing band is named unavailable.
    """
    groups=group_availability(result)
    windows=selected_windows(result,windows)
    grid=np.asarray(result["world_x_m"],float)
    def x_text(value):
        return f"{float(value):.9f}".rstrip("0").rstrip(".") or "0"
    parts=[]
    for gid,info in groups.items():
        if gid in windows:
            lo,hi=windows[gid]
            parts.append(f"group{gid}_{x_text(grid[lo])}_{x_text(grid[hi])}")
            continue
        if csv:
            parts.append(f"group{gid}_full_scan")
            continue
        runs=info["fully_available_x_m"]
        if not runs and info["best_pass_count"]:
            runs=_runs(grid,[i for i,row in enumerate(info["rows"])
                             if row["passed"]==info["best_pass_count"]])
        if runs:
            lo,hi=max(runs,key=lambda w:(round(w[1]-w[0],9),-w[0]))
            parts.append(f"group{gid}_{x_text(lo)}_{x_text(hi)}")
        else:
            parts.append(f"group{gid}_unavailable")
    return result.get("robot_name","robot1")+"_"+("__".join(parts) or "no_groups")+(".csv" if csv else ".json")
