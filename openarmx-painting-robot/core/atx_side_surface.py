"""Provisional sequential vertical stroke scheduling from checked ATX controls.

Only explicit side_surface groups enter this planner. No new IK or transfer
path is certified here; unknown stations break availability, and AT2/AT4 must
validate every exported stroke and its motion budget.
"""
import math
from collections import defaultdict
import numpy as np


def schedule_config(motion,bounds):
    if bounds is None:
        raise ValueError("Side surface requires current approved painting speed settings.")
    low,preferred,high=map(float,bounds)
    conveyor=float(motion["workspace_conveyor_speed_mm_s"])/1000.
    if not all(map(math.isfinite,(low,preferred,high,conveyor))) or not (30<=low<=high<=300 and preferred>0 and conveyor>0):
        raise ValueError("Side surface requires positive conveyor speed and an approved 30–300 mm/s range.")
    return dict(conveyor=conveyor,minimum=low,preferred=min(high,max(low,preferred)),maximum=high)


def separate_side_assignments(assignments, methods):
    """Split only mixed source groups; preserve every non-side assignment."""
    result=dict(assignments)
    by_group=defaultdict(list)
    for patch,gid in result.items():
        by_group[gid].append(patch)
    used=set(result.values())
    next_id=max(used,default=0)+1
    for gid,patches in sorted(by_group.items()):
        side=[p for p in patches if methods[p]=="side_surface"]
        if not side or len(side)==len(patches):
            continue
        # Match the existing positive signed-int group ID contract, even
        # when a manually selected ID is already at its upper bound.
        if next_id>2147483647:
            next_id=1
        while next_id in used:
            next_id+=1
        for patch in side:
            result[patch]=next_id
        used.add(next_id)
        next_id+=1
    return result


def side_group_ids(catalogue):
    groups=defaultdict(set)
    for patch,gid in catalogue["surface_groups"].items():
        groups[int(gid)].add(catalogue["surface_methods"][str(patch)])
    return {gid for gid,methods in groups.items() if "side_surface" in methods}


def select_side_groups(catalogue, gids, selected_windows, reserved=(), *, stop=lambda:None):
    """Schedule nonoverlapping, bottom-up or top-down dense-guide fragments.

    Greedy chronological scheduling, not a global optimality claim. A one-grid
    sample gap is reserved between strokes as a provisional spray-off time;
    actual transfer feasibility must be established by AT4.
    """
    grid=np.asarray(catalogue["world_x_m"],float)
    poses=catalogue["poses"]
    config=catalogue.get("_side_schedule")
    geometry=catalogue.get("_standard_geometry")
    if config is None or geometry is None:
        return [],[dict(group=g,reason="Side surface requires local checked CAD guides and current speed settings.") for g in sorted(gids)]
    conveyor,preferred,maximum=(config[k] for k in ("conveyor","preferred","maximum"))
    vertical=np.asarray(catalogue["product_world_transform"],float)[:3,:3].T@[0.,0.,1.]
    # Exact consecutive passed stations for each pose, without assuming gaps.
    passed={s["index"]:{r["pose_index"] for r in s["solutions"]} for s in catalogue["stations"]}
    ends=[{} for _ in grid]
    for i in range(len(grid)-1,-1,-1):
        stop()
        following=ends[i+1] if i+1<len(grid) else {}
        ends[i]={p:following.get(p,i) for p in passed.get(i,())}
    occupied=np.zeros(max(0,len(grid)-1),bool)
    for a,b in reserved:
        occupied |= (grid[:-1]<b-1e-10)&(grid[1:]>a+1e-10)
    ready=[];failed=[]
    for gid in sorted(gids):
        stop()
        patches=sorted(int(p) for p,g in catalogue["surface_groups"].items() if int(g)==gid)
        if any(catalogue["surface_methods"][str(p)]!="side_surface" for p in patches):
            failed.append(dict(group=gid,reason="Assign side surfaces their own source group, separate from Circle, Edge and Hole."))
            continue
        lo,hi=selected_windows.get(gid,(0,len(grid)-1))
        if not (isinstance(lo,int) and isinstance(hi,int) and 0<=lo<hi<len(grid)):
            failed.append(dict(group=gid,reason="Select two increasing sampled X stations."));continue
        indexed=defaultdict(list)
        source=[p for p in poses if p["group_id"]==gid]
        for idx,p in enumerate(poses):
            if p["group_id"]==gid and "standard_stroke_index" in p:
                indexed[p["standard_stroke_index"]].append((idx,p))
        tracks=[]
        for si,items in sorted(indexed.items()):
            raw=geometry["strokes"][si]
            if raw.get("pattern","").startswith("internal_") or raw.get("pattern") in ("planar_circle","cylindrical_circle"):
                continue
            items.sort(key=lambda v:v[1]["standard_point_index"])
            xyz=np.asarray([p["nozzle"] for p in raw["points"]],float)
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
            # Each segment is a contiguous piece of the existing CAD-checked
            # guide, not a nearest-point bridge across a disconnected patch.
            tracks.append((si,items,xyz,arc))
        free_end=np.full(len(grid),hi,dtype=int)
        for k in range(hi-1,lo-1,-1):
            free_end[k]=k if occupied[k] else free_end[k+1]
        used_edges=set();partials=[];i=lo
        while i<hi:
            stop()
            if occupied[i]:i+=1;continue
            free=int(free_end[i])
            best=None
            for si,items,xyz,arc in tracks:
                stop()
                for a,(idx,p) in enumerate(items[:-1]):
                    if (si,a) in used_edges or ends[i].get(idx,i)<=i:continue
                    last=min(free,ends[i][idx]);j0=p["standard_point_index"]
                    for b in range(a+1,len(items)):
                        idx2,p2=items[b]
                        if (si,b-1) in used_edges or ends[i].get(idx2,i)<=i:break
                        last=min(last,ends[i][idx2])
                        j1=p2["standard_point_index"]
                        length=float(arc[j1]-arc[j0])
                        if last<=i or length<=1e-9:break
                        # Reject substantially horizontal / looping fragments.
                        dz=float((xyz[j1]-xyz[j0])@vertical)
                        if abs(dz)<.60*length:continue
                        if length>maximum*(grid[last]-grid[i])/conveyor+1e-8:break
                        desired=grid[i]+conveyor*length/preferred
                        end=min(last,max(i+1,int(np.searchsorted(grid,desired-1e-12))))
                        window=(grid[end]-grid[i])/conveyor
                        speed=max(preferred,length/window)
                        if speed>maximum+1e-7:continue
                        ids=[k for k,_ in items[a:b+1]]
                        # Prioritize more retained controls, then shorter slot.
                        score=(len(ids),-end,length,-si,-a)
                        if best is None or score>best[0]:
                            best=(score,ids,si,a,b,end,length,min(speed,maximum),dz)
            if best is None:i+=1;continue
            _,ids,si,a,b,end,length,speed,dz=best
            # Alternate vertical direction. Keep the original guide order
            # for recovery; reverse only the certified contiguous fragment.
            ascending=len(partials)%2==0
            reverse=(dz>0)!=ascending
            ordered=ids[::-1] if reverse else ids
            partials.append(dict(pose_ids=[poses[k]["pose_id"] for k in ordered],
                standard_stroke_index=si,reverse=reverse,start_x_m=float(grid[i]),
                end_x_m=float(grid[end]),length_mm=length,speed_mm_s=speed,
                window_s=float((grid[end]-grid[i])/conveyor),painting_time_s=length/speed))
            used_edges.update((si,k) for k in range(a,b))
            occupied[i:min(len(occupied),end+1)]=True
            i=end+1
        if not partials:
            failed.append(dict(group=gid,reason="No continuous vertical fragment fits a positive sampled X window at the approved speeds."))
            continue
        by_id={p["pose_id"]:p for p in source}
        selected=[by_id[k] for part in partials for k in part["pose_ids"]]
        chosen={p["pose_id"] for p in selected}
        ready.append(dict(group=gid,start_x_m=float(grid[lo]),end_x_m=float(grid[hi]),
            poses=selected,source_poses=source,total=len(source),covered_pose_ids=sorted(chosen),
            surface_methods={str(p):"side_surface" for p in patches},side_partials=partials,
            uncovered_guide_edges=sum(max(0,len(items)-1) for _,items,_,_ in tracks)-len(used_edges),
            uncovered_pose_ids=[p["pose_id"] for p in source if p["pose_id"] not in chosen],
            uncovered_surface_ids=sorted(set(patches)-{p["surface_id"] for p in selected}),
            surface_pose_coverage=[dict(surface_id=p,retained=sum(a["surface_id"]==p and a["pose_id"] in chosen for a in source),
                total=sum(a["surface_id"]==p for a in source)) for p in patches]))
    return ready,failed
