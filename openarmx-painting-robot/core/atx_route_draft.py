"""Turn the best ATX sampled window into editable, unvalidated CAD guides."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

SPEED_FIELD="_atx_target_speed_mm_s"
TIMING_FIELDS=("_atx_end_x_m","_atx_window_s","_atx_painting_time_s")


def rank_group(groups,catalogue,gid,conveyor,minimum,maximum,stop=lambda:None,progress=lambda _:None):
    """Rank by confirmed sparse anchors, then paint length, then earliest X.

    A candidate must have a common sampled interval and a continuous CAD
    stroke. Never bridge missing anchor spans or cut an internal bore.
    Speed is the required average (clamped UP to approved minimum), not a
    moving trajectory certificate. AT2 must independently validate cruise.
    """
    from core.atx_adaptive_speed import fragment_candidates
    if not all(math.isfinite(v) for v in (conveyor,minimum,maximum)) or not (conveyor>0 and 50<=minimum<=maximum<=300):
        raise ValueError("Positive conveyor speed and approved 50–300 mm/s range required.")
    g=next((g for g in groups if g["group"]==gid),None)
    if not g or not g["strokes"]:raise ValueError("No CAD strokes for selected ATX group.")
    def options(candidates):
        for c in candidates:
            if len(c["strokes"])!=1:continue  # one group, one continuous spray-on path
            length=sum(s["length_mm"] for s in c["strokes"])
            ids={i for s in c["strokes"] for p in s["points"] for i in p.get("atx_pose_ids",[])}
            if len(ids)<2 or length<=0:continue
            for lo,hi in c["windows"]:
                stop()
                seconds=(hi-lo)/conveyor
                if seconds<=0:continue
                speed=max(minimum,length/seconds)
                if speed>maximum+1e-9:continue
                yield dict(group=gid,start_x_m=lo,end_x_m=hi,window_s=seconds,
                    speed_mm_s=min(speed,maximum),painting_time_s=length/min(speed,maximum),
                    length_mm=length,covered_pose_ids=sorted(ids),total=g["pose_count"],strokes=c["strokes"])
    candidates=list(options([g]))
    if not candidates:
        # Also recover a smaller continuous span when a full window is too
        # narrow for the configured maximum; never join disjoint fragments.
        fragments=fragment_candidates([dict(g,windows=[])],catalogue,conveyor,maximum/1000.,stop,progress)
        candidates=list(options(fragments))
    if not candidates:raise ValueError("No positive common ATX window can fit a continuous group at the approved speed.")
    return max(candidates,key=lambda c:(len(c["covered_pose_ids"]),c["length_mm"],-c["start_x_m"],c["window_s"]))


def prepare_ranked_group(catalogue,vertices,faces,labels,allowed,profile,spacing,tilt,gid,conveyor,
                         minimum,maximum,event,*,progress_callback):
    from core.atx_anchor_recovery import recover_ranked_geometry
    def stop():
        if event.is_set():raise RuntimeError("ATX route draft cancelled")
    group,search=recover_ranked_geometry(catalogue,vertices,faces,labels,allowed,profile,
                                       spacing,tilt,gid,stop,progress_callback)
    groups=[group]
    from core.atx_group_connection import join_strokes
    if len(group["strokes"])>1:
        joined=join_strokes(group["strokes"],search,stop,progress_callback,allow_partial=True)
        original_ids={i for s in group["strokes"] for p in s["points"] for i in p.get("atx_pose_ids",[])}
        joined_ids={i for s in joined for p in s["points"] for i in p.get("atx_pose_ids",[])}
        if joined and joined[0]["connected_stroke_count"]==len(group["strokes"]) and original_ids==joined_ids:
            group["strokes"]=joined
        else:
            if joined:
                # Rank the connected subset against the original single-stroke
                # options using each subset's own common ATX window.
                next_id=1+max(s["id"] for g in groups for s in g["strokes"])
                group["strokes"].extend(dict(s,id=next_id+i) for i,s in enumerate(joined))
            progress_callback("[ATX CONNECT] Full spray-on connection not found in bounded search; "
                              "ranking continuous partial alternatives, never adding a spray-off transfer.")
    result=rank_group(groups,catalogue,gid,conveyor,minimum,maximum,stop,progress_callback)
    if len(result["covered_pose_ids"])<result["total"]:
        progress_callback(f"[ATX CONNECT] Partial continuous route: {len(result['covered_pose_ids'])}/{result['total']} ATX anchors. "
                          "Remaining surface poses are not included.")
    included=set(result["covered_pose_ids"])
    selected=[p for p in catalogue["poses"] if p["group_id"]==gid]
    result["uncovered_pose_ids"]=[p["pose_id"] for p in selected if p["pose_id"] not in included]
    covered_surfaces={p["surface_id"] for p in selected if p["pose_id"] in included}
    selected_surfaces={int(k) for k,g in catalogue["surface_groups"].items() if int(g)==gid}
    result["uncovered_surface_ids"]=sorted(selected_surfaces-covered_surfaces)
    result["surface_pose_coverage"]=[
        dict(surface_id=patch,retained=sum(p["surface_id"]==patch and p["pose_id"] in included for p in selected),
             total=sum(p["surface_id"]==patch for p in selected))
        for patch in sorted(selected_surfaces)]
    result["anchor_recovery_surfaces"]=group["anchor_recovery_surfaces"]
    progress_callback(f"[ATX RECOVERY] Uncovered saved poses: {result['uncovered_pose_ids']}; "
                      f"surfaces without retained anchors: {result['uncovered_surface_ids']}.")
    result["status"]="ATX_RANKED_ROUTE_DRAFT"
    return result


def prepare_groups(catalogue,vertices,faces,labels,allowed,profile,spacing,tilt,conveyor,
                   minimum,maximum,event,*,progress_callback):
    """Prepare each selected group automatically; preserve explicit failures."""
    ready=[]; failed=[]
    ids=sorted(set(map(int,catalogue.get("selected_group_ids",[]))) |
               {int(v) for v in catalogue.get("surface_groups",{}).values()} |
               {int(p["group_id"]) for p in catalogue["poses"]})
    for gid in ids:
        if event.is_set():raise RuntimeError("ATX route draft cancelled")
        progress_callback(f"[ATX GROUPS] Preparing Group {gid}")
        try:
            ready.append(prepare_ranked_group(catalogue,vertices,faces,labels,allowed,profile,
                         spacing,tilt,gid,conveyor,minimum,maximum,event,
                         progress_callback=progress_callback))
        except ValueError as exc:
            failed.append(dict(group=gid,reason=str(exc)))
            progress_callback(f"[ATX GROUPS] Group {gid} unavailable: {exc}")
    if event.is_set():raise RuntimeError("ATX route draft cancelled")
    return dict(status="ATX_PREPARED_GROUPS",groups=sorted(ready,key=lambda r:(r["start_x_m"],r["group"])),
                failed_groups=failed)


def draft_records(result,factor,actor,spacing):
    from core.standard_drafts import draft_route_records
    from core.confirmed_world_x import confirm_strokes
    strokes=[]
    if len(result["strokes"])!=1:raise ValueError("ATX group requires one continuous spray-on stroke.")
    for s in result["strokes"]:
        points=[]
        for p in s["points"]:
            q=np.asarray(p["quat_xyzw"],float)
            n=-Rotation.from_quat(q).as_matrix()[:,2]
            points.append(dict(nozzle=np.asarray(p["nozzle_mm"]),surface=np.asarray(p["surface_mm"]),
                normal=n,surface_normal=np.asarray(p.get("surface_normal",n)),quat=q,face=p["face"],patch_id=p.get("surface_id",s["surface"])))
        # All passed sparse anchors plus ends remain visible. Private dense
        # guide is materialized by the existing Finish Spray Path path.
        indexes=sorted({0,len(points)-1,*[i for i,p in enumerate(s["points"]) if p.get("atx_pose_ids")]})
        strokes.append(dict(points=points,control_indices=indexes,patch_id=s["surface"],
            surface_group_id=result["group"],pattern="internal_atx" if s.get("internal") else "atx",
            recommended_world_x_m=result["start_x_m"]))
    confirm_strokes(strokes,{str(result["group"]):result["start_x_m"]})
    records=draft_route_records(strokes,factor,actor,result["speed_mm_s"],spacing)
    for row in records:
        metadata=dict(zip((SPEED_FIELD,*TIMING_FIELDS),(result["speed_mm_s"],result["end_x_m"],result["window_s"],result["painting_time_s"])))
        row.update(metadata)
        for guide in row.get("_standard_guide",[]):guide.update(metadata)
    return records


def group_speed(rows,minimum,maximum):
    """Return exact ATX target only for a completely tagged group."""
    tagged=[r[SPEED_FIELD] for r in rows if SPEED_FIELD in r]
    if not tagged:return None
    if len(tagged)!=len(rows) or not all(math.isfinite(v) and minimum<=v<=maximum for v in tagged) or max(tagged)-min(tagged)>1e-9:
        raise ValueError("ATX group speed inconsistent or outside the current approved speed range.")
    return float(tagged[0])
