"""Turn the best ATX sampled window into editable, unvalidated CAD guides."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

SPEED_FIELD="_atx_target_speed_mm_s"
TIMING_FIELDS=("_atx_end_x_m","_atx_window_s","_atx_painting_time_s")
SINGLE_STATION_FIELD="_atx_single_station"
SELECTED_START_FIELD="_atx_selected_start_x_m"
CALCULATED_SPEED_FIELD="_atx_calculated_speed"


def rank_group(groups,catalogue,gid,conveyor,minimum,maximum,stop=lambda:None,progress=lambda _:None):
    """Rank by confirmed sparse anchors, then paint length, then earliest X.

    A candidate must have a common sampled interval and a continuous CAD
    stroke. Never bridge missing anchor spans or cut an internal bore.
    Speed is the required average (clamped UP to approved minimum), not a
    moving trajectory certificate. AT2 must independently validate cruise.
    """
    from core.atx_adaptive_speed import fragment_candidates
    if not all(math.isfinite(v) for v in (conveyor,minimum,maximum)) or not (conveyor>0 and 20<=minimum<=maximum<=350):
        raise ValueError("Positive conveyor speed and approved 20–350 mm/s range required.")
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
                speed=length/seconds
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


def curvature_surface_route(route,strokes):
    """Opt in only on locally verified general/manual exterior geometry."""
    methods=route.get("surface_methods") or {}
    # Manual controls have "auto" metadata. Never override explicit
    # Circle, Edge, Hole, Side or bore provenance, even on mixed groups.
    if (not strokes or route.get("side_partials") or
            any(s.get("internal") or s.get("hole_route") for s in strokes) or
            any(m!="auto" for m in methods.values())):
        return False
    return (route.get("manual_controls") is True or
            bool(methods) and all(s.get("source_pattern")=="contour" for s in strokes))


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
        metadata={SPEED_FIELD:result["speed_mm_s"]}
        if result.get("single_station"):
            metadata[SINGLE_STATION_FIELD]=True
        if result.get("explicit_window") and not result.get("side_partials"):
            metadata[SELECTED_START_FIELD]=float(result["start_x_m"])
        if not result.get("stationary_only"):
            metadata.update(zip(TIMING_FIELDS,(result["end_x_m"],result["window_s"],result["painting_time_s"])))
            if not result.get("single_station"):
                metadata[CALCULATED_SPEED_FIELD]=True
        row.update(metadata)
        for guide in row.get("_standard_guide",[]):guide.update(metadata)
    return records


def group_speed(rows,minimum,maximum):
    """Return exact ATX target only for a completely tagged group."""
    tagged=[r[SPEED_FIELD] for r in rows if SPEED_FIELD in r]
    if not tagged:return None
    exact=bool(rows) and all(r.get(CALCULATED_SPEED_FIELD) is True for r in rows)
    if len(tagged)!=len(rows) or not all(math.isfinite(v) and 0<v<=maximum+1e-9 and (exact or v>=minimum) for v in tagged) or max(tagged)-min(tagged)>1e-9:
        raise ValueError("ATX group speed inconsistent or outside the current approved speed range.")
    return float(tagged[0])


def group_speed_bounds(rows,minimum,maximum,*,start_x,conveyor_mm_s,source_mm_factor=None):
    """Explicit selected-area and Hole cruises are fixed; legacy defaults retain fallback."""
    if any(r.get("_atx_side_edited") for r in rows):
        raise ValueError("Side waypoints edited; Finish Spray Path to recheck CAD and recalculate the conveyor clock.")
    preferred=group_speed(rows,minimum,maximum)
    if preferred is None:return None
    hole=bool(rows) and all(r.get("_hole_route") or
        r.get("surface_point_source")=="HOLE_INSERTION_PLANE" for r in rows)
    if not any(any(k in r for k in TIMING_FIELDS) for r in rows):
        return (float(minimum),float(minimum)) if hole else (preferred,preferred)
    try:
        values=np.asarray([[r[k] for k in TIMING_FIELDS] for r in rows],float)
    except (KeyError,ValueError,TypeError) as exc:
        raise ValueError("Incomplete ATX time window; regenerate ATX.") from exc
    if not np.isfinite(values).all() or not np.allclose(values,values[0],rtol=0,atol=1e-9):
        raise ValueError("Inconsistent ATX time window; regenerate ATX.")
    end,window,nominal=values[0]
    if (not math.isfinite(conveyor_mm_s) or conveyor_mm_s<=0
            or not 0<nominal<=window+1e-8 or not end>start_x
            or not math.isclose((end-start_x)*1000./conveyor_mm_s,window,abs_tol=1e-7)):
        raise ValueError("ATX conveyor or time window changed; regenerate ATX.")
    # An isolated station has no verified positive-width range. Preserve its
    # provisional policy, rather than implying more conveyor reachability.
    if any(r.get(SINGLE_STATION_FIELD,False) for r in rows):
        return preferred,preferred
    if any(r.get(CALCULATED_SPEED_FIELD) is True for r in rows):
        if not all(r.get(CALCULATED_SPEED_FIELD) is True for r in rows):
            raise ValueError("Incomplete calculated ATX timing; reapply the area.")
        if not math.isclose(nominal,window,rel_tol=0,abs_tol=1e-7):
            raise ValueError("Calculated ATX speed must consume its assigned painting slot; reapply the area.")
        if source_mm_factor is not None:
            key="surface_point_product" if all(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in rows) else "nozzle_point_product"
            points=np.asarray([r[key] for r in rows],float)
            strokes=[(r.get("group_id"),r.get("stroke_id")) for r in rows]
            same=np.asarray([a==b for a,b in zip(strokes,strokes[1:])],bool)
            length=float(np.linalg.norm(np.diff(points,axis=0),axis=1)[same].sum())*source_mm_factor
            if not math.isclose(length/window,preferred,rel_tol=1e-6,abs_tol=1e-5):
                raise ValueError("Calculated ATX trajectory length/speed changed; reapply the area.")
        if any(SELECTED_START_FIELD in r for r in rows) and not all(
                SELECTED_START_FIELD in r and math.isclose(float(r[SELECTED_START_FIELD]),start_x,abs_tol=1e-9,rel_tol=0) for r in rows):
            raise ValueError("ATX selected start X changed; reapply the selected area.")
        return preferred,preferred
    if any("_atx_side_corridor_mm" in r for r in rows):
        raise ValueError("Legacy side-surface speed; rerun Optimize Side Surface and apply the route.")
    explicit=any(SELECTED_START_FIELD in r for r in rows)
    if explicit:
        if not all(SELECTED_START_FIELD in r and math.isclose(float(r[SELECTED_START_FIELD]),start_x,abs_tol=1e-9,rel_tol=0) for r in rows):
            raise ValueError("ATX selected start X changed; reapply the selected area.")
        exact=max(float(minimum),preferred*nominal/window)
        if not math.isclose(preferred,exact,abs_tol=1e-7,rel_tol=0):
            raise ValueError("ATX selected-area speed changed; reapply the selected area.")
        # Use the same geometry metric as materialization: bore-wall impact
        # length for internal bores, nozzle arc length for all other modes.
        if not hole:
            if source_mm_factor is not None:
                key="surface_point_product" if all(r.get("surface_point_source")=="INTERNAL_BORE_SURFACE" for r in rows) else "nozzle_point_product"
                points=np.asarray([r[key] for r in rows],float)
                strokes=[(r.get("group_id"),r.get("stroke_id")) for r in rows]
                same=np.asarray([a==b for a,b in zip(strokes,strokes[1:])],bool)
                arc_mm=float(np.linalg.norm(np.diff(points,axis=0),axis=1)[same].sum())*source_mm_factor
                if not math.isclose(arc_mm,preferred*nominal,rel_tol=1e-6,abs_tol=1e-5):
                    raise ValueError("ATX selected-area trajectory length changed; reapply the selected area.")
            return exact,exact
    required=preferred*nominal/window
    floor=max(float(minimum),required)
    if floor>preferred+1e-7:
        raise ValueError("ATX selected window cannot fit the preferred painting speed.")
    if hole:
        # Audit the finalized nozzle arc in the original CAD units. The
        # selected X interval, not the normal robot default, fixes cruise.
        if source_mm_factor is not None:
            if not math.isfinite(source_mm_factor) or source_mm_factor<=0:
                raise ValueError("Invalid Hole trajectory source unit.")
            points=np.asarray([r["nozzle_point_product"] for r in rows],float)
            strokes=[(r.get("group_id"),r.get("stroke_id")) for r in rows]
            same=np.asarray([a==b for a,b in zip(strokes,strokes[1:])],bool)
            arc_mm=float(np.linalg.norm(np.diff(points,axis=0),axis=1)[same].sum())*source_mm_factor
            if not math.isclose(arc_mm,preferred*nominal,rel_tol=1e-6,abs_tol=1e-5):
                raise ValueError("Hole ATX trajectory length changed; regenerate ATX and Finish Spray Path.")
        exact=min(preferred,floor)
        return exact,exact
    return min(preferred,floor),preferred


def retime_group_records(rows,speed,bounds):
    """Commit only certified group cruise; retain starting/ending X and length."""
    import copy
    low,high=bounds
    if not math.isfinite(speed) or not low-1e-7<=speed<=high+1e-7:
        raise ValueError("AT2 certified speed outside the ATX time window.")
    out=copy.deepcopy(rows)
    for r in out:
        old=float(r[SPEED_FIELD])
        if all(k in r for k in TIMING_FIELDS):
            duration=float(r[TIMING_FIELDS[2]])*old/speed
            if duration>float(r[TIMING_FIELDS[1]])+1e-8:
                raise ValueError("AT2 speed cannot fit the selected ATX X window.")
            r[TIMING_FIELDS[2]]=duration
        r[SPEED_FIELD]=float(speed)
    return out


def select_sampled_groups(catalogue, *, availability=None, selected_windows=None, optimize_side=True, stop=lambda:None, side_context=None):
    """Select the greatest common set of passed controls over adjacent X samples.

    Regular modes use catalogue arithmetic only. The optional side context
    enables CAD-checked cross-guide connections; no new IK is performed.
    UI scans defer side scheduling until the explicit optimization action.
    An isolated terminal station may retain controls for stationary AT2.
    It does not establish a moving availability window. Explicit selected
    windows use inclusive station indices and never fall back to ranking.
    """
    from core.atx_group_availability import group_availability
    grid=catalogue["world_x_m"]
    poses=catalogue["poses"]
    geometry=catalogue.get("_standard_geometry")
    # A bore route is one continuous spray-on arc. Rank individual contiguous
    # runs rather than treating disjoint passed anchors as a single path.
    internal_strokes={i for i,s in enumerate(geometry["strokes"])
                      if s.get("pattern","").startswith("internal_")} if geometry is not None else set()
    def internal(i):
        p=poses[i]
        return (p.get("hole_route") is True or p.get("standard_stroke_index") in internal_strokes or
                catalogue["surface_methods"].get(str(p["surface_id"]),"").startswith("internal_"))
    def continuous_options(common,rows):
        if not any(internal(i) for i in common):
            return [common]
        from itertools import groupby
        runs=[]
        for _,stroke in groupby(sorted(rows),key=lambda i:(poses[i]["surface_id"],poses[i].get("standard_stroke_index"))):
            stroke=list(stroke)
            if not internal(stroke[0]):continue
            for passed,run in groupby(stroke,key=lambda i:i in common):
                run=frozenset(run)
                if passed and len(run)>=2:runs.append(run)
        exterior=frozenset(i for i in common if not internal(i))
        if len(exterior)>=2:runs.append(exterior)
        return runs
    stations={s["index"]:{r["pose_index"] for r in s["solutions"]} for s in catalogue["stations"]}
    ready=[]; failed=[]; ranked=[]
    from core.atx_group_availability import selected_windows as read_selected_windows
    # A loaded catalogue carries the exact confirmed indices. An explicit
    # empty mapping still means reset to recommendations.
    selected_windows=read_selected_windows(catalogue) if selected_windows is None else selected_windows
    from core.atx_side_surface import side_group_ids,select_side_groups
    side_ids=side_group_ids(catalogue) if "side_surface" in catalogue.get("surface_methods",{}).values() else set()
    for gid,info in (group_availability(catalogue) if availability is None else availability).items():
        if gid in side_ids:continue
        rows={i for i,p in enumerate(poses) if p["group_id"]==gid}
        sets=[stations.get(i,set())&rows for i in range(len(grid))]
        best=None; seen=set()
        if gid in selected_windows:
            # User-selected endpoints are exact catalogue stations. Intersect
            # every intervening sample (including unknown/missing stations).
            lo,hi=selected_windows[gid]
            if not (isinstance(lo,int) and isinstance(hi,int) and 0<=lo<hi<len(grid)):
                failed.append(dict(group=gid,reason="Select two distinct sampled X stations in increasing order."))
                continue
            common=frozenset(set.intersection(*sets[lo:hi+1]))
            for option in continuous_options(common,rows):
                if len(option)<2:continue
                score=(len(option),grid[hi]-grid[lo],-grid[lo])
                if best is None or score>best[0]:best=(score,option,lo,hi)
            if best is None:
                failed.append(dict(group=gid,reason="Selected X area has fewer than two continuous common passed controls; choose another area."))
                continue
        else:
            for i in range(len(grid)-1):
                for common in continuous_options(frozenset(sets[i]&sets[i+1]),rows):
                    if len(common)<2 or (best and len(common)<len(best[1])):continue
                    if (i,common) in seen:continue
                    lo,hi=i,i+1
                    while lo>0 and common<=sets[lo-1]:lo-=1
                    while hi+1<len(grid) and common<=sets[hi+1]:hi+=1
                    seen.update((j,common) for j in range(lo,hi))
                    score=(len(common),grid[hi]-grid[lo],-grid[lo])
                    if best is None or score>best[0]:best=(score,common,lo,hi)
            # Preserve existing positive-window selection. Only if no such
            # route exists rank the independently passed one-station controls.
            if best is None:
                for i,passed in enumerate(sets):
                    for common in continuous_options(frozenset(passed),rows):
                        if len(common)<2:continue
                        score=(len(common),0.,-grid[i])
                        if best is None or score>best[0]:best=(score,common,i,i)
        if best is None:
            failed.append(dict(group=gid,reason="No two or more controls share a sampled X position."))
            continue
        ranked.append((gid,info,rows,best))
    for gid,info,rows,best in ranked:
        _,common,lo,hi=best
        single=lo==hi
        # A terminal single station cannot compete with another selected
        # group whose interval extends to this X or starts further forward.
        if single and any(other!=gid and grid[entry[3]]>=grid[lo]-1e-9
                          for other,_,_,entry in ranked):
            failed.append(dict(group=gid,reason="Single sampled X conflicts with another group's current or later X area."))
            continue
        selected=[poses[i] for i in sorted(common)]
        if catalogue.get("manual_controls") is True:
            pose_only=[p["pose_id"] for p in selected if p.get("manual_pose_only") is True]
            if pose_only:
                failed.append(dict(group=gid,reason="Manual ATX reachability is available, but control(s) "+
                    ", ".join(map(str,pose_only))+" have no approved paintable CAD spray-ray impact. Adjust spray aim before applying a painting route."))
                continue
        all_poses=[poses[i] for i in sorted(rows)]
        patches=sorted(int(p) for p,g in catalogue["surface_groups"].items() if int(g)==gid)
        chosen={p["pose_id"] for p in selected}
        ready.append(dict(group=gid,start_x_m=grid[lo],end_x_m=grid[hi],
            explicit_window=gid in selected_windows,
            **(dict(single_station=True,forward_x_limit_m=float(grid[-1])) if single else {}),
            total=info["total"],covered_pose_ids=sorted(chosen),poses=selected,
            source_poses=all_poses,surface_methods={str(p):catalogue["surface_methods"][str(p)] for p in patches},
            uncovered_pose_ids=[p["pose_id"] for p in all_poses if p["pose_id"] not in chosen],
            uncovered_surface_ids=sorted(set(patches)-{p["surface_id"] for p in selected}),
            surface_pose_coverage=[dict(surface_id=p,retained=sum(a["surface_id"]==p for a in selected),
                                        total=sum(a["surface_id"]==p for a in all_poses)) for p in patches]))
    if side_ids and optimize_side:
        side_ready,side_failed=select_side_groups(catalogue,side_ids,selected_windows,
            reserved=[(r["start_x_m"],r["end_x_m"]) for r in ready],stop=stop,connection_context=side_context)
        ready.extend(side_ready);failed.extend(side_failed)
    geometry=catalogue.get("_standard_geometry")
    # Unresolved continuous-only side groups still need their local guides
    # for display, but must never be materialized as separate motion jobs.
    previews=[r["preview_route"] for r in failed
              if r.get("preview_route",{}).get("side_partials")]
    for route in [*ready,*previews]:
        if catalogue.get("manual_controls") is True:route["manual_controls"]=True
        if catalogue.get("_manual_side_source") is not None and route["group"] in side_ids:
            route["manual_side_optimization"]=True
        if catalogue.get("status")=="ATX_HOLE_IK_PROVISIONAL":route["collision_validation"]="DEFERRED_TO_AT2"
        if geometry is not None:
            # Private, locally checked standard guides. Do not export as IK
            # results or accept guides from loaded JSON.
            route["_standard_strokes"]={i:s for i,s in enumerate(geometry["strokes"])
                if int(s["surface_group_id"])==route["group"]}
        route["standard_geometry_coverage"]={str(p):v for p,v in catalogue.get("standard_geometry_coverage",{}).items()
            if str(p) in route["surface_methods"]}
    return dict(groups=sorted(ready,key=lambda r:(r["start_x_m"],r["group"])),failed_groups=failed)


def sparse_group_records(route,factor,actor,reference_speed,signature):
    """Register just the independently passed sparse controls, not a dense guide."""
    if route.get("preview_only"):
        raise ValueError("ATX group is preview-only; no checked continuous route is available.")
    from core.standard_waypoints import route_records
    from core.confirmed_world_x import confirm_strokes
    points=[]
    for p in route["poses"]:
        q=np.asarray(p["quat_xyzw"],float)
        n=-Rotation.from_quat(q).as_matrix()[:,2]
        points.append(dict(nozzle=p["nozzle_mm"],surface=p["surface_mm"],normal=n,quat=q,
                           face=p["face"],patch_id=p["surface_id"]))
    stroke=dict(points=points,patch_id=points[0]["patch_id"],surface_group_id=route["group"],
                recommended_world_x_m=route["start_x_m"])
    confirm_strokes([stroke],{str(route["group"]):route["start_x_m"]})
    records=route_records([stroke],factor,actor,reference_speed)
    for row,p in zip(records,route["poses"]):
        row["_atx_sparse_control_id"]=p["pose_id"]
        if p.get("hole_route") is True:
            row.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE")
            if route.get("collision_validation")=="DEFERRED_TO_AT2":row["_atx_collision_deferred"]=True
    records[0]["_atx_sparse_route"]=dict(route,context_signature=signature)
    return records


def check_partial_bore_endpoints(raw,points,vertices,faces,labels,allowed,profile,spacing,search):
    """Recheck axial insertion/withdrawal at trimmed, already checked CAD knots."""
    from core.internal_bore import detect_bore
    v,f,lab=np.asarray(vertices,float),np.asarray(faces,int),np.asarray(labels)
    patch=int(raw["patch_id"])
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    norm=np.linalg.norm(cross,axis=1)
    bore=detect_bore(v,f,np.flatnonzero((lab==patch)&(norm>1e-12)),cross,norm)
    if bore is None or not bore["complete"] or not np.all(np.asarray(allowed,bool)[lab==patch]):
        return False
    origin,axis=bore["origin"],bore["axis"]
    ext=(v-origin)@axis
    length=float(profile.get("gun_body_length_mm",220.))+float(profile.get("nozzle_length_mm",25.))
    radius=float(profile.get("gun_body_diameter_mm",45.))/2
    margin=max(2.,float(profile.get("gun_collision_clearance_mm",2.)))
    outside={-1:float(ext.min()-length-radius-margin),1:float(ext.max()+length+radius+margin)}
    middle=origin+(bore["lo"]+bore["hi"])/2*axis
    side=raw.get("internal_entry_side")
    if side not in (-1,1):return False
    if search.surface.first_hit(middle,origin+outside[side]*axis) is not None:return False
    for p in (points[0],points[-1]):
        nozzle=np.asarray(p["nozzle_mm"],float)
        direction=Rotation.from_quat(p["quat_xyzw"]).as_matrix()[:,2]
        end=nozzle+axis*(outside[side]-float((nozzle-origin)@axis))
        count=max(1,math.ceil(np.linalg.norm(end-nozzle)/min(2.5,spacing/2)))
        if any(search.surface.collides(end+(nozzle-end)*u,direction)
               for u in np.linspace(0.,1.,count+1)):
            return False
    return True


def standard_strokes_for_route(route,vertices,faces,labels,allowed,profile,spacing,tilt):
    """Recover exact standard guide runs, not a second ATX waypoint generator."""
    from core.atx_group_connection import ConnectionSearch
    from core.standard_waypoints import generate_standard_geometry
    from itertools import groupby
    chosen=set(route["covered_pose_ids"])
    source=route["source_poses"]
    patches={int(p) for p in route["surface_methods"]}
    methods={int(p):m for p,m in route["surface_methods"].items()}
    gid=route["group"]
    guides=route.get("_standard_strokes")
    if guides is None:
        # Historical JSON contains no authoritative dense guides. Regenerate
        # standard geometry and match the saved controls exactly before use.
        geometry,*_=generate_standard_geometry(vertices,faces,labels,allowed,sorted(patches),
            profile,spacing,cancel=lambda:None,progress_callback=lambda _:None,methods=methods,
            geometry_tilt_deg=tilt,surface_groups={p:gid for p in patches})
        from core.trajectory_x_pose import standard_controls
        generated=standard_controls(geometry,{p:gid for p in patches})
        # Indices of a single regenerated group may differ from a multi-group scan.
        if len(generated)!=len(source):
            raise ValueError(f"Group {gid}: standard guide changed; rerun ATX.")
        remapped=[]
        for old,new in zip(source,generated):
            if (old["surface_id"]!=new["surface_id"] or old["face"]!=new["face"]
                    or not np.allclose(old["nozzle_mm"],new["nozzle_mm"],atol=1e-6,rtol=0)
                    or not np.allclose(old["surface_mm"],new["surface_mm"],atol=1e-6,rtol=0)
                    or abs(np.dot(old["quat_xyzw"],new["quat_xyzw"]))<1-1e-9):
                raise ValueError(f"Group {gid}: standard guide changed; rerun ATX.")
            remapped.append(dict(new,pose_id=old["pose_id"]))
        source=remapped
        guides=dict(enumerate(geometry["strokes"]))
    strokes=[]
    search=None
    for si,group in groupby(source,key=lambda p:p["standard_stroke_index"]):
        raw=guides[si]; poses=list(group)
        points=raw["points"]
        matches={}
        for p in poses:
            j=p["standard_point_index"];q=points[j]
            if (not np.allclose(q["nozzle"],p["nozzle_mm"],atol=1e-6,rtol=0)
                    or not np.allclose(q["surface"],p["surface_mm"],atol=1e-6,rtol=0)
                    or abs(np.dot(q["quat"],p["quat_xyzw"]))<1-1e-9):
                raise ValueError(f"Group {gid}: standard guide does not match the saved pose.")
            matches[j]=p["pose_id"]
        internal=raw.get("pattern","").startswith("internal_")
        # Split only at unavailable sparse controls; never use a rejected
        # anchor as a connecting waypoint. Full checked strokes keep closure.
        for accepted,run in groupby(poses,key=lambda p:p["pose_id"] in chosen):
            run=list(run)
            if not accepted:continue
            lo,hi=run[0]["standard_point_index"],run[-1]["standard_point_index"]
            if len(run)==len(poses) and internal:lo,hi=0,len(points)-1
            converted=[]
            for j in range(lo,hi+1):
                p=points[j]
                q=dict(nozzle_mm=np.asarray(p["nozzle"]).tolist(),surface_mm=np.asarray(p["surface"]).tolist(),
                    quat_xyzw=np.asarray(p["quat"]).tolist(),face=int(p["face"]),
                    surface_normal=np.asarray(p.get("surface_normal",p["normal"])).tolist(),
                    surface_id=int(p.get("patch_id",raw["patch_id"])))
                if j in matches:q["atx_pose_ids"]=[matches[j]]
                converted.append(q)
            if internal and len(run)!=len(poses):
                if len(converted)<2:continue
                if search is None:
                    search=ConnectionSearch(vertices,faces,labels,allowed,patches,profile,spacing,tilt,lambda:None)
                if not check_partial_bore_endpoints(raw,converted,vertices,faces,labels,allowed,profile,spacing,search):
                    raise ValueError(f"Group {gid}: partial bore entry or withdrawal blocked at the selected arc endpoints.")
            strokes.append(dict(points=converted,surface=int(raw["patch_id"]),internal=internal,source_pattern=raw.get("pattern")))
    if len(strokes)>1 and search is None:
        search=ConnectionSearch(vertices,faces,labels,allowed,patches,profile,spacing,tilt,lambda:None)
    return strokes,search


def hole_plane_path(poses,spacing,validator):
    """Smooth an explicit manual hole drawing, retaining its exact controls.

    Dense geometry checks are independent of exported trajectory knots.
    An open drawing stays open; no projection to the rim or inferred closure.
    """
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Slerp
    if validator is None:
        raise ValueError("Manual hole ATX requires the existing gun/plume geometry checks at Finish.")
    spacing=float(spacing)
    xyz=np.asarray([p["nozzle_mm"] for p in poses],float)
    rotations=Rotation.from_quat([p["quat_xyzw"] for p in poses])
    if not math.isfinite(spacing) or spacing<=0 or len(xyz)<2:
        raise ValueError("Manual hole ATX requires positive spacing and two controls.")
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    # Repeated controls can have different nozzle orientations. In that
    # case preserve the original segment interpolation, not a singular spline.
    curve=(CubicSpline(arc,xyz,axis=0,bc_type="natural")
           if len(xyz)>2 and np.all(lengths>1e-9) else None)

    # Both candidate and exported-chord checks include shared endpoints.
    # Memoize only byte-identical poses within this fixed CAD query.
    # No rounding, coarser sampling, or cross-group reuse.
    validated={}
    def check(point,quaternion):
        key=(np.asarray(point,dtype=np.float64).tobytes(),
             np.asarray(quaternion,dtype=np.float64).tobytes())
        if key not in validated:
            validated[key]=bool(validator(point,quaternion))
        return validated[key]

    def checked_path(smooth):
        path=[]
        for k,(a,b) in enumerate(zip(poses,poses[1:])):
            pa,pb=xyz[k:k+2]
            rot=rotations[k:k+2]
            angle=(rot[0].inv()*rot[1]).magnitude()
            orientation=Slerp([0.,1.],rot)
            def point(t):
                return curve(arc[k]+t*lengths[k]) if smooth else (1-t)*pa+t*pb
            # Certify the drawn curve at the existing fine geometry spacing.
            fine=max(1,math.ceil(lengths[k]),math.ceil(angle/math.radians(2)))
            while True:
                grid=np.linspace(0.,1.,fine+1)
                points=np.asarray([point(t) for t in grid])
                if np.max(np.linalg.norm(np.diff(points,axis=0),axis=1))<=1.+1e-9:
                    break
                fine*=2
            for t,p in zip(grid,points):
                # Keep the smooth preview within one configured waypoint
                # spacing of the drawn chord; otherwise use the original line.
                if smooth and np.linalg.norm(p-((1-t)*pa+t*pb))>spacing+1e-9:
                    return None
                if not check(p,orientation(t).as_quat()):
                    return None
            count=max(1,math.ceil(lengths[k]/spacing),math.ceil(angle/math.radians(2)))
            while True:
                grid=np.linspace(0.,1.,count+1)
                points=np.asarray([point(t) for t in grid])
                if np.max(np.linalg.norm(np.diff(points,axis=0),axis=1))<=spacing+1e-9:
                    break
                count+=1
            # The exported chord is also checked, not just the candidate
            # cubic. Keep the same 1 mm / 2 degree geometry-check resolution.
            for i in range(count):
                p0,p1=points[i:i+2]
                t0,t1=grid[i:i+2]
                n=max(1,math.ceil(np.linalg.norm(p1-p0)),
                      math.ceil(angle*(t1-t0)/math.radians(2)))
                for f in np.linspace(0.,1.,n+1):
                    if not check((1-f)*p0+f*p1,orientation((1-f)*t0+f*t1).as_quat()):
                        return None
                p=pa.copy() if i==0 else p0
                q=np.asarray(a["quat_xyzw"]) if i==0 else orientation(t0).as_quat()
                path.append(dict(nozzle_mm=p,surface_mm=p.copy(),quat_xyzw=q,face=-1,
                                 surface_id=-1,atx_pose_ids=[a["pose_id"]] if i==0 else []))
        last=poses[-1]
        path.append(dict(last,atx_pose_ids=[last["pose_id"]]))
        return path
    # Use the smooth drawing when CAD permits; otherwise retain the checked
    # straight interpolation rather than dropping controls or bypassing CAD.
    if curve is not None:
        path=checked_path(True)
        if path is not None:return path
    path=checked_path(False)
    if path is None:
        raise ValueError("Manual hole ATX: interpolated gun or spray plume collides with CAD.")
    return path


def recheck_edited_side(rows,vertices,faces,labels,allowed,profile,spacing,tilt,
                        factor,actor,conveyor,maximum):
    """Recheck an edited continuous side stroke without changing its X window.

    Original ATX sparse coverage is no longer a certificate after an edit.
    Keep the selected group and spray-on sequence; fresh AT2/AT4 required.
    """
    from core.atx_group_connection import ConnectionSearch
    from core.confirmed_world_x import FIELD
    if len(rows)<2 or not all(r.get("_atx_side_source_group") is not None for r in rows):
        raise ValueError("Edited side group requires at least two side waypoints.")
    patches={int(labels[r["face_index"]]) for r in rows
             if 0<=r.get("face_index",-1)<len(faces) and allowed[r["face_index"]]}
    if not patches:raise ValueError("Edited side group has no selected CAD surface.")
    search=ConnectionSearch(vertices,faces,labels,allowed,patches,profile,spacing,tilt,lambda:None)
    start=float(rows[0][FIELD]);end=float(rows[0][TIMING_FIELDS[0]])
    window=(end-start)/conveyor
    if not np.isfinite(window) or window<=0 or any(
            not math.isclose(float(r[FIELD]),start,abs_tol=1e-9,rel_tol=0)
            or not math.isclose(float(r[TIMING_FIELDS[0]]),end,abs_tol=1e-9,rel_tol=0) for r in rows):
        raise ValueError("Edited side group has inconsistent X window.")
    checked=[]
    actor=np.asarray(actor,float)
    for i,row in enumerate(rows,1):
        r=dict(row)
        nozzle=np.asarray(r["nozzle_point_product"],float)*factor
        quat=np.asarray(r["quaternion_product_xyzw"],float)
        witness=search.witness(nozzle,quat)
        # Explicit side-only connectors may cross CAD borders or air, but
        # never bypass the full-product gun/clearance check.
        if witness is None and r.get("_atx_side_gap_connector") is True:
            witness=search.gap_witness(nozzle,quat)
        if witness is None:
            raise ValueError(f"Edited side group {r['group_id']}, waypoint {i}: CAD aim or clearance rejected.")
        if checked and search.gap_segment(checked[-1][1],witness) is None:
            raise ValueError(f"Edited side group {r['group_id']}, segment {i-1}: CAD clearance or stationary orientation rejected.")
        axis=Rotation.from_quat(quat).as_matrix()[:,2]
        hit=np.asarray(witness["surface_mm"])/factor
        normal=np.asarray(witness["surface_normal"])
        r.update(face_index=int(witness["face"]),surface_id=int(witness["surface_id"]),surface_point_product=hit,
                 surface_normal_product=normal,spray_direction_product=axis,
                 surface_point_world=actor[:3,:3]@hit+actor[:3,3],
                 surface_normal_world=actor[:3,:3]@normal,
                 spray_direction_world=actor[:3,:3]@axis,
                 spray_on=True, surface_point_source="SIDE_SPRAY_ON_CONNECTOR" if witness.get("side_gap_connector") else "PICKED_SURFACE")
        if witness.get("side_gap_connector"):r["_atx_side_gap_connector"]=True
        else:r.pop("_atx_side_gap_connector",None)
        # The operator's modified geometry supersedes the previous fixed
        # baseline anchor correspondence, not the assigned conveyor window.
        for key in ("_atx_side_edited","_atx_side_fixed_baseline","_atx_side_baseline_first","_atx_side_original_anchor_ids",
                    "_atx_side_original_nozzle_mm","_atx_side_original_surface_mm","_atx_side_original_face",
                    "_reachability_status","_fixed_x_dynamic_status","_standard_guide"):
            r.pop(key,None)
        r["_atx_side_baseline_status"]="MANUAL_EDIT_CAD_RECHECKED"
        checked.append((r,witness))
    points=np.asarray([w["nozzle_mm"] for _,w in checked])
    cumulative=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    speed=float(cumulative[-1]/window)
    if not 0<speed<=maximum+1e-9:
        raise ValueError(f"Edited side group requires {speed:.3f} mm/s in the selected window; allowed maximum {maximum:.3f} mm/s.")
    for (r,_),distance in zip(checked,cumulative):
        t=float(distance/speed)
        r.update({SPEED_FIELD:speed,CALCULATED_SPEED_FIELD:True,TIMING_FIELDS[1]:window,
                  TIMING_FIELDS[2]:window,"t_product_s":float(rows[0]["t_product_s"])+t,
                  "timestamp":float(rows[0]["timestamp"])+t})
    return [r for r,_ in checked]


def finish_sparse_groups(records,vertices,faces,labels,allowed,profile,spacing,tilt,
                         factor,actor,conveyor,minimum,maximum,*,hole_sample_validator=None,preferred_speed=None):
    """Materialize saved ATX groups only at normal Finish Spray Path.

    Preserve every saved control and its chosen X window. Separate checked
    bore arcs become independent spray groups, never spray-on gap bridges.
    Interpolate with existing CAD checks; no scheduler or reranking.
    For positive windows, use the minimum as the manual Hole starting
    cruise, or the normal configured cruise for other methods; increase
    either when required by the selected window. AT2/AT4
    certification remains mandatory.
    An isolated terminal station uses minimum speed, with a provisional
    forward interval only if it fits the configured range and other groups.
    """
    from itertools import groupby
    from core.atx_catalogue import context_signature
    from core.atx_anchor_recovery import recover_ranked_geometry,exact_anchor
    from core.atx_group_connection import ConnectionSearch,join_strokes,arc
    from core.standard_drafts import expand_standard_drafts
    from core.confirmed_world_x import BATCH
    if not (math.isfinite(conveyor) and conveyor>0 and 20<=minimum<=maximum<=350):
        raise ValueError("Positive conveyor speed and approved 20–350 mm/s range required.")
    if preferred_speed is not None:
        if not math.isfinite(preferred_speed) or preferred_speed<=0:
            raise ValueError("Preferred painting speed must be positive and finite.")
        preferred_speed=min(maximum,max(minimum,float(preferred_speed)))
    signature=context_signature(vertices,faces,labels,allowed,profile,spacing,tilt)
    out=[]
    # Check saved groups too (including groups from other catalogue loads).
    # Never infer a forward allowance from an unknown or conflicting group.
    from core.confirmed_world_x import FIELD
    saved_areas={}
    for r in records:
        key=r["group_id"]
        route=r.get("_atx_sparse_route")
        if route:
            saved_areas[key]=(float(route["start_x_m"]),float(route["end_x_m"]))
        elif key not in saved_areas and FIELD in r:
            x=float(r[FIELD])
            saved_areas[key]=(x,float(r.get(TIMING_FIELDS[0],x)))
        elif key not in saved_areas:
            saved_areas[key]=None
    # Reserve IDs across the whole input, including groups not yet expanded.
    next_group=max((int(r["group_id"]) for r in records),default=0)+1
    next_stroke=max((int(r["stroke_id"]) for r in records),default=-1)+1
    for _,group in groupby(records,key=lambda r:(r["group_id"],r["stroke_id"])):
        rows=list(group)
        if any(r.get("_atx_side_edited") for r in rows):
            out.extend(recheck_edited_side(rows,vertices,faces,labels,allowed,profile,spacing,tilt,
                                          factor,actor,conveyor,maximum))
            continue
        if not any("_atx_sparse_control_id" in r for r in rows):
            out.extend(rows);continue
        route=rows[0].get("_atx_sparse_route")
        if not route or route["context_signature"]!=signature:
            raise ValueError("ATX draft geometry or settings changed; regenerate the group.")
        if [r.get("_atx_sparse_control_id") for r in rows]!=[p["pose_id"] for p in route["poses"]]:
            raise ValueError("ATX controls were deleted or reordered; regenerate the group.")
        for r,p in zip(rows,route["poses"]):
            if (not np.allclose(np.asarray(r["nozzle_point_product"])*factor,p["nozzle_mm"],rtol=0,atol=1e-6)
                    or not np.allclose(np.asarray(r["surface_point_product"])*factor,p["surface_mm"],rtol=0,atol=1e-6)
                    or abs(np.dot(r["quaternion_product_xyzw"],p["quat_xyzw"]))<1-1e-9):
                raise ValueError("ATX controls were edited; regenerate before Finish Spray Path.")
        gid=route["group"]; chosen=set(route["covered_pose_ids"])
        patches={p["surface_id"] for p in route["poses"]}
        # Full groups use the standard CAD generator for contour closure and
        # bore validation. Its catalogue is a projection of the actual common
        # endpoint passes, not a new geometric reachability claim.
        side_parts=route.get("side_partials")
        if side_parts:
            if route.get("continuous_only") and (route.get("preview_only") or len(side_parts)!=1 or
                    not math.isclose(side_parts[0]["start_x_m"],route["start_x_m"],abs_tol=1e-9,rel_tol=0) or
                    not math.isclose(side_parts[0]["end_x_m"],route["end_x_m"],abs_tol=1e-9,rel_tol=0)):
                raise ValueError("Side-surface group requires one full-window spray-on run; optimize again.")
            if route.get("explicit_window") and not math.isclose(side_parts[0]["start_x_m"],route["start_x_m"],abs_tol=1e-9,rel_tol=0):
                raise ValueError("First side stroke must start at the selected X; reoptimize.")
            # Separate vertical strokes are already scheduled, not one
            # disconnected spray-on path. Recover each exact checked guide.
            if not all(v=="side_surface" for v in route["surface_methods"].values()):
                raise ValueError("Invalid side-surface route provenance.")
            if route.get("continuous_only") and not side_parts[0].get("fixed_baseline"):
                raise ValueError("Side route needs the fixed-baseline optimiser; optimize again.")
            strokes=[]; cross_search=None
            for part in side_parts:
                if "connected_points" in part:
                    if cross_search is None:
                        if route.get("manual_side_optimization") is True and route.get("manual_controls") is True:
                            from core.trajectory_x_pose import validate_manual_controls
                            cross_search=validate_manual_controls(route["source_poses"],vertices,faces,labels,
                                allowed,profile,spacing,tilt,lambda:None)
                            if cross_search is None:
                                raise ValueError("Hole insertion controls cannot use manual side optimization.")
                        else:
                            cross_search=ConnectionSearch(vertices,faces,labels,allowed,
                                {int(p) for p in route["surface_methods"]},profile,spacing,tilt,lambda:None)
                    points=part["connected_points"]
                    by_id={p["pose_id"]:p for p in route["source_poses"]}
                    seen=[]
                    references=part.get("fixed_baseline_source_points",points)
                    if len(references)!=len(points):
                        raise ValueError(f"Group {gid}: fixed-baseline source count changed.")
                    if part.get("fixed_baseline"):
                        from core.atx_side_fixed_baseline import audit_fixed_baseline
                        # The viewport/product-world rotation is the same;
                        # selected world X is supplied by the route itself.
                        audit_fixed_baseline(part,points,cross_search,profile,actor,conveyor)
                        if (not math.isclose(part["fixed_baseline"]["half_width_mm"],route["side_baseline"]["corridor_mm"],abs_tol=1e-9)
                                or not math.isclose(part["fixed_baseline"]["world_x_m"],route["side_baseline"]["world_x_m"],abs_tol=1e-9)):
                            raise ValueError("Fixed-baseline corridor changed; optimize again.")
                    for p,ref in zip(points,references):
                        ids=p.get("atx_pose_ids",[])
                        for i in ids:
                            original=by_id.get(i)
                            if (original is None or ref["face"]!=original["face"] or ref["surface_id"]!=original["surface_id"]
                                    or exact_anchor(original,cross_search) is None or any(
                                    not np.allclose(ref[k],original[k],rtol=0,atol=1e-6)
                                    for k in ("nozzle_mm","surface_mm","quat_xyzw"))):
                                raise ValueError(f"Group {gid}: cross-face anchor changed.")
                        seen.extend(ids)
                        gap=ref.get("side_gap_connector") is True
                        if gap and (not part.get("fixed_baseline") or ids or not ref.get("connector_only")):
                            raise ValueError(f"Group {gid}: invalid spray-on gap connector.")
                        witness=(cross_search.gap_witness(p["nozzle_mm"],p["quat_xyzw"]) if gap
                                 else cross_search.witness(p["nozzle_mm"],p["quat_xyzw"]))
                        if witness is None or np.linalg.norm(np.asarray(witness["surface_mm"])-p["surface_mm"])>1e-4:
                            raise ValueError(f"Group {gid}: cross-face spray geometry no longer valid.")
                    if seen!=part["pose_ids"] or any(cross_search.segment(a,b) is None for a,b in zip(points,points[1:])):
                        raise ValueError(f"Group {gid}: cross-face connection changed or blocked.")
                    if part.get("continuous_subpaths") or part.get("continuous_anchor_windows"):
                        from core.atx_side_continuous import verify_chain
                        verify_chain(part,points,conveyor)
                    strokes.append(dict(points=points,surface=points[0]["surface_id"],internal=False))
                    continue
                partial=dict(route,covered_pose_ids=part["pose_ids"])
                recovered,_=standard_strokes_for_route(partial,vertices,faces,labels,allowed,profile,spacing,tilt)
                if len(recovered)!=1 or recovered[0].get("internal"):
                    raise ValueError(f"Group {gid}: side-surface fragment is not a single checked exterior guide.")
                stroke=recovered[0]
                if part["reverse"]:stroke["points"].reverse()
                if [i for p in stroke["points"] for i in p.get("atx_pose_ids",[])]!=part["pose_ids"]:
                    raise ValueError(f"Group {gid}: side-surface guide anchors changed.")
                strokes.append(stroke)
        elif route.get("manual_controls") is True:
            from core.trajectory_x_pose import validate_manual_controls
            search=validate_manual_controls(route["poses"],vertices,faces,labels,allowed,profile,spacing,tilt,lambda:None)
            if search is None:
                path=hole_plane_path(route["poses"],spacing,hole_sample_validator)
                strokes=[dict(points=path,surface=-1,internal=False,hole_route=True)]
            else:
                if any(p.get("manual_pose_only") is True for p in route["poses"]):
                    raise ValueError(f"Group {gid}: manual pose-only controls require an approved paintable CAD spray hit before painting.")
                anchors=[exact_anchor(p,search) for p in route["poses"]]
                if any(a is None for a in anchors):
                    raise ValueError(f"Group {gid}: manual CAD anchor rejected.")
                path=[anchors[0]]
                for anchor in anchors[1:]:
                    bridge=search.connect(path[-1],anchor)
                    if bridge is None:
                        raise ValueError(f"Group {gid}: no checked continuous connection between drawn ATX controls.")
                    path.extend([*bridge,anchor])
                strokes=[dict(points=path,surface=path[0]["surface_id"],internal=False)]
        elif all("standard_stroke_index" in p for p in route["source_poses"]):
            strokes,search=standard_strokes_for_route(route,vertices,faces,labels,allowed,profile,spacing,tilt)
        elif len(chosen)==len(route["source_poses"]) and not route.get("single_station"):
            n=len(route["poses"]); ids=list(range(n))
            grid=[route["start_x_m"],route["end_x_m"]]
            cat=dict(poses=route["poses"],world_x_m=grid,selected_group_ids=[gid],
                selected_surface_ids=sorted(patches),surface_groups={str(p):gid for p in patches},
                surface_methods={str(p):route["surface_methods"][str(p)] for p in patches},
                reach_bound_counts=[n,n],stations=[dict(index=i,x_m=x,checked_ids=ids,
                    reach_bound_count=n,solutions=[dict(pose_index=j) for j in ids]) for i,x in enumerate(grid)])
            geom,search=recover_ranked_geometry(cat,vertices,faces,labels,allowed,profile,spacing,tilt,
                                               gid,lambda:None,lambda _:None)
            strokes=geom["strokes"]
        else:
            # A partial bore must not be replaced with exterior interpolation.
            from core.internal_bore import detect_bore
            v=np.asarray(vertices);f=np.asarray(faces);lab=np.asarray(labels)
            tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.linalg.norm(cross,axis=1)
            bore_patches={patch for patch in patches if
                route["surface_methods"][str(patch)].startswith("internal_") or
                (route["surface_methods"][str(patch)]!="contour" and
                 detect_bore(v,f,np.flatnonzero((lab==patch)&(norm>1e-12)),cross,norm) is not None)}
            if bore_patches:
                # Older ATX files lack standard indices; the existing exact
                # regeneration/remapping in standard_strokes_for_route must
                # identify every original control before trimming the guide.
                legacy=dict(route)
                legacy.pop("_standard_strokes",None)
                strokes,search=standard_strokes_for_route(legacy,vertices,faces,labels,allowed,profile,spacing,tilt)
            else:
                search=ConnectionSearch(vertices,faces,labels,allowed,patches,profile,spacing,tilt,lambda:None)
                strokes=[]
                for _,patch_poses in groupby(route["poses"],key=lambda p:p["surface_id"]):
                    anchors=[exact_anchor(p,search) for p in patch_poses]
                    if any(a is None for a in anchors):raise ValueError(f"Group {gid}: saved CAD anchor rejected.")
                    path=[anchors[0]]
                    for a in anchors[1:]:
                        bridge=search.connect(path[-1],a)
                        if bridge is None:
                            strokes.append(dict(points=path,surface=path[0]["surface_id"],internal=False))
                            path=[a]
                        else:path.extend([*bridge,a])
                    strokes.append(dict(points=path,surface=path[0]["surface_id"],internal=False))
        # Opt in only on known general/manual exterior routes, never the
        # explicit Circle, Contour/Edge, Hole, Side or bore methods.  For
        # Automatic, require actual regenerated non-circular standard guides;
        # old unclassified catalogues keep their original policy.
        curvature_surface=curvature_surface_route(route,strokes)
        separate_bore_arcs=len(strokes)>1 and any(s.get("internal") for s in strokes)
        if len(strokes)>1 and not separate_bore_arcs and not side_parts:
            strokes=join_strokes(strokes,search,lambda:None)
        retained={i for s in strokes for p in s["points"] for i in p.get("atx_pose_ids",[])}
        if not strokes or (len(strokes)!=1 and not separate_bore_arcs and not side_parts) or retained!=chosen:
            raise ValueError(f"Group {gid}: no continuous checked connection retaining every saved control.")
        single=route.get("single_station",False)
        start=float(route["start_x_m"])
        seconds=(route["end_x_m"]-start)/conveyor
        if single and (not math.isfinite(start) or abs(seconds)>1e-9):
            raise ValueError(f"Group {gid}: invalid single-station metadata.")
        terminal=single and len(strokes)==1 and all(
            other==rows[0]["group_id"] or (area is not None and area[1]<start-1e-9)
            for other,area in saved_areas.items())
        # Each arc keeps the original sampled availability window. This is
        # independent feasibility, not a combined conveyor timing guarantee.
        for index,stroke in enumerate(strokes):
            group_id=rows[0]["group_id"] if index==0 else next_group
            stroke_id=rows[0]["stroke_id"] if index==0 else next_stroke
            if index:
                next_group+=1;next_stroke+=1
            # AT2 and AT4 now use wall impact length for explicit bore arcs.
            length=(float(np.linalg.norm(np.diff([p["surface_mm"] for p in stroke["points"]],axis=0),axis=1).sum())
                    if stroke.get("internal") else arc(stroke["points"]))
            if length<=0 or not math.isfinite(length):raise ValueError(f"Group {gid}: invalid path length.")
            if side_parts:
                part=side_parts[index]
                start=float(part["start_x_m"])
                end=float(part["end_x_m"])
                seconds=(end-start)/conveyor
                speed=float(part["speed_mm_s"])
                if (not float(route["start_x_m"])-1e-9<=start<end<=float(route["end_x_m"])+1e-9
                        or not math.isclose(length,part["length_mm"],abs_tol=1e-6,rel_tol=1e-8)
                        or not 0<speed<=maximum+1e-9 or seconds<=0 or not math.isclose(length/speed,seconds,abs_tol=1e-7)
                        or (index and start<side_parts[index-1]["end_x_m"]-1e-9)):
                    raise ValueError(f"Group {gid}: side-surface scheduled length or time changed; rerun ATX.")
                timing=dict(start_x_m=start,end_x_m=end,window_s=seconds,painting_time_s=length/speed)
            elif single:
                speed=minimum
                duration=length/speed
                end=start+conveyor*duration
                limit=float(route["forward_x_limit_m"])
                # No claim that X beyond the station passed ATX. AT4 must
                # validate every moving pose; if no room, retain AT2 only.
                moving_proposal=terminal and math.isfinite(limit) and end<=limit+1e-9
                timing=dict(end_x_m=end,window_s=duration,painting_time_s=duration,
                            stationary_only=not moving_proposal)
            else:
                if seconds<=0:raise ValueError(f"Group {gid}: invalid conveyor window.")
                required=length/seconds
                if required>maximum+1e-9:raise ValueError(f"Group {gid}: calculated required speed {required:.3f} mm/s exceeds configured maximum {maximum:.3f} mm/s. Change the X area or conveyor speed; no substitute speed used.")
                speed=required
                timing=dict(window_s=seconds,painting_time_s=length/speed)
            dense=draft_records(dict(route,group=group_id,strokes=[stroke],speed_mm_s=speed,**timing),
                                factor,actor,spacing)
            for r in dense:
                r["group_id"]=group_id;r["stroke_id"]=stroke_id
                r[BATCH]=rows[0][BATCH]
                if side_parts:
                    r.update(_atx_side_source_group=gid,
                             _atx_side_baseline_world_x_m=float(route["side_baseline"]["world_x_m"]),
                             _atx_side_corridor_mm=float(route["side_baseline"]["corridor_mm"]),
                             _atx_side_area_start_x_m=float(route["start_x_m"]),
                             _atx_side_area_end_x_m=float(route["end_x_m"]),
                             _atx_side_baseline_status=route.get("baseline_first_status","NO_CAD_CONTEXT"))
                    if part.get("continuous_subpaths") or part.get("continuous_anchor_windows"):
                        r["_atx_side_continuous"]=True
                    if part.get("baseline_first"):
                        r["_atx_side_baseline_first"]=True
                    if part.get("fixed_baseline"):
                        r["_atx_side_fixed_baseline"]=True
                for guide in r.get("_standard_guide",[]):
                    guide[BATCH]=rows[0][BATCH]
                    if side_parts:
                        guide.update(_atx_side_source_group=gid,
                                     _atx_side_baseline_world_x_m=float(route["side_baseline"]["world_x_m"]),
                                     _atx_side_corridor_mm=float(route["side_baseline"]["corridor_mm"]),
                                     _atx_side_area_start_x_m=float(route["start_x_m"]),
                                     _atx_side_area_end_x_m=float(route["end_x_m"]),
                                     _atx_side_baseline_status=route.get("baseline_first_status","NO_CAD_CONTEXT"))
                        if part.get("continuous_subpaths") or part.get("continuous_anchor_windows"):
                            guide["_atx_side_continuous"]=True
                        if part.get("baseline_first"):
                            guide["_atx_side_baseline_first"]=True
                        if part.get("fixed_baseline"):
                            guide["_atx_side_fixed_baseline"]=True
                r["timestamp"]+=rows[0]["timestamp"];r["t_product_s"]+=rows[0]["t_product_s"]
            expanded=expand_standard_drafts(dense,factor,actor,spacing)
            if curvature_surface:
                for row in expanded:
                    row["_atx_curvature_surface"]=True
            if side_parts:
                from core.atx_side_surface import unscheduled_anchors
                # Keep the full original unscheduled pose records as
                # display-only metadata, never as motion or export rows.
                expanded[0]["_atx_side_unscheduled_anchors"]=unscheduled_anchors(route)
                if part.get("fixed_baseline"):
                    refs=part["fixed_baseline_source_points"]
                    if len(refs)!=len(expanded):
                        raise ValueError("Fixed-baseline dense waypoint count changed.")
                    for row,ref in zip(expanded,refs):
                        row.update(_atx_side_original_anchor_ids=list(ref.get("atx_pose_ids",[])),
                                   _atx_side_original_nozzle_mm=list(ref["nozzle_mm"]),
                                   _atx_side_original_surface_mm=list(ref["surface_mm"]),
                                   _atx_side_original_face=int(ref["face"]))
                        if ref.get("side_gap_connector") is True:
                            row.update(surface_point_source="SIDE_SPRAY_ON_CONNECTOR",
                                       _atx_side_gap_connector=True)
                for r in expanded:
                    r["_atx_side_start_time_s"]=(start-float(route["start_x_m"]))/conveyor
                    r["_atx_side_gap_before_s"]=float(part.get("spray_off_gap_before_s",0.))
                    r["t_product_s"]+=r["_atx_side_start_time_s"]
                    r["timestamp"]+=r["_atx_side_start_time_s"]
            if stroke.get("hole_route"):
                for r in expanded:
                    r.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE")
                    if route.get("collision_validation")=="DEFERRED_TO_AT2":r["_atx_collision_deferred"]=True
            out.extend(expanded)
    # Keep times strictly ordered after dense expansion (the actual motion
    # schedule still comes from AT2/AT4).
    offset=0.;last=None
    for i,r in enumerate(out):
        r=dict(r);out[i]=r
        t=float(r["t_product_s"])+offset
        if last is not None and t<last:
            offset+=last-t+.01;t=last+.01
        r["timestamp"]+=offset;r["t_product_s"]=t;last=t
    return out
