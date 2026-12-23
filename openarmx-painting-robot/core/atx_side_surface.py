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


def compensated_guide_points(points_mm, product_transform, start_x_m, conveyor_m_s, speed_mm_s):
    """World-mm samples of the unchanged product-local guide on the conveyor.

    Time is product-local TCP arc length / requested cruise, exactly the
    provisional side-surface timing convention. No IK or collision claim.
    """
    points=np.asarray(points_mm,float)
    matrix=np.asarray(product_transform,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    world=points@matrix[:3,:3].T+1000.*matrix[:3,3]
    world[:,0]+=1000.*(start_x_m-matrix[0,3]+conveyor_m_s*arc/speed_mm_s)
    return world


def _baseline_search(tracks, grid, passed, occupied, lo, hi, conveyor, preferred, maximum,
                     rotation, poses, stop, *, candidate_limit=20000):
    """Bounded deterministic search over checked vertical guide fragments.

    Each candidate has a contiguous bracket of passed anchor stations.
    At a trial baseline we calculate the arrival time of its compensated
    midpoint, clamp to that bracket, and choose chronological up/down
    strokes. Coverage-first comparison is done by the caller.
    """
    candidates=[]
    axis=rotation[0]
    vertical=rotation.T@[0.,0.,1.]
    # Boolean reachability by anchor, built once (never interpolate a pass).
    masks={}
    for si,items,xyz,arc in tracks:
        stop()
        world_offset=xyz@axis/1000.
        for idx,_ in items:
            masks[idx]=np.asarray([idx in passed.get(i,()) for i in range(lo,hi+1)],bool)
        free=~occupied[lo:hi]
        for a,(idx,p) in enumerate(items[:-1]):
            stop()
            common=masks[idx].copy()
            j0=p["standard_point_index"]
            for b in range(a+1,len(items)):
                idx2,p2=items[b];common&=masks[idx2]
                available=common[:-1]&common[1:]&free
                if not available.any():break
                j1=p2["standard_point_index"]
                length=float(arc[j1]-arc[j0])
                if length<=1e-9:continue
                dz=float((xyz[j1]-xyz[j0])@vertical)
                if abs(dz)<.60*length:continue
                transitions=np.flatnonzero(np.diff(np.r_[False,available,False]))
                intervals=[(float(grid[lo+l]),float(grid[lo+r]))
                           for l,r in zip(transitions[::2],transitions[1::2])
                           if grid[lo+r]-grid[lo+l]>=conveyor*length/maximum-1e-10]
                if not intervals:continue
                # Precompute forward/reverse moving projection for each speed.
                # Integral timing uses all dense points, not just endpoints.
                projection=world_offset[j0:j1+1]
                fractions=(arc[j0:j1+1]-arc[j0])/length
                choices={}
                for speed in sorted({preferred,maximum}):
                    dx=conveyor*length/speed
                    for rev in (False,True):
                        line=(projection[::-1]+dx*(1.-fractions[::-1]) if rev
                              else projection+dx*fractions)
                        choices[(speed,rev)]=(float(line.min()),float(line.max()),dx)
                candidates.append((si,a,b,[k for k,_ in items[a:b+1]],length,dz,intervals,choices))
                if len(candidates)>candidate_limit:
                    return [],True
    if not candidates:return [],False
    # Candidate baseline hypotheses: centers of feasible arrival ranges for
    # long fragments, including extremes, median and quantiles. A small fixed
    # set bounds runtime without claiming a global optimum.
    anchors=[]
    for si,a,b,ids,length,dz,intervals,choices in candidates:
        mn,mx,dx=choices[(maximum,dz<0)]
        mid=(mn+mx)/2
        for l,r in intervals:
            anchors.extend((l+mid,(l+r-dx)/2+mid,r-dx+mid))
    if not anchors:return [],False
    baselines=sorted(set(float(x) for x in np.quantile(anchors,[0.,.15,.3,.5,.7,.85,1.])))
    tolerance=max(float(np.median(np.diff(grid))),1e-6)
    proposals=[]
    evaluations=0
    for speed in sorted({preferred,maximum}):
        for baseline in baselines:
            stop()
            edges=set();parts=[];cursor=float(grid[lo])
            while cursor<grid[hi]-1e-10:
                stop();best=None
                ascending=len(parts)%2==0
                for ci,(si,a,b,ids,length,dz,intervals,choices) in enumerate(candidates):
                    if ci%128==0:stop()
                    evaluations+=1
                    if evaluations>600000:
                        return proposals,True
                    if any((si,k) in edges for k in range(a,b)):continue
                    rev=(dz>0)!=ascending
                    mn,mx,dx=choices[(speed,rev)]
                    ideal=baseline-(mn+mx)/2
                    for l,r in intervals:
                        earliest=max(l,cursor);latest=r-dx
                        if earliest>latest+1e-10:continue
                        start=min(max(ideal,earliest),max(earliest,latest))
                        end=min(r,start+dx)
                        error=max(abs(start+mn-baseline),abs(start+mx-baseline))
                        # Prefer an earlier complete stroke among similarly
                        # centered choices; later arrivals remain available.
                        score=(round(error/tolerance),-length,start,error,si,a)
                        if best is None or score<best[0]:
                            best=(score,si,a,b,ids,length,rev,start,end,l,r)
                if best is None:break
                _,si,a,b,ids,length,rev,start,end,l,r=best
                i=min(hi-1,int(np.searchsorted(grid,end-1e-10,side="right")-1))
                i=max(lo,i)
                next_cursor=min(float(grid[-1]),end+float(grid[i+1]-grid[i]))
                ordered=ids[::-1] if rev else ids
                parts.append(dict(pose_ids=[poses[k]["pose_id"] for k in ordered],
                    standard_stroke_index=si,reverse=rev,start_x_m=start,end_x_m=end,
                    length_mm=length,speed_mm_s=speed,window_s=(end-start)/conveyor,
                    painting_time_s=length/speed,checked_bracket_x_m=[l,r],
                    reserved_until_x_m=next_cursor))
                edges.update((si,k) for k in range(a,b))
                cursor=next_cursor
            if parts:proposals.append((parts,edges))
    return proposals,False


def _baseline_metrics(parts, guides, by_id, product, conveyor):
    """Attach exact planned compensated X envelope for the displayed strokes."""
    extrema=[]
    for part in parts:
        points=guides[part["standard_stroke_index"]]["points"]
        a,b=sorted((by_id[part["pose_ids"][0]]["standard_point_index"],
                    by_id[part["pose_ids"][-1]]["standard_point_index"]))
        local=[p["nozzle"] for p in points[a:b+1]]
        if part["reverse"]:local.reverse()
        world=compensated_guide_points(local,product,part["start_x_m"],conveyor,part["speed_mm_s"])
        low,high=float(world[:,0].min()/1000.),float(world[:,0].max()/1000.)
        part["compensated_world_x_m"]=[low,high]
        extrema.extend((low,high))
    if not extrema:return None
    lo,hi=min(extrema),max(extrema)
    return dict(world_x_m=(lo+hi)/2.,span_mm=(hi-lo)*1000.,
                max_deviation_mm=(hi-lo)*500.,min_world_x_m=lo,max_world_x_m=hi,
                conveyor_mm_s=conveyor*1000.)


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
        def schedule(mode):
            """Try grid-aligned or tightly packed slots within checked brackets.

            A fractional slot is a proposal inside consecutive *passed*
            samples, never a claim that the intervening pose was IK checked.
            AT2 and AT4 must independently validate it.
            """
            used_edges=set();partials=[];cursor=float(grid[lo])
            while cursor<grid[hi]-1e-10:
                stop()
                i=min(hi-1,int(np.searchsorted(grid,cursor+1e-10,side="right")-1))
                if occupied[i]:
                    cursor=float(grid[i+1]);continue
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
                            dz=float((xyz[j1]-xyz[j0])@vertical)
                            if abs(dz)<.60*length:continue
                            budget=(grid[last]-cursor)/conveyor
                            if length>maximum*budget+1e-8:break
                            target=maximum if mode=="compact_fast" else preferred
                            if mode=="grid":
                                desired=cursor+conveyor*length/target
                                end_i=min(last,max(i+1,int(np.searchsorted(grid,desired-1e-12))))
                                end=float(grid[end_i])
                                speed=max(target,length/((end-cursor)/conveyor))
                            else:
                                speed=max(target,length/budget)
                                end=min(float(grid[last]),cursor+conveyor*length/speed)
                            if speed>maximum+1e-7:continue
                            ids=[k for k,_ in items[a:b+1]]
                            score=((len(ids),-end,length,-si,-a) if mode=="grid"
                                   else (length,len(ids),-grid[last],-end,-si,-a))
                            if best is None or score>best[0]:
                                best=(score,ids,si,a,b,end,length,min(speed,maximum),dz,last)
                if best is None:
                    cursor=float(grid[i+1]);continue
                _,ids,si,a,b,end,length,speed,dz,last=best
                ascending=len(partials)%2==0
                reverse=(dz>0)!=ascending
                ordered=ids[::-1] if reverse else ids
                # Retain the existing one-sample transfer allowance. Compact
                # mode avoids wasting the remainder of the painting interval.
                if mode=="grid":
                    end_i=int(np.searchsorted(grid,end-1e-10))
                    next_cursor=float(grid[min(len(grid)-1,end_i+1)])
                else:
                    next_cursor=min(float(grid[-1]),end+float(grid[i+1]-grid[i]))
                partials.append(dict(pose_ids=[poses[k]["pose_id"] for k in ordered],
                    standard_stroke_index=si,reverse=reverse,start_x_m=cursor,
                    end_x_m=end,length_mm=length,speed_mm_s=speed,
                    window_s=float((end-cursor)/conveyor),painting_time_s=length/speed,
                    checked_bracket_x_m=[float(grid[i]),float(grid[last])],
                    reserved_until_x_m=next_cursor))
                used_edges.update((si,k) for k in range(a,b))
                cursor=next_cursor
            return partials,used_edges
        total_edges=sum(max(0,len(items)-1) for _,items,_,_ in tracks)
        partials,used_edges=schedule("grid")
        def quality(parts,edges):
            return (round(sum(p["length_mm"] for p in parts),7),
                    len({i for p in parts for i in p["pose_ids"]}),len(edges))
        # Only increase speed if it achieves additional genuine coverage.
        # Keep the established preferred-speed plan when coverage is equal.
        if len(used_edges)<total_edges:
            for mode in ("compact","compact_fast"):
                candidate,edges=schedule(mode)
                if quality(candidate,edges)>quality(partials,used_edges):
                    partials,used_edges=candidate,edges
                if len(used_edges)==total_edges:break
        product=np.asarray(catalogue["product_world_transform"],float)
        by_id={p["pose_id"]:p for p in source}
        original_baseline=_baseline_metrics(partials,geometry["strokes"],by_id,product,conveyor)
        proposals,limited=_baseline_search(tracks,grid,passed,occupied,lo,hi,conveyor,preferred,maximum,
                                           product[:3,:3],poses,stop)
        baseline=original_baseline
        for candidate,edges in proposals:
            candidate_baseline=_baseline_metrics(candidate,geometry["strokes"],by_id,product,conveyor)
            before,after=quality(partials,used_edges),quality(candidate,edges)
            # Never trade coverage for a prettier baseline, nor raise the
            # maximum cruise solely to reduce the lateral travel.
            if (after>before or (after==before and candidate_baseline is not None
                    and len(candidate)<=len(partials)
                    and (baseline is None or candidate_baseline["span_mm"]<baseline["span_mm"]-1e-6)
                    and max(p["speed_mm_s"] for p in candidate)<=max(p["speed_mm_s"] for p in partials)+1e-7)):
                partials,used_edges,baseline=candidate,edges,candidate_baseline
        for part in partials:
            occupied |= ((grid[:-1]<part["reserved_until_x_m"]-1e-10)
                         &(grid[1:]>part["start_x_m"]+1e-10))
        if not partials:
            failed.append(dict(group=gid,reason="No continuous vertical fragment fits a positive sampled X window at the approved speeds."))
            continue
        selected=[by_id[k] for part in partials for k in part["pose_ids"]]
        chosen={p["pose_id"] for p in selected}
        reachable={poses[idx]["pose_id"] for i in range(lo,hi+1) for idx in passed.get(i,())
                   if poses[idx]["group_id"]==gid}
        dense_count=sum(abs(by_id[p["pose_ids"][-1]]["standard_point_index"]-
                            by_id[p["pose_ids"][0]]["standard_point_index"])+1 for p in partials)
        ready.append(dict(group=gid,start_x_m=float(grid[lo]),end_x_m=float(grid[hi]),
            reachable_in_window_count=len(reachable),
            uncovered_reachable_pose_ids=sorted(reachable-chosen),dense_waypoint_count=dense_count,
            available_time_s=float((grid[hi]-grid[lo])/conveyor),
            side_baseline=dict(baseline,search_limited=limited,
                original_span_mm=original_baseline["span_mm"] if original_baseline else None),
            poses=selected,source_poses=source,total=len(source),covered_pose_ids=sorted(chosen),
            surface_methods={str(p):"side_surface" for p in patches},side_partials=partials,
            uncovered_guide_edges=total_edges-len(used_edges),
            uncovered_pose_ids=[p["pose_id"] for p in source if p["pose_id"] not in chosen],
            uncovered_surface_ids=sorted(set(patches)-{p["surface_id"] for p in selected}),
            surface_pose_coverage=[dict(surface_id=p,retained=sum(a["surface_id"]==p and a["pose_id"] in chosen for a in source),
                total=sum(a["surface_id"]==p for a in source)) for p in patches]))
    return ready,failed
