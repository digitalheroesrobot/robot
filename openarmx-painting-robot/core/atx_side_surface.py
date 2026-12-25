"""Provisional sequential vertical stroke scheduling from checked ATX controls.

Only explicit side_surface groups enter this planner. No new IK or transfer
path is certified here; unknown stations break availability, and AT2/AT4 must
validate every exported stroke and its motion budget.
"""
import math
from collections import defaultdict
import numpy as np


DEFAULT_CORRIDOR_MM=20.
MAX_VERTICAL_ANGLE_DEG=30.

def schedule_config(motion,bounds):
    if bounds is None:
        raise ValueError("Side surface requires current approved painting speed settings.")
    low,preferred,high=map(float,bounds)
    conveyor=float(motion["workspace_conveyor_speed_mm_s"])/1000.
    if not all(map(math.isfinite,(low,preferred,high,conveyor))) or not (20<=low<=high<=350 and preferred>0 and conveyor>0):
        raise ValueError("Side surface requires positive conveyor speed and an approved 20–350 mm/s range.")
    return dict(conveyor=conveyor,minimum=low,preferred=min(high,max(low,preferred)),maximum=high,corridor_mm=DEFAULT_CORRIDOR_MM)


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


def manual_side_group_ids(catalogue):
    """Exterior manual groups can opt in; never reinterpret hole controls."""
    if catalogue.get("manual_controls") is not True:
        return set()
    groups=defaultdict(list)
    for p in catalogue["poses"]:
        groups[p["group_id"]].append(p)
    return {gid for gid,points in groups.items()
            if not any(p.get("hole_route") for p in points)
            and sum(not p.get("manual_pose_only") for p in points)>=2}


def manual_side_catalogue(catalogue,motion,bounds):
    """Create transient singleton guides from the exact manual ATX anchors.

    No automatic surface generation, invented reachability, or mutation of
    the original catalogue. The existing side optimiser connects these
    candidates in world coordinates using the actual conveyor window.
    """
    import copy
    from scipy.spatial.transform import Rotation
    gids=manual_side_group_ids(catalogue)
    if not gids:raise ValueError("No exterior manual groups with two paintable CAD controls.")
    result=dict(catalogue,poses=copy.deepcopy(catalogue["poses"]),
                surface_methods=dict(catalogue["surface_methods"]),
                _manual_side_source=catalogue,
                _side_schedule=schedule_config(motion,bounds))
    strokes=[]
    for pose in result["poses"]:
        if pose["group_id"] not in gids:continue
        result["surface_methods"][str(pose["surface_id"])]="side_surface"
        if pose.get("manual_pose_only"):continue
        q=np.asarray(pose["quat_xyzw"],float)
        axis=Rotation.from_quat(q).as_matrix()[:,2]
        pose.update(standard_stroke_index=len(strokes),standard_point_index=0)
        strokes.append(dict(patch_id=pose["surface_id"],surface_group_id=pose["group_id"],
            pattern="manual_side_anchor",control_indices=[0],points=[
                dict(nozzle=np.asarray(pose["nozzle_mm"]),surface=np.asarray(pose["surface_mm"]),
                     quat=q,normal=-axis,face=pose["face"],patch_id=pose["surface_id"])]))
    result["_standard_geometry"]=dict(strokes=strokes)
    return result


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


def vertical_guide_ok(world_points, max_angle_deg=MAX_VERTICAL_ANGLE_DEG):
    """Every nonzero dense segment must advance in one vertical direction."""
    delta=np.diff(np.asarray(world_points,float),axis=0)
    length=np.linalg.norm(delta,axis=1)
    delta=delta[length>1e-8]
    if not len(delta) or not np.isfinite(delta).all():return False
    dz=delta[:,2]
    return bool((np.all(dz>0.) or np.all(dz<0.)) and
                np.all(np.linalg.norm(delta[:,:2],axis=1)<=np.tan(np.deg2rad(max_angle_deg))*abs(dz)+1e-8))

def vertical_segment_prefix(world_points):
    """O(1) dense vertical-run checks for the many candidate fragments."""
    d=np.diff(np.asarray(world_points,float),axis=0)
    length=np.linalg.norm(d,axis=1)
    nonzero=length>1e-8
    valid=np.isfinite(d).all(axis=1)&(np.linalg.norm(d[:,:2],axis=1)<=np.tan(np.deg2rad(MAX_VERTICAL_ANGLE_DEG))*abs(d[:,2])+1e-8)
    up=nonzero&valid&(d[:,2]>0.)
    down=nonzero&valid&(d[:,2]<0.)
    bad=(nonzero&~(up|down))|~np.isfinite(d).all(axis=1)
    return np.c_[np.zeros(3,dtype=int),np.cumsum(np.vstack([up,down,bad]),axis=1)]

def vertical_slice_ok(prefix,a,b):
    up,down,bad=prefix[:,b]-prefix[:,a]
    return not bad and bool((up>0 and not down) or (down>0 and not up))


def corridor_width(config):
    width=float(config.get("corridor_mm",DEFAULT_CORRIDOR_MM))
    if not math.isfinite(width) or not 1.<=width<=500.:
        raise ValueError("Side-surface corridor half-width must be 1–500 mm.")
    return width


def _baseline_search(tracks, grid, passed, occupied, lo, hi, conveyor, preferred, maximum,
                     rotation, poses, stop, *, corridor_mm, fixed_first=False, candidate_limit=20000, extra_speeds=()):
    """Bounded deterministic search over checked vertical guide fragments.

    Each candidate has a contiguous bracket of passed anchor stations.
    At a trial baseline we calculate the arrival time of its compensated
    midpoint, clamp to that bracket, and choose chronological up/down
    strokes. Coverage-first comparison is done by the caller.
    """
    candidates=[]
    speeds=sorted({preferred,maximum,*extra_speeds})
    half=corridor_mm/1000.
    axis=rotation[0]
    vertical=rotation.T@[0.,0.,1.]
    # Boolean reachability by anchor, built once (never interpolate a pass).
    masks={}
    for si,items,xyz,arc in tracks:
        stop()
        world_offset=xyz@axis/1000.
        prefix=vertical_segment_prefix(xyz@rotation.T)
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
                if not vertical_slice_ok(prefix,j0,j1):continue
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
                for speed in speeds:
                    dx=conveyor*length/speed
                    for rev in (False,True):
                        line=(projection[::-1]+dx*(1.-fractions[::-1]) if rev
                              else projection+dx*fractions)
                        if float(np.ptp(line))<=2*half+1e-10:
                            choices[(speed,rev)]=(float(line.min()),float(line.max()),dx)
                if not choices:continue
                candidates.append((si,a,b,[k for k,_ in items[a:b+1]],length,dz,intervals,choices))
                if len(candidates)>candidate_limit:
                    return [],True
    if not candidates:return [],False
    # Candidate baseline hypotheses: centers of feasible arrival ranges for
    # long fragments, including extremes, median and quantiles. A small fixed
    # set bounds runtime without claiming a global optimum.
    anchors=[]; first_anchors=[]
    for si,a,b,ids,length,dz,intervals,choices in candidates:
        for mn,mx,dx in choices.values():
            mid=(mn+mx)/2
            for l,r in intervals:
                if r-l>=dx-1e-10:
                    anchors.extend((l+mid,(l+r-dx)/2+mid,r-dx+mid,
                                    l+mx-half,r-dx+mn+half))
                    if fixed_first and abs(l-grid[lo])<1e-9:
                        first_anchors.extend((l+mid,l+mx-half,l+mn+half))
    if not anchors:return [],False
    baselines=sorted(set(float(x) for x in np.quantile(anchors,np.linspace(0,1,13))))
    if first_anchors:
        baselines=sorted(set(baselines+list(map(float,np.quantile(first_anchors,np.linspace(0,1,13))))))
    tolerance=max(float(np.median(np.diff(grid))),1e-6)
    proposals=[]
    evaluations=0
    for speed in speeds:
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
                    if any(set(poses[k]["pose_id"] for k in ids)&set(p["pose_ids"]) for p in parts if si<0 or p["standard_stroke_index"]<0):continue
                    rev=(dz>0)!=ascending
                    if (speed,rev) not in choices:continue
                    mn,mx,dx=choices[(speed,rev)]
                    ideal=baseline-(mn+mx)/2
                    for l,r in intervals:
                        earliest=max(l,cursor,baseline-half-mn);latest=min(r-dx,baseline+half-mx)
                        if earliest>latest+1e-10:continue
                        if fixed_first and not parts:
                            start=float(grid[lo])
                            if not earliest-1e-10<=start<=latest+1e-10:continue
                        else:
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


def side_part_points(part, guides, by_id):
    """Return ordered local nozzle samples and original anchor indexes."""
    if "connected_points" in part:
        points=part["connected_points"]
        return [p["nozzle_mm"] for p in points],[i for i,p in enumerate(points) if p.get("atx_pose_ids")]
    points=guides[part["standard_stroke_index"]]["points"]
    a,b=sorted((by_id[part["pose_ids"][0]]["standard_point_index"],
                by_id[part["pose_ids"][-1]]["standard_point_index"]))
    local=[p["nozzle"] for p in points[a:b+1]]
    if part["reverse"]:local.reverse()
    indices=[(b-by_id[k]["standard_point_index"] if part["reverse"] else
              by_id[k]["standard_point_index"]-a) for k in part["pose_ids"]]
    return local,indices


def _baseline_metrics(parts, guides, by_id, product, conveyor):
    """Attach exact planned compensated X envelope for the displayed strokes."""
    extrema=[]
    for part in parts:
        local,_=side_part_points(part,guides,by_id)
        world=compensated_guide_points(local,product,part["start_x_m"],conveyor,part["speed_mm_s"])
        low,high=float(world[:,0].min()/1000.),float(world[:,0].max()/1000.)
        part["compensated_world_x_m"]=[low,high]
        extrema.extend((low,high))
    if not extrema:return None
    lo,hi=min(extrema),max(extrema)
    return dict(world_x_m=(lo+hi)/2.,span_mm=(hi-lo)*1000.,
                max_deviation_mm=(hi-lo)*500.,min_world_x_m=lo,max_world_x_m=hi,
                conveyor_mm_s=conveyor*1000.)


def select_side_groups(catalogue, gids, selected_windows, reserved=(), *, stop=lambda:None, connection_context=None):
    """Coverage-first scheduling of nonoverlapping, vertical CAD-guide fragments.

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
    corridor_mm=corridor_width(config)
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
        fixed_first=gid in selected_windows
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
        product=np.asarray(catalogue["product_world_transform"],float)
        rotation=product[:3,:3]
        reachable={poses[idx]["pose_id"] for i in range(lo,hi+1) for idx in passed.get(i,())
                   if poses[idx]["group_id"]==gid}
        # Derive a coverage-first clock from the complete vertical guide
        # lengths, excluding unrelated horizontal connectors and unknown edges.
        prefixes={si:vertical_segment_prefix(xyz@rotation.T) for si,items,xyz,arc in tracks}
        target_length=0.
        active_tracks=0
        for si,items,xyz,arc in tracks:
            amount=0.
            for (idx,p),(idx2,p2) in zip(items,items[1:]):
                a,b=p["standard_point_index"],p2["standard_point_index"]
                if (p["pose_id"] in reachable and p2["pose_id"] in reachable
                        and vertical_slice_ok(prefixes[si],a,b)):
                    amount+=float(arc[b]-arc[a])
            target_length+=amount
            active_tracks+=amount>0
        gap_m=float(np.min(np.diff(grid[lo:hi+1])))
        available_s=float((grid[hi]-grid[lo])/conveyor)
        paint_budget=available_s-max(0,active_tracks-1)*gap_m/conveyor
        calculated=min(maximum,target_length/max(paint_budget,1e-9)) if target_length>0 else maximum
        free_end=np.full(len(grid),hi,dtype=int)
        for k in range(hi-1,lo-1,-1):
            free_end[k]=k if occupied[k] else free_end[k+1]
        def schedule(mode, *, transfer_gap=None):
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
                            if not vertical_slice_ok(prefixes[si],j0,j1):continue
                            budget=(grid[last]-cursor)/conveyor
                            if length>maximum*budget+1e-8:break
                            target=maximum if mode=="compact_fast" else calculated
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
                            if any(set(poses[k]["pose_id"] for k in ids)&set(p["pose_ids"]) for p in partials if si<0 or p["standard_stroke_index"]<0):continue
                            score=((len(ids),-end,length,-si,-a) if mode=="grid"
                                   else ((len(ids),-grid[last],-end,length,-si,-a) if mode=="deadline"
                                         else (length,len(ids),-grid[last],-end,-si,-a)))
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
                    next_cursor=min(float(grid[-1]),end+(float(grid[i+1]-grid[i])
                        if transfer_gap is None else transfer_gap))
                end=cursor+conveyor*length/speed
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
        synthetic={}
        by_id={p["pose_id"]:p for p in source}
        def admissible(parts,metrics):
            if not parts or not metrics:return False
            if fixed_first and abs(parts[0]["start_x_m"]-grid[lo])>1e-9:return False
            # The requested width is an optimization preference. Preserve
            # coverage, but never create an unbounded or nonvertical route.
            # The actual planned envelope is separately enforced at AT4.
            return metrics["span_mm"]<=1000.+1e-6

        def quality(parts,edges,metrics):
            # Maximize unique coverage, then minimize cruise and idle time.
            # The corridor is a preference, not a reason to waste conveyor time.
            return (len({i for p in parts for i in p["pose_ids"]}),len(edges),-len(parts),
                    -round(max(p["speed_mm_s"] for p in parts),7),
                    round(sum(p["painting_time_s"] for p in parts),7),
                    -round(max(0.,metrics["span_mm"]-2*corridor_mm),7),
                    -round(metrics["span_mm"],7))
        from core.atx_side_timing import retime_side_slots
        original,original_edges=schedule("grid")
        original_baseline=_baseline_metrics(original,geometry["strokes"],by_id,product,conveyor)
        partials,used_edges,baseline=[],set(),None
        def attach_synthetic(parts):
            # Synthetic track fragments use their own local anchor indices;
            # never overwrite the original catalogue or CAD guide IDs.
            for p in parts:
                si=p["standard_stroke_index"]
                if si in synthetic:
                    points,indexes=synthetic[si]
                    a,b=sorted(indexes[k] for k in (p["pose_ids"][0],p["pose_ids"][-1]))
                    p["connected_points"]=list(points[a:b+1])
                    if p["reverse"]:p["connected_points"].reverse()
            return parts
        def consider(parts,edges):
            nonlocal partials,used_edges,baseline
            attach_synthetic(parts)
            if parts:
                timed=retime_side_slots(parts,float(grid[lo]),float(grid[hi]),conveyor,gap_m,maximum,
                                       fixed_first=fixed_first,reservation_limit=float(grid[-1]))
                if timed:
                    timed_metrics=_baseline_metrics(timed,geometry["strokes"],by_id,product,conveyor)
                    if admissible(timed,timed_metrics):parts=timed
            metrics=_baseline_metrics(parts,geometry["strokes"],by_id,product,conveyor)
            if admissible(parts,metrics) and (baseline is None or quality(parts,edges,metrics)>quality(partials,used_edges,baseline)):
                partials,used_edges,baseline=parts,edges,metrics
        consider(original,original_edges)
        for mode in ("compact","compact_fast","calculated","deadline"):
            consider(*schedule(mode))
        # Try centered schedules even when a full-coverage schedule already
        # exists. Do not sacrifice an anchor to improve the X alignment.
        proposals,limited=_baseline_search(tracks,grid,passed,occupied,lo,hi,conveyor,calculated,maximum,
            rotation,poses,stop,corridor_mm=corridor_mm,fixed_first=fixed_first)
        for candidate,edges in proposals:consider(candidate,edges)
        # When the best route is still incomplete or wide, try a wider
        # baseline search, retaining the strict search result as a candidate.
        if not baseline or len({k for p in partials for k in p["pose_ids"]})<len(reachable) or baseline["span_mm"]>2*corridor_mm+1e-6:
            broad=min(500.,max(corridor_mm,float((grid[hi]-grid[lo])*1000.)))
            if broad>corridor_mm+1e-6:
                proposals,more=_baseline_search(tracks,grid,passed,occupied,lo,hi,conveyor,calculated,maximum,
                    rotation,poses,stop,corridor_mm=broad,fixed_first=fixed_first)
                limited=limited or more
                for candidate,edges in proposals:consider(candidate,edges)
        # Recover previously unscheduled anchors across any selected CAD
        # face in this group, including anchors on different original guides.
        # Keep the old candidate unless unique anchor coverage improves.
        def connection_search():
            from core.atx_group_connection import ConnectionSearch
            vertices,faces,labels,allowed,profile,spacing,tilt=connection_context
            if catalogue.get("_manual_side_source") is not None:
                from core.trajectory_x_pose import validate_manual_controls
                return validate_manual_controls(source,vertices,faces,labels,allowed,profile,spacing,tilt,stop)
            return ConnectionSearch(vertices,faces,labels,allowed,set(patches),profile,spacing,tilt,stop)
        cross_stats=None
        if connection_context is not None and len({k for p in partials for k in p["pose_ids"]})<len(reachable):
            from core.atx_group_connection import ConnectionSearch
            from core.atx_side_connections import connected_tracks,make_connected_stroke
            vertices,faces,labels,allowed,profile,spacing,tilt=connection_context
            search=connection_search()
            paths,links,cross_limited=connected_tracks(poses,reachable,passed,lo,hi,rotation,search,stop)
            limited=limited or cross_limited
            cross_stats=dict(checked_connections=len(links),candidate_chains=len(paths))
            for n,path in enumerate(paths):
                stop()
                points,indices=make_connected_stroke(path,links)
                si=-1-n
                items=[(i,dict(poses[i],standard_point_index=j)) for i,j in zip(path,indices)]
                xyz=np.asarray([p["nozzle_mm"] for p in points],float)
                arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
                synthetic[si]=(points,{poses[i]["pose_id"]:j for i,j in zip(path,indices)})
                tracks.append((si,items,xyz,arc))
                prefixes[si]=vertical_segment_prefix(xyz@rotation.T)
            if paths:
                before=(partials,used_edges,baseline)
                old_count=len({k for p in partials for k in p["pose_ids"]})
                for mode in ("compact","compact_fast","calculated","grid","deadline"):
                    consider(*schedule(mode))
                # Greedy compact candidates are cheap; bounded baseline
                # search adds a second ordering without changing other modes.
                proposals,more=_baseline_search(tracks,grid,passed,occupied,lo,hi,conveyor,calculated,maximum,
                    rotation,poses,stop,corridor_mm=max(corridor_mm, min(500.,(grid[hi]-grid[lo])*1000.)),fixed_first=fixed_first)
                limited=limited or more
                for candidate,edges in proposals:consider(candidate,edges)
                if len({k for p in partials for k in p["pose_ids"]})<old_count:
                    partials,used_edges,baseline=before
        # Robot 2/3 side surfaces: distribute the SAME selected painting window
        # according to sampled joint continuity instead of forcing every
        # stroke to run at the same cruise. Retain every selected anchor,
        # key reachability bracket and spray-off allowance. This is only an
        # ATX proposal; AT2 and AT4 still enforce their original limits.
        if partials and catalogue.get("robot_name") in ("robot2","robot3"):
            from core.atx_side_timing import joint_timing_weights
            weights=joint_timing_weights(partials,catalogue,stop)
            timed=retime_side_slots(partials,float(grid[lo]),float(grid[hi]),conveyor,gap_m,maximum,
                fixed_first=fixed_first,reservation_limit=float(grid[-1]),weights=weights)
            if timed:
                metrics=_baseline_metrics(timed,geometry["strokes"],by_id,product,conveyor)
                if admissible(timed,metrics):
                    partials,baseline=timed,metrics
                    for part,weight in zip(partials,weights):
                        part["joint_timing_weight"]=weight
        # Both robots: replace an inter-stroke spray-off slot with an actual
        # CAD-checked rounded spray-on connection whenever the complete
        # retained route fits its conveyor brackets. Keep disjoint fallbacks.
        baseline_first_status="NO_CAD_CONTEXT"
        if connection_context is not None:
            from core.atx_group_connection import ConnectionSearch
            from core.atx_side_continuous import connect_side_runs,part_points
            from core.atx_side_baseline import full_vertical_parts,baseline_first_route
            vertices,faces,labels,allowed,profile,spacing,tilt=connection_context
            turn_search=connection_search()
            pose_index={p["pose_id"]:i for i,p in enumerate(poses)}
            def connect(parts):
                return connect_side_runs(parts,geometry["strokes"],by_id,grid,passed,pose_index,
                                         turn_search,conveyor,maximum,stop,occupied=occupied)
            previous_ids={k for p in partials for k in p["pose_ids"]}
            old_points=[part_points(p,geometry["strokes"],by_id) for p in partials]
            maximal=full_vertical_parts(tracks,poses,grid,passed,lo,hi,rotation,stop)
            # The new primary candidate does not inherit the old stroke
            # ordering, cruise, individual dates, or transfer reservations.
            # Preserve original guide runs and try connecting isolated
            # reachable anchors too (including those on other selected faces).
            # A singleton is a target, never an independent spray-off job.
            combined=list(maximal)
            present={k for p in combined for k in p["pose_ids"]}
            for part in partials:
                ids=set(part["pose_ids"])
                if not ids&present:
                    combined.append(part);present.update(ids)
            for k in sorted(reachable-present):
                p=by_id[k]
                if "standard_stroke_index" in p:
                    combined.append(dict(standard_stroke_index=p["standard_stroke_index"],
                                         reverse=False,pose_ids=[k]))
            primary=baseline_first_route([maximal,partials,combined],geometry["strokes"],by_id,pose_index,
                grid,passed,occupied,lo,hi,product,conveyor,maximum,turn_search,stop,reachable,
                [q for row in old_points if row for q in row],
                fixed_context=(profile,corridor_mm)) if all(row is not None for row in old_points) else None
            # Baseline width is a preference, never an admission threshold
            # for a full-coverage route. Search the complete existing
            # envelope BEFORE trying a smaller set of targets. The 500 mm
            # ceiling is the existing AT4 numerical/workspace envelope, not
            # a user painting tolerance.
            search_width=500.
            all_sets=[maximal,partials,combined]
            from core.atx_side_fixed_baseline import baseline_risk
            def coverage_rank(part):
                ids=set(part["pose_ids"])
                return (-len(ids),-len({by_id[k].get("standard_stroke_index") for k in ids}),
                        baseline_risk(part),part["fixed_baseline"]["max_deviation_mm"],part["length_mm"])
            if primary is None or baseline_risk(primary)!=(0,0,0.):
                wider=baseline_first_route(all_sets,geometry["strokes"],by_id,pose_index,
                    grid,passed,occupied,lo,hi,product,conveyor,maximum,turn_search,stop,reachable,
                    fixed_context=(profile,search_width))
                if wider is not None and (primary is None or coverage_rank(wider)<coverage_rank(primary)):
                    primary=wider
            if primary is None:
                # Only now try subsets, using the same unrestricted search
                # envelope so narrow partials never displace broader full
                # coverage. Keep remaining source anchors for reanalysis.
                def center(part):
                    return np.mean([np.dot(by_id[k]["nozzle_mm"],product[0,:3])
                                    for k in part["pose_ids"]])
                subsets=[];seen=set()
                def add_subset(sub):
                    ids={k for p in sub for k in p["pose_ids"]}
                    key=tuple(sorted(ids))
                    if not ids or key in seen:return
                    seen.add(key);subsets.append((len(ids),sub,ids))
                for pool in (maximal,partials,combined):
                    ordered=sorted(pool,key=center,reverse=True)
                    n=len(ordered)
                    # A single incompatible middle strip should not force
                    # loss of every subsequent strip. Try leave-one-out
                    # candidates as well as contiguous windows.
                    if 2<n<=32:
                        for a in range(n):add_subset(ordered[:a]+ordered[a+1:])
                    for count in sorted({1,2,3,max(1,n-1),max(1,n-2),max(1,n//2)},reverse=True):
                        if count>=n and n>1:continue
                        for a in range(n-count+1):
                            add_subset(ordered[a:a+count])
                # Try the highest-coverage candidates, reserving attempts
                # for individual longest guides if no multi-guide run fits.
                ranked=sorted(subsets,key=lambda item:-item[0])
                trials=ranked[:6]+[r for r in ranked if len(r[1])==1][:3]
                for count,sub,ids in trials:
                    stop()
                    if primary is not None and count<len(set(primary["pose_ids"])):continue
                    candidate=baseline_first_route([sub],geometry["strokes"],by_id,pose_index,
                        grid,passed,occupied,lo,hi,product,conveyor,maximum,turn_search,stop,ids,
                        fixed_context=(profile,search_width))
                    if candidate is not None and (primary is None or coverage_rank(candidate)<coverage_rank(primary)):
                        primary=candidate
            if primary is None or not reachable<=set(primary["pose_ids"]):
                from core.atx_side_baseline import coverage_graph_route
                graph=coverage_graph_route(tracks,geometry["strokes"],by_id,pose_index,
                    grid,passed,occupied,lo,hi,product,conveyor,maximum,turn_search,stop,
                    reachable,profile,corridor_mm,len(set(primary["pose_ids"])) if primary else 0)
                if graph is not None and (primary is None or coverage_rank(graph)<coverage_rank(primary)):
                    primary=graph
            if primary is None or not reachable<=set(primary["pose_ids"]):
                from core.atx_side_baseline import recover_continuous_baseline
                recovery=recover_continuous_baseline(all_sets,tracks,
                    geometry["strokes"],by_id,pose_index,grid,passed,occupied,lo,hi,
                    product,conveyor,maximum,turn_search,stop,reachable,profile,corridor_mm)
                if recovery is not None and (primary is None or coverage_rank(recovery)<coverage_rank(primary)):
                    primary=recovery
            if primary is not None:
                # Record the actual envelope of the chosen route, plus a
                # small sampling allowance. AT4 still checks this envelope
                # and all dynamics; never use 500 mm as the final corridor.
                meta=primary["fixed_baseline"]
                meta["half_width_mm"]=min(500.,max(1.,float(math.ceil(meta["max_deviation_mm"]+1.))))
                primary["adaptive_baseline"]=meta["max_deviation_mm"]>corridor_mm+1e-7
                primary["requested_corridor_mm"]=corridor_mm
            if primary is not None:
                # Only remove transfers WITHIN this group. Reserve the outer
                # allowance up to the next unrelated occupied slot.
                end=primary["end_x_m"]
                next_busy=grid[:-1][occupied & (grid[:-1]>=end-1e-10)]
                reserve=min(float(grid[-1]),end+gap_m)
                if len(next_busy):reserve=min(reserve,float(next_busy[0]))
                primary["reserved_until_x_m"]=max(end,reserve)
                metrics=_baseline_metrics([primary],geometry["strokes"],by_id,product,conveyor)
                if admissible([primary],metrics):
                    partials,baseline=[primary],metrics
                    baseline_first_status=("FULL_WINDOW_SINGLE_RUN" if reachable<=set(primary["pose_ids"])
                                           else "PARTIAL_WINDOW_SINGLE_RUN")
            if baseline_first_status not in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN"):
                baseline_first_status="DISCONNECTED_FALLBACK"
            continuous=partials if baseline_first_status in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN") else connect(partials)
            if len(continuous)<len(partials):
                combined_metrics=_baseline_metrics(continuous,geometry["strokes"],by_id,product,conveyor)
                if admissible(continuous,combined_metrics):
                    partials,baseline=continuous,combined_metrics
            # A second proposal ignores the artificial one-grid gaps, but
            # may ONLY be published if the whole chain is actually connected.
            # It can recover anchors that could not fit the separated clock.
            if baseline_first_status not in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN") and (len(partials)!=1 or previous_ids!=reachable):
                for mode in ("compact_fast","compact"):
                    stop()
                    proposal,edges=schedule(mode,transfer_gap=0.)
                    ids={k for p in proposal for k in p["pose_ids"]}
                    # Never trade away any selected anchor or original guide edge.
                    if not proposal or not previous_ids<=ids or not used_edges<=edges:continue
                    attach_synthetic(proposal)
                    timed=retime_side_slots(proposal,float(grid[lo]),float(grid[hi]),conveyor,0.,maximum,
                        fixed_first=fixed_first,reservation_limit=float(grid[-1]))
                    if not timed:continue
                    joined=connect(timed)
                    if len(joined)!=1:continue
                    # Retain the outer group reservation; no fake zero-gap
                    # transfers with another independent source group.
                    start,end=joined[0]["start_x_m"],joined[0]["end_x_m"]
                    if np.any(occupied & ((grid[:-1]<end-1e-10) & (grid[1:]>start+1e-10))):continue
                    next_busy=grid[:-1][occupied & (grid[:-1]>=end-1e-10)]
                    reserve=min(float(grid[-1]),end+gap_m)
                    if len(next_busy):reserve=min(reserve,float(next_busy[0]))
                    joined[0]=dict(joined[0],reserved_until_x_m=max(end,reserve))
                    metrics=_baseline_metrics(joined,geometry["strokes"],by_id,product,conveyor)
                    if not admissible(joined,metrics):continue
                    if (not partials or len(ids)>len(previous_ids) or len(partials)>1
                            or joined[0]["speed_mm_s"]<partials[0]["speed_mm_s"]-1e-7):
                        partials,used_edges,baseline=joined,edges,metrics
                        previous_ids=ids
        # The explicit CAD optimiser is now continuous-only. A disconnected
        # trial remains visible for diagnosis, never becomes separate jobs.
        # A legacy fallback is acceptable ONLY if it really is one complete
        # full-window run with the original selected anchor coverage.
        continuous_only=connection_context is not None
        if continuous_only and len(partials)==1:
            part=partials[0]
            if (abs(part["start_x_m"]-grid[lo])<=1e-9 and abs(part["end_x_m"]-grid[hi])<=1e-9
                    and (reachable<=set(part["pose_ids"]) or baseline_first_status=="PARTIAL_WINDOW_SINGLE_RUN")):
                if not part.get("fixed_baseline"):
                    from core.atx_side_fixed_baseline import fit_fixed_baseline
                    points=part_points(part,geometry["strokes"],by_id)
                    fitted=fit_fixed_baseline(part,points,turn_search,profile,product,conveyor,
                        maximum,500.,stop) if points else None
                    if fitted is not None:
                        part=fitted;partials=[part]
                if part.get("fixed_baseline"):
                    baseline_first_status=("FULL_WINDOW_SINGLE_RUN" if reachable<=set(part["pose_ids"])
                                           else "PARTIAL_WINDOW_SINGLE_RUN")
                    part["baseline_first"]=True
                    baseline=_baseline_metrics(partials,geometry["strokes"],by_id,product,conveyor)
                    meta=part["fixed_baseline"]
                    meta["half_width_mm"]=min(500.,max(1.,float(math.ceil(meta["max_deviation_mm"]+1.))))
                    part["adaptive_baseline"]=meta["max_deviation_mm"]>corridor_mm+1e-7
                    baseline.update(world_x_m=meta["world_x_m"],max_deviation_mm=meta["max_deviation_mm"],
                                    fixed_baseline=True,max_tcp_shift_mm=meta["max_tcp_shift_mm"],
                                    compression=meta["compression"],
                                    effective_corridor_mm=meta["half_width_mm"],
                                    adaptive_baseline=bool(part.get("adaptive_baseline")))
                else:baseline_first_status="DISCONNECTED_FALLBACK"
        continuous_ready=(not continuous_only or baseline_first_status in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN"))
        # Store the exact common clock, including idle gaps. It is not a
        # fabricated inter-stroke robot transfer. Preserve the selected origin.
        cursor=float(grid[lo])
        for part in partials:
            start,end=part["start_x_m"],part["end_x_m"]
            part.update(start_time_s=(start-grid[lo])/conveyor,
                        end_time_s=(end-grid[lo])/conveyor,
                        spray_off_gap_before_s=max(0.,(start-cursor)/conveyor))
            cursor=end
        for part in partials if continuous_ready else []:
            occupied |= ((grid[:-1]<part["reserved_until_x_m"]-1e-10)
                         &(grid[1:]>part["start_x_m"]+1e-10))
        if not partials:
            failed.append(dict(group=gid,reason="No vertical stroke can be scheduled within the selected X window at approved speeds." + (" First stroke must start at the selected X." if fixed_first else "") + (" Search budget reached." if limited else ""),
                preview_route=dict(group=gid,start_x_m=float(grid[lo]),end_x_m=float(grid[hi]),total=len(source),
                    poses=[],covered_pose_ids=[],source_poses=source,reachable_in_window_count=len(reachable),
                    uncovered_reachable_pose_ids=sorted(reachable),preview_only=True)))
            continue
        selected=[by_id[k] for part in partials for k in part["pose_ids"]]
        chosen={p["pose_id"] for p in selected}
        reachable={poses[idx]["pose_id"] for i in range(lo,hi+1) for idx in passed.get(i,())
                   if poses[idx]["group_id"]==gid}
        dense_count=sum(len(side_part_points(p,geometry["strokes"],by_id)[0]) for p in partials)
        ready.append(dict(group=gid,start_x_m=float(grid[lo]),end_x_m=float(grid[hi]),
            explicit_window=fixed_first,
            reachable_in_window_count=len(reachable),
            uncovered_reachable_pose_ids=sorted(reachable-chosen),dense_waypoint_count=dense_count,
            available_time_s=available_s, requested_guide_length_mm=target_length,
            spray_off_time_s=max(0.,available_s-sum(p["painting_time_s"] for p in partials)),
            continuous_connection_count=sum(p.get("connected_stroke_count",1)-1 for p in partials),
            baseline_first_status=baseline_first_status,continuous_only=continuous_only,
            side_baseline=dict(baseline,corridor_mm=(baseline.get("effective_corridor_mm",corridor_mm) if baseline.get("fixed_baseline") else
                min(500.,max(corridor_mm,baseline["span_mm"]/2.+1.))),target_corridor_mm=corridor_mm,
                max_vertical_angle_deg=MAX_VERTICAL_ANGLE_DEG,search_limited=limited,
                original_span_mm=original_baseline["span_mm"] if original_baseline else None),
            poses=selected,source_poses=source,total=len(source),covered_pose_ids=sorted(chosen),
            surface_methods={str(p):"side_surface" for p in patches},side_partials=partials,
            cross_face_search=cross_stats,
            # Original guide edge identity is no longer a coverage contract
            # when the selected path has been rebuilt across faces.
            uncovered_guide_edges=(0 if any("connected_points" in p for p in partials)
                                   else max(0,total_edges-sum(si>=0 for si,_ in used_edges))),
            uncovered_pose_ids=[p["pose_id"] for p in source if p["pose_id"] not in chosen],
            uncovered_surface_ids=sorted(set(patches)-{p["surface_id"] for p in selected}),
            surface_pose_coverage=[dict(surface_id=p,retained=sum(a["surface_id"]==p and a["pose_id"] in chosen for a in source),
                total=sum(a["surface_id"]==p for a in source)) for p in patches]))
        if not continuous_ready:
            preview=ready.pop()
            preview.update(preview_only=True,baseline_first_status="CONTINUOUS_ROUTE_UNRESOLVED")
            failed.append(dict(group=gid,
                reason="No continuous CAD-checked spray-on route fits this conveyor window after coverage-first baseline search. Original targets remain available for reanalysis. Check selected CAD surfaces and change X area if necessary; unsafe trial strokes remain preview-only.",
                preview_route=preview))
    return ready,failed


def compensated_record_strokes(records, product, actor, factor, conveyor, *, virtual=False):
    """Display-only side TCP points in the current CAD viewport coordinates."""
    from itertools import groupby
    from core.confirmed_world_x import FIELD
    product=np.asarray(product,float);actor=np.asarray(actor,float)
    result=[]
    for _,group in groupby(records,key=lambda r:r.get("stroke_id")):
        rows=list(group)
        if not rows or not all(r.get("_atx_side_source_group") is not None for r in rows):
            continue
        if len(rows)<2:continue
        points=np.asarray([r["nozzle_point_product"] for r in rows],float)*factor
        arc=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
        duration=float(rows[0]["_atx_painting_time_s"])
        if arc<=0 or duration<=0:continue
        start=float(rows[0][FIELD])
        world=compensated_guide_points(points,product,start,conveyor,arc/duration)
        # Virtual alignment is a rigid X translation of the original CAD
        # strip, not the timed moving TCP trajectory.
        shown=(virtual_aligned_points(points@product[:3,:3].T+1000.*product[:3,3],
                    rows[0]["_atx_side_baseline_world_x_m"]) if virtual and not rows[0].get("_atx_side_fixed_baseline") else world)
        # World mm -> product-local units -> viewer actor coordinates.
        local=(shown-1000.*product[:3,3])@product[:3,:3]/factor
        display=local@actor[:3,:3].T+actor[:3,3]
        result.append(dict(points=display,world_points_mm=world,display_world_points_mm=shown,
                           source_group=rows[0]["_atx_side_source_group"]))
    return result

def virtual_aligned_points(world_points_mm, baseline_x_m):
    """Translate one strip as a whole in X for planning-only alignment."""
    points=np.asarray(world_points_mm,float).copy()
    if len(points):
        points[:,0]+=1000.*float(baseline_x_m)-(points[:,0].min()+points[:,0].max())/2.
    return points


def unscheduled_anchors(route):
    """Keep only reachable but unscheduled anchors, with original pose metadata."""
    ids=set(route.get("uncovered_reachable_pose_ids",[]))
    return [p for p in route.get("source_poses",[]) if p["pose_id"] in ids]


def recorded_unscheduled_points(records, actor, factor):
    """Deduplicated, original product-local preview points; no execution rows."""
    from core.confirmed_world_x import BATCH
    seen=set();points=[]
    actor=np.asarray(actor,float)
    for row in records:
        for p in row.get("_atx_side_unscheduled_anchors",[]):
            key=(row.get(BATCH),row.get("_atx_side_source_group"),p["pose_id"])
            if key in seen:continue
            seen.add(key)
            points.append(np.asarray(p["nozzle_mm"],float)/factor@actor[:3,:3].T+actor[:3,3])
    return np.asarray(points,float).reshape(-1,3)
