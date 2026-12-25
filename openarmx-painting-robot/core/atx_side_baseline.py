"""Baseline-first continuous side painting, with immutable CAD target provenance.

Search the order and direction of maximal vertical guides *before* scheduling
any individual strokes. Evaluate candidate arrivals on one conveyor clock,
then construct CAD-checked connectors and rank the actual compensated route.
ATX samples are reachability hints; AT2 and AT4 remain authoritative.
"""
import math
import numpy as np

from core.atx_side_continuous import (
    part_points, check_points, rounded_connector, join_pair, _arc, verify_chain,
)
from core.atx_side_surface import vertical_slice_ok, vertical_segment_prefix


def _brackets(ids, grid, passed, lo, hi, *, single=False):
    indices=set(ids)
    mask=np.asarray([indices<=passed.get(i,set()) for i in range(lo,hi+1)],bool)
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [(float(grid[lo+a]),float(grid[lo+b-1])) for a,b in zip(edges[::2],edges[1::2]) if b-a>=(1 if single else 2)]


def stationary_reach_brackets(ids,pose_index,grid,passed,lo,hi):
    # When the scan covers only the selected interval, there is no independent
    # evidence about shifted poses outside that interval. Preserve the legacy
    # geometric ranking. Full workspace scans provide the extra reach hints.
    if lo==0 and hi==len(grid)-1:return {}
    return {k:_brackets([pose_index[k]],grid,passed,0,len(grid)-1,single=True) for k in ids}


def full_vertical_parts(tracks, poses, grid, passed, lo, hi, rotation, stop):
    """Maximal adjacent vertical runs, not constrained by old transfer slots."""
    parts=[]
    available=set().union(*(passed.get(i,set()) for i in range(lo,hi+1)))
    for si,items,xyz,arc in tracks:
        stop()
        if si<0:continue
        prefix=vertical_segment_prefix(xyz@rotation.T)
        a=0
        while a<len(items)-1:
            stop()
            idx,p=items[a]
            if idx not in available:
                a+=1;continue
            b=a
            j0=p["standard_point_index"]
            for k in range(a+1,len(items)):
                idx2,p2=items[k]
                if idx2 not in available or not vertical_slice_ok(prefix,j0,p2["standard_point_index"]):break
                b=k
            if b==a:
                a+=1;continue
            parts.append(dict(standard_stroke_index=si,reverse=False,
                pose_ids=[p["pose_id"] for _,p in items[a:b+1]]))
            a=b
    return parts


def _orders(points, product, distance, stop, width=10):
    """Bounded beam on anticipated arrival projection, plus sorted baselines.

    The product moves in +World X. Guides with greater local X generally
    arrive first. Estimated arc-length time gives a candidate common vertical
    line; exact curve length and arrival times are recomputed after CAD checks.
    """
    n=len(points)
    world=[np.asarray([p["nozzle_mm"] for p in row])@product[:3,:3].T for row in points]
    arcs=[_arc(row) for row in points]
    lengths=[float(arc[-1]) for arc in arcs]
    center=np.asarray([np.mean(row[:,0]) for row in world])
    total=sum(lengths)+max(0.,float(np.ptp(center)))
    if total<=0:return []
    # Preferred order is conveyor arrival (not CAD guide index).
    by_x=tuple(sorted(range(n),key=lambda i:(-center[i],i)))
    out=[];seen=set()
    def add(path):
        path=tuple(path)
        if path not in seen:seen.add(path);out.append(path)
    for order in (by_x,tuple(reversed(by_x)),tuple(range(n)),tuple(reversed(range(n)))):
        for ascending in (True,False):
            add(tuple((i,bool((world[i][-1,2]>world[i][0,2])!=(ascending if j%2==0 else not ascending)))
                      for j,i in enumerate(order)))
    # Joint order/direction search; prefer a small actual X envelope, then
    # short endpoint transitions. Two starting directions are considered.
    for ascending in (True,False):
        beam=[(0.,0.,(),0.,0.,float("inf"),-float("inf"),None)]
        for j in range(n):
            stop()
            children=[]
            for _,_,path,elapsed,bridge_sum,low,high,last in beam:
                used={i for i,_ in path}
                for i,row in enumerate(world):
                    if i in used:continue
                    rev=bool((row[-1,2]>row[0,2])!=(ascending if j%2==0 else not ascending))
                    arr=row[::-1] if rev else row
                    gap=0. if last is None else float(np.linalg.norm(arr[0]-last))
                    now=elapsed+gap
                    arc=arcs[i]
                    if rev:arc=arc[-1]-arc[::-1]
                    projection=arr[:,0]+distance*(now+arc)/total
                    mn=min(low,float(projection.min()));mx=max(high,float(projection.max()))
                    path2=path+((i,rev),)
                    children.append((mx-mn,bridge_sum+gap,path2,now+lengths[i],
                                     bridge_sum+gap,mn,mx,arr[-1]))
            beam=sorted(children,key=lambda p:(p[0],p[1],p[2]))[:width]
        for p in beam:add(p[2])
    # Some vertically offset or uneven adjoining faces require the same
    # direction twice to make a smooth turn. Explore both directions instead
    # of imposing alternation as a hard rejection.
    beam=[(0.,0.,(),0.,0.,float("inf"),-float("inf"),None)]
    for j in range(n):
        stop();children=[]
        for _,_,path,elapsed,bridge_sum,low,high,last in beam:
            used={i for i,_ in path}
            for i,row in enumerate(world):
                if i in used:continue
                for rev in (False,True):
                    arr=row[::-1] if rev else row
                    gap=0. if last is None else float(np.linalg.norm(arr[0]-last))
                    now=elapsed+gap;arc=arcs[i]
                    if rev:arc=arc[-1]-arc[::-1]
                    projection=arr[:,0]+distance*(now+arc)/total
                    mn=min(low,float(projection.min()));mx=max(high,float(projection.max()))
                    children.append((mx-mn,bridge_sum+gap,path+((i,rev),),now+lengths[i],
                                     bridge_sum+gap,mn,mx,arr[-1]))
        beam=sorted(children,key=lambda p:(p[0],p[1],p[2]))[:width]
    for p in beam:add(p[2])
    return out


def endpoint_turn(left,right,spacing):
    """Propose a tangent-matched turn *before* applying the conveyor clock.

    Intermediate points are not original paint targets. Their real CAD
    witnesses are established only after projection; endpoints stay intact.
    """
    from scipy.spatial.transform import Rotation, Slerp
    a,b=left[-1],right[0]
    if len(left)<2 or len(right)<2:return []
    p,q=np.asarray(a["nozzle_mm"]),np.asarray(b["nozzle_mm"])
    chord=float(np.linalg.norm(q-p))
    if chord<1e-8:return []
    va=p-np.asarray(left[-2]["nozzle_mm"])
    vb=np.asarray(right[1]["nozzle_mm"])-q
    na,nb=np.linalg.norm(va),np.linalg.norm(vb)
    if min(na,nb)<1e-8:return []
    # Small, tangent-matched turnaround, not a long sideways detour.
    radius=min(chord*.33, max(2.,min(na,nb,spacing*2.)))
    c=p+va/na*radius;d=q-vb/nb*radius
    rot=Rotation.from_quat([a["quat_xyzw"],b["quat_xyzw"]])
    n=max(8,int(np.ceil(2*(chord+2*radius)/min(5.,spacing))),
          int(np.ceil(np.degrees((rot[0].inv()*rot[1]).magnitude())/5.)))
    if n>4000:return None
    t=np.linspace(0.,1.,n+1)[1:-1];u=1-t
    xyz=u[:,None]**3*p+3*(u*u*t)[:,None]*c+3*(u*t*t)[:,None]*d+t[:,None]**3*q
    return [dict(nozzle_mm=x.tolist(),quat_xyzw=r.tolist(),connector_only=True,
                 atx_pose_ids=[]) for x,r in zip(xyz,Slerp([0.,1.],rot)(t).as_quat())]


def endpoint_candidates(points,parts,orders,product,distance,start,end,duration,
                        brackets,stationary_checked,search,stop):
    """Pair upper/lower endpoints, then fit the *complete* moving curve.

    Never require an unprojected connector to hit CAD or inherit an old
    stroke slot. Each actual projected point and chord is verified later.
    """
    ranked=[]
    for order in orders:
        stop()
        for rounded in (True,False):
            chain=[]
            for i,rev in order:
                row=points[i][::-1] if rev else points[i]
                if not chain:chain=list(row);continue
                bridge=endpoint_turn(chain,row,search.spacing) if rounded else []
                if bridge is None:break
                chain,_=join_pair(chain,row,bridge)
                if chain is None or len(chain)>30000:break
            else:
                arc=_arc(chain)
                if arc[-1]<=1e-8 or np.any(np.diff(arc)<=1e-8):continue
                ids=[k for p in chain for k in p.get("atx_pose_ids",[])]
                world=np.asarray([p["nozzle_mm"] for p in chain])@product[:3,:3].T
                predicted=world[:,0]+distance*arc/arc[-1]
                # Rank rounded endpoints before direct links at equal cost.
                rank=(float(np.ptp(predicted)),not rounded,float(arc[-1]))
                ranked.append((rank,dict(pose_ids=ids,connected_points=chain,
                    standard_stroke_index=-1,reverse=False,start_x_m=start,end_x_m=end,
                    checked_bracket_x_m=[start,end],length_mm=float(arc[-1]),
                    speed_mm_s=float(arc[-1])/duration,window_s=duration,
                    painting_time_s=duration,reserved_until_x_m=end,
                    stationary_start_checked=stationary_checked,connected_stroke_count=len(parts),
                    baseline_first=True,endpoint_first=True,source_anchor_brackets=brackets)))
    return sorted(ranked,key=lambda x:x[0])[:12]


def baseline_first_route(part_sets,guides,by_id,pose_index,grid,passed,occupied,
                         lo,hi,product,conveyor,maximum,search,stop,required_ids,
                         required_points=(), *, fixed_context=None, compression_values=None):
    """Return a single full-window run, or None without losing any source data.

    The source geometry is immutable. A CAD connector is sampled in the
    product frame; the exact moving projection of every point is evaluated
    using the selected conveyor clock (including all connector arc lengths).
    No independent stroke slot or artificial transfer time enters the search.
    """
    grid=np.asarray(grid,float)
    start,end=float(grid[lo]),float(grid[hi])
    if hi<=lo or np.any(occupied[lo:hi]):return None
    duration=(end-start)/conveyor
    distance=1000.*(end-start)
    best=None;tested=set();fixed_candidates=[];endpoint_proposals=[]
    def point_key(p):
        # Compare the immutable guide coordinates, orientation and face.
        return (tuple(np.round(p["nozzle_mm"],6)),tuple(np.round(p["surface_mm"],6)),
                tuple(np.round(p["quat_xyzw"],6)),p["face"],p["surface_id"])
    required={point_key(p) for p in required_points}
    for parts in part_sets:
        stop()
        if not parts or len(parts)>32:continue
        ids={k for p in parts for k in p["pose_ids"]}
        if not required_ids<=ids:continue
        # A moving route can reach an anchor after the selected start.
        # Stationary AT2 must independently solve ALL poses before export;
        # distinguish an unchecked stationary start from moving arrival data.
        stationary_checked={pose_index[k] for k in ids}<=passed.get(lo,set())
        points=[part_points(p,guides,by_id) for p in parts]
        if any(not p for p in points):continue
        if not required<={point_key(p) for row in points for p in row}:continue
        if sum(len(p) for p in points)>30000:continue
        signature=tuple(tuple(p["pose_ids"]) for p in parts)
        if signature in tested:continue
        tested.add(signature)
        from core.atx_anchor_recovery import exact_anchor
        def valid_source(row):
            if len(row)>1:return check_points(row,search,stop)
            p=row[0]
            return bool(p.get("atx_pose_ids")) and all(
                exact_anchor(dict(p,pose_id=k),search) is not None for k in p["atx_pose_ids"])
        if not all(valid_source(p) for p in points):continue
        brackets={k:_brackets([pose_index[k]],grid,passed,lo,hi,single=True) for k in ids}
        if any(not b for b in brackets.values()):continue
        turns={}
        orders=_orders(points,product,distance,stop)
        if fixed_context is not None:
            endpoint_proposals.extend(endpoint_candidates(points,parts,orders,product,distance,
                start,end,duration,brackets,stationary_checked,search,stop))
        for order in orders if all(len(row)>1 for row in points) else []:
            stop()
            chain=[];spans=[]
            for pos,(i,reverse) in enumerate(order):
                row=points[i][::-1] if reverse else points[i]
                if pos:
                    j,prev_reverse=order[pos-1]
                    key=(j,prev_reverse,i,reverse)
                    if key not in turns:
                        previous=points[j][::-1] if prev_reverse else points[j]
                        turns[key]=rounded_connector(previous,row,search,stop)
                    bridge=turns[key]
                    if bridge is None:break
                    chain,offset=join_pair(chain,row,bridge)
                    if chain is None or len(chain)>30000:break
                else:
                    chain=list(row);offset=0
                spans.append((i,offset,len(chain)-1))
            else:
                arc=_arc(chain);length=float(arc[-1]);speed=length/duration
                if length<=1e-8 or speed>maximum+1e-7 or np.any(np.diff(arc)<=1e-8):continue
                actual=start+conveyor*arc/speed
                checked=[]
                valid=True
                for i,point in enumerate(chain):
                    for k in point.get("atx_pose_ids",[]):
                        bracket=next((br for br in brackets[k] if br[0]-1e-9<=actual[i]<=br[1]+1e-9),None)
                        if bracket is None:valid=False;break
                        checked.append(dict(index=i,pose_id=k,bracket_x_m=list(bracket)))
                    if not valid:break
                if valid:
                    anchors=[k for p in chain for k in p.get("atx_pose_ids",[])]
                    if set(anchors)!=ids:continue
                    # Actual moving TCP envelope, NOT a virtual translation of
                    # each guide independent of its scheduled arrival time.
                    projection=np.asarray([p["nozzle_mm"] for p in chain])@product[0,:3]+actual*1000.
                    span=float(np.ptp(projection))
                    if span>1000.+1e-6:continue
                    quality=(-len(ids),round(span,7),length)
                    if fixed_context is None and best is not None and quality>=best[0]:continue
                    candidate=dict(pose_ids=anchors,connected_points=chain,standard_stroke_index=-1,
                        reverse=False,start_x_m=start,end_x_m=end,checked_bracket_x_m=[start,end],
                        length_mm=length,speed_mm_s=speed,window_s=duration,painting_time_s=duration,
                        reserved_until_x_m=end,continuous_anchor_windows=checked,
                        stationary_start_checked=stationary_checked,
                        connected_stroke_count=len(parts),baseline_first=True)
                    verify_chain(candidate,chain,conveyor)
                    if fixed_context is not None:
                        fixed_candidates.append((quality,candidate))
                    else:
                        best=(quality,candidate)
    if fixed_context is not None:
        from core.atx_side_fixed_baseline import fit_fixed_baseline,baseline_risk
        profile,corridor=fixed_context
        # CAD coverage checks are more expensive than the geometric search.
        # Try a bounded set of best unprojected routes, including other orders.
        ranked=sorted(fixed_candidates,key=lambda p:p[0])[:12]
        for _,candidate in ranked:
            stop()
            candidate["stationary_reach_brackets"]=stationary_reach_brackets(candidate["pose_ids"],pose_index,grid,passed,lo,hi)
            fitted=fit_fixed_baseline(candidate,candidate["connected_points"],search,profile,
                product,conveyor,maximum,corridor,stop,compression_values=compression_values)
            if fitted is None:continue
            meta=fitted["fixed_baseline"]
            quality=(-len(set(fitted["pose_ids"])),baseline_risk(fitted),round(meta["max_deviation_mm"],7),
                     meta["max_tcp_shift_mm"],fitted["length_mm"])
            if best is None or quality<best[0]:best=(quality,fitted)
            if baseline_risk(fitted)==(0,0,0.) and meta["max_deviation_mm"]<1e-6 and quality[0]==ranked[0][0][0]:break
        # Existing exact-arrival routes remain preferred if equally vertical.
        # The additional endpoint-first candidates do not inherit the old
        # stationary brackets for a newly shifted pose.
        if best is None or best[0][1]!=(0,0,0.) or best[0][2]>1e-6:
            for _,candidate in sorted(endpoint_proposals,key=lambda p:p[0])[:12]:
                stop()
                candidate["stationary_reach_brackets"]=stationary_reach_brackets(candidate["pose_ids"],pose_index,grid,passed,lo,hi)
                fitted=fit_fixed_baseline(candidate,candidate["connected_points"],search,profile,
                    product,conveyor,maximum,corridor,stop,compression_values=compression_values)
                if fitted is None:continue
                meta=fitted["fixed_baseline"]
                quality=(-len(set(fitted["pose_ids"])),baseline_risk(fitted),round(meta["max_deviation_mm"],7),
                         meta["max_tcp_shift_mm"],fitted["length_mm"])
                if best is None or quality<best[0]:best=(quality,fitted)
                if baseline_risk(fitted)==(0,0,0.) and meta["max_deviation_mm"]<1e-6:break
    return best[1] if best else None


def audit_baseline_trace(source, xyz_mm, axes, source_mm_factor):
    """Protect the exact source path and arc-length clock after stationary IK.

    Axial roll is free, but nozzle position and spray direction must remain
    the original ones. The selected path must use the same relative arrival
    clock; AT4 still validates every dynamic and collision sample.
    """
    if not source or not any(r.get("_atx_side_baseline_first") for r in source):return
    if not all(r.get("_atx_side_baseline_first") is True for r in source):
        raise ValueError("Mixed baseline-first provenance; reapply optimized side route")
    from scipy.spatial.transform import Rotation
    expected=np.asarray([r["nozzle_point_product"] for r in source],float)*source_mm_factor
    expected_axes=Rotation.from_quat([r["quaternion_product_xyzw"] for r in source]).as_matrix()[:,:,2]
    xyz=np.asarray(xyz_mm,float);axes=np.asarray(axes,float)
    if xyz.shape!=expected.shape or axes.shape!=expected_axes.shape or not np.isfinite(xyz).all() or not np.isfinite(axes).all():
        raise ValueError("Incomplete baseline-first selected poses")
    if np.max(np.linalg.norm(xyz-expected,axis=1))>.01 or np.max(np.linalg.norm(axes-expected_axes,axis=1))>1e-4:
        raise ValueError("AT2 changed the baseline-first TCP or spray axis; original anchor geometry required")
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    original=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(expected,axis=0),axis=1))]
    if min(arc[-1],original[-1])<=0 or abs(arc[-1]-original[-1])>max(1e-5,original[-1]*1e-6):
        raise ValueError("AT2 changed the baseline-first arc length; regenerate the route instead of changing its clock")
    window=float(source[0]["_atx_window_s"])
    if np.max(np.abs(arc/arc[-1]-original/original[-1]))*window>1e-5:
        raise ValueError("AT2 changed baseline-first waypoint arrival times; regenerate the route")


def recover_continuous_baseline(part_sets, tracks, guides, by_id, pose_index,
                                grid, passed, occupied, lo, hi, product, conveyor,
                                maximum, search, stop, reachable, profile, corridor):
    """Opt-in recovery proposal: preserve the clock and CAD, relax only X width.

    Prefer a single route covering all reachable anchors; otherwise try every
    original vertical guide and adjacent vertical fragment. No unchecked bridge,
    artificial dwell, transfer, or new ATX feasibility claim is introduced.
    """
    if not reachable or hi<=lo or np.any(occupied[lo:hi]):return None
    grid=np.asarray(grid,float)
    original_x=np.array([np.dot(by_id[k]["nozzle_mm"],product[0,:3]) for k in reachable])
    # This bound includes the entire conveyor travel plus original X extent.
    # The final admitted corridor is narrowed to the measured actual envelope.
    broad=min(500.,max(corridor,float(np.ptp(original_x))/2+
                        500.*(grid[hi]-grid[lo])+2.*search.spacing))
    if broad<=corridor+1e-7:return None
    def solve(pool,ids):
        return baseline_first_route(pool,guides,by_id,pose_index,grid,passed,occupied,
            lo,hi,product,conveyor,maximum,search,stop,ids,
            fixed_context=(profile,broad),compression_values=(0.,))
    # Start with the existing whole group candidates, no shifted CAD targets.
    best=solve(part_sets,reachable)
    if best is None:
        runs=[];seen=set()
        def add(part):
            ids=tuple(sorted(set(part["pose_ids"])))
            if len(ids)>=2 and ids not in seen and set(ids)<=reachable:
                seen.add(ids);runs.append((part,set(ids)))
        for parts in part_sets:
            for p in parts:add(p)
        # The strict optimiser previously tried only a few longest runs.
        # Include every adjacent original vertical pair, even when the full
        # guide contains an invalid segment. No singleton is a painting job.
        for si,items,xyz,_ in tracks:
            stop()
            if si<0:continue
            prefix=vertical_segment_prefix(xyz@product[:3,:3].T)
            for (_,a),(_,b) in zip(items,items[1:]):
                if {a["pose_id"],b["pose_id"]}<=reachable and vertical_slice_ok(
                        prefix,a["standard_point_index"],b["standard_point_index"]):
                    add(dict(standard_stroke_index=si,reverse=False,
                             pose_ids=[a["pose_id"],b["pose_id"]]))
        # Rank by coverage, then test both directions using the full window.
        # Try combinations of adjacent long runs first, then exhaust singles
        # until a safe candidate exists. The source catalogue stays intact.
        ordered=sorted(runs,key=lambda r:(-len(r[1]),tuple(sorted(r[1]))))
        main=[(p,ids) for p,ids in ordered if len(ids)>2]
        main=sorted(main,key=lambda r:-np.mean([np.dot(by_id[k]["nozzle_mm"],product[0,:3]) for k in r[1]]))
        combinations=[]
        for count in (3,2):
            for a in range(len(main)-count+1):
                block=main[a:a+count];ids=set().union(*(x[1] for x in block))
                if len(ids)==sum(len(x[1]) for x in block):
                    combinations.append(([x[0] for x in block],ids))
        trials=sorted(combinations,key=lambda r:-len(r[1]))[:8]
        trials.extend(([p],ids) for p,ids in ordered)
        quality=None
        for pool,ids in trials:
            stop()
            if best is not None and len(ids)<len(set(best["pose_ids"])):continue
            candidate=solve([pool],ids)
            if candidate is None:continue
            score=(-len(set(candidate["pose_ids"])),candidate["fixed_baseline"]["max_deviation_mm"],
                   candidate["length_mm"])
            if quality is None or score<quality:best,quality=candidate,score
    if best is None:return None
    # The verified unshifted geometry is a usable recovery. Try compression
    # ONLY for this chosen route, not hundreds of expensive candidate fits.
    from core.atx_side_fixed_baseline import fit_fixed_baseline,baseline_risk
    seed=dict(best)
    if seed.get("endpoint_first"):
        seed["source_anchor_brackets"]={k:_brackets([pose_index[k]],grid,passed,lo,hi,single=True)
                                        for k in best["pose_ids"]}
    refined=fit_fixed_baseline(seed,best["fixed_baseline_source_points"],search,profile,
        product,conveyor,maximum,broad,stop,compression_values=(.5,.4,.3,.2,.1,0.))
    if refined is not None and (baseline_risk(refined),refined["fixed_baseline"]["max_deviation_mm"])<(baseline_risk(best),best["fixed_baseline"]["max_deviation_mm"]):
        best=refined
    meta=best["fixed_baseline"]
    effective=min(500.,max(corridor,float(math.ceil(meta["max_deviation_mm"]+1.))))
    meta["half_width_mm"]=effective
    best["adaptive_baseline"]=effective>corridor+1e-7
    best["requested_corridor_mm"]=float(corridor)
    return best


def coverage_graph_route(tracks, guides, by_id, pose_index, grid, passed, occupied,
                         lo, hi, product, conveyor, maximum, search, stop, reachable,
                         profile, corridor, incumbent=0):
    """Coverage-first, bounded endpoint graph on individually checked guide fragments.

    Every reachable anchor is a candidate, regardless of the original guide's
    local slope. A failed guide or edge does not invalidate other graph nodes.
    The graph is a search heuristic, not a collision or coating certificate.
    Final admission uses the same full-window fixed-baseline audit as before.
    """
    from core.atx_anchor_recovery import exact_anchor
    from core.atx_side_fixed_baseline import fit_fixed_baseline,baseline_risk
    if hi<=lo or not reachable or np.any(occupied[lo:hi]):return None
    start,end=float(grid[lo]),float(grid[hi])
    duration=(end-start)/conveyor
    budget=duration*maximum
    travel=1000.*(end-start)
    nodes=[];seen=set()
    def add(si,ids):
        stop()
        key=tuple(ids)
        if key in seen:return False
        seen.add(key)
        row=part_points(dict(standard_stroke_index=si,pose_ids=ids,reverse=False),guides,by_id)
        if not row:return False
        if len(row)==1:
            if exact_anchor(dict(row[0],pose_id=ids[0]),search) is None:return False
        elif not check_points(row,search,stop):return False
        length=float(_arc(row)[-1])
        if length>budget+1e-7:return False
        nodes.append((row,frozenset(ids),length))
        return True
    # Split at unreachable anchors and at invalid original guide segments.
    # Do not discard a whole guide because one of its CAD chords failed.
    def fragments(si,ids):
        if not ids or add(si,ids):return
        if len(ids)>1:
            mid=len(ids)//2
            fragments(si,ids[:mid]);fragments(si,ids[mid:])
    for si,items,_,_ in tracks:
        if si<0:continue
        ids=[]
        for _,p in items:
            if p["pose_id"] in reachable:ids.append(p["pose_id"])
            else:fragments(si,ids);ids=[]
        fragments(si,ids)
    covered=set().union(*(n[1] for n in nodes))
    for k in sorted(reachable-covered):
        si=by_id[k].get("standard_stroke_index",-1)
        if si>=0:add(si,[k])
    if len(nodes)<2:return None
    brackets={k:_brackets([pose_index[k]],grid,passed,lo,hi,single=True) for k in covered|set().union(*(n[1] for n in nodes))}
    # Each node has two possible travel directions; rank edges by actual
    # coverage and distance, with conveyor-direction preference as a tie-break.
    orientations=[(i,rev) for i,(row,_,_) in enumerate(nodes)
                  for rev in ((False,True) if len(row)>1 else (False,))]
    rows={o:(nodes[o[0]][0][::-1] if o[1] else nodes[o[0]][0]) for o in orientations}
    endpoints={o:np.asarray([rows[o][0]["nozzle_mm"],rows[o][-1]["nozzle_mm"]]) for o in orientations}
    world={o:p@product[:3,:3].T for o,p in endpoints.items()}
    edge_cache={}
    max_edges=max(96,min(240,8*len(nodes)))
    def edge(a,b):
        key=(a,b)
        if key not in edge_cache:
            if len(edge_cache)>=max_edges:return None
            left,right=rows[a],rows[b]
            # Prefer tangent-matched turns. CAD-checked direct/geodesic
            # alternatives can still be submitted for AT2 dynamic validation.
            bridge=rounded_connector(left,right,search,stop) if min(len(left),len(right))>1 else None
            if bridge is None:bridge=search.connect(left[-1],right[0])
            # Surface topology is not a mandatory boundary for side painting.
            # Only explicitly flagged, collision/clearance-checked connector
            # rows may cross open air or an unselected face, spray still on.
            if bridge is None and hasattr(search,"gap_bridge"):
                bridge=search.gap_bridge(left,right)
            edge_cache[key]=bridge
        return edge_cache[key]
    # State = oriented graph path, original IDs, checked points, length.
    beam=[((o,),nodes[o[0]][1],rows[o],nodes[o[0]][2]) for o in orientations]
    def score(s):
        path,ids,chain,length=s
        p=np.asarray([v["nozzle_mm"] for v in chain])@product[0,:3]
        arc=_arc(chain)
        span=float(np.ptp(p+travel*arc/arc[-1])) if arc[-1]>1e-8 else float("inf")
        return (-len(ids),span,length,path)
    # Retain diverse endpoints, not just variants of one longest guide.
    finalists=[]
    for depth in range(len(nodes)):
        stop()
        candidates=sorted(beam,key=score)
        finalists.extend(s for s in candidates[:4] if len(s[1])>incumbent and s[3]>1e-8)
        if not candidates or len(candidates[0][1])==len(reachable):break
        children=[]
        # All nodes can seed the first expansion. Subsequent layers retain
        # endpoint diversity under a bounded, deterministic search budget.
        for path,ids,chain,length in candidates:
            stop()
            last=path[-1]
            options=[]
            for o in orientations:
                _,target,run_length=nodes[o[0]]
                if ids&target:continue
                gap=float(np.linalg.norm(endpoints[last][1]-endpoints[o][0]))
                if length+gap+run_length>budget+1e-7:continue
                backwards=max(0.,float(world[o][0,0]-world[last][1,0]))
                options.append((gap+backwards*.5,-len(target),o))
            accepted=0
            for _,__,o in sorted(options):
                bridge=edge(last,o)
                if bridge is None:continue
                joined,_=join_pair(chain,rows[o],bridge)
                if joined is None or len(joined)>30000:continue
                arc=_arc(joined)
                if np.any(np.diff(arc)<=1e-8) or arc[-1]>budget+1e-7:continue
                children.append((path+(o,),ids|nodes[o[0]][1],joined,float(arc[-1])))
                accepted+=1
                if accepted>=4:break
        if not children:break
        beam=[];keys=set();ends={}
        for s in sorted(children,key=score):
            key=(s[1],s[0][-1])
            if key in keys or ends.get(s[0][-1],0)>=2:continue
            keys.add(key);ends[s[0][-1]]=ends.get(s[0][-1],0)+1;beam.append(s)
            if len(beam)>=16:break
    # Check complete moving arrivals and every CAD witness. Try different
    # orders and coverage levels; never publish an unvalidated graph chain.
    best=None;tried=set()
    ranked=sorted(finalists,key=score)
    attempts=0
    for path,ids,chain,length in ranked:
        stop()
        if best is not None and len(ids)<len(set(best["pose_ids"])):break
        if path in tried:continue
        tried.add(path)
        arr=[k for p in chain for k in p.get("atx_pose_ids",[])]
        if set(arr)!=ids or any(not brackets[k] for k in ids):continue
        part=dict(pose_ids=arr,connected_points=chain,standard_stroke_index=-1,
            reverse=False,start_x_m=start,end_x_m=end,checked_bracket_x_m=[start,end],
            length_mm=length,speed_mm_s=length/duration,window_s=duration,
            painting_time_s=duration,reserved_until_x_m=end,
            stationary_start_checked={pose_index[k] for k in ids}<=passed.get(lo,set()),
            connected_stroke_count=len({by_id[k].get("standard_stroke_index") for k in ids}),
            baseline_first=True,endpoint_first=True,source_anchor_brackets={k:brackets[k] for k in ids},
            stationary_reach_brackets=stationary_reach_brackets(ids,pose_index,grid,passed,lo,hi))
        fitted=fit_fixed_baseline(part,chain,search,profile,product,conveyor,maximum,500.,stop,
                                 compression_values=(0.,))
        attempts+=1
        if fitted is not None:
            rank=lambda p:(-len(set(p["pose_ids"])),baseline_risk(p),p["fixed_baseline"]["max_deviation_mm"],p["length_mm"])
            if best is None or rank(fitted)<rank(best):best=fitted
        if attempts>=24:break
    if best is None:return None
    seed=dict(best,source_anchor_brackets={k:brackets[k] for k in best["pose_ids"]})
    refined=fit_fixed_baseline(seed,best["fixed_baseline_source_points"],search,profile,
        product,conveyor,maximum,500.,stop,compression_values=(1.,.8,.6,.4,.2,0.))
    if refined is not None and rank(refined)<rank(best):
        best=refined
    best["coverage_graph"]=True
    return best
