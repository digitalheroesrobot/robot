"""Independent moving IK workspace mapping and global schedule selection.

Only exact tested placements are selectable. A failed or untested X is not
proof of infeasibility, and compatibility is an estimated TCP transfer gap,
never a certified robot trajectory. No access to ROS or controller commands.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import heapq
import math
import os
import time

import numpy as np


@dataclass
class Placement:
    candidate_id: int
    stroke: object
    start: float
    detail: dict

    @property
    def end(self):
        return self.start + self.stroke.duration


def _world(p, t, product, conveyor):
    xyz = product[:3, :3] @ p + 1000. * product[:3, 3]
    xyz[0] += conveyor * t
    return xyz


def _start_grid(first, last, step, limit=17):
    """Broad deterministic coverage of the interval, then finer X samples.

    Interior positions are aligned to the configured X resolution anchored
    at the first feasible start. Always test both exact envelope boundaries.
    """
    if first > last:
        return []
    values = []
    for fraction in (.5, 0., 1., .25, .75, .125, .375, .625, .875,
                     .0625, .1875, .3125, .4375, .5625, .6875, .8125, .9375):
        raw = first + (last-first)*fraction
        t = raw if fraction in (0., 1.) else min(last, first+round((raw-first)/step)*step)
        if not any(abs(t-x)<1e-9 for x in values):
            values.append(float(t))
    return values[:limit]


def _rank_group(indices, candidates, weights):
    """Prefer broad continuous coverage, then diversify uncovered samples.

    The first few candidates must not all be equivalent forward/reverse or
    partial variants. Rank by area, not inverse duration.
    """
    scores = {i: float(weights[candidates[i].hits].sum()) for i in indices}
    remaining = sorted(indices, key=lambda i: (-scores[i], -candidates[i].duration, i))
    chosen = []
    seen = np.zeros(len(weights), bool)
    # Bounded diversified selection; preserve all other candidates afterward.
    for _ in range(min(12, len(remaining))):
        i=max(remaining, key=lambda j: (float(weights[candidates[j].hits[~seen[candidates[j].hits]]].sum()),
                                        scores[j], candidates[j].duration, -j))
        chosen.append(i); remaining.remove(i)
        seen[candidates[i].hits]=True
    return chosen+remaining


def _compressed_coverage(placements, weights):
    """Exact area aggregation by identical candidate coverage membership."""
    ids=list(dict.fromkeys(p.candidate_id for p in placements))
    rep={p.candidate_id:p.stroke for p in placements}
    width=(len(ids)+7)//8
    membership=np.zeros((len(weights),width),np.uint8)
    for j,i in enumerate(ids):
        membership[rep[i].hits,j//8] |= np.uint8(1 << (j%8))
    # Ignore cells not hit by any feasible placement.
    active=np.flatnonzero(membership.any(axis=1))
    if not len(active):
        return np.empty(0), [np.empty(0,int) for _ in placements]
    packed=np.ascontiguousarray(membership[active])
    keys=packed.view(np.dtype((np.void,width))).ravel()
    _, first, inv=np.unique(keys,return_index=True,return_inverse=True)
    area=np.bincount(inv,weights=weights[active])
    patterns=packed[first]
    cells={i:np.flatnonzero(patterns[:,j//8] & np.uint8(1 << (j%8)))
           for j,i in enumerate(ids)}
    return area,[cells[p.candidate_id] for p in placements]


def _compatibility(placements, product, conveyor, speed):
    starts=np.array([p.start for p in placements]); ends=np.array([p.end for p in placements])
    xyz0=np.array([_world(p.stroke.local[0],p.start,product,conveyor) for p in placements])
    xyz1=np.array([_world(p.stroke.local[-1],p.end,product,conveyor) for p in placements])
    gap=starts[None,:]-ends[:,None]
    need=np.linalg.norm(xyz0[None,:,:]-xyz1[:,None,:],axis=2)/speed
    return np.triu((gap>=0.) & (gap+1e-8>=need),1)


def _beam(placements, area, hits, compat, first_time, cancel, width=6):
    """Global chronological DAG beam; multiple competing histories per end.

    A later first pass cannot erase the early alternatives. This bounded
    fallback works on SciPy versions without mixed-integer programming.
    """
    width=max(1,min(width,64*1024*1024//max(1,len(area)*len(placements))))
    paths=[]; best=None; best_key=(-1.,-math.inf,-math.inf,-math.inf)
    # Every state has a coverage bitmask over compressed exact sample cells.
    # Keep a diverse set of best histories for each possible final placement.
    for j,p in enumerate(placements):
        cancel()
        proposals=[]
        base=np.zeros(len(area),bool); base[hits[j]]=True
        proposals.append((float(area[hits[j]].sum()),(j,),base,p.stroke.duration))
        for i in np.flatnonzero(compat[:j,j]):
            for score,route,mask,paint in paths[i]:
                gain=float(area[hits[j][~mask[hits[j]]]].sum())
                if gain<=1e-12: continue
                proposals.append((score+gain,route+(j,),mask,paint+p.stroke.duration))
        proposals.sort(key=lambda v:(-v[0],len(v[1]),p.end-first_time-v[3],v[1]))
        retained=[]; unique=set()
        for score,route,mask,paint in proposals:
            if len(route)>1:
                mask=mask.copy(); mask[hits[j]]=True
            key=mask.tobytes()
            if key in unique: continue
            unique.add(key)
            retained.append((score,route,mask,paint))
            overall=(score,-p.end,-len(route),-(p.end-first_time-paint))
            if overall>best_key:
                best_key=overall; best=route
            if len(retained)>=width: break
        paths.append(retained)
    return list(best or ())


def _milp(placements, area, hits, compat, fallback, cancel, seconds=5.):
    """Optional maximum-weight coverage MILP, with a bounded CPU fallback."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        return fallback,"DAG_BEAM (SciPy MILP unavailable)"
    n=len(placements); m=len(area)
    # Cap the sparse model; do not allocate an unbounded incidence matrix.
    if m>50_000 or sum(map(len,hits))>1_000_000 or n>256:
        return fallback,"DAG_BEAM (MILP size bound)"
    # A path-flow model: x selects a placement and edge variables choose
    # consecutive compatible strokes. Nonconsecutive endpoints need not
    # satisfy the transfer proxy (intermediate painting itself moves TCP).
    edges=[(i,j) for i in range(n) for j in range(i+1,n) if compat[i,j]]
    if len(edges)>30_000: return fallback,"DAG_BEAM (MILP edge bound)"
    source=n+m+len(edges); sink=source+n; size=sink+n
    row=[]; col=[]; val=[]; low=[]; high=[]
    def entry(r,c,v): row.append(r); col.append(c); val.append(v)
    for i in range(n):
        entry(2*i,i,-1.); entry(2*i,source+i,1.)
        entry(2*i+1,i,-1.); entry(2*i+1,sink+i,1.)
    for k,(i,j) in enumerate(edges):
        entry(2*i+1,n+m+k,1.); entry(2*j,n+m+k,1.)
    low.extend([0.]*(2*n)); high.extend([0.]*(2*n))
    for i in range(n): entry(2*n,source+i,1.)
    low.append(0.); high.append(1.)
    offset=len(low)
    for j in range(m): entry(offset+j,n+j,1.)
    for i,cells in enumerate(hits):
        row.extend((offset+cells).tolist()); col.extend([i]*len(cells)); val.extend([-1.]*len(cells))
    low.extend([-np.inf]*m); high.extend([0.]*m)
    matrix=coo_matrix((val,(row,col)),shape=(len(low),size)).tocsc()
    # Normalize the area objective so units do not alter numerical conditioning.
    objective=np.r_[np.zeros(n),-area/max(float(area.sum()),1e-30),np.zeros(size-n-m)]
    cancel()
    integrality=np.r_[np.ones(n),np.zeros(size-n)]
    bounds=Bounds(np.zeros(size),np.ones(size))
    constraints=LinearConstraint(matrix,low,high)
    begin=time.monotonic()
    try:
        result=milp(objective,integrality=integrality,bounds=bounds,
                    constraints=constraints,options={"time_limit":seconds*.7,"mip_rel_gap":0.0})
    except (ValueError, RuntimeError, TypeError):
        return fallback,"DAG_BEAM (MILP failed)"
    cancel()
    if result.x is None or not np.isfinite(result.x[:n]).all():
        return fallback,"DAG_BEAM (no MILP incumbent)"
    chosen=np.flatnonzero(result.x[:n]>.5).tolist()
    if any(not compat[i,j] for i,j in zip(chosen,chosen[1:])):
        return fallback,"DAG_BEAM (MILP incumbent incompatible)"
    # Secondary solve at the same achieved weighted coverage: minimize finish
    # time and then stroke count. A time-limited or numerically worse result
    # never displaces the primary incumbent.
    def score(route):
        covered=np.zeros(m,bool)
        for i in route: covered[hits[i]]=True
        return (float(area[covered].sum()),
                -placements[route[-1]].end if route else -math.inf,-len(route))
    remaining=seconds-(time.monotonic()-begin)
    if chosen and remaining>.1:
        floor=score(chosen)[0]/max(float(area.sum()),1e-30)
        end_times=np.asarray([p.end for p in placements])
        span=max(1.,float(end_times.max()-min(p.start for p in placements)))
        secondary=np.zeros(size)
        secondary[:n]=1e-5/n
        secondary[sink:sink+n]=(end_times-end_times.min())/span
        try:
            refine=milp(secondary,integrality=integrality,bounds=bounds,
                constraints=[constraints,LinearConstraint(-objective,floor-1e-12,np.inf)],
                options={"time_limit":remaining,"mip_rel_gap":0.0})
            if refine.x is not None and np.isfinite(refine.x[:n]).all():
                other=np.flatnonzero(refine.x[:n]>.5).tolist()
                if all(compat[i,j] for i,j in zip(other,other[1:])) and score(other)>=score(chosen):
                    chosen=other
        except (ValueError,RuntimeError,TypeError):
            pass
    cancel()
    # Remove redundant strokes without changing covered area; also compare
    # against the strong beam incumbent rather than trusting solver tolerances.
    counts=np.zeros(m,int)
    for i in chosen: counts[hits[i]]+=1
    for i in reversed(chosen[:]):
        k=chosen.index(i)
        can_remove=k==0 or k==len(chosen)-1 or compat[chosen[k-1],chosen[k+1]]
        if can_remove and np.all(counts[hits[i]]>1):
            counts[hits[i]]-=1; chosen.remove(i)
    if score(chosen)<score(fallback):
        return fallback,"DAG_BEAM (better incumbent)"
    return chosen,"MILP_OPTIMAL" if result.status==0 else "MILP_INCUMBENT"


def optimize(placements, weights, product, conveyor, speed, first_time, last_time,
             cancel, *, use_milp=True):
    """Optimize unique weighted coverage over the entire checked catalogue."""
    cancel()
    placements=sorted((p for p in placements if first_time<=p.start and p.end<=last_time+1e-9),
                      key=lambda p:(p.start,p.end,p.candidate_id))
    if not placements: return [],"NO_FEASIBLE_PLACEMENTS"
    area,hits=_compressed_coverage(placements,weights)
    compat=_compatibility(placements,product,conveyor,speed)
    route=_beam(placements,area,hits,compat,first_time,cancel)
    method="DAG_BEAM"
    if use_milp:
        route,method=_milp(placements,area,hits,compat,route,cancel)
    # Recompute exact surface union and each transfer in the original space.
    covered=np.zeros(len(weights),bool); result=[]; now=first_time; prev=None
    for i in route:
        p=placements[i]; s=p.stroke
        if p.start<now or (prev is not None and p.start-now+1e-8<
                np.linalg.norm(_world(s.local[0],p.start,product,conveyor)-prev)/speed):
            raise RuntimeError("Internal native schedule compatibility error")
        gain=float(weights[s.hits[~covered[s.hits]]].sum())
        result.append((s,p.start,gain,p.start-now,p.detail))
        covered[s.hits]=True; now=p.end
        prev=_world(s.local[-1],now,product,conveyor)
    return result,method


def map_workspace(candidates, weights, product, conveyor, speed, first_time, last_time,
                  xstep, screen, cancel, deadline, *, recover=None, preseed=None,
                  workers=None, max_trials=768, max_passed=256, progress=lambda _:None,
                  clock=time.monotonic):
    """Fair round-robin group mapping before any final schedule is committed.

    Each wave evaluates unrelated candidates in independent numerical workers.
    GPU pre-seeds may be batched across an entire wave, never used as passes.
    All results are tied to the exact tested moving start and full knot path.
    """
    workers=max(1,min(8,int(workers or max(1,(os.cpu_count() or 2)//2))))
    group_ids=sorted({s.group for s in candidates})
    ranked_groups={}
    queues={g:[] for g in group_ids}; grids={}; queued=set(); tested=set()
    records=[]; placements=[]; hints=defaultdict(list); rejected=[]; recovered=set()
    group_pass=Counter(); group_trials=Counter(); recovered_sources=[]
    max_trials=max(1,int(max_trials)); max_passed=max(1,int(max_passed))
    step=xstep/conveyor
    def enqueue(i,t,priority):
        key=(i,float(t))
        if key in queued or key in tested: return
        s=candidates[i]
        if not max(first_time,s.earliest)<=t<=min(s.latest,last_time-s.duration): return
        queued.add(key); heapq.heappush(queues.setdefault(s.group,[]),(priority,i,float(t)))

    def add(i,rank):
        s=candidates[i]
        first=max(first_time,s.earliest); last=min(s.latest,last_time-s.duration)
        if first>last: return
        ts=_start_grid(first,last,step); grids[i]=(first,last,rank)
        for j,t in enumerate(ts):
            # Diagonal enumeration: span X for good candidates AND diversify
            # across paths; no group monopolizes the worker pool.
            enqueue(i,t,rank+2*j)

    for g in group_ids:
        cancel()
        ranked_groups[g]=_rank_group([i for i,s in enumerate(candidates) if s.group==g],candidates,weights)
        for rank,i in enumerate(ranked_groups[g]): add(i,rank)
    def refine_slots(route):
        # Propose exact moving times just after already-screened predecessors
        # or near the start of unused schedule windows. Re-screen at the new
        # time; never translate a joint sequence to a different X.
        from core.conveyor_native import _placement_window
        covered=np.zeros(len(weights),bool)
        for s,*_ in route: covered[s.hits]=True
        boundaries=[(first_time,None)]+[(t+s.duration,_world(s.local[-1],t+s.duration,product,conveyor))
                                       for s,t,*_ in route]
        limits=[t for _,t,*_ in route]+[last_time]
        for g in group_ids:
            ranked=sorted(ranked_groups[g],key=lambda i:-float(weights[candidates[i].hits[~covered[candidates[i].hits]]].sum()))
            for i in ranked[:3]:
                s=candidates[i]
                if not np.any(~covered[s.hits]): continue
                for (now,prev),limit in zip(boundaries[:12],limits[:12]):
                    interval=_placement_window(s,now,prev,product,conveyor,speed)
                    if interval is None: continue
                    a,b=interval; b=min(b,limit-s.duration)
                    if a<=b:
                        enqueue(i,a,-2)
                        # A slightly delayed exact time can help continuity.
                        if a+step<=b: enqueue(i,a+step,-1)

    cursor=0; wave=0
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="native-ik") as pool:
        while len(tested)<max_trials and len(placements)<max_passed and clock()<deadline:
            cancel()
            # Geometry recovery remains on the owning thread (VTK/CAD not
            # assumed thread-safe). Give each failed group a fair turn.
            if recover is not None and recovered_sources and len(records)>=2*len(group_ids):
                for _ in range(min(2,len(recovered_sources))):
                    i=recovered_sources.pop(0)
                    if i in recovered or hints[i]: continue
                    recovered.add(i); old=len(candidates)
                    recover(candidates[i],deadline)
                    for j in range(old,len(candidates)): add(j,2)
            tasks=[]
            for _ in range(workers):
                if len(tested)>=max_trials or len(placements)+len(tasks)>=max_passed: break
                if not any(queues.values()): break
                for _ in group_ids:
                    g=group_ids[cursor%len(group_ids)]; cursor+=1
                    if queues[g]: break
                else: break
                _,i,t=heapq.heappop(queues[g]); queued.discard((i,t)); tested.add((i,t))
                tasks.append((i,t))
            if not tasks: break
            # Prior successes at nearby X are only warm starts, never reused as
            # feasibility. Seed paths can be safely reused by different workers.
            seeds={}
            for i,t in tasks:
                if hints[i]: seeds[(i,t)]=min(hints[i],key=lambda a:abs(a[0]-t))[1]
            if preseed is not None:
                seeds=preseed(tasks,seeds,deadline)
            futures=[pool.submit(screen,candidates[i],t,deadline,seed_hint=seeds.get((i,t))) for i,t in tasks]
            for (i,t),future in zip(tasks,futures):
                status,count,detail=future.result()
                cancel(); s=candidates[i]
                if status=="IK_KNOTS_PASSED" and count!=len(s.local):
                    status="IK_INCOMPLETE"; detail={}
                row=dict(candidate_id=i,group_id=s.group,strategy=s.strategy,start_s=t,
                         ik_status=status,ik_knots_checked=count,knots=len(s.local),
                         failed_knot=detail.get("failed_knot"))
                records.append(dict(row,end_s=t+s.duration,
                    surface_ids=";".join(map(str,s.patch_ids)),
                    candidate_area_mm2=float(weights[s.hits].sum())))
                group_trials[s.group]+=1
                if status=="IK_KNOTS_PASSED":
                    placements.append(Placement(i,s,t,detail)); group_pass[s.group]+=1
                    if "joint_positions_rad" in detail:
                        hints[i].append((t,detail["joint_positions_rad"]))
                    # Refine around successful tested points at configured X
                    # resolution; retain both broad exploration and refinement.
                    first,last,rank=grids[i]
                    for neighbour in (t-step,t+step):
                        enqueue(i,neighbour,rank+4+len(hints[i]))
                else:
                    rejected.append({k:v for k,v in row.items() if k!="candidate_id"})
                    if status!="UNTESTED_BUDGET" and i not in recovered and i not in recovered_sources:
                        recovered_sources.append(i)
            wave+=1
            progress(f"[NATIVE WORKSPACE] {len(records)} tested; {len(placements)} passed; "
                     f"{len(group_trials)}/{len(group_ids)} groups explored")
            # Broad noncommitting mapping first; periodic global incumbents
            # then direct exact-time refinement into remaining schedule holes.
            if placements and wave%4==0 and clock()<deadline:
                trial,_=optimize(placements,weights,product,conveyor,speed,first_time,last_time,
                                 cancel,use_milp=False)
                seen=np.zeros(len(weights),bool)
                for s,*_ in trial: seen[s.hits]=True
                if seen.all(): break
                refine_slots(trial)
    result,method=optimize(placements,weights,product,conveyor,speed,first_time,last_time,cancel)
    selected={(id(s),t) for s,t,*_ in result}
    for row in records:
        row["scheduled"]=int((id(candidates[row["candidate_id"]]),row["start_s"]) in selected)
    feasible_union=np.zeros(len(weights),bool)
    for p in placements: feasible_union[p.stroke.hits]=True
    stats=dict(placements_tested=len(records),placements_passed=len(placements),
               deadline_reached=clock()>=deadline,optimizer=method,workers=workers,
               trial_budget_reached=len(records)>=max_trials,
               placement_budget_reached=len(placements)>=max_passed,
               groups={g:dict(tested=group_trials[g],passed=group_pass[g],
                   distinct_x=len({r["start_s"] for r in records if r["group_id"]==g}),
                   candidates=len({r["candidate_id"] for r in records if r["group_id"]==g}))
                       for g in group_ids})
    return result,rejected,stats,records,feasible_union
