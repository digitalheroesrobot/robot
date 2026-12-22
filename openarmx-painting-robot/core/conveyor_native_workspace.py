"""Independent moving IK workspace mapping and global schedule selection.

Only exact tested placements are selectable. A failed or untested X is not
proof of infeasibility, and compatibility is an estimated TCP transfer gap,
never a certified robot trajectory. No access to ROS or controller commands.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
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


def _insertion_interval(s, now, prev, limit, following, product, conveyor, speed):
    """Intersect exact forward and backward straight-distance transfer proxies."""
    from core.conveyor_native import _placement_window
    interval=_placement_window(s,now,prev,product,conveyor,speed)
    if interval is None: return None
    a,b=interval; b=min(b,limit-s.duration)
    if following is not None:
        backward=replace(s,local=s.local[::-1],earliest=-s.latest-s.duration,
                         latest=-s.earliest-s.duration)
        back=_placement_window(backward,-limit,following,product,-conveyor,speed)
        if back is None: return None
        a=max(a,-back[1]-s.duration); b=min(b,-back[0]-s.duration)
    return (a,b) if a<=b else None


def _quality(placements, route):
    return float(np.mean([placements[i].detail.get("zone_quality",{}).get("score",0.) for i in route])) if route else 0.


def _beam(placements, area, hits, compat, first_time, cancel, width=6):
    """Global chronological DAG beam; multiple competing histories per end.

    A later first pass cannot erase the early alternatives. This bounded
    fallback works on SciPy versions without mixed-integer programming.
    """
    width=max(1,min(width,64*1024*1024//max(1,len(area)*len(placements))))
    zone_scores=any("zone_quality" in p.detail for p in placements)
    paths=[]; best=None; best_key=(-1.,-math.inf,-math.inf,-math.inf,-math.inf,-math.inf)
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
        def route_cost(v):
            score,route,_,paint=v
            span=p.end-placements[route[0]].start
            return -score,-(_quality(placements,route) if zone_scores else 0.),max(0.,span-paint),span,len(route),route
        proposals.sort(key=route_cost)
        retained=[]; unique=set()
        for score,route,mask,paint in proposals:
            if len(route)>1:
                mask=mask.copy(); mask[hits[j]]=True
            key=mask.tobytes()
            if key in unique: continue
            unique.add(key)
            retained.append((score,route,mask,paint))
            span=p.end-placements[route[0]].start
            overall=(float(area[mask].sum()),_quality(placements,route) if zone_scores else 0.,-max(0.,span-paint),-span,-p.end,-len(route))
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
    # Secondary solve at the same achieved weighted coverage: minimize idle
    # gaps and then span / finish / stroke count. A time-limited or numerically worse result
    # never displaces the primary incumbent.
    def score(route):
        covered=np.zeros(m,bool)
        for i in route: covered[hits[i]]=True
        if not route: return (0.,-math.inf,-math.inf,-math.inf,-math.inf,0)
        span=placements[route[-1]].end-placements[route[0]].start
        paint=sum(placements[i].stroke.duration for i in route)
        return (float(area[covered].sum()),_quality(placements,route),-max(0.,span-paint),-span,
                -placements[route[-1]].end,-len(route))
    remaining=seconds-(time.monotonic()-begin)
    if chosen and remaining>.1:
        floor=score(chosen)[0]/max(float(area.sum()),1e-30)
        end_times=np.asarray([p.end for p in placements])
        span=max(1.,float(end_times.max()-min(p.start for p in placements)))
        secondary=np.zeros(size)
        secondary[:n]=1e-7/n
        for k,(i,j) in enumerate(edges):
            secondary[n+m+k]=(placements[j].start-placements[i].end)/span
        starts=np.asarray([p.start for p in placements])
        # Compact span and then finish tie-break; source/sink are unique.
        secondary[source:source+n]=-1e-4*(starts-starts.min())/span
        secondary[sink:sink+n]=1.001e-4*(end_times-starts.min())/span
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
            # Never manufacture high utilization by adding an unnecessary
            # paint-on stroke to fill an idle gap.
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
                  xstep, screen, cancel, deadline, *, recover=None, preseed=None, split=None,
                  coverage_repair=None, rank_starts=None, merge=None, workers=None, max_trials=768, max_passed=256, progress=lambda _:None,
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
    records=[]; placements=[]; hints=defaultdict(list); partial_hints=defaultdict(list); recovered=set()
    group_pass=Counter(); group_trials=Counter(); candidate_trials=Counter(); recovered_sources=[]
    group_samples={g:np.unique(np.concatenate([s.hits for s in candidates if s.group==g]))
                   for g in group_ids}
    record_indices={}; attempts=Counter(); retries={g:[] for g in group_ids}
    checkpoints={}; resumed=0; resumed_passed=0; split_sources=[]; split_done=set()
    feasible_union=np.zeros(len(weights),bool)
    total_attempts=0
    max_trials=max(1,int(max_trials)); max_passed=max(1,int(max_passed))
    step=xstep/conveyor
    def enqueue(i,t,priority):
        key=(i,float(t))
        if key in queued or key in tested: return
        s=candidates[i]
        if not max(first_time,s.earliest)<=t<=min(s.latest,last_time-s.duration): return
        queued.add(key); heapq.heappush(queues.setdefault(s.group,[]),(priority,i,float(t)))

    guided=0
    def add(i,rank):
        nonlocal guided
        s=candidates[i]
        first=max(first_time,s.earliest); last=min(s.latest,last_time-s.duration)
        if first>last: return
        ts=_start_grid(first,last,step); grids[i]=(first,last,rank)
        if rank_starts is not None and rank<32 and clock()<deadline:
            preferred,score=rank_starts(s,first,last,ts)
            # Keep the complete old broad grid; add up to three ranked
            # exact positions and favor good hints without pruning any X.
            for j,t in enumerate(preferred[:3]):
                enqueue(i,t,rank-3+j+min(6.,max(0.,score)*20))
            guided+=1
        for j,t in enumerate(ts):
            # Diagonal enumeration: span X for good candidates AND diversify
            # across paths; no group monopolizes the worker pool.
            enqueue(i,t,rank+2*j)

    for g in group_ids:
        cancel()
        ranked_groups[g]=_rank_group([i for i,s in enumerate(candidates) if s.group==g],candidates,weights)
        if rank_starts is not None or any(getattr(candidates[i],"coverage_phase","").startswith("annular_") for i in ranked_groups[g]):
            # The surface-first alternatives must receive real trials, not
            # sit behind all large raster strokes. Interleave a few diverse
            # workspace candidates with the original area-based ordering.
            original=ranked_groups[g]
            annular=[i for i in original if getattr(candidates[i],"coverage_phase","").startswith("annular_")][:4]
            workspace=[i for i in original if getattr(candidates[i],"coverage_phase","")=="workspace"][:4]
            focused=annular+workspace
            broad=[i for i in original if i not in focused]
            order=[]
            for j,i in enumerate(focused):
                if j<len(broad): order.append(broad[j])
                order.append(i)
            ranked_groups[g]=order+broad[len(focused):]
        for rank,i in enumerate(ranked_groups[g]): add(i,rank)
    def register_new(old,rank):
        for j in range(old,len(candidates)):
            g=candidates[j].group
            if g not in queues:
                group_ids.append(g); group_ids.sort()
                queues[g]=[]; retries[g]=[]; ranked_groups[g]=[]
                group_samples[g]=np.empty(0,dtype=int)
            add(j,rank); ranked_groups[g].append(j)
            group_samples[g]=np.union1d(group_samples[g],candidates[j].hits)
    def retry_priority(i,count):
        s=candidates[i]
        gain=float(weights[s.hits[~feasible_union[s.hits]]].sum())
        # Prefer partial proofs of large uncovered regions, but allow
        # zero-progress timeouts their own bounded second chance.
        return -gain*(.25+.75*count/max(1,len(s.local)))

    def pop_fresh(g):
        # Look at the front of the broad-search queue only: coverage guides
        # the order but cannot starve later X intervals or smaller strokes.
        pool=[heapq.heappop(queues[g]) for _ in range(min(8,len(queues[g])))]
        def key(item):
            priority,i,t=item
            s=candidates[i]; area=float(weights[s.hits].sum())
            novel=float(weights[s.hits[~feasible_union[s.hits]]].sum())
            return priority-2.*novel/max(area,1e-30)+min(12.,3.*candidate_trials[i]),i,t
        best=min(pool,key=key); pool.remove(best)
        for item in pool: heapq.heappush(queues[g],item)
        return best

    slot_trials=set()
    def refine_slots(route):
        """Try insertions fitting both estimated transfer gaps at exact X."""
        covered=np.zeros(len(weights),bool)
        for s,*_ in route: covered[s.hits]=True
        boundaries=[(first_time,None)]+[(t+s.duration,_world(s.local[-1],t+s.duration,product,conveyor))
                                       for s,t,*_ in route]
        endings=[(t,_world(s.local[0],t,product,conveyor)) for s,t,*_ in route]+[(last_time,None)]
        gaps=sorted(zip(boundaries,endings),key=lambda gap: -(gap[1][0]-gap[0][0]))[:32]
        successful=defaultdict(list)
        for p in placements: successful[p.candidate_id].append(p.start)
        for g in group_ids:
            def gain(i): return float(weights[candidates[i].hits[~covered[candidates[i].hits]]].sum())
            ranked=sorted(ranked_groups[g],key=lambda i:(-gain(i),i))
            proven=[i for i in ranked if i in successful and gain(i)>0][:4]
            choices=list(dict.fromkeys(proven+ranked[:3]))
            for i in choices:
                s=candidates[i]
                if gain(i)<=0: continue
                for (now,prev),(limit,following) in gaps:
                    if clock()>=deadline: return
                    interval=_insertion_interval(s,now,prev,limit,following,product,conveyor,speed)
                    if interval is None: continue
                    a,b=interval
                    # Retest near already successful X before distant guesses.
                    times=[a,b,(a+b)/2]
                    if successful[i]:
                        nearest=min(successful[i],key=lambda t:abs(t-np.clip(t,a,b)))
                        times.insert(0,float(np.clip(nearest,a,b)))
                    for t in times:
                        before=len(queued)
                        enqueue(i,t,-5 if successful[i] else -1)
                        if len(queued)>before: slot_trials.add((i,float(t)))

    cursor=0; wave=0; last_optimized=0; feedback_calls=0
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="native-ik") as pool:
        while total_attempts<max_trials and len(placements)<max_passed and clock()<deadline:
            cancel()
            # Geometry recovery remains on the owning thread (VTK/CAD not
            # assumed thread-safe). Give each failed group a fair turn.
            if recover is not None and recovered_sources and len(group_trials)==len(group_ids):
                for _ in range(min(2,len(recovered_sources))):
                    i=recovered_sources.pop(0)
                    if i in recovered or hints[i]: continue
                    recovered.add(i); old=len(candidates)
                    recover(candidates[i],deadline)
                    for j in range(old,len(candidates)):
                        add(j,2); g=candidates[j].group; ranked_groups[g].append(j)
                        group_samples[g]=np.union1d(group_samples[g],candidates[j].hits)
            if split is not None and split_sources and len(group_trials)==len(group_ids):
                # CAD geometry is never evaluated concurrently. Split only
                # a bounded number of distinct long paths, then re-screen.
                i,failed,t=split_sources.pop(0)
                if i not in split_done:
                    split_done.add(i); old=len(candidates)
                    split(candidates[i],failed,deadline)
                    for j in range(old,len(candidates)):
                        add(j,1); g=candidates[j].group; ranked_groups[g].append(j)
                        group_samples[g]=np.union1d(group_samples[g],candidates[j].hits)
                        enqueue(j,max(candidates[j].earliest,min(t,candidates[j].latest)),-3)
            if coverage_repair is not None and (wave%4==3 or not any(queues.values())):
                old=len(candidates)
                coverage_repair(feasible_union,deadline,"ik")
                register_new(old,0); feedback_calls+=1
            tasks=[]
            # After two fair explorations of each group, give under-covered
            # groups more turns (at most 2x the normal share).
            demand={}
            for g,ix in group_samples.items():
                demand[g]=1.+float(weights[ix[~feasible_union[ix]]].sum())/max(float(weights[ix].sum()),1e-30)
            for _ in range(workers):
                if total_attempts+len(tasks)>=max_trials or len(placements)+len(tasks)>=max_passed: break
                if not any(queues.values()) and not any(retries.values()): break
                pending=Counter(candidates[i].group for i,t in tasks)
                active=[g for g in group_ids if queues[g] or retries[g]]
                if not active: break
                if any(group_trials[g]+pending[g]<2 for g in active):
                    for _ in group_ids:
                        g=group_ids[cursor%len(group_ids)]; cursor+=1
                        if g in active and group_trials[g]+pending[g]<2: break
                else:
                    g=min(active,key=lambda g:((group_trials[g]+pending[g])/demand[g],g))
                # Alternate fresh X trials and continuation once each group
                # has had its initial broad exploration.
                turn=group_trials[g]+pending[g]
                # V4 spends more turns on fresh X/pose hypotheses when
                # the map is available; exact retries are still retained.
                # Unserved groups and useful partial traces deserve a
                # continuation before consuming more fresh X slots.
                retry_period=2 if group_pass[g]==0 else (3 if rank_starts is not None else 2)
                if retries[g] and (not queues[g] or (turn>=2 and turn%retry_period==0)):
                    _,i,t=heapq.heappop(retries[g])
                else:
                    _,i,t=pop_fresh(g); queued.discard((i,t)); tested.add((i,t))
                tasks.append((i,t)); candidate_trials[i]+=1
            if not tasks: break
            # Prior successes at nearby X are only warm starts, never reused as
            # feasibility. Seed paths can be safely reused by different workers.
            seeds={}
            for i,t in tasks:
                if (i,t) in checkpoints:
                    seeds[(i,t)]=checkpoints.pop((i,t)); resumed+=1
                elif hints[i]:
                    seeds[(i,t)]=min(hints[i],key=lambda a:abs(a[0]-t))[1]
                elif partial_hints[i]:
                    knots=min(partial_hints[i],key=lambda a:abs(a[0]-t))[1]
                    seeds[(i,t)]=dict(knots=knots,first=knots.get(0),last=knots.get(len(candidates[i].local)-1))
            if preseed is not None:
                # GPU batch across new placements only; do not overwrite
                # an exact-position continuation with speculative seeds.
                fresh=[key for key in tasks if not isinstance(seeds.get(key),dict) or "resume" not in seeds[key]]
                if fresh:
                    seeds.update(preseed(fresh,{k:seeds[k] for k in fresh if k in seeds},deadline))
            futures=[pool.submit(screen,candidates[i],t,deadline,seed_hint=seeds.get((i,t))) for i,t in tasks]
            for (i,t),future in zip(tasks,futures):
                status,count,detail=future.result()
                cancel(); s=candidates[i]
                if status=="IK_KNOTS_PASSED" and count!=len(s.local):
                    status="IK_INCOMPLETE"; detail={}
                key=(i,t); attempts[key]+=1; total_attempts+=1
                row=dict(candidate_id=i,group_id=s.group,strategy=s.strategy,start_s=t,
                         ik_status=status,ik_knots_checked=count,knots=len(s.local),
                         failed_knot=detail.get("failed_knot"),attempts=attempts[key])
                record=dict(row,end_s=t+s.duration,
                    surface_ids=";".join(map(str,s.patch_ids)),
                    candidate_area_mm2=float(weights[s.hits].sum()))
                if key not in record_indices:
                    record_indices[key]=len(records); records.append(record)
                else: records[record_indices[key]]=record
                group_trials[s.group]+=1
                if status=="IK_KNOTS_PASSED":
                    placements.append(Placement(i,s,t,detail)); group_pass[s.group]+=1
                    feasible_union[s.hits]=True
                    if attempts[key]>1: resumed_passed+=1
                    if "joint_positions_rad" in detail:
                        hints[i].append((t,detail["joint_positions_rad"]))
                    # Refine around successful tested points at configured X
                    # resolution; retain both broad exploration and refinement.
                    first,last,rank=grids[i]
                    for neighbour in (t-step,t+step):
                        enqueue(i,neighbour,rank+4+len(hints[i]))
                else:
                    knots=detail.get("partial_knots",{})
                    if knots:
                        partial_hints[i].append((t,knots))
                        if len(partial_hints[i])>4: partial_hints[i].pop(0)
                    if status=="UNTESTED_BUDGET" and "resume" in detail and attempts[key]<(5 if count>0 else 3):
                        prior=seeds.get(key)
                        saved_hints=dict(prior.get("knots",{})) if isinstance(prior,dict) else {}
                        saved_hints.update(knots)
                        checkpoints[key]=dict(resume=detail["resume"],knots=saved_hints,
                            gpu_knots=prior.get("gpu_knots",{}) if isinstance(prior,dict) else {},
                            gpu_alternatives=prior.get("gpu_alternatives",{}) if isinstance(prior,dict) else {},
                            workspace_knots=prior.get("workspace_knots",{}) if isinstance(prior,dict) else {},
                            first=saved_hints.get(0),last=saved_hints.get(len(s.local)-1))
                        heapq.heappush(retries[s.group],(retry_priority(i,count),i,t))
                    if status!="UNTESTED_BUDGET" and i not in recovered and i not in recovered_sources:
                        recovered_sources.append(i)
                    failed=detail.get("failed_knot")
                    if (split is not None and len(s.local)>=6 and failed is not None
                        and i not in split_done and not any(j==i for j,_,_ in split_sources)
                        and (status!="UNTESTED_BUDGET" or count>=len(s.local)//2 or attempts[key]>=3)):
                        split_sources.append((i,failed,t))
                        # Large high-progress strokes first; leave smaller
                        # groups their independent normal/retry turns.
                        split_sources.sort(key=lambda a:retry_priority(a[0],len(candidates[a[0]].local)))
            wave+=1
            progress(f"[NATIVE WORKSPACE V6] {len(records)} unique placements; {total_attempts} attempts; "
                     f"{len(placements)} passed; {resumed} resumed ({resumed_passed} passed); "
                     f"{len(group_trials)}/{len(group_ids)} groups explored")
            # Broad noncommitting mapping first; periodic global incumbents
            # then direct exact-time refinement into remaining schedule holes.
            if placements and wave%4==0 and len(placements)>last_optimized and clock()<deadline:
                last_optimized=len(placements)
                trial,_=optimize(placements,weights,product,conveyor,speed,first_time,last_time,
                                 cancel,use_milp=False)
                seen=np.zeros(len(weights),bool)
                for s,*_ in trial: seen[s.hits]=True
                if seen.all(): break
                if coverage_repair is not None and wave%8==0:
                    old=len(candidates)
                    coverage_repair(seen,deadline,"schedule")
                    register_new(old,0); feedback_calls+=1
                if merge is not None:
                    old=len(candidates)
                    merge(trial,deadline)
                    register_new(old,0)
                refine_slots(trial)
    result,method=optimize(placements,weights,product,conveyor,speed,first_time,last_time,cancel)
    selected={(id(s),t) for s,t,*_ in result}
    for row in records:
        row["scheduled"]=int((id(candidates[row["candidate_id"]]),row["start_s"]) in selected)
    # One final status per exact placement; historical timeouts superseded
    # by a successful retry are not exported as current failures.
    diag_fields=("group_id","strategy","start_s","ik_status","ik_knots_checked","knots","failed_knot","attempts")
    rejected=[{k:r[k] for k in diag_fields} for r in records if r["ik_status"]!="IK_KNOTS_PASSED"]
    stats=dict(placements_tested=len(records),placements_passed=len(placements),
               catalogue_candidates=len(candidates),distinct_candidates_tested=len({r["candidate_id"] for r in records}),
               total_attempts=total_attempts,resumed_attempts=resumed,resumed_passed=resumed_passed,
               bidirectional_passes=sum(bool(p.detail.get("bidirectional_joined")) for p in placements),
               gpu_direct_knots=sum(p.detail.get("gpu_direct_knots",0) for p in placements),
               slot_candidates=len(slot_trials),slot_placements_passed=sum((p.candidate_id,p.start) in slot_trials for p in placements),
               split_sources=len(split_done),coverage_feedback_calls=feedback_calls,workspace_ranked_candidates=guided,
               workspace_graph_passes=sum(bool(p.detail.get("workspace_graph_recovered")) for p in placements),
               deadline_reached=clock()>=deadline,optimizer=method,workers=workers,
               trial_budget_reached=total_attempts>=max_trials,
               placement_budget_reached=len(placements)>=max_passed,
               groups={g:dict(tested=sum(r["group_id"]==g for r in records),attempts=group_trials[g],passed=group_pass[g],
                   distinct_x=len({r["start_s"] for r in records if r["group_id"]==g}),
                   candidates=len({r["candidate_id"] for r in records if r["group_id"]==g}))
                       for g in group_ids})
    return result,rejected,stats,records,feasible_union
