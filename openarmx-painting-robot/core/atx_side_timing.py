"""Retiming of complete selected side-stroke schedules, without new motion claims."""
import math


def retime_side_slots(parts, start_x, end_x, conveyor, gap_m, maximum, *, fixed_first=False, reservation_limit=None, weights=None):
    """Find the lowest feasible common cruise for the chosen chronological order.

    Each stroke stays in its full consecutive checked X bracket. The inter-
    stroke allowance is retained, never counted as painting time. Bisection
    works because earlier completion of every stroke cannot hurt feasibility.
    No joint, collision or transfer-motion certificate is implied.
    """
    if not parts:return []
    if reservation_limit is None:reservation_limit=end_x
    lengths=[float(p["length_mm"]) for p in parts]
    # Relative time-per-mm weights are scheduling hints, not joint certificates.
    # The original common-speed algorithm remains unchanged without weights.
    if weights is None:weights=[1.]*len(parts)
    else:
        weights=list(map(float,weights))
        if len(weights)!=len(parts) or any(not math.isfinite(w) or w<=0 for w in weights):
            raise ValueError("Invalid side-stroke timing weights")
    brackets=[(max(start_x,float(p["checked_bracket_x_m"][0])),
               min(end_x,float(p["checked_bracket_x_m"][1]))) for p in parts]
    gaps=[max(gap_m,float(p["reserved_until_x_m"])-float(p["end_x_m"])) for p in parts[:-1]]
    budget=(end_x-start_x-sum(gaps))/conveyor
    if budget<=0:return None

    def dates(speed):
        cursor=start_x; result=[]
        for i,(part,length,(lo,hi)) in enumerate(zip(parts,lengths,brackets)):
            start=max(cursor,lo)
            if i==0 and fixed_first and abs(start-start_x)>1e-9:return None
            cruise=min(maximum,speed/weights[i])
            if cruise<=0:return None
            end=start+conveyor*length/cruise
            if end>hi+1e-10:return None
            result.append((start,min(end,hi)))
            cursor=end+(gaps[i] if i<len(gaps) else 0.)
        return result

    lower=sum(lengths)/budget
    if lower>maximum+1e-8:return None
    maximum=float(maximum)
    high=maximum*max(weights)
    if dates(high) is None:return None
    low=min(lower*min(weights),high)
    for _ in range(48):
        mid=(low+high)/2
        if dates(mid) is None:low=mid
        else:high=mid
    slots=dates(high)
    if slots is None:return None
    # Consume extra slack that was left because another stroke had the tight
    # reachability bracket. Preserve all existing spray-off allowances.
    out=[]
    for i,(p,(start,end)) in enumerate(zip(parts,slots)):
        limit=brackets[i][1]
        if i+1<len(slots):limit=min(limit,slots[i+1][0]-gaps[i])
        end=max(end,limit)
        seconds=(end-start)/conveyor
        speed=lengths[i]/seconds
        if not (math.isfinite(speed) and 0<speed<=maximum+1e-7):return None
        reserve=end+(gaps[i] if i<len(gaps) else gap_m)
        out.append(dict(p,start_x_m=start,end_x_m=end,window_s=seconds,
                        painting_time_s=seconds,speed_mm_s=speed,
                        reserved_until_x_m=min(reservation_limit,reserve)))
    return out


def joint_timing_weights(parts, catalogue, stop=lambda:None):
    """Use sampled ATX joint changes as RELATIVE difficulty hints.

    Independent IK branches can differ between poses, so sample multiple
    common stations and use a lower quartile rather than a single branch.
    These estimates never admit a stroke, change limits or remove anchors.
    No model is available at this stage; AT2 and AT4 still certify everything.
    """
    import numpy as np
    poses=catalogue["poses"]
    by_id={p["pose_id"]:i for i,p in enumerate(poses)}
    samples={}
    lower=min(float(p["checked_bracket_x_m"][0]) for p in parts)
    upper=max(float(p["checked_bracket_x_m"][1]) for p in parts)
    for station in catalogue["stations"]:
        stop()
        x=float(station["x_m"])
        if not lower-1e-9<=x<=upper+1e-9:continue
        solutions={}
        for solution in station["solutions"]:
            q=np.asarray(solution.get("joints_rad",[]),float)
            if q.shape==(7,) and np.isfinite(q).all():
                solutions[solution["pose_index"]]=q
        samples[x]=solutions
    features=[]
    for part in parts:
        stop()
        ids=[by_id[k] for k in part["pose_ids"]]
        points=np.asarray([poses[i]["nozzle_mm"] for i in ids],float)
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if len(ds)==0 or np.any(ds<=1e-8):
            features.append(None);continue
        lo,hi=part["checked_bracket_x_m"]
        values=[]
        for x,station in samples.items():
            if not lo-1e-9<=x<=hi+1e-9 or any(i not in station for i in ids):continue
            slopes=np.diff(np.asarray([station[i] for i in ids]),axis=0)/ds[:,None]
            curvature=(np.diff(slopes,axis=0)/(.5*(ds[1:]+ds[:-1]))[:,None] if len(ds)>1 else np.zeros((1,7)))
            values.append((float(np.max(np.abs(slopes))),float(np.sqrt(np.max(np.abs(curvature))))))
        features.append(np.quantile(values,.25,axis=0) if values else None)
    valid=[v for v in features if v is not None]
    if not valid:return [1.]*len(parts)
    # Relative velocity and square-root acceleration demand (both scale
    # roughly linearly with cruise). Keep a bounded influence for noisy IK.
    normal=np.maximum(np.median(valid,axis=0),[1e-6,1e-6])
    return [float(np.clip(max(v/normal),.5,4.)) if v is not None else 1. for v in features]
