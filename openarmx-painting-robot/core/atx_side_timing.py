"""Retiming of complete selected side-stroke schedules, without new motion claims."""
import math


def retime_side_slots(parts, start_x, end_x, conveyor, gap_m, maximum, *, fixed_first=False, reservation_limit=None):
    """Find the lowest feasible common cruise for the chosen chronological order.

    Each stroke stays in its full consecutive checked X bracket. The inter-
    stroke allowance is retained, never counted as painting time. Bisection
    works because earlier completion of every stroke cannot hurt feasibility.
    No joint, collision or transfer-motion certificate is implied.
    """
    if not parts:return []
    if reservation_limit is None:reservation_limit=end_x
    lengths=[float(p["length_mm"]) for p in parts]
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
            end=start+conveyor*length/speed
            if end>hi+1e-10:return None
            result.append((start,min(end,hi)))
            cursor=end+(gaps[i] if i<len(gaps) else 0.)
        return result

    lower=sum(lengths)/budget
    if lower>maximum+1e-8:return None
    maximum=float(maximum)
    high=maximum
    if dates(high) is None:return None
    low=min(lower,high)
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
