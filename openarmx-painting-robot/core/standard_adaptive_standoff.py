"""Approved exterior-only distance envelope. Nominal clearance is unchanged."""
import math


def exterior_repair_limit(profile):
    nominal=float(profile["standoff_mm"])
    limit=float(profile.get("exterior_repair_max_standoff_mm",0.))
    if not math.isfinite(limit) or (limit != 0. and not 50. <= limit <= 100.):
        raise ValueError("Exterior repair maximum must be 0 (disabled) or 50–100 mm")
    # A cap never lowers a larger configured nominal process distance.
    return max(nominal,limit) if nominal>=50. else nominal


def stroke_distance(stroke,profile):
    nominal=float(profile["standoff_mm"])
    value=float(stroke.get("exterior_standoff_mm",nominal))
    if (not math.isfinite(value) or value<nominal-1e-8 or
            value>exterior_repair_limit(profile)+1e-8 or
            ("exterior_standoff_mm" in stroke and stroke.get("pattern")!="surface_offset_repair")):
        raise ValueError("Unapproved exterior repair distance")
    return value


def repair_distances(profile):
    nominal=float(profile["standoff_mm"])
    limit=exterior_repair_limit(profile)
    if limit<=nominal+1e-8: return ()
    return tuple(sorted({x for x in (nominal+10.,nominal+25.,nominal+40.,limit)
                         if nominal<x<=limit}))
