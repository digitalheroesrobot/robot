"""Distance policy for Analyse Trajectory only. Units are metres internally."""
import math
from dataclasses import replace

from scipy.spatial.transform import Rotation

MIN_DISTANCE_FRACTION = 0.60
MIN_WORKING_DISTANCE_MM = 50.0
# Existing recorded-gap tolerance, matching the painting editor (10 nm).
# This is only for accepting numerical input metadata, not reducing the
# physical working-distance floor or the available forward adjustment.
RECORDED_GAP_TOLERANCE_M = 1e-8


def distance_bounds(rows, explicit_nominal_mm=None):
    """CSV metadata from the UI is authoritative, including a zero cap.
    Standalone pose-only CSVs need an explicit original working distance.
    """
    if explicit_nominal_mm is not None and (not math.isfinite(explicit_nominal_mm) or explicit_nominal_mm <= 0):
        raise ValueError("Working distance must be finite and positive")
    bounds = {}
    for i, row in enumerate(rows, 1):
        if row.get("route_method") == "HOLE":
            bounds[i] = 0.0
            continue
        mm = row.get("working_distance_mm", "")
        nominal = float(mm) if mm not in (None, "") else explicit_nominal_mm
        if nominal is None:
            bounds[i] = 0.0
            continue
        if not math.isfinite(nominal) or nominal <= 0:
            raise ValueError(f"Invalid working distance at CSV row {i}")
        if nominal < MIN_WORKING_DISTANCE_MM:
            raise ValueError(f"Working distance below 50 mm at CSV row {i}")
        minimum = max(MIN_WORKING_DISTANCE_MM, MIN_DISTANCE_FRACTION*nominal)/1000.
        maximum = max(0., nominal/1000. - minimum)
        recorded = row.get("recorded_standoff_m", "")
        if recorded not in ("", None):
            recorded = float(recorded)
            if not math.isfinite(recorded) or recorded < MIN_WORKING_DISTANCE_MM/1000. - RECORDED_GAP_TOLERANCE_M:
                raise ValueError(f"Recorded surface distance below 50 mm or invalid at CSV row {i}")
            maximum = min(maximum, max(0., recorded-minimum))
        cap = row.get("max_standoff_advance_m", "")
        if cap not in ("", None):
            cap = float(cap)
            if not math.isfinite(cap) or cap < 0:
                raise ValueError(f"Invalid standoff cap at CSV row {i}")
            maximum = min(maximum, cap)
        elif mm not in (None, ""):
            # UI metadata without a measured cap is not sufficient.
            maximum = 0.0
        bounds[i] = 0.0 if row.get("surface_point_source")=="INTERNAL_BORE_SURFACE" else maximum
    return bounds


def offset_candidates(limit):
    """Prefer smaller corrections, always include the actual limit."""
    if not math.isfinite(limit) or limit <= 0:
        return []
    values = [x for x in (.005,.010,.020,.030,.040,.060,.080,.120,.160,.240) if x < limit-1e-9]
    return values+[limit]


def shifted_targets(targets, offset):
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("Offset must be nonnegative and finite")
    result = []
    for t in targets:
        direction = Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix()[:,2]
        result.append(replace(t,x=float(t.x+offset*direction[0]),
                              y=float(t.y+offset*direction[1]),
                              z=float(t.z+offset*direction[2])))
    return result


def probe_indices(count):
    return sorted({round(i*(count-1)/8) for i in range(9)}) if count else []
