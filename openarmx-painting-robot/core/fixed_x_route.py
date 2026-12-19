"""Apply a stationary-analysis report without joining disconnected spray runs."""
from collections import Counter
import copy

GEOMETRY_STATUS = "FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE"
UNSOLVED_STATUSES = {"FIXED_X_PATH_NOT_SOLVED", "FIXED_X_ISOLATED_POINT"}


def filter_fixed_x_route(records, results):
    """Return filtered records and original-group diagnostics.

    Input records already contain corrected poses. Delete both geometric
    rejects and explicitly reported final planning failures. Unsolved points
    are not necessarily geometrically unreachable. Each independently planned
    section is a unique group/stroke, since the legacy exporter groups by
    group_id. Never apply incomplete or unrecognized result reports.
    """
    if len(records) != len(results):
        raise ValueError("Fixed-X report must cover every input row.")
    filtered, groups, removed, unresolved = [], {}, [], []
    previous = None
    seen = set()
    for index, (record, result) in enumerate(zip(records, results)):
        if result["index"] != index:
            raise ValueError("Fixed-X report order mismatch.")
        source_group = int(record.get("group_id", 1))
        summary = groups.setdefault(source_group, Counter(total=0, passed=0, corrected=0, removed=0, unresolved=0))
        summary["total"] += 1
        section = int(result["group_id"])
        key = (source_group, int(record.get("stroke_id", 0)), section, result["status"])
        if key != previous:
            if section in seen:
                raise ValueError("Non-contiguous fixed-X section.")
            seen.add(section)
        previous = key
        if result["status"] == "FAIL":
            reason = result["path_status"]
            if reason == GEOMETRY_STATUS:
                removed.append(index+1)
                summary["removed"] += 1
            elif reason in UNSOLVED_STATUSES:
                unresolved.append(index+1)
                summary["unresolved"] += 1
            else:
                raise ValueError(f"Unknown fixed-X failure reason at row {index+1}: {reason!r}.")
            continue
        if result["status"] != "PASS":
            raise ValueError("Unknown fixed-X result.")
        item = copy.deepcopy(record)
        item["group_id"] = section
        item["stroke_id"] = section-1
        # The filtered pose list is authoritative; old raw interpolation
        # handles must not regenerate the deleted points or join sections.
        item.pop("_control_group_id", None)
        item.pop("_control_point_index", None)
        item["_is_control_point"] = False
        summary["passed"] += 1
        summary["corrected"] += int(bool(result["corrected"]))
        filtered.append(item)
    return filtered, groups, removed, unresolved
