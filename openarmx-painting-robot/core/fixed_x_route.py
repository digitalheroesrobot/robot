"""Apply a stationary-analysis report without joining disconnected spray runs."""
from collections import Counter
import copy

GEOMETRY_STATUS = "FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE"
UNSOLVED_STATUSES = {"FIXED_X_PATH_NOT_SOLVED", "FIXED_X_ISOLATED_POINT"}


def filter_fixed_x_route(records, results):
    """Return filtered records and original-group diagnostics.

    Input records already contain corrected poses. Delete only proven geometric
    rejects. Preserve numerical failures and isolated points for reanalysis.
    A source stroke with unresolved points retains its contiguous runs for
    future planning; fully solved strokes preserve independently planned
    section IDs. Export must remain blocked while unresolved points exist.
    Never apply incomplete or unrecognized result reports.
    """
    if len(records) != len(results):
        raise ValueError("Fixed-X report must cover every input row.")
    filtered, groups, removed, unresolved = [], {}, [], []
    previous = None
    seen = set()
    unresolved_strokes = set()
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
                unresolved_strokes.add((source_group,int(record.get("stroke_id",0))))
            else:
                raise ValueError(f"Unknown fixed-X failure reason at row {index+1}: {reason!r}.")
            continue
        if result["status"] != "PASS":
            raise ValueError("Unknown fixed-X result.")
        summary["passed"] += 1
        summary["corrected"] += int(bool(result["corrected"]))

    # Keep adjacent original neighbors around a numerical failure so an
    # isolated retained sample can be retried as part of a painting stroke.
    # Never bridge across a geometrically removed point.
    previous_stroke = None
    section_id = None
    removed_set=set(removed)
    for index,(record,result) in enumerate(zip(records,results)):
        source_stroke=(int(record.get("group_id",1)),int(record.get("stroke_id",0)))
        if index+1 in removed_set:
            previous_stroke=None
            continue
        if source_stroke in unresolved_strokes:
            if source_stroke != previous_stroke:
                section_id=int(result["group_id"])
        else:
            section_id=int(result["group_id"])
        previous_stroke=source_stroke
        item=copy.deepcopy(record)
        item["group_id"]=section_id
        item["stroke_id"]=section_id-1
        if result["status"]=="FAIL":
            item["_reachability_status"]="UNRESOLVED"
        # Old control handles must not regenerate removed geometry.
        item.pop("_control_group_id",None)
        item.pop("_control_point_index",None)
        item["_is_control_point"]=False
        filtered.append(item)
    return filtered, groups, removed, unresolved
