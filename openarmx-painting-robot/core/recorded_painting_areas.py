"""Logical side painting areas; internal timed stroke IDs remain independent."""
from collections import OrderedDict
from core.confirmed_world_x import BATCH, FIELD


def execution_group_id(row):
    return int(row.get("group_id",int(row.get("stroke_id",0))+1))


def recorded_areas(records):
    """Retain each side source group/batch as one user-facing painting area.

    Different catalogue batches are never coalesced solely on a reused source
    number. The first internal group is a stable, collision-free UI ID.
    """
    areas=OrderedDict()
    for row in records:
        if not bool(row.get("spray_on",True)):
            continue
        gid=execution_group_id(row)
        source=row.get("_atx_side_source_group")
        key=("side",str(row.get(BATCH,"")),int(source)) if source is not None else ("normal","",gid)
        area=areas.setdefault(key,dict(group_id=gid,side_source_group=int(source) if source is not None else None,
                                        member_ids=[],rows=[]))
        if gid not in area["member_ids"]:
            area["member_ids"].append(gid)
        area["rows"].append(row)
    return list(areas.values())


def area_member_ids(records, group_id):
    for area in recorded_areas(records):
        if area["group_id"]==group_id:
            return set(area["member_ids"])
    return {group_id}


def aggregate_area_metrics(records, metrics, *, conveyor_mm_s=None):
    """Sum already computed per-stroke distances/times, not bridge distances."""
    by_id={m["group_id"]:m for m in metrics}
    result=[]
    for area in recorded_areas(records):
        members=[by_id[g] for g in area["member_ids"] if g in by_id]
        if not members:
            continue
        if area["side_source_group"] is None:
            result.extend(members)
            continue
        rows=area["rows"]
        starts=[float(r.get("_atx_side_area_start_x_m",r[FIELD])) for r in rows if FIELD in r]
        ends=[float(r.get("_atx_side_area_end_x_m",r.get("_atx_end_x_m",r[FIELD]))) for r in rows if FIELD in r]
        duration=sum(m["duration_s"]*m["repeat_count"] for m in members)
        distance=sum(m["distance_mm"]*m["repeat_count"] for m in members)
        speeds=[m["atx_speed"] for m in members if m["atx_speed"] is not None]
        area_x=(min(starts),max(ends)) if starts and ends else None
        area_time=(1000.*(area_x[1]-area_x[0])/conveyor_mm_s
                   if area_x and conveyor_mm_s is not None and conveyor_mm_s>0 else None)
        result.append(dict(group_id=area["group_id"],side_source_group=area["side_source_group"],
            member_ids=tuple(area["member_ids"]),stroke_count=len(members),
            surface_group_ids=(area["side_source_group"],),
            surface_count=len({r.get("surface_id") for r in rows if r.get("surface_id") is not None}),
            draw_order=min(m["draw_order"] for m in members),distance_mm=distance,duration_s=duration,
            atx_speed=speeds[0] if speeds and max(speeds)-min(speeds)<1e-9 else None,
            speed_range=(min(speeds),max(speeds)) if speeds else None,
            area_x=area_x,area_time_s=area_time,
            area_average_speed_mm_s=(distance/area_time if area_time and area_time>0 else None),
            paint_average_speed_mm_s=(distance/duration if duration>0 else None),
            spray_off_time_s=(max(0.,area_time-duration) if area_time is not None else None),
            repeat_count=1,materialized_repeat_count=1))
    return result
