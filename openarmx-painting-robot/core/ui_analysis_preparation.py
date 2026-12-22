"""Pure worker-side preparation; no Qt, VTK, ROS or motion execution."""

def prepare_fixed_x_records(records, unit):
    from core.conveyor_group_report import fixed_x_repeat_groups, route_signature
    from core.trajectory_reachability import fixed_x_hole_review
    groups = fixed_x_repeat_groups(records)
    if any(not bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0)) for r in records):
        raise ValueError("Use implicit spray-off transfers, not explicit OFF rows.")
    return records, fixed_x_hole_review(records, unit), any(count > 1 for count, _ in groups), route_signature(records)


def prepare_atx_report(operation, context, *args, **kwargs):
    """Compute report-only indexes from validated results, never from file extras."""
    from core.atx_catalogue import context_signature
    from core.atx_group_availability import group_availability
    from core.atx_route_draft import select_sampled_groups
    result = operation(*args, **kwargs)
    kwargs["progress_callback"]("[ATX] Preparing group availability and report…")
    availability = group_availability(result)
    selection = select_sampled_groups(result, availability=availability)
    return result, selection, availability, context_signature(*context)
