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
    from core.atx_group_availability import group_availability, selected_windows
    from core.atx_route_draft import select_sampled_groups
    result = operation(*args, **kwargs)
    kwargs["progress_callback"]("[ATX] Preparing group availability and report…")
    availability = group_availability(result)
    selection = select_sampled_groups(result, availability=availability,
                                      selected_windows=selected_windows(result), optimize_side=False)
    return result, selection, availability, context_signature(*context)

def prepare_side_optimization(result, availability, selected_windows, cancel_event, *, progress_callback, side_context=None):
    """Optimize only from the validated in-memory catalogue, without rerunning IK."""
    from core.atx_route_draft import select_sampled_groups
    from core.atx_side_surface import side_group_ids
    def stop():
        if cancel_event.is_set():
            raise RuntimeError("Side surface optimization cancelled.")
    stop()
    if not side_group_ids(result):
        raise ValueError("No side-surface groups in the ATX result.")
    progress_callback("[ATX] Connecting every side-stroke trial into one full-window spray-on route; checking individual conveyor arrivals…")
    selection = select_sampled_groups(result, availability=availability,
                                      selected_windows=selected_windows, optimize_side=True, stop=stop, side_context=side_context)
    stop()
    return selection
