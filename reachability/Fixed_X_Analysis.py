"""Stationary-product analysis. No conveyor search, scene motion or execution."""
import math
import time
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import MAX_TILT_DEG, AIM_TOL_M, pose_geometry
from World_X_Search import hand_reach_bound

GEOMETRY_STATUS = "FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE"
UNSOLVED_STATUS = "FIXED_X_PATH_NOT_SOLVED"
ISOLATED_STATUS = "FIXED_X_ISOLATED_POINT"
class AT3CandidateRejected(Exception):
    """An AT3 candidate cannot satisfy the existing complete-stroke contract."""


MARGIN_M = .001  # conservative allowance for numerical/pose tolerances


def segment_distance(p, axis, lo, hi):
    """Minimum norm of p + a*axis over the closed interval."""
    a = np.clip(-float(p @ axis), lo, hi)
    return float(np.linalg.norm(p + a*axis))


def geometry_diagnostics(target, reach, bounds, constraints, tilt_deg=MAX_TILT_DEG):
    """Conservative rejection proof and its measurable lower-bound distances."""
    center, radius, axial = reach
    p = np.array([target.x, target.y, target.z])
    axis = Rotation.from_quat([target.qx,target.qy,target.qz,target.qw]).as_matrix()[:,2]
    cap = float(bounds.get(target.row_index, 0.))
    if not np.all(np.isfinite(np.r_[center,radius,axial,p,axis,cap])) or radius < 0 or cap < 0:
        raise ValueError("Invalid geometric reach context; cannot reject waypoint")
    original = segment_distance(p-center-axial*axis, axis, 0., cap)
    limit = radius + MARGIN_M
    details = dict(row_index=int(target.row_index), source_group=str(target.group_id),
                   robot_position_m=p.tolist(), envelope_center_m=np.asarray(center).tolist(),
                   radius_mm=float(radius*1000), tolerance_mm=MARGIN_M*1000,
                   axial_offset_mm=float(axial*1000), max_advance_mm=cap*1000,
                   axial_min_distance_mm=original*1000, axial_limit_mm=limit*1000,
                   alternative_min_distance_mm=None, alternative_limit_mm=None,
                   tilt_allowance_mm=None, max_tilt_deg=0., aim_tolerance_mm=None,
                   outside=False, excess_lower_bound_mm=0.)
    if original <= limit:
        return details
    constraint = constraints.get(target.row_index)
    if constraint is None:
        details.update(outside=True,excess_lower_bound_mm=(original-limit)*1000,
                       reason="Outside reach envelope even with all allowed axial adjustment; no surface-preserving tilt constraint available.")
        return details
    surface, _ = pose_geometry(target, constraint)
    lo, hi = constraint.minimum_m+axial, constraint.maximum_m+axial
    if not np.all(np.isfinite(np.r_[surface,lo,hi])) or lo > hi:
        raise ValueError("Invalid surface correction interval; cannot reject waypoint")
    # All allowed tilted wrist positions are inside this expanded envelope.
    alternative = segment_distance(surface-center, axis, -hi, -lo)
    allowance = max(abs(lo), abs(hi))*2*math.sin(math.radians(tilt_deg)/2)
    alternative_limit=radius+allowance+AIM_TOL_M+MARGIN_M
    outside=alternative > alternative_limit
    details.update(alternative_min_distance_mm=alternative*1000,
                   alternative_limit_mm=alternative_limit*1000,
                   tilt_allowance_mm=allowance*1000, max_tilt_deg=tilt_deg,
                   aim_tolerance_mm=AIM_TOL_M*1000,
                   allowed_distance_min_mm=constraint.minimum_m*1000,
                   allowed_distance_max_mm=constraint.maximum_m*1000,
                   outside=bool(outside),
                   excess_lower_bound_mm=max(0.,min(original-limit,alternative-alternative_limit))*1000)
    if outside:
        details["reason"]="Outside both axial and conservative surface-preserving tilt envelopes."
    return details


def outside_geometry(target, reach, bounds, constraints):
    """Return True only if all permitted corrections are geometrically excluded."""
    return geometry_diagnostics(target,reach,bounds,constraints)["outside"]


def format_geometry_rejection(d):
    text=(f"[GEOMETRY REJECT] Group {d['source_group']} waypoint {d['row_index']}: "
          f"TCP robot XYZ (m)={d['robot_position_m']}; envelope center (m)={d['envelope_center_m']}; "
          f"URDF radius={d['radius_mm']:.3f} mm; axial tool offset={d['axial_offset_mm']:.3f} mm; "
          f"max forward adjustment={d['max_advance_mm']:.3f} mm; "
          f"minimum axial reach={d['axial_min_distance_mm']:.3f} mm vs limit={d['axial_limit_mm']:.3f} mm "
          f"(includes {d['tolerance_mm']:.3f} mm tolerance). ")
    if d["alternative_min_distance_mm"] is not None:
        text+=(f"Surface gap={d['allowed_distance_min_mm']:.3f}–{d['allowed_distance_max_mm']:.3f} mm; "
               f"tilt ≤{d['max_tilt_deg']:.1f}°: alternative minimum={d['alternative_min_distance_mm']:.3f} mm "
               f"vs expanded limit={d['alternative_limit_mm']:.3f} mm; ")
    else:
        text+="No surface-preserving tilt permitted for this row; "
    return text+f"outside by at least {d['excess_lower_bound_mm']:.3f} mm (envelope lower bound). {d['reason']}"


def split_geometry(targets, reject):
    """Yield contiguous sections, including rejected rows in source order."""
    section = []
    previous = None
    for target in targets:
        failed = reject(target)
        if section and failed != previous:
            yield previous, section
            section = []
        section.append(target)
        previous = failed
    if section:
        yield previous, section


def local_candidates(node, current, targets):
    """Same existing collision-aware fast path and pose correction hierarchy."""
    found_geometry=False
    for name, method in (
        ("fast_stroke", "CARTESIAN_COMPLETE"),
        ("constant_roll_stroke", "CARTESIAN_CONSTANT_ROLL_COMPLETE"),
        ("axial_stroke", "AXIAL_IK_CARTESIAN_COMPLETE"),
        ("standoff_stroke", "STANDOFF_CARTESIAN_COMPLETE"),
        ("graph_stroke", "DESCARTES_LADDER_COMPLETE"),
        ("surface_alternative_stroke", "SURFACE_ALTERNATIVE_COMPLETE"),
    ):
        node.check_stop()
        started = time.perf_counter()
        result = getattr(node, name)(current, targets)
        node.get_logger().info(
            f"[FIXED X TIMING] {name} rows {targets[0].row_index}-{targets[-1].row_index}: "
            f"{time.perf_counter()-started:.3f}s ({'PASS' if result else 'NO PATH'})")
        found_geometry=found_geometry or bool(result)
        yield result, result[3] if result and len(result)>3 else method
    extra=getattr(node,"fixed_x_dynamic_candidates",None)
    if found_geometry and extra is not None and (
            getattr(getattr(node,"args",None),"fixed_x_paint_speed_mm_s",None)==150. or
            getattr(getattr(node,"args",None),"fixed_x_min_paint_speed_mm_s",None) is not None):
        for result in extra(current,targets):
            yield result,result[3]


def try_local(node,current,targets):
    return next(((result,method) for result,method in local_candidates(node,current,targets)
                 if result),(None,UNSOLVED_STATUS))


def run_fixed_x(node, strokes, stopped_error):
    """Screen geometry, then validate contiguous runs; bounded local subdivision.

    Report one row per source point, never classify solver failure as geometric
    rejection. Accepted runs carry distinct group IDs in the report so export
    cannot reconnect a failed or independently planned section.
    """
    if node.world_x_context is None or node.conveyor_settings is not None:
        raise ValueError("Fixed-X analysis requires a stationary World X context")
    node.report_rows, node.trajectory_rows, node.reachability_rows = [], [], []
    node.processed_indices, node.selected_points = set(), []
    node.schedule_time = 0.
    node.save_checkpoint()
    current = node.current_state()
    node.axial_model = node.load_axial_model()
    reach = hand_reach_bound(node.axial_model)
    if not np.all(np.isfinite(np.r_[reach[0], reach[1:]])) or reach[1] < 0:
        raise ValueError("Invalid live robot geometry; no waypoints can be removed.")
    node.get_logger().info(f"[FIXED X] Stationary World X={node.world_x_context.current_x:.6f} m; no conveyor search")
    tilt_deg = getattr(getattr(node,"args",None),"fixed_x_max_tilt_deg",MAX_TILT_DEG)
    node.get_logger().info(f"[FIXED X] Approved spray-axis tilt limit: {tilt_deg:.1f} degrees")
    next_id = 0
    all_ok = True
    geometric_rejects = {}
    plan_sections = []
    plan_capture_error = None
    dynamics = []
    from Fixed_X_Candidates import read_cache,write_cache,remember,choose_certified,choose_bore_speed
    cache_path=getattr(getattr(node,"args",None),"fixed_x_candidate_cache",None)
    cache=read_cache(cache_path)
    configured_speed=getattr(getattr(node,"args",None),"fixed_x_paint_speed_mm_s",None)
    adaptive_range=getattr(getattr(node,"args",None),"fixed_x_min_paint_speed_mm_s",None) is not None
    adaptive=configured_speed==150. or adaptive_range
    complete_only=getattr(getattr(node,"args",None),"at3_complete_only",False)
    def reject_candidate(targets,reason):
        # AT3 is a complete-source-stroke search, not AT2's partial recovery.
        # No failed candidate is eligible for export or certification.
        node.check_stop()
        ids=[int(t.row_index) for t in targets]
        path=Path(str(node.args.report_csv)+".at3-rejection.json")
        path.write_text(json.dumps(dict(reason=str(reason),failed_indices=[i-1 for i in ids],
            input_count=sum(map(len,strokes)),pass_count=sum(len(s["source_rows"]) for s in plan_sections if max(s["source_rows"])<min(ids))),
            allow_nan=False),encoding="utf-8")
        raise AT3CandidateRejected(str(reason))

    def record(targets, result, method, *, prevalidated=False,dynamic_error=None,selected_speed=None):
        nonlocal current, next_id, all_ok, plan_capture_error
        node.check_stop()
        if complete_only and (not result or [t.row_index for t in targets]!=[t.row_index for t in stroke]):
            reject_candidate(targets,"Original continuous stroke cannot be preserved: "+str(method))
        next_id += 1
        # Dynamics failure never turns a geometrically solvable row into a
        # rejected waypoint. It only withholds the validated joint companion.
        if result and getattr(getattr(node,"args",None),"fixed_x_paint_speed_mm_s",None) is not None:
            if not prevalidated:
                if internal and not adaptive_range:
                    from itertools import chain
                    initial=(result,method)
                    result,method,dynamic_error,selected_speed=choose_bore_speed(
                        node,current,targets,lambda:chain([initial],local_candidates(node,current,targets)))
                else:
                    result, method, dynamic_error = node.fixed_x_dynamics(current,targets,result,method)
            if adaptive_range:
                selected_speed=None if dynamic_error else getattr(node,"_fixed_x_selected_speed_mm_s",None)
                if not dynamic_error and selected_speed is None:
                    dynamic_error="Missing certified AT2 speed"
            dynamics.append(dict(section=next_id,source_group=str(targets[0].group_id),
                source_rows=[t.row_index for t in targets],status="GEOMETRY_ONLY" if dynamic_error else "PREFLIGHT_PASSED",
                method=method,reason=dynamic_error,painting_speed_mm_s=(selected_speed if internal or adaptive_range else configured_speed),
                timing=getattr(node,"_fixed_x_timing_profile",None)))
            if dynamic_error:
                if complete_only:
                    reject_candidate(targets,dynamic_error)
                plan_capture_error = dynamic_error
                node.get_logger().info(f"[FIXED X DYNAMICS] Geometry retained; joint export blocked: {dynamic_error}")
        trajectory_start = len(node.trajectory_rows)
        node.record_stroke(targets, result, method)
        for row in (node.report_rows[-len(targets):] + node.reachability_rows[-len(targets):]
                    + node.trajectory_rows[trajectory_start:]):
            row["group_id"] = str(next_id)
        if result:
            # Optional companion data must never change geometric analysis results.
            if getattr(getattr(node, "args", None), "report_csv", None):
                try:
                    from Painting_Plan import capture_section
                    captured=capture_section(node, targets, result, next_id, method)
                    if (internal or adaptive_range) and selected_speed is not None:
                        captured["painting_speed_mm_s"]=selected_speed
                    timing=getattr(node,"_fixed_x_timing_profile",None)
                    if timing is not None:
                        captured["timing"]=timing
                    plan_sections.append(captured)
                    if adaptive and cache_path and dynamic_error is None:
                        remember(node,targets,captured,cache)
                except (ValueError, TypeError, AttributeError, IndexError, RuntimeError) as exc:
                    if complete_only:
                        reject_candidate(targets,str(exc))
                    plan_capture_error = str(exc)
            current = result[0]
        else:
            all_ok = False
        node.get_logger().info(
            f"[FIXED X] Source group {targets[0].group_id}, rows "
            f"{targets[0].row_index}-{targets[-1].row_index}: {method}; output section {next_id}")
        node.save_checkpoint()

    def subdivide(targets, depth, failure_method):
        if complete_only:
            reject_candidate(targets,"Full-stroke search exhausted; subdivision cannot satisfy AT3: "+str(failure_method))
        if len(targets) > 16:
            # Every window gets its own recovery opportunity. Do not repeat
            # the same full-stroke hierarchy before splitting it again.
            count = math.ceil(len(targets)/16)
            size, extra = divmod(len(targets),count)
            offset = 0
            node.get_logger().info(f"[FIXED X RESCUE] Retesting {len(targets)} rows in {count} balanced windows")
            for i in range(count):
                length = size + (i < extra)
                plan(targets[offset:offset+length], depth=0, allow_partition=False)
                offset += length
        elif len(targets) >= 4 and depth < 2:
            pivot = len(targets)//2
            plan(targets[:pivot], depth+1, False)
            plan(targets[pivot:], depth+1, False)
        else:
            record(targets, None, failure_method)

    def plan(targets, depth=0, allow_partition=True):
        node.check_stop()
        # A singleton does not define a painting stroke.
        if len(targets) == 1:
            record(targets, None, ISOLATED_STATUS)
            return
        if internal and configured_speed is not None and not adaptive_range:
            result,method,error,selected_speed=choose_bore_speed(
                node,current,targets,lambda:local_candidates(node,current,targets))
            if result:
                record(targets,result,method,prevalidated=True,dynamic_error=error,selected_speed=selected_speed)
                return
            method=UNSOLVED_STATUS
        elif adaptive:
            result,method,error=choose_certified(node,current,targets,local_candidates(node,current,targets),cache)
            if result:
                record(targets,result,method,prevalidated=True,dynamic_error=error)
                return
            method=UNSOLVED_STATUS
            # If no full-stroke geometry was returned, give side-only exact
            # continuation one opportunity before diagnostic partitioning.
            if len(targets)==len(stroke):
                from Fixed_X_Dynamics import recover_exact_side
                recovered=recover_exact_side(node,current,targets)
                if recovered:
                    record(targets,recovered,recovered[3],prevalidated=True)
                    return
            # A dense geometric candidate can fail before dynamics optimization
            # ever sees the complete original Hole stroke. Try a numerical seed
            # without admitting it as geometry, and require full live validation.
            if (len(targets)>=4 and len(targets)==len(stroke)
                    and not internal and adaptive_range
                    and node.args.fixed_x_min_paint_speed_mm_s==configured_speed
                    and all(t.row_index in getattr(node,"fixed_x_hole_rows",set())
                            and t.row_index not in node.alternative_constraints for t in targets)):
                from Fixed_X_Dynamics import recover_unplanned_hole
                recovered=recover_unplanned_hole(node,current,targets)
                if recovered:
                    record(targets,recovered,recovered[3],prevalidated=True)
                    return
        else:
            result, method = try_local(node, current, targets)
            if result:
                record(targets, result, method)
                return
        if len(targets)>16 and allow_partition and tilt_deg>MAX_TILT_DEG:
            started=time.perf_counter()
            parts=node.fixed_x_recovery_runs(current,targets)
            node.get_logger().info(f"[FIXED X TIMING] continuation partition: {time.perf_counter()-started:.3f}s")
            i=0
            neighbor=getattr(node,"fixed_x_neighbor_stroke",None)
            neighbor_iter=getattr(node,"fixed_x_neighbor_candidates",None)
            endpoint_iter=getattr(node,"fixed_x_endpoint_candidates",None)
            while i<len(parts):
                section,proposal=parts[i]
                # Before publishing a failed gap or splitting a known good
                # neighbor, try the contiguous combined stroke. No crossing a
                # different source group or a proven geometric rejection.
                if neighbor is not None:
                    end=i+1
                    gap_size=0 if proposal else len(section)
                    while end<len(parts) and not parts[end][1] and gap_size+len(parts[end][0])<=3:
                        gap_size+=len(parts[end][0])
                        end+=1
                    if 0<gap_size<=3 and end<len(parts) and parts[end][1]:
                        end+=1
                    if end>i+1:
                        combined=[t for rows,_ in parts[i:end] for t in rows]
                        anchors={t.row_index:z for rows,p in parts[i:end] if p
                                 for t,z in zip(rows,p)}
                        hints=[(p[0][1],False,anchors) if k==i and proposal else (p[-1][1],True,anchors)
                               for k,(_,p) in enumerate(parts[i:end],i) if p]
                        if hints and len(combined)<=80:
                            node.get_logger().info(f"[FIXED X RESCUE] Neighbor-seeded gap recovery rows "
                                                   f"{combined[0].row_index}-{combined[-1].row_index}")
                            recovered=None
                            try:
                                def candidates():
                                    # Leading endpoint recovery has its own budget and
                                    # keeps the successful suffix intact. Do not try it
                                    # on interior gaps or across source group boundaries.
                                    if (endpoint_iter is not None and i==0 and not proposal
                                            and (adaptive_range or configured_speed==150.)):
                                        try:
                                            yield from endpoint_iter(current,combined,anchors)
                                        except TimeoutError:
                                            node.get_logger().info("[FIXED X ENDPOINT] Search timed out; using existing gap recovery")
                                    if neighbor_iter is not None:
                                        yield from neighbor_iter(current,combined,hints)
                                    else:
                                        yield neighbor(current,combined,hints)
                                for trial in candidates():
                                    if not trial:
                                        continue
                                    prevalidated=False
                                    if getattr(getattr(node,"args",None),"fixed_x_paint_speed_mm_s",None) is not None:
                                        trial, _, error=node.fixed_x_dynamics(current,combined,trial,trial[3])
                                        if error:
                                            node.get_logger().info(f"[FIXED X RESCUE] Combined gap failed dynamics; trying another branch: {error}")
                                            continue
                                        prevalidated=True
                                    recovered=trial
                                    break
                            except TimeoutError:
                                node.get_logger().info("[FIXED X RESCUE] Neighbor search timed out; retaining original partition")
                            if recovered:
                                record(combined,recovered,recovered[3],prevalidated=prevalidated,
                                               selected_speed=configured_speed if internal and prevalidated else None)
                                i=end
                                continue
                i+=1
                node.check_stop()
                started=time.perf_counter()
                accepted=node.validate_fixed_x_recovery_run(current,proposal) if proposal else None
                if proposal:
                    node.get_logger().info(
                        f"[FIXED X TIMING] continuation live validation rows "
                        f"{section[0].row_index}-{section[-1].row_index}: "
                        f"{time.perf_counter()-started:.3f}s ({'PASS' if accepted else 'NO PATH'})")
                if accepted:
                    if adaptive:
                        from itertools import chain
                        result,method,error=choose_certified(node,current,section,
                            chain([(accepted,accepted[3])],local_candidates(node,current,section)),cache)
                        record(section,result,method,prevalidated=True,dynamic_error=error)
                    else:
                        record(section,accepted,accepted[3])
                elif len(parts)==1 and len(section)==len(targets):
                    # All full-stroke methods and this continuation have
                    # already been tried on the same input. Refine locally.
                    subdivide(section,depth,method)
                else:
                    plan(section,depth,False)
            return
        subdivide(targets,depth,method)

    try:
        for stroke in strokes:
            node.check_stop()
            bore_flags={t.row_index in getattr(node,"fixed_x_internal_rows",set()) for t in stroke}
            if len(bore_flags)>1:
                raise ValueError("Mixed internal/exterior stroke; separate the painting groups")
            internal=True in bore_flags
            if configured_speed is not None:
                node.args.fixed_x_paint_speed_mm_s=configured_speed
            adaptive=adaptive_range or (configured_speed==150. and not internal)
            def reject(t):
                node.check_stop()
                if t.row_index in getattr(node,"fixed_x_internal_rows",set()):
                    # Outside the frozen insertion-checked pose does not prove
                    # every other allowed bore tilt impossible; retain on failure.
                    return False
                diagnostic=geometry_diagnostics(t,reach,node.standoff_bounds,node.alternative_constraints,tilt_deg)
                if diagnostic["outside"]:
                    geometric_rejects[t.row_index]=diagnostic
                    node.get_logger().info(format_geometry_rejection(diagnostic))
                return diagnostic["outside"]
            sections=split_geometry(stroke,reject)
            if complete_only:
                sections=list(sections)
                rejected=[t for failed,section in sections if failed for t in section]
                if rejected:
                    reject_candidate(rejected,GEOMETRY_STATUS)
            for failed, section in sections:
                if failed:
                    record(section, None, GEOMETRY_STATUS)
                else:
                    plan(section)
    except AT3CandidateRejected as exc:
        node.get_logger().info(f"[AT3 EARLY REJECTION] {exc}")
        return False
    except stopped_error:
        node.get_logger().info("[FIXED X] Stopped; original route will not be modified.")
        return False
    finally:
        if configured_speed is not None:
            node.args.fixed_x_paint_speed_mm_s=configured_speed
        adaptive=configured_speed==150. or adaptive_range
    # Separate private diagnostic file: no change to the original CSV schema.
    if getattr(getattr(node,"args",None),"report_csv",None):
        path=Path(str(node.args.report_csv)+".geometry.json")
        path.write_text(json.dumps(geometric_rejects,allow_nan=False),encoding="utf-8")
        candidate_path = Path(str(node.args.report_csv)+".painting-plan.json")
        side_archives=getattr(node,"_side_exact_failure_archives",{})
        if side_archives and (plan_capture_error or not all_ok):
            rows,archive=max(side_archives.items(),key=lambda item:len(item[0]))
            plan_capture_error=(plan_capture_error or "Complete stationary side route not certified")+(
                f"; Full side source diagnostic ({len(rows)} rows): {archive}")
        if plan_capture_error or not plan_sections:
            candidate_path.unlink(missing_ok=True)
        if plan_sections and plan_capture_error is None:
            try:
                from Painting_Plan import write_candidate
                write_candidate(node, plan_sections, candidate_path)
            except (ValueError, TypeError, AttributeError, OSError, RuntimeError) as exc:
                candidate_path.unlink(missing_ok=True)
                plan_capture_error = str(exc)
        if not plan_sections and not plan_capture_error:
            plan_capture_error = "No complete joint section was captured"
        if plan_capture_error:
            node.get_logger().info(f"[PAINT PLAN] Candidate unavailable: {plan_capture_error}")
        if dynamics or plan_capture_error:
            Path(str(node.args.report_csv)+".dynamics.json").write_text(
                json.dumps(dict(speed_mm_s=getattr(node.args,"fixed_x_paint_speed_mm_s",None),
                                sections=dynamics, joint_candidate_error=plan_capture_error),
                           allow_nan=False),encoding="utf-8")
    if adaptive and cache_path:
        try:
            write_cache(cache_path,cache)
        except (OSError,ValueError,TypeError) as exc:
            node.get_logger().info(f"[FIXED X CACHE] Optional cache not saved: {exc}")
    node.make_markers(node.selected_points)
    return all_ok
