"""Stationary-product analysis. No conveyor search, scene motion or execution."""
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import MAX_TILT_DEG, AIM_TOL_M, pose_geometry
from World_X_Search import hand_reach_bound

GEOMETRY_STATUS = "FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE"
UNSOLVED_STATUS = "FIXED_X_PATH_NOT_SOLVED"
ISOLATED_STATUS = "FIXED_X_ISOLATED_POINT"
MARGIN_M = .001  # conservative allowance for numerical/pose tolerances


def segment_distance(p, axis, lo, hi):
    """Minimum norm of p + a*axis over the closed interval."""
    a = np.clip(-float(p @ axis), lo, hi)
    return float(np.linalg.norm(p + a*axis))


def outside_geometry(target, reach, bounds, constraints):
    """Prove impossibility only outside a conservative URDF reach envelope.

    Include *all* permitted axial advancement, free roll and surface-preserving
    tilt, not just the original pose. An inside result is not an IK proof.
    """
    center, radius, axial = reach
    p = np.array([target.x, target.y, target.z])
    axis = Rotation.from_quat([target.qx,target.qy,target.qz,target.qw]).as_matrix()[:,2]
    cap = bounds.get(target.row_index, 0.)
    original = segment_distance(p-center-axial*axis, axis, 0., cap)
    if original <= radius + MARGIN_M:
        return False
    constraint = constraints.get(target.row_index)
    if constraint is None:  # includes hole method: no tilt or standoff correction
        return True
    surface, _ = pose_geometry(target, constraint)
    lo, hi = constraint.minimum_m+axial, constraint.maximum_m+axial
    # All allowed tilted wrist positions are contained within this expanded
    # axis-aligned segment envelope (triangle inequality).
    alternative = segment_distance(surface-center, axis, -hi, -lo)
    tilt_allowance = max(abs(lo), abs(hi))*2*math.sin(math.radians(MAX_TILT_DEG)/2)
    return alternative > radius + tilt_allowance + AIM_TOL_M + MARGIN_M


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


def try_local(node, current, targets):
    """Same existing collision-aware fast path and pose correction hierarchy."""
    for name, method in (
        ("fast_stroke", "CARTESIAN_COMPLETE"),
        ("constant_roll_stroke", "CARTESIAN_CONSTANT_ROLL_COMPLETE"),
        ("axial_stroke", "AXIAL_IK_CARTESIAN_COMPLETE"),
        ("standoff_stroke", "STANDOFF_CARTESIAN_COMPLETE"),
        ("graph_stroke", "DESCARTES_LADDER_COMPLETE"),
        ("surface_alternative_stroke", "SURFACE_ALTERNATIVE_COMPLETE"),
    ):
        node.check_stop()
        result = getattr(node, name)(current, targets)
        if result:
            return result, result[3] if len(result)>3 else method
    return None, UNSOLVED_STATUS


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
    next_id = 0
    all_ok = True
    extra_attempts = 16
    split_deadline = time.monotonic()+120.
    def record(targets, result, method):
        nonlocal current, next_id, all_ok
        node.check_stop()
        next_id += 1
        trajectory_start = len(node.trajectory_rows)
        node.record_stroke(targets, result, method)
        for row in (node.report_rows[-len(targets):] + node.reachability_rows[-len(targets):]
                    + node.trajectory_rows[trajectory_start:]):
            row["group_id"] = str(next_id)
        if result:
            current = result[0]
        else:
            all_ok = False
        node.get_logger().info(
            f"[FIXED X] Source group {targets[0].group_id}, rows "
            f"{targets[0].row_index}-{targets[-1].row_index}: {method}; output section {next_id}")
        node.save_checkpoint()

    def plan(targets):
        nonlocal extra_attempts
        node.check_stop()
        # A singleton does not define a painting stroke; don't certify a
        # stationary spray or fabricate a path to a neighboring point.
        if len(targets) == 1:
            record(targets, None, ISOLATED_STATUS)
            return
        result, method = try_local(node, current, targets)
        if result:
            record(targets, result, method)
        elif len(targets) >= 3 and extra_attempts >= 2 and time.monotonic() < split_deadline:
            extra_attempts -= 2
            pivot = max(2, len(targets)//2)
            plan(targets[:pivot])
            plan(targets[pivot:])
        else:
            record(targets, None, method)

    try:
        for stroke in strokes:
            node.check_stop()
            reject = lambda t: outside_geometry(t, reach, node.standoff_bounds,
                                                node.alternative_constraints)
            for failed, section in split_geometry(stroke, reject):
                if failed:
                    record(section, None, GEOMETRY_STATUS)
                else:
                    plan(section)
    except stopped_error:
        node.get_logger().info("[FIXED X] Stopped; original route will not be modified.")
        return False
    node.make_markers(node.selected_points)
    return all_ok
