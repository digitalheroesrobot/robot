#!/usr/bin/env python3
"""Analyse Trajectory-only backend; no robot execution.

Fast path: OMPL approach + MoveIt CartesianInterpolator for a complete stroke.
Fallback: bounded Descartes-style search of tool-axis rolls, with Cartesian
connections and actual returned joint configurations. No XYZ displacement is
introduced: painting surface targets and standoff remain unchanged.
"""
import copy
import csv
import math
import os
import sys
import time

import rclpy
from moveit_msgs.srv import GetCartesianPath

from Descartes_Search import search_ladder, split_strokes
from Reachability_Search import (
    SequentialPathBuilder, LEFT_JOINTS, TCP_LINK, GROUP_NAME,
    load_targets, parse_args, pose_for, quaternion_multiply,
    normalize_quaternion, left_positions, set_left_positions, state_joint_map,
)


class AnalysisStopped(Exception):
    pass


def pose_with_roll(target, roll):
    xyz = (target.x, target.y, target.z)
    q = (target.qx, target.qy, target.qz, target.qw)
    angle = math.radians(roll) / 2.0
    return xyz, normalize_quaternion(*quaternion_multiply(
        q, (0.0, 0.0, math.sin(angle), math.cos(angle))
    ))


class CartesianAnalysis(SequentialPathBuilder):
    # Conservative analysis settings; not controller or hardware limits.
    CARTESIAN_STEP_M = 0.005
    MAX_CARTESIAN_JUMP_RAD = math.radians(15.0)
    BEAM_WIDTH = 4

    def __init__(self, args):
        super().__init__(args)
        self.cartesian_metrics = {"calls": 0, "total_s": 0.0, "max_s": 0.0}
        self.cartesian = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        if not self.cartesian.wait_for_service(timeout_sec=30.0):
            raise RuntimeError("MoveIt Cartesian service unavailable: /compute_cartesian_path")

    def _record_cartesian_metric(self, elapsed):
        metric = getattr(self, "cartesian_metrics", None)
        if metric is not None:
            metric["calls"] += 1
            metric["total_s"] += elapsed
            metric["max_s"] = max(metric["max_s"], elapsed)

    def log_performance_summary(self):
        super().log_performance_summary()
        metric = self.cartesian_metrics
        self.get_logger().info(
            f"Cartesian service (included in Other ROS services): calls={metric['calls']}, "
            f"total={metric['total_s']:.3f}s, max={metric['max_s']:.3f}s"
        )

    def check_stop(self):
        if self.args.stop_file and os.path.exists(self.args.stop_file):
            raise AnalysisStopped()

    @staticmethod
    def end_state(start, trajectory):
        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)
        if not jt.points or any(name not in names for name in LEFT_JOINTS):
            raise ValueError("Incomplete MoveIt joint trajectory")
        positions = [jt.points[-1].positions[names.index(name)] for name in LEFT_JOINTS]
        if not all(math.isfinite(x) for x in positions):
            raise ValueError("Non-finite MoveIt joint state")
        return set_left_positions(start, positions)

    def cartesian_path(self, start, targets_and_poses):
        self.check_stop()
        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.frame
        request.header.stamp = self.get_clock().now().to_msg()
        request.start_state = copy.deepcopy(start)
        request.start_state.is_diff = False
        request.group_name = GROUP_NAME
        request.link_name = TCP_LINK
        request.waypoints = [pose_for(t, xyz, q, self.args.frame).pose
                             for t, xyz, q in targets_and_poses]
        request.max_step = self.CARTESIAN_STEP_M
        request.jump_threshold = 2.0
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = float(self.args.velocity_scaling)
        request.max_acceleration_scaling_factor = float(self.args.acceleration_scaling)
        # Some Humble message versions also expose absolute jump thresholds.
        if hasattr(request, "revolute_jump_threshold"):
            request.revolute_jump_threshold = self.MAX_CARTESIAN_JUMP_RAD
        started = time.perf_counter()
        try:
            response = self.call(self.cartesian, request, timeout=self.args.plan_timeout)
        finally:
            self._record_cartesian_metric(time.perf_counter() - started)
        self.check_stop()
        if (response.error_code.val != 1 or not math.isfinite(response.fraction)
                or response.fraction < 1.0 - 1e-8):
            return None
        trajectory = response.solution
        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)
        if not jt.points or any(name not in names for name in LEFT_JOINTS):
            return None
        indices = [names.index(name) for name in LEFT_JOINTS]
        previous = left_positions(start)
        # Explicit absolute jump check complements MoveIt's relative check.
        for point in jt.points:
            current = [point.positions[i] for i in indices]
            if (not all(math.isfinite(x) for x in current)
                    or any(abs(a - b) > self.MAX_CARTESIAN_JUMP_RAD
                           for a, b in zip(previous, current))):
                return None
            previous = current
        return self.end_state(start, trajectory), trajectory

    def approach(self, start, target, xyz, q):
        """OMPL is used only for spray-off approach/transfer motion."""
        self.check_stop()
        solution, _ = self.solve_ik(start, target, xyz, q)
        self.check_stop()
        if solution is None:
            return None
        joints = state_joint_map(solution)
        if any(name not in joints or not math.isfinite(joints[name]) for name in LEFT_JOINTS):
            return None
        goal = set_left_positions(start, [joints[name] for name in LEFT_JOINTS])
        valid, _ = self.state_valid(goal)
        if not valid:
            return None
        # Avoid a needless OMPL call for an exactly matching state.
        if max(abs(a-b) for a,b in zip(left_positions(start), left_positions(goal))) < 1e-8:
            return start, []
        self.check_stop()
        trajectory, _ = self.plan_segment(start, goal)
        self.check_stop()
        if trajectory is None:
            return None
        valid, _, _ = self.validate_trajectory(start, trajectory)
        self.check_stop()
        if not valid:
            return None
        return self.end_state(start, trajectory), [(start, trajectory, target)]

    def fast_stroke(self, start, targets):
        poses = [(t, *pose_with_roll(t, 0.0)) for t in targets]
        approach = self.approach(start, *poses[0])
        if approach is None:
            return None
        state, segments = approach
        result = self.cartesian_path(state, poses)
        if result is None:
            return None
        end, trajectory = result
        return end, segments + [(state, trajectory, targets[-1])], [0.0] * len(targets)

    def graph_stroke(self, start, targets):
        def connect(parent, target, roll, first):
            xyz, q = pose_with_roll(target, roll)
            state = parent.state
            segments = []
            if first:
                approach = self.approach(state, target, xyz, q)
                if approach is None:
                    return None
                state, segments = approach
            result = self.cartesian_path(state, [(target, xyz, q)])
            if result is None:
                return None
            end, trajectory = result
            return end, segments + [(state, trajectory, target)]

        paths = search_ladder(
            targets, start, connect, left_positions,
            beam_width=self.BEAM_WIDTH,
            roll_limit=self.args.orientation_limit_deg,
            roll_step=self.args.orientation_step_deg,
            max_candidates=self.args.max_candidates,
            stop=self.check_stop,
        )
        for path in paths:
            segments = [segment for node in path for segment in node.payload]
            result = path[-1].state, segments, [node.roll for node in path]
            # Check selected edges at the existing stricter collision sampling
            # resolution; don't repeat remote collision checks for every candidate.
            if self.validate_selected(segments):
                return result
        return None

    def validate_selected(self, segments):
        for start, trajectory, _ in segments:
            self.check_stop()
            valid, _, _ = self.validate_trajectory(start, trajectory)
            self.check_stop()
            if not valid:
                return False
        return True

    def append_trajectory(self, segments):
        """Preserve legacy joint CSV schema; retain MoveIt timing for diagnostics."""
        elapsed = self.schedule_time
        for _, trajectory, target in segments:
            jt = trajectory.joint_trajectory
            indices = [list(jt.joint_names).index(name) for name in LEFT_JOINTS]
            previous = 0.0
            for index, point in enumerate(jt.points):
                t = float(point.time_from_start.sec) + point.time_from_start.nanosec * 1e-9
                if not math.isfinite(t) or t < previous:
                    raise ValueError("Invalid MoveIt trajectory timing")
                row = dict(group_id=target.group_id, source_t=target.t,
                           waypoint_index=target.row_index, segment_point=index,
                           time_from_start=elapsed + t, time_from_previous=t - previous)
                for name, joint_index in zip(LEFT_JOINTS, indices):
                    row[name] = point.positions[joint_index]
                    row[name + "_velocity"] = (point.velocities[joint_index]
                                               if len(point.velocities) > joint_index else "")
                self.trajectory_rows.append(row)
                previous = t
            elapsed += previous
        self.schedule_time = elapsed

    def record_stroke(self, targets, result, method):
        rolls = result[2] if result else [None] * len(targets)
        if result:
            self.append_trajectory(result[1])
        for target, roll in zip(targets, rolls):
            ok = roll is not None
            xyz, q = pose_with_roll(target, roll if ok else 0.0)
            label = ("original" if abs(roll) < 1e-8 else f"tcp_z_rotation_{roll:.1f}") if ok else ""
            row = dict(row_index=target.row_index, t=target.t, group_id=target.group_id,
                       original_x=target.x, original_y=target.y, original_z=target.z,
                       candidate=label, result="PASS" if ok else "FAIL",
                       ik_status="PASS" if ok else "STROKE_NOT_SOLVED",
                       path_status=method, requested_arrival_time=target.t,
                       time_status="MOVEIT_TIMING_NOT_PAINT_SPEED" if ok else "NOT_PLANNED")
            if ok:
                row.update(zip(("selected_x","selected_y","selected_z","selected_qx",
                                "selected_qy","selected_qz","selected_qw"), (*xyz,*q)))
                self.selected_points.append(xyz)
            self.report_rows.append(row)
            self.reachability_rows.append(dict(t=target.t, x=xyz[0], y=xyz[1], z=xyz[2],
                                          qx=q[0], qy=q[1], qz=q[2], qw=q[3],
                                          group_id=target.group_id,
                                          candidate_id=1 if ok and abs(roll)<1e-8 else 2 if ok else 3))
            self.processed_indices.add(target.row_index)

    def run_strokes(self, strokes):
        self.report_rows, self.trajectory_rows, self.reachability_rows = [], [], []
        self.processed_indices, self.selected_points = set(), []
        self.schedule_time = 0.0
        self.save_checkpoint()
        current = self.current_state()
        all_ok = True
        for index, targets in enumerate(strokes, 1):
            try:
                self.check_stop()
                self.get_logger().info(f"Stroke {index}/{len(strokes)}: {len(targets)} targets; Cartesian fast path")
                result = self.fast_stroke(current, targets)
                if result and not self.validate_selected(result[1]):
                    result = None
                method = "CARTESIAN_COMPLETE"
                if not result:
                    self.get_logger().info("Fast path failed; searching tool-roll ladder")
                    result = self.graph_stroke(current, targets)
                    method = "DESCARTES_LADDER_COMPLETE" if result else "NO_COMPLETE_STROKE_PATH"
                self.check_stop()
            except AnalysisStopped:
                self.get_logger().info("Analysis stopped; incomplete stroke left unclassified.")
                self.save_checkpoint()
                return False
            self.record_stroke(targets, result, method)
            if result:
                current = result[0]
            else:
                all_ok = False
                # Never bridge an unresolved gap with a spray-on path.
                # The next independent stroke may attempt a spray-off approach.
            self.save_checkpoint()
            self.get_logger().info(f"Stroke {index}: {method}")
        self.make_markers(self.selected_points)
        return all_ok


def main():
    args = parse_args()
    if args.resume:
        raise ValueError("Cartesian analysis only supports fresh runs; legacy resume is unchanged")
    targets = load_targets(args.input_csv)
    if not targets:
        raise ValueError("No TCP targets")
    with open(args.input_csv, newline="", encoding="utf-8-sig") as stream:
        stroke_ids = [row.get("stroke_id", row["group_id"]) for row in csv.DictReader(stream)]
    strokes = split_strokes(targets, stroke_ids)
    rclpy.init()
    node = None
    try:
        node = CartesianAnalysis(args)
        return 0 if node.run_strokes(strokes) else 2
    finally:
        if node is not None:
            node.log_performance_summary()
            node.save_checkpoint()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
