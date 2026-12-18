#!/usr/bin/env python3
"""Analyse Trajectory-only backend; no robot execution.

Fast path: OMPL approach + MoveIt CartesianInterpolator for a complete stroke.
Fallback: whole-stroke tool-roll trials, then a bounded Descartes-style
IK candidate search followed by full Cartesian path validation. Bounded standoff
and spray-axis changes are only tried after exact Cartesian methods fail.
An axial IK candidate generator uses the live robot URDF to solve the free
roll directly, before trying the slower discrete ROS IK ladder.
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
import time

import rclpy
from moveit_msgs.srv import GetCartesianPath

from Descartes_Search import roll_candidates, search_ladder, split_strokes
from Reachability_Search import (
    SequentialPathBuilder, LEFT_JOINTS, TCP_LINK, GROUP_NAME,
    load_targets, parse_args, pose_for, quaternion_multiply,
    normalize_quaternion, left_positions, set_left_positions, state_joint_map,
)


class AnalysisStopped(Exception):
    pass


class LadderBudgetExceeded(Exception):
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
    BEAM_WIDTH = 6
    MAX_GRAPH_FINALISTS = 4
    ROS_LADDER_TIME_BUDGET_S = 15.0

    def __init__(self, args):
        super().__init__(args)
        self.cartesian_metrics = {"calls": 0, "total_s": 0.0, "max_s": 0.0}
        self.analysis_failures = {}
        self.last_cartesian_detail = "not attempted"
        self.last_failure_reason = "none"
        self.axial_model = None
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
        self.get_logger().info(f"Analysis rejection counters: {self.analysis_failures}")

    def note_failure(self, reason):
        self.last_failure_reason = reason
        counts = getattr(self, "analysis_failures", None)
        if counts is not None:
            counts[reason] = counts.get(reason, 0) + 1

    def cartesian_rejected(self, reason, detail):
        self.note_failure(reason)
        self.last_cartesian_detail = f"{reason}: {detail}"
        return None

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

    def cartesian_path(self, start, targets_and_poses, *, max_step=None, recovery_scaling=False):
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
        request.max_step = self.CARTESIAN_STEP_M if max_step is None else float(max_step)
        request.jump_threshold = 0.0  # relative jump filtering can reject smooth unequal steps
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = float(self.args.velocity_scaling)
        request.max_acceleration_scaling_factor = float(self.args.acceleration_scaling)
        if recovery_scaling:
            request.max_velocity_scaling_factor = min(request.max_velocity_scaling_factor, .30)
            request.max_acceleration_scaling_factor = min(request.max_acceleration_scaling_factor, .10)
        # Some Humble message versions also expose absolute jump thresholds.
        if hasattr(request, "revolute_jump_threshold"):
            request.revolute_jump_threshold = self.MAX_CARTESIAN_JUMP_RAD
        started = time.perf_counter()
        try:
            response = self.call(self.cartesian, request, timeout=self.args.plan_timeout)
        finally:
            self._record_cartesian_metric(time.perf_counter() - started)
        self.check_stop()
        fraction = float(response.fraction)
        error = int(response.error_code.val)
        detail = f"fraction={fraction:.6f}, error_code={error}, requested={len(targets_and_poses)}"
        if error != 1:
            return self.cartesian_rejected("MOVEIT_ERROR", detail)
        if not math.isfinite(fraction) or fraction < 1.0 - 1e-8:
            return self.cartesian_rejected("PARTIAL_CARTESIAN", detail)
        trajectory = response.solution
        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)
        if not jt.points or any(name not in names for name in LEFT_JOINTS):
            return self.cartesian_rejected("INVALID_JOINT_TRAJECTORY", detail)
        indices = [names.index(name) for name in LEFT_JOINTS]
        previous = left_positions(start)
        # Explicit absolute jump check complements MoveIt's relative check.
        for sample_index, point in enumerate(jt.points):
            if len(point.positions) != len(names):
                return self.cartesian_rejected("INVALID_JOINT_TRAJECTORY", detail)
            current = [point.positions[i] for i in indices]
            if not all(math.isfinite(x) for x in current):
                return self.cartesian_rejected("NONFINITE_JOINT", detail)
            differences = [abs(a-b) for a,b in zip(previous,current)]
            largest = max(differences)
            if largest > self.MAX_CARTESIAN_JUMP_RAD:
                joint = LEFT_JOINTS[differences.index(largest)]
                return self.cartesian_rejected(
                    "OUTPUT_SAMPLE_JUMP",
                    f"{detail}, sample={sample_index}, joint={joint}, delta_deg={math.degrees(largest):.3f}"
                )
            previous = current
        self.last_cartesian_detail = f"COMPLETE: {detail}, returned_samples={len(jt.points)}"
        return self.end_state(start, trajectory), trajectory

    def ik_goal(self, seed, target, xyz, q):
        """Cheap candidate screening only; never treated as a path solution."""
        self.check_stop()
        solution, status = self.solve_ik(seed, target, xyz, q)
        self.check_stop()
        if solution is None:
            self.note_failure(str(status))
            return None
        joints = state_joint_map(solution)
        if any(name not in joints or not math.isfinite(joints[name]) for name in LEFT_JOINTS):
            self.note_failure("INVALID_IK_STATE")
            return None
        goal = set_left_positions(seed, [joints[name] for name in LEFT_JOINTS])
        valid, _ = self.state_valid(goal)
        if not valid:
            self.note_failure("IK_STATE_INVALID")
            return None
        return goal

    def approach_goal(self, start, goal, target):
        """OMPL only for the spray-off transfer to a selected starting configuration."""
        self.check_stop()
        if max(abs(a-b) for a,b in zip(left_positions(start), left_positions(goal))) < 1e-8:
            return start, []
        trajectory, status = self.plan_segment(start, goal)
        self.check_stop()
        if trajectory is None:
            self.note_failure(str(status))
            return None
        valid, _, status = self.validate_trajectory(start, trajectory)
        self.check_stop()
        if not valid:
            self.note_failure(f"APPROACH_{status}")
            return None
        return self.end_state(start, trajectory), [(start, trajectory, target)]

    def approach(self, start, target, xyz, q):
        goal = self.ik_goal(start, target, xyz, q)
        return None if goal is None else self.approach_goal(start, goal, target)

    def plan_full_stroke(self, start, targets, rolls, start_goal=None):
        """A candidate is accepted only after one complete collision-aware Cartesian plan."""
        if len(targets) != len(rolls) or not targets:
            raise ValueError("Stroke target/roll mismatch")
        poses = [(t, *pose_with_roll(t, roll)) for t, roll in zip(targets, rolls)]
        approach = (self.approach(start, *poses[0]) if start_goal is None
                    else self.approach_goal(start, start_goal, targets[0]))
        if approach is None:
            self.get_logger().info(
                f"Full-stroke attempt: first_roll={rolls[0]:.1f}, approach failed: {self.last_failure_reason}"
            )
            return None
        state, segments = approach
        result = self.cartesian_path(state, poses)
        self.get_logger().info(
            f"Full-stroke attempt: rows={targets[0].row_index}-{targets[-1].row_index}, "
            f"first_roll={rolls[0]:.1f}, last_roll={rolls[-1]:.1f}, "
            f"{self.last_cartesian_detail}"
        )
        if result is None:
            return None
        end, trajectory = result
        # Approach already independently validated. Recheck the returned
        # painting trajectory after MoveIt's interpolation/time parameterization.
        painting = [(state, trajectory, targets[-1])]
        if not self.validate_selected(painting):
            self.note_failure("FINAL_CARTESIAN_VALIDATION_FAILED")
            return None
        return end, segments + painting, rolls

    def fast_stroke(self, start, targets):
        return self.plan_full_stroke(start, targets, [0.0] * len(targets))

    def constant_roll_stroke(self, start, targets):
        """Test coherent rolls over the entire stroke before per-point optimization."""
        limit = self.args.orientation_limit_deg
        step = self.args.orientation_step_deg
        candidates = roll_candidates(0.0, limit, step)
        # Coarse full-stroke hypotheses first, finer values next; all remain
        # within the original user-configured axial rotation range.
        candidates = [roll for roll in candidates if abs(roll) > 1e-8]
        candidates.sort(key=lambda roll: (abs(roll) % 45.0 > 1e-8, abs(roll)))
        for roll in candidates[:self.args.max_candidates]:
            self.check_stop()
            result = self.plan_full_stroke(start, targets, [roll] * len(targets))
            if result is not None:
                return result
        return None

    def load_axial_model(self):
        """Read the actual MoveIt model; never substitute offline dimensions."""
        from rcl_interfaces.srv import GetParameters
        from Axial_IK import AxialIK
        req = GetParameters.Request()
        req.names = ["robot_description"]
        response = self.call(self.move_group_param_client, req, timeout=10.0)
        if len(response.values) != 1 or not response.values[0].string_value:
            raise ValueError("move_group robot_description unavailable")
        return AxialIK(response.values[0].string_value, self.args.frame, TCP_LINK, LEFT_JOINTS)

    def axial_stroke(self, start, targets):
        """Find continuous roll and redundant joint configurations locally.
        The result is only a hypothesis until MoveIt validates the full path.
        """
        try:
            if self.axial_model is None:
                self.axial_model = self.load_axial_model()
        except (ImportError, ValueError, RuntimeError, TimeoutError, KeyError) as exc:
            self.get_logger().warning(f"Axial IK unavailable: {exc}; using ROS IK ladder")
            return None
        began = time.perf_counter()
        def valid(q):
            self.check_stop()
            good, _ = self.state_valid(set_left_positions(start, [float(x) for x in q]))
            return good
        paths = self.axial_model.candidates(
            targets, left_positions(start),
            count=max(2, min(24, self.args.max_candidates)),
            roll_limit=self.args.orientation_limit_deg,
            jump_limit=self.MAX_CARTESIAN_JUMP_RAD, stop=self.check_stop,
            valid=valid, log=self.get_logger().info,
        )
        self.get_logger().info(f"Axial IK search: {len(paths)} complete collision-checked "
                               f"hypotheses in {time.perf_counter()-began:.3f}s")
        for i, path in enumerate(paths[:self.MAX_GRAPH_FINALISTS], 1):
            self.check_stop()
            max_jump = max((max(abs(float(a-b)) for a,b in zip(p[0],q[0]))
                            for p,q in zip(path,path[1:])), default=0.)
            self.get_logger().info(
                f"Axial hypothesis {i}: max_joint_step_deg={math.degrees(max_jump):.3f}, "
                f"max_xyz_error_mm={max(x[2] for x in path)*1000:.6f}")
            result = self.plan_full_stroke(
                start, targets, [float(x[1]) for x in path],
                start_goal=set_left_positions(start, [float(x) for x in path[0][0]]))
            if result is not None:
                return result
        # MoveIt may choose a different redundant branch when re-solving
        # the same poses. Preserve the selected joint path if its geometry
        # and every dense sample pass independent checks instead.
        for i, path in enumerate(paths[:self.MAX_GRAPH_FINALISTS], 1):
            result = self.sampled_axial_stroke(start, targets, path)
            if result is not None:
                self.get_logger().info(f"Axial hypothesis {i}: sampled graph path complete (analysis only)")
                return result
        self.note_failure("NO_VALIDATED_AXIAL_PATH")
        return None

    def standoff_stroke(self, start, targets):
        """Try coherent axial advance only within every point's recorded budget."""
        from Standoff_Search import offset_candidates, shifted_targets, probe_indices
        bounds = getattr(self, "standoff_bounds", {})
        limit = min((bounds.get(t.row_index, 0.0) for t in targets), default=0.0)
        if limit <= 1e-8 or self.axial_model is None:
            self.get_logger().info("Standoff fallback unavailable: no positive common distance budget or no axial model")
            return None
        self.get_logger().info(f"Standoff fallback: maximum common advance={limit*1000:.3f}mm; minimum working distance=max(50mm,60%)")
        began = time.monotonic()
        model = self.axial_model
        from scipy.spatial.transform import Rotation
        import numpy as np
        # Extra deterministic seeds prevent the sparse screening heuristic
        # from confusing a seed-specific IK failure with lack of a solution.
        seeds = list(model.seeds(left_positions(start), 32))
        seeds += list(np.random.default_rng(4).uniform(model.lower, model.upper, size=(18,len(LEFT_JOINTS))))
        for offset in offset_candidates(limit):
            self.check_stop()
            if time.monotonic()-began > 25.0:
                self.note_failure("STANDOFF_SEARCH_BUDGET_EXCEEDED")
                break
            shifted = shifted_targets(targets, offset)
            # Sparse geometric probes are only a search heuristic. They
            # never establish reachability; full candidate and MoveIt checks do.
            feasible = True
            previous = None
            for i in probe_indices(len(shifted)):
                self.check_stop()
                t = shifted[i]
                p = np.array([t.x,t.y,t.z])
                r = Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix()
                sol = None
                for seed in ([previous] if previous is not None else []) + seeds:
                    self.check_stop()
                    sol = model.solve(p,r,seed)
                    if sol is not None and abs(sol[1]) <= self.args.orientation_limit_deg + 1e-6:
                        previous = sol[0]
                        break
                    sol = None
                if sol is None:
                    self.get_logger().info(f"Standoff probe {offset*1000:.3f}mm: no solution at CSV row {t.row_index}")
                    feasible = False
                    break
            if not feasible:
                continue
            self.get_logger().info(f"Standoff advance {offset*1000:.3f}mm: testing full stroke")
            result = self.axial_stroke(start, shifted)
            if result is not None:
                method = ("STANDOFF_AXIAL_GRAPH_SAMPLED_COMPLETE" if len(result)>3
                          else "STANDOFF_AXIAL_IK_CARTESIAN_COMPLETE")
                return (*result[:3], method, shifted)
        self.note_failure("NO_VALIDATED_STANDOFF_PATH")
        return None

    def preview_trajectory(self, joint_samples, intervals):
        """Velocity-bounded preview timestamps only; NOT controller timing."""
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        trajectory = RobotTrajectory()
        trajectory.joint_trajectory.joint_names = list(LEFT_JOINTS)
        previous = None
        elapsed_ns = 0
        for q, requested_dt in zip(joint_samples, intervals):
            positions = [float(x) for x in q]
            point = JointTrajectoryPoint()
            point.positions = positions
            if previous is not None:
                min_dt = max(abs(a-b)/(self.joint_velocity_limits[name]*self.args.velocity_scaling)
                             for name,a,b in zip(LEFT_JOINTS,previous,positions))
                elapsed_ns += max(1, math.ceil(max(min_dt, requested_dt, .001)*1e9))
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(elapsed_ns, 10**9)
            trajectory.joint_trajectory.points.append(point)
            previous = positions
        return trajectory

    def sampled_axial_stroke(self, start, targets, path):
        """Validate the selected Descartes-style joint path, not a fresh IK path.
        A pass here is a geometric/collision analysis result, not execution
        approval or acceleration/time parameterization.
        """
        samples = self.axial_model.checked_samples(targets, path, stop=self.check_stop)
        if samples is None:
            self.note_failure("AXIAL_CARTESIAN_GEOMETRY")
            return None
        self.get_logger().info(f"Axial graph geometry: {len(samples)} samples, "
                               "position tolerance=0.1mm, orientation tolerance=0.1deg")
        # Collision-check dense geometry samples using the live scene.
        for _, _, q in samples:
            self.check_stop()
            good, _ = self.state_valid(set_left_positions(start, [float(x) for x in q]))
            if not good:
                self.note_failure("AXIAL_GRAPH_COLLISION")
                return None
        goal = set_left_positions(start, [float(x) for x in path[0][0]])
        approach = self.approach_goal(start, goal, targets[0])
        if approach is None:
            return None
        state, segments = approach
        # OMPL's goal tolerance can leave a small residual. Close that gap
        # with a separately collision-checked spray-off transfer.
        a = left_positions(state)
        b = left_positions(goal)
        delta = max(abs(x-y) for x,y in zip(a,b))
        if delta > self.MAX_CARTESIAN_JUMP_RAD:
            self.note_failure("AXIAL_APPROACH_ENDPOINT_MISMATCH")
            return None
        if delta > 1e-9:
            n = max(1, math.ceil(delta/math.radians(.25)))
            bridge = [[x+(y-x)*i/n for x,y in zip(a,b)] for i in range(n+1)]
            for q in bridge:
                self.check_stop()
                good, _ = self.state_valid(set_left_positions(start, q))
                if not good:
                    self.note_failure("AXIAL_APPROACH_BRIDGE_COLLISION")
                    return None
            trajectory = self.preview_trajectory(bridge, [0.]*len(bridge))
            segments.append((state, trajectory, targets[0]))
            state = goal
        # Preserve original CSV relative time as a lower bound only.
        # Segment speed/acceleration constraints need proper retiming before execution.
        times = [0.]
        previous_t = float(targets[0].t)
        for index,alpha,_ in samples[1:]:
            t = float(targets[index-1].t) + alpha*(float(targets[index].t)-float(targets[index-1].t))
            times.append(max(0.,t-previous_t))
            previous_t = t
        trajectory = self.preview_trajectory([q for _,_,q in samples], times)
        painting = [(state, trajectory, targets[-1])]
        if not self.validate_selected(painting):
            self.note_failure("AXIAL_GRAPH_FINAL_VALIDATION")
            return None
        return self.end_state(state, trajectory), segments + painting, [float(x[1]) for x in path], "AXIAL_GRAPH_SAMPLED_COMPLETE"

    def graph_stroke(self, start, targets):
        deadline = time.monotonic() + self.ROS_LADDER_TIME_BUDGET_S
        def connect(parent, target, roll, first):
            if time.monotonic() >= deadline:
                raise LadderBudgetExceeded()
            xyz, q = pose_with_roll(target, roll)
            goal = self.ik_goal(parent.state, target, xyz, q)
            if goal is None:
                return None
            # Only a heuristic edge: joint travel contributes to ladder cost.
            # Full Cartesian connectivity is checked below, not inferred from IK.
            return goal, None

        def report_layer(index, calls, accepted):
            if index == 0 or (index+1) % 10 == 0 or accepted == 0 or index+1 == len(targets):
                self.get_logger().info(
                    f"IK ladder layer {index+1}/{len(targets)} (CSV row {targets[index].row_index}): "
                    f"candidates={calls}, valid={accepted}"
                )

        try:
            paths = search_ladder(
                targets, start, connect, left_positions,
                beam_width=self.BEAM_WIDTH,
                roll_limit=self.args.orientation_limit_deg,
                roll_step=self.args.orientation_step_deg,
                max_candidates=self.args.max_candidates,
                stop=self.check_stop,
                exhaustive_first=True,
                continuity_first=True,
                layer_callback=report_layer,
            )
        except LadderBudgetExceeded:
            self.get_logger().info("ROS IK ladder time budget reached; not proof of unreachability")
            self.note_failure("IK_LADDER_BUDGET_EXCEEDED")
            return None
        if not paths:
            self.note_failure("IK_LADDER_DEAD_END")
            return None
        # A full MoveIt Cartesian call is needed only for a small number of
        # complete roll hypotheses, never for each candidate edge.
        for index, path in enumerate(paths[:self.MAX_GRAPH_FINALISTS], 1):
            self.check_stop()
            self.get_logger().info(f"Validating complete IK-ladder hypothesis {index}")
            result = self.plan_full_stroke(start, targets, [n.roll for n in path],
                                           start_goal=path[0].state)
            if result is not None:
                return result
        self.note_failure("NO_CARTESIAN_LADDER_HYPOTHESIS")
        return None

    def validate_selected(self, segments):
        for start, trajectory, _ in segments:
            self.check_stop()
            valid, checked, status = self.validate_trajectory(start, trajectory)
            self.check_stop()
            if not valid:
                self.get_logger().info(f"Final path validation failed: {status}, samples={checked}")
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

    def surface_alternative_stroke(self, start, targets):
        """Last local fallback: keep the scene/product X, validate in MoveIt."""
        constraints = getattr(self, "alternative_constraints", {})
        if not constraints or any(t.row_index not in constraints for t in targets):
            return None
        from Waypoint_Alternatives import alternative_candidate
        from Conveyor_Search import relative_times
        if self.axial_model is None:
            try:
                self.axial_model = self.load_axial_model()
            except (ImportError, ValueError, RuntimeError, TimeoutError, KeyError):
                return None
        settings = getattr(self,"conveyor_settings",None) or (.15,.005)
        limits = [self.joint_velocity_limits[name]*self.args.velocity_scaling for name in LEFT_JOINTS]
        try:
            candidate = alternative_candidate(self.axial_model, targets,
                relative_times(targets,*settings), left_positions(start), limits,
                constraints, self.args.orientation_limit_deg,
                self.MAX_CARTESIAN_JUMP_RAD, self.check_stop, time.monotonic()+30.)
        except TimeoutError:
            return None
        if candidate is None:
            return None
        selected, audit = candidate
        poses = [v[0] for v in selected]
        path = [(v[1],0.,v[3],0.) for v in selected]
        result = self.sampled_axial_stroke(start, poses, path)
        if result is None:
            return None
        return (*result[:3], "SURFACE_ALTERNATIVE_GRAPH_SAMPLED_COMPLETE", poses)

    def record_stroke(self, targets, result, method):
        rolls = result[2] if result else [None] * len(targets)
        if result:
            self.append_trajectory(result[1])
        selected_targets = result[4] if result and len(result)>4 else targets
        for target, selected, roll in zip(targets, selected_targets, rolls):
            ok = roll is not None
            xyz, q = pose_with_roll(selected if ok else target, roll if ok else 0.0)
            displacement = math.dist((target.x,target.y,target.z),xyz)
            before = (target.x,target.y,target.z,target.qx,target.qy,target.qz,target.qw)
            quat_changed = ok and min(math.dist(q,before[3:]),math.dist(q,tuple(-v for v in before[3:])))>1e-8
            corrected = ok and (displacement > 1e-8 or quat_changed)
            if corrected:
                self.get_logger().info(f"Group {target.group_id} waypoint {target.row_index}: "
                    f"original x,y,z,qx,qy,qz,qw={before}; selected={(*xyz,*q)}")
            label = (("original" if not corrected else
                      f"standoff_advance_{displacement*1000:.3f}mm_tcp_z_rotation_{roll:.1f}"
                      if displacement>1e-8 else f"tcp_z_rotation_{roll:.1f}") if ok else "")
            if corrected and method.startswith("SURFACE_ALTERNATIVE"):
                label = "surface_preserving_replacement"
            row = dict(row_index=target.row_index, t=target.t, group_id=target.group_id,
                       original_x=target.x, original_y=target.y, original_z=target.z,
                       candidate=label, result="PASS" if ok else "FAIL",
                       ik_status="PASS" if ok else "STROKE_NOT_SOLVED",
                       path_status=method, requested_arrival_time=target.t,
                       time_status=("ANALYSIS_ONLY_VELOCITY_TIMING" if method.endswith("GRAPH_SAMPLED_COMPLETE")
                                    else "MOVEIT_TIMING_NOT_PAINT_SPEED") if ok else "NOT_PLANNED")
            if ok:
                row.update(zip(("selected_x","selected_y","selected_z","selected_qx",
                                "selected_qy","selected_qz","selected_qw"), (*xyz,*q)))
                self.selected_points.append(xyz)
            self.report_rows.append(row)
            self.reachability_rows.append(dict(t=target.t, x=xyz[0], y=xyz[1], z=xyz[2],
                                          qx=q[0], qy=q[1], qz=q[2], qw=q[3],
                                          group_id=target.group_id,
                                          candidate_id=1 if ok and not corrected else 2 if ok else 3))
            self.processed_indices.add(target.row_index)

    def recommend_world_x(self, start, targets):
        """Recommend a hypothetical conveyor X, without using a stale scene."""
        context = getattr(self, "world_x_context", None)
        if context is None:
            return None
        from World_X_Search import search_world_x
        if self.axial_model is None:
            try:
                self.axial_model = self.load_axial_model()
            except (ImportError, ValueError, RuntimeError, TimeoutError, KeyError) as exc:
                self.get_logger().warning(f"World X search unavailable: {exc}")
                return None
        self.get_logger().info(
            f"World X fallback: current={context.current_x*1000:.3f}mm; "
            "both directions in 5mm steps; kinematics only"
        )
        candidate, status = search_world_x(
            self.axial_model, targets, getattr(self, "standoff_bounds", {}),
            context, left_positions(start), roll_limit=self.args.orientation_limit_deg,
            jump_limit=self.MAX_CARTESIAN_JUMP_RAD, stop=self.check_stop,
        )
        if candidate is not None:
            self.get_logger().info(
                f"World X candidate: {candidate.world_x*1000:.3f}mm "
                f"(delta={candidate.offset*1000:+.3f}mm, "
                f"standoff advance={candidate.advance*1000:.3f}mm), "
                "complete numerical IK; NOT collision validated at shifted product pose. "
                "Check conveyor travel limits and re-analyse at this X in simulation."
            )
        else:
            self.get_logger().info(f"World X search: {status}; not proof of unreachability")
        return candidate

    @staticmethod
    def replay_product_pose(scene, expected, frame, lookup=None):
        """Verify the controller's actual collision mesh is present and aligned."""
        import numpy as np
        from scipy.spatial.transform import Rotation
        objects=[obj for obj in scene.world.collision_objects if obj.id=="pump_collision"]
        if len(objects)!=1 or not objects[0].meshes or len(objects[0].mesh_poses)!=1:
            raise ValueError("REPLAY_PRODUCT_COLLISION_NOT_REGISTERED")
        obj=objects[0]
        def matrix(pose, legacy=False):
            xyz=np.array([pose.position.x,pose.position.y,pose.position.z])
            q=np.array([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])
            if legacy and np.all(xyz==0.) and np.all(q==0.):
                return np.eye(4)
            if not np.all(np.isfinite(np.r_[xyz,q])) or not np.isclose(np.linalg.norm(q),1.,atol=1e-5):
                raise ValueError("REPLAY_INVALID_COLLISION_POSE")
            result=np.eye(4)
            result[:3,:3]=Rotation.from_quat(q).as_matrix()
            result[:3,3]=xyz
            return result
        transform=matrix(obj.mesh_poses[0])
        # MoveIt versions with an object-level pose may store mesh pose relative
        # to the object. Older Humble messages have no object-level pose.
        if hasattr(obj,"pose"):
            transform=matrix(obj.pose,legacy=True)@transform
        source=obj.header.frame_id.lstrip("/")
        target=frame.lstrip("/")
        if source != target:
            # PlanningScene fixed_frame_transforms carry parent <- child.
            # Resolve both directions, including nonidentity rotations.
            graph={}
            from types import SimpleNamespace
            for stamped in getattr(scene,"fixed_frame_transforms",[]):
                parent=stamped.header.frame_id.lstrip("/")
                child=stamped.child_frame_id.lstrip("/")
                m=matrix(SimpleNamespace(position=stamped.transform.translation,
                                         orientation=stamped.transform.rotation))
                graph.setdefault(child,[]).append((parent,m))
                graph.setdefault(parent,[]).append((child,np.linalg.inv(m)))
            pending=[(source,np.eye(4))]
            seen={source}
            frame_transform=None
            while pending:
                name,m=pending.pop(0)
                if name==target:
                    frame_transform=m
                    break
                for neighbor,edge in graph.get(name,[]):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        pending.append((neighbor,edge@m))
            if frame_transform is None and lookup is not None:
                stamped=lookup(target,source)
                if stamped is not None:
                    frame_transform=matrix(SimpleNamespace(position=stamped.transform.translation,
                                                     orientation=stamped.transform.rotation))
            if frame_transform is None:
                raise ValueError(f"REPLAY_PRODUCT_COLLISION_FRAME_MISMATCH: {source!r} -> {target!r} unavailable")
            transform=frame_transform@transform
        expected=np.asarray(expected,dtype=float)
        if (expected.shape!=(4,4) or not np.all(np.isfinite(expected))
                or np.linalg.norm(transform[:3,3]-expected[:3,3])>.001
                or (Rotation.from_matrix(transform[:3,:3]).inv()*
                    Rotation.from_matrix(expected[:3,:3])).magnitude()>math.radians(.1)):
            raise ValueError(f"REPLAY_PRODUCT_COLLISION_POSE_MISMATCH: in {frame}, actual={transform[:3,3].tolist()}, expected={expected.tolist()}")
        return transform.tolist()

    def verify_replay_scene(self):
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene
        request=GetPlanningScene.Request()
        request.components.components=(PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.TRANSFORMS)
        scene=self.call(self.get_scene,request,timeout=self.args.service_timeout).scene
        return self.replay_product_pose(scene,self.replay_product_transform,self.args.frame,
                                        lookup=self.replay_frame_lookup)

    def replay_frame_lookup(self, target, source):
        """Read TF only when the scene's fixed transforms cannot resolve a frame."""
        import tf2_ros
        from rclpy.time import Time
        buffer=tf2_ros.Buffer()
        listener=tf2_ros.TransformListener(buffer,self,spin_thread=False)
        try:
            deadline=time.monotonic()+1.0
            while time.monotonic()<deadline:
                self.check_stop()
                try:
                    return buffer.lookup_transform(target,source,Time())
                except tf2_ros.TransformException:
                    rclpy.spin_once(self,timeout_sec=.05)
            return None
        finally:
            listener.unregister()

    def replay_pose_approach(self, start, pose, recovery=False):
        """Plan the same TCP pose goal as tcp_path, not a hidden joint goal."""
        from moveit_msgs.srv import GetMotionPlan
        from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint, BoundingVolume
        from geometry_msgs.msg import Pose
        from shape_msgs.msg import SolidPrimitive
        self.check_stop()
        target,xyz,quat=pose
        request=GetMotionPlan.Request()
        mpr=request.motion_plan_request
        mpr.group_name=GROUP_NAME
        mpr.start_state=copy.deepcopy(start)
        mpr.start_state.is_diff=False
        mpr.num_planning_attempts=10
        mpr.allowed_planning_time=20.0
        mpr.max_velocity_scaling_factor=float(self.args.velocity_scaling)
        mpr.max_acceleration_scaling_factor=float(self.args.acceleration_scaling)
        if recovery:
            mpr.max_velocity_scaling_factor=min(mpr.max_velocity_scaling_factor,.30)
            mpr.max_acceleration_scaling_factor=min(mpr.max_acceleration_scaling_factor,.10)
        constraints=Constraints()
        pc=PositionConstraint()
        pc.header.frame_id=self.args.frame
        pc.link_name=TCP_LINK
        pc.weight=1.0
        sphere=SolidPrimitive()
        sphere.type=SolidPrimitive.SPHERE
        sphere.dimensions=[.005]
        center=Pose()
        center.position.x,center.position.y,center.position.z=map(float,xyz)
        center.orientation.w=1.0
        volume=BoundingVolume()
        volume.primitives.append(sphere)
        volume.primitive_poses.append(center)
        pc.constraint_region=volume
        constraints.position_constraints.append(pc)
        oc=OrientationConstraint()
        oc.header.frame_id=self.args.frame
        oc.link_name=TCP_LINK
        oc.orientation.x,oc.orientation.y,oc.orientation.z,oc.orientation.w=map(float,quat)
        oc.absolute_x_axis_tolerance=oc.absolute_y_axis_tolerance=oc.absolute_z_axis_tolerance=.02
        oc.weight=1.0
        constraints.orientation_constraints.append(oc)
        mpr.goal_constraints.append(constraints)
        result=self.call(self.plan,request,timeout=max(self.args.plan_timeout,25.)).motion_plan_response
        self.check_stop()
        if result.error_code.val!=1 or not result.trajectory.joint_trajectory.points:
            return None
        segments=[(start,result.trajectory,target)]
        if not self.validate_selected(segments):
            return None
        return self.end_state(start,result.trajectory),segments

    @staticmethod
    def replay_duration(trajectory):
        """Reject malformed MoveIt timing; do not synthesize or speed up motion."""
        times = [float(p.time_from_start.sec)+float(p.time_from_start.nanosec)*1e-9
                 for p in trajectory.joint_trajectory.points]
        if (not times or not all(math.isfinite(t) and t >= 0. for t in times)
                or any(b <= a for a,b in zip(times,times[1:]))):
            raise ValueError("Invalid replay trajectory timing")
        return times[-1]

    def conveyor_replay_preflight(self, initial_state, model, candidate, seed, earliest_s):
        """Read-only rehearsal of exact exported TCP poses in the CURRENT scene.

        This deliberately does not move the product obstacle, execute anything,
        or certify a time-dependent collision scene. The legacy controller will
        replan; the duration check is necessary but not synchronization proof.
        """
        import numpy as np
        from Conveyor_Search import JOINT_RESERVE_DEG
        report = dict(passed=False, reason="REPLAY_UNVALIDATED",
                      group_id=candidate.group_id, start_x_m=candidate.world_x_m[0],
                      end_x_m=candidate.world_x_m[-1], static_scene_only=True,
                      cartesian_step_mm=1., minimum_joint_reserve_deg=JOINT_RESERVE_DEG,
                      scheduled_paint_s=candidate.times_s[-1]-candidate.times_s[0],
                      scheduled_transfer_s=max(0., candidate.start_s-(earliest_s-
                          self.conveyor_settings[1]/self.conveyor_settings[0] if earliest_s>0 else 0.)))
        def reject(reason):
            report["reason"]=reason
            return report
        self.check_stop()
        start=set_left_positions(initial_state, list(seed))
        goal=set_left_positions(start, candidate.joints[0])
        valid,_=self.state_valid(goal)
        if not valid:
            return reject("REPLAY_START_IN_COLLISION")
        poses=[(t,(t.x,t.y,t.z),(t.qx,t.qy,t.qz,t.qw)) for t in candidate.targets]
        # Controller uses a direct Cartesian spray-OFF transition when possible.
        # Test it at identical resolution before its pose-goal fallback.
        approach=None
        if earliest_s>0:
            transfer=self.cartesian_path(start,poses[:1],max_step=.001,recovery_scaling=True)
            if transfer is not None:
                end,traj=transfer
                segments=[(start,traj,candidate.targets[0])]
                if self.validate_selected(segments):
                    approach=(end,segments)
        if approach is None:
            approach=self.replay_pose_approach(start,poses[0],recovery=earliest_s>0)
        if approach is None:
            return reject("REPLAY_TRANSFER_FAILED")
        at_start,segments=approach
        report["moveit_transfer_s"]=sum(self.replay_duration(traj) for _,traj,_ in segments)
        if report["moveit_transfer_s"] > report["scheduled_transfer_s"]+1e-6:
            report["suggested_start_s"] = (candidate.start_s - report["scheduled_transfer_s"]
                                           + report["moveit_transfer_s"])
            return reject("REPLAY_TRANSFER_EXCEEDS_WINDOW")
        # Check the complete exact painting path in one request; no recursive
        # split, partial path, OMPL painting detours or isolated waypoint rescue.
        # Match the controller's leading-pose elision, but never delete
        # those rows from the candidate CSV.
        from scipy.spatial.transform import Rotation
        p,r,_,_=model.fk(np.asarray(left_positions(at_start),dtype=float))
        start_rotation=Rotation.from_matrix(r)
        remaining=list(poses)
        while remaining:
            _,xyz,quat=remaining[0]
            if (np.linalg.norm(p-np.asarray(xyz))>.0005 or
                    (start_rotation.inv()*Rotation.from_quat(quat)).magnitude()>math.radians(.5)):
                break
            remaining.pop(0)
        report["already_satisfied_leading_poses"]=len(poses)-len(remaining)
        if not remaining:
            return reject("REPLAY_NO_CARTESIAN_MOTION")
        result=self.cartesian_path(at_start,remaining,max_step=.001)
        report["cartesian_detail"]=self.last_cartesian_detail
        if result is None:
            return reject("REPLAY_CARTESIAN_INCOMPLETE")
        end,trajectory=result
        if not self.validate_selected([(at_start,trajectory,candidate.targets[-1])]):
            return reject("REPLAY_INTERPOLATED_COLLISION")
        jt=trajectory.joint_trajectory
        indices=[list(jt.joint_names).index(n) for n in LEFT_JOINTS]
        q=np.asarray([left_positions(at_start)]+
                     [[p.positions[i] for i in indices] for p in jt.points],dtype=float)
        # Use true URDF bounds, and keep a small numerical reserve on the
        # actual rehearsal path, not just the initial numerical candidate.
        margins=np.minimum(q-model.lower,model.upper-q)
        margin=float(np.min(margins))
        sample,joint=np.unravel_index(np.argmin(margins),margins.shape)
        report["limiting_joint"]=LEFT_JOINTS[joint]
        report["limiting_joint_sample"]=int(sample)
        report["limiting_joint_position_deg"]=math.degrees(float(q[sample,joint]))
        report["actual_minimum_joint_margin_deg"]=math.degrees(margin)
        report["moveit_paint_s"]=self.replay_duration(trajectory)
        if not math.isfinite(margin) or margin < math.radians(JOINT_RESERVE_DEG)-1e-6:
            return reject("REPLAY_JOINT_LIMIT_RESERVE")
        # A shorter MoveIt plan may fit the window, but the existing executor
        # ignores CSV timestamps, so even this does NOT prove timing alignment.
        if report["moveit_paint_s"] > report["scheduled_paint_s"]+1e-6:
            return reject("REPLAY_PAINT_EXCEEDS_WINDOW")
        report.update(passed=True,reason="STATIC_REPLAY_PREFLIGHT_PASSED",
                      end_joints=list(left_positions(end)))
        return report

    def conveyor_preview(self, strokes, initial_state):
        """Separate timed moving-frame waypoint preview; never mark static PASS."""
        from Conveyor_Search import (plan_next_valve, reserve_joint_margin,
                                     JOINT_RESERVE_DEG, MOVING_SEARCH_BUDGET_S)
        from dataclasses import asdict
        settings = self.conveyor_settings
        self.get_logger().info(
            "Continuous conveyor preview: +World X 30mm/s; complete groups, "
            "original spray positions; existing static analysis remains separate."
        )
        payload = dict(status="UNPLANNED", analysis_only=True,
                       collision_status="MOVING_SCENE_NOT_VALIDATED",
                       conveyor_speed_mm_s=30., painting_speed_mm_s=settings[0]*1000.,
                       waypoint_spacing_mm=settings[1]*1000., input_count=sum(map(len, strokes)),
                       groups=[], failures=[])
        try:
            payload["replay_preflight_required"] = True
            payload["replay_scene_product_transform"] = self.verify_replay_scene()
            if self.axial_model is None:
                self.axial_model = self.load_axial_model()
            velocity = [self.joint_velocity_limits[name] * self.args.velocity_scaling
                        for name in LEFT_JOINTS]
            # Bound the number of expensive live rehearsals and keep all
            # retries within one numerical search budget. A ROS service call
            # already in progress retains its configured timeout.
            reports = []
            attempts = {}
            deadline = time.monotonic()+MOVING_SEARCH_BUDGET_S
            payload["replay_preflight_required"] = True
            payload["replay_preflight_attempts"] = reports
            payload["joint_reserve_deg"] = JOINT_RESERVE_DEG
            def validator(candidate, seed, earliest_s, context):
                gid=candidate.group_id
                if time.monotonic() >= deadline or attempts.get(gid,0) >= 6:
                    return dict(passed=False,reason="REPLAY_PREFLIGHT_BUDGET_EXCEEDED",stop_search=True)
                # A full pose-goal plan can choose a different redundant
                # joint branch on every attempt. Retry once, without altering
                # the CSV or relaxing the joint reserve, before discarding X.
                for retry in range(2):
                    attempts[gid]=attempts.get(gid,0)+1
                    try:
                        result=self.conveyor_replay_preflight(initial_state,self.axial_model,candidate,seed,earliest_s)
                    except (ValueError, RuntimeError, TimeoutError, KeyError) as exc:
                        result=dict(passed=False,reason="REPLAY_SERVICE_OR_DATA_ERROR",group_id=gid,
                                    start_x_m=candidate.world_x_m[0],end_x_m=candidate.world_x_m[-1],
                                    detail=str(exc),static_scene_only=True)
                    result["pose_goal_attempt"]=retry+1
                    reports.append(result)
                    self.get_logger().info(f"[REPLAY PREFLIGHT] {gid}: {result}")
                    if (result["passed"] or result["reason"] not in
                            ("REPLAY_JOINT_LIMIT_RESERVE","REPLAY_TRANSFER_FAILED","REPLAY_CARTESIAN_INCOMPLETE")
                            or attempts[gid]>=6 or time.monotonic()>=deadline):
                        break
                if not result["passed"] and attempts[gid]>=6:
                    result["stop_search"]=True
                return result
            def exhausted(gid):
                if attempts.get(gid,0)>=6:
                    return next((r["reason"] for r in reversed(reports) if r["group_id"]==gid),
                                "REPLAY_PREFLIGHT_BUDGET_EXCEEDED")
                if time.monotonic()>=deadline:
                    return "REPLAY_PREFLIGHT_BUDGET_EXCEEDED"
                return None
            validator.exhausted=exhausted
            model=reserve_joint_margin(self.axial_model)
            model.stroke_seed_hints=getattr(self,"stroke_seed_hints",{})
            model.surface_corrected_strokes=getattr(self,"surface_corrected_strokes",set())
            model.moving_search=True
            groups, failures, entry_x, mode = plan_next_valve(
                model, strokes, self.world_x_context,
                left_positions(initial_state), *settings, velocity,
                roll_limit=self.args.orientation_limit_deg,
                jump_limit=self.MAX_CARTESIAN_JUMP_RAD, stop=self.check_stop,
                alternative_constraints=getattr(self,"alternative_constraints",None),
                candidate_validator=validator, budget_s=MOVING_SEARCH_BUDGET_S,
                log=self.get_logger().info)
            payload["entry_world_x_m"] = entry_x
            payload["reference_world_x_m"] = self.world_x_context.current_x
            payload["entry_mode"] = mode
            payload["groups"] = [asdict(g) for g in groups]
            originals = {t.row_index:t for stroke in strokes for t in stroke}
            for group, data in zip(groups,payload["groups"]):
                data["original_targets"] = [asdict(originals[i]) for i in group.row_indices]
                self.get_logger().info(f"Group {group.group_id}: World X start/end "
                    f"{group.world_x_m[0]*1000:.3f}/{group.world_x_m[-1]*1000:.3f} mm")
                for i, target in zip(group.row_indices, group.targets):
                    source = originals[i]
                    fields = ("x","y","z","qx","qy","qz","qw")
                    before = tuple(getattr(source,k) for k in fields)
                    after = tuple(getattr(target,k) for k in fields)
                    self.get_logger().info(f"Group {group.group_id} waypoint {i}: "
                        f"original x,y,z,qx,qy,qz,qw={before}; selected={after}")
            payload["replacement_count"] = sum(bool(a["replaced"])
                                                for g in groups for a in g.alternatives)
            payload["maximum_replacement_tilt_deg"] = 10.0
            payload["clock_basis"] = "ORIGINAL_PAINTING_PATH"
            payload["failures"] = failures
            payload["status"] = "INCOMPLETE" if failures else "TIMED_KINEMATIC_PREVIEW"
            payload["replay_preflight_status"] = ("STATIC_SCENE_PASSED" if not failures
                and all(g.preflight.get("passed") for g in groups) else "FAILED")
            payload["execution_timing_status"] = "CONTROLLER_TIMESTAMPS_NOT_VALIDATED"
            if not failures:
                self.verify_replay_scene()
        except (ImportError, ValueError, RuntimeError, TimeoutError, KeyError, AttributeError) as exc:
            payload["status"] = "INCOMPLETE"
            payload["replay_preflight_status"] = "FAILED"
            payload["failures"] = [[str(s[0].group_id), s[0].row_index, s[-1].row_index, str(exc)]
                                   for s in strokes]
            self.get_logger().warning(f"Conveyor preview unavailable: {exc}")
        # Atomically publish a separate diagnostic artifact, never overwrite the
        # original pose or joint trajectory CSV. A stopped job publishes none.
        self.check_stop()
        path = self.args.report_csv + ".conveyor.json"
        with open(path + ".tmp", "w", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False)
        os.replace(path + ".tmp", path)
        self.get_logger().info(
            f"Conveyor preview: {payload['status']}; "
            "not executable; moving-product collision and spray-off transfers remain unvalidated."
        )

    def run_strokes(self, strokes):
        self.report_rows, self.trajectory_rows, self.reachability_rows = [], [], []
        self.processed_indices, self.selected_points = set(), []
        self.schedule_time = 0.0
        self.stroke_seed_hints={}
        self.surface_corrected_strokes=set()
        self.save_checkpoint()
        current = self.current_state()
        initial_state = copy.deepcopy(current)
        self.get_logger().info(
            f"Cartesian analysis settings: max_step_m={self.CARTESIAN_STEP_M}, "
            f"relative_jump_threshold=disabled (absolute guard active), output_sample_limit_deg={math.degrees(self.MAX_CARTESIAN_JUMP_RAD):.1f}, "
            f"velocity_scaling={self.args.velocity_scaling}, acceleration_scaling={self.args.acceleration_scaling}"
        )
        all_ok = True
        for index, targets in enumerate(strokes, 1):
            try:
                self.check_stop()
                self.get_logger().info(f"Stroke {index}/{len(strokes)}: {len(targets)} targets; Cartesian fast path")
                result = self.fast_stroke(current, targets)
                method = "CARTESIAN_COMPLETE"
                if not result:
                    self.get_logger().info("Original stroke failed; trying coherent tool rolls")
                    result = self.constant_roll_stroke(current, targets)
                    method = "CARTESIAN_CONSTANT_ROLL_COMPLETE"
                if not result:
                    self.get_logger().info("Coherent rolls failed; searching continuous axial IK")
                    result = self.axial_stroke(current, targets)
                    method = (result[3] if result and len(result) > 3 else "AXIAL_IK_CARTESIAN_COMPLETE")
                if not result:
                    self.get_logger().info("Exact-position axial IK failed; checking configured standoff budget")
                    result = self.standoff_stroke(current, targets)
                    if result:
                        method = result[3]
                if not result:
                    self.get_logger().info("Standoff unavailable or failed; screening IK-ladder hypotheses")
                    result = self.graph_stroke(current, targets)
                    method = "DESCARTES_LADDER_COMPLETE" if result else "NO_COMPLETE_STROKE_PATH"
                if not result:
                    result = self.surface_alternative_stroke(current, targets)
                    if result:
                        method = result[3]
                if not result and not getattr(self, "conveyor_settings", None):
                    world_x = self.recommend_world_x(current, targets)
                    if world_x is not None:
                        # Keep FAIL and original pose: the new location has
                        # not undergone planning-scene validation.
                        method = f"WORLD_X_CANDIDATE_ONLY_{world_x.world_x*1000:.3f}mm"
                self.check_stop()
            except AnalysisStopped:
                self.get_logger().info("Analysis stopped; incomplete stroke left unclassified.")
                self.save_checkpoint()
                return False
            self.record_stroke(targets, result, method)
            if result:
                if result[1]:
                    # The static planner already solved a useful redundant
                    # branch. Reuse it as a numerical hint only, never as
                    # an assumed valid moving-product solution.
                    self.stroke_seed_hints[targets[0].row_index]=[
                        left_positions(result[1][-1][0]),left_positions(result[0])]
                if method.startswith("SURFACE_ALTERNATIVE"):
                    # Evidence that an exact static path already failed:
                    # prioritize fresh surface-preserving IK on moving poses.
                    self.surface_corrected_strokes.add(targets[0].row_index)
                context = getattr(self, "world_x_context", None)
                if context is not None:
                    self.get_logger().info(f"Group {targets[0].group_id}: retained static World X={context.current_x*1000:.3f}mm")
                current = result[0]
            else:
                all_ok = False
                # Never bridge an unresolved gap with a spray-on path.
                # The next independent stroke may attempt a spray-off approach.
            self.save_checkpoint()
            self.get_logger().info(f"Stroke {index}: {method}")
        self.make_markers(self.selected_points)
        if getattr(self, "conveyor_settings", None):
            try:
                self.conveyor_preview(strokes, initial_state)
            except AnalysisStopped:
                self.get_logger().info("Conveyor preview stopped; no moving job produced.")
                return False
        return all_ok


def analysis_args():
    # Keep the legacy Reachability_Search parser untouched. A standalone user
    # may explicitly supply the original nominal distance for a plain CSV.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--working-distance-mm", type=float, default=None)
    extra, remaining = parser.parse_known_args()
    old = sys.argv
    try:
        sys.argv = [old[0], *remaining]
        args = parse_args()
    finally:
        sys.argv = old
    args.working_distance_mm = extra.working_distance_mm
    return args


def main():
    from Standoff_Search import distance_bounds
    from World_X_Search import context_from_rows
    args = analysis_args()
    if args.resume:
        raise ValueError("Cartesian analysis only supports fresh runs; legacy resume is unchanged")
    targets = load_targets(args.input_csv)
    if not targets:
        raise ValueError("No TCP targets")
    with open(args.input_csv, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
        stroke_ids = [row.get("stroke_id", row["group_id"]) for row in rows]
    bounds = distance_bounds(rows, args.working_distance_mm)
    strokes = split_strokes(targets, stroke_ids)
    rclpy.init()
    node = None
    try:
        node = CartesianAnalysis(args)
        node.standoff_bounds = bounds
        node.world_x_context = context_from_rows(rows)
        from Conveyor_Search import settings_from_rows
        node.conveyor_settings = settings_from_rows(rows)
        if node.conveyor_settings:
            poses={r.get("replay_product_transform","") for r in rows}
            node.replay_product_transform=(json.loads(next(iter(poses))) if len(poses)==1 and "" not in poses else None)
        from Waypoint_Alternatives import constraints_from_rows
        node.alternative_constraints = constraints_from_rows(rows,bounds,args.working_distance_mm)
        if node.conveyor_settings and node.world_x_context is None:
            raise ValueError("Conveyor timing requires World X context")
        if node.conveyor_settings:
            # Fail before running any waypoint search on a missing or stale mesh.
            node.verify_replay_scene()
        return 0 if node.run_strokes(strokes) else 2
    finally:
        if node is not None:
            node.log_performance_summary()
            if hasattr(node,"report_rows"):
                node.save_checkpoint()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
