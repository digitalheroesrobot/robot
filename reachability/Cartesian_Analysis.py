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
    SequentialPathBuilder, LEFT_JOINTS, TCP_LINK, GROUP_NAME, SERVICE_NAMESPACE,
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
        from Reachability_Search import SERVICE_NAMESPACE
        self.cartesian = self.create_client(GetCartesianPath, SERVICE_NAMESPACE+"/compute_cartesian_path")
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
        request.jump_threshold = 0.0  # relative jump filtering can reject smooth unequal steps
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

    def sampled_axial_stroke(self, start, targets, path, *, source_knots=False):
        """Validate the selected Descartes-style joint path, not a fresh IK path.
        A pass here is a geometric/collision analysis result, not execution
        approval or acceleration/time parameterization.
        """
        samples = self.axial_model.checked_samples(targets, path, stop=self.check_stop)
        if samples is None:
            self.note_failure("AXIAL_CARTESIAN_GEOMETRY")
            self.get_logger().info(f"Axial graph dense geometry rejected rows "
                                   f"{targets[0].row_index}-{targets[-1].row_index}")
            return None
        self.get_logger().info(f"Axial graph geometry: {len(samples)} samples, "
                               "position tolerance=0.1mm, orientation tolerance=0.1deg")
        # Collision-check dense geometry samples using the live scene.
        for index, alpha, q in samples:
            self.check_stop()
            good, response = self.state_valid(set_left_positions(start, [float(x) for x in q]))
            if not good:
                contacts=getattr(response,"contacts",()) or ()
                pairs=", ".join(f"{getattr(c,'contact_body_1','?')} / {getattr(c,'contact_body_2','?')}"
                                for c in contacts[:5])
                self.get_logger().info(f"Axial graph collision: source row {targets[index].row_index}, "
                                       f"edge fraction {alpha:.4f}; contacts: {pairs or 'not reported'}")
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
        if source_knots:
            # Keep smooth source knots for the controller retimer. Dense geometry
            # and collision checks above remain mandatory.
            trajectory = self.preview_trajectory([v[0] for v in path],
                [0.] + [max(0.,float(b.t)-float(a.t)) for a,b in zip(targets,targets[1:])])
        else:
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

    def fixed_x_dynamics(self, start, targets, result, method):
        """Keep a successful fast path; improve its configuration only if needed."""
        from Fixed_X_Dynamics import certify_or_optimize
        return certify_or_optimize(self,start,targets,result,method)

    def fixed_x_preflight(self, start, targets, result, method):
        from Fixed_X_Dynamics import certify_or_optimize
        return certify_or_optimize(self,start,targets,result,method,optimize=False)

    def fixed_x_dynamic_candidates(self,start,targets):
        """Extra connected surface IK branches, only after geometric success failed timing."""
        from itertools import islice
        from Fixed_X_Rescue import fixed_x_candidates
        from Conveyor_Search import relative_times
        if len(targets)<2 or any(t.row_index not in self.alternative_constraints for t in targets):
            return
        limits=self._fixed_x_live_limits[1] if hasattr(self,"_fixed_x_live_limits") else [
            self.joint_velocity_limits[name]*self.args.velocity_scaling for name in LEFT_JOINTS]
        proposals=list(islice(fixed_x_candidates(self.axial_model,targets,relative_times(targets,(getattr(self.args,"fixed_x_min_paint_speed_mm_s",None) or 100.)/1000.,.005),
                left_positions(start),limits,self.alternative_constraints,self.args.orientation_limit_deg,
                self.MAX_CARTESIAN_JUMP_RAD,self.check_stop,time.monotonic()+10.,self.get_logger().info,
                beam_width=4,seed_count=8,tilt_deg=self.args.fixed_x_max_tilt_deg,reverse_first=True),3))
        for selected,_ in proposals:
            self.check_stop()
            poses=[v[0] for v in selected]
            result=self.sampled_axial_stroke(start,poses,[(v[1],0.,v[3],0.) for v in selected],source_knots=True)
            if result is not None:
                yield (*result[:3],"DYNAMIC_ALTERNATE_COMPLETE",poses)
            else:
                self.get_logger().info("[FIXED X CANDIDATES] Alternate connected IK rejected by live geometry/approach")

    def fixed_x_recovery_runs(self, start, targets):
        """Numerical partition of a failed expanded-tilt stroke; no scene changes."""
        from Fixed_X_Rescue import partition_surface_runs
        from Conveyor_Search import relative_times
        limits = [self.joint_velocity_limits[name]*self.args.velocity_scaling for name in LEFT_JOINTS]
        return partition_surface_runs(self.axial_model, targets,
            relative_times(targets,(getattr(self.args,"fixed_x_min_paint_speed_mm_s",None) or min(150.,getattr(self.args,"fixed_x_paint_speed_mm_s",None) or 150.))/1000.,.005), left_positions(start), limits,
            self.alternative_constraints, self.args.orientation_limit_deg,
            self.MAX_CARTESIAN_JUMP_RAD, self.check_stop, self.get_logger().info,
            tilt_deg=self.args.fixed_x_max_tilt_deg)

    def fixed_x_endpoint_candidates(self, start, targets, anchors):
        """Reverse local recovery, keeping the successful suffix fixed."""
        from itertools import islice
        from Fixed_X_Endpoint import endpoint_candidates, optimized_endpoint_candidates
        if getattr(self.args,"fixed_x_paint_speed_mm_s",None)!=150. and getattr(self.args,"fixed_x_min_paint_speed_mm_s",None) is None:
            return
        limits=[self.joint_velocity_limits[name]*self.args.velocity_scaling for name in LEFT_JOINTS]
        # Finish the numerical search before live service calls consume its budget.
        proposals=list(islice(endpoint_candidates(self.axial_model,targets,anchors,limits,
            self.alternative_constraints,self.args.orientation_limit_deg,
            self.MAX_CARTESIAN_JUMP_RAD,self.check_stop,self.get_logger().info,
            tilt_deg=self.args.fixed_x_max_tilt_deg),6))
        def validate(proposals):
            for selected in proposals:
                self.check_stop()
                poses=[v[0] for v in selected]
                path=[(v[1],0.,v[3],0.) for v in selected]
                # Dense samples are still collision-checked; source knots avoid
                # unnecessarily noisy retiming of a dense interpolated preview.
                result=self.sampled_axial_stroke(start,poses,path,source_knots=True)
                if result is not None:
                    yield (*result[:3],"ENDPOINT_REVERSE_COMPLETE",poses)
                else:
                    self.get_logger().info("[FIXED X ENDPOINT] Forward approach or live path rejected: "
                        +str(getattr(self,"last_failure_reason","no detailed failure code")))
        yield from validate(proposals)
        # If all greedy candidates fail, do a coupled local fit with two fixed
        # boundary knots. Use the same live limits as the final certificate.
        from Fixed_X_Dynamics import get_limits
        try:
            if not hasattr(self,"_fixed_x_live_limits"):
                self._fixed_x_live_limits=get_limits(self)
        except (ValueError,TypeError,RuntimeError,TimeoutError,AttributeError) as exc:
            self.get_logger().info(f"[FIXED X ENDPOINT] Live limits unavailable: {exc}")
            return
        model,v,a,_=self._fixed_x_live_limits
        proposals=list(islice(optimized_endpoint_candidates(model,targets,anchors,v,a,
            self.alternative_constraints,self.args.orientation_limit_deg,
            self.MAX_CARTESIAN_JUMP_RAD,self.check_stop,self.get_logger().info,
            tilt_deg=self.args.fixed_x_max_tilt_deg),4))
        yield from validate(proposals)

    def fixed_x_neighbor_stroke(self, start, targets, hints):
        """Compatibility: first fully geometry-validated neighbor candidate."""
        return next(self.fixed_x_neighbor_candidates(start,targets,hints),None)

    def fixed_x_neighbor_candidates(self, start, targets, hints):
        """Recover a contiguous gap using known neighboring joint branches."""
        from Fixed_X_Rescue import fixed_x_candidates, anchored_gap_candidates
        from Conveyor_Search import relative_times
        if len(targets)<2 or any(t.row_index not in self.alternative_constraints for t in targets):
            return None
        # Rank using the permitted minimum cruise; actual retimed speed and
        # acceleration are certified in fixed_x_dynamics, never here.
        speed=.10 if getattr(self.args,"fixed_x_paint_speed_mm_s",None)==150. else min(.15,(getattr(self.args,"fixed_x_paint_speed_mm_s",None) or 150.)/1000.)
        limits=[self.joint_velocity_limits[name]*self.args.velocity_scaling for name in LEFT_JOINTS]
        times=relative_times(targets,(getattr(self.args,"fixed_x_min_paint_speed_mm_s",None) or speed*1000.)/1000.,.005)
        from itertools import islice
        anchors=hints[0][2] if hints and len(hints[0])>2 else {}
        # Gather bounded numerical hypotheses before costly live preflight.
        # Time spent checking a rejected hypothesis must not accidentally
        # consume the entire next-branch numerical search budget.
        proposals=list(islice(anchored_gap_candidates(self.axial_model,targets,times,anchors,limits,
                self.alternative_constraints,self.args.orientation_limit_deg,
                self.MAX_CARTESIAN_JUMP_RAD,self.check_stop,time.monotonic()+6.,
                tilt_deg=self.args.fixed_x_max_tilt_deg),3))
        for selected in proposals:
            result=self.validate_fixed_x_recovery_run(start,selected)
            if result is not None:
                yield (*result[:3],"ANCHORED_GAP_COMPLETE",result[4])
        for hint in hints[:2]:
            seed,reverse_first=hint[:2]
            proposals=list(islice(fixed_x_candidates(self.axial_model,targets,times,seed,limits,
                    self.alternative_constraints,self.args.orientation_limit_deg,
                    self.MAX_CARTESIAN_JUMP_RAD,self.check_stop,
                    time.monotonic()+6.,self.get_logger().info,
                    beam_width=3,seed_count=4,tilt_deg=self.args.fixed_x_max_tilt_deg,
                    reverse_first=reverse_first),2))
            for selected,_ in proposals:
                result=self.validate_fixed_x_recovery_run(start,selected)
                if result is not None:
                    yield (*result[:3],"NEIGHBOR_SEEDED_COMPLETE",result[4])
        return None

    def validate_fixed_x_recovery_run(self, start, selected):
        poses = [v[0] for v in selected]
        path = [(v[1],0.,v[3],0.) for v in selected]
        result = self.sampled_axial_stroke(start, poses, path)
        if result is not None:
            return (*result[:3], "SURFACE_ALTERNATIVE_GRAPH_SAMPLED_COMPLETE", poses)
        return None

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
        times = relative_times(targets,*settings[:2])
        seed = left_positions(start)
        try:
            candidate = alternative_candidate(self.axial_model, targets,
                times, seed, limits,
                constraints, self.args.orientation_limit_deg,
                self.MAX_CARTESIAN_JUMP_RAD, self.check_stop, time.monotonic()+30.)
        except TimeoutError:
            candidate = None
        if candidate is not None:
            selected, audit = candidate
            result = self.validate_fixed_x_recovery_run(start, selected)
            if result is not None:
                return result
        if getattr(self.args, "fixed_x_filter", False):
            from Fixed_X_Rescue import fixed_x_candidates
            candidates = fixed_x_candidates(self.axial_model, targets,
                times, seed, limits,
                constraints, self.args.orientation_limit_deg, self.MAX_CARTESIAN_JUMP_RAD,
                self.check_stop, time.monotonic()+30., self.get_logger().info,
                tilt_deg=getattr(self.args,"fixed_x_max_tilt_deg",10.))
            for selected, audit in candidates:
                self.check_stop()
                result = self.validate_fixed_x_recovery_run(start, selected)
                if result is not None:
                    self.get_logger().info(
                        f"[FIXED X RESCUE] Validated {len(selected)} waypoints; "
                        f"standoff {min(a['standoff_mm'] for a in audit):.3f}–"
                        f"{max(a['standoff_mm'] for a in audit):.3f} mm; "
                        f"maximum tilt {max(a['tilt_deg'] for a in audit):.3f} deg")
                    return result
                self.get_logger().info("[FIXED X RESCUE] Live validation rejected hypothesis; trying next branch")
        return None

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

    def conveyor_preview(self, strokes, initial_state):
        """Separate timed moving-frame waypoint preview; never mark static PASS."""
        from Conveyor_Search import plan_next_valve
        from dataclasses import asdict
        settings = self.conveyor_settings
        self.get_logger().info(
            f"Conveyor preview: +World X {settings[2]*1000:g} mm/s; complete groups, "
            "original spray positions; existing static analysis remains separate."
        )
        payload = dict(status="UNPLANNED", analysis_only=True,
                       collision_status="MOVING_SCENE_NOT_VALIDATED",
                       conveyor_speed_mm_s=settings[2]*1000., painting_speed_mm_s=settings[0]*1000.,
                       waypoint_spacing_mm=settings[1]*1000., input_count=sum(map(len, strokes)),
                       groups=[], failures=[])
        try:
            if self.axial_model is None:
                self.axial_model = self.load_axial_model()
            velocity = [self.joint_velocity_limits[name] * self.args.velocity_scaling
                        for name in LEFT_JOINTS]
            groups, failures, entry_x, mode = plan_next_valve(
                self.axial_model, strokes, self.world_x_context,
                left_positions(initial_state), *settings[:2], velocity,
                speed_m_s=settings[2], x_limits=settings[3:5], step_m=settings[5],
                roll_limit=self.args.orientation_limit_deg,
                jump_limit=self.MAX_CARTESIAN_JUMP_RAD, stop=self.check_stop,
                alternative_constraints=getattr(self,"alternative_constraints",None),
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
        except (ImportError, ValueError, RuntimeError, TimeoutError, KeyError) as exc:
            payload["failures"] = [["all", 1, sum(map(len, strokes)), str(exc)]]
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
    parser.add_argument("--fixed-x-filter", action="store_true")
    parser.add_argument("--fixed-x-max-tilt-deg", type=float, default=10.)
    parser.add_argument("--fixed-x-paint-speed-mm-s", type=float, default=None)
    parser.add_argument("--fixed-x-min-paint-speed-mm-s", type=float, default=None)
    parser.add_argument("--fixed-x-velocity-scale", type=float, default=1.)
    parser.add_argument("--fixed-x-acceleration-scale", type=float, default=.8)
    parser.add_argument("--fixed-x-candidate-cache", default=None)
    extra, remaining = parser.parse_known_args()
    old = sys.argv
    try:
        sys.argv = [old[0], *remaining]
        args = parse_args()
    finally:
        sys.argv = old
    args.working_distance_mm = extra.working_distance_mm
    args.fixed_x_filter = extra.fixed_x_filter
    args.fixed_x_max_tilt_deg = extra.fixed_x_max_tilt_deg
    args.fixed_x_paint_speed_mm_s = extra.fixed_x_paint_speed_mm_s
    args.fixed_x_min_paint_speed_mm_s = extra.fixed_x_min_paint_speed_mm_s
    if args.fixed_x_min_paint_speed_mm_s is not None:
        from Adaptive_Paint_Speed import speed_range
        speed_range(args.fixed_x_min_paint_speed_mm_s,args.fixed_x_paint_speed_mm_s)
    args.fixed_x_velocity_scale = extra.fixed_x_velocity_scale
    args.fixed_x_acceleration_scale = extra.fixed_x_acceleration_scale
    args.fixed_x_candidate_cache = extra.fixed_x_candidate_cache if extra.fixed_x_filter else None
    if args.fixed_x_paint_speed_mm_s is not None and (
            not args.fixed_x_filter or not math.isfinite(args.fixed_x_paint_speed_mm_s)
            or args.fixed_x_paint_speed_mm_s <= 0
            or not 0 < args.fixed_x_velocity_scale <= 1
            or not 0 < args.fixed_x_acceleration_scale <= 1):
        raise ValueError("Invalid stationary painting speed")
    if (not math.isfinite(args.fixed_x_max_tilt_deg) or not 10. <= args.fixed_x_max_tilt_deg <= 45.
            or (not args.fixed_x_filter and args.fixed_x_max_tilt_deg != 10.)):
        raise ValueError("Expanded tilt is limited to 45 degrees and fixed-X analysis only")
    return args


def main():
    from Standoff_Search import distance_bounds
    from World_X_Search import context_from_rows
    args = analysis_args()
    args.at3_complete_only = args.fixed_x_filter and os.environ.get("OPENARMX_AT3_COMPLETE_ONLY") == "1"
    if args.at3_complete_only and args.fixed_x_min_paint_speed_mm_s is not None:
        raise ValueError("Adaptive painting speed is an AT2-only policy")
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
        from Waypoint_Alternatives import constraints_from_rows
        node.alternative_constraints = constraints_from_rows(rows,bounds,args.working_distance_mm)
        # Preserve explicit route provenance separately from pose-only targets.
        node.fixed_x_hole_rows = {i for i,row in enumerate(rows,1)
                                  if row.get("route_method")=="HOLE"}
        node.fixed_x_route_methods = {i:row.get("route_method","") for i,row in enumerate(rows,1)}
        node.fixed_x_curvature_rows = {i for i,method in node.fixed_x_route_methods.items()
                                       if method=="CURVATURE_SURFACE"}
        node.fixed_x_exterior_windows = {i:(float(row["exterior_window_s"]),float(row["exterior_cap_mm_s"])/1000.)
                                         for i,row in enumerate(rows,1)
                                         if row.get("route_method")=="CURVATURE_SURFACE" and row.get("exterior_window_s")}
        node.fixed_x_side_windows = {i:float(row["side_window_s"])
                                     for i,row in enumerate(rows,1)
                                     if row.get("route_method")=="SIDE_SURFACE" and row.get("side_window_s")}
        node.fixed_x_internal_rows = {i for i,row in enumerate(rows,1)
                                      if row.get("surface_point_source")=="INTERNAL_BORE_SURFACE"}
        # The original tool-local hit is invariant under frame transformations.
        # Use only explicit internal-bore provenance, never an inferred gap.
        node.fixed_x_bore_surface_distances={}
        for i in node.fixed_x_internal_rows:
            row=rows[i-1]
            offset=np.array([float(row["surface_tool_"+axis+"_m"]) for axis in ("x","y","z")])
            nominal=float(row["working_distance_mm"])/1000.
            if (not np.isfinite(offset).all() or not np.isfinite(nominal)
                    or nominal<.05-1e-9 or np.linalg.norm(offset[:2])>1e-7
                    or abs(offset[2]-nominal)>1e-7):
                raise ValueError(f"Row {i}: internal bore surface speed requires verified axial standoff")
            node.fixed_x_bore_surface_distances[i]=nominal
        if node.conveyor_settings and node.world_x_context is None:
            raise ValueError("Conveyor timing requires World X context")
        if args.fixed_x_filter:
            from Fixed_X_Analysis import run_fixed_x
            return 0 if run_fixed_x(node, strokes, AnalysisStopped) else 2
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
