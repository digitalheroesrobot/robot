#!/usr/bin/env python3
"""OpenArmX spray-paint planner using functional roll redundancy.

This module is deliberately separate from openarmx_csv_tcp_path.py. It reuses
the existing ROS 2 execution/monitoring workflow, but replaces each painting
group's Cartesian-path solver with a collision-aware, whole-group beam search
over MoveIt IK solutions and spray-axis roll candidates.

The requested TCP speed is encoded as an arc-length time law. A group is
rejected before motion if the selected joint path violates configured joint
position, velocity, acceleration, or jerk limits.
"""

import argparse
import copy
import math
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotState, RobotTrajectory
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rcl_interfaces.srv import GetParameters
from trajectory_msgs.msg import JointTrajectoryPoint

from openarmx_csv_tcp_path import OpenArmXCSVCircle


JOINT_NAMES = [
    "openarmx_left_joint1",
    "openarmx_left_joint2",
    "openarmx_left_joint3",
    "openarmx_left_joint4",
    "openarmx_left_joint5",
    "openarmx_left_joint6",
    "openarmx_left_joint7",
]

# User-adjustable functional-redundancy search range around the TCP local Z axis.
DEFAULT_ROLL_MIN_DEG = -10.0
DEFAULT_ROLL_MAX_DEG = 10.0
DEFAULT_ROLL_STEP_DEG = 5.0


class SprayPaintPlanningError(RuntimeError):
    pass


class OpenArmXSprayPaintIK(OpenArmXCSVCircle):
    """CSV painting executor with roll-redundant whole-group IK planning."""

    def __init__(
        self,
        *args,
        roll_min_deg=DEFAULT_ROLL_MIN_DEG,
        roll_max_deg=DEFAULT_ROLL_MAX_DEG,
        roll_step_deg=DEFAULT_ROLL_STEP_DEG,
        beam_width=8,
        max_tcp_spacing=0.010,
        max_orientation_step_deg=5.0,
        max_joint_collision_step=0.05,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Spray planning must never execute an approach-only partial job.
        self.require_complete_preflight = True
        self.tcp_speed = float(kwargs.get("tcp_speed", self.tcp_speed))
        self.roll_min = math.radians(float(roll_min_deg))
        self.roll_max = math.radians(float(roll_max_deg))
        self.roll_step = math.radians(float(roll_step_deg))
        self.beam_width = int(beam_width)
        self.max_tcp_spacing = float(max_tcp_spacing)
        self.max_orientation_step = math.radians(float(max_orientation_step_deg))
        self.max_joint_collision_step = float(max_joint_collision_step)

        if self.roll_min > self.roll_max:
            raise ValueError("roll_min_deg must not exceed roll_max_deg.")
        if self.roll_step <= 0.0 or self.beam_width < 1:
            raise ValueError("Roll step and beam width must be positive.")
        if self.max_tcp_spacing <= 0.0 or self.max_joint_collision_step <= 0.0:
            raise ValueError("TCP and collision sampling steps must be positive.")

        self.spray_ik_client = self.create_client(GetPositionIK, "/compute_ik")
        self.state_validity_client = self.create_client(
            GetStateValidity, "/check_state_validity"
        )
        self._last_spray_ik_diagnostic = "not_requested"
        self.parameter_client = self.create_client(
            GetParameters, "/move_group/get_parameters"
        )
        self._spray_position_limits = None
        self._spray_roll_values = self._build_roll_values()

        self.get_logger().info(
            "Spray-paint planner initialized: "
            f"roll=[{roll_min_deg:.2f}, {roll_max_deg:.2f}] deg, "
            f"step={roll_step_deg:.2f} deg, beam={self.beam_width}, "
            f"TCP speed={self.tcp_speed:.4f} m/s."
        )

    @staticmethod
    def _q_multiply(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    @staticmethod
    def _pose_quaternion(pose):
        q = pose.orientation
        return (float(q.x), float(q.y), float(q.z), float(q.w))

    @staticmethod
    def _set_pose_quaternion(pose, values):
        pose.orientation.x = values[0]
        pose.orientation.y = values[1]
        pose.orientation.z = values[2]
        pose.orientation.w = values[3]

    def _pose_with_roll(self, pose, roll):
        result = self.copy_pose(pose)
        half = 0.5 * float(roll)
        local_z_roll = (0.0, 0.0, math.sin(half), math.cos(half))
        q = self._q_multiply(self._pose_quaternion(result), local_z_roll)
        self._set_pose_quaternion(result, self.normalize_quaternion(q))
        return result

    def _build_roll_values(self):
        values = []
        count = int(math.floor((self.roll_max - self.roll_min) / self.roll_step))
        for index in range(count + 1):
            values.append(self.roll_min + index * self.roll_step)
        if not values or abs(values[-1] - self.roll_max) > 1.0e-9:
            values.append(self.roll_max)
        if self.roll_min <= 0.0 <= self.roll_max:
            values.append(0.0)
        return sorted(set(round(value, 10) for value in values))

    def _load_spray_position_limits(self):
        if self._spray_position_limits is not None:
            return self._spray_position_limits
        if not self.parameter_client.wait_for_service(timeout_sec=10.0):
            raise SprayPaintPlanningError(
                "/move_group/get_parameters is unavailable; cannot verify the active URDF."
            )

        request = GetParameters.Request()
        request.names = ["robot_description"]
        future = self.parameter_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        if not future.done() or future.result() is None:
            raise SprayPaintPlanningError(
                "Could not read robot_description from the active MoveIt instance."
            )
        values = future.result().values
        if len(values) != 1 or not values[0].string_value:
            raise SprayPaintPlanningError("MoveIt robot_description is empty.")

        try:
            root = ET.fromstring(values[0].string_value)
        except ET.ParseError as error:
            raise SprayPaintPlanningError(
                f"Could not parse the active MoveIt URDF: {error}"
            )

        joints = {item.get("name"): item for item in root.findall("joint")}
        limits = {}
        for name in JOINT_NAMES:
            joint = joints.get(name)
            limit = None if joint is None else joint.find("limit")
            if (
                limit is None
                or limit.get("lower") is None
                or limit.get("upper") is None
            ):
                raise SprayPaintPlanningError(
                    f"{name}: active MoveIt URDF has no bounded position limits."
                )
            lower = float(limit.get("lower"))
            upper = float(limit.get("upper"))
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise SprayPaintPlanningError(
                    f"{name}: invalid position limits in the active MoveIt URDF."
                )
            limits[name] = (lower, upper)

        self._spray_position_limits = limits
        self.get_logger().info(
            "Active MoveIt URDF position limits loaded: "
            + "; ".join(
                f"{name}=[{limits[name][0]:.4f}, {limits[name][1]:.4f}]"
                for name in JOINT_NAMES
            )
        )
        return limits

    def _make_robot_state(self, seed, template=None):
        if template is None:
            template = self.build_measured_start_state()
        if template is None:
            raise SprayPaintPlanningError(
                "A fresh measured robot state is required for spray IK."
            )
        state = copy.deepcopy(template)
        current = {
            name: float(value)
            for name, value in zip(
                state.joint_state.name, state.joint_state.position
            )
        }
        current.update(seed)
        ordered_names = list(state.joint_state.name)
        for name in JOINT_NAMES:
            if name not in ordered_names:
                ordered_names.append(name)
        state.joint_state.name = ordered_names
        state.joint_state.position = [current[name] for name in ordered_names]
        state.is_diff = True
        return state

    def _request_spray_ik(self, pose, seed, template):
        if not self.spray_ik_client.wait_for_service(timeout_sec=5.0):
            raise SprayPaintPlanningError("/compute_ik is unavailable.")

        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = self.group_name
        ik.ik_link_name = self.tcp_link
        ik.pose_stamped = PoseStamped()
        ik.pose_stamped.header.frame_id = self.base_frame
        ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()
        ik.pose_stamped.pose = self.copy_pose(pose)
        ik.robot_state = self._make_robot_state(seed, template)
        ik.avoid_collisions = bool(self.collision_checking_enabled)
        timeout = 0.08
        ik.timeout = Duration(
            sec=0, nanosec=int(timeout * 1_000_000_000)
        )

        future = self.spray_ik_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
        if not future.done():
            self._last_spray_ik_diagnostic = "service_timeout"
            return None
        response = future.result()
        if response is None:
            self._last_spray_ik_diagnostic = "empty_response"
            return None
        error_code = int(response.error_code.val)
        if error_code != 1:
            self._last_spray_ik_diagnostic = f"moveit_error_code={error_code}"
            return None

        result = {
            name: None for name in JOINT_NAMES
        }
        joint_state = response.solution.joint_state
        for name, value in zip(joint_state.name, joint_state.position):
            if name in result:
                result[name] = float(value)
        if any(value is None or not math.isfinite(value) for value in result.values()):
            self._last_spray_ik_diagnostic = "incomplete_or_non_finite_joint_solution"
            return None

        limits = self._load_spray_position_limits()
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            if not lower <= result[name] <= upper:
                self._last_spray_ik_diagnostic = (
                    f"joint_limit:{name}={result[name]:.6f} outside [{lower:.6f},{upper:.6f}]"
                )
                return None
        self._last_spray_ik_diagnostic = "success"
        return result

    def _state_is_valid(self, q_values, template):
        if not self.collision_checking_enabled:
            return True
        if not self.state_validity_client.wait_for_service(timeout_sec=3.0):
            raise SprayPaintPlanningError(
                "Collision checking is enabled, but /check_state_validity is unavailable."
            )
        request = GetStateValidity.Request()
        request.robot_state = self._make_robot_state(q_values, template)
        request.group_name = self.group_name
        future = self.state_validity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if not future.done() or future.result() is None:
            raise SprayPaintPlanningError(
                "MoveIt state-validity query timed out; refusing an unverified path."
            )
        return bool(future.result().valid)

    def _collision_free_edge(self, first, second, template):
        maximum_delta = max(
            abs(second[name] - first[name]) for name in JOINT_NAMES
        )
        steps = max(1, int(math.ceil(maximum_delta / self.max_joint_collision_step)))
        for step in range(1, steps + 1):
            ratio = step / float(steps)
            q_values = {
                name: first[name] + ratio * (second[name] - first[name])
                for name in JOINT_NAMES
            }
            if not self._state_is_valid(q_values, template):
                return False
        return True

    def _densify_group(self, waypoints):
        dense = []
        for index, target in enumerate(waypoints):
            if index == 0:
                dense.append(self.copy_pose(target))
                continue
            previous = waypoints[index - 1]
            a = previous.position
            b = target.position
            distance = math.sqrt(
                (b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2
            )
            angle = self.quaternion_difference(
                previous.orientation, target.orientation
            )
            steps = max(
                1,
                int(math.ceil(distance / self.max_tcp_spacing)),
                int(math.ceil(angle / self.max_orientation_step)),
            )
            for step in range(1, steps + 1):
                dense.append(
                    self.interpolate_pose(previous, target, step / float(steps))
                )
        return dense

    def _distance(self, first, second):
        a = first.position
        b = second.position
        return math.sqrt(
            (b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2
        )

    def _joint_vector(self, q_values):
        return [float(q_values[name]) for name in JOINT_NAMES]

    def _candidate_cost(self, path, q_values, roll, distance):
        previous = path[-1]["q"]
        dt = distance / self.tcp_speed
        if dt <= 1.0e-6:
            raise SprayPaintPlanningError(
                "Consecutive painting samples have zero translation distance; "
                "constant translational TCP speed is undefined there."
            )

        velocity_limits = self._joint_velocity_limits
        acceleration_limits = self.joint_acceleration_limits
        jerk_limits = self.joint_jerk_limits
        dq = {
            name: q_values[name] - previous[name] for name in JOINT_NAMES
        }
        velocity_cost = sum(
            (dq[name] / dt / max(velocity_limits[name] * self.velocity_scale, 1.0e-6)) ** 2
            for name in JOINT_NAMES
        )
        acceleration_cost = 0.0
        jerk_cost = 0.0
        if len(path) >= 2:
            older = path[-2]["q"]
            old_dt = path[-1]["dt"]
            old_velocity = {
                name: (previous[name] - older[name]) / old_dt
                for name in JOINT_NAMES
            }
            acceleration_cost = sum(
                (
                    ((dq[name] / dt) - old_velocity[name])
                    / max(0.5 * (dt + old_dt), 1.0e-6)
                    / max(acceleration_limits[name] * self.acceleration_scale, 1.0e-6)
                ) ** 2
                for name in JOINT_NAMES
            )
        if len(path) >= 3:
            older = path[-2]["q"]
            older2 = path[-3]["q"]
            old_dt = path[-1]["dt"]
            older_dt = path[-2]["dt"]
            old_acc = {}
            older_acc = {}
            for name in JOINT_NAMES:
                v_now = (q_values[name] - previous[name]) / dt
                v_old = (previous[name] - older[name]) / old_dt
                v_older = (older[name] - older2[name]) / older_dt
                old_acc[name] = (v_now - v_old) / max(0.5 * (dt + old_dt), 1.0e-6)
                older_acc[name] = (v_old - v_older) / max(0.5 * (old_dt + older_dt), 1.0e-6)
            jerk_cost = sum(
                (
                    (old_acc[name] - older_acc[name])
                    / max(0.5 * (dt + old_dt), 1.0e-6)
                    / max(jerk_limits[name], 1.0e-6)
                ) ** 2
                for name in JOINT_NAMES
            )

        roll_cost = 0.0
        if path:
            roll_cost = ((roll - path[-1]["roll"]) / max(self.roll_step, 1.0e-4)) ** 2
        limits = self._load_spray_position_limits()
        margin_cost = 0.0
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            margin = min(q_values[name] - lower, upper - q_values[name])
            margin_cost += 1.0 / max(margin, 0.02) ** 2

        return (
            path[-1]["cost"]
            + 1.0 * velocity_cost
            + 0.25 * acceleration_cost
            + 0.10 * jerk_cost
            + 0.05 * roll_cost
            + 0.0005 * margin_cost
        )

    def _candidate_within_limits(self, path, q_values, distance):
        """Reject a prefix immediately when its fixed-speed joint profile is infeasible."""
        dt = distance / self.tcp_speed
        if dt <= 1.0e-8:
            return False

        for name in JOINT_NAMES:
            vmax = self._joint_velocity_limits[name] * self.velocity_scale
            amax = self.joint_acceleration_limits[name] * self.acceleration_scale
            jmax = self.joint_jerk_limits[name]
            velocity = (q_values[name] - path[-1]["q"][name]) / dt
            if abs(velocity) > vmax * (1.0 + 1.0e-6):
                return False

            if len(path) >= 2:
                previous_dt = path[-1]["dt"]
                if previous_dt <= 1.0e-8:
                    return False
                previous_velocity = (
                    path[-1]["q"][name] - path[-2]["q"][name]
                ) / previous_dt
                acceleration_dt = 0.5 * (dt + previous_dt)
                acceleration = (
                    velocity - previous_velocity
                ) / acceleration_dt
                if abs(acceleration) > amax * (1.0 + 1.0e-6):
                    return False

                if len(path) >= 3:
                    older_dt = path[-2]["dt"]
                    if older_dt <= 1.0e-8:
                        return False
                    older_velocity = (
                        path[-2]["q"][name] - path[-3]["q"][name]
                    ) / older_dt
                    previous_acceleration = (
                        previous_velocity - older_velocity
                    ) / (0.5 * (previous_dt + older_dt))
                    jerk_dt = 0.5 * (dt + previous_dt)
                    jerk = (
                        acceleration - previous_acceleration
                    ) / jerk_dt
                    if abs(jerk) > jmax * (1.0 + 1.0e-6):
                        return False

        return True

    def _compute_group_joint_path(self, group_id, waypoints, start_state):
        if not waypoints:
            raise SprayPaintPlanningError(f"Group {group_id} has no TCP waypoints.")
        if not self._joint_velocity_limits:
            self._load_joint_velocity_limits()
        limits = self._load_spray_position_limits()
        for name in JOINT_NAMES:
            if (
                name not in self.joint_acceleration_limits
                or name not in self.joint_jerk_limits
                or not math.isfinite(float(self.joint_acceleration_limits[name]))
                or float(self.joint_acceleration_limits[name]) <= 0.0
                or not math.isfinite(float(self.joint_jerk_limits[name]))
                or float(self.joint_jerk_limits[name]) <= 0.0
            ):
                raise SprayPaintPlanningError(
                    f"{name}: acceleration/jerk limits are missing or invalid "
                    "in openarmx_csv_tcp_path.py."
                )

        template = start_state
        if template is None:
            template = self.build_measured_start_state()
        if template is None:
            raise SprayPaintPlanningError("No measured start state is available.")

        start_map = {
            name: float(value)
            for name, value in zip(
                template.joint_state.name, template.joint_state.position
            )
        }
        if any(name not in start_map for name in JOINT_NAMES):
            raise SprayPaintPlanningError("Start state does not contain all seven arm joints.")
        start_q = {name: start_map[name] for name in JOINT_NAMES}
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            if not lower <= start_q[name] <= upper:
                raise SprayPaintPlanningError(
                    f"Measured start {name}={start_q[name]:.5f} is outside URDF limits."
                )

        start_pose = self._get_tcp_fk(template, f"Group {group_id} start FK")
        if start_pose is None:
            raise SprayPaintPlanningError(
                "Could not calculate the TCP FK of the planned initial-approach endpoint."
            )

        start_position_error = self._distance(start_pose, waypoints[0])
        start_orientation_error = self.quaternion_difference(
            start_pose.orientation, waypoints[0].orientation
        )
        if (
            start_position_error > self.verify_position_tolerance
            or start_orientation_error > self.verify_orientation_tolerance
        ):
            raise SprayPaintPlanningError(
                "The planned initial-approach endpoint does not reach the first CSV pose: "
                f"position error={start_position_error * 1000.0:.2f} mm "
                f"(limit={self.verify_position_tolerance * 1000.0:.2f} mm), "
                f"orientation error={math.degrees(start_orientation_error):.3f} deg "
                f"(limit={math.degrees(self.verify_orientation_tolerance):.3f} deg)."
            )

        anchored_waypoints = [self.copy_pose(start_pose)] + [
            self.copy_pose(pose) for pose in waypoints[1:]
        ]
        dense = self._densify_group(anchored_waypoints)
        if len(dense) < 2:
            raise SprayPaintPlanningError("The densified painting path has fewer than two points.")

        # Anchor the spray path at the exact FK pose of the planned approach endpoint.
        # This avoids treating the requested CSV pose as reached when MoveIt only
        # satisfied its pose goal within tolerance.
        if start_position_error > 1.0e-6 or start_orientation_error > math.radians(0.01):
            self.get_logger().warning(
                f"Spray IK group {group_id}: anchoring its first sample to the "
                f"planned approach FK pose (position delta={start_position_error * 1000.0:.2f} mm, "
                f"orientation delta={math.degrees(start_orientation_error):.3f} deg)."
            )

        beam = [{
            "path": [{
                "q": start_q,
                "roll": 0.0,
                "dt": 0.0,
                "cost": 0.0,
            }],
            "q": start_q,
            "cost": 0.0,
        }]

        cumulative_distance = [0.0]
        for index in range(1, len(dense)):
            distance = self._distance(dense[index - 1], dense[index])
            if distance <= 1.0e-8:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: adjacent TCP samples have no translation; "
                    "a constant translational spray speed cannot be assigned."
                )
            cumulative_distance.append(cumulative_distance[-1] + distance)

            expanded = []
            roll_values = (
                [0.0] if index == len(dense) - 1 else self._spray_roll_values
            )
            rejection_counts = {
                "ik_failed": 0,
                "edge_collision": 0,
                "joint_dynamics": 0,
            }
            ik_diagnostics = []
            for parent_index, parent in enumerate(beam):
                for roll in roll_values:
                    rolled_pose = self._pose_with_roll(dense[index], roll)
                    q_values = self._request_spray_ik(
                        rolled_pose, parent["q"], template
                    )
                    if q_values is None:
                        rejection_counts["ik_failed"] += 1
                        ik_diagnostics.append(
                            f"parent={parent_index},roll={math.degrees(roll):+.1f}deg,"
                            f"{self._last_spray_ik_diagnostic}"
                        )
                        continue
                    if not self._collision_free_edge(
                        parent["q"], q_values, template
                    ):
                        rejection_counts["edge_collision"] += 1
                        continue
                    if not self._candidate_within_limits(
                        parent["path"], q_values, distance
                    ):
                        rejection_counts["joint_dynamics"] += 1
                        continue

                    dt = distance / self.tcp_speed
                    cost = self._candidate_cost(
                        parent["path"], q_values, roll, distance
                    )
                    path = list(parent["path"])
                    path.append({
                        "q": q_values,
                        "roll": roll,
                        "dt": dt,
                        "cost": cost,
                    })
                    duplicate = any(
                        max(
                            abs(item["q"][name] - q_values[name])
                            for name in JOINT_NAMES
                        ) < 0.005
                        for item in expanded
                    )
                    if not duplicate:
                        expanded.append({
                            "path": path,
                            "q": q_values,
                            "cost": cost,
                        })

            if not expanded:
                diagnostic_text = "; ".join(ik_diagnostics[:12])
                raise SprayPaintPlanningError(
                    f"Group {group_id}, dense sample {index + 1}/{len(dense)}: "
                    "no feasible IK candidate. "
                    f"Rejected: IK={rejection_counts['ik_failed']}, "
                    f"edge_collision={rejection_counts['edge_collision']}, "
                    f"joint_dynamics={rejection_counts['joint_dynamics']}. "
                    f"IK details: {diagnostic_text or 'none'}"
                )
            expanded.sort(key=lambda item: item["cost"])
            beam = expanded[:self.beam_width]
            self.get_logger().info(
                f"Spray IK group {group_id}: sample {index + 1}/{len(dense)}, "
                f"{len(expanded)} candidates, {len(beam)} retained."
            )

        selected = beam[0]["path"]
        if len(selected) != len(dense):
            raise SprayPaintPlanningError("Internal path reconstruction length mismatch.")

        trajectory = RobotTrajectory()
        jt = trajectory.joint_trajectory
        jt.joint_names = list(JOINT_NAMES)
        jt.header.stamp = self.get_clock().now().to_msg()

        for index, item in enumerate(selected):
            point = JointTrajectoryPoint()
            point.positions = self._joint_vector(item["q"])
            seconds = cumulative_distance[index] / self.tcp_speed
            whole = int(math.floor(seconds))
            point.time_from_start = Duration(
                sec=whole,
                nanosec=int((seconds - whole) * 1_000_000_000),
            )
            jt.points.append(point)

        self._validate_fixed_speed_group(
            group_id, trajectory, dense, cumulative_distance
        )
        self.get_logger().info(
            f"Spray IK group {group_id}: {len(dense)} samples, "
            f"path={cumulative_distance[-1]:.4f} m, "
            f"requested speed={self.tcp_speed:.4f} m/s, "
            f"duration={cumulative_distance[-1] / self.tcp_speed:.3f} s."
        )
        return trajectory, dense

    def _profile(self, trajectory):
        points = trajectory.joint_trajectory.points
        count = len(points)
        if count < 2:
            raise SprayPaintPlanningError("Trajectory needs at least two points.")
        times = [
            point.time_from_start.sec + point.time_from_start.nanosec * 1.0e-9
            for point in points
        ]
        if any(times[index + 1] <= times[index] for index in range(count - 1)):
            raise SprayPaintPlanningError("Trajectory timestamps are not strictly increasing.")

        positions = [list(point.positions) for point in points]
        velocities = [[0.0] * 7 for _ in range(count)]
        accelerations = [[0.0] * 7 for _ in range(count)]
        for i in range(count):
            left = max(0, i - 1)
            right = min(count - 1, i + 1)
            dt = times[right] - times[left]
            if dt <= 0.0:
                continue
            for j in range(7):
                velocities[i][j] = (positions[right][j] - positions[left][j]) / dt
        for i in range(1, count - 1):
            dt = 0.5 * (times[i + 1] - times[i - 1])
            if dt <= 0.0:
                continue
            for j in range(7):
                accelerations[i][j] = (
                    velocities[i + 1][j] - velocities[i - 1][j]
                ) / (2.0 * dt)
        return times, positions, velocities, accelerations

    def _validate_fixed_speed_group(self, group_id, trajectory, dense, distances):
        times, positions, velocities, accelerations = self._profile(trajectory)
        velocity_limits = self._joint_velocity_limits
        acceleration_limits = self.joint_acceleration_limits
        jerk_limits = self.joint_jerk_limits
        worst = {"velocity": 0.0, "acceleration": 0.0, "jerk": 0.0}

        for joint_index, name in enumerate(JOINT_NAMES):
            vmax = velocity_limits[name] * self.velocity_scale
            amax = acceleration_limits[name] * self.acceleration_scale
            jmax = jerk_limits[name]
            for i in range(len(times)):
                worst["velocity"] = max(
                    worst["velocity"], abs(velocities[i][joint_index]) / vmax
                )
                worst["acceleration"] = max(
                    worst["acceleration"], abs(accelerations[i][joint_index]) / amax
                )
            for i in range(1, len(times) - 1):
                dt = times[i + 1] - times[i - 1]
                if dt > 0.0:
                    jerk = (
                        accelerations[i + 1][joint_index]
                        - accelerations[i - 1][joint_index]
                    ) / dt
                    worst["jerk"] = max(worst["jerk"], abs(jerk) / jmax)

        if any(value > 1.0 + 1.0e-6 for value in worst.values()):
            speed_factor = max(
                worst["velocity"],
                math.sqrt(worst["acceleration"]),
                worst["jerk"] ** (1.0 / 3.0),
                1.0,
            )
            feasible_speed = self.tcp_speed / speed_factor
            raise SprayPaintPlanningError(
                f"Group {group_id}: fixed TCP speed {self.tcp_speed:.4f} m/s "
                "violates OpenArmX joint limits. "
                f"Ratios: velocity={worst['velocity']:.3f}, "
                f"acceleration={worst['acceleration']:.3f}, "
                f"jerk={worst['jerk']:.3f}. "
                f"Approximate maximum uniform TCP speed for this joint path: "
                f"{feasible_speed:.4f} m/s. "
                "No local slowdown or motion command was applied."
            )

        self.get_logger().info(
            f"Spray IK group {group_id}: fixed-speed joint checks passed; "
            f"max ratios velocity={worst['velocity']:.3f}, "
            f"acceleration={worst['acceleration']:.3f}, jerk={worst['jerk']:.3f}."
        )

    def plan_group_locally(self, group_id, waypoints, start_state, global_start_wp):
        """Return one preflighted, fixed-TCP-speed joint trajectory per group."""
        label = f"Spray functional-redundancy group {group_id}"
        self._emit_status(
            "SPRAY_IK_GROUP_START",
            f"{label}: optimizing the CSV path and local spray-axis roll.",
        )
        try:
            trajectory, dense = self._compute_group_joint_path(
                group_id, waypoints, start_state
            )
            endpoint_state = self.trajectory_end_state(trajectory, label)
            if endpoint_state is None:
                raise SprayPaintPlanningError("Could not construct the planned endpoint state.")
            self._emit_status(
                "SPRAY_IK_GROUP_COMPLETED",
                f"{label}: roll-redundant IK and fixed-speed joint checks passed.",
                extra=(
                    f'{{"dense_waypoints":{len(dense)},'
                    f'"roll_candidates":{len(self._spray_roll_values)},'
                    f'"tcp_speed_m_s":{self.tcp_speed:.6f}}}'
                ),
            )
            return [{
                "trajectory": trajectory,
                "label": label,
                "waypoints": waypoints,
                "timeline_start_wp": global_start_wp,
            }], endpoint_state
        except Exception as error:
            self._emit_status("SPRAY_IK_GROUP_FAILED", f"{label}: {error}")
            self.get_logger().error(f"{label}: {error}")
            return None

    def _combine_planned_trajectories(self, plan_queue, label):
        """Merge trajectories while preserving their planned timestamps."""
        motion_items = [
            item for item in plan_queue
            if item.get("kind") in ("approach", "group_segment", "transition")
        ]
        if not motion_items:
            raise SprayPaintPlanningError(f"{label}: no motion segments were planned.")

        current = self._joint_state
        if (
            current is None
            or self._joint_state_received_at is None
            or time.monotonic() - self._joint_state_received_at > 0.5
        ):
            current = self.get_stable_joint_state(timeout_sec=5.0)
        if current is None:
            raise SprayPaintPlanningError(f"{label}: fresh joint feedback is unavailable.")
        current_map = dict(zip(current.name, current.position))

        combined = RobotTrajectory()
        combined.joint_trajectory.joint_names = list(JOINT_NAMES)
        combined.joint_trajectory.header.stamp = self.get_clock().now().to_msg()
        start = JointTrajectoryPoint()
        start.positions = [float(current_map[name]) for name in JOINT_NAMES]
        start.time_from_start = Duration(sec=0, nanosec=0)
        combined.joint_trajectory.points.append(start)

        previous = list(start.positions)
        elapsed = 0.0
        for item in motion_items:
            source = item["trajectory"].joint_trajectory
            if list(source.joint_names) != list(JOINT_NAMES) or not source.points:
                raise SprayPaintPlanningError(
                    f"{label}: {item.get('label', 'segment')} has invalid joint data."
                )
            first = list(source.points[0].positions)
            gap = max(abs(first[i] - previous[i]) for i in range(7))
            if gap > 0.05:
                raise SprayPaintPlanningError(
                    f"{label}: discontinuous boundary before {item.get('label')}; "
                    f"joint gap={gap:.6f} rad."
                )

            source_times = [
                point.time_from_start.sec + point.time_from_start.nanosec * 1.0e-9
                for point in source.points
            ]
            if any(
                source_times[i + 1] < source_times[i]
                for i in range(len(source_times) - 1)
            ):
                raise SprayPaintPlanningError(
                    f"{label}: non-monotonic source timestamps in {item.get('label')}."
                )

            for point_index, source_point in enumerate(source.points):
                positions = [float(value) for value in source_point.positions]
                if len(positions) != 7:
                    raise SprayPaintPlanningError(
                        f"{label}: invalid joint vector in {item.get('label')}."
                    )
                if max(abs(positions[i] - previous[i]) for i in range(7)) <= 1.0e-8:
                    continue

                point = JointTrajectoryPoint()
                point.positions = positions
                relative = source_times[point_index]
                absolute = elapsed + relative
                if combined.joint_trajectory.points:
                    last = combined.joint_trajectory.points[-1]
                    last_time = (
                        last.time_from_start.sec
                        + last.time_from_start.nanosec * 1.0e-9
                    )
                    absolute = max(absolute, last_time + 1.0e-4)
                whole = int(math.floor(absolute))
                point.time_from_start = Duration(
                    sec=whole,
                    nanosec=int((absolute - whole) * 1_000_000_000),
                )
                combined.joint_trajectory.points.append(point)
                previous = positions

            if source_times:
                elapsed = (
                    combined.joint_trajectory.points[-1].time_from_start.sec
                    + combined.joint_trajectory.points[-1].time_from_start.nanosec * 1.0e-9
                )

        if len(combined.joint_trajectory.points) < 2:
            raise SprayPaintPlanningError(f"{label}: merged trajectory is empty.")
        return combined

    def _retime_trajectory_for_tcp_speed(self, trajectory, label):
        """Do not stretch the spray trajectory; validate its assigned time law."""
        jt = trajectory.joint_trajectory
        if len(jt.points) < 2 or list(jt.joint_names) != list(JOINT_NAMES):
            raise SprayPaintPlanningError(
                f"{label}: expected a non-empty seven-joint trajectory."
            )
        self._load_joint_velocity_limits()
        self._load_spray_position_limits()
        times, positions, velocities, accelerations = self._profile(trajectory)
        position_limits = self._spray_position_limits

        worst_velocity = (0.0, "", 0.0)
        worst_acceleration = (0.0, "", 0.0)
        worst_jerk = (0.0, "", 0.0)
        for joint_index, name in enumerate(JOINT_NAMES):
            lower, upper = position_limits[name]
            vmax = self._joint_velocity_limits[name] * self.velocity_scale
            amax = self.joint_acceleration_limits[name] * self.acceleration_scale
            jmax = self.joint_jerk_limits[name]
            for index in range(len(times)):
                q = positions[index][joint_index]
                if q < lower - 1.0e-8 or q > upper + 1.0e-8:
                    raise SprayPaintPlanningError(
                        f"{name} position {q:.6f} violates [{lower:.6f}, {upper:.6f}]."
                    )
                ratio = abs(velocities[index][joint_index]) / vmax
                if ratio > worst_velocity[0]:
                    worst_velocity = (ratio, name, velocities[index][joint_index])
                ratio = abs(accelerations[index][joint_index]) / amax
                if ratio > worst_acceleration[0]:
                    worst_acceleration = (ratio, name, accelerations[index][joint_index])
            for index in range(1, len(times) - 1):
                dt = times[index + 1] - times[index - 1]
                if dt <= 0.0:
                    continue
                jerk = (
                    accelerations[index + 1][joint_index]
                    - accelerations[index - 1][joint_index]
                ) / dt
                ratio = abs(jerk) / jmax
                if ratio > worst_jerk[0]:
                    worst_jerk = (ratio, name, jerk)

        failures = [
            ("velocity", worst_velocity),
            ("acceleration", worst_acceleration),
            ("jerk", worst_jerk),
        ]
        exceeded = [
            f"{label_name}={item[0]:.3f} ({item[1]}, value={item[2]:.5f})"
            for label_name, item in failures if item[0] > 1.0 + 1.0e-6
        ]
        if exceeded:
            speed_factor = max(
                worst_velocity[0],
                math.sqrt(worst_acceleration[0]),
                worst_jerk[0] ** (1.0 / 3.0),
                1.0,
            )
            feasible_speed = self.tcp_speed / speed_factor
            raise SprayPaintPlanningError(
                "The fixed-speed trajectory violates OpenArmX limits: "
                + "; ".join(exceeded)
                + f". Approximate maximum uniform TCP speed for this joint path: "
                f"{feasible_speed:.4f} m/s. "
                "Time scaling was intentionally not applied because it would "
                "change the specified constant painting speed."
            )

        self.get_logger().info(
            f"{label}: fixed time law preserved; "
            f"max ratios velocity={worst_velocity[0]:.3f}, "
            f"acceleration={worst_acceleration[0]:.3f}, "
            f"jerk={worst_jerk[0]:.3f}."
        )
        return trajectory


def main(args=None):
    parser = argparse.ArgumentParser(
        description="OpenArmX spray-paint functional-redundancy IK planner."
    )
    parser.add_argument("--csv", dest="csv_file", default=None)
    parser.add_argument("--executed-csv", default=None)
    parser.add_argument("--ready-file", default=None)
    parser.add_argument("--trigger-file", default=None)
    parser.add_argument("--velocity-scale", type=float, default=0.20)
    parser.add_argument("--tcp-speed", type=float, default=0.25)
    parser.add_argument("--acceleration-scale", type=float, default=0.40)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--verify-position-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--verify-orientation-tolerance-deg", type=float, default=3.0)
    parser.add_argument("--max-tcp-spacing-mm", type=float, default=10.0)
    parser.add_argument("--max-orientation-step-deg", type=float, default=5.0)
    parser.add_argument("--disable-collision-checking", action="store_true")
    parser.add_argument("--require-complete-preflight", action="store_true")
    options, ros_args = parser.parse_known_args(args)

    if options.disable_collision_checking:
        import os
        if os.environ.get("OPENARMX_SIMULATION_MODE") != "1":
            parser.error("Collision checking may only be disabled in simulation mode.")
    if options.require_complete_preflight and options.disable_collision_checking:
        parser.error("Complete preflight requires collision checking.")
    if not 0.0 < options.velocity_scale <= 1.0:
        parser.error("--velocity-scale must be in (0, 1].")
    if not 0.0 < options.acceleration_scale <= 1.0:
        parser.error("--acceleration-scale must be in (0, 1].")
    if not math.isfinite(options.tcp_speed) or options.tcp_speed <= 0.0:
        parser.error("--tcp-speed must be finite and positive.")
    if DEFAULT_ROLL_MIN_DEG > DEFAULT_ROLL_MAX_DEG:
        parser.error("DEFAULT_ROLL_MIN_DEG must not exceed DEFAULT_ROLL_MAX_DEG.")
    if DEFAULT_ROLL_STEP_DEG <= 0.0 or options.beam_width < 1:
        parser.error("DEFAULT_ROLL_STEP_DEG and beam width must be positive.")
    if not 0.1 <= options.verify_position_tolerance_mm <= 50.0:
        parser.error("--verify-position-tolerance-mm must be between 0.1 and 50.")
    if not 0.1 <= options.verify_orientation_tolerance_deg <= 180.0:
        parser.error("--verify-orientation-tolerance-deg must be between 0.1 and 180.")

    rclpy.init(args=ros_args)
    node = None
    try:
        node = OpenArmXSprayPaintIK(
            csv_file=options.csv_file,
            executed_csv_file=options.executed_csv,
            ready_file=options.ready_file,
            trigger_file=options.trigger_file,
            velocity_scale=options.velocity_scale,
            tcp_speed=options.tcp_speed,
            acceleration_scale=options.acceleration_scale,
            verify_position_tolerance_mm=options.verify_position_tolerance_mm,
            verify_orientation_tolerance_degrees=options.verify_orientation_tolerance_deg,
            collision_checking=not options.disable_collision_checking,
            require_complete_preflight=options.require_complete_preflight,
            beam_width=options.beam_width,
            max_tcp_spacing=options.max_tcp_spacing_mm / 1000.0,
            max_orientation_step_deg=options.max_orientation_step_deg,
        )
        success = node.run()
        return 0 if success else 1
    except KeyboardInterrupt:
        if node is not None:
            node._emit_status("ROBOT_STOP", "User interrupt (Ctrl+C)")
        return 130
    except Exception as error:
        if node is not None:
            node.get_logger().error(f"Spray-paint planner failed: {error}")
        else:
            print(f"[SPRAY IK ERROR] {error}", file=sys.stderr)
        return 2
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
