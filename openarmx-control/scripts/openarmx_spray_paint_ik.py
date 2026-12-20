#!/usr/bin/env python3
"""OpenArmX spray-paint planner using Cartesian-seeded constrained joint splines.

MoveIt supplies a Cartesian IK seed. A low-dimensional spline optimizer then
enforces TCP pose and joint position, velocity, and acceleration constraints.
Jerk is a low-weight objective and an advisory final diagnostic.
"""

import argparse
import copy
import math
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import RobotState, RobotTrajectory
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.srv import GetStateValidity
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

# Allowed TCP-local-Z roll freedom used by the redundant joint spline.
DEFAULT_ROLL_MIN_DEG = -30.0
DEFAULT_ROLL_MAX_DEG = 30.0


class SprayPaintPlanningError(RuntimeError):
    pass


class OpenArmXSprayPaintIK(OpenArmXCSVCircle):
    """CSV painting executor with Cartesian-seeded constrained joint-spline optimization."""

    def __init__(
        self,
        *args,
        roll_min_deg=DEFAULT_ROLL_MIN_DEG,
        roll_max_deg=DEFAULT_ROLL_MAX_DEG,
        max_tcp_spacing=0.010,
        max_orientation_step_deg=5.0,
        max_joint_collision_step=0.05,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Use configured joint limits without multiplying them.
        # Spray planning must never execute an approach-only partial job.
        self.require_complete_preflight = True
        self.tcp_speed = float(kwargs.get("tcp_speed", self.tcp_speed))
        self._requested_tcp_speed = self.tcp_speed
        # The painting TCP speed is a fixed process requirement.
        if abs(self._requested_tcp_speed-0.5)>1.0e-6:
            raise ValueError("Spray painting TCP speed is fixed at 0.5000 m/s.")
        self._group_planned_speeds = {}
        self._planning_timeout_seconds = 90.0
        self._planning_deadline = None
        self.roll_min = math.radians(float(roll_min_deg))
        self.roll_max = math.radians(float(roll_max_deg))
        self.max_tcp_spacing = float(max_tcp_spacing)
        self.max_orientation_step = math.radians(float(max_orientation_step_deg))
        self.max_joint_collision_step = float(max_joint_collision_step)

        if self.roll_min > self.roll_max:
            raise ValueError("roll_min_deg must not exceed roll_max_deg.")
        if self.max_tcp_spacing <= 0.0 or self.max_joint_collision_step <= 0.0:
            raise ValueError("TCP and collision sampling steps must be positive.")

        self.state_validity_client = self.create_client(
            GetStateValidity, "/check_state_validity"
        )
        self.parameter_client = self.create_client(
            GetParameters, "/move_group/get_parameters"
        )
        self._spray_position_limits = None
        self._spray_urdf_xml = None
        self._spray_kinematic_chain = None
        self._state_validity_query_count = 0

        self.get_logger().info(
            "Spray-paint planner initialized: Cartesian-seeded constrained joint spline; "
            "hard pose, position, velocity and acceleration limits; low jerk weight; "
            f"roll bounds={math.degrees(self.roll_min):.1f}..{math.degrees(self.roll_max):.1f} deg; "
            f"TCP speed={self.tcp_speed:.4f} m/s."
        )

    def run(self):
        """Apply one shared wall-clock budget to the complete preflight job."""
        self._begin_planning_budget()
        try:
            return super().run()
        finally:
            self._planning_deadline = None

    def compute_pose_goal_plan(
        self, target_pose, label, use_measured_start_state=False,
        start_state=None, recovery_scaling=False,
    ):
        """Plan the approach to the actual first CSV pose, then retime it."""
        self._check_planning_deadline(f"{label}: before MoveGroup planning")
        if not label.startswith("Initial approach"):
            return super().compute_pose_goal_plan(
                target_pose,
                label,
                use_measured_start_state=use_measured_start_state,
                start_state=start_state,
                recovery_scaling=recovery_scaling,
            )

        collision_checking_enabled = self.collision_checking_enabled
        self.collision_checking_enabled = True
        try:
            self.get_logger().info(
                f"{label}: MoveGroup target is the actual first CSV painting pose; "
                "no offset lead-in target is used. The geometric path is planned "
                "first, then its timestamps are allocated for 0.5000 m/s TCP speed "
                "subject to joint velocity and acceleration limits; jerk is advisory."
            )
            trajectory = super().compute_pose_goal_plan(
                target_pose,
                label,
                use_measured_start_state=use_measured_start_state,
                start_state=start_state,
                recovery_scaling=recovery_scaling,
            )
            self._check_planning_deadline(f"{label}: after MoveGroup planning")
            if trajectory is None:
                return None

            requested_speed = float(self._requested_tcp_speed)
            original_speed = float(self.tcp_speed)
            try:
                # The base retimer uses a 1.55 safety multiplier in its
                # TCP-distance lower bound. Compensate so its baseline is
                # distance / requested_speed for this approach only.
                self.tcp_speed = 1.55 * requested_speed
                original_jerk_limits = self.joint_jerk_limits
                # Jerk is advisory: keep it out of approach retiming and report it
                # in the final merged-trajectory verification instead.
                self.joint_jerk_limits = {
                    name: 1.0e12 for name in original_jerk_limits
                }
                try:
                    trajectory = OpenArmXCSVCircle._retime_trajectory_for_tcp_speed(
                        self, trajectory, f"{label} (TCP {requested_speed:.4f} m/s)"
                    )
                finally:
                    self.joint_jerk_limits = original_jerk_limits
            finally:
                self.tcp_speed = original_speed

            joint_state = self.get_stable_joint_state(timeout_sec=5.0)
            if joint_state is None:
                raise SprayPaintPlanningError(
                    f"{label}: fresh joint state unavailable for TCP-speed verification."
                )
            full_joint_map = {
                name: float(value)
                for name, value in zip(joint_state.name, joint_state.position)
                if math.isfinite(float(value))
            }
            tcp_poses = []
            for point_index, point in enumerate(trajectory.joint_trajectory.points):
                merged = dict(full_joint_map)
                merged.update(dict(zip(
                    trajectory.joint_trajectory.joint_names, point.positions
                )))
                state = RobotState()
                state.joint_state.name = list(merged.keys())
                state.joint_state.position = [
                    merged[name] for name in state.joint_state.name
                ]
                state.is_diff = True
                pose = self._get_tcp_fk(
                    state, f"{label} speed verification {point_index + 1}"
                )
                if pose is None:
                    raise SprayPaintPlanningError(
                        f"{label}: TCP FK failed during approach speed verification."
                    )
                tcp_poses.append(pose)

            segment_speeds = []
            points = trajectory.joint_trajectory.points
            for index in range(1, len(points)):
                dt = (
                    points[index].time_from_start.sec
                    + points[index].time_from_start.nanosec * 1.0e-9
                    - points[index - 1].time_from_start.sec
                    - points[index - 1].time_from_start.nanosec * 1.0e-9
                )
                distance = self._distance(tcp_poses[index - 1], tcp_poses[index])
                if distance > 1.0e-5:
                    if dt <= 0.0:
                        raise SprayPaintPlanningError(
                            f"{label}: non-positive duration in a TCP translation segment."
                        )
                    segment_speeds.append(distance / dt)

            if not segment_speeds:
                raise SprayPaintPlanningError(
                    f"{label}: MoveGroup path contains no translational TCP segments."
                )
            minimum_speed = min(segment_speeds)
            maximum_speed = max(segment_speeds)
            speed_tolerance = max(0.005, requested_speed * 0.02)
            if minimum_speed < requested_speed - speed_tolerance:
                self.get_logger().warning(
                    f"{label}: MoveGroup approach required longer segment "
                    f"durations to satisfy joint dynamics. Requested TCP speed="
                    f"{requested_speed:.4f} m/s; actual segment range="
                    f"{minimum_speed:.4f}..{maximum_speed:.4f} m/s. "
                    "The slower approach timing is accepted; painting speed "
                    "settings are unchanged."
                )
            else:
                self.get_logger().info(
                    f"{label}: MoveGroup approach timing passed at requested "
                    f"TCP speed={requested_speed:.4f} m/s; actual segment range="
                    f"{minimum_speed:.4f}..{maximum_speed:.4f} m/s."
                )
            self.get_logger().info(
                f"{label}: MoveGroup approach accepted after joint velocity, "
                "and acceleration retiming; jerk is advisory."
            )
            return trajectory
        except Exception as error:
            self.get_logger().error(
                f"{label}: MoveGroup approach or TCP/dynamic retiming failed: {error}"
            )
            return None
        finally:
            self.collision_checking_enabled = collision_checking_enabled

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

    def _begin_planning_budget(self):
        self._planning_deadline = time.monotonic() + self._planning_timeout_seconds
        self.get_logger().info(
            f"Whole-path spray IK planning budget: "
            f"{self._planning_timeout_seconds:.1f} seconds."
        )

    def _check_planning_deadline(self, stage="planning"):
        if self._planning_deadline is None:
            return
        remaining = self._planning_deadline - time.monotonic()
        if remaining <= 0.0:
            raise SprayPaintPlanningError(
                f"Spray IK planning exceeded the hard "
                f"{self._planning_timeout_seconds:.1f}-second limit during {stage}; "
                "all remaining solver candidates and retries were cancelled."
            )

    def _planning_time_remaining(self):
        if self._planning_deadline is None:
            return self._planning_timeout_seconds
        return max(0.0, self._planning_deadline - time.monotonic())

    def _load_spray_position_limits(self):
        if self._spray_position_limits is not None:
            return self._spray_position_limits
        self._check_planning_deadline("loading active MoveIt URDF")
        wait_limit = min(10.0, self._planning_time_remaining())
        if wait_limit <= 0.0 or not self.parameter_client.wait_for_service(
            timeout_sec=wait_limit
        ):
            raise SprayPaintPlanningError(
                "/move_group/get_parameters is unavailable within the remaining "
                "spray IK planning budget; cannot verify the active URDF."
            )

        request = GetParameters.Request()
        request.names = ["robot_description"]
        future = self.parameter_client.call_async(request)
        wait_limit = min(10.0, self._planning_time_remaining())
        if wait_limit <= 0.0:
            raise SprayPaintPlanningError(
                "Spray IK planning deadline expired while loading the active MoveIt URDF."
            )
        rclpy.spin_until_future_complete(self, future, timeout_sec=wait_limit)
        self._check_planning_deadline("reading active MoveIt URDF")
        if not future.done() or future.result() is None:
            raise SprayPaintPlanningError(
                "Could not read robot_description from the active MoveIt instance."
            )
        values = future.result().values
        if len(values) != 1 or not values[0].string_value:
            raise SprayPaintPlanningError("MoveIt robot_description is empty.")

        self._spray_urdf_xml = values[0].string_value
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

    def _state_is_valid(self, q_values, template, context="unspecified sample"):
        if not self.collision_checking_enabled:
            return True
        self._check_planning_deadline(f"waiting for collision service ({context})")
        service_wait = min(3.0, self._planning_time_remaining())
        if service_wait <= 0.0 or not self.state_validity_client.wait_for_service(
            timeout_sec=service_wait
        ):
            raise SprayPaintPlanningError(
                "Collision checking is enabled, but /check_state_validity is unavailable "
                "within the remaining spray IK planning budget."
            )
        request = GetStateValidity.Request()
        request.robot_state = self._make_robot_state(q_values, template)
        request.group_name = self.group_name
        self._state_validity_query_count += 1
        query_number = self._state_validity_query_count
        started = time.monotonic()
        self._check_planning_deadline(f"collision validation ({context})")
        future = self.state_validity_client.call_async(request)
        wait_limit = min(10.0, self._planning_time_remaining())
        if wait_limit <= 0.0:
            raise SprayPaintPlanningError(
                f"Spray IK planning exceeded the hard "
                f"{self._planning_timeout_seconds:.1f}-second limit before "
                f"collision validation ({context})."
            )
        rclpy.spin_until_future_complete(self, future, timeout_sec=wait_limit)
        elapsed = time.monotonic() - started
        self._check_planning_deadline(f"collision validation ({context})")
        if not future.done() or future.result() is None:
            self.get_logger().error(
                f"MoveIt state-validity query timed out: query={query_number}, "
                f"location={context}, waited={elapsed:.2f}s."
            )
            raise SprayPaintPlanningError(
                "MoveIt state-validity query timed out after 10.0 s "
                f"(query {query_number}, {context}); refusing an unverified path."
            )
        if query_number == 1 or query_number % 25 == 0 or elapsed >= 1.0:
            self.get_logger().info(
                f"Collision validation progress: query={query_number}, "
                f"location={context}, response={elapsed:.3f}s."
            )
        return bool(future.result().valid)

    def _collision_free_edge(
        self, first, second, template, edge_index=None, edge_count=None
    ):
        maximum_delta = max(
            abs(second[name] - first[name]) for name in JOINT_NAMES
        )
        steps = max(1, int(math.ceil(maximum_delta / self.max_joint_collision_step)))
        # Both edge endpoints are checked by the dense-sample loop. Check only
        # interior states here to avoid duplicate MoveIt validity requests.
        for step in range(1, steps):
            ratio = step / float(steps)
            q_values = {
                name: first[name] + ratio * (second[name] - first[name])
                for name in JOINT_NAMES
            }
            context = (
                f"edge {edge_index}/{edge_count} interpolation {step}/{steps}"
                if edge_index is not None and edge_count is not None
                else f"edge interpolation {step}/{steps}"
            )
            if not self._state_is_valid(q_values, template, context=context):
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

    @staticmethod
    def _rpy_matrix(rpy):
        roll, pitch, yaw = rpy
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array([
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ], dtype=float)

    @staticmethod
    def _axis_rotation(axis, angle):
        axis = np.asarray(axis, dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1.0e-12:
            raise SprayPaintPlanningError("URDF joint has a zero rotation axis.")
        x, y, z = axis / norm
        c, s, one = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
        return np.array([
            [c + x*x*one, x*y*one - z*s, x*z*one + y*s],
            [y*x*one + z*s, c + y*y*one, y*z*one - x*s],
            [z*x*one - y*s, z*y*one + x*s, c + z*z*one],
        ], dtype=float)

    def _load_spray_kinematic_chain(self):
        if self._spray_kinematic_chain is not None:
            return self._spray_kinematic_chain
        self._load_spray_position_limits()
        root = ET.fromstring(self._spray_urdf_xml)
        child_map = {}
        for element in root.findall("joint"):
            parent = element.find("parent")
            child = element.find("child")
            if parent is None or child is None:
                continue
            child_map[child.get("link")] = element

        reverse_chain = []
        link = self.tcp_link
        while link != self.base_frame:
            joint = child_map.get(link)
            if joint is None:
                raise SprayPaintPlanningError(
                    f"URDF has no kinematic path from {self.base_frame} to {self.tcp_link}."
                )
            reverse_chain.append(joint)
            parent = joint.find("parent")
            link = parent.get("link")
        chain = []
        moving_names = []
        for joint in reversed(reverse_chain):
            origin = joint.find("origin")
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if origin is not None:
                if origin.get("xyz"):
                    xyz = [float(v) for v in origin.get("xyz").split()]
                if origin.get("rpy"):
                    rpy = [float(v) for v in origin.get("rpy").split()]
            axis_element = joint.find("axis")
            axis = [0.0, 0.0, 1.0]
            if axis_element is not None and axis_element.get("xyz"):
                axis = [float(v) for v in axis_element.get("xyz").split()]
            item = {
                "name": joint.get("name"),
                "type": joint.get("type"),
                "xyz": np.asarray(xyz, dtype=float),
                "rpy": np.asarray(rpy, dtype=float),
                "axis": np.asarray(axis, dtype=float),
            }
            chain.append(item)
            if item["type"] in ("revolute", "continuous", "prismatic"):
                moving_names.append(item["name"])
        if moving_names != JOINT_NAMES:
            raise SprayPaintPlanningError(
                "URDF TCP chain does not contain the seven OpenArmX joints "
                f"in expected order: {moving_names}"
            )
        self._spray_kinematic_chain = chain
        self.get_logger().info(
            f"Loaded URDF kinematic chain {self.base_frame} -> {self.tcp_link} "
            f"({len(chain)} joints; seven actuated joints)."
        )
        return chain

    def _fk_and_jacobian(self, q_vector):
        chain = self._load_spray_kinematic_chain()
        q_map = dict(zip(JOINT_NAMES, [float(v) for v in q_vector]))
        transform = np.eye(4, dtype=float)
        joint_origins = {}
        joint_axes = {}
        joint_types = {}
        for item in chain:
            origin = np.eye(4, dtype=float)
            origin[:3, :3] = self._rpy_matrix(item["rpy"])
            origin[:3, 3] = item["xyz"]
            transform = transform @ origin
            name = item["name"]
            kind = item["type"]
            if kind in ("revolute", "continuous", "prismatic"):
                axis_world = transform[:3, :3] @ item["axis"]
                joint_origins[name] = transform[:3, 3].copy()
                joint_axes[name] = axis_world
                joint_types[name] = kind
                value = q_map[name]
                motion = np.eye(4, dtype=float)
                if kind in ("revolute", "continuous"):
                    motion[:3, :3] = self._axis_rotation(item["axis"], value)
                else:
                    motion[:3, 3] = item["axis"] * value
                transform = transform @ motion
        position = transform[:3, 3].copy()
        jacobian = np.zeros((6, 7), dtype=float)
        for index, name in enumerate(JOINT_NAMES):
            axis = joint_axes[name]
            if joint_types[name] in ("revolute", "continuous"):
                jacobian[:3, index] = np.cross(axis, position - joint_origins[name])
                jacobian[3:, index] = axis
            else:
                jacobian[:3, index] = axis
        return position, transform[:3, :3].copy(), jacobian

    @staticmethod
    def _quaternion_matrix(quaternion):
        x, y, z, w = [float(v) for v in quaternion]
        norm = math.sqrt(x*x + y*y + z*z + w*w)
        if norm < 1.0e-12:
            raise SprayPaintPlanningError("Target pose contains a zero quaternion.")
        x, y, z, w = x/norm, y/norm, z/norm, w/norm
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ], dtype=float)

    def _target_matrix(self, pose, roll):
        q = self._pose_quaternion(pose)
        rotation = self._quaternion_matrix(q)
        rotation = rotation @ self._axis_rotation((0.0, 0.0, 1.0), roll)
        return np.asarray([
            [pose.position.x, rotation[0, 0], rotation[0, 1], rotation[0, 2]],
            [pose.position.y, rotation[1, 0], rotation[1, 1], rotation[1, 2]],
            [pose.position.z, rotation[2, 0], rotation[2, 1], rotation[2, 2]],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)

    @staticmethod
    def _pose_residual(actual_position, actual_rotation, target):
        target_position = target[:3, 0]
        target_rotation = target[:3, 1:4]
        position_error = actual_position - target_position
        orientation_error = 0.5 * sum(
            (np.cross(target_rotation[:, axis], actual_rotation[:, axis])
             for axis in range(3)),
            np.zeros(3, dtype=float),
        )
        return np.concatenate((position_error, orientation_error))

    def _compute_group_joint_path(self, group_id, waypoints, start_state):
        return self._compute_group_joint_path_at_speed(group_id, waypoints, start_state)

    def _compute_group_joint_path_at_speed(self, group_id, waypoints, start_state):
        """Optimize a low-dimensional joint spline around a MoveIt Cartesian seed."""
        from scipy.interpolate import CubicSpline
        from scipy.optimize import minimize

        self._check_planning_deadline(f"group {group_id}: Cartesian seed")
        self._load_joint_velocity_limits()
        limits = self._load_spray_position_limits()
        dense = self._densify_group(waypoints)
        if len(dense) < 4:
            raise SprayPaintPlanningError(f"Group {group_id}: too few Cartesian samples.")
        # The CSV tool orientation can be unnecessarily restrictive for a
        # redundant 7-DOF arm. Search smooth TCP-local-Z roll profiles before
        # declaring the Cartesian seed unreachable. The first pose remains
        # exactly aligned with the measured approach endpoint.
        target_xyz_for_seed=np.asarray([
            [p.position.x,p.position.y,p.position.z] for p in dense
        ],dtype=float)
        seed_path_s=np.r_[
            0.0,
            np.cumsum(np.linalg.norm(np.diff(target_xyz_for_seed,axis=0),axis=1))
        ]
        seed_path_length=float(seed_path_s[-1])
        if seed_path_length<=1.0e-6:
            raise SprayPaintPlanningError(
                f"Group {group_id}: Cartesian seed path has no translational length."
            )
        roll_candidates=np.linspace(self.roll_min,self.roll_max,7).tolist()
        roll_candidates=sorted(
            {round(float(value),9) for value in roll_candidates}
            | {round(float(min(max(0.0,self.roll_min),self.roll_max)),9)},
            key=abs,
        )
        seed_start_state=(
            copy.deepcopy(start_state)
            if start_state is not None
            else self.build_measured_start_state()
        )
        if seed_start_state is None:
            raise SprayPaintPlanningError(
                f"Group {group_id}: no valid RobotState for Cartesian roll-seed search."
            )
        seed_start_pose=self._get_tcp_fk(
            seed_start_state,f"Group {group_id} Cartesian seed start"
        )
        seed_trajectory=None
        seed_failures=[]
        for candidate_index,final_roll in enumerate(roll_candidates, start=1):
            self._check_planning_deadline(
                f"group {group_id}: Cartesian roll seed {candidate_index}/{len(roll_candidates)}"
            )
            ramp_length=max(0.03,0.20*seed_path_length)
            candidate_waypoints=[]
            for pose_index,pose in enumerate(dense):
                progress=min(1.0,float(seed_path_s[pose_index])/ramp_length)
                smooth_progress=progress*progress*(3.0-2.0*progress)
                candidate_waypoints.append(
                    self._pose_with_roll(pose,final_roll*smooth_progress)
                )

            planning_waypoints=candidate_waypoints
            if seed_start_pose is not None:
                while (
                    planning_waypoints
                    and self.tcp_poses_match(planning_waypoints[0],seed_start_pose)
                ):
                    planning_waypoints=planning_waypoints[1:]
            if not planning_waypoints:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: all Cartesian seed waypoints already match start pose."
                )

            request=GetCartesianPath.Request()
            request.header.frame_id=self.base_frame
            request.header.stamp=self.get_clock().now().to_msg()
            request.start_state=copy.deepcopy(seed_start_state)
            request.group_name=self.group_name
            request.link_name=self.tcp_link
            request.waypoints=planning_waypoints
            request.max_step=self.max_step
            request.jump_threshold=self.jump_threshold
            request.avoid_collisions=self.collision_checking_enabled
            request.max_velocity_scaling_factor=self.velocity_scale
            request.max_acceleration_scaling_factor=self.acceleration_scale

            service_wait=min(10.0,self._planning_time_remaining())
            if service_wait<=0.0 or not self.cartesian_client.wait_for_service(
                timeout_sec=service_wait
            ):
                raise SprayPaintPlanningError(
                    "MoveIt /compute_cartesian_path unavailable during roll-seed search."
                )
            future=self.cartesian_client.call_async(request)
            call_wait=min(60.0,self._planning_time_remaining())
            if call_wait<=0.0:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: planning deadline expired during Cartesian roll search."
                )
            rclpy.spin_until_future_complete(self,future,timeout_sec=call_wait)
            self._check_planning_deadline(
                f"group {group_id}: Cartesian roll seed response"
            )
            if not future.done() or future.result() is None:
                seed_failures.append(
                    f"roll={math.degrees(final_roll):+.1f}deg: no response/timeout"
                )
                continue

            response=future.result()
            if response.error_code.val!=1:
                seed_failures.append(
                    f"roll={math.degrees(final_roll):+.1f}deg: "
                    f"MoveIt error={response.error_code.val}"
                )
                continue
            fraction=float(response.fraction)
            self.get_logger().info(
                f"Group {group_id}: Cartesian roll seed "
                f"{candidate_index}/{len(roll_candidates)} "
                f"(final local-Z roll={math.degrees(final_roll):+.1f}deg): "
                f"fraction={fraction:.4f}."
            )
            if fraction<self.minimum_fraction:
                partial=response.solution.joint_trajectory
                endpoint=(
                    [float(v) for v in partial.points[-1].positions]
                    if partial.points else []
                )
                seed_failures.append(
                    f"roll={math.degrees(final_roll):+.1f}deg: "
                    f"fraction={fraction:.4f}, partial_points={len(partial.points)}, "
                    f"partial_endpoint={endpoint}"
                )
                continue
            candidate_trajectory=response.solution
            if not self.validate_trajectory(
                candidate_trajectory,
                f"Group {group_id} Cartesian optimization seed "
                f"(roll {math.degrees(final_roll):+.1f}deg)",
            ):
                seed_failures.append(
                    f"roll={math.degrees(final_roll):+.1f}deg: trajectory validation failed"
                )
                continue
            seed_trajectory=candidate_trajectory
            self.get_logger().info(
                f"Group {group_id}: complete Cartesian seed found with "
                f"local-Z roll profile ending at {math.degrees(final_roll):+.1f}deg."
            )
            break

        if seed_trajectory is None:
            raise SprayPaintPlanningError(
                f"Group {group_id}: no complete Cartesian seed found after "
                f"{len(roll_candidates)} smooth local-Z roll profiles. "
                + " | ".join(seed_failures)
            )
        source = seed_trajectory.joint_trajectory
        names = list(source.joint_names)
        if not source.points or any(n not in names for n in JOINT_NAMES):
            raise SprayPaintPlanningError(f"Group {group_id}: invalid seven-joint Cartesian seed.")
        state = start_state if start_state is not None else self.build_measured_start_state()
        if state is None:
            raise SprayPaintPlanningError(f"Group {group_id}: start RobotState unavailable.")
        start_map = {n:float(v) for n,v in zip(state.joint_state.name,state.joint_state.position)}
        if not all(n in start_map for n in JOINT_NAMES):
            raise SprayPaintPlanningError(f"Group {group_id}: start state lacks arm joints.")
        start_q = np.asarray([start_map[n] for n in JOINT_NAMES])
        source_q = np.asarray([[float(p.positions[names.index(n)]) for n in JOINT_NAMES]
                               for p in source.points])
        if np.max(np.abs(source_q[0]-start_q))>1.0e-6:
            source_q=np.vstack((start_q,source_q))
        if len(source_q)<4:
            raise SprayPaintPlanningError(f"Group {group_id}: Cartesian seed is too short.")

        urdf_lower=np.asarray([limits[n][0] for n in JOINT_NAMES])
        urdf_upper=np.asarray([limits[n][1] for n in JOINT_NAMES])
        lower=urdf_lower+1e-5
        upper=urdf_upper-1e-5
        start_epsilon=1e-8
        if np.any(start_q<urdf_lower-start_epsilon) or np.any(start_q>urdf_upper+start_epsilon):
            violations=[
                f"{name}={start_q[j]:.6f} outside [{urdf_lower[j]:.6f}, {urdf_upper[j]:.6f}]"
                for j,name in enumerate(JOINT_NAMES)
                if start_q[j]<urdf_lower[j]-start_epsilon or start_q[j]>urdf_upper[j]+start_epsilon
            ]
            raise SprayPaintPlanningError(
                f"Group {group_id}: measured start state violates active joint limits: "
                + "; ".join(violations)
            )

        # MoveIt Cartesian IK may return a seed state outside the active URDF
        # bounds. The seed is only an optimizer initial guess, not an executable
        # trajectory, so project it into the bounded joint domain and let the
        # FK pose constraints decide whether a valid final path exists.
        raw_source_q=source_q.copy()
        source_q=np.minimum(np.maximum(source_q,lower[None,:]),upper[None,:])
        changed=np.abs(source_q-raw_source_q)>1.0e-9
        if np.any(changed):
            rows,cols=np.where(changed)
            worst=max(
                ((abs(float(raw_source_q[i,j]-source_q[i,j])),i,j)
                 for i,j in zip(rows,cols)),
                key=lambda item:item[0],
            )
            details=[]
            for j,name in enumerate(JOINT_NAMES):
                bad=np.where(changed[:,j])[0]
                if len(bad):
                    i=int(bad[np.argmax(np.abs(raw_source_q[bad,j]-source_q[bad,j]))])
                    details.append(
                        f"{name}: raw={raw_source_q[i,j]:.6f}, "
                        f"projected={source_q[i,j]:.6f}, "
                        f"limits=[{lower[j]:.6f},{upper[j]:.6f}], seed_point={i}"
                    )
            self.get_logger().warning(
                f"Group {group_id}: projected {len(rows)} Cartesian-seed joint samples "
                f"into URDF limits; worst correction={worst[0]:.6f} rad "
                f"at {JOINT_NAMES[worst[2]]}, seed_point={worst[1]}. "
                + "; ".join(details)
            )

        seed_xyz=np.asarray([self._fk_and_jacobian(q)[0] for q in source_q])
        seed_s=np.r_[0.0,np.cumsum(np.linalg.norm(np.diff(seed_xyz,axis=0),axis=1))]
        target_xyz=np.asarray([[p.position.x,p.position.y,p.position.z] for p in dense])
        target_s=np.r_[0.0,np.cumsum(np.linalg.norm(np.diff(target_xyz,axis=0),axis=1))]
        length=float(target_s[-1])
        if length<=1e-6 or np.any(np.diff(target_s)<=1e-9) or seed_s[-1]<=1e-6:
            raise SprayPaintPlanningError(f"Group {group_id}: translational path is not strictly increasing.")
        seed_s*=length/float(seed_s[-1])
        seed_s,unique=np.unique(seed_s,return_index=True)
        if len(seed_s)<4:
            raise SprayPaintPlanningError(f"Group {group_id}: degenerate Cartesian seed.")
        q_seed=np.column_stack([np.interp(target_s,seed_s,source_q[unique,j]) for j in range(7)])
        q_seed=np.minimum(np.maximum(q_seed,lower[None,:]),upper[None,:])
        vmax=np.asarray([self._joint_velocity_limits[n]*self.velocity_scale for n in JOINT_NAMES])
        amax=np.asarray([self.joint_acceleration_limits[n]*self.acceleration_scale for n in JOINT_NAMES])
        jmax=np.asarray([self.joint_jerk_limits[n] for n in JOINT_NAMES])
        if np.any(vmax<=0) or np.any(amax<=0):
            raise SprayPaintPlanningError(f"Group {group_id}: invalid velocity/acceleration limits.")

        k=min(14,max(5,int(math.ceil((len(dense)-1)/25.0))+1))
        knots=np.linspace(0.0,length,k)
        sample_idx=np.unique(np.linspace(0,len(dense)-1,min(64,len(dense))).round().astype(int))
        sample_s=target_s[sample_idx]
        sample_poses=[dense[i] for i in sample_idx]
        q_ctrl=np.column_stack([np.interp(knots,target_s,q_seed[:,j]) for j in range(7)])
        # Keep the first spline control exactly at the measured robot state.
        q_ctrl[0]=start_q
        initial=np.r_[q_ctrl.reshape(-1),np.zeros(k)]
        slopes=np.gradient(q_seed,target_s,axis=0)
        if len(state.joint_state.velocity)==len(state.joint_state.name):
            start_velocity_map={
                n:float(v) for n,v in zip(state.joint_state.name,state.joint_state.velocity)
                if math.isfinite(float(v))
            }
            if all(n in start_velocity_map for n in JOINT_NAMES):
                slopes[0]=np.asarray([start_velocity_map[n] for n in JOINT_NAMES])/float(self._requested_tcp_speed)
        p_tol,r_tol=0.010,math.radians(5.0)
        speed=float(self._requested_tcp_speed)

        # Optimize dimensionless variables so joint radians and roll radians
        # have comparable scales and SLSQP finite-difference steps are stable.
        joint_center = 0.5 * (upper + lower)
        joint_half_range = 0.5 * (upper - lower)
        roll_center = 0.5 * (self.roll_min + self.roll_max)
        roll_half_range = max(0.5 * (self.roll_max - self.roll_min), 1.0e-6)
        variable_center = np.r_[
            np.tile(joint_center, k), np.full(k, roll_center)
        ]
        variable_scale = np.r_[
            np.tile(joint_half_range, k), np.full(k, roll_half_range)
        ]

        def decode_variables(x):
            return variable_center + variable_scale * np.asarray(x, dtype=float)

        def splines(x):
            physical = decode_variables(x)
            qv = physical[:7*k].reshape((k, 7))
            rv = physical[7*k:]
            return (
                CubicSpline(
                    knots, qv, axis=0,
                    bc_type=((1, slopes[0]), (1, slopes[-1]))
                ),
                CubicSpline(knots, rv, bc_type="natural"),
            )

        def evaluate(x, s):
            qsp, rsp = splines(x)
            return (
                np.asarray(qsp(s)), np.asarray(qsp(s, 1)),
                np.asarray(qsp(s, 2)), np.asarray(qsp(s, 3)),
                np.asarray(rsp(s)),
            )

        def objective_terms(x):
            self._check_planning_deadline("spline objective")
            q, _, qss, qsss, roll = evaluate(x, sample_s)
            dev = (q - q_seed[sample_idx]) / np.maximum(upper - lower, 1.0e-6)
            acc = qss * speed**2 / amax
            jerk = qsss * speed**3 / np.maximum(jmax, 1.0e-9)
            pose_errors = []
            for i, qi in enumerate(q):
                pos, rot, _ = self._fk_and_jacobian(qi)
                err = self._pose_residual(
                    pos, rot, self._target_matrix(sample_poses[i], roll[i])
                )
                pose_errors.append(
                    float(err[:3] @ err[:3]) / (p_tol * p_tol)
                    + float(err[3:] @ err[3:]) / (r_tol * r_tol)
                )
            # Preserve the established objective weights; only variable and
            # constraint scaling are changed for numerical conditioning.
            return {
                "pose": 100.0 * float(np.sum(pose_errors)),
                "seed": 8.0 * float(np.sum(dev**2)),
                "acceleration": float(np.sum(acc**2)),
                "jerk": 0.01 * float(np.sum(jerk**2)),
                "roll": 0.02 * float(np.sum(roll**2)),
            }

        def objective(x):
            terms = objective_terms(x)
            return float(sum(terms.values()))

        def dynamic_constraints(x):
            self._check_planning_deadline("spline dynamic constraints")
            _, qs, qss, _, _ = evaluate(x, sample_s)
            qd, qdd = qs * speed, qss * speed**2
            # Dimensionless margins improve SLSQP conditioning. Nonnegative
            # values mean the collocation sample satisfies the hard limit.
            velocity_margin = 1.0 - (qd / vmax[None, :])**2
            acceleration_margin = 1.0 - (qdd / amax[None, :])**2
            return np.r_[
                velocity_margin.reshape(-1),
                acceleration_margin.reshape(-1),
            ]

        def endpoint_constraints(x):
            physical = decode_variables(x)
            qv = physical[:7*k].reshape((k, 7))
            rv = physical[7*k:]
            # Normalize equality residuals by each variable's physical scale.
            return np.r_[
                (qv[0] - start_q) / np.maximum(joint_half_range, 1.0e-9),
                rv[0] / roll_half_range,
                rv[-1] / roll_half_range,
            ]

        initial_scaled = (initial - variable_center) / variable_scale
        bounds = [(-1.0, 1.0)] * len(initial_scaled)
        # The measured first control may lie inside the URDF limit but within
        # the 1e-5 optimizer safety margin. Permit that exact endpoint while
        # keeping every other spline control point inside the inset bounds.
        for joint_index in range(7):
            bounds[joint_index]=(
                float((urdf_lower[joint_index]-joint_center[joint_index])/joint_half_range[joint_index]),
                float((urdf_upper[joint_index]-joint_center[joint_index])/joint_half_range[joint_index]),
            )

        self.get_logger().info(
            f"Group {group_id}: Cartesian seed={len(source_q)} points; "
            f"spline controls={k}; collocation={len(sample_idx)}; "
            f"TCP={speed:.3f} m/s; normalized variables/constraints; jerk weight=0.01."
        )
        result = minimize(
            objective,
            initial_scaled,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                {"type": "ineq", "fun": dynamic_constraints},
                {"type": "eq", "fun": endpoint_constraints},
            ],
            options={"maxiter": 80, "ftol": 1.0e-7, "disp": False},
            callback=lambda _x: self._check_planning_deadline("SLSQP iteration"),
        )

        # Record solver state and each objective/constraint component even when
        # SLSQP exits unsuccessfully. Failed candidates are never executed.
        try:
            final_terms = objective_terms(result.x)
            margins = dynamic_constraints(result.x)
            endpoint_error = endpoint_constraints(result.x)
            half = len(sample_idx) * 7
            min_velocity_margin = float(np.min(margins[:half]))
            min_acceleration_margin = float(np.min(margins[half:]))
            max_endpoint_error = float(np.max(np.abs(endpoint_error)))
            max_bound_violation = float(np.max(np.maximum(np.abs(result.x) - 1.0, 0.0)))
            self.get_logger().info(
                f"Group {group_id}: SLSQP diagnostics success={result.success}; "
                f"status={result.status}; iterations={getattr(result, 'nit', -1)}; "
                f"evaluations={getattr(result, 'nfev', -1)}; "
                f"objective={float(result.fun):.6g}; "
                f"terms(pose/seed/accel/jerk/roll)="
                f"{final_terms['pose']:.4g}/{final_terms['seed']:.4g}/"
                f"{final_terms['acceleration']:.4g}/{final_terms['jerk']:.4g}/"
                f"{final_terms['roll']:.4g}; "
                f"min_velocity_margin={min_velocity_margin:.6g}; "
                f"min_acceleration_margin={min_acceleration_margin:.6g}; "
                f"max_endpoint_residual={max_endpoint_error:.6g}; "
                f"max_bound_violation={max_bound_violation:.6g}."
            )
        except Exception as diagnostic_error:
            self.get_logger().warning(
                f"Group {group_id}: SLSQP diagnostic evaluation failed: "
                f"{diagnostic_error}"
            )

        if not result.success:
            raise SprayPaintPlanningError(
                f"Group {group_id}: constrained spline optimization failed: "
                f"{result.message} (status={result.status}, "
                f"iterations={getattr(result, 'nit', -1)})."
            )

        qsp, rsp = splines(result.x)
        q,qs,qss,qsss,roll=(np.asarray(qsp(target_s)),np.asarray(qsp(target_s,1)),
                            np.asarray(qsp(target_s,2)),np.asarray(qsp(target_s,3)),
                            np.asarray(rsp(target_s)))
        if not all(np.all(np.isfinite(a)) for a in (q,qs,qss,qsss,roll)):
            raise SprayPaintPlanningError(f"Group {group_id}: optimized spline is non-finite.")

        max_pe=max_re=0.0
        worst_v=(0.0,"",0.0); worst_a=(0.0,"",0.0); worst_j=(0.0,"",0.0)
        q_maps=[]
        for i,qi in enumerate(q):
            self._check_planning_deadline("full-resolution spline verification")
            pos,rot,_=self._fk_and_jacobian(qi)
            err=self._pose_residual(pos,rot,self._target_matrix(dense[i],roll[i]))
            pe,re=float(np.linalg.norm(err[:3])),float(np.linalg.norm(err[3:]))
            max_pe,max_re=max(max_pe,pe),max(max_re,re)
            if pe>p_tol+1e-7 or re>r_tol+1e-7:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: FK tolerance failed at sample {i+1}/{len(dense)} "
                    f"({pe*1000:.3f} mm, {math.degrees(re):.3f} deg).")
            if np.any(qi<urdf_lower-1e-8) or np.any(qi>urdf_upper+1e-8):
                raise SprayPaintPlanningError(f"Group {group_id}: joint position limit failed.")
            qd,qdd,qj=qs[i]*speed,qss[i]*speed**2,qsss[i]*speed**3
            for j,n in enumerate(JOINT_NAMES):
                vr,ar,jr=abs(qd[j])/vmax[j],abs(qdd[j])/amax[j],abs(qj[j])/max(jmax[j],1e-9)
                if vr>worst_v[0]: worst_v=(vr,n,float(qd[j]))
                if ar>worst_a[0]: worst_a=(ar,n,float(qdd[j]))
                if jr>worst_j[0]: worst_j=(jr,n,float(qj[j]))
            q_maps.append({n:float(qi[j]) for j,n in enumerate(JOINT_NAMES)})
        if worst_v[0]>1+1e-6:
            raise SprayPaintPlanningError(f"Group {group_id}: joint velocity exceeded: {worst_v[1]} ratio={worst_v[0]:.3f}.")
        if worst_a[0]>1+1e-6:
            raise SprayPaintPlanningError(f"Group {group_id}: joint acceleration exceeded: {worst_a[1]} ratio={worst_a[0]:.3f}.")
        if worst_j[0]>1+1e-6:
            self.get_logger().warning(f"Group {group_id}: jerk limit exceeded (warning only): {worst_j[1]} ratio={worst_j[0]:.3f}.")

        for i,qm in enumerate(q_maps):
            if not self._state_is_valid(qm,state,context=f"optimized state {i+1}/{len(q_maps)}"):
                raise SprayPaintPlanningError(f"Group {group_id}: collision at optimized sample {i+1}.")
            if i and not self._collision_free_edge(q_maps[i-1],qm,state,edge_index=i,edge_count=len(q_maps)-1):
                raise SprayPaintPlanningError(f"Group {group_id}: collision on optimized edge {i}/{len(q_maps)-1}.")

        times=np.r_[0.0,np.cumsum(np.diff(target_s)/speed)]
        trajectory=RobotTrajectory()
        jt=trajectory.joint_trajectory
        jt.joint_names=list(JOINT_NAMES)
        jt.header.stamp=self.get_clock().now().to_msg()
        for i in range(len(dense)):
            point=JointTrajectoryPoint()
            point.positions=[float(v) for v in q[i]]
            point.velocities=[float(v) for v in qs[i]*speed]
            point.accelerations=[float(v) for v in qss[i]*speed**2]
            t=float(times[i]); whole=int(math.floor(t))
            point.time_from_start=Duration(sec=whole,nanosec=int(round((t-whole)*1e9)))
            jt.points.append(point)
        self._selected_roll_path=roll
        self._selected_segment_durations=np.diff(times)
        self._group_planned_speeds[str(group_id)]=speed
        self.get_logger().info(
            f"Group {group_id}: optimized; FK={max_pe*1000:.3f} mm/{math.degrees(max_re):.3f} deg; "
            f"ratios v/a/j={worst_v[0]:.3f}/{worst_a[0]:.3f}/{worst_j[0]:.3f}; duration={times[-1]:.3f}s.")
        return trajectory,dense

    @staticmethod
    def _profile(trajectory):
        points=trajectory.joint_trajectory.points
        count=len(points)
        if count<2:
            raise SprayPaintPlanningError("Trajectory needs at least two points.")
        times=np.asarray([
            p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in points
        ],dtype=float)
        if not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0.0):
            raise SprayPaintPlanningError("Trajectory timestamps are not strictly increasing.")
        positions=np.asarray([p.positions for p in points],dtype=float)
        if positions.shape!=(count,7) or not np.all(np.isfinite(positions)):
            raise SprayPaintPlanningError("Trajectory has invalid joint positions.")
        if all(len(p.velocities)==7 for p in points):
            velocities=np.asarray([p.velocities for p in points],dtype=float)
        else:
            velocities=np.gradient(positions,times,axis=0,edge_order=2 if count>2 else 1)
        if all(len(p.accelerations)==7 for p in points):
            accelerations=np.asarray([p.accelerations for p in points],dtype=float)
        else:
            accelerations=np.gradient(velocities,times,axis=0,edge_order=2 if count>2 else 1)
        return times.tolist(),positions.tolist(),velocities.tolist(),accelerations.tolist()

    def _validate_fixed_speed_group(self,group_id,trajectory,dense,distances):
        _,_,velocities,accelerations=self._profile(trajectory)
        wr_v=wr_a=wr_j=0.0
        for j,n in enumerate(JOINT_NAMES):
            vmax=self._joint_velocity_limits[n]*self.velocity_scale
            amax=self.joint_acceleration_limits[n]*self.acceleration_scale
            for i in range(len(velocities)):
                wr_v=max(wr_v,abs(velocities[i][j])/vmax)
                wr_a=max(wr_a,abs(accelerations[i][j])/amax)
            for i in range(1,len(velocities)-1):
                dt=(trajectory.joint_trajectory.points[i+1].time_from_start.sec
                    +trajectory.joint_trajectory.points[i+1].time_from_start.nanosec*1e-9
                    -trajectory.joint_trajectory.points[i-1].time_from_start.sec
                    -trajectory.joint_trajectory.points[i-1].time_from_start.nanosec*1e-9)
                if dt>0:
                    wr_j=max(wr_j,abs(accelerations[i+1][j]-accelerations[i-1][j])/dt/self.joint_jerk_limits[n])
        if wr_v>1+1e-6 or wr_a>1+1e-6:
            raise SprayPaintPlanningError(f"Group {group_id}: velocity/acceleration hard check failed ({wr_v:.3f}/{wr_a:.3f}).")
        if wr_j>1+1e-6: self.get_logger().warning(f"Group {group_id}: jerk ratio={wr_j:.3f}; warning only.")

    def plan_group_locally(self,group_id,waypoints,start_state,global_start_wp):
        """Preflight one complete group using Cartesian-seeded spline optimization."""
        self._check_planning_deadline(f"group {group_id} planning start")
        label=f"Cartesian-seeded optimized group {group_id}"
        self._emit_status("SPRAY_IK_GROUP_START",f"{label}: MoveIt Cartesian seed + constrained joint spline.")
        try:
            trajectory,dense=self._compute_group_joint_path(group_id,waypoints,start_state)
            endpoint=self.trajectory_end_state(trajectory,label)
            if endpoint is None: raise SprayPaintPlanningError("Could not construct optimized endpoint state.")
            endpoint.joint_state.velocity=list(trajectory.joint_trajectory.points[-1].velocities)
            self._emit_status("SPRAY_IK_GROUP_COMPLETED",
                f"{label}: pose, joint dynamics and collision preflight passed.",
                extra=(f'{{"dense_waypoints":{len(dense)},'
                       f'"solver":"CARTESIAN_SEEDED_SLSQP_SPLINE",'
                       f'"tcp_speed_m_s":{self.tcp_speed:.6f}}}'))
            return [{"trajectory":trajectory,"label":label,"waypoints":waypoints,
                     "timeline_start_wp":global_start_wp,
                     "planned_tcp_speed":float(self._requested_tcp_speed)}],endpoint
        except Exception as error:
            self._emit_status("SPRAY_IK_GROUP_FAILED",f"{label}: {error}")
            self.get_logger().error(f"{label}: {error}")
            return None

    def _combine_planned_trajectories(self, plan_queue, label):
        """Merge without changing the fixed painting TCP time law."""
        for item in plan_queue:
            if item.get("kind")=="group_segment":
                speed=float(item.get("planned_tcp_speed",self._requested_tcp_speed))
                if abs(speed-self._requested_tcp_speed)>1e-6:
                    raise SprayPaintPlanningError(
                        f"{label}: group TCP speed {speed:.6f} differs from fixed "
                        f"{self._requested_tcp_speed:.6f} m/s.")
        self.tcp_speed=self._requested_tcp_speed
        return self._combine_planned_trajectories_impl(plan_queue,label)

    def _retime_trajectory_for_tcp_speed(self, trajectory, label):
        """Validate merged motion; never slow painting to mask a joint-limit violation."""
        self.tcp_speed=self._requested_tcp_speed
        return self._retime_trajectory_for_tcp_speed_impl(trajectory,label)

    def _combine_planned_trajectories_impl(self, plan_queue, label):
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

    def _retime_trajectory_for_tcp_speed_impl(self, trajectory, label):
        """Hard-check joint velocity/acceleration; jerk excess is advisory only."""
        jt=trajectory.joint_trajectory
        if len(jt.points)<2 or list(jt.joint_names)!=list(JOINT_NAMES):
            raise SprayPaintPlanningError(f"{label}: expected a seven-joint trajectory.")
        self._load_joint_velocity_limits()
        self._load_spray_position_limits()
        times,positions,velocities,accelerations=self._profile(trajectory)
        worst_v=(0.0,"",0.0); worst_a=(0.0,"",0.0); worst_j=(0.0,"",0.0)
        for j,n in enumerate(JOINT_NAMES):
            lo,hi=self._spray_position_limits[n]
            vmax=self._joint_velocity_limits[n]*self.velocity_scale
            amax=self.joint_acceleration_limits[n]*self.acceleration_scale
            jmax=self.joint_jerk_limits[n]
            for i in range(len(times)):
                q=float(positions[i][j])
                if q<lo-1e-8 or q>hi+1e-8:
                    raise SprayPaintPlanningError(f"{label}: {n} position {q:.6f} outside [{lo:.6f},{hi:.6f}].")
                vr=abs(float(velocities[i][j]))/vmax
                ar=abs(float(accelerations[i][j]))/amax
                if vr>worst_v[0]: worst_v=(vr,n,float(velocities[i][j]))
                if ar>worst_a[0]: worst_a=(ar,n,float(accelerations[i][j]))
            for i in range(1,len(times)-1):
                dt=times[i+1]-times[i-1]
                if dt>0:
                    jerk=(float(accelerations[i+1][j])-float(accelerations[i-1][j]))/dt
                    jr=abs(jerk)/max(jmax,1e-9)
                    if jr>worst_j[0]: worst_j=(jr,n,jerk)
        if worst_v[0]>1+1e-6:
            raise SprayPaintPlanningError(
                f"{label}: joint velocity limit exceeded: {worst_v[1]} ratio={worst_v[0]:.3f}; "
                "TCP painting speed remains fixed.")
        if worst_a[0]>1+1e-6:
            raise SprayPaintPlanningError(
                f"{label}: joint acceleration limit exceeded: {worst_a[1]} ratio={worst_a[0]:.3f}; "
                "TCP painting speed remains fixed.")
        if worst_j[0]>1+1e-6:
            self.get_logger().warning(
                f"{label}: jerk limit exceeded (warning only): {worst_j[1]} "
                f"ratio={worst_j[0]:.3f}, value={worst_j[2]:.5f} rad/s^3.")
        self.get_logger().info(
            f"{label}: hard dynamic checks passed; ratios v/a={worst_v[0]:.3f}/"
            f"{worst_a[0]:.3f}; jerk={worst_j[0]:.3f} (advisory).")
        return trajectory


def main(args=None):
    parser = argparse.ArgumentParser(
        description="OpenArmX Cartesian-seeded constrained spray spline planner."
    )
    parser.add_argument("--csv", dest="csv_file", default=None)
    parser.add_argument("--executed-csv", default=None)
    parser.add_argument("--ready-file", default=None)
    parser.add_argument("--trigger-file", default=None)
    parser.add_argument("--velocity-scale", type=float, default=0.20)
    parser.add_argument("--tcp-speed", type=float, default=0.50)
    parser.add_argument("--acceleration-scale", type=float, default=0.40)
    parser.add_argument("--verify-position-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--verify-orientation-tolerance-deg", type=float, default=5.0)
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
