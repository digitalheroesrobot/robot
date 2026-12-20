#!/usr/bin/env python3
"""OpenArmX spray-paint planner using multi-start whole-path nullspace IK.

The planner retains every dense TCP sample, searches multiple complete joint
paths with different joint-limit-centering objectives, and applies hard dynamic
and MoveIt state-validity checks before accepting any trajectory.
"""

import argparse
import copy
import math
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import RobotState, RobotTrajectory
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

# User-adjustable functional-redundancy search range around the TCP local Z axis.
DEFAULT_ROLL_MIN_DEG = -30.0
DEFAULT_ROLL_MAX_DEG = 30.0
DEFAULT_ROLL_STEP_DEG = 5.0


class SprayPaintPlanningError(RuntimeError):
    pass


class OpenArmXSprayPaintIK(OpenArmXCSVCircle):
    """CSV painting executor with multi-start whole-path nullspace IK."""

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
        # Apply the requested 2x dynamic-limit allowance only to this spray-planner instance.
        self.joint_acceleration_limits = {
            name: 2.0 * float(value)
            for name, value in dict(self.joint_acceleration_limits).items()
        }
        self.joint_jerk_limits = {
            name: 2.0 * float(value)
            for name, value in dict(self.joint_jerk_limits).items()
        }
        # Spray planning must never execute an approach-only partial job.
        self.require_complete_preflight = True
        self.tcp_speed = float(kwargs.get("tcp_speed", self.tcp_speed))
        self._requested_tcp_speed = self.tcp_speed
        # Do not accept a painting speed at or below half the requested speed.
        self._minimum_tcp_speed = 0.5 * self._requested_tcp_speed
        # Keep the initial MoveGroup approach and CSV painting speed independently timed.
        self._startup_tcp_acceleration = 0.50
        self._startup_ramp_segment_count = 0
        self._group_planned_speeds = {}
        self._speed_search_iterations = 0
        self._planning_timeout_seconds = 30.0
        self._planning_deadline = None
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
            "Spray-paint planner initialized: QP primary + DLS/Jacobian-transpose/SVD fallbacks; "
            "acceleration and jerk limits x2; "
            f"TCP-local-Z roll bounds={math.degrees(self.roll_min):.1f}.."
            f"{math.degrees(self.roll_max):.1f} deg; "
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
                "subject to joint velocity, acceleration, and jerk limits."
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
                trajectory = OpenArmXCSVCircle._retime_trajectory_for_tcp_speed(
                    self, trajectory, f"{label} (TCP {requested_speed:.4f} m/s)"
                )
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
                "acceleration, and jerk retiming."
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

    def _fallback_ik_candidate(
        self, target_pose, seed_q, seed_roll, position_limits, solver_name
    ):
        """Try one bounded numerical IK method; dynamic limits are checked globally later."""
        lower = np.asarray(
            [position_limits[name][0] + 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        upper = np.asarray(
            [position_limits[name][1] - 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        q = np.clip(np.asarray(seed_q, dtype=float).copy(), lower, upper)
        roll = float(np.clip(seed_roll, self.roll_min, self.roll_max))
        target = self._target_matrix(target_pose, roll)
        damping = 0.025 if solver_name == "DLS" else 0.08
        best_merit = float("inf")
        best = None

        for iteration in range(100):
            self._check_planning_deadline(
                f"{solver_name} IK iteration {iteration + 1}/100"
            )
            position, rotation, jacobian = self._fk_and_jacobian(q)
            target = self._target_matrix(target_pose, roll)
            error = self._pose_residual(position, rotation, target)
            position_error = float(np.linalg.norm(error[:3]))
            orientation_error = float(np.linalg.norm(error[3:]))
            merit = position_error + 0.10 * orientation_error
            if merit < best_merit:
                best_merit = merit
                best = (q.copy(), roll, position_error, orientation_error)
            if position_error <= 5.0e-4 and orientation_error <= math.radians(0.5):
                return q, roll

            augmented = np.zeros((6, 8), dtype=float)
            augmented[:, :7] = jacobian
            augmented[3:, 7] = -target[:3, 3]
            if solver_name == "DLS":
                delta = augmented.T @ np.linalg.solve(
                    augmented @ augmented.T + damping * damping * np.eye(6),
                    -error,
                )
            elif solver_name == "JACOBIAN_TRANSPOSE":
                gradient = augmented.T @ error
                norm_sq = float(gradient @ gradient)
                if norm_sq < 1.0e-16:
                    break
                delta = -(0.35 / max(1.0, float(np.linalg.norm(augmented)) ** 2)) * gradient
            elif solver_name == "SVD_PINV":
                u, singular, vt = np.linalg.svd(augmented, full_matrices=False)
                gains = singular / (singular * singular + damping * damping)
                delta = -(vt.T @ (gains * (u.T @ error)))
            else:
                raise SprayPaintPlanningError(f"Unknown fallback IK solver: {solver_name}")

            if not np.all(np.isfinite(delta)):
                break
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > 0.20:
                delta *= 0.20 / delta_norm
            accepted = False
            for line_search in range(10):
                scale = 0.5 ** line_search
                candidate_q = np.clip(q + scale * delta[:7], lower, upper)
                candidate_roll = float(np.clip(
                    roll + scale * float(delta[7]), self.roll_min, self.roll_max
                ))
                candidate_position, candidate_rotation, _ = self._fk_and_jacobian(
                    candidate_q
                )
                candidate_error = self._pose_residual(
                    candidate_position,
                    candidate_rotation,
                    self._target_matrix(target_pose, candidate_roll),
                )
                candidate_merit = (
                    float(np.linalg.norm(candidate_error[:3]))
                    + 0.10 * float(np.linalg.norm(candidate_error[3:]))
                )
                if candidate_merit < merit - 1.0e-10:
                    q = candidate_q
                    roll = candidate_roll
                    accepted = True
                    break
            if not accepted:
                if solver_name == "DLS" and damping < 0.5:
                    damping *= 2.0
                    continue
                break

        if best is not None:
            q_best, roll_best, p_error, r_error = best
            if p_error <= 0.005 and r_error <= math.radians(5.0):
                return q_best, roll_best
        raise SprayPaintPlanningError(
            f"{solver_name} did not converge within FK tolerance."
        )

    def _try_fallback_ik_solvers(
        self, target_pose, seed_q, seed_roll, position_limits
    ):
        """Run three distinct numerical IK fallbacks and rank valid pose solutions."""
        solvers = ("DLS", "JACOBIAN_TRANSPOSE", "SVD_PINV")
        candidates = []
        errors = []
        midpoint = np.asarray([
            0.5 * (position_limits[name][0] + position_limits[name][1])
            for name in JOINT_NAMES
        ])
        half_range = np.asarray([
            0.5 * (position_limits[name][1] - position_limits[name][0])
            for name in JOINT_NAMES
        ])
        for solver_name in solvers:
            try:
                q_candidate, roll_candidate = self._fallback_ik_candidate(
                    target_pose, seed_q, seed_roll, position_limits, solver_name
                )
                center_cost = float(np.sum(
                    ((q_candidate - midpoint) / half_range) ** 2
                ))
                continuity_cost = float(np.sum((q_candidate - seed_q) ** 2))
                score = continuity_cost + 0.02 * center_cost
                candidates.append((
                    score, q_candidate.copy(), float(roll_candidate), solver_name
                ))
            except Exception as error:
                errors.append(f"{solver_name}: {error}")
        if not candidates:
            raise SprayPaintPlanningError(
                "All three fallback IK solvers failed: " + " | ".join(errors)
            )
        candidates.sort(key=lambda item: item[0])
        _, selected_q, selected_roll, selected_solver = candidates[0]
        self.get_logger().warning(
            f"QP fallback selected {selected_solver}; "
            f"{len(candidates)}/3 numerical IK solvers produced a valid FK pose. "
            "The complete path must still pass fixed-speed dynamics and collision checks."
        )
        return selected_q, selected_roll, selected_solver

    @staticmethod
    def _solve_two_variable_qp(
        hessian, gradient, matrix, lower, upper, constraint_labels=None
    ):
        """Solve a convex two-variable QP with row-scaled active-set constraints."""
        hessian = np.asarray(hessian, dtype=float)
        gradient = np.asarray(gradient, dtype=float)
        matrix = np.asarray(matrix, dtype=float).reshape((-1, 2))
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)

        hessian = 0.5 * (hessian + hessian.T)
        hessian += 1.0e-10 * np.eye(2)
        try:
            inverse = np.linalg.inv(hessian)
            unconstrained = -inverse @ gradient
        except np.linalg.LinAlgError as error:
            raise SprayPaintPlanningError(
                f"Local QP Hessian is singular: {error}"
            )

        inequality_rows = []
        inequality_bounds = []
        inequality_labels = []
        labels = constraint_labels or [
            f"constraint[{index}]" for index in range(len(matrix))
        ]
        for row, lo, hi, label in zip(matrix, lower, upper, labels):
            row_norm = float(np.linalg.norm(row))
            scale = row_norm if row_norm > 1.0e-12 else 1.0
            scaled_row = row / scale
            if math.isfinite(float(hi)):
                inequality_rows.append(scaled_row)
                inequality_bounds.append(float(hi) / scale)
                inequality_labels.append(f"{label}:upper")
            if math.isfinite(float(lo)):
                inequality_rows.append(-scaled_row)
                inequality_bounds.append(float(-lo) / scale)
                inequality_labels.append(f"{label}:lower")

        if not inequality_rows:
            return unconstrained

        constraints = np.asarray(inequality_rows, dtype=float)
        bounds = np.asarray(inequality_bounds, dtype=float)
        candidates = []

        if np.all(constraints @ unconstrained <= bounds + 1.0e-8):
            candidates.append(unconstrained.reshape((1, 2)))

        # Candidate optima on one active boundary.
        inverse_rows = constraints @ inverse
        denominators = np.einsum("ij,ij->i", inverse_rows, constraints)
        valid = denominators > 1.0e-14
        if np.any(valid):
            offsets = (
                constraints[valid] @ unconstrained - bounds[valid]
            ) / denominators[valid]
            line_candidates = (
                unconstrained[None, :]
                - offsets[:, None] * inverse_rows[valid]
            )
            feasible = np.all(
                constraints @ line_candidates.T <= bounds[:, None] + 1.0e-8,
                axis=0,
            )
            if np.any(feasible):
                candidates.append(line_candidates[feasible])

        # Candidate optima at intersections of two active boundaries.
        first, second = np.triu_indices(len(bounds), k=1)
        a = constraints[first]
        b = constraints[second]
        determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        nonparallel = np.abs(determinant) > 1.0e-12
        if np.any(nonparallel):
            first = first[nonparallel]
            second = second[nonparallel]
            a = constraints[first]
            b = constraints[second]
            determinant = determinant[nonparallel]
            pair_candidates = np.column_stack((
                (bounds[first] * b[:, 1] - a[:, 1] * bounds[second])
                / determinant,
                (a[:, 0] * bounds[second] - bounds[first] * b[:, 0])
                / determinant,
            ))
            feasible = np.all(
                constraints @ pair_candidates.T <= bounds[:, None] + 1.0e-8,
                axis=0,
            )
            if np.any(feasible):
                candidates.append(pair_candidates[feasible])

        if not candidates:
            # This is a diagnostic at the unconstrained objective minimizer,
            # not an infeasibility certificate or a relaxed candidate solution.
            violations = constraints @ unconstrained - bounds
            worst = np.argsort(violations)[::-1]
            details = [
                f"{inequality_labels[i]}={violations[i]:.3e}"
                for i in worst[:min(6, len(worst))]
                if violations[i] > 1.0e-8
            ]
            detail_text = "; ".join(details) if details else "no positive residual at objective minimizer"
            raise SprayPaintPlanningError(
                "Local QP has no feasible solution after row scaling. "
                "Largest normalized residuals at the unconstrained objective "
                f"minimizer (diagnostic only): {detail_text}."
            )
        points = np.vstack(candidates)
        costs = (
            0.5 * np.einsum("ni,ij,nj->n", points, hessian, points)
            + points @ gradient
        )
        return points[int(np.argmin(costs))]

    def _startup_time_at_distance(self, distance, target_speed):
        """Invert a jerk-smooth quintic rest-to-speed TCP acceleration ramp."""
        distance = max(0.0, float(distance))
        target_speed = float(target_speed)
        acceleration = float(self._startup_tcp_acceleration)
        if distance <= 0.0:
            return 0.0

        # v(t) = V * (10u^3 - 15u^4 + 6u^5), u=t/T.
        # Its peak acceleration is 1.875*V/T; choose T so it equals
        # the configured startup acceleration without an acceleration step.
        ramp_time = 1.875 * target_speed / acceleration
        ramp_distance = 0.5 * target_speed * ramp_time
        if distance <= ramp_distance:
            low = 0.0
            high = 1.0
            for _ in range(48):
                u = 0.5 * (low + high)
                normalized_distance = (
                    2.5 * u**4 - 3.0 * u**5 + u**6
                )
                if target_speed * ramp_time * normalized_distance < distance:
                    low = u
                else:
                    high = u
            return 0.5 * (low + high) * ramp_time

        return ramp_time + (distance - ramp_distance) / target_speed

    def _optimize_local_ik_window(
        self, dense, q_path, roll_path, selected_durations, failed_index,
        position_limits, velocity_limits, acceleration_limits, jerk_limits,
    ):
        """Replan a bounded neighborhood with beam-search IK and hard dynamics."""
        count = len(dense)
        joint_lower = np.asarray(
            [position_limits[name][0] + 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        joint_upper = np.asarray(
            [position_limits[name][1] - 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        midpoint = 0.5 * (joint_lower + joint_upper)
        half_range = 0.5 * (joint_upper - joint_lower)
        solver_names = ("JACOBIAN_TRANSPOSE", "SVD_PINV", "DLS")
        beam_width = 5
        last_reason = "no candidate path"

        for backward_span, forward_span in ((12, 12), (18, 18)):
            self._check_planning_deadline("local IK recovery window setup")
            window_start = max(1, failed_index - backward_span)
            window_end = min(count - 1, failed_index + forward_span)
            anchor_index = window_start - 1
            anchor_q = np.asarray(q_path[anchor_index], dtype=float).copy()

            if anchor_index >= 1:
                previous_dt = float(selected_durations[anchor_index - 1])
                previous_velocity = (
                    np.asarray(q_path[anchor_index], dtype=float)
                    - np.asarray(q_path[anchor_index - 1], dtype=float)
                ) / previous_dt
                if anchor_index >= 2:
                    older_dt = float(selected_durations[anchor_index - 2])
                    older_velocity = (
                        np.asarray(q_path[anchor_index - 1], dtype=float)
                        - np.asarray(q_path[anchor_index - 2], dtype=float)
                    ) / older_dt
                    previous_acceleration = (
                        previous_velocity - older_velocity
                    ) / (0.5 * (previous_dt + older_dt))
                else:
                    previous_acceleration = previous_velocity / previous_dt
            else:
                previous_dt = None
                previous_velocity = np.zeros(7, dtype=float)
                previous_acceleration = np.zeros(7, dtype=float)

            beam = [{
                "q": anchor_q,
                "roll": float(roll_path[anchor_index]),
                "velocity": previous_velocity,
                "acceleration": previous_acceleration,
                "previous_dt": previous_dt,
                "q_values": [],
                "roll_values": [],
                "durations": [],
                "score": 0.0,
            }]
            failure_detail = None

            for sample_index in range(window_start, window_end + 1):
                self._check_planning_deadline(
                    f"local IK recovery sample {sample_index + 1}/{count}"
                )
                distance = self._distance(
                    dense[sample_index - 1], dense[sample_index]
                )
                orientation_delta = self.quaternion_difference(
                    dense[sample_index - 1].orientation,
                    dense[sample_index].orientation,
                )
                dt = (
                    distance / self.tcp_speed
                    if distance > 1.0e-6
                    else max(0.02, orientation_delta / 0.5)
                )
                next_beam = []
                for state in beam:
                    candidates = []
                    for solver_name in solver_names:
                        try:
                            candidate_q, candidate_roll = self._fallback_ik_candidate(
                                dense[sample_index],
                                state["q"],
                                state["roll"],
                                position_limits,
                                solver_name,
                            )
                            candidate_q = np.asarray(candidate_q, dtype=float)
                            if (
                                not np.all(np.isfinite(candidate_q))
                                or not math.isfinite(float(candidate_roll))
                                or np.any(candidate_q < joint_lower)
                                or np.any(candidate_q > joint_upper)
                            ):
                                continue
                            if any(
                                np.linalg.norm(candidate_q - item[0]) < 1.0e-4
                                and abs(float(candidate_roll) - item[1]) < 1.0e-4
                                for item in candidates
                            ):
                                continue
                            candidates.append((candidate_q, float(candidate_roll)))
                        except Exception:
                            continue

                    for candidate_q, candidate_roll in candidates:
                        velocity = (candidate_q - state["q"]) / dt
                        mean_dt = (
                            dt if state["previous_dt"] is None
                            else 0.5 * (dt + state["previous_dt"])
                        )
                        acceleration = (
                            velocity - state["velocity"]
                        ) / mean_dt
                        jerk = (
                            acceleration - state["acceleration"]
                        ) / mean_dt

                        velocity_ratio = float(np.max(
                            np.abs(velocity) / velocity_limits
                        ))
                        acceleration_ratio = float(np.max(
                            np.abs(acceleration) / acceleration_limits
                        ))
                        jerk_ratio = float(np.max(
                            np.abs(jerk) / jerk_limits
                        ))
                        if (
                            velocity_ratio > 1.0 + 1.0e-6
                            or acceleration_ratio > 1.0 + 1.0e-6
                            or (
                                sample_index >= 2
                                and jerk_ratio > 1.0 + 1.0e-6
                            )
                        ):
                            continue

                        center_cost = float(np.sum(
                            ((candidate_q - midpoint) / half_range) ** 2
                        ))
                        step_cost = (
                            0.10 * float(np.sum((velocity / velocity_limits) ** 2))
                            + 0.30 * float(np.sum(
                                (acceleration / acceleration_limits) ** 2
                            ))
                            + 0.50 * float(np.sum((jerk / jerk_limits) ** 2))
                            + 0.02 * center_cost
                            + 0.05 * (
                                (candidate_roll - state["roll"])
                                / max(self.roll_step, math.radians(1.0))
                            ) ** 2
                        )
                        next_beam.append({
                            "q": candidate_q.copy(),
                            "roll": candidate_roll,
                            "velocity": velocity,
                            "acceleration": acceleration,
                            "previous_dt": dt,
                            "q_values": state["q_values"] + [candidate_q.copy()],
                            "roll_values": state["roll_values"] + [candidate_roll],
                            "durations": state["durations"] + [dt],
                            "score": state["score"] + step_cost,
                        })

                if not next_beam:
                    failure_detail = (
                        f"no dynamically feasible IK branch at sample "
                        f"{sample_index+1}/{count} in window "
                        f"{window_start+1}..{window_end+1}"
                    )
                    break

                next_beam.sort(key=lambda item: item["score"])
                # Keep distinct joint configurations so the beam does not
                # collapse to several numerically identical solver outputs.
                beam = []
                for candidate in next_beam:
                    if any(
                        np.linalg.norm(candidate["q"] - kept["q"]) < 0.015
                        and abs(candidate["roll"] - kept["roll"]) < math.radians(0.5)
                        for kept in beam
                    ):
                        continue
                    beam.append(candidate)
                    if len(beam) >= beam_width:
                        break

            if beam and failure_detail is None:
                selected = min(beam, key=lambda item: item["score"])
                self.get_logger().warning(
                    f"Local-window IK optimization recovered the path around "
                    f"sample {failed_index+1}/{count}: replanned samples "
                    f"{window_start+1}..{window_end+1} "
                    f"({window_end-window_start+1} points), "
                    f"beam width={beam_width}, score={selected['score']:.6g}."
                )
                return {
                    "window_start": window_start,
                    "window_end": window_end,
                    "q_values": selected["q_values"],
                    "roll_values": selected["roll_values"],
                    "durations": selected["durations"],
                    "last_velocity": selected["velocity"],
                    "last_acceleration": selected["acceleration"],
                    "last_dt": selected["previous_dt"],
                }

            last_reason = failure_detail or "window search produced no complete path"
            self.get_logger().warning(
                f"Local-window IK search {window_start+1}..{window_end+1} "
                f"did not find a feasible path: {last_reason}; expanding window."
            )

        raise SprayPaintPlanningError(
            f"Local-window IK optimization failed around sample "
            f"{failed_index+1}/{count}: {last_reason}. "
            "No pointwise fallback was accepted; joint position, velocity, "
            "acceleration and jerk limits remain hard constraints."
        )

    def _differential_seed_path(
        self, dense, start_q, position_limits, apply_startup_ramp=False,
        joint_center_bias=0.0,
    ):
        """Track every TCP sample with a nullspace QP and joint-center bias."""
        count = len(dense)
        velocity_limits = np.asarray(
            [self._joint_velocity_limits[name] * self.velocity_scale
             for name in JOINT_NAMES],
            dtype=float,
        )
        acceleration_limits = np.asarray(
            [self.joint_acceleration_limits[name] * self.acceleration_scale
             for name in JOINT_NAMES],
            dtype=float,
        )
        jerk_limits = np.asarray(
            [self.joint_jerk_limits[name] for name in JOINT_NAMES],
            dtype=float,
        )
        joint_lower = np.asarray(
            [position_limits[name][0] + 1.0e-5 for name in JOINT_NAMES]
        )
        joint_upper = np.asarray(
            [position_limits[name][1] - 1.0e-5 for name in JOINT_NAMES]
        )

        q_path = [np.asarray(start_q, dtype=float).copy()]
        roll_path = [0.0]
        previous_velocity = np.zeros(7, dtype=float)
        previous_acceleration = np.zeros(7, dtype=float)
        previous_dt = None
        initial_velocity_initialized = False
        selected_durations = []
        cumulative_tcp_distance = 0.0
        startup_ramp_distance = (
            0.9375 * self.tcp_speed * self.tcp_speed
            / self._startup_tcp_acceleration
            if apply_startup_ramp else 0.0
        )
        self._startup_ramp_segment_count = 0

        index = 1
        while index < count:
            self._check_planning_deadline(
                f"sequential QP sample {index + 1}/{count}"
            )
            distance = self._distance(dense[index - 1], dense[index])
            orientation_delta = self.quaternion_difference(
                dense[index - 1].orientation, dense[index].orientation
            )
            if distance > 1.0e-6:
                next_distance = cumulative_tcp_distance + distance
                if apply_startup_ramp:
                    dt = (
                        self._startup_time_at_distance(next_distance, self.tcp_speed)
                        - self._startup_time_at_distance(
                            cumulative_tcp_distance, self.tcp_speed
                        )
                    )
                    if cumulative_tcp_distance < startup_ramp_distance - 1.0e-9:
                        self._startup_ramp_segment_count += 1
                else:
                    dt = distance / self.tcp_speed
                cumulative_tcp_distance = next_distance
            else:
                dt = max(0.02, orientation_delta / 0.5)
            selected_durations.append(dt)

            q_previous = q_path[-1]
            roll_previous = roll_path[-1]
            position, rotation, jacobian = self._fk_and_jacobian(q_previous)

            # The approach reaches the first painting pose at the painting
            # speed. Seed the first joint velocity from the first TCP segment
            # instead of incorrectly imposing a rest-to-motion boundary.
            if not initial_velocity_initialized:
                first_pose = dense[0]
                second_pose = dense[1]
                linear_velocity = np.asarray([
                    second_pose.position.x - first_pose.position.x,
                    second_pose.position.y - first_pose.position.y,
                    second_pose.position.z - first_pose.position.z,
                ], dtype=float) / dt
                first_q = self._pose_quaternion(first_pose)
                second_q = self._pose_quaternion(second_pose)
                inverse_first_q = (
                    -first_q[0], -first_q[1], -first_q[2], first_q[3]
                )
                relative_q = self._q_multiply(second_q, inverse_first_q)
                relative_q = self.normalize_quaternion(relative_q)
                relative_vector = np.asarray(relative_q[:3], dtype=float)
                relative_norm = float(np.linalg.norm(relative_vector))
                if relative_norm > 1.0e-12:
                    relative_angle = 2.0 * math.atan2(
                        relative_norm, max(-1.0, min(1.0, float(relative_q[3])))
                    )
                    angular_velocity = (
                        relative_vector * (relative_angle / (relative_norm * dt))
                    )
                else:
                    angular_velocity = np.zeros(3, dtype=float)
                first_target = self._target_matrix(first_pose, roll_previous)
                first_roll_axis = first_target[:3, 1:4][:, 2]
                first_augmented = np.zeros((6, 8), dtype=float)
                first_augmented[:, :7] = jacobian
                first_augmented[3:, 7] = -first_roll_axis
                initial_twist = np.concatenate((linear_velocity, angular_velocity))
                initial_rate, *_ = np.linalg.lstsq(
                    first_augmented, initial_twist, rcond=1.0e-8
                )
                if not np.all(np.isfinite(initial_rate)):
                    raise SprayPaintPlanningError(
                        "Could not derive a finite joint-velocity boundary "
                        "from the first fixed-speed TCP segment."
                    )
                previous_velocity = initial_rate[:7].copy()
                initial_velocity_initialized = True
                self.get_logger().info(
                    "Painting boundary velocity initialized from the first "
                    f"TCP segment ({self.tcp_speed:.4f} m/s); the first QP "
                    "will not assume the robot is stationary."
                )
            target = self._target_matrix(dense[index], roll_previous)
            error = self._pose_residual(position, rotation, target)

            # The augmented Jacobian includes the TCP-local-Z roll variable.
            # Seven joint increments plus one roll increment leave exactly
            # two nullspace variables after the six Cartesian constraints.
            roll_axis = target[:3, 1:4][:, 2]
            augmented = np.zeros((6, 8), dtype=float)
            augmented[:, :7] = jacobian
            augmented[3:, 7] = -roll_axis
            singular_values = np.linalg.svd(augmented, compute_uv=False)
            if singular_values[-1] < 1.0e-8:
                raise SprayPaintPlanningError(
                    f"Local QP Jacobian is rank deficient at TCP sample "
                    f"{index+1}/{count}; no motion will be executed."
                )
            particular = np.linalg.lstsq(augmented, -error, rcond=1.0e-8)[0]
            _, _, right_vectors = np.linalg.svd(augmented, full_matrices=True)
            nullspace = right_vectors[6:, :].T
            if nullspace.shape != (8, 2):
                raise SprayPaintPlanningError(
                    f"Unexpected IK nullspace dimension at sample {index+1}."
                )

            q_base = q_previous + particular[:7]
            q_map = nullspace[:7, :]
            roll_base = roll_previous + particular[7]
            roll_map = nullspace[7, :]

            mean_dt = (
                dt if previous_dt is None
                else 0.5 * (dt + previous_dt)
            )
            velocity_map = q_map / dt
            velocity_base = (q_base - q_previous) / dt
            acceleration_map = velocity_map / mean_dt
            acceleration_base = (
                velocity_base - previous_velocity
            ) / mean_dt
            jerk_map = acceleration_map / mean_dt
            jerk_base = (
                acceleration_base - previous_acceleration
            ) / mean_dt

            # Minimize normalized velocity, acceleration, jerk and roll change.
            hessian = np.eye(2) * 1.0e-8
            gradient = np.zeros(2, dtype=float)
            objective_terms = [
                (0.02, velocity_map, velocity_base, velocity_limits),
            ]
            # Enforce the rest-to-motion boundary immediately. Without this,
            # the first interval can consume the available nullspace freedom and
            # make the next interval infeasible under acceleration limits.
            if index >= 1:
                objective_terms.append(
                    (1.0, acceleration_map, acceleration_base, acceleration_limits)
                )
            if index >= 2:
                objective_terms.append(
                    (2.0, jerk_map, jerk_base, jerk_limits)
                )
            for weight, linear_map, offset, scale in objective_terms:
                normalized_map = linear_map / scale[:, None]
                normalized_offset = offset / scale
                hessian += 2.0 * weight * (
                    normalized_map.T @ normalized_map
                )
                gradient += 2.0 * weight * (
                    normalized_map.T @ normalized_offset
                )
            roll_scale = max(self.roll_step, math.radians(1.0))
            normalized_roll_map = roll_map / roll_scale
            normalized_roll_base = particular[7] / roll_scale
            hessian += 0.2 * np.outer(
                normalized_roll_map, normalized_roll_map
            )
            gradient += 0.2 * normalized_roll_map * normalized_roll_base

            # Bias each complete-path candidate toward the center of the active
            # URDF joint ranges. This is a soft objective only; position limits
            # remain hard QP constraints and are never relaxed.
            if joint_center_bias > 0.0:
                joint_midpoint = 0.5 * (joint_lower + joint_upper)
                joint_half_range = 0.5 * (joint_upper - joint_lower)
                center_map = q_map / joint_half_range[:, None]
                center_offset = (q_base - joint_midpoint) / joint_half_range
                hessian += 2.0 * joint_center_bias * (center_map.T @ center_map)
                gradient += 2.0 * joint_center_bias * (center_map.T @ center_offset)

            constraint_maps = []
            constraint_lower = []
            constraint_upper = []
            constraint_labels = []

            def add_constraint(linear_map, offset, lower, upper, label):
                linear_map = np.asarray(linear_map, dtype=float)
                constraint_maps.append(linear_map)
                constraint_lower.extend(
                    (np.asarray(lower, dtype=float) - np.asarray(offset, dtype=float)).tolist()
                )
                constraint_upper.extend(
                    (np.asarray(upper, dtype=float) - np.asarray(offset, dtype=float)).tolist()
                )
                constraint_labels.extend(
                    f"{label}[{joint_name}]"
                    for joint_name in (
                        JOINT_NAMES if len(linear_map) == len(JOINT_NAMES)
                        else [str(row) for row in range(len(linear_map))]
                    )
                )

            add_constraint(q_map, q_base, joint_lower, joint_upper, "joint_position")
            add_constraint(
                velocity_map, velocity_base,
                -velocity_limits, velocity_limits, "joint_velocity",
            )
            if index >= 1:
                add_constraint(
                    acceleration_map, acceleration_base,
                    -acceleration_limits, acceleration_limits, "joint_acceleration",
                )
            if index >= 2:
                add_constraint(
                    jerk_map, jerk_base, -jerk_limits, jerk_limits, "joint_jerk",
                )
            add_constraint(
                roll_map.reshape((1, 2)),
                np.asarray([roll_base]),
                np.asarray([self.roll_min]),
                np.asarray([self.roll_max]),
                "tcp_local_z_roll",
            )
            qp_matrix = np.vstack(constraint_maps)
            qp_lower = np.asarray(constraint_lower, dtype=float)
            qp_upper = np.asarray(constraint_upper, dtype=float)
            try:
                solution = self._solve_two_variable_qp(
                    hessian, gradient, qp_matrix, qp_lower, qp_upper,
                    constraint_labels=constraint_labels,
                )
            except SprayPaintPlanningError as error:
                try:
                    optimized = self._optimize_local_ik_window(
                        dense,
                        q_path,
                        roll_path,
                        selected_durations,
                        index,
                        position_limits,
                        velocity_limits,
                        acceleration_limits,
                        jerk_limits,
                    )
                    window_start = optimized["window_start"]
                    window_end = optimized["window_end"]
                    q_path = q_path[:window_start] + [
                        np.asarray(value, dtype=float).copy()
                        for value in optimized["q_values"]
                    ]
                    roll_path = roll_path[:window_start] + list(
                        optimized["roll_values"]
                    )
                    selected_durations[window_start - 1:window_end] = list(
                        optimized["durations"]
                    )
                    previous_velocity = np.asarray(
                        optimized["last_velocity"], dtype=float
                    )
                    previous_acceleration = np.asarray(
                        optimized["last_acceleration"], dtype=float
                    )
                    previous_dt = float(optimized["last_dt"])
                    index = window_end + 1
                    continue
                except SprayPaintPlanningError as window_error:
                    velocity_ratio = np.abs(velocity_base) / velocity_limits
                    position_low_violation = np.maximum(joint_lower - q_base, 0.0)
                    position_high_violation = np.maximum(q_base - joint_upper, 0.0)
                    position_violation = float(max(
                        np.max(position_low_violation),
                        np.max(position_high_violation),
                    ))
                    worst_velocity_joint = JOINT_NAMES[int(np.argmax(velocity_ratio))]
                    raise SprayPaintPlanningError(
                        f"Local QP infeasible at dense sample {index+1}/{count}: "
                        f"TCP segment={distance*1000.0:.3f} mm, fixed dt={dt*1000.0:.3f} ms, "
                        f"unadjusted peak joint-velocity ratio="
                        f"{float(np.max(velocity_ratio)):.3f} "
                        f"({worst_velocity_joint}), "
                        f"unadjusted joint-position violation={position_violation:.6f} rad. "
                        f"QP diagnostics: {error}; local-window diagnostics: {window_error}"
                    )
            else:
                q_next = q_base + q_map @ solution
                roll_next = roll_base + float(roll_map @ solution)
            if not np.all(np.isfinite(q_next)) or not math.isfinite(roll_next):
                raise SprayPaintPlanningError(
                    f"Local QP returned a non-finite result at sample {index+1}."
                )

            # Correct the first-order QP step against the nonlinear FK model.
            # The differential QP is locally linear; a small Newton correction
            # prevents accumulated linearization error from rejecting an otherwise
            # feasible TCP sample.
            for _ in range(12):
                actual_position, actual_rotation, jacobian = self._fk_and_jacobian(q_next)
                target_matrix = self._target_matrix(dense[index], roll_next)
                actual_error = self._pose_residual(
                    actual_position, actual_rotation, target_matrix
                )
                position_error_norm = float(np.linalg.norm(actual_error[:3]))
                orientation_error_norm = float(np.linalg.norm(actual_error[3:]))
                if (
                    position_error_norm <= 1.0e-5
                    and orientation_error_norm <= math.radians(0.01)
                ):
                    break

                correction_jacobian = np.zeros((6, 8), dtype=float)
                correction_jacobian[:, :7] = jacobian
                correction_jacobian[3:, 7] = -target_matrix[:3, 3]
                correction, *_ = np.linalg.lstsq(
                    correction_jacobian, -actual_error, rcond=1.0e-8
                )
                if not np.all(np.isfinite(correction)):
                    break

                current_merit = position_error_norm + 0.1 * orientation_error_norm
                accepted = False
                for line_search in range(8):
                    scale = 0.5 ** line_search
                    candidate_q = q_next + scale * correction[:7]
                    candidate_roll = roll_next + scale * float(correction[7])
                    if (
                        np.any(candidate_q < joint_lower)
                        or np.any(candidate_q > joint_upper)
                        or candidate_roll < self.roll_min
                        or candidate_roll > self.roll_max
                    ):
                        continue
                    candidate_position, candidate_rotation, _ = self._fk_and_jacobian(
                        candidate_q
                    )
                    candidate_error = self._pose_residual(
                        candidate_position,
                        candidate_rotation,
                        self._target_matrix(dense[index], candidate_roll),
                    )
                    candidate_merit = (
                        float(np.linalg.norm(candidate_error[:3]))
                        + 0.1 * float(np.linalg.norm(candidate_error[3:]))
                    )
                    if candidate_merit < current_merit - 1.0e-10:
                        q_next = candidate_q
                        roll_next = candidate_roll
                        accepted = True
                        break
                if not accepted:
                    break

            actual_position, actual_rotation, _ = self._fk_and_jacobian(q_next)
            actual_error = self._pose_residual(
                actual_position, actual_rotation,
                self._target_matrix(dense[index], roll_next),
            )
            if (
                np.linalg.norm(actual_error[:3]) > 0.005
                or np.linalg.norm(actual_error[3:]) > math.radians(5.0)
            ):
                raise SprayPaintPlanningError(
                    f"Local QP nonlinear FK residual at sample {index+1}/{count}: "
                    f"position={np.linalg.norm(actual_error[:3])*1000.0:.3f} mm, "
                    f"orientation={math.degrees(np.linalg.norm(actual_error[3:])):.3f} deg. "
                    "No motion will be executed."
                )

            velocity = (q_next - q_previous) / dt
            acceleration = (velocity - previous_velocity) / mean_dt
            jerk = (acceleration - previous_acceleration) / mean_dt
            q_path.append(q_next.copy())
            roll_path.append(roll_next)
            previous_velocity = velocity
            previous_acceleration = acceleration
            previous_dt = dt
            index += 1

            if index % 50 == 0:
                self.get_logger().info(
                    f"Sequential nullspace QP: solved {index+1}/{count} TCP samples."
                )

        self._selected_roll_path = np.asarray(roll_path, dtype=float)
        self._selected_segment_durations = np.asarray(
            selected_durations, dtype=float
        )
        self.get_logger().info(
            "Sequential nullspace QP completed: "
            f"samples={count}, roll range="
            f"{math.degrees(float(np.min(self._selected_roll_path))):.1f}.."
            f"{math.degrees(float(np.max(self._selected_roll_path))):.1f} deg."
        )
        return np.asarray(q_path, dtype=float)

    @staticmethod
    def _difference_operators(segment_durations):
        # Work from interval durations directly; cumulative timestamp
        # subtraction can round a short positive interval down to zero.
        durations = np.asarray(segment_durations, dtype=float)
        if (
            durations.ndim != 1
            or durations.size < 1
            or not np.all(np.isfinite(durations))
            or np.any(durations <= 0.0)
        ):
            raise SprayPaintPlanningError(
                "Trajectory contains a non-finite or non-positive time interval."
            )
        count = durations.size + 1
        first = np.zeros((count - 1, count), dtype=float)
        for i, dt in enumerate(durations):
            first[i, i] = -1.0 / dt
            first[i, i + 1] = 1.0 / dt
        second = np.zeros((max(0, count - 2), count), dtype=float)
        for i in range(count - 2):
            dt = 0.5 * (durations[i] + durations[i + 1])
            second[i] = (first[i + 1] - first[i]) / dt
        third = np.zeros((max(0, count - 3), count), dtype=float)
        for i in range(count - 3):
            dt = 0.5 * (durations[i + 1] + durations[i + 2])
            third[i] = (second[i + 1] - second[i]) / dt
        return first, second, third

    @staticmethod
    def _is_speed_limited_planning_error(error):
        """Return True only for failures that can plausibly improve at lower TCP speed."""
        message = str(error)
        if "Local QP infeasible" in message:
            # The reported unadjusted position offset is measured before the
            # two nullspace variables are applied; it is not a feasibility test.
            # Retry at lower uniform TCP speeds before classifying this as fatal.
            return True
        speed_markers = (
            "fixed-speed translational intervals",
            "requires joint ",
            "fixed TCP speed ",
            "violates OpenArmX joint limits",
            "fixed-speed trajectory violates",
            "joint velocity/acceleration/jerk limits",
        )
        return any(marker in message for marker in speed_markers)


    def _generate_continuation_ik_seed(
        self, dense, start_q, position_limits, group_id,
    ):
        """Build a pose-accurate, temporally continuous seed without dynamic pruning."""
        count = len(dense)
        lower = np.asarray(
            [position_limits[name][0] + 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        upper = np.asarray(
            [position_limits[name][1] - 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        q_path = [np.asarray(start_q, dtype=float).copy()]
        roll_path = [0.0]

        for sample in range(1, count):
            self._check_planning_deadline(
                f"continuation IK seed sample {sample + 1}/{count}"
            )
            q = q_path[-1].copy()
            roll = float(roll_path[-1])
            target_pose = dense[sample]
            best_merit = float("inf")

            for iteration in range(24):
                position, rotation, jacobian = self._fk_and_jacobian(q)
                target = self._target_matrix(target_pose, roll)
                error = self._pose_residual(position, rotation, target)
                position_error = float(np.linalg.norm(error[:3]))
                orientation_error = float(np.linalg.norm(error[3:]))
                merit = position_error + 0.10 * orientation_error
                best_merit = min(best_merit, merit)
                if (
                    position_error <= 2.0e-4
                    and orientation_error <= math.radians(0.10)
                ):
                    break

                augmented = np.zeros((6, 8), dtype=float)
                augmented[:, :7] = jacobian
                augmented[3:, 7] = -target[:3, 3]
                delta, *_ = np.linalg.lstsq(
                    augmented, -error, rcond=1.0e-8
                )
                if not np.all(np.isfinite(delta)):
                    break

                # A small nullspace preference keeps the continuation branch
                # away from joint limits without disturbing the Cartesian step.
                try:
                    _, _, right_vectors = np.linalg.svd(
                        augmented, full_matrices=True
                    )
                    nullspace = right_vectors[6:, :].T
                    center_gradient = np.concatenate((
                        (q - midpoint) / np.maximum(half_range, 1.0e-6),
                        [roll / max(abs(self.roll_min), abs(self.roll_max), 1.0e-3)],
                    ))
                    delta += (
                        -0.015 * nullspace @ (nullspace.T @ center_gradient)
                    )
                except np.linalg.LinAlgError:
                    pass

                delta_norm = float(np.linalg.norm(delta))
                if delta_norm > 0.12:
                    delta *= 0.12 / delta_norm

                accepted = False
                for line_search in range(9):
                    scale = 0.5 ** line_search
                    candidate_q = q + scale * delta[:7]
                    candidate_roll = roll + scale * float(delta[7])
                    if (
                        np.any(candidate_q < lower)
                        or np.any(candidate_q > upper)
                        or candidate_roll < self.roll_min
                        or candidate_roll > self.roll_max
                    ):
                        continue
                    candidate_position, candidate_rotation, _ = (
                        self._fk_and_jacobian(candidate_q)
                    )
                    candidate_error = self._pose_residual(
                        candidate_position,
                        candidate_rotation,
                        self._target_matrix(target_pose, candidate_roll),
                    )
                    candidate_merit = (
                        float(np.linalg.norm(candidate_error[:3]))
                        + 0.10 * float(np.linalg.norm(candidate_error[3:]))
                    )
                    if candidate_merit < merit - 1.0e-11:
                        q = candidate_q
                        roll = candidate_roll
                        accepted = True
                        break
                if not accepted:
                    break

            final_position, final_rotation, _ = self._fk_and_jacobian(q)
            final_error = self._pose_residual(
                final_position,
                final_rotation,
                self._target_matrix(target_pose, roll),
            )
            final_position_error = float(np.linalg.norm(final_error[:3]))
            final_orientation_error = float(np.linalg.norm(final_error[3:]))
            if (
                final_position_error > 0.0015
                or final_orientation_error > math.radians(0.75)
            ):
                raise SprayPaintPlanningError(
                    f"Continuation IK seed cannot reach dense sample "
                    f"{sample + 1}/{count}: position="
                    f"{final_position_error * 1000.0:.3f} mm, orientation="
                    f"{math.degrees(final_orientation_error):.3f} deg; "
                    f"best merit={best_merit:.6g}."
                )

            q_path.append(q.copy())
            roll_path.append(float(roll))
            if sample % 50 == 0:
                self.get_logger().info(
                    f"Continuation IK seed: solved {sample + 1}/{count} "
                    "Cartesian samples; no dynamic limits have been relaxed."
                )

        self.get_logger().info(
            f"Group {group_id}: pose-accurate continuation seed generated "
            f"for all {count} samples; dynamic feasibility will be optimized "
            "and independently hard-validated over the complete horizon."
        )
        return np.asarray(q_path, dtype=float), np.asarray(roll_path, dtype=float)

    def _optimize_complete_ik_horizon(
        self, dense, seed_q, seed_roll, durations, position_limits,
        velocity_limits, acceleration_limits, jerk_limits, group_id,
    ):
        """Refine every joint and TCP-local-Z roll sample in one sparse horizon solve."""
        self._check_planning_deadline("global IK horizon optimizer setup")
        try:
            from scipy.optimize import least_squares
            from scipy.sparse import lil_matrix
        except Exception as error:
            raise SprayPaintPlanningError(
                f"SciPy global IK optimizer is unavailable: {error}"
            )

        seed_q = np.asarray(seed_q, dtype=float)
        seed_roll = np.asarray(seed_roll, dtype=float)
        durations = np.asarray(durations, dtype=float)
        count = len(dense)
        if (
            seed_q.shape != (count, 7)
            or seed_roll.shape != (count,)
            or durations.shape != (count - 1,)
            or np.any(durations <= 0.0)
        ):
            raise SprayPaintPlanningError(
                "Global IK optimizer received inconsistent whole-path dimensions."
            )

        # The approach endpoint is fixed. Every later joint and roll sample is
        # optimized together; no CSV/dense TCP sample is removed or retimed.
        variable_samples = count - 1
        variables_per_sample = 8
        variable_count = variable_samples * variables_per_sample
        lower_q = np.asarray(
            [position_limits[name][0] + 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        upper_q = np.asarray(
            [position_limits[name][1] - 1.0e-5 for name in JOINT_NAMES],
            dtype=float,
        )
        lower = np.tile(np.concatenate((lower_q, [self.roll_min])), variable_samples)
        upper = np.tile(np.concatenate((upper_q, [self.roll_max])), variable_samples)
        x0 = np.column_stack((seed_q[1:], seed_roll[1:])).reshape(-1)
        x0 = np.minimum(np.maximum(x0, lower + 1.0e-9), upper - 1.0e-9)

        first_scale = 1.0 / durations[:, None]
        second_dt = 0.5 * (durations[:-1] + durations[1:])
        third_dt = 0.5 * (durations[1:-1] + durations[2:])
        velocity_scale = np.asarray(velocity_limits, dtype=float)
        acceleration_scale = np.asarray(acceleration_limits, dtype=float)
        jerk_scale = np.asarray(jerk_limits, dtype=float)

        pose_rows = 6 * variable_samples
        velocity_rows = 7 * (count - 1)
        acceleration_rows = 7 * max(0, count - 2)
        jerk_rows = 7 * max(0, count - 3)
        roll_rows = max(0, count - 2)
        residual_count = (
            pose_rows + velocity_rows + acceleration_rows + jerk_rows + roll_rows
        )

        sparsity = lil_matrix((residual_count, variable_count), dtype=np.int8)
        row = 0
        for sample in range(1, count):
            col = (sample - 1) * variables_per_sample
            sparsity[row:row + 6, col:col + 8] = 1
            row += 6
        for sample in range(count - 1):
            for joint in range(7):
                r = row + sample * 7 + joint
                if sample > 0:
                    c = (sample - 1) * 8 + joint
                    sparsity[r, c] = 1
                c = sample * 8 + joint
                sparsity[r, c] = 1
        row += velocity_rows
        for sample in range(count - 2):
            for joint in range(7):
                r = row + sample * 7 + joint
                for point in (sample, sample + 1, sample + 2):
                    if point > 0:
                        sparsity[r, (point - 1) * 8 + joint] = 1
        row += acceleration_rows
        for sample in range(count - 3):
            for joint in range(7):
                r = row + sample * 7 + joint
                for point in (sample, sample + 1, sample + 2, sample + 3):
                    if point > 0:
                        sparsity[r, (point - 1) * 8 + joint] = 1
        row += jerk_rows
        for sample in range(1, count - 1):
            r = row + sample - 1
            for point in (sample - 1, sample, sample + 1):
                if point > 0:
                    sparsity[r, (point - 1) * 8 + 7] = 1

        evaluation_count = 0
        def residual(vector):
            nonlocal evaluation_count
            evaluation_count += 1
            if evaluation_count % 2 == 1:
                self._check_planning_deadline(
                    f"global IK horizon residual evaluation {evaluation_count}"
                )
            path = np.empty((count, 7), dtype=float)
            rolls = np.empty(count, dtype=float)
            path[0] = seed_q[0]
            rolls[0] = seed_roll[0]
            values = vector.reshape((variable_samples, 8))
            path[1:] = values[:, :7]
            rolls[1:] = values[:, 7]

            output = np.empty(residual_count, dtype=float)
            cursor = 0
            # Cartesian pose equations are weighted strongly; final acceptance
            # still uses independent hard FK tolerances.
            for sample in range(1, count):
                position, rotation, _ = self._fk_and_jacobian(path[sample])
                error = self._pose_residual(
                    position, rotation, self._target_matrix(dense[sample], rolls[sample])
                )
                output[cursor:cursor + 3] = error[:3] * 1000.0
                output[cursor + 3:cursor + 6] = error[3:] * (180.0 / math.pi)
                cursor += 6

            velocity = np.diff(path, axis=0) / durations[:, None]
            normalized_velocity = velocity / velocity_scale[None, :]
            output[cursor:cursor + velocity_rows] = (
                0.35 * normalized_velocity
                + 8.0 * np.maximum(
                    np.abs(normalized_velocity) - 0.85, 0.0
                ) * np.sign(normalized_velocity)
            ).reshape(-1)
            cursor += velocity_rows
            if acceleration_rows:
                acceleration = np.diff(velocity, axis=0) / second_dt[:, None]
                normalized_acceleration = acceleration / acceleration_scale[None, :]
                output[cursor:cursor + acceleration_rows] = (
                    0.45 * normalized_acceleration
                    + 8.0 * np.maximum(np.abs(normalized_acceleration) - 0.85, 0.0)
                    * np.sign(normalized_acceleration)
                ).reshape(-1)
                cursor += acceleration_rows
            if jerk_rows:
                jerk = np.diff(acceleration, axis=0) / third_dt[:, None]
                normalized_jerk = jerk / jerk_scale[None, :]
                output[cursor:cursor + jerk_rows] = (
                    0.65 * normalized_jerk
                    + 8.0 * np.maximum(np.abs(normalized_jerk) - 0.85, 0.0)
                    * np.sign(normalized_jerk)
                ).reshape(-1)
                cursor += jerk_rows
            if roll_rows:
                roll_delta = np.diff(rolls, n=2)
                output[cursor:cursor + roll_rows] = (
                    0.15 * roll_delta / max(self.roll_step, math.radians(1.0))
                )
            return output

        self.get_logger().info(
            f"Group {group_id}: starting sparse whole-horizon IK optimization; "
            f"samples={count}, variables={variable_count}, "
            f"hard TCP timing fixed, all waypoints retained."
        )
        result = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            jac="2-point",
            jac_sparsity=sparsity.tocsr(),
            method="trf",
            tr_solver="lsmr",
            x_scale="jac",
            ftol=2.0e-3,
            xtol=2.0e-3,
            gtol=2.0e-3,
            max_nfev=12,
            verbose=0,
        )
        self._check_planning_deadline("global IK horizon optimizer completion")
        optimized = result.x.reshape((variable_samples, 8))
        path = np.vstack((seed_q[0], optimized[:, :7]))
        rolls = np.concatenate(([seed_roll[0]], optimized[:, 7]))
        if (
            not np.all(np.isfinite(path))
            or not np.all(np.isfinite(rolls))
        ):
            raise SprayPaintPlanningError(
                "Global IK horizon optimizer returned non-finite joint values."
            )

        max_position_error = 0.0
        max_orientation_error = 0.0
        for sample in range(count):
            self._check_planning_deadline(
                f"global IK optimized FK verification {sample + 1}/{count}"
            )
            position, rotation, _ = self._fk_and_jacobian(path[sample])
            error = self._pose_residual(
                position, rotation, self._target_matrix(dense[sample], rolls[sample])
            )
            max_position_error = max(max_position_error, float(np.linalg.norm(error[:3])))
            max_orientation_error = max(
                max_orientation_error, float(np.linalg.norm(error[3:]))
            )
        if (
            max_position_error > 0.001
            or max_orientation_error > math.radians(0.5)
        ):
            raise SprayPaintPlanningError(
                "Global IK horizon optimization did not preserve the complete TCP path: "
                f"max position error={max_position_error*1000.0:.3f} mm, "
                f"max orientation error={math.degrees(max_orientation_error):.3f} deg."
            )

        self.get_logger().info(
            f"Group {group_id}: sparse whole-horizon IK optimization finished "
            f"(status={result.status}, evaluations={result.nfev}, "
            f"cost={result.cost:.6g}); maximum FK error="
            f"{max_position_error*1000.0:.3f} mm/"
            f"{math.degrees(max_orientation_error):.3f} deg. "
            "Independent hard joint velocity/acceleration/jerk and collision "
            "validation remains mandatory."
        )
        return path, rolls

    def _compute_group_joint_path(self, group_id, waypoints, start_state):
        """Plan once at the requested painting speed; never slow the CSV path."""
        self._check_planning_deadline("fixed requested TCP speed planning")
        target_speed = float(self._requested_tcp_speed)
        self.tcp_speed = target_speed
        self._speed_search_iterations = 1
        self.get_logger().info(
            f"Group {group_id}: planning at the required constant TCP speed "
            f"{target_speed:.4f} m/s. No lower-speed retries or time scaling "
            "are permitted for the painting path."
        )
        try:
            result = self._compute_group_joint_path_at_speed(
                group_id, waypoints, start_state
            )
            self._check_planning_deadline("fixed-speed group validation")
            self.tcp_speed = target_speed
            return result
        except Exception:
            self.tcp_speed = target_speed
            raise

    def _compute_group_joint_path_at_speed(self, group_id, waypoints, start_state):
        """Build and verify one fixed-speed path using constrained sequential QPs."""
        if not waypoints:
            raise SprayPaintPlanningError(f"Group {group_id} has no TCP waypoints.")
        if not self._joint_velocity_limits:
            self._load_joint_velocity_limits()
        limits = self._load_spray_position_limits()
        self._load_spray_kinematic_chain()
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
                    f"{name}: valid acceleration and jerk limits are required."
                )

        template = start_state or self.build_measured_start_state()
        if template is None:
            raise SprayPaintPlanningError("No measured start state is available.")
        start_map = dict(zip(template.joint_state.name, template.joint_state.position))
        if any(name not in start_map for name in JOINT_NAMES):
            raise SprayPaintPlanningError("Start state does not contain all seven arm joints.")
        start_q = np.asarray([float(start_map[name]) for name in JOINT_NAMES])
        for j, name in enumerate(JOINT_NAMES):
            lower, upper = limits[name]
            if not lower <= start_q[j] <= upper:
                raise SprayPaintPlanningError(f"Measured start {name} violates URDF limits.")

        start_pose = self._get_tcp_fk(template, f"Group {group_id} start FK")
        if start_pose is None:
            raise SprayPaintPlanningError("Could not calculate the initial-approach endpoint FK.")

        expected_start_pose = waypoints[0]
        position_error = self._distance(start_pose, expected_start_pose)
        orientation_error = self.quaternion_difference(
            start_pose.orientation, expected_start_pose.orientation
        )
        if (
            position_error > self.verify_position_tolerance
            or orientation_error > self.verify_orientation_tolerance
        ):
            raise SprayPaintPlanningError(
                "Initial approach does not reach the first CSV pose: "
                f"position={position_error*1000.0:.2f} mm, "
                f"orientation={math.degrees(orientation_error):.3f} deg."
            )

        anchored = [self.copy_pose(start_pose)] + [
            self.copy_pose(p) for p in waypoints[1:]
        ]
        dense = self._densify_group(anchored)
        count = len(dense)
        if count < 2:
            raise SprayPaintPlanningError("The densified painting path has fewer than two samples.")

        distances = [0.0]
        segment_distances = []
        for i in range(1, len(dense)):
            step = self._distance(dense[i-1], dense[i])
            segment_distances.append(step)
            distances.append(distances[-1] + step)
        vmax = np.asarray([self._joint_velocity_limits[n] * self.velocity_scale for n in JOINT_NAMES])
        amax = np.asarray([self.joint_acceleration_limits[n] * self.acceleration_scale for n in JOINT_NAMES])
        jmax = np.asarray([self.joint_jerk_limits[n] for n in JOINT_NAMES])

        # Deterministic multi-start whole-path search. Each candidate is a
        # complete sequential IK path generated with a different joint-center
        # objective. Rank complete paths globally instead of accepting the first
        # locally attractive nullspace solution. All hard constraints are still
        # enforced by the QP and the full-path checks below.
        bias_schedule = (0.0, 0.01, 0.04, 0.15, 0.5, 1.5, 4.0, 10.0)
        candidate_count = min(max(1, self.beam_width), len(bias_schedule))
        path_candidates = []
        candidate_errors = []

        joint_lower = np.asarray(
            [limits[name][0] + 1.0e-5 for name in JOINT_NAMES], dtype=float
        )
        joint_upper = np.asarray(
            [limits[name][1] - 1.0e-5 for name in JOINT_NAMES], dtype=float
        )
        midpoint = 0.5 * (joint_lower + joint_upper)
        half_range = 0.5 * (joint_upper - joint_lower)

        # Start with a whole-horizon solve before any sequential sample is fixed.
        # Each sample receives an independent first-order IK estimate from the
        # measured approach endpoint; the sparse optimizer then solves all
        # samples together under the unchanged fixed TCP time law.
        global_durations = np.asarray([
            distance / self.tcp_speed
            if distance > 1.0e-6
            else max(
                0.02,
                self.quaternion_difference(
                    dense[index].orientation, dense[index + 1].orientation
                ) / 0.5,
            )
            for index, distance in enumerate(segment_distances)
        ], dtype=float)
        # Build a continuous pose-accurate seed by tracking each dense TCP
        # sample from the preceding solved configuration. Do not impose joint
        # dynamic limits here: the following sparse horizon solve considers
        # the complete path and the final validator enforces hard limits.
        global_seed_q, global_seed_roll = self._generate_continuation_ik_seed(
            dense, start_q, limits, group_id
        )

        saved_deadline = self._planning_deadline
        global_deadline = time.monotonic() + 12.0
        if saved_deadline is not None:
            global_deadline = min(saved_deadline, global_deadline)
        self._planning_deadline = global_deadline
        try:
            self.get_logger().info(
                f"Group {group_id}: attempting FIRST-SAMPLE whole-horizon IK "
                f"before sequential QP; samples={count}, "
                f"fixed TCP speed={self.tcp_speed:.4f} m/s, "
                "approach endpoint joint state remains anchored."
            )
            global_q, global_roll = self._optimize_complete_ik_horizon(
                dense, global_seed_q, global_seed_roll, global_durations,
                limits, vmax, amax, jmax, group_id,
            )
            first_op, second_op, third_op = self._difference_operators(
                global_durations
            )
            center_cost = float(np.mean(np.sum(
                ((global_q - midpoint[None, :]) / half_range[None, :]) ** 2,
                axis=1,
            )))
            velocity_cost = float(np.mean(
                (first_op @ global_q / vmax[None, :]) ** 2
            ))
            acceleration_cost = (
                float(np.mean(
                    (second_op @ global_q / amax[None, :]) ** 2
                )) if second_op.size else 0.0
            )
            jerk_cost = (
                float(np.mean(
                    (third_op @ global_q / jmax[None, :]) ** 2
                )) if third_op.size else 0.0
            )
            global_score = (
                center_cost + 0.20 * velocity_cost
                + 0.30 * acceleration_cost + 0.50 * jerk_cost
            )
            path_candidates.append((
                global_score, global_q, global_roll, global_durations.copy(),
                "GLOBAL_FROM_START",
                (center_cost, velocity_cost, acceleration_cost, jerk_cost),
            ))
            self.get_logger().info(
                f"Group {group_id}: FIRST-SAMPLE whole-horizon IK produced "
                f"a complete candidate; score={global_score:.6g}."
            )
        except Exception as global_error:
            candidate_errors.append(f"GLOBAL_FROM_START: {global_error}")
            self.get_logger().warning(
                f"Group {group_id}: FIRST-SAMPLE whole-horizon IK did not "
                f"produce a verified seed; trying sequential candidates next: "
                f"{global_error}"
            )
        finally:
            self._planning_deadline = saved_deadline

        for candidate_index, center_bias in enumerate(bias_schedule[:candidate_count], 1):
            try:
                candidate_q = self._differential_seed_path(
                    dense, start_q, limits, apply_startup_ramp=False,
                    joint_center_bias=center_bias,
                )
                candidate_roll = self._selected_roll_path.copy()
                candidate_durations = self._selected_segment_durations.copy()
                if len(candidate_roll) != count or len(candidate_durations) != count - 1:
                    raise SprayPaintPlanningError(
                        "Multi-start IK candidate returned incomplete path metadata."
                    )


                # Score the entire candidate, including joint-limit margin and
                # normalized velocity, acceleration and jerk at fixed TCP timing.
                midpoint = 0.5 * (joint_lower + joint_upper)
                half_range = 0.5 * (joint_upper - joint_lower)
                center_cost = float(np.mean(np.sum(
                    ((candidate_q - midpoint[None, :]) / half_range[None, :]) ** 2,
                    axis=1,
                )))
                first_op, second_op, third_op = self._difference_operators(
                    candidate_durations
                )
                velocity_cost = float(np.mean((first_op @ candidate_q / vmax[None, :]) ** 2))
                acceleration_cost = (
                    float(np.mean((second_op @ candidate_q / amax[None, :]) ** 2))
                    if second_op.size else 0.0
                )
                jerk_cost = (
                    float(np.mean((third_op @ candidate_q / jmax[None, :]) ** 2))
                    if third_op.size else 0.0
                )
                score = (
                    center_cost + 0.20 * velocity_cost
                    + 0.30 * acceleration_cost + 0.50 * jerk_cost
                )
                path_candidates.append((
                    score, candidate_q.copy(), candidate_roll,
                    candidate_durations, center_bias,
                    (center_cost, velocity_cost, acceleration_cost, jerk_cost),
                ))
                self.get_logger().info(
                    f"Group {group_id}: complete IK candidate "
                    f"{candidate_index}/{candidate_count} succeeded; "
                    f"joint-center bias={center_bias:.3g}, whole-path score={score:.6g}."
                )
            except Exception as candidate_error:
                candidate_errors.append(
                    f"bias={center_bias:.3g}: {candidate_error}"
                )
                self.get_logger().warning(
                    f"Group {group_id}: whole-path IK candidate "
                    f"{candidate_index}/{candidate_count} failed "
                    f"(joint-center bias={center_bias:.3g}): {candidate_error}"
                )

        if not path_candidates:
            # The sequential QP can fail before producing a complete seed even
            # when each TCP pose is individually reachable. Generate complete
            # kinematic seeds with three independent numerical IK methods, then
            # let the sparse horizon optimizer resolve continuity/dynamics.
            fallback_errors = []
            fallback_durations = []
            for sample in range(1, count):
                distance = segment_distances[sample - 1]
                orientation_delta = self.quaternion_difference(
                    dense[sample - 1].orientation, dense[sample].orientation
                )
                fallback_durations.append(
                    distance / self.tcp_speed
                    if distance > 1.0e-6
                    else max(0.02, orientation_delta / 0.5)
                )

            for solver_name in ("DLS", "JACOBIAN_TRANSPOSE", "SVD_PINV"):
                try:
                    self._check_planning_deadline(
                        f"whole-path {solver_name} fallback seed generation"
                    )
                    seed_path = [start_q.copy()]
                    seed_rolls = [0.0]
                    for sample in range(1, count):
                        self._check_planning_deadline(
                            f"{solver_name} seed sample {sample + 1}/{count}"
                        )
                        next_q, next_roll = self._fallback_ik_candidate(
                            dense[sample], seed_path[-1], seed_rolls[-1],
                            limits, solver_name,
                        )
                        seed_path.append(np.asarray(next_q, dtype=float).copy())
                        seed_rolls.append(float(next_roll))

                    seed_path = np.asarray(seed_path, dtype=float)
                    seed_rolls = np.asarray(seed_rolls, dtype=float)
                    optimized_q, optimized_roll = self._optimize_complete_ik_horizon(
                        dense, seed_path, seed_rolls, fallback_durations,
                        limits, vmax, amax, jmax, group_id,
                    )
                    first_op, second_op, third_op = self._difference_operators(
                        fallback_durations
                    )
                    midpoint = 0.5 * (joint_lower + joint_upper)
                    half_range = 0.5 * (joint_upper - joint_lower)
                    center_cost = float(np.mean(np.sum(
                        ((optimized_q - midpoint[None, :]) / half_range[None, :]) ** 2,
                        axis=1,
                    )))
                    velocity_cost = float(np.mean(
                        (first_op @ optimized_q / vmax[None, :]) ** 2
                    ))
                    acceleration_cost = (
                        float(np.mean(
                            (second_op @ optimized_q / amax[None, :]) ** 2
                        )) if second_op.size else 0.0
                    )
                    jerk_cost = (
                        float(np.mean(
                            (third_op @ optimized_q / jmax[None, :]) ** 2
                        )) if third_op.size else 0.0
                    )
                    score = (
                        center_cost + 0.20 * velocity_cost
                        + 0.30 * acceleration_cost + 0.50 * jerk_cost
                    )
                    path_candidates.append((
                        score, optimized_q, optimized_roll,
                        np.asarray(fallback_durations, dtype=float),
                        f"GLOBAL_{solver_name}",
                        (center_cost, velocity_cost, acceleration_cost, jerk_cost),
                    ))
                    self.get_logger().info(
                        f"Group {group_id}: global fallback seed "
                        f"{solver_name} produced a complete optimized path; "
                        f"score={score:.6g}."
                    )
                except Exception as fallback_error:
                    fallback_errors.append(f"{solver_name}: {fallback_error}")
                    self.get_logger().warning(
                        f"Group {group_id}: global fallback seed "
                        f"{solver_name} failed: {fallback_error}"
                    )

        if not path_candidates:
            details = " | ".join(candidate_errors[-3:] + fallback_errors[-3:])
            raise SprayPaintPlanningError(
                f"Group {group_id}: all sequential and whole-horizon IK "
                f"candidate generators failed before hard path validation. {details}"
            )

        path_candidates.sort(key=lambda item: item[0])

        # Spend the bounded nonlinear-solver budget only on the best few
        # complete seeds, rather than running a costly horizon solve for every
        # joint-center bias. Keep the unrefined seed if refinement fails.
        refined_candidates = []
        for seed_item in path_candidates[:min(3, len(path_candidates))]:
            (
                seed_score, seed_q, seed_roll, seed_durations,
                seed_bias, seed_costs,
            ) = seed_item
            if str(seed_bias).startswith("GLOBAL_"):
                refined_candidates.append(seed_item)
                continue
            try:
                optimized_q, optimized_roll = self._optimize_complete_ik_horizon(
                    dense, seed_q, seed_roll, seed_durations,
                    limits, vmax, amax, jmax, group_id,
                )
                first_op, second_op, third_op = self._difference_operators(
                    seed_durations
                )
                center_cost = float(np.mean(np.sum(
                    ((optimized_q - midpoint[None, :]) / half_range[None, :]) ** 2,
                    axis=1,
                )))
                velocity_cost = float(np.mean(
                    (first_op @ optimized_q / vmax[None, :]) ** 2
                ))
                acceleration_cost = (
                    float(np.mean(
                        (second_op @ optimized_q / amax[None, :]) ** 2
                    )) if second_op.size else 0.0
                )
                jerk_cost = (
                    float(np.mean(
                        (third_op @ optimized_q / jmax[None, :]) ** 2
                    )) if third_op.size else 0.0
                )
                optimized_score = (
                    center_cost + 0.20 * velocity_cost
                    + 0.30 * acceleration_cost + 0.50 * jerk_cost
                )
                refined_candidates.append((
                    optimized_score, optimized_q, optimized_roll,
                    seed_durations, f"GLOBAL_{seed_bias}",
                    (center_cost, velocity_cost, acceleration_cost, jerk_cost),
                ))
            except Exception as optimizer_error:
                self.get_logger().warning(
                    f"Group {group_id}: global refinement of seed "
                    f"{seed_bias} failed; retaining its complete original "
                    f"IK path for hard validation: {optimizer_error}"
                )
                refined_candidates.append(seed_item)

        path_candidates = (
            refined_candidates + path_candidates[min(3, len(path_candidates)):]
        )
        path_candidates.sort(key=lambda item: item[0])
        (
            selected_score, q_dense, roll_dense, selected_durations,
            selected_bias, selected_costs,
        ) = path_candidates[0]
        self._selected_roll_path = roll_dense.copy()
        self._selected_segment_durations = selected_durations.copy()
        self.get_logger().info(
            f"Group {group_id}: selected globally best complete IK candidate "
            f"from {len(path_candidates)}/{candidate_count}; "
            f"joint-center bias/seed={selected_bias}, score={selected_score:.6g}, "
            f"costs(center/velocity/acceleration/jerk)="
            f"{selected_costs[0]:.5g}/{selected_costs[1]:.5g}/"
            f"{selected_costs[2]:.5g}/{selected_costs[3]:.5g}. "
            "The selected path will now undergo full FK, dynamic and collision validation."
        )
        q_dense = q_dense.copy()

        # The initial MoveGroup approach ends at the first CSV pose.
        # All CSV painting translation segments use the selected fixed TCP speed.
        # Near-zero translation segments receive independently validated durations.
        segment_durations = []
        rotation_only_indices = []
        stationary_indices = []
        for index, distance in enumerate(segment_distances):
            joint_delta = float(np.max(np.abs(q_dense[index + 1] - q_dense[index])))
            orientation_delta = self.quaternion_difference(
                dense[index].orientation, dense[index + 1].orientation
            )
            if distance > 1.0e-6:
                if index < self._startup_ramp_segment_count:
                    segment_durations.append(
                        float(self._selected_segment_durations[index])
                    )
                else:
                    segment_durations.append(distance / self.tcp_speed)
            else:
                if orientation_delta > 1.0e-6:
                    rotation_only_indices.append(index)
                else:
                    stationary_indices.append(index)
                minimum_duration = max(
                    float(np.max(
                        np.abs(q_dense[index + 1] - q_dense[index]) / vmax
                    )),
                    1.0e-4,
                )
                qp_duration = float(self._selected_segment_durations[index])
                segment_durations.append(max(minimum_duration * 1.02, qp_duration))

        if not segment_durations:
            raise SprayPaintPlanningError(
                f"Group {group_id}: no trajectory segments were generated."
            )

        # Only orientation-only/stationary intervals may be lengthened.
        # Translational painting intervals remain fixed at distance / tcp_speed.
        adjustable_indices = rotation_only_indices + stationary_indices
        times = np.concatenate((
            [0.0], np.cumsum(np.asarray(segment_durations, dtype=float))
        ))
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            raise SprayPaintPlanningError(
                f"Group {group_id}: cumulative trajectory timestamps lost "
                "strictly increasing precision. No motion will be executed."
            )
        limit_ratios = None
        for iteration in range(41):
            first, second, third = self._difference_operators(segment_durations)
            velocity_matrix = np.abs(first @ q_dense) / vmax[None, :]
            acceleration_matrix = np.abs(second @ q_dense) / amax[None, :]
            jerk_matrix = np.abs(third @ q_dense) / jmax[None, :]
            limit_ratios = (
                float(np.max(velocity_matrix)),
                float(np.max(acceleration_matrix)) if acceleration_matrix.size else 0.0,
                float(np.max(jerk_matrix)) if jerk_matrix.size else 0.0,
            )
            startup_ramp_indices = set(
                range(min(self._startup_ramp_segment_count, len(segment_durations)))
            )
            fixed_translation = [
                index for index in range(len(segment_durations))
                if index not in adjustable_indices
                and index not in startup_ramp_indices
            ]
            fixed_set = set(fixed_translation)
            if fixed_translation:
                fixed_velocity = velocity_matrix[fixed_translation, :]
                local_index, joint_index = np.unravel_index(
                    int(np.argmax(fixed_velocity)), fixed_velocity.shape
                )
                fixed_ratio = float(fixed_velocity[local_index, joint_index])
                if fixed_ratio > 1.0 + 1.0e-6:
                    segment_index = fixed_translation[local_index]
                    raise SprayPaintPlanningError(
                        f"Group {group_id}: requested {self.tcp_speed:.4f} m/s "
                        f"requires joint {JOINT_NAMES[joint_index]} velocity "
                        f"ratio {fixed_ratio:.3f} on translational segment "
                        f"{segment_index+1}/{len(segment_durations)}. Its duration "
                        "is fixed by TCP speed, so changing orientation-only "
                        "timing cannot solve this violation. A different valid "
                        "IK path is required; no motion will be executed."
                    )

            # These derivative samples depend exclusively on fixed-speed
            # translational intervals. Changing rotation-only durations cannot
            # change their values, so fail with the exact immutable violation.
            fixed_accel_rows = [
                i for i in range(acceleration_matrix.shape[0])
                if i in fixed_set and (i + 1) in fixed_set
            ]
            if fixed_accel_rows:
                values = acceleration_matrix[fixed_accel_rows, :]
                row_local, joint_index = np.unravel_index(
                    int(np.argmax(values)), values.shape
                )
                ratio = float(values[row_local, joint_index])
                if ratio > 1.0 + 1.0e-6:
                    row = fixed_accel_rows[row_local]
                    raise SprayPaintPlanningError(
                        f"Group {group_id}: fixed-speed translational intervals "
                        f"{row+1}-{row+2} exceed joint acceleration limit: "
                        f"{JOINT_NAMES[joint_index]} ratio={ratio:.3f} at "
                        f"acceleration sample {row+1}. Orientation-only timing "
                        "cannot change this sample. A different continuous IK "
                        "path is required; no motion will be executed."
                    )

            fixed_jerk_rows = [
                i for i in range(jerk_matrix.shape[0])
                if i in fixed_set and (i + 1) in fixed_set and (i + 2) in fixed_set
            ]
            if fixed_jerk_rows:
                values = jerk_matrix[fixed_jerk_rows, :]
                row_local, joint_index = np.unravel_index(
                    int(np.argmax(values)), values.shape
                )
                ratio = float(values[row_local, joint_index])
                if ratio > 1.0 + 1.0e-6:
                    row = fixed_jerk_rows[row_local]
                    raise SprayPaintPlanningError(
                        f"Group {group_id}: fixed-speed translational intervals "
                        f"{row+1}-{row+3} exceed joint jerk limit: "
                        f"{JOINT_NAMES[joint_index]} ratio={ratio:.3f} at "
                        f"jerk sample {row+1}. Orientation-only timing cannot "
                        "change this sample. A different continuous IK path "
                        "is required; no motion will be executed."
                    )
            if all(value <= 1.0 + 1.0e-6 for value in limit_ratios):
                break
            if not adjustable_indices:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: the requested {self.tcp_speed:.4f} m/s "
                    "painting speed violates joint velocity/acceleration/jerk "
                    f"limits (ratios v/a/j={limit_ratios[0]:.3f}/"
                    f"{limit_ratios[1]:.3f}/{limit_ratios[2]:.3f}). "
                    "There are no orientation-only intervals that can be "
                    "lengthened without slowing a painting segment. No motion "
                    "will be executed."
                )
            factor = max(
                1.05,
                limit_ratios[0],
                math.sqrt(limit_ratios[1]),
                limit_ratios[2] ** (1.0 / 3.0),
            ) * 1.05
            if not math.isfinite(factor) or factor <= 1.0:
                raise SprayPaintPlanningError(
                    f"Group {group_id}: invalid orientation-time adjustment "
                    f"factor {factor!r}. No motion will be executed."
                )
            for segment_index in adjustable_indices:
                segment_durations[segment_index] *= factor
            if (
                not all(math.isfinite(value) and value > 0.0
                        for value in segment_durations)
                or max(segment_durations) > 1.0e8
            ):
                if acceleration_matrix.size:
                    accel_row, accel_joint = np.unravel_index(
                        int(np.argmax(acceleration_matrix)),
                        acceleration_matrix.shape,
                    )
                    accel_detail = (
                        f"{JOINT_NAMES[accel_joint]} at acceleration sample "
                        f"{accel_row+1}: {acceleration_matrix[accel_row, accel_joint]:.3f}"
                    )
                else:
                    accel_detail = "n/a"
                if jerk_matrix.size:
                    jerk_row, jerk_joint = np.unravel_index(
                        int(np.argmax(jerk_matrix)), jerk_matrix.shape
                    )
                    jerk_detail = (
                        f"{JOINT_NAMES[jerk_joint]} at jerk sample "
                        f"{jerk_row+1}: {jerk_matrix[jerk_row, jerk_joint]:.3f}"
                    )
                else:
                    jerk_detail = "n/a"
                raise SprayPaintPlanningError(
                    f"Group {group_id}: orientation-only timing did not converge "
                    f"after iteration {iteration+1}; ratios v/a/j="
                    f"{limit_ratios[0]:.3f}/{limit_ratios[1]:.3f}/"
                    f"{limit_ratios[2]:.3f}; worst acceleration={accel_detail}; "
                    f"worst jerk={jerk_detail}; longest interval="
                    f"{max(segment_durations):.3g}s. Translational segment "
                    f"durations remain fixed for TCP speed {self.tcp_speed:.4f} m/s. "
                    "No motion will be executed."
                )
            times = np.concatenate((
                [0.0], np.cumsum(np.asarray(segment_durations, dtype=float))
            ))
            if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
                raise SprayPaintPlanningError(
                    f"Group {group_id}: cumulative timestamps cannot represent "
                    "all positive intervals distinctly. No motion will be executed."
                )
        else:
            raise SprayPaintPlanningError(
                f"Group {group_id}: joint dynamic limits could not be met by "
                "lengthening orientation-only intervals while preserving the "
                f"requested {self.tcp_speed:.4f} m/s translational painting "
                f"speed. Last ratios v/a/j={limit_ratios[0]:.3f}/"
                f"{limit_ratios[1]:.3f}/{limit_ratios[2]:.3f}. No motion will "
                "be executed."
            )

        final_ratios = limit_ratios
        self.get_logger().info(
            f"Group {group_id}: multi-start nullspace IK completed for all {count} "
            f"samples; fixed painting TCP speed={self.tcp_speed:.4f} m/s; "
            f"startup ramp={self._startup_ramp_segment_count} intervals at "
            f"{self._startup_tcp_acceleration:.2f} m/s^2; "
            f"orientation-only intervals={len(rotation_only_indices)}, "
            f"stationary intervals={len(stationary_indices)}, "
            f"rotation-time adjustment iterations={iteration}; "
            f"final ratios(v/a/j)={final_ratios[0]:.3f}/"
            f"{final_ratios[1]:.3f}/{final_ratios[2]:.3f}; "
            f"duration={times[-1]:.3f}s. Translational segment times were "
            "not dilated."
        )
        target_positions = np.asarray(
            [[p.position.x, p.position.y, p.position.z] for p in dense]
        )
        target_rotations = [
            self._quaternion_matrix(self._pose_quaternion(p))
            @ self._axis_rotation((0.0, 0.0, 1.0), float(roll_dense[index]))
            for index, p in enumerate(dense)
        ]
        cartesian_errors = []
        for i in range(count):
            position, rotation, _ = self._fk_and_jacobian(q_dense[i])
            target_rotation = target_rotations[i]
            target = np.eye(4)
            target[:3, 0] = target_positions[i]
            target[:3, 1:4] = target_rotation
            error = self._pose_residual(position, rotation, target)
            cartesian_errors.append(
                (float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:])))
            )
        max_position_error = max(item[0] for item in cartesian_errors)
        max_orientation_error = max(item[1] for item in cartesian_errors)
        if max_position_error > 0.002 or max_orientation_error > math.radians(1.0):
            raise SprayPaintPlanningError(
                "Fast sequential IK failed Cartesian FK verification: "
                f"max position error={max_position_error*1000.0:.2f} mm, "
                f"max orientation error={math.degrees(max_orientation_error):.3f} deg."
            )

        # Collision validity is a hard acceptance condition; no unchecked solution
        # is ever passed to the existing execution pipeline.
        q_maps = [
            {name: float(q_dense[i, j]) for j, name in enumerate(JOINT_NAMES)}
            for i in range(count)
        ]
        for i, q_map in enumerate(q_maps):
            if not self._state_is_valid(
                q_map, template, context=f"state sample {i+1}/{count}"
            ):
                raise SprayPaintPlanningError(
                    f"Fast IK path collides at dense sample {i+1}/{count}; "
                    "no motion will be executed."
                )
            if i and not self._collision_free_edge(
                q_maps[i-1], q_map, template, edge_index=i, edge_count=count-1
            ):
                raise SprayPaintPlanningError(
                    f"Fast IK path edge {i}/{count-1} is in collision; no motion will be executed."
                )

        trajectory = RobotTrajectory()
        jt = trajectory.joint_trajectory
        jt.joint_names = list(JOINT_NAMES)
        jt.header.stamp = self.get_clock().now().to_msg()
        for i in range(count):
            point = JointTrajectoryPoint()
            point.positions = [float(value) for value in q_dense[i]]
            seconds = float(times[i])
            whole = int(math.floor(seconds))
            point.time_from_start = Duration(
                sec=whole, nanosec=int((seconds - whole) * 1_000_000_000)
            )
            jt.points.append(point)

        self._validate_fixed_speed_group(group_id, trajectory, dense, distances)
        self.get_logger().info(
            f"Fast sequential IK passed: samples={count}, "
            f"max TCP FK error={max_position_error*1000.0:.2f} mm/"
            f"{math.degrees(max_orientation_error):.3f} deg, "
            f"roll range=[{math.degrees(float(np.min(roll_dense))):.2f},"
            f"{math.degrees(float(np.max(roll_dense))):.2f}] deg, "
            f"duration={times[-1]:.3f} s."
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
        self._check_planning_deadline(f"group {group_id} planning start")
        label = f"Spray functional-redundancy group {group_id}"
        self._emit_status(
            "SPRAY_IK_GROUP_START",
            f"{label}: searching complete dense TCP paths with multi-start nullspace IK.",
        )
        try:
            trajectory, dense = self._compute_group_joint_path(
                group_id, waypoints, start_state
            )
            self._check_planning_deadline("final trajectory verification")
            selected_speed = float(self.tcp_speed)
            self._group_planned_speeds[str(group_id)] = selected_speed
            endpoint_state = self.trajectory_end_state(trajectory, label)
            if endpoint_state is None:
                raise SprayPaintPlanningError("Could not construct the planned endpoint state.")
            self._emit_status(
                "SPRAY_IK_GROUP_COMPLETED",
                f"{label}: IK, collision, FK and fixed-speed checks passed.",
                extra=(
                    f'{{"dense_waypoints":{len(dense)},'
                    f'"solver":"MULTISTART_WHOLE_PATH_IK",'
                    f'"tcp_speed_m_s":{self.tcp_speed:.6f}}}'
                ),
            )
            return [{
                "trajectory": trajectory,
                "label": label,
                "waypoints": waypoints,
                "timeline_start_wp": global_start_wp,
                "planned_tcp_speed": selected_speed,
            }], endpoint_state
        except Exception as error:
            self._emit_status("SPRAY_IK_GROUP_FAILED", f"{label}: {error}")
            self.get_logger().error(f"{label}: {error}")
            return None
        finally:
            pass

    @staticmethod
    def _scale_trajectory_time(trajectory, factor):
        """Scale every point timestamp without changing the geometric joint path."""
        if not math.isfinite(factor) or factor < 1.0:
            raise SprayPaintPlanningError(
                f"Invalid trajectory time scale factor: {factor!r}."
            )
        for point in trajectory.joint_trajectory.points:
            seconds = (
                float(point.time_from_start.sec)
                + float(point.time_from_start.nanosec) * 1.0e-9
            ) * factor
            whole = int(math.floor(seconds))
            point.time_from_start = Duration(
                sec=whole,
                nanosec=int(round((seconds - whole) * 1_000_000_000)),
            )
            if point.time_from_start.nanosec >= 1_000_000_000:
                point.time_from_start = Duration(
                    sec=whole + 1, nanosec=0
                )
        return trajectory

    def _combine_planned_trajectories(self, plan_queue, label):
        """Unify all painting groups to the slowest feasible group speed, then merge."""
        group_segments = [
            item for item in plan_queue
            if item.get("kind") == "group_segment"
            and item.get("planned_tcp_speed") is not None
        ]
        if not group_segments:
            raise SprayPaintPlanningError(
                f"{label}: no group speed metadata is available."
            )
        common_speed = min(
            float(item["planned_tcp_speed"]) for item in group_segments
        )
        if not math.isfinite(common_speed) or common_speed <= 0.0:
            raise SprayPaintPlanningError(
                f"{label}: invalid common feasible TCP speed {common_speed!r}."
            )

        for item in group_segments:
            group_speed = float(item["planned_tcp_speed"])
            factor = group_speed / common_speed
            if factor > 1.0 + 1.0e-9:
                self._scale_trajectory_time(item["trajectory"], factor)
            item["planned_tcp_speed"] = common_speed

        self.tcp_speed = common_speed
        deficit = self._requested_tcp_speed - common_speed
        painting_duration = sum(
            (
                float(item["trajectory"].joint_trajectory.points[-1].time_from_start.sec)
                + float(item["trajectory"].joint_trajectory.points[-1].time_from_start.nanosec)
                * 1.0e-9
            )
            for item in group_segments
        )
        self.get_logger().info(
            f"{label}: common painting TCP speed={common_speed:.4f} m/s; "
            f"requested={self._requested_tcp_speed:.4f} m/s; "
            f"deficit={deficit:.4f} m/s "
            f"({100.0*deficit/self._requested_tcp_speed:.1f}%). "
            f"All {len(group_segments)} painting group(s) use the same speed; "
            f"painting duration={painting_duration:.3f} s."
        )
        return self._combine_planned_trajectories_impl(plan_queue, label)

    def _retime_trajectory_for_tcp_speed(self, trajectory, label):
        """Validate globally and, if needed, uniformly slow the complete path."""
        original_speed = float(self.tcp_speed)
        for attempt in range(4):
            try:
                validated = self._retime_trajectory_for_tcp_speed_impl(
                    trajectory, label
                )
                self.get_logger().info(
                    f"{label}: FINAL TCP SPEED={self.tcp_speed:.4f} m/s "
                    f"(requested={self._requested_tcp_speed:.4f} m/s, "
                    f"deficit={self._requested_tcp_speed-self.tcp_speed:.4f} m/s, "
                    f"{100.0*(self._requested_tcp_speed-self.tcp_speed)/self._requested_tcp_speed:.1f}%)."
                )
                return validated
            except SprayPaintPlanningError as error:
                match = re.search(
                    r"Approximate maximum uniform TCP speed for this joint path: "
                    r"([0-9]+(?:\.[0-9]+)?) m/s",
                    str(error),
                )
                if match is None:
                    match = re.search(
                        r"Approximate maximum uniform TCP speed: "
                        r"([0-9]+(?:\.[0-9]+)?) m/s",
                        str(error),
                    )
                if match is None:
                    raise
                feasible_speed = float(match.group(1))
                if (
                    not math.isfinite(feasible_speed)
                    or feasible_speed <= 0.0
                    or feasible_speed >= self.tcp_speed - 1.0e-6
                    or attempt >= 3
                ):
                    raise
                factor = self.tcp_speed / feasible_speed
                self._scale_trajectory_time(trajectory, factor)
                self.tcp_speed = feasible_speed
                self.get_logger().warning(
                    f"{label}: global joint dynamics require a lower uniform "
                    f"TCP speed; scaling the complete merged trajectory by "
                    f"{factor:.4f}, {original_speed:.4f} -> "
                    f"{feasible_speed:.4f} m/s (attempt {attempt+1})."
                )
        raise SprayPaintPlanningError(
            f"{label}: global dynamic validation did not converge."
        )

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
        """Validate the merged trajectory against all joint dynamic limits."""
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
        description="OpenArmX spray-paint multi-start whole-path IK planner."
    )
    parser.add_argument("--csv", dest="csv_file", default=None)
    parser.add_argument("--executed-csv", default=None)
    parser.add_argument("--ready-file", default=None)
    parser.add_argument("--trigger-file", default=None)
    parser.add_argument("--velocity-scale", type=float, default=0.20)
    parser.add_argument("--tcp-speed", type=float, default=0.50)
    parser.add_argument("--acceleration-scale", type=float, default=0.40)
    parser.add_argument("--beam-width", type=int, default=8, help="Number of complete-path nullspace-bias candidates to evaluate (1-8).")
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
    if DEFAULT_ROLL_STEP_DEG <= 0.0:
        parser.error("DEFAULT_ROLL_STEP_DEG must be positive.")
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
