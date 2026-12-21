#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
import traceback
from collections import OrderedDict

import rclpy
import tf2_ros

from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
    RobotTrajectory,
)
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String


class OpenArmXCSVTcpJsonPath(Node):
    """MoveGroup approach/transitions plus deferred CSV/JSON waypoint planning."""

    def __init__(
        self, csv_file=None, velocity_scale=0.20, acceleration_scale=0.40,
        tcp_speed=0.25,
        verify_position_tolerance_mm=10.0,
        verify_orientation_tolerance_degrees=3.0,
        executed_csv_file=None,
        ready_file=None,
        trigger_file=None,
        collision_checking=True,
        require_complete_preflight=False,
    ):
        super().__init__('openarmx_csv_json_group_painting')

        self.base_frame = 'openarmx_body_link0'
        self.tcp_link = 'openarmx_left_hand_tcp'
        self.group_name = 'left_arm'
        self.expected_joint_names = [
            'openarmx_left_joint1',
            'openarmx_left_joint2',
            'openarmx_left_joint3',
            'openarmx_left_joint4',
            'openarmx_left_joint5',
            'openarmx_left_joint6',
            'openarmx_left_joint7',
        ]

        default_csv = os.path.expanduser(
            '~/openarmx_ws/openarmx-control/scripts/84.csv'
        )
        self.csv_file = os.path.expanduser(csv_file or default_csv)
        self.ready_file = os.path.expanduser(ready_file) if ready_file else None
        self.trigger_file = os.path.expanduser(trigger_file) if trigger_file else None
        self.executed_csv_file = executed_csv_file
        self.require_complete_preflight = bool(require_complete_preflight)
        if not collision_checking:
            raise ValueError(
                'This controller always uses collision-checked MoveGroup planning.'
            )

        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        self.tcp_speed = float(tcp_speed)
        if not 0.0 < self.velocity_scale <= 1.0:
            raise ValueError('velocity_scale must be in (0, 1].')
        if not 0.0 < self.acceleration_scale <= 1.0:
            raise ValueError('acceleration_scale must be in (0, 1].')
        if not math.isfinite(self.tcp_speed) or self.tcp_speed <= 0.0:
            raise ValueError('tcp_speed must be finite and positive.')

        self.approach_position_tolerance = 0.005
        self.approach_orientation_tolerance = 0.02
        self.verify_position_tolerance = float(verify_position_tolerance_mm) / 1000.0
        self.verify_orientation_tolerance = math.radians(
            float(verify_orientation_tolerance_degrees)
        )
        self.tf_timeout = 10.0
        self.stable_samples_required = 4
        self.stable_position_tolerance = 0.0005
        self.stable_orientation_tolerance = math.radians(0.5)
        self.max_csv_jump = 0.50

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self._joint_state = None
        self._joint_state_received_at = None
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_callback,
            qos_profile_sensor_data
        )

        self.move_group_client = ActionClient(self, MoveGroup, '/move_action')
        self.execute_client = ActionClient(
            self, ExecuteTrajectory, '/execute_trajectory'
        )

        monitor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.monitor_pub = self.create_publisher(
            RobotTrajectory, '/monitored_trajectory', monitor_qos
        )
        self.status_pub = self.create_publisher(
            String, '/monitor_status', monitor_qos
        )

        self.csv_fieldnames = None
        self._current_group_id = ''
        self._current_group_waypoints = []
        self._current_group_start_wp = 0
        self._planned_approach_trajectory = None
        self._planned_remaining_trajectory = None
        self._planned_group_waypoints = OrderedDict()
        self._planned_transitions = []

        self.get_logger().info(
            f'Initialized MoveGroup-only controller. TCP link: {self.tcp_link}'
        )

    def _joint_state_callback(self, message):
        self._joint_state = message
        self._joint_state_received_at = time.monotonic()

    def build_measured_start_state(self):
        message = self._joint_state
        received_at = self._joint_state_received_at
        if message is None or received_at is None:
            return None
        if time.monotonic() - received_at > 0.5:
            return None

        positions = dict(zip(message.name, message.position))
        if any(name not in positions for name in self.expected_joint_names):
            return None
        values = [float(positions[name]) for name in self.expected_joint_names]
        if not all(math.isfinite(value) for value in values):
            return None

        state = RobotState()
        state.joint_state.name = list(self.expected_joint_names)
        state.joint_state.position = values
        state.is_diff = True
        return state

    def get_current_tcp_pose(self):
        deadline = time.monotonic() + self.tf_timeout
        previous_pose = None
        stable_count = 0
        while rclpy.ok() and time.monotonic() < deadline:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.base_frame, self.tcp_link, Time()
                )
                current_pose = self.transform_to_pose(transform)
                if previous_pose is not None:
                    dx = current_pose.position.x - previous_pose.position.x
                    dy = current_pose.position.y - previous_pose.position.y
                    dz = current_pose.position.z - previous_pose.position.z
                    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                    angle = self.quaternion_difference(
                        current_pose.orientation, previous_pose.orientation
                    )
                    if (
                        distance <= self.stable_position_tolerance
                        and angle <= self.stable_orientation_tolerance
                    ):
                        stable_count += 1
                    else:
                        stable_count = 0
                previous_pose = current_pose
                if stable_count >= self.stable_samples_required:
                    return current_pose
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ):
                pass
            rclpy.spin_once(self, timeout_sec=0.05)
        return None

    @staticmethod
    def transform_to_pose(transform):
        pose = Pose()
        pose.position.x = transform.transform.translation.x
        pose.position.y = transform.transform.translation.y
        pose.position.z = transform.transform.translation.z
        pose.orientation.x = transform.transform.rotation.x
        pose.orientation.y = transform.transform.rotation.y
        pose.orientation.z = transform.transform.rotation.z
        pose.orientation.w = transform.transform.rotation.w
        return pose

    def _emit_status(self, event, message='', extra=''):
        payload = {
            'event': event,
            'message': message,
            'extra': extra,
            'stamp': self.get_clock().now().nanoseconds * 1e-9,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)
        self.get_logger().info(f'[MONITOR] {event}: {message}')

    # ------------------------------------------------------------------
    # Quaternion / pose utilities
    # ------------------------------------------------------------------
    @staticmethod

    def normalize_quaternion(q):
        norm = math.sqrt(sum(v * v for v in q))
        if norm < 1e-12:
            raise ValueError('Invalid quaternion: norm is zero.')
        return tuple(v / norm for v in q)

    @staticmethod

    def quaternion_difference(q1, q2):
        dot = q1.x * q2.x + q1.y * q2.y + q1.z * q2.z + q1.w * q2.w
        dot = max(-1.0, min(1.0, abs(dot)))
        return 2.0 * math.acos(dot)

    @staticmethod

    @staticmethod
    def tcp_poses_match(first, second, position_tolerance=0.0005,
                        orientation_tolerance=math.radians(0.5)):
        dx = first.position.x - second.position.x
        dy = first.position.y - second.position.y
        dz = first.position.z - second.position.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        dot = (
            first.orientation.x * second.orientation.x
            + first.orientation.y * second.orientation.y
            + first.orientation.z * second.orientation.z
            + first.orientation.w * second.orientation.w
        )
        angle = 2.0 * math.acos(max(-1.0, min(1.0, abs(dot))))
        return distance <= position_tolerance and angle <= orientation_tolerance

    def get_csv_value(row, key):
        value = row.get(key)
        if value is None or value.strip() == '':
            raise ValueError(f'Missing or empty CSV value: {key}')
        return value.strip()

    @staticmethod

    def parse_finite_float(value, column_name, row_number):
        try:
            result = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f'Invalid number at CSV row {row_number}, '
                f'column {column_name}: {value}'
            )
        if not math.isfinite(result):
            raise ValueError(
                f'Non-finite number at CSV row {row_number}, '
                f'column {column_name}: {value}'
            )
        return result

    def load_csv_groups(self, filename):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f'CSV file not found: {filename}')

        required_columns = [
            't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'group_id'
        ]
        groups = OrderedDict()
        metadata = []

        with open(filename, 'r', newline='', encoding='utf-8-sig') as csvfile:
            reader = csv.DictReader(csvfile)
            if reader.fieldnames is None:
                raise ValueError('CSV file has no header.')

            missing = [c for c in required_columns if c not in reader.fieldnames]
            if missing:
                raise ValueError('Missing CSV columns: ' + ', '.join(missing))

            self.csv_fieldnames = list(reader.fieldnames)

            for row_number, row in enumerate(reader, start=2):
                group_id = self.get_csv_value(row, 'group_id')
                groups.setdefault(group_id, [])

                values = {
                    key: self.parse_finite_float(
                        self.get_csv_value(row, key), key, row_number
                    )
                    for key in ('t', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
                }

                q = self.normalize_quaternion((
                    values['qx'], values['qy'], values['qz'], values['qw']
                ))

                pose = Pose()
                pose.position.x = values['x']
                pose.position.y = values['y']
                pose.position.z = values['z']
                pose.orientation.x = q[0]
                pose.orientation.y = q[1]
                pose.orientation.z = q[2]
                pose.orientation.w = q[3]

                groups[group_id].append(pose)
                metadata.append({
                    'row': row_number,
                    't': values['t'],
                    'group_id': group_id,
                })

        if not groups:
            raise ValueError('CSV contains no waypoints.')

        for group_id, waypoints in groups.items():
            if len(waypoints) < 2:
                raise ValueError(
                    f'Group {group_id} has only {len(waypoints)} waypoint(s); '
                    'each group needs at least 2.'
                )

            for i in range(1, len(waypoints)):
                p1 = waypoints[i - 1].position
                p2 = waypoints[i].position
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dz = p2.z - p1.z
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)

                if distance > self.max_csv_jump:
                    raise ValueError(
                        f'Large waypoint jump inside group {group_id}: '
                        f'waypoint {i - 1} -> {i}, distance={distance:.4f} m'
                    )

        return groups, metadata

    def print_csv_summary(self, groups):
        total = sum(len(points) for points in groups.values())
        self.get_logger().info('==========================================')
        self.get_logger().info(f'CSV file: {self.csv_file}')
        self.get_logger().info(f'Target link: {self.tcp_link}')
        self.get_logger().info(f'Total groups: {len(groups)}')
        self.get_logger().info(f'Total waypoints: {total}')

        for group_id, points in groups.items():
            first = points[0].position
            last = points[-1].position
            self.get_logger().info(
                f'Group {group_id}: {len(points)} waypoints; '
                f'start=({first.x:.4f}, {first.y:.4f}, {first.z:.4f}), '
                f'end=({last.x:.4f}, {last.y:.4f}, {last.z:.4f})'
            )
        self.get_logger().info('==========================================')

    # ------------------------------------------------------------------
    # Trajectory validation
    # ------------------------------------------------------------------

    def load_json_joint_groups(self, filename=None):
        json_path = (filename or self.csv_file) + '.joints.json'
        if not os.path.isfile(json_path):
            raise FileNotFoundError(f'Joint trajectory JSON not found: {json_path}')
        with open(json_path, 'r', encoding='utf-8') as stream:
            payload = json.load(stream)
        if isinstance(payload, dict):
            payload = payload.get('groups', payload.get('trajectories', payload))
            if isinstance(payload, dict):
                payload = [
                    dict(value, group_id=value.get('group_id', key))
                    for key, value in payload.items()
                ]
        if not isinstance(payload, list) or not payload:
            raise ValueError('Joint JSON must contain a non-empty group list.')
        groups = OrderedDict()
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise ValueError(f'JSON group {index + 1} must be an object.')
            group_id = str(item.get('group_id', '')).strip()
            if not group_id:
                raise ValueError(f'JSON group {index + 1} has no group_id.')
            velocity = float(item.get('velocity'))
            if not math.isfinite(velocity) or velocity <= 0.0:
                raise ValueError(f'JSON group {group_id}: velocity must be finite and positive.')
            rows = item.get('joints')
            if not isinstance(rows, list) or not rows:
                raise ValueError(f'JSON group {group_id}: joints must be a non-empty array.')
            joint_rows = []
            for row_index, row in enumerate(rows):
                if not isinstance(row, list) or len(row) != len(self.expected_joint_names):
                    raise ValueError(
                        f'JSON group {group_id}, joints[{row_index}] must contain exactly 7 values.'
                    )
                values = [float(value) for value in row]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(f'JSON group {group_id}, joints[{row_index}] contains non-finite values.')
                joint_rows.append(values)
            if group_id in groups:
                raise ValueError(f'Duplicate JSON group_id: {group_id}')
            groups[group_id] = {'velocity': velocity, 'joints': joint_rows}
        return groups, json_path

    @staticmethod

    def validate_trajectory(self, trajectory, label):
        jt = trajectory.joint_trajectory
        if not jt.points:
            self.get_logger().error(f'{label}: trajectory has no points.')
            return False

        joint_names = list(jt.joint_names)
        if joint_names != self.expected_joint_names:
            self.get_logger().error(
                f'{label}: unexpected joint names: {joint_names}'
            )
            return False

        previous_time = -1.0
        for index, point in enumerate(jt.points):
            if len(point.positions) != len(joint_names):
                self.get_logger().error(
                    f'{label}: invalid positions length at point {index}.'
                )
                return False
            if point.velocities and len(point.velocities) != len(joint_names):
                self.get_logger().error(
                    f'{label}: invalid velocities length at point {index}.'
                )
                return False

            current_time = (
                point.time_from_start.sec
                + point.time_from_start.nanosec * 1e-9
            )
            if current_time <= previous_time:
                self.get_logger().error(
                    f'{label}: non-increasing trajectory time at point {index}.'
                )
                return False
            previous_time = current_time

        self.get_logger().info(
            f'{label}: trajectory validation passed '
            f'({len(jt.points)} points).'
        )
        return True

    # ------------------------------------------------------------------
    # MoveGroup pose-goal planning
    # ------------------------------------------------------------------

    def _moveit_error_name(code):
        names = {
            1: 'SUCCESS', -1: 'PLANNING_FAILED',
            -2: 'INVALID_MOTION_PLAN',
            -3: 'MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE',
            -4: 'CONTROL_FAILED', -5: 'UNABLE_TO_ACQUIRE_SENSOR_DATA',
            -6: 'TIMED_OUT', -7: 'PREEMPTED',
            -10: 'START_STATE_IN_COLLISION',
            -11: 'START_STATE_VIOLATES_PATH_CONSTRAINTS',
            -12: 'GOAL_IN_COLLISION',
            -13: 'GOAL_VIOLATES_PATH_CONSTRAINTS',
            -14: 'GOAL_CONSTRAINTS_VIOLATED',
            -15: 'INVALID_GROUP_NAME', -16: 'INVALID_GOAL_CONSTRAINTS',
            -17: 'INVALID_ROBOT_STATE', -18: 'INVALID_LINK_NAME',
            -19: 'INVALID_OBJECT_NAME', -21: 'FRAME_TRANSFORM_FAILURE',
            -22: 'COLLISION_CHECKING_UNAVAILABLE',
            -23: 'ROBOT_STATE_STALE', -24: 'SENSOR_INFO_STALE',
            -31: 'NO_IK_SOLUTION', 99999: 'FAILURE_GENERIC',
        }
        return names.get(int(code), 'UNKNOWN_MOVEIT_ERROR')

    def compute_pose_goal_plan(
        self, target_pose, label, start_state=None, max_duration=None
    ):
        """Try several MoveGroup/OMPL configurations; never use Cartesian planning."""
        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            self._emit_status('PLAN_FAIL', f'{label}: /move_action server unavailable.')
            return None

        planning_profiles = [
            ('RRTConnectkConfigDefault', 5, 5.0, 1.00, 1.00),
            ('RRTConnectkConfigDefault', 15, 10.0, 0.80, 0.80),
            ('RRTkConfigDefault', 10, 12.0, 0.80, 0.80),
            ('PRMkConfigDefault', 12, 15.0, 0.70, 0.70),
            ('', 20, 20.0, 0.60, 0.60),
        ]
        if start_state is None:
            start_state = self.build_measured_start_state()
            if start_state is None:
                self._emit_status(
                    'PLAN_FAIL',
                    f'{label}: fresh seven-joint start state is unavailable.'
                )
                return None

        last_reason = 'no_plan_returned'
        for attempt, (planner_id, attempts, allowed_time, velocity_factor,
                      acceleration_factor) in enumerate(planning_profiles, 1):
            goal = MoveGroup.Goal()
            request = goal.request
            request.group_name = self.group_name
            request.planner_id = planner_id
            request.num_planning_attempts = attempts
            request.allowed_planning_time = allowed_time
            request.max_velocity_scaling_factor = max(
                0.01, min(1.0, self.velocity_scale * velocity_factor)
            )
            request.max_acceleration_scaling_factor = max(
                0.01, min(1.0, self.acceleration_scale * acceleration_factor)
            )
            request.start_state = copy.deepcopy(start_state)

            constraints = Constraints()
            position = PositionConstraint()
            position.header.frame_id = self.base_frame
            position.link_name = self.tcp_link
            position.weight = 1.0
            sphere = SolidPrimitive()
            sphere.type = SolidPrimitive.SPHERE
            sphere.dimensions = [self.approach_position_tolerance]
            sphere_pose = Pose()
            sphere_pose.position.x = target_pose.position.x
            sphere_pose.position.y = target_pose.position.y
            sphere_pose.position.z = target_pose.position.z
            sphere_pose.orientation.w = 1.0
            volume = BoundingVolume()
            volume.primitives.append(sphere)
            volume.primitive_poses.append(sphere_pose)
            position.constraint_region = volume
            constraints.position_constraints.append(position)

            orientation = OrientationConstraint()
            orientation.header.frame_id = self.base_frame
            orientation.link_name = self.tcp_link
            orientation.orientation = target_pose.orientation
            orientation.absolute_x_axis_tolerance = self.approach_orientation_tolerance
            orientation.absolute_y_axis_tolerance = self.approach_orientation_tolerance
            orientation.absolute_z_axis_tolerance = self.approach_orientation_tolerance
            orientation.weight = 1.0
            constraints.orientation_constraints.append(orientation)
            request.goal_constraints.append(constraints)

            goal.planning_options.plan_only = True
            goal.planning_options.look_around = False
            goal.planning_options.replan = False

            planner_label = planner_id or 'pipeline default'
            self.get_logger().info(
                f'{label}: MoveGroup profile {attempt}/{len(planning_profiles)}; '
                f'planner={planner_label}, attempts={attempts}, '
                f'time={allowed_time:.1f}s, '
                f'velocity_scale={request.max_velocity_scaling_factor:.3f}, '
                f'acceleration_scale={request.max_acceleration_scaling_factor:.3f}.'
            )
            send_future = self.move_group_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=35.0)
            if not send_future.done():
                last_reason = 'goal_submission_timeout'
                self.get_logger().warning(
                    f'{label}: profile {attempt} submission timed out.'
                )
                continue

            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                last_reason = 'goal_rejected'
                self.get_logger().warning(
                    f'{label}: profile {attempt} was rejected.'
                )
                continue

            result_future = goal_handle.get_result_async()
            timeout = max(allowed_time + 10.0, 15.0)
            rclpy.spin_until_future_complete(
                self, result_future, timeout_sec=timeout
            )
            if not result_future.done():
                last_reason = 'planning_result_timeout'
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(
                    self, cancel_future, timeout_sec=3.0
                )
                self.get_logger().warning(
                    f'{label}: profile {attempt} exceeded {timeout:.1f}s.'
                )
                continue

            wrapped_result = result_future.result()
            result = wrapped_result.result
            error_code = int(result.error_code.val)
            if error_code != 1:
                last_reason = self._moveit_error_name(error_code)
                self.get_logger().warning(
                    f'{label}: profile {attempt} failed: {last_reason} ({error_code}).'
                )
                continue

            trajectory = result.planned_trajectory
            if not self.validate_trajectory(trajectory, label):
                last_reason = 'trajectory_validation_failed'
                continue

            duration = self._trajectory_duration(trajectory)
            if max_duration is not None and duration > max_duration + 1e-6:
                last_reason = (
                    f'planned_duration_{duration:.4f}s_exceeds_'
                    f'allowed_{max_duration:.4f}s'
                )
                self.get_logger().warning(
                    f'{label}: profile {attempt} duration {duration:.4f}s '
                    f'exceeds CSV interval {max_duration:.4f}s.'
                )
                continue

            if max_duration is not None:
                self._stretch_trajectory_to_duration(
                    trajectory, max_duration, label
                )
            self.get_logger().info(
                f'{label}: MoveGroup succeeded using {planner_label}; '
                f'duration={self._trajectory_duration(trajectory):.4f}s.'
            )
            return trajectory

        self._emit_status(
            'PLAN_FAIL',
            f'{label}: all {len(planning_profiles)} MoveGroup profiles failed; '
            f'last_reason={last_reason}.'
        )
        return None

    @staticmethod
    def _trajectory_duration(trajectory):
        point = trajectory.joint_trajectory.points[-1]
        return point.time_from_start.sec + point.time_from_start.nanosec * 1e-9

    @staticmethod
    def _set_point_time(point, seconds):
        point.time_from_start = Duration(seconds=float(seconds)).to_msg()

    def _stretch_trajectory_to_duration(self, trajectory, duration, label):
        source_duration = self._trajectory_duration(trajectory)
        if source_duration <= 0.0 or duration < source_duration:
            raise RuntimeError(
                f'{label}: cannot fit MoveGroup trajectory ({source_duration:.4f}s) '
                f'into the CSV interval ({duration:.4f}s).'
            )
        factor = duration / source_duration
        for point in trajectory.joint_trajectory.points:
            old_time = (
                point.time_from_start.sec
                + point.time_from_start.nanosec * 1e-9
            )
            self._set_point_time(point, old_time * factor)
            if point.velocities:
                point.velocities = [value / factor for value in point.velocities]
            if point.accelerations:
                point.accelerations = [
                    value / (factor * factor) for value in point.accelerations
                ]

    def trajectory_end_state(self, trajectory, label):
        points = trajectory.joint_trajectory.points
        names = list(trajectory.joint_trajectory.joint_names)
        if not points or names != self.expected_joint_names:
            self.get_logger().error(f'{label}: invalid seven-joint trajectory endpoint.')
            return None
        positions = list(points[-1].positions)
        if len(positions) != len(names) or not all(
            math.isfinite(float(value)) for value in positions
        ):
            self.get_logger().error(f'{label}: invalid endpoint joint positions.')
            return None
        state = RobotState()
        state.joint_state.name = names
        state.joint_state.position = [float(value) for value in positions]
        state.is_diff = True
        return state

    def _cancel_execution_goal(self, goal_handle, result_future, label):
        cancel_started = time.monotonic()
        self.get_logger().warning(
            f'{label}: STOP requested; cancelling the active MoveIt trajectory.'
        )
        self._emit_status(
            'STOP_REQUESTED',
            f'{label}: user requested trajectory cancellation.'
        )

        # A MoveIt action cancellation acknowledgement should normally arrive
        # quickly. Keep the wait bounded, retry once if the server is slow,
        # and allow the controller time to report the stopped result.
        cancel_accepted = False
        for attempt, timeout_sec in enumerate((3.0, 2.0), start=1):
            cancel_future = goal_handle.cancel_goal_async()
            try:
                rclpy.spin_until_future_complete(
                    self, cancel_future, timeout_sec=timeout_sec
                )
            except KeyboardInterrupt:
                self.get_logger().warning(
                    f'{label}: additional interrupt while awaiting cancel acknowledgement.'
                )

            if cancel_future.done():
                try:
                    cancel_response = cancel_future.result()
                except Exception as error:
                    cancel_response = None
                    self.get_logger().error(
                        f'{label}: failed to read cancel response: {error}'
                    )
                cancel_accepted = bool(
                    cancel_response is not None
                    and getattr(cancel_response, 'goals_canceling', [])
                )
                if cancel_accepted:
                    self.get_logger().info(
                        f'{label}: MoveIt accepted trajectory cancellation '
                        f'(attempt {attempt}).'
                    )
                    break
                if result_future.done():
                    self.get_logger().info(
                        f'{label}: trajectory reached a terminal state before '
                        'the cancellation acknowledgement.'
                    )
                    break
                self.get_logger().warning(
                    f'{label}: MoveIt did not confirm cancellation '
                    f'(attempt {attempt});'
                )
            else:
                self.get_logger().warning(
                    f'{label}: cancellation acknowledgement timed out '
                    f'after {timeout_sec:.1f}s (attempt {attempt}).'
                )

        try:
            rclpy.spin_until_future_complete(
                self, result_future, timeout_sec=5.0
            )
        except KeyboardInterrupt:
            self.get_logger().warning(
                f'{label}: additional interrupt while waiting for the stopped result.'
            )

        elapsed = time.monotonic() - cancel_started
        if result_future.done():
            self._emit_status(
                'EXEC_CANCELLED',
                f'{label}: MoveIt reported a terminal trajectory state '
                f'after {elapsed:.2f}s.'
            )
            self.get_logger().warning(
                f'{label}: trajectory stop sequence completed in {elapsed:.2f}s '
                f'(cancel accepted={cancel_accepted}).'
            )
        else:
            self._emit_status(
                'EXEC_CANCEL_TIMEOUT',
                f'{label}: MoveIt did not report a terminal result within '
                f'{elapsed:.2f}s; check controller state and use the hardware '
                'emergency stop if motion continues.'
            )
            self.get_logger().error(
                f'{label}: STOP could not be verified after {elapsed:.2f}s. '
                'Do not assume the robot has stopped.'
            )
        return False

    def execute_trajectory(
        self, trajectory, label,
        timeline_waypoints=None, timeline_start_wp=None,
        retime=True,
    ):
        self.get_logger().info(f'Executing trajectory: {label}')

        if not self.execute_client.wait_for_server(timeout_sec=10.0):
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: /execute_trajectory server unavailable.'
            )
            self.get_logger().error('/execute_trajectory server unavailable.')
            return False
        if retime:
            try:
                trajectory = self._retime_trajectory_for_tcp_speed(trajectory, label)
            except Exception as error:
                self._emit_status(
                    'EXEC_FAIL',
                    f'{label}: TCP/joint time parameterization failed: {error}'
                )
                self.get_logger().error(
                    f'{label}: TCP/joint time parameterization failed: {error}'
                )
                return False

        if not self.validate_trajectory(trajectory, label):
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: trajectory validation failed.'
            )
            return False

        start_time = self.get_clock().now()
        self.publish_executed_trajectory(
            trajectory, start_time, label,
            timeline_waypoints=timeline_waypoints,
            timeline_start_wp=timeline_start_wp,
        )

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        send_future = self.execute_client.send_goal_async(goal)
        try:
            rclpy.spin_until_future_complete(
                self, send_future, timeout_sec=30.0
            )
        except KeyboardInterrupt:
            self.get_logger().warning(
                f'{label}: STOP requested while submitting the execution goal.'
            )
            try:
                rclpy.spin_until_future_complete(
                    self, send_future, timeout_sec=5.0
                )
            except KeyboardInterrupt:
                pass
            if send_future.done():
                pending_handle = send_future.result()
                if pending_handle is not None and pending_handle.accepted:
                    return self._cancel_execution_goal(
                        pending_handle,
                        pending_handle.get_result_async(),
                        label,
                    )
            self._emit_status(
                'EXEC_CANCEL_TIMEOUT',
                f'{label}: could not confirm the submitted goal before shutdown.'
            )
            return False

        if not send_future.done():
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: execution goal submission timed out (30s).'
            )
            self.get_logger().error(
                f'{label}: execution goal submission timed out.'
            )
            return False

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: execution goal rejected by controller.'
            )
            self.get_logger().error(f'{label}: execution rejected.')
            return False

        result_future = goal_handle.get_result_async()
        try:
            rclpy.spin_until_future_complete(
                self, result_future, timeout_sec=180.0
            )
        except KeyboardInterrupt:
            return self._cancel_execution_goal(
                goal_handle, result_future, label
            )

        if not result_future.done():
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: execution timed out (180s); '
                f'controller may be unresponsive.'
            )
            self.get_logger().error(f'{label}: execution timed out.')
            return False

        result = result_future.result().result
        if result.error_code.val != 1:
            error_code = int(result.error_code.val)
            error_name = self._moveit_error_name(error_code)
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: execution failed with '
                f'error_code={error_code} ({error_name}).'
            )
            self.get_logger().error(
                f'{label}: execution failed; error={error_code} ({error_name}).'
            )
            return False

        self.get_logger().info(f'{label}: execution completed.')
        return True

    def publish_executed_trajectory(
        self, trajectory, start_time, label,
        timeline_waypoints=None, timeline_start_wp=None,
    ):
        """Publish a trajectory with a timeline for its actual waypoint segment."""
        msg = RobotTrajectory()
        msg.joint_trajectory = trajectory.joint_trajectory
        msg.joint_trajectory.header.stamp = start_time.to_msg()
        self.monitor_pub.publish(msg)

        points = trajectory.joint_trajectory.points
        if not points:
            self._emit_status(
                'TRAJECTORY_PUBLISHED',
                f'{label}: trajectory published (empty).',
                extra='{}'
            )
            return

        durations = [
            p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
            for p in points
        ]
        total_duration = durations[-1]

        monitored_waypoints = (
            self._current_group_waypoints
            if timeline_waypoints is None else timeline_waypoints
        )
        num_wp = len(monitored_waypoints)
        group_start_wp = (
            self._current_group_start_wp
            if timeline_start_wp is None else int(timeline_start_wp)
        )
        waypoint_arrival_times = []
        if num_wp > 1 and len(points) > 1:
            for i in range(num_wp):
                t_idx = int(round(i * (len(points) - 1) / (num_wp - 1)))
                waypoint_arrival_times.append(durations[t_idx])

        timeline = {
            'label': label,
            'start_time': start_time.nanoseconds * 1e-9,
            'total_duration': total_duration,
            'num_points': len(points),
            'num_waypoints': num_wp,
            'group_id': str(self._current_group_id),
            'group_start_wp': group_start_wp,
            'waypoint_arrival_times': waypoint_arrival_times,
        }
        self._emit_status(
            'TRAJECTORY_PUBLISHED',
            f'{label}: {len(points)} points, {total_duration:.3f}s.',
            extra=json.dumps(timeline)
        )

    def plan_trajectories(self):
        """Load all waypoint data and preplan only MoveGroup approach/transitions.

        Group-internal waypoint trajectory generation is intentionally deferred.
        The parsed per-group CSV/JSON data is retained for the later planner.
        """
        csv_groups, metadata = self.load_csv_groups(self.csv_file)
        json_groups, json_path = self.load_json_joint_groups()
        csv_items = list(csv_groups.items())
        if list(csv_groups.keys()) != list(json_groups.keys()):
            raise RuntimeError(
                'CSV and JSON group_id/order mismatch: '
                f'CSV={list(csv_groups.keys())}, JSON={list(json_groups.keys())}.'
            )

        metadata_by_group = OrderedDict()
        for row in metadata:
            metadata_by_group.setdefault(row['group_id'], []).append(row)

        self._planned_group_waypoints = OrderedDict()
        for group_id, waypoints in csv_items:
            joint_data = json_groups[group_id]
            if len(waypoints) != len(joint_data['joints']):
                raise RuntimeError(
                    f'Group {group_id}: CSV has {len(waypoints)} TCP waypoints but '
                    f'JSON has {len(joint_data["joints"])} joint rows.'
                )
            self._planned_group_waypoints[group_id] = {
                'csv_waypoints': waypoints,
                'timestamps': [row['t'] for row in metadata_by_group[group_id]],
                'velocity': joint_data['velocity'],
                'joint_waypoints': joint_data['joints'],
            }

        current_pose = self.get_current_tcp_pose()
        if current_pose is None:
            raise RuntimeError('Could not obtain a stable current TCP pose.')
        current_state = self.build_measured_start_state()
        if current_state is None:
            raise RuntimeError('Fresh measured seven-joint start state is unavailable.')

        first_group_id, first_waypoints = csv_items[0]
        approach = None
        if not self.tcp_poses_match(current_pose, first_waypoints[0]):
            approach = self.compute_pose_goal_plan(
                first_waypoints[0], f'Initial approach to group {first_group_id}',
                start_state=current_state,
            )
            if approach is None:
                raise RuntimeError('Initial approach could not be planned by MoveGroup.')
            current_state = self.trajectory_end_state(
                approach, 'Initial approach'
            )
            if current_state is None:
                raise RuntimeError('Initial approach returned an invalid endpoint.')

        transitions = []
        for index, (group_id, _waypoints) in enumerate(csv_items[:-1]):
            next_group_id, next_waypoints = csv_items[index + 1]
            group_data = json_groups[group_id]
            predicted_end_state = RobotState()
            predicted_end_state.joint_state.name = list(self.expected_joint_names)
            predicted_end_state.joint_state.position = [
                float(value) for value in group_data['joints'][-1]
            ]
            predicted_end_state.is_diff = True

            current_times = metadata_by_group[group_id]
            next_times = metadata_by_group[next_group_id]
            allowed_duration = next_times[0]['t'] - current_times[-1]['t']
            if not math.isfinite(allowed_duration) or allowed_duration <= 0.0:
                raise RuntimeError(
                    f'Group transition {group_id} -> {next_group_id}: '
                    'CSV time interval must be positive.'
                )

            label = f'MoveGroup transition {group_id} -> {next_group_id}'
            transition = self.compute_pose_goal_plan(
                next_waypoints[0], label,
                start_state=predicted_end_state,
                max_duration=allowed_duration,
            )
            if transition is None:
                raise RuntimeError(
                    f'{label}: no MoveGroup profile produced a plan within '
                    f'{allowed_duration:.4f}s.'
                )
            transitions.append({
                'from_group': group_id,
                'to_group': next_group_id,
                'duration_limit': allowed_duration,
                'trajectory': transition,
            })
            current_state = self.trajectory_end_state(transition, label)
            if current_state is None:
                raise RuntimeError(f'{label}: invalid trajectory endpoint.')

        self._planned_approach_trajectory = approach
        self._planned_transitions = transitions
        self._planned_remaining_trajectory = None
        self.get_logger().info(
            f'Loaded {len(csv_items)} groups from CSV and {json_path}. '
            f'Prepared {len(transitions)} MoveGroup transition(s). '
            'Group-internal waypoint trajectory generation is not implemented yet.'
        )
        return {
            'approach': approach,
            'groups': self._planned_group_waypoints,
            'transitions': transitions,
            'remaining_trajectory': None,
        }

    def execute_initial_approach(self, trajectory=None):
        trajectory = (
            trajectory if trajectory is not None
            else self._planned_approach_trajectory
        )
        if trajectory is None:
            self.get_logger().info('Initial approach is already satisfied.')
            return True
        return self.execute_trajectory(
            trajectory, 'Initial approach', retime=False
        )

    def execute_remaining_trajectory(self, trajectory=None):
        trajectory = (
            trajectory if trajectory is not None
            else self._planned_remaining_trajectory
        )
        if trajectory is None:
            self.get_logger().error(
                'Remaining trajectory is unavailable: group-internal waypoint '
                'planning has intentionally been deferred.'
            )
            return False
        return self.execute_trajectory(
            trajectory, 'Remaining CSV/JSON trajectory', retime=False
        )

    def run(self):
        self._emit_status('PROGRAM_START', 'MoveGroup-only CSV/JSON planner started.')
        try:
            self.plan_trajectories()
        except Exception as error:
            self.get_logger().error(f'Planning failed: {error}')
            self._emit_status('JOB_PREFLIGHT_FAILED', str(error))
            return False

        self._emit_status(
            'WAYPOINT_PLANNER_PENDING',
            'CSV/JSON waypoints and MoveGroup transitions are prepared. '
            'Group-internal waypoint trajectory generation is intentionally pending; '
            'no robot motion will be executed by run().',
            extra=json.dumps({
                'approach_planned': self._planned_approach_trajectory is not None,
                'transition_count': len(self._planned_transitions),
                'group_count': len(self._planned_group_waypoints),
                'group_internal_planner_implemented': False,
                'motion_executed': False,
            }),
        )
        return True


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Prepare OpenArmX CSV/JSON waypoints with MoveGroup-only planning.'
    )
    parser.add_argument('--csv', '--csv-file', dest='csv_file', default=None)
    parser.add_argument('--executed-csv', default=None)
    parser.add_argument('--ready-file', default=None)
    parser.add_argument('--trigger-file', default=None)
    parser.add_argument('--velocity-scale', type=float, default=0.20)
    parser.add_argument('--tcp-speed', type=float, default=0.25)
    parser.add_argument('--acceleration-scale', type=float, default=0.40)
    parser.add_argument('--disable-collision-checking', action='store_true')
    parser.add_argument('--require-complete-preflight', action='store_true')
    parser.add_argument('--verify-position-tolerance-mm', type=float, default=10.0)
    parser.add_argument('--verify-orientation-tolerance-deg', type=float, default=3.0)
    options, ros_args = parser.parse_known_args(args)

    if options.disable_collision_checking:
        parser.error('Collision checking cannot be disabled in this controller.')
    if not 0.0 < options.velocity_scale <= 1.0:
        parser.error('--velocity-scale must be in (0, 1].')
    if not 0.0 < options.acceleration_scale <= 1.0:
        parser.error('--acceleration-scale must be in (0, 1].')
    if not math.isfinite(options.tcp_speed) or options.tcp_speed <= 0.0:
        parser.error('--tcp-speed must be finite and positive.')

    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = OpenArmXCSVTcpJsonPath(
            csv_file=options.csv_file,
            velocity_scale=options.velocity_scale,
            acceleration_scale=options.acceleration_scale,
            tcp_speed=options.tcp_speed,
            verify_position_tolerance_mm=options.verify_position_tolerance_mm,
            verify_orientation_tolerance_degrees=options.verify_orientation_tolerance_deg,
            executed_csv_file=options.executed_csv,
            ready_file=options.ready_file,
            trigger_file=options.trigger_file,
            collision_checking=True,
            require_complete_preflight=options.require_complete_preflight,
        )
        return 0 if node.run() else 1
    except KeyboardInterrupt:
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
