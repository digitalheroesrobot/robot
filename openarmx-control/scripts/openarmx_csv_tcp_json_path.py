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
import uuid
from collections import OrderedDict

import yaml
from ament_index_python.packages import get_package_share_directory

import rclpy
import tf2_ros

from geometry_msgs.msg import Point, Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    CollisionObject,
    Constraints,
    OrientationConstraint,
    JointConstraint,
    PlanningScene,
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
from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive
from std_msgs.msg import String


class OpenArmXCSVTcpJsonPath(Node):
    """Separate MoveGroup approach plus one integrated JSON/MoveGroup Remaining trajectory."""

    def __init__(
        self, csv_file=None, velocity_scale=0.20, acceleration_scale=0.40,
        tcp_speed=0.25,
        verify_position_tolerance_mm=10.0,
        verify_orientation_tolerance_degrees=3.0,
        executed_csv_file=None,
        ready_file=None,
        trigger_file=None,
        stop_ack_file=None,
        stop_failed_file=None,
        stop_retry_file=None,
        phase_file=None,
        pause_file=None,
        resume_file=None,
        pause_ack_file=None,
        collision_checking=True,
        require_complete_preflight=False,
        product_collision_mesh=None,
        product_entry_position=None,
        product_entry_rpy=None,
        product_velocity_x=None,
        product_entry_time=None,
        paint_start_time=None,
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
        self.stop_ack_file = os.path.expanduser(stop_ack_file) if stop_ack_file else None
        self.stop_failed_file = os.path.expanduser(stop_failed_file) if stop_failed_file else None
        self.stop_retry_file = os.path.expanduser(stop_retry_file) if stop_retry_file else None
        self.phase_file = os.path.expanduser(phase_file) if phase_file else None
        self.pause_file = os.path.expanduser(pause_file) if pause_file else None
        self.resume_file = os.path.expanduser(resume_file) if resume_file else None
        self.pause_ack_file = os.path.expanduser(pause_ack_file) if pause_ack_file else None
        self.product_collision_mesh = (
            os.path.expanduser(product_collision_mesh) if product_collision_mesh else None
        )
        self.product_entry_position = (
            tuple(float(value) for value in product_entry_position)
            if product_entry_position is not None else None
        )
        self.product_entry_rpy = (
            tuple(float(value) for value in product_entry_rpy)
            if product_entry_rpy is not None else None
        )
        self.product_velocity_x = (
            float(product_velocity_x) if product_velocity_x is not None else None
        )
        self.product_entry_time = (
            float(product_entry_time) if product_entry_time is not None else None
        )
        self.paint_start_time = (
            float(paint_start_time) if paint_start_time is not None else None
        )
        dynamic_values = (
            self.product_collision_mesh, self.product_entry_position,
            self.product_entry_rpy, self.product_velocity_x,
            self.product_entry_time, self.paint_start_time,
        )
        self.product_motion_enabled = all(value is not None for value in dynamic_values)
        if any(value is not None for value in dynamic_values) and not self.product_motion_enabled:
            raise ValueError('Dynamic product collision requires mesh, entry pose, X velocity, entry time, and paint start time.')
        if self.product_motion_enabled:
            if len(self.product_entry_position) != 3 or len(self.product_entry_rpy) != 3:
                raise ValueError('Product entry position and RPY must each contain three values.')
            numeric_values = (
                *self.product_entry_position, *self.product_entry_rpy,
                self.product_velocity_x, self.product_entry_time, self.paint_start_time,
            )
            if not all(math.isfinite(value) for value in numeric_values):
                raise ValueError('Dynamic product motion values must be finite.')
            if self.product_velocity_x <= 0.0 or self.paint_start_time < self.product_entry_time:
                raise ValueError('Dynamic product X velocity must be positive and paint start cannot precede entry.')
            if not os.path.isfile(self.product_collision_mesh):
                raise FileNotFoundError(f'Product collision mesh not found: {self.product_collision_mesh}')
        self._product_collision_mesh_message = None
        self._product_collision_registered = False
        # Legacy GUI constructor arguments remain accepted for call compatibility.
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
        self.apply_scene_client = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.state_validity_client = self.create_client(GetStateValidity, '/check_state_validity')
        self.fk_request_pub = self.create_publisher(
            String, '/openarmx_fk_solver/robot1/request', 10
        )
        self.fk_response_sub = self.create_subscription(
            String, '/openarmx_fk_solver/robot1/response',
            self._fk_response_callback, 10
        )
        self._fk_responses = {}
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
        self.execution_event_pub = self.create_publisher(
            String, '/trajectory_execution_event', monitor_qos
        )

        self.csv_fieldnames = None
        self._current_group_id = ''
        self._current_group_waypoints = []
        self._current_group_start_wp = 0
        self._planned_approach_trajectory = None
        self._planned_remaining_trajectory = None
        self._resume_waypoint_offset = 0
        self._planned_group_waypoints = OrderedDict()
        self._planned_group_trajectories = OrderedDict()
        self._planned_transitions = []
        self._remaining_point_metadata = []
        self.verify_position_tolerance = float(verify_position_tolerance_mm) / 1000.0
        self.verify_orientation_tolerance = math.radians(float(verify_orientation_tolerance_degrees))
        self._joint_velocity_limits = None
        self.joint_acceleration_limits = {
            'openarmx_left_joint1': 100.0,
            'openarmx_left_joint2': 100.0,
            'openarmx_left_joint3': 40.0, 
            'openarmx_left_joint4': 40.0,
            'openarmx_left_joint5': 120.0, 
            'openarmx_left_joint6': 120.0,
            'openarmx_left_joint7': 120.0,
        }
        self.joint_jerk_limits = {
            'openarmx_left_joint1': 200.0, 
            'openarmx_left_joint2': 200.0,
            'openarmx_left_joint3': 80.0, 
            'openarmx_left_joint4': 80.0,
            'openarmx_left_joint5': 240.0, 
            'openarmx_left_joint6': 240.0,
            'openarmx_left_joint7': 240.0,
        }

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
        if len(message.name) != len(message.position):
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

    def wait_for_measured_start_state(self, timeout=5.0):
        """Wait for a newly received, fresh, complete state before initial approach planning."""
        wait_started = time.monotonic()
        deadline = wait_started + float(timeout)

        while rclpy.ok() and time.monotonic() < deadline:
            received_at = self._joint_state_received_at
            if received_at is not None and received_at > wait_started:
                state = self.build_measured_start_state()
                if state is not None:
                    age = max(0.0, time.monotonic() - received_at)
                    values = list(state.joint_state.position)
                    formatted = ', '.join(
                        f'{name}={value:.6f}'
                        for name, value in zip(self.expected_joint_names, values)
                    )
                    self.get_logger().info(
                        f'Initial approach start state: received {age:.3f}s ago; '
                        f'fresh seven-joint feedback: {formatted}.'
                    )
                    return state
            rclpy.spin_once(
                self,
                timeout_sec=min(0.05, max(0.0, deadline - time.monotonic()))
            )

        message = self._joint_state
        received_at = self._joint_state_received_at
        if message is None or received_at is None:
            reason = 'no /joint_states message has been received'
        else:
            age = max(0.0, time.monotonic() - received_at)
            name_set = set(message.name)
            missing = [
                name for name in self.expected_joint_names
                if name not in name_set
            ]
            if len(message.name) != len(message.position):
                reason = (
                    f'/joint_states name/position length mismatch '
                    f'({len(message.name)}/{len(message.position)})'
                )
            elif missing:
                reason = 'missing expected joints: ' + ', '.join(missing)
            else:
                try:
                    values = [
                        float(dict(zip(message.name, message.position))[name])
                        for name in self.expected_joint_names
                    ]
                    invalid = [
                        name for name, value in zip(self.expected_joint_names, values)
                        if not math.isfinite(value)
                    ]
                except (TypeError, ValueError, KeyError):
                    invalid = list(self.expected_joint_names)
                if invalid:
                    reason = 'non-finite or invalid positions: ' + ', '.join(invalid)
                else:
                    reason = f'latest feedback is stale (age={age:.3f}s; limit=0.500s)'

        raise RuntimeError(
            f'Fresh measured seven-joint start state unavailable after {timeout:.1f}s: {reason}.'
        )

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

    @staticmethod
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

    def _fk_response_callback(self, message):
        try:
            response = json.loads(message.data)
            request_id = str(response.get('request_id', ''))
            if request_id:
                self._fk_responses[request_id] = response
        except (TypeError, ValueError):
            self.get_logger().error('KDL FK solver returned invalid JSON.')

    def _get_tcp_fk_batch(self, joint_positions, label):
        if not joint_positions:
            raise RuntimeError(f'{label}: no joint waypoints were supplied.')

        request_id = uuid.uuid4().hex
        request = String()
        request.data = json.dumps({
            'request_id': request_id,
            'joint_positions': joint_positions,
        }, separators=(',', ':'))

        connection_deadline = time.monotonic() + 20.0
        while rclpy.ok() and self.fk_request_pub.get_subscription_count() < 1:
            if time.monotonic() >= connection_deadline:
                raise RuntimeError(
                    f'{label}: persistent Robot 1 KDL FK solver is not ready. '
                    'Check /tmp/operator_station_robot1_fk_solver.log.'
                )
            rclpy.spin_once(self, timeout_sec=0.05)

        batch_started_at = time.monotonic()
        self.fk_request_pub.publish(request)
        response_deadline = batch_started_at + 30.0
        while rclpy.ok() and request_id not in self._fk_responses:
            if time.monotonic() >= response_deadline:
                raise RuntimeError(
                    f'{label}: KDL FK batch timed out for '
                    f'{len(joint_positions)} waypoints.'
                )
            rclpy.spin_once(self, timeout_sec=0.01)

        response = self._fk_responses.pop(request_id, None)
        if response is None:
            raise RuntimeError(f'{label}: KDL FK solver stopped before responding.')
        if response.get('error'):
            raise RuntimeError(
                f'{label}: KDL FK batch failed: {response["error"]}'
            )

        values = response.get('poses')
        if not isinstance(values, list) or len(values) != len(joint_positions):
            actual = len(values) if isinstance(values, list) else 'invalid'
            raise RuntimeError(
                f'{label}: KDL FK returned {actual} poses for '
                f'{len(joint_positions)} waypoints.'
            )

        poses = []
        for index, row in enumerate(values):
            if not isinstance(row, list) or len(row) != 7:
                raise RuntimeError(
                    f'{label}: KDL FK result {index + 1} has an invalid pose.'
                )
            if not all(math.isfinite(float(value)) for value in row):
                raise RuntimeError(
                    f'{label}: KDL FK result {index + 1} is non-finite.'
                )
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, row[:3])
            (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ) = map(float, row[3:])
            poses.append(pose)

        elapsed_ms = (time.monotonic() - batch_started_at) * 1000.0
        self.get_logger().info(
            f'{label}: KDL FK calculated {len(poses)} waypoints in one batch '
            f'in {elapsed_ms:.2f} ms ({elapsed_ms / len(poses):.3f} ms/waypoint).'
        )
        return poses

    def _load_joint_velocity_limits(self):
        if self._joint_velocity_limits is not None:
            return
        try:
            moveit_share = get_package_share_directory('openarmx_bimanual_moveit_config')
            description_share = get_package_share_directory('openarmx_description')
            with open(os.path.join(moveit_share, 'config', 'joint_limits.yaml'), encoding='utf-8') as stream:
                moveit_data = yaml.safe_load(stream) or {}
            with open(os.path.join(description_share, 'config', 'arm', 'v10', 'joint_limits.yaml'), encoding='utf-8') as stream:
                description_data = yaml.safe_load(stream) or {}
        except Exception as error:
            raise RuntimeError(f'Could not load MoveIt/actuator joint velocity limits: {error}')
        moveit_joints = moveit_data.get('joint_limits', {})
        limits = {}
        for index, name in enumerate(self.expected_joint_names, 1):
            actuator = description_data.get('joint' + str(index), {}).get('limit', {})
            configured = moveit_joints.get(name, {})
            if not configured.get('has_velocity_limits', False):
                raise RuntimeError(f'{name}: MoveIt velocity limit is missing.')
            av = float(actuator['velocity'])
            mv = float(configured['max_velocity'])
            if not math.isfinite(av) or not math.isfinite(mv) or av <= 0.0 or mv <= 0.0:
                raise RuntimeError(f'{name}: invalid velocity limit.')
            limits[name] = min(av, mv)
        self._joint_velocity_limits = limits
        self.get_logger().info(
            'Joint velocity limits loaded: ' + '; '.join(
                f'{name}={limits[name]:.5f} rad/s' for name in self.expected_joint_names
            )
        )

    def _pose_matches_csv_endpoint(self, actual, expected, label):
        a, b = actual.position, expected.position
        distance = math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)
        angle = self.quaternion_difference(actual.orientation, expected.orientation)
        if distance > self.verify_position_tolerance or angle > self.verify_orientation_tolerance:
            raise RuntimeError(
                f'{label}: JSON FK and CSV endpoint mismatch: '
                f'{distance*1000.0:.2f} mm (limit {self.verify_position_tolerance*1000.0:.2f}), '
                f'{math.degrees(angle):.2f} deg '
                f'(limit {math.degrees(self.verify_orientation_tolerance):.2f}).'
            )

    def _group_joint_profiles(self, group_id, rows, poses, requested_speed, start_at_rest=True, end_at_rest=True):
        self._load_joint_velocity_limits()
        count = len(rows)
        if count < 2:
            raise RuntimeError(f'Group {group_id}: JSON needs at least two joint rows.')
        base_durations = []
        distances = []
        for i in range(count-1):
            a, b = poses[i].position, poses[i+1].position
            distance = math.sqrt((b.x-a.x)**2 + (b.y-a.y)**2 + (b.z-a.z)**2)
            distances.append(distance)
            base_durations.append(max(distance/requested_speed, 1e-4))
            if distance <= 1e-9 and any(abs(rows[i+1][j]-rows[i][j]) > 1e-6 for j in range(7)):
                self.get_logger().warning(
                    f'Group {group_id}, segment {i+1}: joints move with zero TCP translation; '
                    'positive constant translational TCP speed is impossible on this segment.'
                )
        vmax = {n:self._joint_velocity_limits[n]*self.velocity_scale for n in self.expected_joint_names}
        amax = {n:self.joint_acceleration_limits[n]*self.acceleration_scale for n in self.expected_joint_names}
        scale = 1.0
        # for iteration in range(1,65):
        #     dts = [dt*scale for dt in base_durations]
        #     segv = [[(rows[i+1][j]-rows[i][j])/dts[i] for j in range(7)] for i in range(count-1)]
        #     worst_v = {'ratio':0.0,'joint':'','segment':-1,'value':0.0,'limit':0.0}
        #     for i, values in enumerate(segv):
        #         for j,name in enumerate(self.expected_joint_names):
        #             ratio=abs(values[j])/vmax[name]
        #             if ratio>worst_v['ratio']:
        #                 worst_v={'ratio':ratio,'joint':name,'segment':i+1,'value':abs(values[j]),'limit':vmax[name]}
        #     acc=[]
        #     worst_a={'ratio':0.0,'joint':'','waypoint':-1,'value':0.0,'limit':0.0}
        #     for i in range(count):
        #         if i==0:
        #             start_v=[0.0]*7 if start_at_rest else segv[0]
        #             vals=[2.0*(segv[0][j]-start_v[j])/dts[0] for j in range(7)]
        #         elif i==count-1:
        #             end_v=[0.0]*7 if end_at_rest else segv[-1]
        #             vals=[2.0*(end_v[j]-segv[-1][j])/dts[-1] for j in range(7)]
        #         else:
        #             vals=[2.0*(segv[i][j]-segv[i-1][j])/(dts[i]+dts[i-1]) for j in range(7)]
        #         acc.append(vals)
        #         for j,name in enumerate(self.expected_joint_names):
        #             ratio=abs(vals[j])/amax[name]
        #             if ratio>worst_a['ratio']:
        #                 worst_a={'ratio':ratio,'joint':name,'waypoint':i+1,'value':abs(vals[j]),'limit':amax[name]}
        #     factor=max(1.0,worst_v['ratio'],math.sqrt(worst_a['ratio']))
        #     if factor<=1.0+1e-7:
        #         break
        #     next_scale=scale*factor*1.01
        #     self.get_logger().warning(
        #         f'GROUP_LIMIT_SCALE group={group_id}: '
        #         f'velocity limit joint={worst_v["joint"]}, segment={worst_v["segment"]}, '
        #         f'required/current={worst_v["value"]:.5f}/{worst_v["limit"]:.5f} rad/s; '
        #         f'acceleration limit joint={worst_a["joint"]}, waypoint={worst_a["waypoint"]}, '
        #         f'required/current={worst_a["value"]:.5f}/{worst_a["limit"]:.5f} rad/s^2; '
        #         f'TCP speed {requested_speed/scale:.5f} -> {requested_speed/next_scale:.5f} m/s.'
        #     )
        #     scale=next_scale
        # else:
        #     raise RuntimeError(f'Group {group_id}: limits not satisfied after 64 uniform speed reductions.')

        dts=[dt*scale for dt in base_durations]
        segv=[[(rows[i+1][j]-rows[i][j])/dts[i] for j in range(7)] for i in range(count-1)]
        acc=[]
        for i in range(count):
            if i==0:
                start_v=[0.0]*7 if start_at_rest else segv[0]
                vals=[2.0*(segv[0][j]-start_v[j])/dts[0] for j in range(7)]
            elif i==count-1:
                end_v=[0.0]*7 if end_at_rest else segv[-1]
                vals=[2.0*(end_v[j]-segv[-1][j])/dts[-1] for j in range(7)]
            else: vals=[2.0*(segv[i][j]-segv[i-1][j])/(dts[i]+dts[i-1]) for j in range(7)]
            acc.append(vals)
        vel=[]
        for i in range(count):
            if i==0:
                vel.append([0.0]*7 if start_at_rest else list(segv[0]))
            elif i==count-1:
                vel.append([0.0]*7 if end_at_rest else list(segv[-1]))
            else:
                vel.append([
                    (segv[i-1][j]*dts[i]+segv[i][j]*dts[i-1])/(dts[i-1]+dts[i])
                    for j in range(7)
                ])
        worst_jerk={'ratio':0.0,'joint':'','segment':-1,'value':0.0,'limit':0.0}
        for i in range(count-1):
            for j,name in enumerate(self.expected_joint_names):
                value=abs(acc[i+1][j]-acc[i][j])/dts[i]
                limit=self.joint_jerk_limits[name]
                if value/limit>worst_jerk['ratio']:
                    worst_jerk={'ratio':value/limit,'joint':name,'segment':i+1,'value':value,'limit':limit}
        if worst_jerk['ratio']>1.0+1e-6:
            self.get_logger().warning(
                f'GROUP_JERK_WARNING group={group_id}: joint={worst_jerk["joint"]}, '
                f'segment={worst_jerk["segment"]}, measured/limit='
                f'{worst_jerk["value"]:.5f}/{worst_jerk["limit"]:.5f} rad/s^3; '
                'warning only; no jerk retiming.'
            )
        trajectory=RobotTrajectory()
        trajectory.joint_trajectory.joint_names=list(self.expected_joint_names)
        elapsed=0.0
        for i,q in enumerate(rows):
            point=JointTrajectoryPoint()
            point.positions=list(q)
            point.velocities=vel[i]
            point.accelerations=acc[i]
            self._set_point_time(point,elapsed)
            trajectory.joint_trajectory.points.append(point)
            if i<len(dts): elapsed+=dts[i]
        self.get_logger().info(
            f'JSON_GROUP_READY group={group_id}: points={count}, FK_distance={sum(distances):.5f} m, '
            f'requested_tcp_speed={requested_speed:.5f} m/s, '
            f'applied_tcp_speed={requested_speed/scale:.5f} m/s, '
            f'uniform_speed_scale={1.0/scale:.4f}, duration={elapsed:.4f}s, '
            # f'max_joint_velocity={worst_v["value"]:.5f}/{worst_v["limit"]:.5f} rad/s, '
            # f'max_joint_acceleration={worst_a["value"]:.5f}/{worst_a["limit"]:.5f} rad/s^2.'
        )
        return trajectory

    def _build_json_group_trajectory(self, group_id, group_data, csv_waypoints, start_at_rest=True, end_at_rest=True):
        rows=group_data['joint_waypoints']
        poses = self._get_tcp_fk_batch(
            rows, f'JSON group {group_id} KDL FK'
        )
        self._pose_matches_csv_endpoint(poses[0],csv_waypoints[0],f'Group {group_id} first JSON row')
        self._pose_matches_csv_endpoint(poses[-1],csv_waypoints[-1],f'Group {group_id} last JSON row')
        return self._group_joint_profiles(
            group_id,rows,poses,group_data['velocity'],
            start_at_rest=start_at_rest,end_at_rest=end_at_rest
        )


    def _ensure_dynamic_collision_services(self):
        if not self.product_motion_enabled:
            return
        if not self.apply_scene_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('Dynamic product collision: /apply_planning_scene is unavailable.')
        if not self.state_validity_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('Dynamic product collision: /check_state_validity is unavailable.')

    def _call_scene_update(self, collision_object):
        self._ensure_dynamic_collision_services()
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects.append(collision_object)
        request = ApplyPlanningScene.Request()
        request.scene = scene
        future = self.apply_scene_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done():
            raise RuntimeError('Timed out while updating the dynamic product collision object.')
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(
                'MoveIt rejected dynamic product collision scene update: '
                f'id={collision_object.id!r}, operation={collision_object.operation}, '
                f'frame={collision_object.header.frame_id!r}.'
            )

    def _remove_dynamic_product_collision(self):
        if not self.product_motion_enabled or not self._product_collision_registered:
            return
        collision_object = CollisionObject()
        collision_object.header.frame_id = 'world'
        collision_object.header.stamp = self.get_clock().now().to_msg()
        collision_object.id = 'pump_collision'
        collision_object.operation = CollisionObject.REMOVE
        self._call_scene_update(collision_object)
        self._product_collision_registered = False

    def _load_dynamic_product_collision_mesh(self):
        if self._product_collision_mesh_message is not None:
            return self._product_collision_mesh_message
        try:
            import trimesh
            mesh = trimesh.load(
                self.product_collision_mesh, force='mesh', process=True
            )
        except Exception as error:
            raise RuntimeError(f'Could not load product collision STL: {error}')
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise RuntimeError('Product collision STL contains no usable triangle mesh.')
        mesh_message = Mesh()
        for vertex in mesh.vertices:
            point = Point()
            point.x = float(vertex[0]) * 0.001
            point.y = float(vertex[1]) * 0.001
            point.z = float(vertex[2]) * 0.001
            mesh_message.vertices.append(point)
        for face in mesh.faces:
            triangle = MeshTriangle()
            triangle.vertex_indices = [int(face[0]), int(face[1]), int(face[2])]
            mesh_message.triangles.append(triangle)
        self._product_collision_mesh_message = mesh_message
        self.get_logger().info(
            f'Dynamic product collision mesh loaded: {self.product_collision_mesh}; '
            f'{len(mesh.faces)} triangles, STL scale=0.001.'
        )
        return mesh_message

    def _product_quaternion(self):
        roll, pitch, yaw = (math.radians(value) for value in self.product_entry_rpy)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )

    def _product_position_at(self, monotonic_time):
        elapsed = max(0.0, float(monotonic_time) - self.product_entry_time)
        return (
            self.product_entry_position[0] + self.product_velocity_x * elapsed,
            self.product_entry_position[1],
            self.product_entry_position[2],
        )

    def _apply_dynamic_product_collision(self, monotonic_time):
        mesh_message = self._load_dynamic_product_collision_mesh()
        position = self._product_position_at(monotonic_time)
        quaternion = self._product_quaternion()
        collision_object = CollisionObject()
        collision_object.header.frame_id = 'world'
        collision_object.header.stamp = self.get_clock().now().to_msg()
        collision_object.id = 'pump_collision'
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = position
        (
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
        ) = quaternion
        if self._product_collision_registered:
            collision_object.pose = copy.deepcopy(pose)
            collision_object.operation = CollisionObject.MOVE
        else:
            collision_object.meshes.append(copy.deepcopy(mesh_message))
            collision_object.mesh_poses.append(copy.deepcopy(pose))
            collision_object.operation = CollisionObject.ADD
        self._call_scene_update(collision_object)
        self._product_collision_registered = True
        return position

    @staticmethod
    def _trajectory_sample_positions(points, sample_time):
        def point_time(point):
            return point.time_from_start.sec + point.time_from_start.nanosec * 1e-9

        if sample_time <= point_time(points[0]):
            return list(points[0].positions)
        if sample_time >= point_time(points[-1]):
            return list(points[-1].positions)
        for index in range(len(points) - 1):
            first, second = points[index], points[index + 1]
            t0, t1 = point_time(first), point_time(second)
            if t0 <= sample_time <= t1:
                duration = t1 - t0
                u = (sample_time - t0) / duration
                if (
                    len(first.velocities) == 7 and len(second.velocities) == 7
                    and len(first.accelerations) == 7
                    and len(second.accelerations) == 7
                ):
                    return [
                        OpenArmXCSVTcpJsonPath._quintic_boundary_state(
                            first.positions[j], first.velocities[j],
                            first.accelerations[j], second.positions[j],
                            second.velocities[j], second.accelerations[j],
                            duration, sample_time - t0,
                        )[0]
                        for j in range(7)
                    ]
                if len(first.velocities) == 7 and len(second.velocities) == 7:
                    u2, u3 = u * u, u * u * u
                    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                    h10 = u3 - 2.0 * u2 + u
                    h01 = -2.0 * u3 + 3.0 * u2
                    h11 = u3 - u2
                    return [
                        h00 * first.positions[j]
                        + h10 * duration * first.velocities[j]
                        + h01 * second.positions[j]
                        + h11 * duration * second.velocities[j]
                        for j in range(7)
                    ]
                return [
                    float(first.positions[j])
                    + u * (float(second.positions[j]) - float(first.positions[j]))
                    for j in range(7)
                ]
        return list(points[-1].positions)

    def _validate_transition_against_moving_product(
        self, trajectory, label, transition_start_offset
    ):
        if not self.product_motion_enabled:
            return True
        self._ensure_dynamic_collision_services()
        points = trajectory.joint_trajectory.points
        duration = self._trajectory_duration(trajectory)
        if not points or duration <= 0.0:
            raise RuntimeError(f'{label}: cannot dynamically validate an empty transition.')
        step = 0.05
        sample_times = {0.0, duration}
        sample_count = int(math.ceil(duration / step))
        sample_times.update(
            min(duration, index * step) for index in range(1, sample_count)
        )
        sample_times.update(
            point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            for point in points
        )
        try:
            for sample_time in sorted(sample_times):
                absolute_time = (
                    self.paint_start_time + float(transition_start_offset) + sample_time
                )
                product_position = self._apply_dynamic_product_collision(absolute_time)
                state_request = GetStateValidity.Request()
                state_request.robot_state.joint_state.name = list(self.expected_joint_names)
                state_request.robot_state.joint_state.position = (
                    self._trajectory_sample_positions(points, sample_time)
                )
                state_request.robot_state.is_diff = True
                state_request.group_name = self.group_name
                state_future = self.state_validity_client.call_async(state_request)
                rclpy.spin_until_future_complete(self, state_future, timeout_sec=5.0)
                if not state_future.done():
                    raise RuntimeError(
                        f'{label}: /check_state_validity timed out at t={sample_time:.3f}s.'
                    )
                state_response = state_future.result()
                if state_response is None:
                    raise RuntimeError(f'{label}: /check_state_validity returned no response.')
                if not state_response.valid:
                    contacts = [
                        f'{item.contact_body_1}/{item.contact_body_2}'
                        for item in list(state_response.contacts)[:3]
                    ]
                    self.get_logger().warning(
                        f'{label}: dynamic product collision at transition t={sample_time:.3f}s; '
                        f'predicted product xyz=({product_position[0]:.4f}, '
                        f'{product_position[1]:.4f}, {product_position[2]:.4f}) m; '
                        f'contacts={contacts or "not reported"}.'
                    )
                    return False
        finally:
            self._apply_dynamic_product_collision(time.monotonic())
        self.get_logger().info(
            f'{label}: dynamic product collision check passed; '
            f'{len(sample_times)} time samples at <= {step:.3f}s spacing, '
            f'conveyor vx={self.product_velocity_x:.5f} m/s.'
        )
        return True

    def compute_joint_goal_plan(
        self,target_positions,label,start_state,max_duration=None,
        product_time_offset=None,start_velocities=None,end_velocities=None,
    ):
        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            self._emit_status('PLAN_FAIL',f'{label}: /move_action unavailable.')
            return None
        profiles=[
            ('RRTConnectkConfigDefault',5,5.0,1.0,1.0),
            ('RRTConnectkConfigDefault',10,5.0,0.8,0.8),
        ]
        last_reason='no_plan_returned'
        candidates=[]
        for attempt,(planner,attempts,allowed,velocity_factor,acceleration_factor) in enumerate(profiles,1):
            if product_time_offset is not None:
                if max_duration is None:
                    raise RuntimeError(
                        f'{label}: dynamic product planning requires a fixed transition duration.'
                    )
                predicted_midpoint = (
                    self.paint_start_time
                    + float(product_time_offset)
                    + float(max_duration) * 0.5
                )
                self._apply_dynamic_product_collision(predicted_midpoint)
            goal=MoveGroup.Goal()
            request=goal.request
            request.group_name=self.group_name
            request.planner_id=planner
            request.num_planning_attempts=attempts
            request.allowed_planning_time=allowed
            request.max_velocity_scaling_factor=max(0.01,min(1.0,self.velocity_scale*velocity_factor))
            request.max_acceleration_scaling_factor=max(0.01,min(1.0,self.acceleration_scale*acceleration_factor))
            request.start_state=copy.deepcopy(start_state)
            constraints=Constraints()
            for name,target in zip(self.expected_joint_names,target_positions):
                jc=JointConstraint()
                jc.joint_name=name
                jc.position=float(target)
                jc.tolerance_above=0.001
                jc.tolerance_below=0.001
                jc.weight=1.0
                constraints.joint_constraints.append(jc)
            request.goal_constraints.append(constraints)
            goal.planning_options.plan_only=True
            goal.planning_options.look_around=False
            goal.planning_options.replan=False
            self.get_logger().info(
                f'{label}: joint-goal MoveGroup profile {attempt}/{len(profiles)} '
                f'planner={planner or "pipeline default"}, attempts={attempts}, '
                f'velocity_scale={request.max_velocity_scaling_factor:.3f}, '
                f'acceleration_scale={request.max_acceleration_scaling_factor:.3f}.'
            )
            send=self.move_group_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self,send,timeout_sec=35.0)
            if not send.done():
                last_reason='goal_submission_timeout'
                continue
            handle=send.result()
            if handle is None or not handle.accepted:
                last_reason='goal_rejected'
                continue
            result_future=handle.get_result_async()
            rclpy.spin_until_future_complete(self,result_future,timeout_sec=max(allowed+10.0,15.0))
            if not result_future.done():
                last_reason='planning_result_timeout'
                cancel=handle.cancel_goal_async()
                rclpy.spin_until_future_complete(self,cancel,timeout_sec=3.0)
                continue
            result=result_future.result().result
            if result.error_code.val!=1:
                last_reason=self._moveit_error_name(result.error_code.val)
                self.get_logger().warning(f'{label}: profile {attempt} failed: {last_reason}.')
                continue
            trajectory=result.planned_trajectory
            if not self.validate_trajectory(trajectory,label):
                last_reason='trajectory_validation_failed'
                continue
            endpoint=list(trajectory.joint_trajectory.points[-1].positions)
            if len(endpoint)!=7:
                last_reason='invalid_endpoint_joint_count'
                continue
            gap=max(abs(float(endpoint[i])-float(target_positions[i])) for i in range(7))
            if gap>0.005:
                last_reason=f'joint_goal_endpoint_gap_{gap:.6f}'
                continue
            duration=self._trajectory_duration(trajectory)
            if max_duration is None:
                trajectory.joint_trajectory.points[-1].positions=list(map(float,target_positions))
                trajectory.joint_trajectory.points[0].velocities=[0.0]*7
                trajectory.joint_trajectory.points[-1].velocities=[0.0]*7
                return trajectory

            candidate=copy.deepcopy(trajectory)
            if duration>max_duration+1e-6:
                self._compress_trajectory_to_duration(candidate,max_duration,label)
            elif duration<max_duration-1e-6:
                self._stretch_trajectory_to_duration(candidate,max_duration,label)
            candidate.joint_trajectory.points[-1].positions=list(map(float,target_positions))
            candidate.joint_trajectory.points[0].velocities=(
                list(map(float,start_velocities))
                if start_velocities is not None else [0.0]*7
            )
            candidate.joint_trajectory.points[-1].velocities=(
                list(map(float,end_velocities))
                if end_velocities is not None else [0.0]*7
            )
            candidate.joint_trajectory.points[0].accelerations=[0.0]*7
            candidate.joint_trajectory.points[-1].accelerations=[0.0]*7
            if (
                product_time_offset is not None
                and not self._validate_transition_against_moving_product(
                    candidate,label,product_time_offset
                )
            ):
                last_reason='dynamic_product_collision'
                continue
            candidates.append((duration,attempt,candidate))
            self.get_logger().info(
                f'{label}: profile {attempt} candidate duration={duration:.4f}s; '
                f'dynamic_product_check={"passed" if product_time_offset is not None else "not requested"}.'
            )

        if max_duration is not None and candidates:
            duration,attempt,trajectory=min(candidates,key=lambda item:item[0])
            if duration>max_duration+1e-6:
                self.get_logger().warning(
                    f'{label}: selected shortest dynamically valid profile {attempt} '
                    f'({duration:.4f}s) compressed to CSV interval {max_duration:.4f}s; '
                    'joint velocity/acceleration excess, if any, remains warning-only.'
                )
            elif duration<max_duration-1e-6:
                self.get_logger().info(
                    f'{label}: selected shortest dynamically valid profile {attempt} '
                    f'({duration:.4f}s) stretched to CSV interval {max_duration:.4f}s.'
                )
            else:
                self.get_logger().info(
                    f'{label}: selected shortest dynamically valid profile {attempt}; '
                    f'duration {duration:.4f}s matches CSV interval.'
                )
            return trajectory

        if product_time_offset is not None:
            self._apply_dynamic_product_collision(time.monotonic())
        self._emit_status('PLAN_FAIL',f'{label}: all MoveGroup joint-goal profiles failed; last_reason={last_reason}.')
        return None

    def _compress_trajectory_to_duration(self,trajectory,duration,label):
        source_duration=self._trajectory_duration(trajectory)
        if source_duration<=0.0 or duration<=0.0 or duration>=source_duration:
            raise RuntimeError(
                f'{label}: invalid compression duration '
                f'{source_duration:.4f}s -> {duration:.4f}s.'
            )
        factor=duration/source_duration
        for point in trajectory.joint_trajectory.points:
            old_time=(
                point.time_from_start.sec
                + point.time_from_start.nanosec*1e-9
            )
            self._set_point_time(point,old_time*factor)
            if point.velocities:
                point.velocities=[value/factor for value in point.velocities]
            if point.accelerations:
                point.accelerations=[
                    value/(factor*factor) for value in point.accelerations
                ]


    def _validate_joint_trajectory_limits(self,trajectory,label):
        self._load_joint_velocity_limits()
        points=trajectory.joint_trajectory.points
        if len(points)<2:
            raise RuntimeError(f'{label}: trajectory needs at least two points.')
        times=[p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in points]
        q=[[float(v) for v in p.positions] for p in points]
        segv=[]
        for i in range(len(points)-1):
            dt=times[i+1]-times[i]
            if dt<=0: raise RuntimeError(f'{label}: non-increasing time at point {i+1}.')
            segv.append([(q[i+1][j]-q[i][j])/dt for j in range(7)])
        point_vel=[]
        for i,p in enumerate(points):
            if len(p.velocities)==7:
                point_vel.append([float(v) for v in p.velocities])
            elif i in (0,len(points)-1):
                point_vel.append([0.0]*7)
            else:
                point_vel.append([0.5*(segv[i-1][j]+segv[i][j]) for j in range(7)])
        acc=[]
        for i in range(len(points)):
            if i==0:
                dt=times[1]-times[0]
                vals=[2.0*(segv[0][j]-point_vel[0][j])/dt for j in range(7)]
            elif i==len(points)-1:
                dt=times[-1]-times[-2]
                vals=[2.0*(point_vel[-1][j]-segv[-1][j])/dt for j in range(7)]
            else:
                dl=times[i]-times[i-1]; dr=times[i+1]-times[i]
                vals=[2.0*(segv[i][j]-segv[i-1][j])/(dl+dr) for j in range(7)]
            acc.append(vals)
        worstv={'ratio':0.0,'joint':'','segment':-1,'value':0.0,'limit':0.0}
        worsta={'ratio':0.0,'joint':'','waypoint':-1,'value':0.0,'limit':0.0}
        for i,values in enumerate(segv,1):
            for j,name in enumerate(self.expected_joint_names):
                limit=self._joint_velocity_limits[name]*self.velocity_scale
                ratio=abs(values[j])/limit
                if ratio>worstv['ratio']:
                    worstv={'ratio':ratio,'joint':name,'segment':i,'value':abs(values[j]),'limit':limit}
        for i,values in enumerate(acc,1):
            for j,name in enumerate(self.expected_joint_names):
                limit=self.joint_acceleration_limits[name]*self.acceleration_scale
                ratio=abs(values[j])/limit
                if ratio>worsta['ratio']:
                    worsta={'ratio':ratio,'joint':name,'waypoint':i,'value':abs(values[j]),'limit':limit}
        if worstv['ratio']>1.0+1e-6 or worsta['ratio']>1.0+1e-6:
            self.get_logger().warning(
                f'{label}: joint limits exceeded: velocity {worstv["value"]:.5f}/'
                f'{worstv["limit"]:.5f} rad/s at {worstv["joint"]} segment {worstv["segment"]}; '
                f'acceleration {worsta["value"]:.5f}/{worsta["limit"]:.5f} rad/s^2 at '
                f'{worsta["joint"]} waypoint {worsta["waypoint"]}.'
            )
        worstj={'ratio':0.0,'joint':'','segment':-1,'value':0.0,'limit':0.0}
        for i in range(len(points)-1):
            dt=times[i+1]-times[i]
            for j,name in enumerate(self.expected_joint_names):
                value=abs(acc[i+1][j]-acc[i][j])/dt
                limit=self.joint_jerk_limits[name]
                if value/limit>worstj['ratio']:
                    worstj={'ratio':value/limit,'joint':name,'segment':i+1,'value':value,'limit':limit}
        if worstj['ratio']>1.0+1e-6:
            self.get_logger().warning(
                f'{label}: JERK_WARNING joint={worstj["joint"]}, segment={worstj["segment"]}, '
                f'measured/limit={worstj["value"]:.5f}/{worstj["limit"]:.5f} rad/s^3; warning only.'
            )

    def _make_hold_transition(self,positions,duration):
        trajectory=RobotTrajectory()
        trajectory.joint_trajectory.joint_names=list(self.expected_joint_names)
        for elapsed in (0.0,float(duration)):
            point=JointTrajectoryPoint()
            point.positions=list(positions)
            point.velocities=[0.0]*7
            point.accelerations=[0.0]*7
            self._set_point_time(point,elapsed)
            trajectory.joint_trajectory.points.append(point)
        return trajectory

    def _combine_remaining_trajectory(self,group_trajectories,transitions):
        combined=RobotTrajectory()
        combined.joint_trajectory.joint_names=list(self.expected_joint_names)
        self._remaining_point_metadata = []
        elapsed=0.0
        group_items=list(group_trajectories.items())
        for index,(group_id,group_trajectory) in enumerate(group_items):
            points=group_trajectory.joint_trajectory.points
            if not points: raise RuntimeError(f'Group {group_id}: empty JSON trajectory.')
            if index==0:
                for local_index,source in enumerate(points):
                    point=copy.deepcopy(source)
                    local=point.time_from_start.sec+point.time_from_start.nanosec*1e-9
                    self._set_point_time(point,elapsed+local)
                    combined.joint_trajectory.points.append(point)
                    self._remaining_point_metadata.append({
                        'kind':'group','group_id':group_id,'local_index':local_index,
                        'absolute_index':len(self._remaining_point_metadata),
                    })
            else:
                current=combined.joint_trajectory.points[-1].positions
                if max(abs(float(current[j])-float(points[0].positions[j])) for j in range(7))>0.005:
                    raise RuntimeError(f'Group {group_id}: start joints do not match previous transition endpoint.')
                for local_index,source in enumerate(points[1:],start=1):
                    point=copy.deepcopy(source)
                    local=point.time_from_start.sec+point.time_from_start.nanosec*1e-9
                    self._set_point_time(point,elapsed+local)
                    combined.joint_trajectory.points.append(point)
                    self._remaining_point_metadata.append({
                        'kind':'group','group_id':group_id,'local_index':local_index,
                        'absolute_index':len(self._remaining_point_metadata),
                    })
            elapsed+=self._trajectory_duration(group_trajectory)
            if index<len(group_items)-1:
                transition=transitions[index]['trajectory']
                tpoints=transition.joint_trajectory.points
                current=combined.joint_trajectory.points[-1].positions
                if max(abs(float(current[j])-float(tpoints[0].positions[j])) for j in range(7))>0.005:
                    raise RuntimeError(f'Transition {group_id}: start joints do not match JSON group endpoint.')
                for local_index,source in enumerate(tpoints[1:],start=1):
                    point=copy.deepcopy(source)
                    local=point.time_from_start.sec+point.time_from_start.nanosec*1e-9
                    self._set_point_time(point,elapsed+local)
                    combined.joint_trajectory.points.append(point)
                    self._remaining_point_metadata.append({
                        'kind':'transition','from_group':group_id,
                        'to_group':transitions[index]['to_group'],'local_index':local_index,
                        'absolute_index':len(self._remaining_point_metadata),
                    })
                elapsed+=self._trajectory_duration(transition)
        if len(combined.joint_trajectory.points)<2:
            raise RuntimeError('Remaining trajectory has fewer than two points.')
        if not self.validate_trajectory(combined,'Integrated Remaining trajectory'):
            raise RuntimeError('Integrated Remaining trajectory validation failed.')
        self._validate_joint_trajectory_limits(combined,'Integrated Remaining trajectory')
        self.get_logger().info(
            f'REMAINING_TRAJECTORY_INTEGRATED: {len(group_items)} JSON group(s), '
            f'{len(transitions)} MoveGroup transition(s), '
            f'{len(combined.joint_trajectory.points)} points, '
            f'{self._trajectory_duration(combined):.4f}s; one execute call.'
        )
        return combined

    # ------------------------------------------------------------------
    # MoveGroup pose-goal planning
    # ------------------------------------------------------------------

    @staticmethod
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

    def _write_control_phase(self, phase):
        if not self.phase_file:
            return
        try:
            parent = os.path.dirname(self.phase_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            temporary = self.phase_file + '.tmp'
            with open(temporary, 'w', encoding='utf-8') as stream:
                stream.write(str(phase) + '\n')
                stream.flush()
            os.replace(temporary, self.phase_file)
        except OSError as error:
            self.get_logger().error(f'Could not write control phase {phase}: {error}')

    def _write_pause_ack(self, message):
        if not self.pause_ack_file:
            return
        try:
            parent = os.path.dirname(self.pause_ack_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            temporary = self.pause_ack_file + '.tmp'
            with open(temporary, 'w', encoding='utf-8') as stream:
                stream.write(str(message) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.pause_ack_file)
        except OSError as error:
            self.get_logger().error(f'Could not write PAUSE acknowledgement: {error}')

    def _wait_for_resume(self, label):
        self._write_pause_ack('PAUSED')
        self._write_control_phase('PAUSED')
        self._emit_status('PAUSED', f'{label}: motion stopped; waiting for RESUME.')
        self.get_logger().warning(f'{label}: paused; waiting for RESUME command.')
        while rclpy.ok():
            if self.resume_file and os.path.isfile(self.resume_file):
                try:
                    os.unlink(self.resume_file)
                except OSError:
                    pass
                for marker in (self.pause_file, self.pause_ack_file):
                    if marker:
                        try:
                            os.unlink(marker)
                        except OSError:
                            pass
                self._emit_status('RESUMING', f'{label}: RESUME received.')
                return True
            time.sleep(0.05)
        return False

    def _get_measured_joint_velocities(self):
        message = self._joint_state
        received_at = self._joint_state_received_at
        if message is None or received_at is None or time.monotonic() - received_at > 0.5:
            return None
        if len(message.velocity) != len(message.name):
            return None
        velocities = dict(zip(message.name, message.velocity))
        if any(name not in velocities for name in self.expected_joint_names):
            return None
        values = [float(velocities[name]) for name in self.expected_joint_names]
        if not all(math.isfinite(value) for value in values):
            return None
        return values

    @staticmethod
    def _quintic_boundary_state(p0, v0, a0, p1, v1, a1, duration, elapsed):
        c0, c1, c2 = p0, v0, 0.5 * a0
        t = duration
        dp = p1 - (c0 + c1*t + c2*t*t)
        dv = v1 - (c1 + 2.0*c2*t)
        da = a1 - 2.0*c2
        c3 = 10.0*dp/(t**3) - 4.0*dv/(t**2) + 0.5*da/t
        c4 = -15.0*dp/(t**4) + 7.0*dv/(t**3) - da/(t**2)
        c5 = 6.0*dp/(t**5) - 3.0*dv/(t**4) + 0.5*da/(t**3)
        x = elapsed
        return (
            c0+c1*x+c2*x*x+c3*x**3+c4*x**4+c5*x**5,
            c1+2*c2*x+3*c3*x*x+4*c4*x**3+5*c5*x**4,
            2*c2+6*c3*x+12*c4*x*x+20*c5*x**3,
        )

    def _build_resume_connection(self, actual, actual_velocity, target, label, group_info):
        self._load_joint_velocity_limits()
        target_positions = [float(value) for value in target.positions]
        target_velocities = list(map(float, target.velocities)) if len(target.velocities) == 7 else [0.0]*7
        target_accelerations = list(map(float, target.accelerations)) if len(target.accelerations) == 7 else [0.0]*7
        start_accelerations = [0.0]*7
        velocity_limits = [self._joint_velocity_limits[n]*self.velocity_scale for n in self.expected_joint_names]
        acceleration_limits = [self.joint_acceleration_limits[n]*self.acceleration_scale for n in self.expected_joint_names]
        duration = max(0.10, max(
            abs(target_positions[j]-actual[j])/max(velocity_limits[j]*0.20,1e-4)
            for j in range(7)
        ))
        velocity_check_limits = [max(velocity_limits[j], abs(actual_velocity[j]), abs(target_velocities[j])) for j in range(7)]
        acceleration_check_limits = [max(acceleration_limits[j], abs(start_accelerations[j]), abs(target_accelerations[j])) for j in range(7)]
        for _attempt in range(80):
            valid = True
            for sample in range(41):
                elapsed = duration*sample/40.0
                for j in range(7):
                    _p,v,a = self._quintic_boundary_state(
                        actual[j],actual_velocity[j],start_accelerations[j],
                        target_positions[j],target_velocities[j],target_accelerations[j],
                        duration,elapsed
                    )
                    if abs(v)>velocity_check_limits[j]*1.001 or abs(a)>acceleration_check_limits[j]*1.001:
                        valid=False
                        break
                if not valid:
                    break
            if valid:
                break
            duration *= 1.20
        else:
            raise RuntimeError(f'{label}: no smooth resume connection satisfies joint limits.')

        connection=[]
        sample_count=20
        for sample in range(sample_count+1):
            elapsed=duration*sample/sample_count
            states=[
                self._quintic_boundary_state(
                    actual[j],actual_velocity[j],start_accelerations[j],
                    target_positions[j],target_velocities[j],target_accelerations[j],
                    duration,elapsed
                ) for j in range(7)
            ]
            point=JointTrajectoryPoint()
            point.positions=[state[0] for state in states]
            point.velocities=[state[1] for state in states]
            point.accelerations=[state[2] for state in states]
            self._set_point_time(point,elapsed)
            connection.append(point)
        self.get_logger().info(
            f'RESUME_CONNECTION_READY: {group_info}; duration={duration:.4f}s; '
            'selected waypoint velocity/acceleration preserved.'
        )
        return connection,duration

    def _resume_remaining_trajectory(self, trajectory, label):
        if not self._wait_for_resume(label):
            return False

        measured = None
        joint_state_deadline = time.monotonic() + 2.0
        while rclpy.ok() and time.monotonic() < joint_state_deadline:
            measured = self.build_measured_start_state()
            if measured is not None:
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        points = trajectory.joint_trajectory.points
        names = list(trajectory.joint_trajectory.joint_names)
        if measured is None or not points or names != self.expected_joint_names:
            self.get_logger().error(
                f'{label}: cannot identify resume waypoint; fresh seven-joint state or trajectory is unavailable.'
            )
            self._write_control_phase('RESUME_FAILED')
            self._emit_status('RESUME_FAILED', 'Fresh joint state or integrated trajectory is unavailable.')
            return False

        actual = list(measured.joint_state.position)
        nearest_index = min(
            range(len(points)),
            key=lambda index: sum(
                (actual[j] - float(points[index].positions[j])) ** 2
                for j in range(7)
            ),
        )
        nearest = points[nearest_index]
        metadata = self._remaining_point_metadata[nearest_index] if nearest_index < len(self._remaining_point_metadata) else {}
        absolute_waypoint_index = int(metadata.get('absolute_index', self._resume_waypoint_offset + nearest_index))
        if metadata.get('kind') == 'group':
            group_id = metadata.get('group_id', 'unknown')
            group_data = self._planned_group_waypoints.get(group_id, {})
            group_info = (
                f'JSON group {group_id}, local waypoint {metadata.get("local_index")}, '
                f'requested TCP speed={group_data.get("velocity", 0.0):.5f} m/s'
            )
        elif metadata.get('kind') == 'transition':
            group_info = f'group transition {metadata.get("from_group")} -> {metadata.get("to_group")}'
        else:
            group_info = 'trajectory segment metadata unavailable'
        self.get_logger().info(
            f'RESUME_TARGET_SEGMENT: integrated waypoint={absolute_waypoint_index}; {group_info}.'
        )
        for joint_index, joint_name in enumerate(self.expected_joint_names):
            trajectory_position = float(nearest.positions[joint_index])
            error = abs(actual[joint_index] - trajectory_position)
            if error > 0.01:
                self.get_logger().warning(
                    f'RESUME waypoint deviation at waypoint {absolute_waypoint_index}: {joint_name}: '
                    f'actual={actual[joint_index]:.6f}, trajectory={trajectory_position:.6f}, '
                    f'error={error:.6f} rad, limit=0.010000 rad. '
                    'Continuing from the nearest trajectory waypoint.'
                )

        if nearest_index == len(points) - 1:
            self.get_logger().info(
                f'{label}: PAUSE stopped at the final trajectory waypoint; '
                'no remaining motion is required.'
            )
            self._write_control_phase(
                'APPROACH_EXECUTING' if label.startswith('Initial approach') else 'PAINT_EXECUTING'
            )
            return True

        actual_velocity = self._get_measured_joint_velocities()
        if actual_velocity is None:
            actual_velocity = [0.0] * 7
            self.get_logger().warning(
                'RESUME: fresh /joint_states velocity data unavailable; using zero start velocity.'
            )
        connection_points, connection_duration = self._build_resume_connection(
            actual, actual_velocity, nearest, label, group_info
        )

        remaining = RobotTrajectory()
        remaining.joint_trajectory.joint_names = list(names)
        remaining.joint_trajectory.header = copy.deepcopy(trajectory.joint_trajectory.header)
        remaining.joint_trajectory.points = copy.deepcopy(connection_points)
        resumed_metadata = [copy.deepcopy(metadata) for _ in connection_points]
        nearest_time = nearest.time_from_start.sec + nearest.time_from_start.nanosec * 1e-9
        for source in points[nearest_index + 1:]:
            point = copy.deepcopy(source)
            source_time = source.time_from_start.sec + source.time_from_start.nanosec * 1e-9
            self._set_point_time(point, connection_duration + source_time - nearest_time)
            remaining.joint_trajectory.points.append(point)
            source_index = nearest_index + 1 + len(resumed_metadata) - len(connection_points)
            if source_index < len(self._remaining_point_metadata):
                resumed_metadata.append(copy.deepcopy(self._remaining_point_metadata[source_index]))
            else:
                resumed_metadata.append({'absolute_index': absolute_waypoint_index + len(resumed_metadata) - len(connection_points)})
        self._remaining_point_metadata = resumed_metadata

        self.get_logger().info(
            f'RESUME continues integrated trajectory from waypoint '
            f'{absolute_waypoint_index}; remaining points='
            f'{len(remaining.joint_trajectory.points)}.'
        )
        self._emit_status(
            'RESUME_WAYPOINT_SELECTED',
            f'Resuming from integrated trajectory waypoint {absolute_waypoint_index}.'
        )
        self._resume_waypoint_offset = absolute_waypoint_index
        self._write_control_phase(
            'APPROACH_EXECUTING'
            if label.startswith('Initial approach') else 'RESUME_EXECUTING'
        )
        return self.execute_trajectory(
            remaining, f'{label} resumed from waypoint {nearest_index}', retime=False
        )

    def _stop_for_pause(self, label, result_future):
        self.get_logger().warning(
            f'{label}: PAUSE requested; stopping the active MoveIt trajectory.'
        )
        self._emit_status(
            'PAUSE_STOP_REQUESTED',
            f'{label}: waiting for MoveIt to finish the stopped trajectory action.'
        )

        last_publish_at = 0.0
        last_wait_log_at = 0.0
        while rclpy.ok() and not result_future.done():
            now = time.monotonic()
            subscriber_count = self.execution_event_pub.get_subscription_count()
            if subscriber_count > 0 and now - last_publish_at >= 1.0:
                self.execution_event_pub.publish(String(data='stop'))
                last_publish_at = now
                self.get_logger().warning(
                    f'{label}: MoveIt stop event sent to '
                    f'{subscriber_count} execution-manager subscriber(s).'
                )
            elif subscriber_count < 1 and now - last_wait_log_at >= 2.0:
                self.get_logger().warning(
                    f'{label}: waiting for /trajectory_execution_event subscriber; '
                    'controller remains alive.'
                )
                last_wait_log_at = now

            try:
                rclpy.spin_once(self, timeout_sec=0.05)
            except KeyboardInterrupt:
                self.get_logger().warning(
                    f'{label}: interrupt received while PAUSE is pending; '
                    'continuing to wait for MoveIt terminal state.'
                )

        if not rclpy.ok():
            self.get_logger().error(
                f'{label}: ROS shutdown occurred before MoveIt PAUSE completion.'
            )
            return False

        self.get_logger().info(
            f'{label}: MoveIt execution action reached a terminal state; '
            'no separate joint standstill test is performed.'
        )
        self._emit_status(
            'PAUSE_STOP_CONFIRMED',
            f'{label}: MoveIt execution action reached a terminal state.'
        )
        return True

    def _cancel_execution_goal(self, goal_handle, result_future, label):
        cancel_started = time.monotonic()
        self.get_logger().warning(
            f'{label}: STOP requested; sending the MoveIt trajectory stop event.'
        )
        self._emit_status(
            'STOP_REQUESTED',
            f'{label}: user requested a controlled trajectory stop.'
        )

        def publish_stop_event():
            subscriber_count = self.execution_event_pub.get_subscription_count()
            if subscriber_count < 1:
                self.get_logger().error(
                    f'{label}: no subscriber is connected to /trajectory_execution_event.'
                )
                return False
            self.execution_event_pub.publish(String(data='stop'))
            self.get_logger().warning(
                f'{label}: published MoveIt stop event to '
                f'{subscriber_count} execution-manager subscriber(s).'
            )
            return True

        stop_published = publish_stop_event()
        last_ack_error_log = 0.0
        ack_written = False
        retry_file = self.stop_retry_file
        initial_deadline = time.monotonic() + (3.0 if stop_published else 0.0)
        failure_reported = False

        # Keep this controller alive until the parent receives a durable STOP ACK.
        # The parent requests another stop-event publication through the retry file.
        while rclpy.ok():
            if result_future.done() and stop_published and self.stop_ack_file:
                try:
                    parent = os.path.dirname(self.stop_ack_file)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    temporary = self.stop_ack_file + '.tmp'
                    with open(temporary, 'w', encoding='utf-8') as stream:
                        stream.write('MOVEIT_TERMINAL_STATE_CONFIRMED\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, self.stop_ack_file)
                    ack_written = True
                    break
                except OSError as error:
                    now = time.monotonic()
                    if now - last_ack_error_log >= 1.0:
                        self.get_logger().error(
                            f'{label}: could not write STOP acknowledgement; '
                            f'controller will remain available for retry: {error}'
                        )
                        last_ack_error_log = now
                    time.sleep(0.10)

            if retry_file and os.path.isfile(retry_file):
                try:
                    os.unlink(retry_file)
                except FileNotFoundError:
                    pass
                except OSError as error:
                    self.get_logger().error(
                        f'{label}: could not clear STOP retry request: {error}'
                    )
                if self.stop_failed_file:
                    try:
                        os.unlink(self.stop_failed_file)
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        self.get_logger().error(
                            f'{label}: could not clear STOP failure marker: {error}'
                        )
                stop_published = publish_stop_event()
                initial_deadline = time.monotonic() + (3.0 if stop_published else 0.0)
                failure_reported = False

            if time.monotonic() >= initial_deadline and not failure_reported:
                failure_reported = True
                failure_message = (
                    f'{label}: MoveIt did not confirm STOP within 3.0s '
                    'after the stop request.'
                )
                self.get_logger().error(failure_message)
                self._emit_status('EXEC_CANCEL_FAILED', failure_message)
                if self.stop_failed_file:
                    try:
                        parent = os.path.dirname(self.stop_failed_file)
                        if parent:
                            os.makedirs(parent, exist_ok=True)
                        temporary = self.stop_failed_file + '.tmp'
                        with open(temporary, 'w', encoding='utf-8') as stream:
                            stream.write('STOP_FAILED\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, self.stop_failed_file)
                    except OSError as error:
                        self.get_logger().error(
                            f'{label}: could not notify orchestrator about STOP failure: {error}'
                        )
                if not retry_file:
                    break
            if result_future.done() and not stop_published:
                time.sleep(0.10)

            try:
                rclpy.spin_until_future_complete(
                    self, result_future, timeout_sec=0.10
                )
            except KeyboardInterrupt:
                self.get_logger().warning(
                    f'{label}: additional interrupt while waiting for STOP confirmation.'
                )
                continue

            if result_future.done() and stop_published and not self.stop_ack_file:
                break

        elapsed = time.monotonic() - cancel_started
        if ack_written:
            self._emit_status(
                'EXEC_CANCELLED',
                f'{label}: MoveIt reported a terminal trajectory state and '
                f'STOP acknowledgement was written ({elapsed:.2f}s).'
            )
            self.get_logger().warning(
                f'{label}: STOP acknowledged; controller may now exit ({elapsed:.2f}s).'
            )
        else:
            self._emit_status(
                'EXEC_CANCEL_TIMEOUT',
                f'{label}: STOP is not acknowledged after {elapsed:.2f}s; '
                'controller remains alive for another STOP request.'
            )
            self.get_logger().error(
                f'{label}: STOP is not verified. Keeping controller process alive '
                'so the operator can retry STOP.'
            )
        return False

    def execute_trajectory(
        self, trajectory, label,
        timeline_waypoints=None, timeline_start_wp=None,
        retime=False,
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
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: retiming is not part of this MoveGroup-only controller.'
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
        execution_deadline = time.monotonic() + 180.0
        pause_requested = False
        while rclpy.ok() and not result_future.done() and time.monotonic() < execution_deadline:
            if self.pause_file and os.path.isfile(self.pause_file):
                pause_requested = True
                break
            try:
                rclpy.spin_once(self, timeout_sec=0.05)
            except KeyboardInterrupt:
                return self._cancel_execution_goal(
                    goal_handle, result_future, label
                )

        if pause_requested:
            if not self._stop_for_pause(label, result_future):
                return False
            return self._resume_remaining_trajectory(trajectory, label)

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
        if self.product_motion_enabled:
            self._remove_dynamic_product_collision()
        csv_groups, metadata = self.load_csv_groups(self.csv_file)
        json_groups, json_path = self.load_json_joint_groups()
        csv_items = list(csv_groups.items())
        self.print_csv_summary(csv_groups)
        if list(csv_groups.keys()) != list(json_groups.keys()):
            raise RuntimeError(
                'CSV and JSON group_id/order mismatch: '
                f'CSV={list(csv_groups.keys())}, JSON={list(json_groups.keys())}.'
            )
        metadata_by_group=OrderedDict()
        for row in metadata:
            metadata_by_group.setdefault(row['group_id'],[]).append(row)

        self._planned_group_waypoints=OrderedDict()
        self._planned_group_trajectories=OrderedDict()
        for group_id,waypoints in csv_items:
            data=json_groups[group_id]
            group_data={
                'csv_waypoints':waypoints,
                'timestamps':[r['t'] for r in metadata_by_group[group_id]],
                'velocity':data['velocity'],
                'joint_waypoints':data['joints'],
            }
            self._planned_group_waypoints[group_id]=group_data
            self.get_logger().info(
                f'Preparing JSON group {group_id}: {len(data["joints"])} joint rows, '
                f'TCP speed={data["velocity"]:.5f} m/s.'
            )
            group_index=len(self._planned_group_trajectories)
            start_at_rest=(group_index==0)
            end_at_rest=(group_index==len(csv_items)-1)
            if group_index>0:
                previous_id=csv_items[group_index-1][0]
                previous_end=json_groups[previous_id]['joints'][-1]
                start_at_rest = start_at_rest or (
                    max(abs(previous_end[j]-data['joints'][0][j]) for j in range(7))<=1e-6
                )
            if group_index<len(csv_items)-1:
                next_id=csv_items[group_index+1][0]
                next_start=json_groups[next_id]['joints'][0]
                end_at_rest = end_at_rest or (
                    max(abs(data['joints'][-1][j]-next_start[j]) for j in range(7))<=1e-6
                )
            self._planned_group_trajectories[group_id]=self._build_json_group_trajectory(
                group_id,group_data,waypoints,
                start_at_rest=start_at_rest,end_at_rest=end_at_rest,
            )

        current_state = self.wait_for_measured_start_state(timeout=5.0)
        current_q=list(current_state.joint_state.position)
        first_id,_=csv_items[0]
        first_q=self._planned_group_waypoints[first_id]['joint_waypoints'][0]
        approach_difference = max(abs(current_q[i]-first_q[i]) for i in range(7))
        self.get_logger().info(
            f'Initial approach state comparison for group {first_id}: '
            f'max_joint_difference={approach_difference:.6f} rad; '
            f'measured_q={[round(value, 6) for value in current_q]}; '
            f'first_json_q={[round(value, 6) for value in first_q]}.'
        )
        approach=None
        if approach_difference>1e-4:
            approach=self.compute_joint_goal_plan(
                first_q,f'Initial approach to group {first_id}',current_state
            )
            if approach is None:
                raise RuntimeError('Initial approach to first JSON joint row could not be planned.')

        transitions=[]
        transition_elapsed=0.0
        for index,(group_id,_waypoints) in enumerate(csv_items[:-1]):
            next_id,_=csv_items[index+1]
            from_q=self._planned_group_waypoints[group_id]['joint_waypoints'][-1]
            to_q=self._planned_group_waypoints[next_id]['joint_waypoints'][0]
            current_times=metadata_by_group[group_id]
            next_times=metadata_by_group[next_id]
            interval=next_times[0]['t']-current_times[-1]['t']
            if not math.isfinite(interval) or interval<=0.0:
                raise RuntimeError(f'{group_id}->{next_id}: CSV boundary time interval must be positive.')
            start_state=RobotState()
            start_state.joint_state.name=list(self.expected_joint_names)
            start_state.joint_state.position=list(map(float,from_q))
            start_state.is_diff=True
            label=f'MoveGroup transition {group_id} -> {next_id}'
            transition_start_offset=(
                transition_elapsed
                + self._trajectory_duration(self._planned_group_trajectories[group_id])
            )
            previous_group=self._planned_group_trajectories[group_id]
            next_group=self._planned_group_trajectories[next_id]
            if max(abs(from_q[i]-to_q[i]) for i in range(7))<=1e-6:
                transition=self._make_hold_transition(from_q,interval)
                self.get_logger().info(
                    f'{label}: joint endpoints match; retaining CSV interval as a hold '
                    f'({interval:.4f}s).'
                )
            else:
                transition=self.compute_joint_goal_plan(
                    to_q,label,start_state,max_duration=interval,
                    product_time_offset=(
                        transition_start_offset if self.product_motion_enabled else None
                    ),
                    start_velocities=previous_group.joint_trajectory.points[-1].velocities,
                    end_velocities=next_group.joint_trajectory.points[0].velocities,
                )
                if transition is None:
                    raise RuntimeError(
                        f'{label}: no MoveGroup joint-goal plan fits the required '
                        f'{interval:.4f}s CSV interval. The time constraint will not be ignored.'
                    )
            if (
                self.product_motion_enabled
                and max(abs(from_q[i]-to_q[i]) for i in range(7))<=1e-6
                and not self._validate_transition_against_moving_product(
                    transition,label,transition_start_offset
                )
            ):
                raise RuntimeError(
                    f'{label}: stationary hold collides with the moving product.'
                )
            transition_elapsed=transition_start_offset+interval
            transition_points=transition.joint_trajectory.points
            transition_points[0].velocities=list(
                previous_group.joint_trajectory.points[-1].velocities
            )
            transition_points[-1].velocities=list(
                next_group.joint_trajectory.points[0].velocities
            )
            transition_points[0].accelerations=[0.0]*7
            transition_points[-1].accelerations=[0.0]*7
            self._validate_joint_trajectory_limits(transition,label)
            transitions.append({
                'from_group':group_id,'to_group':next_id,
                'duration_limit':interval,'trajectory':transition,
            })

        self._planned_approach_trajectory=approach
        self._planned_transitions=transitions
        self._planned_remaining_trajectory=self._combine_remaining_trajectory(
            self._planned_group_trajectories,transitions
        )
        self.get_logger().info(
            f'Loaded {len(csv_items)} CSV/JSON groups from {json_path}; '
            'initial approach is separate and Remaining is one integrated trajectory.'
        )
        return {
            'approach':approach,'groups':self._planned_group_waypoints,
            'transitions':transitions,'remaining_trajectory':self._planned_remaining_trajectory,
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

    def wait_for_paint_trigger(self):
        """Hold after the initial approach until the HMI releases the paint trigger."""
        if not self.trigger_file:
            return True

        if self.ready_file:
            ready_parent = os.path.dirname(self.ready_file)
            if ready_parent:
                os.makedirs(ready_parent, exist_ok=True)
            with open(self.ready_file, 'w', encoding='utf-8') as stream:
                stream.write('READY\n')
                stream.flush()

        self._write_control_phase('WAITING_FOR_TRIGGER')
        self._emit_status(
            'APPROACH_READY_WAITING_FOR_START_X',
            'Initial approach completed; waiting for the object-specific paint-start trigger.'
        )
        self.get_logger().info(
            f'Initial approach completed. Waiting for paint trigger file: {self.trigger_file}'
        )
        while rclpy.ok() and not os.path.isfile(self.trigger_file):
            if self.pause_file and os.path.isfile(self.pause_file):
                if not self._wait_for_resume('Waiting for paint trigger'):
                    return False
                self._write_control_phase('WAITING_FOR_TRIGGER')
            time.sleep(0.05)

        if not rclpy.ok():
            self._emit_status(
                'JOB_EXECUTION_FAILED',
                'ROS shutdown occurred while waiting for the paint-start trigger.'
            )
            return False

        try:
            with open(self.trigger_file, 'r', encoding='utf-8') as stream:
                trigger_message = stream.read().strip()
        except OSError as error:
            self._emit_status('JOB_EXECUTION_FAILED', f'Could not read paint trigger: {error}')
            return False

        if trigger_message.startswith('ABORT:'):
            self._emit_status(
                'JOB_EXECUTION_FAILED',
                trigger_message
            )
            self.get_logger().warning(trigger_message)
            return False

        self._emit_status(
            'PAINT_START_TRIGGERED',
            'The object reached its configured robot start X; painting may begin.'
        )
        self.get_logger().info('Paint-start trigger received.')
        return True

    def execute_remaining_trajectory(self, trajectory=None):
        self._resume_waypoint_offset = 0
        remaining=trajectory if trajectory is not None else self._planned_remaining_trajectory
        if remaining is None:
            self.get_logger().info('Remaining trajectory is empty; no execution is required.')
            return True
        return self.execute_trajectory(
            remaining,'Integrated Remaining trajectory',retime=False
        )

    def run(self):
        self._write_control_phase('PLANNING')
        self._emit_status('PROGRAM_START','OpenArmX CSV/JSON joint trajectory planner started.')
        try:
            self.plan_trajectories()
        except Exception as error:
            self.get_logger().error(f'Planning failed: {error}')
            self._emit_status('JOB_PREFLIGHT_FAILED',str(error))
            return False
        self._emit_status(
            'PLAN_COMPLETED',
            'Initial approach and one integrated Remaining trajectory are ready.'
        )
        if self.pause_file and os.path.isfile(self.pause_file):
            if not self._wait_for_resume('Before initial approach'):
                return False
        self._write_control_phase(
            'APPROACH_EXECUTING'
            if self._planned_approach_trajectory is not None
            else 'WAITING_FOR_TRIGGER'
        )
        if not self.execute_initial_approach():
            self._emit_status('JOB_EXECUTION_FAILED','Initial approach failed; Remaining was not started.')
            return False
        if not self.wait_for_paint_trigger():
            return False
        self._write_control_phase(
            'PAINT_EXECUTING'
            if self._planned_remaining_trajectory is not None
            else 'COMPLETED'
        )
        if not self.execute_remaining_trajectory():
            self._emit_status('JOB_EXECUTION_FAILED','Integrated Remaining execution failed.')
            return False
        self._write_control_phase('COMPLETED')
        self._emit_status(
            'JOB_EXECUTION_COMPLETED',
            'Initial approach and one integrated Remaining trajectory completed.',
            extra=json.dumps({
                'approach_executed':True,'remaining_execute_calls':1,
                'transition_count':len(self._planned_transitions),
                'group_count':len(self._planned_group_waypoints),
                'group_internal_source':'JSON joint waypoints','motion_executed':True,
            }),
        )
        return True


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Prepare OpenArmX CSV/JSON waypoints with MoveGroup-only planning.'
    )
    parser.add_argument('--csv', '--csv-file', dest='csv_file', default=None)
    parser.add_argument('--velocity-scale', type=float, default=0.20)
    parser.add_argument('--tcp-speed', type=float, default=0.25)
    parser.add_argument('--acceleration-scale', type=float, default=0.40)
    parser.add_argument('--ready-file', default=None)
    parser.add_argument('--trigger-file', default=None)
    parser.add_argument('--stop-ack-file', default=None)
    parser.add_argument('--stop-failed-file', default=None)
    parser.add_argument('--stop-retry-file', default=None)
    parser.add_argument('--phase-file', default=None)
    parser.add_argument('--pause-file', default=None)
    parser.add_argument('--resume-file', default=None)
    parser.add_argument('--pause-ack-file', default=None)
    parser.add_argument('--product-collision-mesh', default=None)
    parser.add_argument('--product-entry-position', nargs=3, type=float, default=None)
    parser.add_argument('--product-entry-rpy', nargs=3, type=float, default=None)
    parser.add_argument('--product-velocity-x', type=float, default=None)
    parser.add_argument('--product-entry-time', type=float, default=None)
    parser.add_argument('--paint-start-time', type=float, default=None)
    options, ros_args = parser.parse_known_args(args)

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
            ready_file=options.ready_file,
            trigger_file=options.trigger_file,
            stop_ack_file=options.stop_ack_file,
            stop_failed_file=options.stop_failed_file,
            stop_retry_file=options.stop_retry_file,
            phase_file=options.phase_file,
            pause_file=options.pause_file,
            resume_file=options.resume_file,
            pause_ack_file=options.pause_ack_file,
            collision_checking=True,
            product_collision_mesh=options.product_collision_mesh,
            product_entry_position=options.product_entry_position,
            product_entry_rpy=options.product_entry_rpy,
            product_velocity_x=options.product_velocity_x,
            product_entry_time=options.product_entry_time,
            paint_start_time=options.paint_start_time,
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
