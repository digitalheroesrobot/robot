#!/usr/bin/env python3
# Phase 1: TCP arc-length time parameterization and simulation validation through MoveIt ExecuteTrajectory.
# Direct controller JointTrajectory streaming remains a later phase.

import re
import argparse
import copy
import csv
import json
import math
import os
import sys
import time
import traceback
import random
import yaml
import xml.etree.ElementTree as ET
from collections import OrderedDict

import rclpy
from ament_index_python.packages import get_package_share_directory
import tf2_ros

from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    OrientationConstraint,
    JointConstraint,
    PositionConstraint,
    RobotState,
    RobotTrajectory,
)
from moveit_msgs.srv import GetCartesianPath, GetPositionIK, GetPositionFK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.duration import Duration
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from rcl_interfaces.srv import GetParameters
from trajectory_msgs.msg import JointTrajectoryPoint


class OpenArmXCSVCircle(Node):
    """Phase-1 CSV TCP executor using IK-selected joint waypoints and joint splines.

    TCP timing is derived from FK-measured translation arc length. The
    existing PySide6 monitoring, verification, and stop workflow is preserved.
    ExecuteTrajectory remains the simulation/algorithm validation backend;
    direct controller streaming is a later phase.
    """

    def __init__(
        self, csv_file=None, velocity_scale=1.00, acceleration_scale=0.80,
        verify_position_tolerance_mm=10.0,
        verify_orientation_tolerance_degrees=3.0,
        executed_csv_file=None,
        ready_file=None,
        trigger_file=None,
        collision_checking=True,
        require_complete_preflight=False,
    ):
        super().__init__('openarmx_csv_group_painting')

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
        self.collision_checking_enabled = bool(collision_checking)
        self.require_complete_preflight = bool(require_complete_preflight)
        if self.require_complete_preflight and not self.collision_checking_enabled:
            raise ValueError("Complete preflight requires collision checking to remain enabled.")
        if not self.collision_checking_enabled and os.environ.get("OPENARMX_SIMULATION_MODE") != "1":
            raise ValueError("Collision checking may only be disabled in simulation mode.")

        self.max_csv_jump = 0.50
        # Densify each CSV group before IK so adjacent TCP position targets
        # are no more than 10 mm apart. Original CSV targets are retained.
        self.max_tcp_waypoint_spacing = 0.010
        # Also limit orientation change between adjacent interpolated TCP poses.
        self.max_tcp_waypoint_rotation = math.radians(2.0)
        self.velocity_scale = float(velocity_scale)
        if not 0.0 < self.velocity_scale <= 1.0:
            raise ValueError(
                f"velocity_scale must be greater than 0 and no more than 1.0; "
                f"received {self.velocity_scale}."
            )
        self.acceleration_scale = float(acceleration_scale)
        # Explicit per-joint hard acceleration limits and advisory jerk limits.
        self.joint_acceleration_limits = {
            'openarmx_left_joint1': 50.0,
            'openarmx_left_joint2': 50.0,
            'openarmx_left_joint3': 20.0,
            'openarmx_left_joint4': 20.0,
            'openarmx_left_joint5': 60.0,
            'openarmx_left_joint6': 60.0,
            'openarmx_left_joint7': 60.0,
        }
        self.joint_jerk_limits = {
            'openarmx_left_joint1': 100.0,
            'openarmx_left_joint2': 100.0,
            'openarmx_left_joint3': 40.0,
            'openarmx_left_joint4': 40.0,
            'openarmx_left_joint5': 120.0,
            'openarmx_left_joint6': 120.0,
            'openarmx_left_joint7': 120.0,
        }
        # Change only this value to set the requested TCP translational speed (m/s).
        tcp_speed = 0.2
        self.tcp_speed = float(tcp_speed)
        if not math.isfinite(self.tcp_speed) or self.tcp_speed <= 0.0:
            raise ValueError('tcp_speed must be a finite value greater than 0 m/s.')
        if not 0.0 < self.acceleration_scale <= 1.0:
            raise ValueError(
                f'acceleration_scale must be greater than 0 and no more than 1.0; '
                f'received {self.acceleration_scale}.'
            )
        self.planning_time = 20.0
        self.planning_attempts = 10

        self.approach_position_tolerance = 0.005
        self.approach_orientation_tolerance = 0.02
        self.verify_position_tolerance = float(verify_position_tolerance_mm) / 1000.0
        self.verify_orientation_tolerance = math.radians(
            float(verify_orientation_tolerance_degrees)
        )

        self.max_step = 0.0010
        self.jump_threshold = 0.0
        self.minimum_fraction = 0.999

        self.tf_timeout = 20.0
        self.stable_samples_required = 5
        self.stable_position_tolerance = 0.0005
        self.stable_orientation_tolerance = math.radians(0.5)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self._joint_state = None
        self._joint_state_received_at = None
        self._joint_state_sequence = 0
        self._last_stationary_diagnostics = {}
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_callback,
            qos_profile_sensor_data
        )

        self.move_group_client = ActionClient(self, MoveGroup, '/move_action')
        self.cartesian_client = self.create_client(
            GetCartesianPath, '/compute_cartesian_path'
        )
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        self.state_validity_client = self.create_client(GetStateValidity, '/check_state_validity')
        self.robot_description_client = self.create_client(
            GetParameters, '/robot_state_publisher/get_parameters'
        )
        self._joint_velocity_limits = None
        self._joint_position_limits = None
        self.fk_client = self.create_client(GetPositionFK, '/compute_fk')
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

        # State used while publishing trajectory timelines to the monitor.
        self._current_group_id = ''
        self._current_group_waypoints = []
        self._current_group_start_wp = 0
        self.executed_csv_file = executed_csv_file
        self.csv_fieldnames = None
        self._execution_recording_active = False
        self._execution_record_start = None
        self._execution_record_group_id = 'APPROACH'
        self._execution_samples = []
        self._execution_sample_period = 0.025
        self._execution_last_sample = 0.0

        self.get_logger().info(
            f'Initialized. CSV target link: {self.tcp_link}'
        )

    # ------------------------------------------------------------------
    # Monitoring event emitter
    # ------------------------------------------------------------------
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
    def copy_pose(pose):
        result = Pose()
        result.position.x = pose.position.x
        result.position.y = pose.position.y
        result.position.z = pose.position.z
        result.orientation.x = pose.orientation.x
        result.orientation.y = pose.orientation.y
        result.orientation.z = pose.orientation.z
        result.orientation.w = pose.orientation.w
        return result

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

    def _joint_state_callback(self, message):
        self._joint_state = message
        self._joint_state_received_at = time.monotonic()
        self._joint_state_sequence += 1
        self._record_execution_sample(message)

    def _record_execution_sample(self, message):
        if not self._execution_recording_active:
            return

        now = time.monotonic()
        if now - self._execution_last_sample < self._execution_sample_period:
            return
        self._execution_last_sample = now

        joint_values = dict(zip(message.name, message.position))
        if any(name not in joint_values for name in self.expected_joint_names):
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.tcp_link, Time()
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        position = (translation.x, translation.y, translation.z)
        orientation = (rotation.x, rotation.y, rotation.z, rotation.w)
        joint_positions = [float(joint_values[name]) for name in self.expected_joint_names]
        velocity_values = dict(zip(message.name, message.velocity))
        joint_velocities = [
            float(velocity_values[name]) if name in velocity_values else float('nan')
            for name in self.expected_joint_names
        ]
        values = position + orientation + tuple(joint_positions)
        if not all(math.isfinite(value) for value in values):
            return

        self._execution_samples.append({
            't': now - self._execution_record_start,
            'position': position,
            'orientation': orientation,
            'joint_positions': joint_positions,
            'joint_velocities': joint_velocities,
            'group_id': str(self._execution_record_group_id),
        })

    def _start_execution_recording(self):
        self._execution_samples = []
        self._execution_record_start = time.monotonic()
        self._execution_last_sample = 0.0
        self._execution_record_group_id = 'APPROACH'
        self._execution_recording_active = True
        self._emit_status(
            'EXECUTION_TRACE_START',
            'Recording measured TCP and joint feedback for the executed path.',
        )

    def _save_execution_csv(self):
        self._execution_recording_active = False
        if not self._execution_samples:
            raise RuntimeError('No valid execution feedback samples were captured.')

        if self.executed_csv_file:
            output_path = os.path.expanduser(self.executed_csv_file)
        else:
            source_directory = os.path.dirname(os.path.abspath(self.csv_file))
            source_name = os.path.splitext(os.path.basename(self.csv_file))[0]
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            output_directory = os.path.join(source_directory, 'executed')
            output_path = os.path.join(
                output_directory,
                f'{source_name}_executed_{timestamp}.csv',
            )

        output_path = os.path.abspath(output_path)
        output_directory = os.path.dirname(output_path)
        os.makedirs(output_directory, exist_ok=True)
        temporary_path = output_path + '.tmp'
        fieldnames = list(self.csv_fieldnames or [
            't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'group_id'
        ])
        required_columns = {
            't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'group_id'
        }
        if not required_columns.issubset(fieldnames):
            raise RuntimeError(
                'Source CSV header is missing one or more required trajectory columns.'
            )

        try:
            with open(temporary_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=fieldnames,
                    extrasaction='ignore',
                )
                writer.writeheader()
                for sample in self._execution_samples:
                    row = {
                        't': f"{sample['t']:.6f}",
                        'x': f"{sample['position'][0]:.9f}",
                        'y': f"{sample['position'][1]:.9f}",
                        'z': f"{sample['position'][2]:.9f}",
                        'qx': f"{sample['orientation'][0]:.9f}",
                        'qy': f"{sample['orientation'][1]:.9f}",
                        'qz': f"{sample['orientation'][2]:.9f}",
                        'qw': f"{sample['orientation'][3]:.9f}",
                        'group_id': sample['group_id'],
                    }
                    writer.writerow(row)
            os.replace(temporary_path, output_path)
        except Exception:
            try:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
            except OSError:
                pass
            raise

        self._emit_status(
            'EXECUTION_TRACE_SAVED',
            f'Saved {len(self._execution_samples)} measured samples to {output_path}.',
            extra=json.dumps({
                'path': output_path,
                'sample_count': len(self._execution_samples),
                'sample_period_seconds': self._execution_sample_period,
                'columns': fieldnames,
            }),
        )
        self.get_logger().info(
            f'Executed TCP path saved: {output_path} '
            f'({len(self._execution_samples)} samples).'
        )
        return output_path

    def get_stable_joint_state(self, timeout_sec=5.0):
        """Return fresh, stationary feedback for all seven left-arm joints."""
        deadline = time.monotonic() + timeout_sec
        previous = None
        stable_samples = 0
        last_sequence = -1
        diagnostics = {
            'reason': 'waiting_for_joint_state',
            'timeout_sec': float(timeout_sec),
            'samples_received': 0,
            'stable_samples': 0,
            'required_stable_samples': 4,
            'joint_names_expected': list(self.expected_joint_names),
            'missing_position_joints': [],
            'position_sample_count': 0,
            'velocity_sample_count': 0,
            'velocity_check': 'not_available',
            'max_joint_velocity_rad_s': None,
            'max_joint_delta_rad': None,
            'feedback_age_sec': None,
        }

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            message = self._joint_state
            received_at = self._joint_state_received_at
            age = (
                None if received_at is None
                else max(0.0, time.monotonic() - received_at)
            )
            diagnostics['feedback_age_sec'] = age

            if message is None or received_at is None:
                diagnostics['reason'] = 'joint_state_not_received'
                continue
            if age > 0.5:
                diagnostics['reason'] = 'joint_state_stale'
                continue
            if self._joint_state_sequence == last_sequence:
                continue

            last_sequence = self._joint_state_sequence
            diagnostics['samples_received'] += 1
            positions = dict(zip(message.name, message.position))
            missing = [
                name for name in self.expected_joint_names
                if name not in positions
            ]
            diagnostics['missing_position_joints'] = missing
            diagnostics['position_sample_count'] = len(message.position)
            if missing:
                previous = None
                stable_samples = 0
                diagnostics['stable_samples'] = 0
                diagnostics['reason'] = 'missing_joint_position_feedback'
                continue

            current = [float(positions[name]) for name in self.expected_joint_names]
            if not all(math.isfinite(value) for value in current):
                previous = None
                stable_samples = 0
                diagnostics['stable_samples'] = 0
                diagnostics['reason'] = 'non_finite_joint_position'
                continue

            velocities = dict(zip(message.name, message.velocity))
            if all(name in velocities for name in self.expected_joint_names):
                current_velocities = [
                    float(velocities[name]) for name in self.expected_joint_names
                ]
                if not all(math.isfinite(value) for value in current_velocities):
                    previous = None
                    stable_samples = 0
                    diagnostics['stable_samples'] = 0
                    diagnostics['velocity_check'] = 'invalid'
                    diagnostics['reason'] = 'non_finite_joint_velocity'
                    continue
                max_velocity = max(abs(value) for value in current_velocities)
                diagnostics['velocity_sample_count'] = len(message.velocity)
                diagnostics['max_joint_velocity_rad_s'] = max_velocity
                diagnostics['velocity_check'] = 'passed'
                if max_velocity > 0.03:
                    diagnostics['velocity_check'] = 'above_advisory_limit'
                else:
                    diagnostics['velocity_check'] = 'passed'
            else:
                diagnostics['velocity_sample_count'] = len(message.velocity)
                diagnostics['velocity_check'] = 'missing_or_incomplete'

            if previous is not None:
                max_delta = max(
                    abs(current[index] - previous[index])
                    for index in range(len(current))
                )
                diagnostics['max_joint_delta_rad'] = max_delta
                if max_delta <= 0.005:
                    stable_samples += 1
                    diagnostics['reason'] = (
                        'collecting_stationary_samples'
                        if diagnostics['velocity_check'] != 'above_advisory_limit'
                        else 'position_stable_velocity_above_advisory_limit'                    )
                else:
                    previous = current
                    stable_samples = 0
                    diagnostics['reason'] = 'joint_position_change_above_0.005_rad'
            else:
                previous = current
                stable_samples = 0
                diagnostics['reason'] = 'collecting_initial_position_samples'

            diagnostics['stable_samples'] = stable_samples
            if stable_samples >= 4:
                diagnostics['reason'] = 'stationary_feedback_confirmed'
                self._last_stationary_diagnostics = diagnostics
                return message

        diagnostics['stable_samples'] = stable_samples
        diagnostics['reason'] = (
            'ros_shutdown_before_stationary_confirmation'
            if not rclpy.ok() else diagnostics['reason']
        )
        self._last_stationary_diagnostics = diagnostics
        self.get_logger().error(
            'Planning blocked by stationary-state check: '
            + json.dumps(diagnostics, sort_keys=True)
        )
        return None

    def build_measured_start_state(self):
        message = self.get_stable_joint_state()
        if message is None:
            return None

        state = RobotState()
        state.joint_state.name = list(self.expected_joint_names)
        positions = dict(zip(message.name, message.position))
        state.joint_state.position = [
            float(positions[name]) for name in self.expected_joint_names
        ]
        state.is_diff = True
        return state

    # ------------------------------------------------------------------
    # TF: stable current TCP pose
    # ------------------------------------------------------------------
    def get_current_tcp_pose(self):
        start_time = time.time()
        previous_pose = None
        stable_count = 0

        while rclpy.ok():
            if time.time() - start_time > self.tf_timeout:
                self.get_logger().error(
                    f'Timed out waiting for stable pose of {self.tcp_link}.'
                )
                return None

            try:
                transform = self.tf_buffer.lookup_transform(
                    self.base_frame, self.tcp_link, Time()
                )
                current_pose = self.transform_to_pose(transform)

                if previous_pose is None:
                    previous_pose = current_pose
                    stable_count = 1
                else:
                    dx = current_pose.position.x - previous_pose.position.x
                    dy = current_pose.position.y - previous_pose.position.y
                    dz = current_pose.position.z - previous_pose.position.z
                    position_error = math.sqrt(dx * dx + dy * dy + dz * dz)
                    orientation_error = self.quaternion_difference(
                        current_pose.orientation, previous_pose.orientation
                    )
                    if (
                        position_error <= self.stable_position_tolerance
                        and orientation_error <= self.stable_orientation_tolerance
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

    # ------------------------------------------------------------------
    # Permanent initial-approach failure diagnostics
    # ------------------------------------------------------------------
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

    @staticmethod
    def _slerp_quaternion(q0, q1, fraction):
        """Interpolate unit quaternions along the shortest spherical arc."""
        q0 = OpenArmXCSVCircle.normalize_quaternion(q0)
        q1 = OpenArmXCSVCircle.normalize_quaternion(q1)
        dot = sum(a * b for a, b in zip(q0, q1))

        # q and -q represent the same orientation; choose the shorter arc.
        if dot < 0.0:
            q1 = tuple(-value for value in q1)
            dot = -dot
        dot = max(-1.0, min(1.0, dot))

        if dot > 0.9995:
            blended = tuple(
                a + fraction * (b - a) for a, b in zip(q0, q1)
            )
            return OpenArmXCSVCircle.normalize_quaternion(blended)

        angle = math.acos(dot)
        sin_angle = math.sin(angle)
        weight0 = math.sin((1.0 - fraction) * angle) / sin_angle
        weight1 = math.sin(fraction * angle) / sin_angle
        return tuple(
            weight0 * a + weight1 * b for a, b in zip(q0, q1)
        )

    def _densify_csv_group(self, group_id, waypoints, group_metadata):
        """Insert TCP pose samples so each adjacent XYZ interval is <= 10 mm."""
        dense_poses = []
        dense_metadata = []
        inserted = 0
        largest_original_gap = 0.0

        for index in range(len(waypoints) - 1):
            pose0 = waypoints[index]
            pose1 = waypoints[index + 1]
            meta0 = group_metadata[index]
            meta1 = group_metadata[index + 1]

            dx = pose1.position.x - pose0.position.x
            dy = pose1.position.y - pose0.position.y
            dz = pose1.position.z - pose0.position.z
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            largest_original_gap = max(largest_original_gap, distance)
            q0 = (
                pose0.orientation.x, pose0.orientation.y,
                pose0.orientation.z, pose0.orientation.w,
            )
            q1 = (
                pose1.orientation.x, pose1.orientation.y,
                pose1.orientation.z, pose1.orientation.w,
            )
            q0n = self.normalize_quaternion(q0)
            q1n = self.normalize_quaternion(q1)
            qdot = abs(sum(a * b for a, b in zip(q0n, q1n)))
            rotation = 2.0 * math.acos(max(-1.0, min(1.0, qdot)))
            position_divisions = int(math.ceil(distance / self.max_tcp_waypoint_spacing))
            rotation_divisions = int(math.ceil(rotation / self.max_tcp_waypoint_rotation))
            divisions = max(1, position_divisions, rotation_divisions)

            # Include the segment start once; the final original endpoint is
            # appended after the loop. This preserves every source waypoint.
            dense_poses.append(self.copy_pose(pose0))
            dense_metadata.append(dict(meta0))

            for step in range(1, divisions):
                fraction = step / float(divisions)
                pose = Pose()
                pose.position.x = pose0.position.x + fraction * dx
                pose.position.y = pose0.position.y + fraction * dy
                pose.position.z = pose0.position.z + fraction * dz
                q = self._slerp_quaternion(q0, q1, fraction)
                pose.orientation.x, pose.orientation.y = q[0], q[1]
                pose.orientation.z, pose.orientation.w = q[2], q[3]
                dense_poses.append(pose)

                t0 = float(meta0['t'])
                t1 = float(meta1['t'])
                dense_metadata.append({
                    'row': None,
                    't': t0 + fraction * (t1 - t0),
                    'group_id': group_id,
                    'interpolated': True,
                    'source_rows': (meta0['row'], meta1['row']),
                })
                inserted += 1

        dense_poses.append(self.copy_pose(waypoints[-1]))
        dense_metadata.append(dict(group_metadata[-1]))

        largest_dense_gap = 0.0
        for index in range(1, len(dense_poses)):
            a = dense_poses[index - 1].position
            b = dense_poses[index].position
            largest_dense_gap = max(
                largest_dense_gap,
                math.sqrt(
                    (b.x - a.x) ** 2
                    + (b.y - a.y) ** 2
                    + (b.z - a.z) ** 2
                ),
            )
        if largest_dense_gap > self.max_tcp_waypoint_spacing + 1e-9:
            raise RuntimeError(
                f'Internal waypoint densification error in group {group_id}: '
                f'maximum interval {largest_dense_gap:.6f} m exceeds '
                f'{self.max_tcp_waypoint_spacing:.6f} m.'
            )

        self.get_logger().info(
            f'CSV group {group_id}: {len(waypoints)} original waypoint(s), '
            f'{inserted} interpolated waypoint(s), '
            f'{len(dense_poses)} total; largest original XYZ gap '
            f'{largest_original_gap * 1000.0:.1f} mm, '
            f'largest resulting gap {largest_dense_gap * 1000.0:.1f} mm; '
            f'orientation interpolation limit {math.degrees(self.max_tcp_waypoint_rotation):.1f} deg.'
        )
        return dense_poses, dense_metadata

    def load_csv_groups(self, filename):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f'CSV file not found: {filename}')

        required_columns = [
            't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'group_id'
        ]
        groups = OrderedDict()
        group_metadata = OrderedDict()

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
                group_metadata.setdefault(group_id, [])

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
                group_metadata[group_id].append({
                    'row': row_number,
                    't': values['t'],
                    'group_id': group_id,
                    'interpolated': False,
                })

        if not groups:
            raise ValueError('CSV contains no waypoints.')

        dense_groups = OrderedDict()
        dense_metadata = []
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

            # Keep original CSV waypoints; do not insert interpolated TCP points.
            original_poses = [self.copy_pose(pose) for pose in waypoints]
            original_metadata = [
                dict(meta) for meta in group_metadata[group_id]
            ]

            dense_groups[group_id] = original_poses
            dense_metadata.extend(original_metadata)

            # dense_poses, dense_group_metadata = self._densify_csv_group(
            #     group_id, waypoints, group_metadata[group_id]
            # )
            # dense_groups[group_id] = dense_poses
            # dense_metadata.extend(dense_group_metadata)

        return dense_groups, dense_metadata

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

    def compute_pose_goal_plan(self, target_pose, label, start_state=None):
        """Plan one TCP pose goal with MoveIt's MoveGroup planner only."""
        self.get_logger().info(f'Planning TCP pose goal with MoveGroup: {label}')

        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            self._emit_status('PLAN_FAIL', f'{label}: /move_action server unavailable.')
            self.get_logger().error('/move_action server is unavailable.')
            return None

        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.num_planning_attempts = self.planning_attempts
        goal.request.allowed_planning_time = self.planning_time
        goal.request.max_velocity_scaling_factor = self.velocity_scale
        goal.request.max_acceleration_scaling_factor = self.acceleration_scale

        if start_state is not None:
            goal.request.start_state = copy.deepcopy(start_state)
        else:
            goal.request.start_state = RobotState()
            goal.request.start_state.is_diff = True

        constraints = Constraints()

        position_constraint = PositionConstraint()
        position_constraint.header.frame_id = self.base_frame
        position_constraint.link_name = self.tcp_link
        position_constraint.weight = 1.0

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
        position_constraint.constraint_region = volume
        constraints.position_constraints.append(position_constraint)

        orientation_constraint = OrientationConstraint()
        orientation_constraint.header.frame_id = self.base_frame
        orientation_constraint.link_name = self.tcp_link
        orientation_constraint.orientation = target_pose.orientation
        orientation_constraint.absolute_x_axis_tolerance = self.approach_orientation_tolerance
        orientation_constraint.absolute_y_axis_tolerance = self.approach_orientation_tolerance
        orientation_constraint.absolute_z_axis_tolerance = self.approach_orientation_tolerance
        orientation_constraint.weight = 1.0
        constraints.orientation_constraints.append(orientation_constraint)

        goal.request.goal_constraints.append(constraints)
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False

        send_future = self.move_group_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=30.0)
        if not send_future.done():
            self._emit_status('PLAN_FAIL', f'{label}: MoveGroup goal submission timed out (30s).')
            return None

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self._emit_status('PLAN_FAIL', f'{label}: MoveGroup goal was rejected.')
            return None

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=60.0)
        if not result_future.done():
            self._emit_status('PLAN_FAIL', f'{label}: MoveGroup planning timed out (60s).')
            return None

        wrapped_result = result_future.result()
        if wrapped_result is None or wrapped_result.result is None:
            self._emit_status('PLAN_FAIL', f'{label}: MoveGroup returned an empty result.')
            return None

        moveit_result = wrapped_result.result
        if moveit_result.error_code.val != 1:
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: MoveGroup planning failed with error_code={moveit_result.error_code.val}.'
            )
            self.get_logger().error(
                f'{label}: MoveGroup planning failed; error={moveit_result.error_code.val}'
            )
            return None

        trajectory = moveit_result.planned_trajectory
        if not self.validate_trajectory(trajectory, label):
            self._emit_status('PLAN_FAIL', f'{label}: MoveGroup trajectory validation failed.')
            return None
        try:
            return self._retime_movegroup_locally(trajectory, label)
        except Exception as error:
            self._emit_status('PLAN_FAIL', f'{label}: local MoveGroup timing failed: {error}')
            self.get_logger().error(f'{label}: local MoveGroup timing failed: {error}')
            return None
    def tcp_poses_match(self, first, second):
        dx = first.position.x - second.position.x
        dy = first.position.y - second.position.y
        dz = first.position.z - second.position.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        return (
            distance <= self.stable_position_tolerance
            and self.quaternion_difference(first.orientation, second.orientation)
            <= self.stable_orientation_tolerance
        )

    def _load_joint_limits_for_spline(self):
        if self._joint_velocity_limits is not None:
            return

        # Match ROBOT ARM MONITOR: read position limits from the live
        # /robot_state_publisher robot_description URDF, not the package YAML.
        if not self.robot_description_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(
                "ROBOT ARM MONITOR-compatible joint limits unavailable: "
                "/robot_state_publisher/get_parameters service not found."
            )
        request = GetParameters.Request()
        request.names = ["robot_description"]
        future = self.robot_description_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or future.result() is None or not future.result().values:
            raise RuntimeError(
                "Could not retrieve live robot_description for joint position limits."
            )
        robot_description = future.result().values[0].string_value
        if not robot_description:
            raise RuntimeError("Live robot_description parameter is empty.")

        try:
            root = ET.fromstring(robot_description)
        except ET.ParseError as error:
            raise RuntimeError(f"Live robot_description URDF is invalid: {error}")

        urdf_position_limits = {}
        for joint in root.findall("joint"):
            name = joint.get("name")
            if name not in self.expected_joint_names:
                continue
            limit = joint.find("limit")
            if limit is None:
                urdf_position_limits[name] = None
                continue
            lower, upper = limit.get("lower"), limit.get("upper")
            if lower is None or upper is None:
                urdf_position_limits[name] = None
                continue
            lower, upper = float(lower), float(upper)
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise RuntimeError(
                    f"{name}: invalid live URDF position limits "
                    f"lower={lower}, upper={upper}."
                )
            urdf_position_limits[name] = (lower, upper)

        missing = [
            name for name in self.expected_joint_names
            if name not in urdf_position_limits
        ]
        if missing:
            raise RuntimeError(
                "Live robot_description is missing position-limit entries for: "
                + ", ".join(missing)
            )

        # Keep the existing velocity-limit policy, but do not use YAML position
        # bounds: the monitor's live URDF bounds above are authoritative.
        try:
            moveit_share = get_package_share_directory("openarmx_bimanual_moveit_config")
            description_share = get_package_share_directory("openarmx_description")
            with open(os.path.join(moveit_share, "config", "joint_limits.yaml"), "r", encoding="utf-8") as f:
                moveit_data = yaml.safe_load(f) or {}
            with open(os.path.join(description_share, "config", "arm", "v10", "joint_limits.yaml"), "r", encoding="utf-8") as f:
                description_data = yaml.safe_load(f) or {}
        except Exception as error:
            raise RuntimeError(f"Could not load MoveIt/actuator velocity limits: {error}")

        velocity_limits = {}
        moveit_joints = moveit_data.get("joint_limits", {})
        for index, name in enumerate(self.expected_joint_names, 1):
            limit = description_data.get("joint" + str(index), {}).get("limit", {})
            actuator_velocity = float(limit["velocity"])
            entry = moveit_joints.get(name, {})
            if not entry.get("has_velocity_limits", False):
                raise RuntimeError(f"{name}: MoveIt velocity limit is disabled.")
            moveit_velocity = float(entry["max_velocity"])
            if (
                not math.isfinite(actuator_velocity)
                or not math.isfinite(moveit_velocity)
                or actuator_velocity <= 0
                or moveit_velocity <= 0
            ):
                raise RuntimeError(f"{name}: invalid configured velocity limits.")
            velocity_limits[name] = min(actuator_velocity, moveit_velocity)

        self._joint_position_limits = urdf_position_limits
        self._joint_velocity_limits = velocity_limits
        limit_summary = []
        for name in self.expected_joint_names:
            bounds = urdf_position_limits[name]
            if bounds is None:
                limit_summary.append(f"{name}=CONTINUOUS/N/A")
            else:
                lo, hi = bounds
                limit_summary.append(
                    f"{name}=[{lo:+.6f},{hi:+.6f}]rad/"
                    f"[{math.degrees(lo):+.2f},{math.degrees(hi):+.2f}]deg"
                )
        self.get_logger().info(
            "Joint position limits loaded from live robot_description "
            "(same source as ROBOT ARM MONITOR): " + "; ".join(limit_summary)
        )

    def _current_full_joint_map(self, start_state=None):
        message = self._joint_state
        if message is None or self._joint_state_received_at is None or time.monotonic() - self._joint_state_received_at > 0.5:
            message = self.get_stable_joint_state(timeout_sec=5.0)
        if message is None:
            raise RuntimeError("Fresh /joint_states feedback is unavailable.")
        values = {n: float(p) for n, p in zip(message.name, message.position) if math.isfinite(float(p))}
        if start_state is not None:
            if len(start_state.joint_state.name) != len(start_state.joint_state.position):
                raise RuntimeError("Planning start state has mismatched joint arrays.")
            values.update({n: float(p) for n, p in zip(start_state.joint_state.name, start_state.joint_state.position) if math.isfinite(float(p))})
        missing = [n for n in self.expected_joint_names if n not in values]
        if missing:
            raise RuntimeError("Planning start state missing joints: " + ", ".join(missing))
        return values

    def _make_ik_seed_state(self, full_state, arm_seed):
        state = RobotState()
        merged = dict(full_state)
        merged.update(arm_seed)
        state.joint_state.name = list(merged.keys())
        state.joint_state.position = [float(merged[n]) for n in state.joint_state.name]
        if self._joint_state is not None:
            state.joint_state.header = copy.deepcopy(self._joint_state.header)
        state.is_diff = True
        return state

    def _ik_seed_candidates(self, parents, count, rng):
        offsets = (
            (0,0,0,0),(.20,0,0,0),(-.20,0,0,0),(.40,0,0,0),(-.40,0,0,0),
            (0,.20,0,0),(0,-.20,0,0),(0,0,.20,0),(0,0,-.20,0),
            (0,0,0,.20),(0,0,0,-.20)
        )
        # The path beam can contain several histories ending at the same
        # joint configuration. Do not spend all IK attempts perturbing only
        # the first history: deduplicate endpoint states and distribute seeds
        # across up to four distinct predecessor configurations.
        unique_parents, seen = [], set()
        for parent in parents:
            signature = tuple(round(parent["q"][n], 5) for n in self.expected_joint_names)
            if signature in seen:
                continue
            seen.add(signature)
            unique_parents.append(parent)
            if len(unique_parents) >= 4:
                break
        if not unique_parents:
            raise RuntimeError("Cannot generate IK seeds: no predecessor joint states.")
        seeds, parent_ids = [], []
        round_index = 0
        while len(seeds) < count and round_index < len(offsets):
            for pi, parent in enumerate(unique_parents):
                if len(seeds) >= count:
                    break
                seed = dict(parent["q"])
                off = offsets[round_index]
                for ji, delta in zip((6,5,4,3), off):
                    name = self.expected_joint_names[ji]
                    lo, hi = self._joint_position_limits[name]
                    seed[name] = min(hi, max(lo, seed[name] + delta))
                seeds.append(seed)
                parent_ids.append(pi)
            round_index += 1
        while len(seeds) < count:
            pi = len(seeds) % len(unique_parents)
            seed = dict(unique_parents[pi]["q"])
            for name in self.expected_joint_names:
                lo, hi = self._joint_position_limits[name]
                seed[name] = min(hi, max(lo, seed[name] + rng.uniform(-.35,.35)))
            seeds.append(seed)
            parent_ids.append(pi)
        return seeds, parent_ids

    def _request_waypoint_ik(self, pose, seed, full_state, label, diagnostics):
        if not self.ik_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/compute_ik service unavailable.")
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name, ik.ik_link_name = self.group_name, self.tcp_link
        ik.pose_stamped = PoseStamped()
        ik.pose_stamped.header.frame_id = self.base_frame
        ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()
        ik.pose_stamped.pose = self.copy_pose(pose)
        ik.robot_state = self._make_ik_seed_state(full_state, seed)
        ik.avoid_collisions = self.collision_checking_enabled
        ik.timeout = Duration(seconds=.35).to_msg()
        future = self.ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if not future.done():
            diagnostics['service_timeout'] += 1
            return None
        response = future.result()
        if response is None:
            diagnostics['empty_response'] += 1
            return None
        code = int(response.error_code.val)
        if code != 1:
            key = f'error_{code}_{self._moveit_error_name(code)}'
            diagnostics[key] = diagnostics.get(key, 0) + 1
            return None
        joint_state = response.solution.joint_state
        result = dict(zip(joint_state.name, joint_state.position))
        if any(n not in result for n in self.expected_joint_names):
            diagnostics['incomplete_joint_state'] += 1
            return None
        result = {n: float(result[n]) for n in self.expected_joint_names}
        if not all(math.isfinite(v) for v in result.values()):
            diagnostics['non_finite_joint_state'] += 1
            return None
        violations = []
        for n, v in result.items():
            bounds = self._joint_position_limits[n]
            if bounds is None:
                continue
            lo, hi = bounds
            if v < lo-1e-5 or v > hi+1e-5:
                excess = lo-v if v < lo else v-hi
                violations.append({
                    "joint": n,
                    "value_rad": v,
                    "value_deg": math.degrees(v),
                    "lower_rad": lo,
                    "lower_deg": math.degrees(lo),
                    "upper_rad": hi,
                    "upper_deg": math.degrees(hi),
                    "excess_rad": excess,
                    "excess_deg": math.degrees(excess),
                    "side": "below_lower" if v < lo else "above_upper",
                })
        if violations:
            diagnostics['joint_limit_rejection'] += 1
            diagnostics.setdefault('joint_limit_rejection_details', []).append(violations)
            return None
        diagnostics['ik_success'] += 1
        return result

    def _joint_transition_cost(self, first, second):
        cost = 0.0
        for name in self.expected_joint_names:
            lo, hi = self._joint_position_limits[name]
            weight = 1.5 if name == "openarmx_left_joint4" else 1.0
            d = (second[name]-first[name]) / max(hi-lo, 1e-6)
            cost += weight*d*d
        return cost

    def _joint_continuity_penalty(
        self, history, current, candidate, segment_dt
    ):
        """Score IK candidates over a jump-sized, multi-waypoint repair horizon."""
        if len(history) < 2:
            return 0.0, 1
        cost = 0.0
        dt = max(float(segment_dt), 1e-4)
        max_window = 1
        for name in self.expected_joint_names:
            velocity_limit = max(
                float(self._joint_velocity_limits[name]) * self.velocity_scale, 1e-6
            )
            allowed_delta = max(velocity_limit * dt, 1e-4)
            next_delta = candidate[name] - current[name]
            ratio = abs(next_delta) / allowed_delta

            # Expand the repair horizon aggressively with jump magnitude.
            # Large discontinuities influence a broad neighborhood.
            window = min(
                64,
                max(8, int(math.ceil(8.0 + max(0.0, ratio - 1.0) * 4.0)))
            )
            max_window = max(max_window, window)
            prior = history[-(window + 1):]
            prior_deltas = [
                prior[index][name] - prior[index - 1][name]
                for index in range(1, len(prior))
            ]
            if prior_deltas:
                weights = list(range(1, len(prior_deltas) + 1))
                reference_delta = sum(
                    delta * weight for delta, weight in zip(prior_deltas, weights)
                ) / float(sum(weights))
                trend_error = (next_delta - reference_delta) / allowed_delta
                cost += 12.0 * trend_error * trend_error
                if len(prior_deltas) >= 2:
                    recent_acceleration = prior_deltas[-1] - prior_deltas[-2]
                    candidate_acceleration = next_delta - prior_deltas[-1]
                    acceleration_error = (
                        candidate_acceleration - recent_acceleration
                    ) / allowed_delta
                    cost += 6.0 * acceleration_error * acceleration_error

            # Penalize local joint-speed demand above the requested TCP-speed
            # budget; the final retiming check remains the hard safety gate.
            cost += 40.0 * max(0.0, ratio - 1.0) ** 2
        return cost, max_window

    @staticmethod
    def _tcp_translation_distance(first, second):
        dx = second.position.x - first.position.x
        dy = second.position.y - first.position.y
        dz = second.position.z - first.position.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _solve_continuous_ik_paths(
        self, waypoints, start_state, label, max_paths=5,
        terminal_joint_state=None
    ):
        self._load_joint_limits_for_spline()
        full_state = self._current_full_joint_map(start_state)
        start_q = {n: full_state[n] for n in self.expected_joint_names}
        start_pose = self._get_tcp_fk(start_state or RobotState(), f"{label} continuity start FK")
        previous_pose = start_pose
        parents = [{"q": start_q, "history": [start_q], "cost": 0.0, "parent": -1}]
        layers = []
        rng = random.Random(20261216 + len(waypoints))
        for wi, pose in enumerate(waypoints):
            seeds, _ = self._ik_seed_candidates(parents, 16, rng)
            solutions = []
            ik_diagnostics = {
                'service_timeout': 0, 'empty_response': 0,
                'incomplete_joint_state': 0, 'non_finite_joint_state': 0,
                'joint_limit_rejection': 0, 'ik_success': 0,
                'joint_limit_rejection_details': [],
            }
            if terminal_joint_state is not None and wi == len(waypoints) - 1:
                # End the local repair at the exact original right-anchor
                # joint state, rather than merely scoring a nearby IK result.
                solutions = [{
                    name: float(terminal_joint_state[name])
                    for name in self.expected_joint_names
                }]
            else:
                for seed in seeds:
                    solution = self._request_waypoint_ik(
                        pose, seed, full_state, label, ik_diagnostics
                    )
                    if solution is None:
                        continue
                    if any(max(abs(solution[n]-c[n]) for n in self.expected_joint_names) < .015 for c in solutions):
                        continue
                    solutions.append(solution)
            if not solutions:
                detail_rows = ik_diagnostics.get('joint_limit_rejection_details', [])
                counters = {
                    key: value for key, value in ik_diagnostics.items()
                    if key != 'joint_limit_rejection_details'
                }
                summary = ', '.join(
                    f'{key}={value}' for key, value in sorted(counters.items())
                )
                if detail_rows:
                    detail_text = json.dumps(detail_rows, sort_keys=True)
                    summary += f"; joint_limit_rejection_details={detail_text}"
                self.get_logger().error(
                    f'{label}: IK failure diagnostics at TCP waypoint '
                    f'{wi+1}/{len(waypoints)}: {summary}'
                )
                raise RuntimeError(
                    f"No collision-checked IK solution at TCP waypoint {wi+1}/{len(waypoints)} "
                    f"after {len(seeds)} seed attempts; diagnostics: {summary}"
                )

            # Score IK candidates using the preceding joint step and the
            # TCP-speed-derived allowable joint displacement. This favors a
            # continuous branch before the trajectory reaches spline retiming.
            tcp_distance = (
                self._tcp_translation_distance(previous_pose, pose)
                if previous_pose is not None else 0.0
            )
            candidates = []
            rejected_velocity_transitions = 0
            limiting_transition = None
            tcp_segment_dt = max(
                float(tcp_distance) / max(self.tcp_speed, 1e-6), 1e-4
            )
            for solution in solutions:
                for parent_index, parent in enumerate(parents):
                    # Translation must retain the configured TCP speed. A
                    # rotation-only segment has no translational distance, so
                    # allocate enough time for its joint motion instead of
                    # treating it as a 0.1 ms TCP segment.
                    segment_dt = tcp_segment_dt
                    worst_ratio = 0.0
                    worst_joint = ""
                    worst_speed = 0.0
                    worst_limit = 0.0
                    required_joint_dt = 0.0
                    for name in self.expected_joint_names:
                        allowed_speed = max(
                            float(self._joint_velocity_limits[name])
                            * self.velocity_scale, 1e-6
                        )
                        joint_delta = abs(solution[name] - parent["q"][name])
                        required_joint_dt = max(
                            required_joint_dt, joint_delta / allowed_speed
                        )
                    if float(tcp_distance) <= 1e-6:
                        segment_dt = max(required_joint_dt, 1e-4)
                    for name in self.expected_joint_names:
                        measured_speed = abs(
                            solution[name] - parent["q"][name]
                        ) / segment_dt
                        allowed_speed = max(
                            float(self._joint_velocity_limits[name])
                            * self.velocity_scale, 1e-6
                        )
                        ratio = measured_speed / allowed_speed
                        if ratio > worst_ratio:
                            worst_ratio = ratio
                            worst_joint = name
                            worst_speed = measured_speed
                            worst_limit = allowed_speed
                    if worst_ratio > 1.000001:
                        rejected_velocity_transitions += 1
                        if limiting_transition is None or worst_ratio > limiting_transition[0]:
                            limiting_transition = (
                                worst_ratio, worst_joint, worst_speed, worst_limit
                            )
                        continue

                    transition = self._joint_transition_cost(parent["q"], solution)
                    continuity, repair_window = self._joint_continuity_penalty(
                        parent["history"], parent["q"], solution, segment_dt
                    )
                    candidates.append({
                        "q": solution,
                        "history": (parent["history"] + [solution])[-97:],
                        "repair_window": repair_window,
                        "cost": parent["cost"] + transition + continuity,
                        "parent": parent_index,
                    })
            if not candidates:
                detail = ""
                if limiting_transition is not None:
                    ratio, joint, measured, limit = limiting_transition
                    detail = (
                        f"; worst rejected transition={joint} "
                        f"{measured:.6f}/{limit:.6f} rad/s ({ratio:.3f}x)"
                    )
                self.get_logger().error(
                    f"{label}: no TCP-speed-feasible IK transition at waypoint "
                    f"{wi+1}/{len(waypoints)}; rejected_transitions="
                    f"{rejected_velocity_transitions}; tcp_distance={tcp_distance:.12g} m; "
                    f"segment_dt={segment_dt:.9g} s{detail}"
                )
                raise RuntimeError(
                    f"No IK branch can reach waypoint {wi+1}/{len(waypoints)} "
                    f"within the requested TCP speed and joint velocity limits"
                    f"{detail}."
                )
            candidates.sort(key=lambda c: c["cost"])

            # Keep the IK search beam diverse by its current joint solution.
            # Without endpoint diversity, several low-cost histories ending at
            # the same IK solution can occupy the whole beam and discard other
            # valid branches before their future continuity becomes observable.
            parents = []
            endpoint_counts = {}
            endpoint_signatures = set()
            for candidate in candidates:
                signature = tuple(
                    round(candidate["q"][name], 3)
                    for name in self.expected_joint_names
                )
                endpoint_signatures.add(signature)
                endpoint_history_limit = (
                    max_paths
                    if terminal_joint_state is not None and wi == len(waypoints) - 1
                    else 2
                )
                if endpoint_counts.get(signature, 0) >= endpoint_history_limit:
                    continue
                endpoint_counts[signature] = endpoint_counts.get(signature, 0) + 1
                parents.append(candidate)
                if len(parents) >= max_paths:
                    break

            layers.append(parents)
            previous_pose = pose
            self.get_logger().info(
                f"{label}: IK waypoint {wi+1}/{len(waypoints)}; "
                f"{len(solutions)} distinct IK solutions, "
                f"{len(endpoint_signatures)} endpoint branches available, "
                f"{len(parents)} diverse path histories retained; "
                f"adaptive_continuity_window={candidates[0]['repair_window']} preceding intervals (max 96); "
                f"continuity-aware best cumulative cost={candidates[0]['cost']:.6f}."
            )

        paths, seen = [], set()
        final_layer = layers[-1] if layers else []
        for final_index in range(len(final_layer)):
            selected, selected_index = [], final_index
            for layer in reversed(layers):
                item = layer[selected_index]
                selected.append(item)
                selected_index = item["parent"]
            selected.reverse()
            path = [start_q] + [item["q"] for item in selected]
            signature = tuple(
                round(q[n], 5) for q in path for n in self.expected_joint_names
            )
            if signature not in seen:
                seen.add(signature)
                paths.append((final_layer[final_index]["cost"], path))
        paths.sort(key=lambda item: item[0])
        if not paths:
            raise RuntimeError("No complete IK path could be reconstructed.")
        self.get_logger().info(
            f"{label}: prepared {len(paths)} complete IK path candidate(s) for spline validation."
        )
        return [path for _, path in paths], full_state

    @staticmethod
    def _hermite_sample(q0, q1, m0, m1, duration, u):
        u2, u3 = u*u, u*u*u
        h00, h10, h01, h11 = 2*u3-3*u2+1, u3-2*u2+u, -2*u3+3*u2, u3-u2
        dh00, dh10, dh01, dh11 = (6*u2-6*u)/duration, 3*u2-4*u+1, (-6*u2+6*u)/duration, 3*u2-2*u
        ddh00, ddh10, ddh01, ddh11 = (12*u-6)/(duration*duration), (6*u-4)/duration, (-12*u+6)/(duration*duration), (6*u-2)/duration
        p, v, a = [], [], []
        for i in range(len(q0)):
            p.append(h00*q0[i]+h10*duration*m0[i]+h01*q1[i]+h11*duration*m1[i])
            v.append(dh00*q0[i]+dh10*m0[i]+dh01*q1[i]+dh11*m1[i])
            a.append(ddh00*q0[i]+ddh10*m0[i]+ddh01*q1[i]+ddh11*m1[i])
        return p, v, a

    def _spline_parameters(self, joint_path):
        if not 0.0 < self.velocity_scale <= 1.0 or not 0.0 < self.acceleration_scale <= 1.0:
            raise RuntimeError("Velocity and acceleration scales must both be in (0, 1].")
        names = self.expected_joint_names
        # Use a neutral seed time axis for PCHIP shape construction.
        # The complete trajectory is retimed globally after all segments are joined.
        times = [0.0]
        for _ in range(len(joint_path) - 1):
            times.append(times[-1] + 0.05)
        rows = [[q[n] for n in names] for q in joint_path]

        tangents = [[0.0] * len(names) for _ in rows]
        for j in range(len(names)):
            secants = [
                (rows[i + 1][j] - rows[i][j]) / (times[i + 1] - times[i])
                for i in range(len(rows) - 1)
            ]
            for i in range(1, len(rows) - 1):
                d_prev, d_next = secants[i - 1], secants[i]
                if d_prev == 0.0 or d_next == 0.0 or d_prev * d_next <= 0.0:
                    tangents[i][j] = 0.0
                    continue
                h_prev = times[i] - times[i - 1]
                h_next = times[i + 1] - times[i]
                w1 = 2.0 * h_next + h_prev
                w2 = h_next + 2.0 * h_prev
                tangents[i][j] = (w1 + w2) / (w1 / d_prev + w2 / d_next)
        return times, rows, tangents

    def _check_spline_collision(self, times, rows, tangents, full_state, label, global_start_wp=0):
        if not self.collision_checking_enabled:
            return
        if not self.state_validity_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/check_state_validity unavailable; collision checking cannot be preserved.")
        for seg in range(len(rows)-1):
            dt = times[seg+1]-times[seg]
            for k in range(11):
                q, _, _ = self._hermite_sample(rows[seg],rows[seg+1],tangents[seg],tangents[seg+1],dt,k/10)
                req = GetStateValidity.Request()
                req.group_name = self.group_name
                state = RobotState()
                merged = dict(full_state)
                merged.update(dict(zip(self.expected_joint_names,q)))
                state.joint_state.name = list(merged.keys())
                state.joint_state.position = [float(merged[n]) for n in state.joint_state.name]
                state.is_diff = True
                req.robot_state = state
                future = self.state_validity_client.call_async(req)
                rclpy.spin_until_future_complete(self,future,timeout_sec=3.0)
                if not future.done() or future.result() is None:
                    raise RuntimeError(f"Collision validation timed out at spline segment {seg+1}.")
                response = future.result()
                if not response.valid:
                    if seg == 0:
                        waypoint_range = f"current start -> densified TCP waypoint {global_start_wp+1}"
                    else:
                        waypoint_range = f"densified TCP waypoint {global_start_wp+seg} -> densified TCP waypoint {global_start_wp+seg+1}"
                    joint_angles = ", ".join(
                        f"{name}={value:.4f} rad ({math.degrees(value):.2f} deg)"
                        for name, value in zip(self.expected_joint_names, q)
                    )
                    contacts = []
                    for contact in getattr(response, "contacts", []) or []:
                        body1 = getattr(contact, "contact_body_1", "")
                        body2 = getattr(contact, "contact_body_2", "")
                        if body1 or body2:
                            pair = f"{body1} <-> {body2}"
                            if pair not in contacts:
                                contacts.append(pair)
                    contact_text = (
                        "; contact pair(s): " + ", ".join(contacts[:5])
                        if contacts else "; contact pair details unavailable from /check_state_validity"
                    )
                    raise RuntimeError(
                        f"Joint spline collision: {waypoint_range}; "
                        f"segment {seg+1}, sample {k+1}/11 (u={k/10:.2f})"
                        f"{contact_text}; joints: {joint_angles}."
                    )

    def _build_joint_spline_trajectory(self, joint_path, full_state, label, global_start_wp=0):
        if len(joint_path) < 2:
            raise RuntimeError("Joint path must contain at least a start and target.")
        times, rows, tangents = self._spline_parameters(joint_path)
        names = self.expected_joint_names
        for seg in range(len(rows)-1):
            dt = times[seg+1]-times[seg]
            for k in range(101):
                q, vel, _ = self._hermite_sample(rows[seg],rows[seg+1],tangents[seg],tangents[seg+1],dt,k/100)
                for j,n in enumerate(names):
                    lo, hi = self._joint_position_limits[n]
                    if q[j] < lo-1e-9 or q[j] > hi+1e-9:
                        if seg == 0:
                            waypoint_range = f"current start -> densified TCP waypoint {global_start_wp+1}"
                        else:
                            waypoint_range = f"densified TCP waypoint {global_start_wp+seg} -> densified TCP waypoint {global_start_wp+seg+1}"
                        excess = lo-q[j] if q[j] < lo else q[j]-hi
                        bound = lo if q[j] < lo else hi
                        raise RuntimeError(
                            f"Joint position limit violation: {n}; {waypoint_range}; "
                            f"sample {k+1}/101 (u={k/100:.2f}); "
                            f"angle={q[j]:.6f} rad ({math.degrees(q[j]):.3f} deg); "
                            f"nearest limit={bound:.6f} rad ({math.degrees(bound):.3f} deg); "
                            f"excess={excess:.6f} rad ({math.degrees(excess):.3f} deg)."
                        )
        self._check_spline_collision(times,rows,tangents,full_state,label,global_start_wp)
        trajectory = RobotTrajectory()
        jt = trajectory.joint_trajectory
        jt.joint_names = list(names)
        jt.header.frame_id = self.base_frame
        total = times[-1]
        sample_period = 0.02
        nanoseconds_per_second = 1_000_000_000

        # Merge sample and spline-boundary times at integer-nanosecond precision.
        # This prevents nearly identical float values from becoming duplicate
        # JointTrajectory timestamps after ROS duration conversion.
        sample_times_ns = {
            int(round(sample_period * index * nanoseconds_per_second))
            for index in range(int(total / sample_period) + 1)
        }
        sample_times_ns.update(
            int(round(value * nanoseconds_per_second)) for value in times
        )
        sample_times_ns.add(int(round(total * nanoseconds_per_second)))

        for timestamp_ns in sorted(sample_times_ns):
            t = timestamp_ns / nanoseconds_per_second
            if timestamp_ns >= int(round(total * nanoseconds_per_second)):
                q, v, a = rows[-1], [0.0] * len(names), [0.0] * len(names)
            else:
                seg = 0
                while seg < len(times) - 2 and t > times[seg + 1]:
                    seg += 1
                dt = times[seg + 1] - times[seg]
                u = max(0.0, min(1.0, (t - times[seg]) / dt))
                q, v, a = self._hermite_sample(
                    rows[seg], rows[seg + 1],
                    tangents[seg], tangents[seg + 1], dt, u
                )

            point = JointTrajectoryPoint()
            point.positions = list(q)
            point.velocities = list(v)
            point.accelerations = list(a)
            sec, nsec = divmod(timestamp_ns, nanoseconds_per_second)
            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nsec
            jt.points.append(point)
        if not self.validate_trajectory(trajectory,label):
            raise RuntimeError("Generated joint trajectory failed validation.")
        self.get_logger().info(f"{label}: {len(jt.points)} spline samples, duration={total:.3f}s.")
        return trajectory


    def compute_cartesian_path(self, waypoints, label, start_state=None, global_start_wp=0):
        """Generate a joint-space spline through the supplied TCP target poses."""
        if not waypoints:
            self._emit_status('PLAN_FAIL', f'{label}: no TCP waypoints.')
            return None
        try:
            poses = [self.copy_pose(p) for p in waypoints]
            start_pose = self._get_tcp_fk(
                start_state or RobotState(), f'{label} start FK'
            )
            removed = 0
            if start_pose is not None:
                while poses and self.tcp_poses_match(poses[0], start_pose):
                    poses.pop(0)
                    removed += 1
            if not poses:
                self._emit_status(
                    'WAYPOINTS_ALREADY_SATISFIED',
                    f'{label}: all requested poses already match the start state.'
                )
                return None
            joint_paths, full_state = self._solve_continuous_ik_paths(
                poses, start_state, label
            )
            last_error = None
            repaired_paths = []
            for path_index, joint_path in enumerate(joint_paths, start=1):
                candidate_trajectory = None
                try:
                    candidate_trajectory = self._build_joint_spline_trajectory(
                        joint_path, full_state, label,
                        global_start_wp=global_start_wp + removed
                    )
                    trajectory = self._retime_trajectory_for_tcp_speed(
                        candidate_trajectory,
                        f'{label} IK candidate {path_index}/{len(joint_paths)}'
                    )
                    self.get_logger().info(
                        f'{label}: accepted speed-feasible IK path candidate '
                        f'{path_index}/{len(joint_paths)} at {self.tcp_speed:.3f} m/s.'
                    )
                    self.get_logger().info(
                        f'{label}: solved {len(poses)} original TCP targets; '
                        f'removed {removed} already-satisfied leading target(s).'
                    )
                    return trajectory
                except Exception as path_error:
                    last_error = path_error
                    self.get_logger().warning(
                        f'{label}: IK path candidate {path_index}/{len(joint_paths)} '
                        f'rejected by spline/speed validation: {path_error}'
                    )
                    repaired_paths.append((joint_path, str(path_error), candidate_trajectory))

            # Re-search around the original TCP waypoint corresponding to the
            # actual limiting spline sample. The sample index is not a waypoint
            # index: map it through the pre-retiming spline timestamp instead
            # of proportionally scaling one index space into the other.
            if repaired_paths:
                source_path, failure_text, failed_trajectory = repaired_paths[0]
                dominant_match = re.search(
                    r'Dominant constraint=[^,;]+?@(\d+),\s*ratio=([0-9.]+)x',
                    failure_text, re.IGNORECASE
                )
                point_match = dominant_match or re.search(
                    r'joint_(?:acceleration|velocity)\s+[^@]+@point(\d+).*?ratio=([0-9.]+)x',
                    failure_text, re.IGNORECASE
                )
                if point_match and failed_trajectory is not None:
                    sample_number = int(point_match.group(1))
                    sample_index = max(0, min(
                        len(failed_trajectory.joint_trajectory.points) - 1,
                        sample_number - 1
                    ))
                    sample_point = failed_trajectory.joint_trajectory.points[sample_index]
                    sample_time = (
                        float(sample_point.time_from_start.sec)
                        + float(sample_point.time_from_start.nanosec) * 1e-9
                    )
                    # _spline_parameters uses 0.05 s between original IK
                    # waypoints; the timestamp identifies the actual segment.
                    center = int(math.floor(sample_time / 0.05 + 1e-9))
                    center = max(0, min(len(poses) - 1, center))
                    violation_ratio = float(point_match.group(2))
                else:
                    center = max(0, min(len(poses) - 1, len(poses) // 2))
                    violation_ratio = 2.0
                half_window = min(
                    32, max(24, int(math.ceil(24.0 + max(0.0, violation_ratio - 1.0) * 8.0)))
                )
                left = max(0, center - half_window)
                right = min(len(poses) - 1, center + half_window)
                if right - left >= 2:
                    self.get_logger().warning(
                        f'{label}: launching local IK re-search; center_waypoint={center+1}, '
                        f'window={left+1}..{right+1}, width={right-left+1}, '
                        f'violation_ratio={violation_ratio:.3f}x, fixed_outer_anchors=True.'
                    )
                    anchor_index = max(0, left)
                    anchor_q = source_path[anchor_index]
                    repair_state = copy.deepcopy(start_state) if start_state is not None else RobotState()
                    merged_state = dict(full_state)
                    merged_state.update(anchor_q)
                    repair_state.joint_state.name = list(merged_state)
                    repair_state.joint_state.position = [float(merged_state[n]) for n in merged_state]
                    repair_state.is_diff = True
                    try:
                        right_anchor = source_path[right+1]
                        local_paths, local_full_state = self._solve_continuous_ik_paths(
                            poses[left:right+1], repair_state,
                            f'{label} local repair {left+1}-{right}',
                            max_paths=5, terminal_joint_state=right_anchor
                        )
                        feasible_repairs = []
                        repair_failures = []
                        for local_index, local_path in enumerate(local_paths, start=1):
                            if len(local_path) != right - left + 2:
                                repair_failures.append(
                                    f'candidate {local_index}: unexpected path length {len(local_path)}'
                                )
                                continue
                            spliced = (
                                source_path[:left+1]
                                + local_path[1:-1]
                                + source_path[right+1:]
                            )
                            if len(spliced) != len(source_path):
                                repair_failures.append(
                                    f'candidate {local_index}: splice length mismatch'
                                )
                                continue
                            endpoint_cost = self._joint_transition_cost(
                                local_path[-1], right_anchor
                            )
                            try:
                                repaired_trajectory = self._build_joint_spline_trajectory(
                                    spliced, full_state,
                                    f'{label} repaired candidate {local_index}',
                                    global_start_wp=global_start_wp + removed
                                )
                                repaired_trajectory = self._retime_trajectory_for_tcp_speed(
                                    repaired_trajectory,
                                    f'{label} local IK repair candidate {local_index}'
                                )
                                feasible_repairs.append(
                                    (endpoint_cost, local_index, repaired_trajectory)
                                )
                                self.get_logger().info(
                                    f'{label}: local IK repair candidate {local_index}/'
                                    f'{len(local_paths)} passed spline, TCP-speed, and joint-limit validation; '
                                    f'right_anchor_cost={endpoint_cost:.6f}.'
                                )
                            except Exception as candidate_error:
                                repair_failures.append(
                                    f'candidate {local_index}: {candidate_error}'
                                )
                        if feasible_repairs:
                            feasible_repairs.sort(key=lambda item: item[0])
                            best_anchor_cost, best_index, repaired_trajectory = feasible_repairs[0]
                            self.get_logger().info(
                                f'{label}: local IK re-search accepted candidate {best_index}/'
                                f'{len(local_paths)}; window={left+1}..{right+1}, '
                                f'right_anchor_cost={best_anchor_cost:.6f}.'
                            )
                            return repaired_trajectory
                        if repair_failures:
                            self.get_logger().warning(
                                f'{label}: all {len(local_paths)} local IK repair candidates '
                                f'failed validation: ' + ' | '.join(repair_failures[:6])
                            )
                    except Exception as repair_error:
                        self.get_logger().warning(
                            f'{label}: broad local IK re-search did not satisfy all '
                            f'joint limits: {repair_error}'
                        )
            raise RuntimeError(
                f"All {len(joint_paths)} IK path candidate(s) and broad local IK re-search "
                f"failed joint-spline validation. Last failure: {last_error}"
            )
        except Exception as error:
            self._emit_status('PLAN_FAIL', f'{label}: {error}')
            self.get_logger().error(
                f'{label}: IK joint-spline planning failed: {error}'
            )
            return None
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
    ):
        self.get_logger().info(f'Executing trajectory: {label}')

        if not self.execute_client.wait_for_server(timeout_sec=10.0):
            self._emit_status(
                'EXEC_FAIL',
                f'{label}: /execute_trajectory server unavailable.'
            )
            self.get_logger().error('/execute_trajectory server unavailable.')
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

    def move_to_pose(self, target_pose, label):
        trajectory = self.compute_pose_goal_plan(target_pose, label)
        if trajectory is None:
            return False
        return self.execute_trajectory(trajectory, label)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    def _record_conveyor_pose_event(
        self, event_name, target_pose, actual_pose,
        position_error, orientation_error, label,
    ):
        event_path = os.environ.get("OPENARMX_CONVEYOR_EVENT_LOG")
        if not event_path:
            return

        payload = {
            "event": str(event_name),
            "wall_time_unix": time.time(),
            "monotonic_seconds": time.monotonic(),
            "trajectory_label": str(label),
            "tcp_pose_verified": True,
            "target_position_m": [
                float(target_pose.position.x),
                float(target_pose.position.y),
                float(target_pose.position.z),
            ],
            "actual_position_m": [
                float(actual_pose.position.x),
                float(actual_pose.position.y),
                float(actual_pose.position.z),
            ],
            "target_orientation_xyzw": [
                float(target_pose.orientation.x),
                float(target_pose.orientation.y),
                float(target_pose.orientation.z),
                float(target_pose.orientation.w),
            ],
            "actual_orientation_xyzw": [
                float(actual_pose.orientation.x),
                float(actual_pose.orientation.y),                float(actual_pose.orientation.z),
                float(actual_pose.orientation.w),
            ],
            "position_error_mm": float(position_error * 1000.0),
            "orientation_error_deg": float(math.degrees(orientation_error)),
        }
        try:
            with open(event_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, sort_keys=True) + "\n")
                stream.flush()
        except OSError as error:
            self.get_logger().error(
                f"Could not write conveyor measurement event: {error}"
            )

    def verify_pose(self, target_pose, label, measurement_event=None):
        self.get_logger().info(f'Verifying TCP pose: {label}')
        current_pose = self.get_current_tcp_pose()
        if current_pose is None:
            self._emit_status(
                'VERIFY_FAIL',
                f'{label}: could not obtain current TCP pose. '
                f'TF {self.base_frame} -> {self.tcp_link} unavailable.'
            )
            self.get_logger().error(
                f'{label}: could not obtain current TCP pose.'
            )
            return False

        dx = current_pose.position.x - target_pose.position.x
        dy = current_pose.position.y - target_pose.position.y
        dz = current_pose.position.z - target_pose.position.z
        position_error = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_error = self.quaternion_difference(
            current_pose.orientation, target_pose.orientation
        )

        self.get_logger().info(
            f'{label}: position error={position_error * 1000.0:.2f} mm'
        )
        self.get_logger().info(
            f'{label}: orientation error={math.degrees(orientation_error):.3f} deg'
        )

        if position_error > self.verify_position_tolerance:
            self._emit_status(
                'VERIFY_FAIL',
                f'{label}: position error {position_error * 1000.0:.2f} mm '
                f'exceeds tolerance '
                f'{self.verify_position_tolerance * 1000.0:.2f} mm.'
            )
            self.get_logger().error(f'{label}: position verification failed.')
            return False
        if orientation_error > self.verify_orientation_tolerance:
            self._emit_status(
                'VERIFY_FAIL',
                f'{label}: orientation error '
                f'{math.degrees(orientation_error):.3f} deg '
                f'exceeds tolerance '
                f'{math.degrees(self.verify_orientation_tolerance):.3f} deg.'
            )
            self.get_logger().error(
                f'{label}: orientation verification failed.'
            )
            return False

        self.get_logger().info(f'{label}: pose verification passed.')
        if measurement_event:
            self._record_conveyor_pose_event(
                measurement_event,
                target_pose,
                current_pose,
                position_error,
                orientation_error,
                label,
            )
            self._emit_status(
                measurement_event,
                f'{measurement_event}: TCP reached and verified at the CSV waypoint.',
            )
        return True

    def trajectory_end_state(self, trajectory, label):
        """Build an explicit planning start state from a trajectory endpoint."""
        joint_trajectory = trajectory.joint_trajectory
        if not joint_trajectory.points:
            self.get_logger().error(f'{label}: cannot derive state from an empty trajectory.')
            return None

        joint_names = list(joint_trajectory.joint_names)
        positions = list(joint_trajectory.points[-1].positions)
        if joint_names != self.expected_joint_names or len(positions) != len(joint_names):
            self.get_logger().error(
                f'{label}: trajectory endpoint does not contain the expected seven joints.'
            )
            return None
        if not all(math.isfinite(float(value)) for value in positions):
            self.get_logger().error(f'{label}: trajectory endpoint contains non-finite positions.')
            return None

        state = RobotState()
        state.joint_state.name = joint_names
        state.joint_state.position = [float(value) for value in positions]
        state.is_diff = True
        return state


    # ------------------------------------------------------------------
    # Forward kinematics and joint-state planning helpers
    # ------------------------------------------------------------------
    def _get_tcp_fk(self, state, label):
        if not self.fk_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error(
                f'{label}: /compute_fk service unavailable.'
            )
            return None

        request = GetPositionFK.Request()
        request.header.frame_id = self.base_frame
        request.header.stamp = self.get_clock().now().to_msg()
        request.fk_link_names = [self.tcp_link]
        request.robot_state = state

        future = self.fk_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        if not future.done():
            self.get_logger().error(f'{label}: forward-kinematics request timed out.')
            return None

        response = future.result()
        if (
            response is None
            or response.error_code.val != 1
            or not response.pose_stamped
        ):
            code = (
                int(response.error_code.val)
                if response is not None else None
            )
            self.get_logger().error(
                f'{label}: forward kinematics failed; error_code={code}.'
            )
            return None
        return response.pose_stamped[0].pose

    def _retime_movegroup_locally(self, trajectory, label):
        """Locally stretch MoveGroup intervals that violate joint dynamic limits."""
        jt = trajectory.joint_trajectory
        names = self.expected_joint_names
        if len(jt.points) < 2 or list(jt.joint_names) != names:
            raise RuntimeError(f"{label}: invalid MoveGroup trajectory structure.")
        self._load_joint_limits_for_spline()
        velocity_limits = {
            name: float(self._joint_velocity_limits[name]) * self.velocity_scale
            for name in names
        }
        acceleration_limits = {
            name: float(self.joint_acceleration_limits[name]) * self.acceleration_scale
            for name in names
        }
        jerk_limits = {name: float(self.joint_jerk_limits[name]) for name in names}
        points = jt.points
        rows = [[float(v) for v in point.positions] for point in points]
        if any(len(row) != len(names) or not all(math.isfinite(v) for v in row) for row in rows):
            raise RuntimeError(f"{label}: invalid joint positions.")
        original_times = [
            point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            for point in points
        ]
        intervals = [
            max(original_times[i + 1] - original_times[i], 1e-4)
            for i in range(len(points) - 1)
        ]

        def calculate():
            velocities = [[0.0] * len(names) for _ in rows]
            accelerations = [[0.0] * len(names) for _ in rows]
            segment_velocities = []
            for i, dt in enumerate(intervals):
                segment_velocities.append([
                    (rows[i + 1][j] - rows[i][j]) / dt for j in range(len(names))
                ])
            for i in range(1, len(rows) - 1):
                left_dt, right_dt = intervals[i - 1], intervals[i]
                span = left_dt + right_dt
                for j in range(len(names)):
                    vl = segment_velocities[i - 1][j]
                    vr = segment_velocities[i][j]
                    velocities[i][j] = (
                        (rows[i + 1][j] - rows[i - 1][j]) / span
                    )
                    accelerations[i][j] = 2.0 * (vr - vl) / span
            return velocities, accelerations, segment_velocities

        limiting = None
        for _ in range(160):
            velocities, accelerations, segment_velocities = calculate()
            factors = [1.0] * len(intervals)
            limiting = None

            for i, segment in enumerate(segment_velocities):
                for j, name in enumerate(names):
                    measured = abs(segment[j])
                    ratio = measured / velocity_limits[name]
                    if ratio > 1.000001:
                        factors[i] = max(factors[i], ratio * 1.002)
                        if limiting is None or ratio > limiting[0]:
                            limiting = (ratio, "velocity", name, i, measured, velocity_limits[name])

            for i in range(1, len(rows) - 1):
                span = intervals[i - 1] + intervals[i]
                for j, name in enumerate(names):
                    measured = abs(accelerations[i][j])
                    ratio = measured / acceleration_limits[name]
                    if ratio > 1.000001:
                        factor = math.sqrt(ratio * 1.002)
                        factors[i - 1] = max(factors[i - 1], factor)
                        factors[i] = max(factors[i], factor)
                        if limiting is None or ratio > limiting[0]:
                            limiting = (ratio, "acceleration", name, i, measured, acceleration_limits[name])

            previous_acceleration = [0.0] * len(names)
            previous_dt = intervals[0]
            for i in range(1, len(rows) - 1):
                dt = max(0.5 * (intervals[i - 1] + intervals[i]), 1e-6)
                for j, name in enumerate(names):
                    jerk = abs(accelerations[i][j] - previous_acceleration[j]) / dt
                    ratio = jerk / jerk_limits[name]
                    if ratio > 1.000001:
                        factor = (ratio * 1.002) ** (1.0 / 3.0)
                        for k in range(max(0, i - 2), min(len(intervals), i + 1)):
                            factors[k] = max(factors[k], factor)
                        if limiting is None or ratio > limiting[0]:
                            limiting = (ratio, "jerk", name, i, jerk, jerk_limits[name])
                previous_acceleration = accelerations[i]
                previous_dt = dt

            if max(factors, default=1.0) <= 1.000001:
                break
            intervals = [dt * factor for dt, factor in zip(intervals, factors)]
        else:
            raise RuntimeError(f"{label}: local dynamic-limit retiming did not converge.")

        velocities, accelerations, segment_velocities = calculate()
        max_v = (0.0, "", -1, 0.0, 0.0)
        max_a = (0.0, "", -1, 0.0, 0.0)
        max_j = (0.0, "", -1, 0.0, 0.0)
        previous_acceleration = [0.0] * len(names)
        for i, dt in enumerate(intervals):
            for j, name in enumerate(names):
                value = abs(segment_velocities[i][j])
                if value / velocity_limits[name] > max_v[0]:
                    max_v = (value / velocity_limits[name], name, i + 1, value, velocity_limits[name])
        for i in range(1, len(rows) - 1):
            dt = max(0.5 * (intervals[i - 1] + intervals[i]), 1e-6)
            for j, name in enumerate(names):
                value = abs(accelerations[i][j])
                if value / acceleration_limits[name] > max_a[0]:
                    max_a = (value / acceleration_limits[name], name, i + 1, value, acceleration_limits[name])
                jerk = abs(accelerations[i][j] - previous_acceleration[j]) / dt
                if jerk / jerk_limits[name] > max_j[0]:
                    max_j = (jerk / jerk_limits[name], name, i + 1, jerk, jerk_limits[name])
            previous_acceleration = accelerations[i]

        times = [0.0]
        for dt in intervals:
            times.append(times[-1] + dt)
        for i, point in enumerate(points):
            point.velocities = list(velocities[i])
            point.accelerations = list(accelerations[i])
            timestamp_ns = int(round(times[i] * 1e9))
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(timestamp_ns, 1_000_000_000)

        original_duration = max(original_times[-1] - original_times[0], 1e-9)
        self.get_logger().info(
            f"{label}: MOVEGROUP_LOCAL_RETIME duration={times[-1]:.3f}s "
            f"(original={original_duration:.3f}s); "
            f"max_joint_velocity={max_v[3]:.6f}/{max_v[4]:.6f} rad/s "
            f"({max_v[1]}, segment={max_v[2]}); "
            f"max_joint_acceleration={max_a[3]:.6f}/{max_a[4]:.6f} rad/s^2 "
            f"({max_a[1]}, point={max_a[2]}); "
            f"max_joint_jerk={max_j[3]:.6f}/{max_j[4]:.6f} rad/s^3 "
            f"({max_j[1]}, point={max_j[2]})."
        )
        if limiting is not None:
            _, kind, joint, point_index, measured, limit = limiting
            self.get_logger().info(
                f"{label}: LOCAL_LIMIT_CAUSE constraint={kind}; joint={joint}; "
                f"point/segment={point_index}; measured={measured:.6f}; "
                f"limit={limit:.6f}; only adjacent interval durations were increased."
            )
        if not self.validate_trajectory(trajectory, label):
            raise RuntimeError(f"{label}: locally retimed MoveGroup trajectory failed validation.")
        return trajectory

    def _combine_planned_trajectories(self, plan_queue, label):
        """Join segments while preserving each segment's independently retimed timeline."""
        motion_items = [
            item for item in plan_queue
            if item.get('kind') in ('approach', 'group', 'transition')
        ]
        if not motion_items:
            raise RuntimeError(f"{label}: no planned motion segments are available.")

        state = self.get_stable_joint_state(timeout_sec=5.0)
        if state is None or len(state.name) != len(state.position):
            raise RuntimeError(f"{label}: fresh measured joint feedback is unavailable.")
        measured = dict(zip(state.name, state.position))
        missing = [name for name in self.expected_joint_names if name not in measured]
        if missing:
            raise RuntimeError(f"{label}: measured state is missing " + ", ".join(missing))

        combined = RobotTrajectory()
        combined.joint_trajectory.joint_names = list(self.expected_joint_names)
        combined.joint_trajectory.header.frame_id = self.base_frame
        first = JointTrajectoryPoint()
        first.positions = [float(measured[name]) for name in self.expected_joint_names]
        first.velocities = [0.0] * len(self.expected_joint_names)
        first.accelerations = [0.0] * len(self.expected_joint_names)
        combined.joint_trajectory.points.append(first)
        previous = list(first.positions)
        elapsed = 0.0

        for item in motion_items:
            source = item['trajectory'].joint_trajectory
            if list(source.joint_names) != self.expected_joint_names or len(source.points) < 2:
                raise RuntimeError(f"{label}: {item['label']} has invalid joint names or insufficient points.")
            source_times = [
                p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                for p in source.points
            ]
            if any(source_times[i + 1] <= source_times[i] for i in range(len(source_times) - 1)):
                raise RuntimeError(f"{label}: {item['label']} has non-increasing segment times.")
            start = [float(v) for v in source.points[0].positions]
            gap = max(abs(start[i] - previous[i]) for i in range(len(previous)))
            if gap > 0.05:
                raise RuntimeError(
                    f"{label}: discontinuity before {item['label']}; "
                    f"maximum joint gap={gap:.6f} rad."
                )
            source_origin = source_times[0]
            for point_index, source_point in enumerate(source.points):
                positions = [float(v) for v in source_point.positions]
                if len(positions) != len(previous) or not all(math.isfinite(v) for v in positions):
                    raise RuntimeError(
                        f"{label}: invalid joint positions in {item['label']} "
                        f"at point {point_index + 1}."
                    )
                if point_index == 0 and max(
                    abs(positions[i] - previous[i]) for i in range(len(previous))
                ) <= 1e-8:
                    continue
                if point_index == 0:
                    raise RuntimeError(
                        f"{label}: segment start mismatch in {item['label']} "
                        f"({gap:.6f} rad); cannot preserve segment timing safely."
                    )
                point = JointTrajectoryPoint()
                point.positions = positions
                point.velocities = list(source_point.velocities) if source_point.velocities else [0.0] * len(previous)
                point.accelerations = list(source_point.accelerations) if source_point.accelerations else [0.0] * len(previous)
                timestamp_ns = int(round((elapsed + source_times[point_index] - source_origin) * 1e9))
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(timestamp_ns, 1_000_000_000)
                combined.joint_trajectory.points.append(point)
                previous = positions
            elapsed += source_times[-1] - source_origin

        if len(combined.joint_trajectory.points) < 2:
            raise RuntimeError(f"{label}: combined trajectory has fewer than two points.")
        self.get_logger().info(
            f"{label}: combined {len(motion_items)} preplanned segments "
            f"without changing their individual timing; duration={elapsed:.3f}s; "
            f"points={len(combined.joint_trajectory.points)}."
        )
        return combined

    def _retime_trajectory_for_tcp_speed(self, trajectory, label):
        """Apply one uniform time scale to the complete joint trajectory."""
        jt = trajectory.joint_trajectory
        names = self.expected_joint_names
        if len(jt.points) < 2 or list(jt.joint_names) != names:
            raise RuntimeError(f"{label}: invalid combined trajectory structure.")
        if not math.isfinite(self.tcp_speed) or self.tcp_speed <= 0.0:
            raise RuntimeError(f"{label}: configured TCP speed must be positive.")
        self._load_joint_limits_for_spline()

        velocity_limits = {
            name: float(self._joint_velocity_limits[name]) * self.velocity_scale
            for name in names
        }
        acceleration_limits = {
            name: float(self.joint_acceleration_limits[name]) * self.acceleration_scale
            for name in names
        }
        jerk_limits = {name: float(self.joint_jerk_limits[name]) for name in names}
        for limits, label_name in (
            (velocity_limits, "velocity"),
            (acceleration_limits, "acceleration"),
            (jerk_limits, "jerk"),
        ):
            for name, value in limits.items():
                if not math.isfinite(value) or value <= 0.0:
                    raise RuntimeError(f"{label}: invalid {label_name} limit for {name}.")

        joint_state = self._joint_state
        if (
            joint_state is None or self._joint_state_received_at is None
            or time.monotonic() - self._joint_state_received_at > 0.5
        ):
            joint_state = self.get_stable_joint_state(timeout_sec=5.0)
        if joint_state is None:
            raise RuntimeError(f"{label}: fresh joint state unavailable for FK retiming.")
        full = dict(zip(joint_state.name, joint_state.position))

        rows = []
        tcp_poses = []
        for index, point in enumerate(jt.points):
            q = [float(v) for v in point.positions]
            if len(q) != len(names) or not all(math.isfinite(v) for v in q):
                raise RuntimeError(f"{label}: invalid positions at combined point {index + 1}.")
            merged = dict(full)
            merged.update(dict(zip(names, q)))
            robot_state = RobotState()
            robot_state.joint_state.name = list(merged)
            robot_state.joint_state.position = [float(merged[n]) for n in merged]
            robot_state.is_diff = True
            pose = self._get_tcp_fk(robot_state, f"{label} FK {index + 1}/{len(jt.points)}")
            if pose is None:
                raise RuntimeError(f"{label}: TCP FK failed at combined point {index + 1}.")
            rows.append(q)
            tcp_poses.append(pose)

        distances = []
        for a, b in zip(tcp_poses[:-1], tcp_poses[1:]):
            dx = b.position.x - a.position.x
            dy = b.position.y - a.position.y
            dz = b.position.z - a.position.z
            distances.append(math.sqrt(dx * dx + dy * dy + dz * dz))

        # TCP speed defines the baseline time axis. No segment receives its own
        # joint-limit slowdown; all later correction is trajectory-wide.
        base_times = [0.0]
        for index, distance in enumerate(distances):
            # Keep every translational segment at or below the configured TCP
            # speed, while allowing rotation-only segments enough time to
            # satisfy the per-joint velocity limits.
            joint_dt = max(
                (
                    abs(rows[index + 1][joint_index] - rows[index][joint_index])
                    / velocity_limits[name]
                    for joint_index, name in enumerate(names)
                ),
                default=0.0,
            )
            if float(distance) <= 1e-6:
                segment_dt = max(joint_dt, 1e-4)
            else:
                # Never lengthen a segment that translates: doing so would
                # reduce its requested TCP painting speed.
                segment_dt = max(float(distance) / self.tcp_speed, 1e-4)
            base_times.append(base_times[-1] + segment_dt)

        def profiles(times):
            velocities = [[0.0] * len(names) for _ in rows]
            accelerations = [[0.0] * len(names) for _ in rows]
            for i in range(1, len(rows) - 1):
                span = times[i + 1] - times[i - 1]
                velocities[i] = [
                    (rows[i + 1][j] - rows[i - 1][j]) / span for j in range(len(names))
                ]
                dl = times[i] - times[i - 1]
                dr = times[i + 1] - times[i]
                for j in range(len(names)):
                    vl = (rows[i][j] - rows[i - 1][j]) / dl
                    vr = (rows[i + 1][j] - rows[i][j]) / dr
                    accelerations[i][j] = 2.0 * (vr - vl) / (dl + dr)
            return velocities, accelerations

        def metrics(times):
            velocities, accelerations = profiles(times)
            worst_v = (0.0, "", -1, 0.0, 0.0)
            worst_a = (0.0, "", -1, 0.0, 0.0)
            for i in range(len(rows)):
                for j, name in enumerate(names):
                    v = abs(velocities[i][j])
                    vr = v / velocity_limits[name]
                    if vr > worst_v[0]:
                        worst_v = (vr, name, i + 1, v, velocity_limits[name])
                    if 0 < i < len(rows) - 1:
                        a = abs(accelerations[i][j])
                        ar = a / acceleration_limits[name]
                        if ar > worst_a[0]:
                            worst_a = (ar, name, i + 1, a, acceleration_limits[name])
            worst_segment_v = (0.0, "", -1, 0.0, 0.0, 0.0, 0.0)
            for i in range(len(times) - 1):
                dt = times[i + 1] - times[i]
                for j, name in enumerate(names):
                    dq = abs(rows[i + 1][j] - rows[i][j])
                    segment_speed = dq / max(dt, 1e-12)
                    ratio = segment_speed / velocity_limits[name]
                    if ratio > worst_segment_v[0]:
                        worst_segment_v = (
                            ratio, name, i + 1, dq, dt,
                            segment_speed, velocity_limits[name],
                        )
            max_segment_v_ratio = worst_segment_v[0]
            max_tcp = max(
                (distances[i] / (times[i + 1] - times[i]) for i in range(len(distances))),
                default=0.0,
            )
            return velocities, accelerations, worst_v, worst_a, worst_segment_v, max_tcp

        initial_duration = base_times[-1]
        # Preserve unscaled metrics for clear limit-exceeded diagnostics.
        _, _, base_worst_v, base_worst_a, base_worst_segment_v, base_max_tcp = metrics(base_times)
        scale = 1.0
        final_times = list(base_times)
        for iteration in range(64):
            final_times = [t * scale for t in base_times]
            velocities, accelerations, worst_v, worst_a, worst_segment_v, max_tcp = metrics(final_times)
            segment_v_ratio = worst_segment_v[0]
            required = max(worst_v[0], worst_a[0] ** 0.5, segment_v_ratio, max_tcp / self.tcp_speed, 1.0)
            if required <= 1.0 + 1e-8:
                break
            scale *= required * 1.002
        else:
            raise RuntimeError(f"{label}: global time scaling did not converge.")

        if scale > 1.00001:
            limiting_ratio, limiting_joint, limiting_point, measured, limit = max(
                (base_worst_v[0], base_worst_v[1], base_worst_v[2], base_worst_v[3], base_worst_v[4]),
                (base_worst_a[0] ** 0.5, base_worst_a[1], base_worst_a[2], base_worst_a[3], base_worst_a[4]),
                (base_worst_segment_v[0], base_worst_segment_v[1], base_worst_segment_v[2], base_worst_segment_v[5], base_worst_segment_v[6]),
                key=lambda item: item[0],
            )
            acceleration_excess = max(0.0, base_worst_a[3] - base_worst_a[4])
            velocity_excess = max(0.0, base_worst_v[3] - base_worst_v[4])
            segment_velocity_excess = max(0.0, base_worst_segment_v[5] - base_worst_segment_v[6])
            tcp_excess = max(0.0, base_max_tcp - self.tcp_speed)

            # The rejection path must expose the actual local joint-space shape.
            # These diagnostics run before raising, so failed candidates are
            # inspectable instead of hiding their bottleneck details.
            bottleneck_row = max(
                0, min(len(rows) - 2, int(base_worst_segment_v[2]) - 1)
            )
            accel_row = max(
                0, min(len(rows) - 1, int(base_worst_a[2]) - 1)
            )
            accel_name = base_worst_a[1]
            accel_joint_index = names.index(accel_name) if accel_name in names else -1
            accel_value = (
                base_worst_a[3] if accel_joint_index >= 0 else 0.0
            )
            accel_limit = (
                base_worst_a[4] if accel_joint_index >= 0 else 0.0
            )
            accel_time = (
                jt.points[accel_row].time_from_start.sec
                + jt.points[accel_row].time_from_start.nanosec * 1e-9
            )
            self.get_logger().warning(
                f"{label}: RETIME_FAILURE_ACCELERATION "
                f"joint={accel_name}; trajectory_point={accel_row + 1}; "
                f"time={accel_time:.9f}s; measured={accel_value:.9f}rad/s^2; "
                f"limit={accel_limit:.9f}rad/s^2; "
                f"ratio={base_worst_a[0]:.9f}; "
                f"q=[{', '.join(f'{v:+.9f}' for v in rows[accel_row])}]"
            )
            neighborhood_start = max(0, bottleneck_row - 5)
            neighborhood_end = min(len(rows) - 1, bottleneck_row + 6)
            neighborhood_rows = []
            for row_index in range(neighborhood_start, neighborhood_end):
                dt_local = base_times[row_index + 1] - base_times[row_index]
                tcp_local = distances[row_index]
                dq_values = [
                    rows[row_index + 1][joint_index] - rows[row_index][joint_index]
                    for joint_index in range(len(names))
                ]
                neighborhood_rows.append(
                    f"{row_index + 1}->{row_index + 2}"
                    f"(dt={dt_local:.9g}s,tcp={tcp_local:.9g}m,"
                    f"dq=[{','.join(f'{value:+.7f}' for value in dq_values)}])"
                )
            self.get_logger().warning(
                f"{label}: RETIME_FAILURE_NEIGHBORHOOD "
                f"center_segment={bottleneck_row + 1}->{bottleneck_row + 2}; "
                f"worst_segment_joint={base_worst_segment_v[1]}; "
                f"worst_segment_ratio={base_worst_segment_v[0]:.9f}; "
                f"worst_acceleration={accel_name}@{accel_row + 1}; "
                f"segments=[{'; '.join(neighborhood_rows)}]"
            )

            raise RuntimeError(
                f"{label}: requested TCP speed {self.tcp_speed:.6f} m/s cannot be guaranteed; "
                f"required_time_scale={scale:.6f}. BASELINE LIMIT REPORT: "
                f"joint_acceleration {base_worst_a[1]}@point{base_worst_a[2]} "
                f"measured={base_worst_a[3]:.6f} rad/s^2, limit={base_worst_a[4]:.6f} rad/s^2, "
                f"excess={acceleration_excess:.6f} rad/s^2, ratio={base_worst_a[0]:.3f}x; "
                f"joint_velocity {base_worst_v[1]}@point{base_worst_v[2]} "
                f"measured={base_worst_v[3]:.6f} rad/s, limit={base_worst_v[4]:.6f} rad/s, "
                f"excess={velocity_excess:.6f} rad/s, ratio={base_worst_v[0]:.3f}x; "
                f"joint_segment_velocity {base_worst_segment_v[1]}@segment{base_worst_segment_v[2]} "
                f"measured={base_worst_segment_v[5]:.6f} rad/s, limit={base_worst_segment_v[6]:.6f} rad/s, "
                f"excess={segment_velocity_excess:.6f} rad/s, ratio={base_worst_segment_v[0]:.3f}x; "
                f"TCP_segment_speed measured={base_max_tcp:.6f} m/s, limit={self.tcp_speed:.6f} m/s, "
                f"excess={tcp_excess:.6f} m/s, ratio={base_max_tcp / self.tcp_speed:.3f}x. "
                f"Dominant constraint={limiting_joint}@{limiting_point}, ratio={limiting_ratio:.3f}x. "
                "Path rejected; painting speed was not silently reduced."
            )

        final_times = [t * scale for t in base_times]
        velocities, accelerations, worst_v, worst_a, worst_segment_v, max_tcp = metrics(final_times)
        segment_v_ratio = worst_segment_v[0]
        if worst_v[0] > 1.00001 or worst_a[0] > 1.00001 or segment_v_ratio > 1.00001:
            raise RuntimeError(
                f"{label}: hard limit failure after global scaling "
                f"(velocity={worst_v[0]:.5f}, acceleration={worst_a[0]:.5f}, "
                f"segment_velocity={segment_v_ratio:.5f})."
            )

        jerks = [[0.0] * len(names) for _ in range(len(rows) - 1)]
        for i in range(len(jerks)):
            dt = final_times[i + 1] - final_times[i]
            for j in range(len(names)):
                jerks[i][j] = (accelerations[i + 1][j] - accelerations[i][j]) / dt
        worst_jerks = []
        for j, name in enumerate(names):
            worst = max(
                ((abs(jerks[i][j]), i + 1) for i in range(len(jerks))),
                default=(0.0, -1),
            )
            if worst[0] > jerk_limits[name]:
                worst_jerks.append((name, worst[0], jerk_limits[name], worst[1]))
        for name, value, limit, segment in worst_jerks:
            self.get_logger().warning(
                f"{label}: JERK_LIMIT_EXCEEDED joint={name}; segment={segment}; "
                f"measured={value:.6f} rad/s^3; limit={limit:.6f} rad/s^3. "
                "Jerk is advisory and does not change the global time scale."
            )

        for i, point in enumerate(jt.points):
            point.velocities = list(velocities[i])
            point.accelerations = list(accelerations[i])
            sec = int(final_times[i])
            nsec = int(round((final_times[i] - sec) * 1e9))
            if nsec >= 1_000_000_000:
                sec += 1
                nsec -= 1_000_000_000
            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nsec

        total_distance = sum(distances)
        achieved_tcp = total_distance / max(final_times[-1], 1e-12)
        acceleration_scale_required = worst_a[0] ** 0.5
        limiting_ratio = max(
            worst_v[0], acceleration_scale_required, segment_v_ratio,
            max_tcp / self.tcp_speed, 1.0
        )
        if acceleration_scale_required >= max(
            worst_v[0], segment_v_ratio, max_tcp / self.tcp_speed
        ):
            limiting_text = (
                f"joint_acceleration:{worst_a[1]}@point{worst_a[2]} "
                f"{worst_a[3]:.6f}/{worst_a[4]:.6f}rad/s^2"
            )
        elif worst_v[0] >= max(segment_v_ratio, max_tcp / self.tcp_speed):
            limiting_text = (
                f"joint_velocity:{worst_v[1]}@point{worst_v[2]} "
                f"{worst_v[3]:.6f}/{worst_v[4]:.6f}rad/s"
            )
        elif segment_v_ratio >= max_tcp / self.tcp_speed:
            limiting_text = f"joint_segment_velocity_ratio:{segment_v_ratio:.6f}"
        else:
            limiting_text = f"tcp_segment_speed_ratio:{max_tcp / self.tcp_speed:.6f}"
        segment_ratio, segment_joint, segment_index, segment_dq, segment_dt, segment_speed, segment_limit = worst_segment_v
        segment_required_dt = segment_dq / max(segment_limit, 1e-12)
        base_segment_dt = base_times[segment_index] - base_times[segment_index - 1]
        base_segment_speed = segment_dq / max(base_segment_dt, 1e-12)
        acceleration_scale_required = math.sqrt(max(worst_a[0], 0.0))

        # Inspect the joint-space change around the limiting segment before
        # deciding whether it is a local kinematic sensitivity or an IK branch jump.
        bottleneck_row = segment_index - 1
        q_start = rows[bottleneck_row]
        q_end = rows[bottleneck_row + 1]
        joint_delta_vector = ", ".join(
            f"{name}={q_end[j] - q_start[j]:+.9f}"
            for j, name in enumerate(names)
        )
        tcp_start = tcp_poses[bottleneck_row].position
        tcp_end = tcp_poses[bottleneck_row + 1].position
        tcp_delta = (
            tcp_end.x - tcp_start.x,
            tcp_end.y - tcp_start.y,
            tcp_end.z - tcp_start.z,
        )
        self.get_logger().warning(
            f"{label}: IK_CONTINUITY_ENDPOINTS "
            f"trajectory_points={segment_index},{segment_index + 1}; "
            f"q_start=[{', '.join(f'{v:+.9f}' for v in q_start)}]; "
            f"q_end=[{', '.join(f'{v:+.9f}' for v in q_end)}]; "
            f"joint_delta_vector=[{joint_delta_vector}]; "
            f"tcp_delta_xyz=[{tcp_delta[0]:+.9f},{tcp_delta[1]:+.9f},{tcp_delta[2]:+.9f}]m; "
            f"tcp_distance={distances[bottleneck_row]:.9f}m"
        )
        neighborhood_start = max(0, bottleneck_row - 3)
        neighborhood_end = min(len(rows) - 1, bottleneck_row + 4)
        neighborhood = []
        for row_index in range(neighborhood_start, neighborhood_end):
            joint5_index = names.index(segment_joint)
            dq = rows[row_index + 1][joint5_index] - rows[row_index][joint5_index]
            neighborhood.append(
                f"{row_index + 1}->{row_index + 2}:"
                f"dq={dq:+.7f}rad,"
                f"tcp={distances[row_index]:.7f}m"
            )
        self.get_logger().warning(
            f"{label}: IK_CONTINUITY_NEIGHBORHOOD "
            f"joint={segment_joint}; segments=[{'; '.join(neighborhood)}]. "
            "Points are resampled joint-trajectory points, not original CSV waypoint indices."
        )
        self.get_logger().warning(
            f"{label}: RETIME_BOTTLENECK_DETAIL "
            f"cause=JOINT_SEGMENT_VELOCITY; joint={segment_joint}; "
            f"segment={segment_index}->{segment_index + 1}; "
            f"trajectory_points={segment_index + 1},{segment_index + 2}; "
            f"joint_delta={segment_dq:.9f}rad; "
            f"base_dt={base_segment_dt:.9f}s; base_joint_speed={base_segment_speed:.9f}rad/s; "
            f"allowed_joint_speed={segment_limit:.9f}rad/s; "
            f"required_dt={segment_required_dt:.9f}s; actual_dt={segment_dt:.9f}s; "
            f"actual_joint_speed={segment_speed:.9f}rad/s; ratio={segment_ratio:.9f}; "
            f"uniform_scale={scale:.9f}; "
            f"velocity_point_limit_ratio={worst_v[0]:.9f} "
            f"(joint={worst_v[1]},point={worst_v[2]}); "
            f"acceleration_limit_ratio={worst_a[0]:.9f} "
            f"(joint={worst_a[1]},point={worst_a[2]}, "
            f"measured={worst_a[3]:.9f},limit={worst_a[4]:.9f}); "
            f"acceleration_time_scale_required={acceleration_scale_required:.9f}; "
            f"jerk_is_advisory_only=true"
        )
        self.get_logger().info(
            f"{label}: GROUP_UNIFORM_RETIME configured_tcp={self.tcp_speed:.6f} m/s; "
            f"achieved_average_tcp={achieved_tcp:.6f} m/s; "
            f"max_segment_tcp={max_tcp:.6f} m/s; "
            f"duration={final_times[-1]:.3f}s; uniform_time_scale={scale:.6f}; "
            f"limiting_constraint={limiting_text}; "
            f"bottleneck_joint_segment={segment_joint}:{segment_index}->{segment_index + 1}; "
            f"speed_reduction={(1.0 - achieved_tcp / self.tcp_speed) * 100.0:.2f}%; "
            f"max_joint_velocity={worst_v[3]:.6f}/{worst_v[4]:.6f} rad/s "
            f"({worst_v[0]:.4f}, {worst_v[1]}, point={worst_v[2]}); "
            f"max_joint_acceleration={worst_a[3]:.6f}/{worst_a[4]:.6f} rad/s^2 "
            f"({worst_a[0]:.4f}, {worst_a[1]}, point={worst_a[2]})."
        )
        self._check_combined_trajectory_collision(trajectory, full, label)
        if not self.validate_trajectory(trajectory, label):
            raise RuntimeError(f"{label}: globally retimed trajectory failed validation.")
        return trajectory

    def _check_combined_trajectory_collision(self, trajectory, full_state, label):
        if not self.collision_checking_enabled:
            return
        if not self.state_validity_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{label}: /check_state_validity unavailable.")
        jt = trajectory.joint_trajectory
        for index, point in enumerate(jt.points):
            merged = dict(full_state)
            merged.update(dict(zip(jt.joint_names, point.positions)))
            state = RobotState()
            state.joint_state.name = list(merged)
            state.joint_state.position = [float(merged[n]) for n in state.joint_state.name]
            state.is_diff = True
            request = GetStateValidity.Request()
            request.group_name = self.group_name
            request.robot_state = state
            future = self.state_validity_client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
            if not future.done() or future.result() is None or not future.result().valid:
                raise RuntimeError(
                    f"{label}: combined-path collision validation failed at point {index + 1}."
                )

    def plan_group_locally(self, group_id, waypoints, start_state, global_start_wp):
        """Plan one complete CSV group; never skip or locally replan waypoints."""
        label = f'Joint-spline TCP group {group_id}'
        trajectory = self.compute_cartesian_path(
            waypoints, label, start_state=start_state, global_start_wp=global_start_wp
        )
        if trajectory is None:
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: the complete group could not be planned. No waypoint will be skipped.'
            )
            return None
        endpoint_state = self.trajectory_end_state(trajectory, label)
        if endpoint_state is None:
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: planned trajectory has no valid joint endpoint.'
            )
            return None
        return trajectory, endpoint_state
    def run(self):
        self.get_logger().info('==========================================')
        self.get_logger().info('Starting OpenArmX CSV TCP Joint-Spline Path')
        self.get_logger().info(f'Target link: {self.tcp_link}')
        self.get_logger().info('==========================================')
        self._emit_status('PROGRAM_START', 'OpenArmX CSV TCP joint-spline path started')

        initial_pose = self.get_current_tcp_pose()
        if initial_pose is None:
            self._emit_status('ERROR', 'Failed to read initial TCP pose.')
            return False
        try:
            csv_groups, _metadata = self.load_csv_groups(self.csv_file)
        except Exception as error:
            self._emit_status('ERROR', f'CSV loading failed: {error}')
            self.get_logger().error(f'CSV loading failed: {error}')
            return False
        self.print_csv_summary(csv_groups)
        group_items = list(csv_groups.items())
        if not group_items:
            self._emit_status('ERROR', 'CSV contains no groups.')
            return False

        total_waypoints = sum(len(points) for _, points in group_items)
        first_group_id, first_waypoints = group_items[0]
        first_pose = first_waypoints[0]
        self._emit_status('RECORD_START', 'Monitor recording started')
        self._emit_status(
            'JOB_PREFLIGHT_START',
            'Planning initial approach, every complete group, and every group transition before execution.',
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'execution_deferred': True,
            }),
        )

        plan_queue = []
        if self.tcp_poses_match(initial_pose, first_pose):
            predicted_state = self.build_measured_start_state()
            if predicted_state is None:
                self._emit_status('JOB_PREFLIGHT_FAILED', 'Current measured joint state is unavailable.')
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False
            self._emit_status(
                'APPROACH_ALREADY_SATISFIED',
                'Current TCP pose matches the first CSV waypoint; no approach motion is needed.'
            )
        else:
            approach_label = f'Initial approach to group {first_group_id}'
            approach_trajectory = self.compute_pose_goal_plan(first_pose, approach_label)
            if approach_trajectory is None:
                self._emit_status('JOB_PREFLIGHT_FAILED', 'Initial approach planning failed. No motion was issued.')
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False
            predicted_state = self.trajectory_end_state(approach_trajectory, approach_label)
            if predicted_state is None:
                self._emit_status('JOB_PREFLIGHT_FAILED', 'Initial approach has an invalid joint endpoint.')
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False
            plan_queue.append({
                'kind': 'approach', 'trajectory': approach_trajectory,
                'label': approach_label, 'target_pose': first_pose,
            })

        global_start_wp = 0
        for group_index, (group_id, waypoints) in enumerate(group_items):
            group_end_wp = global_start_wp + len(waypoints) - 1
            group_result = self.plan_group_locally(
                group_id, waypoints, predicted_state, global_start_wp
            )
            if group_result is None:
                self._emit_status(
                    'JOB_PREFLIGHT_FAILED',
                    f'Group {group_id} planning failed. Job aborted; no waypoint will be skipped.'
                )
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False
            group_trajectory, group_end_state = group_result
            try:
                group_trajectory = self._retime_trajectory_for_tcp_speed(
                    group_trajectory, f'CSV painting group {group_id}'
                )
            except Exception as error:
                self._emit_status(
                    'JOB_PREFLIGHT_FAILED',
                    f'Group {group_id} uniform TCP timing failed: {error}'
                )
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                self.get_logger().error(
                    f'Group {group_id} uniform TCP timing failed: {error}'
                )
                return False
            plan_queue.append({
                'kind': 'group_start', 'group_id': group_id,
                'group_index': group_index, 'group_count': len(group_items),
                'global_start_wp': global_start_wp, 'global_end_wp': group_end_wp,
            })
            plan_queue.append({
                'kind': 'group', 'trajectory': group_trajectory,
                'label': f'Joint-spline TCP group {group_id}',
                'waypoints': waypoints, 'timeline_start_wp': global_start_wp,
                'target_pose': waypoints[-1],
            })
            plan_queue.append({'kind': 'group_end', 'group_id': group_id})
            predicted_state = group_end_state
            global_start_wp += len(waypoints)

            if group_index < len(group_items) - 1:
                next_group_id, next_waypoints = group_items[group_index + 1]
                next_start = next_waypoints[0]
                transition_label = f'Joint-spline group transition {group_id} -> {next_group_id}'
                if self.tcp_poses_match(waypoints[-1], next_start):
                    self._emit_status(
                        'TRANSITION_ALREADY_SATISFIED',
                        f'{group_id} -> {next_group_id}: boundary poses match; no transition motion is required.'
                    )
                else:
                    transition_trajectory = self.compute_pose_goal_plan(
                        next_start, transition_label, start_state=predicted_state
                    )
                    if transition_trajectory is None:
                        self._emit_status('JOB_PREFLIGHT_FAILED', f'{transition_label} planning failed. No motion was issued.')
                        self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                        return False
                    transition_end_state = self.trajectory_end_state(transition_trajectory, transition_label)
                    if transition_end_state is None:
                        self._emit_status('JOB_PREFLIGHT_FAILED', f'{transition_label} has an invalid joint endpoint.')
                        self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                        return False
                    plan_queue.append({
                        'kind': 'transition', 'trajectory': transition_trajectory,
                        'label': transition_label, 'target_pose': next_start,
                        'timeline_start_wp': global_start_wp,
                    })
                    predicted_state = transition_end_state

        self._emit_status(
            'JOB_PREFLIGHT_COMPLETED',
            ('Initial approach, all CSV groups, group transitions, joint limits, and collision checks passed.' if self.collision_checking_enabled else 'Initial approach, all CSV groups, group transitions, and joint limits passed; collision checking is disabled for simulation.'),
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'planned_trajectory_count': sum(
                    1 for item in plan_queue if item['kind'] in ('approach', 'group', 'transition')
                ),
                'combined_execution_action_count': 1,
                'motion_issued_during_preflight': False,
            }),
        )

        if self.ready_file:
            ready_parent = os.path.dirname(self.ready_file)
            if ready_parent:
                os.makedirs(ready_parent, exist_ok=True)
            with open(self.ready_file, 'w', encoding='utf-8') as ready_stream:
                ready_stream.write('READY\n')
                ready_stream.flush()
        if self.trigger_file:
            self.get_logger().info('Waiting for the conveyor World X trigger.')
            while not os.path.exists(self.trigger_file):
                time.sleep(0.02)

        try:
            combined_trajectory = self._combine_planned_trajectories(
                plan_queue, "Complete CSV painting job"
            )
            full_state = self._current_full_joint_map()
            self._check_combined_trajectory_collision(
                combined_trajectory, full_state, "Complete CSV painting job"
            )
            if not self.validate_trajectory(
                combined_trajectory, "Complete CSV painting job"
            ):
                raise RuntimeError("Combined trajectory failed final validation.")
        except Exception as error:
            self._emit_status('JOB_PREFLIGHT_FAILED', f'Combined trajectory validation failed: {error}')
            self._emit_status('RECORD_STOP', 'Monitor recording stopped')
            self.get_logger().error(f'Combined trajectory validation failed: {error}')
            return False

        self._start_execution_recording()
        self._current_group_id = str(group_items[0][0])
        self._execution_record_group_id = "COMPLETE_JOB"
        self._emit_status(
            'WHOLE_TRAJECTORY_EXECUTION_START',
            'Executing the complete preplanned trajectory with per-segment timing in one action.',
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'execution_action_count': 1,
            }),
        )
        if not self.execute_trajectory(
            combined_trajectory,
            "Complete CSV painting job (locally retimed MoveGroup + uniform-speed painting groups)",
            timeline_waypoints=[pose for _, points in group_items for pose in points],
            timeline_start_wp=0,
        ):
            self._emit_status('EXEC_FAIL', 'Whole-trajectory execution failed.')
            return False
        final_group_id, final_waypoints = group_items[-1]
        if not self.verify_pose(
            final_waypoints[-1],
            f'Final endpoint of group {final_group_id}',
            measurement_event='PAINTING_END',
        ):
            self._emit_status('EXEC_FAIL', 'Final TCP endpoint verification failed.')
            return False

        self._emit_status('RECORD_STOP', 'Monitor recording stopped')
        try:
            self._save_execution_csv()
        except Exception as error:
            self._emit_status('EXECUTION_TRACE_SAVE_FAILED', f'Execution completed but trace CSV could not be saved: {error}')
            self.get_logger().error(f'Execution trace CSV save failed: {error}')
            return False
        self._emit_status('PROGRAM_END', 'CSV TCP JOINT-SPLINE PATH COMPLETED')
        self.get_logger().info('CSV TCP JOINT-SPLINE PATH COMPLETED SUCCESSFULLY.')
        return True
def main(args=None):
    parser = argparse.ArgumentParser(
        description='Execute an OpenArmX CSV TCP path using IK and joint-space splines.'
    )
    parser.add_argument(
        '--csv', '--csv-file',
        dest='csv_file',
        default=None,
        help='CSV trajectory file (defaults to the bundled 84.csv).',
    )
    parser.add_argument(
        '--executed-csv', default=None,
        help='Optional output path for the measured, successfully executed TCP trace CSV.',
    )
    parser.add_argument('--ready-file', default=None)
    parser.add_argument('--trigger-file', default=None)
    parser.add_argument(
        '--velocity-scale', type=float, default=1.00,
        help='Joint velocity scaling value (valid range: (0, 1], default: 1.00).',
    )
    parser.add_argument(
        '--acceleration-scale', type=float, default=0.80,
        help='MoveIt Cartesian acceleration scaling value (default: 0.80).',
    )
    parser.add_argument(
        '--disable-collision-checking', action='store_true',
        help='Disable collision checking for simulation-only full-path testing.',
    )
    parser.add_argument(
        '--require-complete-preflight', action='store_true',
        help='Reject the entire job before motion if any CSV waypoint range or transition cannot be planned.',
    )
    parser.add_argument(
        '--verify-position-tolerance-mm', type=float, default=10.0,
        help='TCP position verification tolerance in millimeters (0 to 50; advisory after successful replanning).',
    )
    parser.add_argument(
        '--verify-orientation-tolerance-deg', type=float, default=3.0,
        help='TCP orientation verification tolerance in degrees (0 to 180; advisory after successful replanning).',
    )
    options, ros_args = parser.parse_known_args(args)
    if options.disable_collision_checking and os.environ.get("OPENARMX_SIMULATION_MODE") != "1":
        parser.error("--disable-collision-checking is restricted to simulation mode")
    if options.require_complete_preflight and options.disable_collision_checking:
        parser.error("--require-complete-preflight requires collision checking to remain enabled")
    if not 0.0 < options.velocity_scale <= 1.0:
        parser.error(
            "--velocity-scale must be greater than 0 and no more than 1.0"
        )
    if not 0.0 < options.acceleration_scale <= 1.0:
        parser.error(
            "--acceleration-scale must be greater than 0 and no more than 1.0"
        )
    if not 0.0 <= options.verify_position_tolerance_mm <= 50.0:
        parser.error("--verify-position-tolerance-mm must be between 0 and 50")
    if not 0.0 <= options.verify_orientation_tolerance_deg <= 180.0:
        parser.error("--verify-orientation-tolerance-deg must be between 0 and 180")

    rclpy.init(
        args=ros_args,
        signal_handler_options=SignalHandlerOptions.NO,
    )
    node = None
    exit_code = 0

    try:
        node = OpenArmXCSVCircle(
            csv_file=options.csv_file,
            velocity_scale= 0.2, # options.velocity_scale,
            acceleration_scale= 0.4, # options.acceleration_scale,
            verify_position_tolerance_mm=options.verify_position_tolerance_mm,
            verify_orientation_tolerance_degrees=options.verify_orientation_tolerance_deg,
            executed_csv_file=options.executed_csv,
            ready_file=options.ready_file,
            trigger_file=options.trigger_file,
            collision_checking=not options.disable_collision_checking,
            require_complete_preflight=options.require_complete_preflight,
        )
        success = node.run()
        if success:
            node.get_logger().info('Program finished successfully.')
        else:
            node._emit_status('ROBOT_STOP', 'Program stopped (failure)')
            node.get_logger().error(
                'Program stopped because an operation failed.'
            )
            exit_code = 1

    except KeyboardInterrupt:
        if node is not None:
            node._emit_status('ROBOT_STOP', 'User interrupt (Ctrl+C)')
            node.get_logger().warning('Keyboard interrupt received.')
        exit_code = 130
    except Exception as error:
        if node is not None:
            node._emit_status(
                'ROBOT_STOP',
                f'Unexpected exception: {error}'
            )
            node.get_logger().error(f'Unexpected error: {error}')
        traceback.print_exc()
        exit_code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == '__main__':
    sys.exit(main())