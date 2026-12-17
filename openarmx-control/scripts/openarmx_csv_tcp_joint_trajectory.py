#!/usr/bin/env python3
# Phase 1: validate IK-selected joint-space paths through the existing MoveIt ExecuteTrajectory action.
# Phase 2 (later): TCP-speed time parameterization and direct controller JointTrajectory streaming.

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
from trajectory_msgs.msg import JointTrajectoryPoint


class OpenArmXCSVCircle(Node):
    """Phase-1 CSV TCP executor using IK-selected joint waypoints and joint splines.

    The original PySide6 monitoring, verification, recovery, and stop workflow
    is preserved. ExecuteTrajectory is intentionally retained only as the
    first-stage simulation/algorithm validation backend. It is not the final
    hardware command path; direct JointTrajectory controller streaming and
    TCP-speed time parameterization are a later phase.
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
        self.velocity_scale = float(velocity_scale)
        if not 0.0 < self.velocity_scale <= 1.0:
            raise ValueError(
                f"velocity_scale must be greater than 0 and no more than 1.0; "
                f"received {self.velocity_scale}."
            )
        self.acceleration_scale = float(acceleration_scale)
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
        self._recovery_skipped_waypoints = 0
        self._last_cartesian_failure = None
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
                        else 'position_stable_velocity_above_advisory_limit'
                    )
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
            'Recovery blocked by stationary-state check: '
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

    def _diagnose_initial_approach_failure(
        self, label, target_pose, failure_stage, moveit_result=None,
        action_status=None,
    ):
        """Capture permanent, read-only diagnostics after initial approach failure."""
        details = {
            'diagnostic': 'permanent_initial_approach_failure',
            'timestamp_unix_sec': time.time(),
            'failure_stage': failure_stage,
            'group_name': self.group_name,
            'tcp_link': self.tcp_link,
            'reference_frame': self.base_frame,
            'planning_time_limit_sec': self.planning_time,
            'planning_attempts': self.planning_attempts,
            'position_tolerance_m': self.approach_position_tolerance,
            'orientation_tolerance_rad': self.approach_orientation_tolerance,
            'velocity_scaling': self.velocity_scale,
            'acceleration_scaling': self.acceleration_scale,
            'planning_start_state': 'MoveIt current planning-scene state (is_diff=True)',
            'action_status': action_status,
            'target_pose': {
                'position_m': [target_pose.position.x, target_pose.position.y, target_pose.position.z],
                'orientation_xyzw': [
                    target_pose.orientation.x, target_pose.orientation.y,
                    target_pose.orientation.z, target_pose.orientation.w,
                ],
            },
            'moveit_error_code': None,
            'moveit_error_name': None,
            'moveit_planning_time_sec': None,
            'measured_joint_state': None,
            'measured_tcp_pose': None,
            'tcp_to_target_distance_mm': None,
            'tcp_to_target_orientation_error_deg': None,
            'ik_with_collision_check': 'not_run',
            'ik_without_collision_check': 'not_run',
        }
        if moveit_result is not None:
            code = int(moveit_result.error_code.val)
            details['moveit_error_code'] = code
            details['moveit_error_name'] = self._moveit_error_name(code)
            value = getattr(moveit_result, 'planning_time', None)
            if value is not None:
                details['moveit_planning_time_sec'] = float(value)

        message = self._joint_state
        received_at = self._joint_state_received_at
        if message is not None and received_at is not None:
            age = max(0.0, time.monotonic() - received_at)
            positions = dict(zip(message.name, message.position))
            velocities = dict(zip(message.name, message.velocity))
            details['measured_joint_state'] = {
                'feedback_age_sec': age,
                'fresh_within_0_5_sec': age <= 0.5,
                'joint_positions_rad': {
                    n: float(positions[n]) for n in self.expected_joint_names if n in positions
                },
                'missing_joints': [n for n in self.expected_joint_names if n not in positions],
                'joint_velocities_rad_s': {
                    n: float(velocities[n]) for n in self.expected_joint_names if n in velocities
                },
            }
        else:
            details['measured_joint_state'] = {'available': False}

        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.tcp_link, Time())
            current = self.transform_to_pose(tf)
            dx = target_pose.position.x - current.position.x
            dy = target_pose.position.y - current.position.y
            dz = target_pose.position.z - current.position.z
            details['measured_tcp_pose'] = {
                'position_m': [current.position.x, current.position.y, current.position.z],
                'orientation_xyzw': [
                    current.orientation.x, current.orientation.y,
                    current.orientation.z, current.orientation.w,
                ],
            }
            details['tcp_to_target_distance_mm'] = math.sqrt(dx*dx + dy*dy + dz*dz) * 1000.0
            details['tcp_to_target_orientation_error_deg'] = math.degrees(
                self.quaternion_difference(current.orientation, target_pose.orientation)
            )
        except (
            tf2_ros.LookupException, tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as error:
            details['measured_tcp_pose'] = {'available': False, 'reason': str(error)}

        if not self.ik_client.wait_for_service(timeout_sec=1.0):
            details['ik_with_collision_check'] = 'service_unavailable'
            details['ik_without_collision_check'] = 'service_unavailable'
        else:
            for avoid in (True, False):
                key = 'ik_with_collision_check' if avoid else 'ik_without_collision_check'
                request = GetPositionIK.Request()
                ik = request.ik_request
                ik.group_name = self.group_name
                ik.ik_link_name = self.tcp_link
                ik.pose_stamped = PoseStamped()
                ik.pose_stamped.header.frame_id = self.base_frame
                ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()
                ik.pose_stamped.pose = self.copy_pose(target_pose)
                ik.avoid_collisions = avoid
                ik.timeout = Duration(seconds=1.0).to_msg()
                state = RobotState()
                state.is_diff = True
                if message is not None:
                    positions = dict(zip(message.name, message.position))
                    available = [n for n in self.expected_joint_names if n in positions]
                    state.joint_state.name = available
                    state.joint_state.position = [float(positions[n]) for n in available]
                ik.robot_state = state
                try:
                    future = self.ik_client.call_async(request)
                    rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
                    if not future.done():
                        details[key] = 'service_call_timeout'
                    else:
                        response = future.result()
                        if response is None:
                            details[key] = 'empty_service_response'
                        else:
                            code = int(response.error_code.val)
                            details[key] = {
                                'error_code': code,
                                'error_name': self._moveit_error_name(code),
                                'success': code == 1,
                            }
                except Exception as error:
                    details[key] = {'diagnostic_error': str(error)}

        with_collision = details['ik_with_collision_check']
        without_collision = details['ik_without_collision_check']
        if isinstance(with_collision, dict) and isinstance(without_collision, dict):
            if not with_collision.get('success') and without_collision.get('success'):
                details['interpretation'] = (
                    'IK works only with collision checking disabled: likely collision-scene blockage.'
                )
            elif not without_collision.get('success'):
                details['interpretation'] = (
                    'IK fails even without collision checking: investigate reachability, '
                    'target orientation, robot model, or IK solver.'
                )
            elif with_collision.get('success'):
                details['interpretation'] = (
                    'Collision-free IK exists; investigate path planning, constraints, '
                    'planning-scene state, or planner timeout.'
                )
        details['note'] = (
            'IK probes are read-only diagnostics; they do not command motion or change '
            'the original MoveGroup planning request.'
        )
        payload = json.dumps(details, sort_keys=True)
        self._emit_status(
            'APPROACH_DIAGNOSTICS',
            f'{label}: permanent failure diagnostics captured.',
            extra=payload,
        )
        self.get_logger().error(
            f'{label}: PERMANENT APPROACH FAILURE DIAGNOSTICS: {payload}'
        )

    @staticmethod
    def interpolate_pose(start_pose, end_pose, fraction):
        """Interpolate position linearly and orientation with quaternion SLERP."""
        result = Pose()
        t = float(fraction)
        result.position.x = start_pose.position.x + (
            end_pose.position.x - start_pose.position.x
        ) * t
        result.position.y = start_pose.position.y + (
            end_pose.position.y - start_pose.position.y
        ) * t
        result.position.z = start_pose.position.z + (
            end_pose.position.z - start_pose.position.z
        ) * t

        q0 = [
            start_pose.orientation.x, start_pose.orientation.y,
            start_pose.orientation.z, start_pose.orientation.w,
        ]
        q1 = [
            end_pose.orientation.x, end_pose.orientation.y,
            end_pose.orientation.z, end_pose.orientation.w,
        ]
        dot = sum(a * b for a, b in zip(q0, q1))
        if dot < 0.0:
            q1 = [-value for value in q1]
            dot = -dot
        dot = max(-1.0, min(1.0, dot))
        if dot > 0.9995:
            q = [a + t * (b - a) for a, b in zip(q0, q1)]
            norm = math.sqrt(sum(value * value for value in q))
            q = [value / norm for value in q]
        else:
            angle = math.acos(dot)
            sin_angle = math.sin(angle)
            weight0 = math.sin((1.0 - t) * angle) / sin_angle
            weight1 = math.sin(t * angle) / sin_angle
            q = [
                weight0 * a + weight1 * b for a, b in zip(q0, q1)
            ]
        (
            result.orientation.x, result.orientation.y,
            result.orientation.z, result.orientation.w,
        ) = q
        return result

    def diagnose_cartesian_segment_failure(
        self, label, waypoints, start_state,
    ):
        """Probe a failed two-pose Cartesian segment with sequential read-only IK."""
        start_pose, end_pose = waypoints[0], waypoints[-1]
        dx = end_pose.position.x - start_pose.position.x
        dy = end_pose.position.y - start_pose.position.y
        dz = end_pose.position.z - start_pose.position.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_delta = self.quaternion_difference(
            start_pose.orientation, end_pose.orientation
        )
        sample_count = min(
            80,
            max(
                2,
                int(math.ceil(distance / self.max_step)),
                int(math.ceil(orientation_delta / math.radians(1.0))),
            ),
        )
        details = {
            'diagnostic': 'failed_two_waypoint_cartesian_segment',
            'label': label,
            'group_name': self.group_name,
            'tcp_link': self.tcp_link,
            'reference_frame': self.base_frame,
            'cartesian_max_step_m': float(self.max_step),
            'cartesian_minimum_fraction': float(self.minimum_fraction),
            'cartesian_failure': self._last_cartesian_failure,
            'segment_start_pose': {
                'position_m': [
                    start_pose.position.x, start_pose.position.y, start_pose.position.z,
                ],
                'orientation_xyzw': [
                    start_pose.orientation.x, start_pose.orientation.y,
                    start_pose.orientation.z, start_pose.orientation.w,
                ],
            },
            'segment_end_pose': {
                'position_m': [
                    end_pose.position.x, end_pose.position.y, end_pose.position.z,
                ],
                'orientation_xyzw': [
                    end_pose.orientation.x, end_pose.orientation.y,
                    end_pose.orientation.z, end_pose.orientation.w,
                ],
            },
            'segment_delta_m': [dx, dy, dz],
            'segment_distance_mm': distance * 1000.0,
            'segment_orientation_delta_deg': math.degrees(orientation_delta),
            'start_joint_state_rad': (
                {
                    name: float(position)
                    for name, position in zip(
                        start_state.joint_state.name,
                        start_state.joint_state.position,
                    )
                }
                if start_state is not None else None
            ),
            'sample_count': sample_count,
            'samples_per_mode': {},
            'joint_limit_note': (
                'IK probes use MoveIt robot-model limits. Numeric limit margins '
                'are not exposed by the GetPositionIK response.'
            ),
            'motion_commanded': False,
        }

        if not self.ik_client.wait_for_service(timeout_sec=2.0):
            details['service_error'] = '/compute_ik service unavailable'
        else:
            for avoid_collisions in (True, False):
                mode = (
                    'collision_checked' if avoid_collisions
                    else 'collision_check_disabled'
                )
                seed = RobotState()
                if start_state is not None:
                    seed = start_state
                else:
                    seed.is_diff = True
                mode_result = {
                    'avoid_collisions': avoid_collisions,
                    'successful_samples': 0,
                    'first_failure': None,
                    'last_valid_joint_positions_rad': None,
                }

                for sample_index in range(1, sample_count + 1):
                    fraction = sample_index / float(sample_count)
                    sample_pose = self.interpolate_pose(
                        start_pose, end_pose, fraction
                    )
                    request = GetPositionIK.Request()
                    ik = request.ik_request
                    ik.group_name = self.group_name
                    ik.ik_link_name = self.tcp_link
                    ik.pose_stamped = PoseStamped()
                    ik.pose_stamped.header.frame_id = self.base_frame
                    ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()
                    ik.pose_stamped.pose = sample_pose
                    ik.avoid_collisions = avoid_collisions
                    ik.timeout = Duration(seconds=0.25).to_msg()
                    ik.robot_state = seed

                    try:
                        future = self.ik_client.call_async(request)
                        rclpy.spin_until_future_complete(
                            self, future, timeout_sec=1.0
                        )
                        if not future.done():
                            mode_result['first_failure'] = {
                                'sample_index': sample_index,
                                'fraction': fraction,
                                'error': 'service_call_timeout',
                            }
                            break
                        response = future.result()
                        if response is None:
                            mode_result['first_failure'] = {
                                'sample_index': sample_index,
                                'fraction': fraction,
                                'error': 'empty_service_response',
                            }
                            break

                        code = int(response.error_code.val)
                        if code != 1:
                            mode_result['first_failure'] = {
                                'sample_index': sample_index,
                                'fraction': fraction,
                                'error_code': code,
                                'error_name': self._moveit_error_name(code),
                                'pose_position_m': [
                                    sample_pose.position.x,
                                    sample_pose.position.y,
                                    sample_pose.position.z,
                                ],
                            }
                            break

                        seed = response.solution
                        mode_result['successful_samples'] += 1
                        solution_positions = dict(zip(
                            seed.joint_state.name, seed.joint_state.position
                        ))
                        mode_result['last_valid_joint_positions_rad'] = {
                            name: float(solution_positions[name])
                            for name in self.expected_joint_names
                            if name in solution_positions
                        }
                    except Exception as error:
                        mode_result['first_failure'] = {
                            'sample_index': sample_index,
                            'fraction': fraction,
                            'error': str(error),
                        }
                        break

                details['samples_per_mode'][mode] = mode_result

        checked = details['samples_per_mode'].get('collision_checked')
        unchecked = details['samples_per_mode'].get('collision_check_disabled')
        if checked and unchecked:
            if (
                checked['first_failure'] is not None
                and unchecked['first_failure'] is None
            ):
                details['interpretation'] = (
                    'The sampled IK path succeeds without collision checking but fails '
                    'with collision checking; inspect the planning-scene collision geometry.'
                )
            elif (
                checked['first_failure'] is not None
                and unchecked['first_failure'] is not None
            ):
                details['interpretation'] = (
                    'Sequential sampled IK fails even with collision checking disabled; '
                    'investigate reachability, joint limits, solver continuity, and target orientation.'
                )
            elif (
                checked['first_failure'] is None
                and unchecked['first_failure'] is None
            ):
                details['interpretation'] = (
                    'Both sampled IK chains succeed; investigate Cartesian interpolation '
                    'resolution, jump checks, and Cartesian planner behavior.'
                )

        payload = json.dumps(details, sort_keys=True)
        self._emit_status(
            'CARTESIAN_SEGMENT_DIAGNOSTICS',
            f'{label}: sequential IK diagnostics captured; no motion was commanded.',
            extra=payload,
        )
        self.get_logger().error(
            f'{label}: CARTESIAN SEGMENT DIAGNOSTICS: {payload}'
        )
        return details

    # ------------------------------------------------------------------
    # CSV loading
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
    def compute_pose_goal_plan(
        self, target_pose, label, use_measured_start_state=False,
        start_state=None, recovery_scaling=False,
    ):
        """Plan a single target using the IK/joint-spline path generator."""
        return self.compute_cartesian_path(
            [target_pose], f"{label} IK joint-space",
            use_measured_start_state=use_measured_start_state,
            start_state=start_state, recovery_scaling=recovery_scaling,
        )

    # ------------------------------------------------------------------
    # IK candidate search + continuous joint-space spline planning
    # ------------------------------------------------------------------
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
        try:
            moveit_share = get_package_share_directory("openarmx_bimanual_moveit_config")
            description_share = get_package_share_directory("openarmx_description")
            with open(os.path.join(moveit_share, "config", "joint_limits.yaml"), "r", encoding="utf-8") as f:
                moveit_data = yaml.safe_load(f) or {}
            with open(os.path.join(description_share, "config", "arm", "v10", "joint_limits.yaml"), "r", encoding="utf-8") as f:
                description_data = yaml.safe_load(f) or {}
        except Exception as error:
            raise RuntimeError(f"Could not load original MoveIt/Robot1 joint limits: {error}")
        velocity_limits, position_limits = {}, {}
        moveit_joints = moveit_data.get("joint_limits", {})
        for index, name in enumerate(self.expected_joint_names, 1):
            limit = description_data.get("joint" + str(index), {}).get("limit", {})
            lower, upper, actuator_velocity = float(limit["lower"]), float(limit["upper"]), float(limit["velocity"])
            entry = moveit_joints.get(name, {})
            if not entry.get("has_velocity_limits", False):
                raise RuntimeError(f"{name}: MoveIt velocity limit is disabled.")
            moveit_velocity = float(entry["max_velocity"])
            if not all(math.isfinite(v) for v in (lower, upper, actuator_velocity, moveit_velocity)) or lower >= upper or actuator_velocity <= 0 or moveit_velocity <= 0:
                raise RuntimeError(f"{name}: invalid configured joint limits.")
            position_limits[name] = (lower, upper)
            velocity_limits[name] = min(actuator_velocity, moveit_velocity)
        self._joint_position_limits, self._joint_velocity_limits = position_limits, velocity_limits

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
        seeds, parent_ids = [], []
        for pi, parent in enumerate(parents):
            for off in offsets:
                seed = dict(parent["q"])
                for ji, delta in zip((6,5,4,3), off):
                    seed[self.expected_joint_names[ji]] += delta
                seeds.append(seed); parent_ids.append(pi)
                if len(seeds) >= count:
                    return seeds, parent_ids
        while len(seeds) < count:
            pi = len(seeds) % len(parents)
            seed = dict(parents[pi]["q"])
            for name in self.expected_joint_names:
                lo, hi = self._joint_position_limits[name]
                seed[name] = min(hi, max(lo, seed[name] + rng.uniform(-.35,.35)))
            seeds.append(seed); parent_ids.append(pi)
        return seeds, parent_ids

    def _request_waypoint_ik(self, pose, seed, full_state, label):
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
        if not future.done() or future.result() is None or future.result().error_code.val != 1:
            return None
        result = dict(zip(future.result().solution.joint_state.name, future.result().solution.joint_state.position))
        if any(n not in result for n in self.expected_joint_names):
            return None
        result = {n: float(result[n]) for n in self.expected_joint_names}
        if not all(math.isfinite(v) for v in result.values()):
            return None
        for n, v in result.items():
            lo, hi = self._joint_position_limits[n]
            if v < lo-1e-5 or v > hi+1e-5:
                return None
        return result

    def _joint_transition_cost(self, first, second):
        cost = 0.0
        for name in self.expected_joint_names:
            lo, hi = self._joint_position_limits[name]
            weight = 1.5 if name == "openarmx_left_joint4" else 1.0
            d = (second[name]-first[name]) / max(hi-lo, 1e-6)
            cost += weight*d*d
        return cost

    def _solve_continuous_ik_path(self, waypoints, start_state, label):
        self._load_joint_limits_for_spline()
        full_state = self._current_full_joint_map(start_state)
        start_q = {n: full_state[n] for n in self.expected_joint_names}
        parents = [{"q": start_q, "cost": 0.0, "parent": -1}]
        layers = []
        rng = random.Random(20261216 + len(waypoints))
        for wi, pose in enumerate(waypoints):
            seeds, _ = self._ik_seed_candidates(parents, 8, rng)
            candidates = []
            for seed in seeds:
                solution = self._request_waypoint_ik(pose, seed, full_state, label)
                if solution is None:
                    continue
                if any(max(abs(solution[n]-c["q"][n]) for n in self.expected_joint_names) < .015 for c in candidates):
                    continue
                parent_index = min(
                    range(len(parents)),
                    key=lambda i: parents[i]["cost"] + self._joint_transition_cost(parents[i]["q"], solution)
                )
                candidates.append({
                    "q": solution,
                    "cost": parents[parent_index]["cost"] + self._joint_transition_cost(parents[parent_index]["q"], solution),
                    "parent": parent_index,
                })
            if not candidates:
                raise RuntimeError(f"No collision-checked IK solution at TCP waypoint {wi+1}/{len(waypoints)}.")
            candidates.sort(key=lambda c: c["cost"])
            parents = candidates[:4]
            layers.append(parents)
            self.get_logger().info(f"{label}: IK waypoint {wi+1}/{len(waypoints)}; {len(candidates)} candidates, {len(parents)} retained.")
        selected, selected_index = [], 0
        for layer in reversed(layers):
            item = layer[selected_index]
            selected.append(item)
            selected_index = item["parent"]
        selected.reverse()
        return [start_q] + [item["q"] for item in selected], full_state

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
        times = [0.0]
        for qa, qb in zip(joint_path[:-1], joint_path[1:]):
            dt = .05
            for n in names:
                vmax = self._joint_velocity_limits[n] * self.velocity_scale
                dt = max(dt, 1.55*abs(qb[n]-qa[n])/vmax)
            dt /= math.sqrt(self.acceleration_scale)
            times.append(times[-1]+dt)
        rows = [[q[n] for n in names] for q in joint_path]
        tangents = []
        for i in range(len(rows)):
            if i == 0 or i == len(rows)-1:
                tangents.append([0.0]*len(names))
            else:
                span = times[i+1]-times[i-1]
                tangents.append([(rows[i+1][j]-rows[i-1][j])/span for j in range(len(names))])
        ratio = 1.0
        for i in range(len(rows)-1):
            dt = times[i+1]-times[i]
            for k in range(21):
                _, vel, _ = self._hermite_sample(rows[i],rows[i+1],tangents[i],tangents[i+1],dt,k/20)
                for j,n in enumerate(names):
                    ratio = max(ratio, abs(vel[j])/(self._joint_velocity_limits[n]*self.velocity_scale))
        if ratio > 1.0:
            stretch = ratio*1.02
            times = [t*stretch for t in times]
            tangents = []
            for i in range(len(rows)):
                if i == 0 or i == len(rows)-1:
                    tangents.append([0.0]*len(names))
                else:
                    span = times[i+1]-times[i-1]
                    tangents.append([(rows[i+1][j]-rows[i-1][j])/span for j in range(len(names))])
        return times, rows, tangents

    def _check_spline_collision(self, times, rows, tangents, full_state, label):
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
                if not future.result().valid:
                    raise RuntimeError(f"Joint spline collides at segment {seg+1}, sample {k+1}/11.")

    def _build_joint_spline_trajectory(self, joint_path, full_state, label):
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
                    if q[j] < lo-1e-6 or q[j] > hi+1e-6:
                        raise RuntimeError(f"Spline exceeds {n} position limits.")
                    if abs(vel[j]) > self._joint_velocity_limits[n]*self.velocity_scale*1.001:
                        raise RuntimeError(f"Spline exceeds {n} velocity limit.")
        self._check_spline_collision(times,rows,tangents,full_state,label)
        trajectory = RobotTrajectory()
        jt = trajectory.joint_trajectory
        jt.joint_names = list(names)
        jt.header.frame_id = self.base_frame
        total = times[-1]
        sample_period = .02
        sample_times = set(sample_period*i for i in range(int(total/sample_period)+1))
        sample_times.update(times)
        sample_times.add(total)
        for t in sorted(sample_times):
            if t >= total:
                q, v, a = rows[-1], [0.0]*len(names), [0.0]*len(names)
            else:
                seg = 0
                while seg < len(times)-2 and t > times[seg+1]:
                    seg += 1
                dt = times[seg+1]-times[seg]
                q, v, a = self._hermite_sample(rows[seg],rows[seg+1],tangents[seg],tangents[seg+1],dt,max(0.0,min(1.0,(t-times[seg])/dt)))
            point = JointTrajectoryPoint()
            point.positions, point.velocities, point.accelerations = list(q), list(v), list(a)
            sec = int(t)
            nsec = int(round((t-sec)*1e9))
            if nsec >= 1_000_000_000:
                sec += 1; nsec -= 1_000_000_000
            point.time_from_start.sec, point.time_from_start.nanosec = sec, nsec
            jt.points.append(point)
        if not self.validate_trajectory(trajectory,label):
            raise RuntimeError("Generated joint trajectory failed validation.")
        self.get_logger().info(f"{label}: {len(jt.points)} spline samples, duration={total:.3f}s.")
        return trajectory

    def compute_cartesian_path(self, waypoints, label, use_measured_start_state=False, start_state=None, recovery_scaling=False):
        """Legacy method name retained for callers; no Cartesian interpolation is performed."""
        self._last_cartesian_failure = None
        if not waypoints:
            self._emit_status("PLAN_FAIL", f"{label}: no TCP waypoints.")
            return None
        original_velocity_scale = self.velocity_scale
        original_acceleration_scale = self.acceleration_scale
        try:
            planning_state = start_state
            if planning_state is None and use_measured_start_state:
                planning_state = self.build_measured_start_state()
                if planning_state is None:
                    raise RuntimeError("Measured planning start state unavailable.")
            if use_measured_start_state or recovery_scaling:
                self.velocity_scale = min(original_velocity_scale, 0.30)
                self.acceleration_scale = min(original_acceleration_scale, 0.10)
                self.get_logger().info(
                    f"{label}: recovery scaling velocity={self.velocity_scale:.2f}, "
                    f"acceleration={self.acceleration_scale:.2f}."
                )
            poses = [self.copy_pose(p) for p in waypoints]
            start_pose = self._get_tcp_fk(planning_state or RobotState(), f"{label} start FK")
            removed = 0
            if start_pose is not None:
                while poses and self.tcp_poses_match(poses[0],start_pose):
                    poses.pop(0); removed += 1
            if not poses:
                self._emit_status("WAYPOINTS_ALREADY_SATISFIED", f"{label}: all poses already satisfied.")
                return None
            joint_path, full_state = self._solve_continuous_ik_path(poses,planning_state,label)
            trajectory = self._build_joint_spline_trajectory(joint_path,full_state,label)
            self.get_logger().info(f"{label}: solved {len(poses)} original TCP targets; removed {removed} already-satisfied targets.")
            return trajectory
        except Exception as error:
            self._emit_status("PLAN_FAIL", f"{label}: {error}")
            self.get_logger().error(f"{label}: IK joint-spline planning failed: {error}")
            return None
        finally:
            self.velocity_scale = original_velocity_scale
            self.acceleration_scale = original_acceleration_scale

    # ------------------------------------------------------------------
    # Phase-1 execution backend: existing MoveIt ExecuteTrajectory action.
    # Keep this for algorithm validation; replace only in the later direct-
    # controller phase after TCP-speed timing and joint-limit checks are ready.
    # ------------------------------------------------------------------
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
                float(actual_pose.orientation.y),
                float(actual_pose.orientation.z),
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
    # Collision-aware joint-space TCP detour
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

    @staticmethod
    def plan_group_locally(self, group_id, waypoints, start_state, global_start_wp):
        """Plan one complete CSV group; never skip or locally replan waypoints."""
        label = f'Joint-spline TCP group {group_id}'
        trajectory = self.compute_cartesian_path(
            waypoints, label, start_state=start_state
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
                    transition_trajectory = self.compute_cartesian_path(
                        [next_start], transition_label, start_state=predicted_state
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
            'Initial approach, all CSV groups, group transitions, joint limits, and collision checks passed.',
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'planned_trajectory_count': sum(
                    1 for item in plan_queue if item['kind'] in ('approach', 'group', 'transition')
                ),
                'motion_issued_during_preflight': False,
            }),
        )

        if self.ready_file:
            ready_parent = os.path.dirname(self.ready_file)
            if ready_parent:
                os.makedirs(ready_parent, exist_ok=True)
            with open(self.ready_file, 'w', encoding='utf-8') as ready_stream:
                ready_stream.write('READY\\n')
                ready_stream.flush()
        if self.trigger_file:
            self.get_logger().info('Waiting for the conveyor World X trigger.')
            while not os.path.exists(self.trigger_file):
                time.sleep(0.02)

        self._start_execution_recording()
        for item in plan_queue:
            kind = item['kind']
            if kind == 'group_start':
                self._current_group_id = item['group_id']
                self._execution_record_group_id = str(item['group_id'])
                self._current_group_start_wp = item['global_start_wp']
                self._emit_status(
                    'GROUP_START',
                    f'Group {item["group_id"]} started ({item["group_index"] + 1}/{item["group_count"]}).',
                    extra=json.dumps({
                        'group_id': str(item['group_id']),
                        'group_index': item['group_index'] + 1,
                        'group_total': item['group_count'],
                        'waypoint_start': item['global_start_wp'],
                        'waypoint_end': item['global_end_wp'],
                        'total_waypoints': total_waypoints,
                    }),
                )
                continue
            if kind == 'group_end':
                self._emit_status('GROUP_END', f'Group {item["group_id"]} completed')
                continue

            if not self.execute_trajectory(
                item['trajectory'], item['label'],
                timeline_waypoints=(
                    item.get('waypoints', [item['target_pose']])
                    if kind != 'approach' else None
                ),
                timeline_start_wp=item.get('timeline_start_wp'),
            ):
                self._emit_status('EXEC_FAIL', f'{item["label"]}: execution failed; remaining motion stopped.')
                return False
            is_final_group = (
                kind == 'group' and
                item['timeline_start_wp'] + len(item['waypoints']) == total_waypoints
            )
            if not self.verify_pose(
                item['target_pose'], f'{item["label"]} endpoint',
                measurement_event=(
                    'PAINTING_START' if kind == 'approach'
                    else 'PAINTING_END' if is_final_group else None
                ),
            ):
                self._emit_status('EXEC_FAIL', f'{item["label"]}: TCP endpoint verification failed; remaining motion stopped.')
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
        help='MoveIt Cartesian velocity scaling value (valid range: (0, 1], default: 1.00).',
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
            velocity_scale=options.velocity_scale,
            acceleration_scale=options.acceleration_scale,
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
