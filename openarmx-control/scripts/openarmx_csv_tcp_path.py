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
import yaml
from collections import OrderedDict

from ament_index_python.packages import get_package_share_directory

import rclpy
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
from moveit_msgs.srv import GetCartesianPath, GetPositionIK, GetPositionFK
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.duration import Duration
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from sensor_msgs.msg import JointState


class OpenArmXCSVCircle(Node):
    """Execute a CSV-defined TCP path on the OpenArmX left arm.

    Publishes monitoring events to /monitor_status so an external UI can
    observe progress and failure causes in real time.
    """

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
        self.tcp_speed = 0.5 # float(tcp_speed)
        self._joint_velocity_limits = None

        # User-adjustable per-joint acceleration limits (rad/s^2).
        # These are explicit planning limits, not verified manufacturer ratings.
        # Set each value to a confirmed safe value for the installed robot.
        self.joint_acceleration_limits = {
            'openarmx_left_joint1': 50.0,
            'openarmx_left_joint2': 50.0,
            'openarmx_left_joint3': 20.0,
            'openarmx_left_joint4': 20.0,
            'openarmx_left_joint5': 60.0,
            'openarmx_left_joint6': 60.0,
            'openarmx_left_joint7': 60.0,
        }
        # User-adjustable per-joint jerk limits (rad/s^3).
        # Initial values are approximately 2x the configured acceleration
        # numbers as requested; this is a tuning starting point, not a
        # universal physical relationship or a manufacturer-rated limit.
        self.joint_jerk_limits = {
            'openarmx_left_joint1': 100.0,
            'openarmx_left_joint2': 100.0,
            'openarmx_left_joint3': 40.0,
            'openarmx_left_joint4': 40.0,
            'openarmx_left_joint5': 120.0,
            'openarmx_left_joint6': 120.0,
            'openarmx_left_joint7': 120.0,
        }
        if not math.isfinite(self.tcp_speed) or self.tcp_speed <= 0.0:
            raise ValueError(
                f"tcp_speed must be greater than 0; received {self.tcp_speed}."
            )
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
        self.get_logger().info(f'Planning TCP pose goal: {label}')
        is_initial_approach = label.startswith('Initial approach')

        if not self.collision_checking_enabled and not is_initial_approach:
            self.get_logger().info(
                f'{label}: using collision-check-free Cartesian planning in simulation.'
            )
            return self.compute_cartesian_path(
                [target_pose],
                f'{label} Cartesian (collision checking disabled)',
                use_measured_start_state=use_measured_start_state,
                start_state=start_state,
                recovery_scaling=recovery_scaling,
            )

        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            if label.startswith('Initial approach'):
                self._diagnose_initial_approach_failure(
                    label, target_pose, 'move_action_server_unavailable'
                )
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: /move_action server unavailable.'
            )
            self.get_logger().error('/move_action server is unavailable.')
            return None

        if is_initial_approach:
            # Try distinct OMPL planners and progressively larger search budgets.
            # Empty planner_id lets MoveIt use the configured pipeline default.
            planning_profiles = [
                ('RRTConnectkConfigDefault', 5, 8.0),
                ('RRTConnectkConfigDefault', 15, 15.0),
                ('RRTkConfigDefault', 12, 15.0),
                ('PRMkConfigDefault', 12, 15.0),
                ('', 20, 20.0),
            ]
        else:
            planning_profiles = [
                ('', self.planning_attempts, self.planning_time),
            ]

        last_failure_stage = 'move_group_planning_failed'
        last_moveit_result = None
        last_action_status = None

        for profile_index, (planner_id, attempts, allowed_time) in enumerate(
            planning_profiles, start=1
        ):
            goal = MoveGroup.Goal()
            goal.request.group_name = self.group_name
            goal.request.planner_id = planner_id
            goal.request.num_planning_attempts = attempts
            goal.request.allowed_planning_time = allowed_time

            if use_measured_start_state or recovery_scaling:
                goal.request.max_velocity_scaling_factor = min(self.velocity_scale, 0.30)
                goal.request.max_acceleration_scaling_factor = min(
                    self.acceleration_scale, 0.10
                )
            else:
                goal.request.max_velocity_scaling_factor = self.velocity_scale
                goal.request.max_acceleration_scaling_factor = self.acceleration_scale

            if start_state is not None:
                goal.request.start_state = copy.deepcopy(start_state)
            elif use_measured_start_state:
                measured_state = self.build_measured_start_state()
                if measured_state is None:
                    self._emit_status(
                        'RECOVERY_ABORT',
                        f'{label}: measured start state is not safe or current.'
                    )
                    return None
                goal.request.start_state = measured_state
            else:
                goal.request.start_state = RobotState()
                goal.request.start_state.is_diff = True

            constraints = Constraints()

            pc = PositionConstraint()
            pc.header.frame_id = self.base_frame
            pc.link_name = self.tcp_link
            pc.weight = 1.0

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
            pc.constraint_region = volume
            constraints.position_constraints.append(pc)

            oc = OrientationConstraint()
            oc.header.frame_id = self.base_frame
            oc.link_name = self.tcp_link
            oc.orientation = target_pose.orientation
            oc.absolute_x_axis_tolerance = self.approach_orientation_tolerance
            oc.absolute_y_axis_tolerance = self.approach_orientation_tolerance
            oc.absolute_z_axis_tolerance = self.approach_orientation_tolerance
            oc.weight = 1.0
            constraints.orientation_constraints.append(oc)

            goal.request.goal_constraints.append(constraints)
            goal.planning_options.plan_only = True
            goal.planning_options.look_around = False
            goal.planning_options.replan = False

            planner_label = planner_id or 'MoveIt pipeline default'
            self.get_logger().info(
                f'{label}: MoveGroup attempt {profile_index}/{len(planning_profiles)}; '
                f'planner={planner_label}, attempts={attempts}, '
                f'allowed_time={allowed_time:.1f}s.'
            )

            send_future = self.move_group_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=30.0)
            if not send_future.done():
                last_failure_stage = 'goal_submission_timeout'
                self.get_logger().warning(
                    f'{label}: {planner_label} goal submission timed out; '
                    'trying the next MoveGroup profile.'
                )
                continue

            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                last_failure_stage = 'move_group_goal_rejected'
                self.get_logger().warning(
                    f'{label}: {planner_label} goal rejected; '
                    'trying the next MoveGroup profile.'
                )
                continue

            result_future = goal_handle.get_result_async()
            result_timeout = max(allowed_time + 8.0, 12.0)
            rclpy.spin_until_future_complete(
                self, result_future, timeout_sec=result_timeout
            )
            if not result_future.done():
                last_failure_stage = 'planning_result_timeout'
                last_action_status = getattr(goal_handle, 'status', None)
                self.get_logger().warning(
                    f'{label}: {planner_label} exceeded {result_timeout:.1f}s; '
                    'cancelling this attempt and trying the next profile.'
                )
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(
                    self, cancel_future, timeout_sec=3.0
                )
                continue

            result = result_future.result()
            moveit_result = result.result
            last_moveit_result = moveit_result
            last_action_status = getattr(result, 'status', None)

            if moveit_result.error_code.val != 1:
                self.get_logger().warning(
                    f'{label}: {planner_label} failed with '
                    f'{self._moveit_error_name(moveit_result.error_code.val)} '
                    f'({moveit_result.error_code.val}); trying next profile.'
                )
                continue

            trajectory = moveit_result.planned_trajectory
            if self.validate_trajectory(
                trajectory, f'{label} [{planner_label}]'
            ):
                self.get_logger().info(
                    f'{label}: MoveGroup succeeded with {planner_label} '
                    f'on attempt profile {profile_index}/{len(planning_profiles)}.'
                )
                return trajectory

            last_failure_stage = 'planned_trajectory_validation_failed'
            self.get_logger().warning(
                f'{label}: {planner_label} returned an invalid trajectory; '
                'trying the next MoveGroup profile.'
            )

        if is_initial_approach:
            self._diagnose_initial_approach_failure(
                label, target_pose, last_failure_stage,
                moveit_result=last_moveit_result,
                action_status=last_action_status,
            )
        self._emit_status(
            'PLAN_FAIL',
            f'{label}: all {len(planning_profiles)} MoveGroup planning profiles failed.'
        )
        self.get_logger().error(
            f'{label}: all {len(planning_profiles)} MoveGroup planning profiles failed.'
        )
        return None

    # ------------------------------------------------------------------
    # Cartesian path planning
    # ------------------------------------------------------------------
    def tcp_poses_match(self, first, second):
        dx = first.position.x - second.position.x
        dy = first.position.y - second.position.y
        dz = first.position.z - second.position.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_error = self.quaternion_difference(
            first.orientation, second.orientation
        )
        return (
            distance <= self.stable_position_tolerance
            and orientation_error <= self.stable_orientation_tolerance
        )

    def compute_cartesian_path(
        self, waypoints, label, use_measured_start_state=False,
        start_state=None, recovery_scaling=False,
    ):
        self._last_cartesian_failure = None
        self.get_logger().info(f'Computing Cartesian TCP path: {label}')

        if not self.cartesian_client.wait_for_service(timeout_sec=10.0):
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: /compute_cartesian_path service unavailable.'
            )
            self.get_logger().error(
                '/compute_cartesian_path service unavailable.'
            )
            return None

        request = GetCartesianPath.Request()
        request.header.frame_id = self.base_frame
        request.header.stamp = self.get_clock().now().to_msg()
        if start_state is not None:
            request.start_state = start_state
        elif use_measured_start_state:
            measured_state = self.build_measured_start_state()
            if measured_state is None:
                self._emit_status(
                    'RECOVERY_ABORT',
                    f'{label}: measured start state is not safe or current.'
                )
                return None
            request.start_state = measured_state
        else:
            request.start_state = RobotState()
            request.start_state.is_diff = True
        request.group_name = self.group_name
        request.link_name = self.tcp_link

        planning_waypoints = [self.copy_pose(p) for p in waypoints]
        start_pose = self._get_tcp_fk(
            request.start_state, f'{label} Cartesian start state'
        )
        removed_start_waypoints = 0
        if start_pose is not None:
            while (
                planning_waypoints
                and self.tcp_poses_match(planning_waypoints[0], start_pose)
            ):
                planning_waypoints.pop(0)
                removed_start_waypoints += 1

        if removed_start_waypoints:
            self.get_logger().info(
                f'{label}: treating {removed_start_waypoints} leading CSV waypoint(s) '
                'as already satisfied at the planning start pose; source CSV is unchanged.'
            )

        if not planning_waypoints:
            self._emit_status(
                'WAYPOINTS_ALREADY_SATISFIED',
                f'{label}: every requested waypoint already matches the planning start pose.',
            )
            return None

        request.waypoints = planning_waypoints
        request.max_step = self.max_step
        request.jump_threshold = self.jump_threshold
        request.avoid_collisions = self.collision_checking_enabled
        if (use_measured_start_state or recovery_scaling) and self.collision_checking_enabled:
            request.max_velocity_scaling_factor = min(self.velocity_scale, 0.30)
            request.max_acceleration_scaling_factor = min(
                self.acceleration_scale, 0.10
            )
            self.get_logger().info(
                f'{label}: recovery scaling velocity=0.30, acceleration=0.10.'
            )
        else:
            request.max_velocity_scaling_factor = self.velocity_scale
            request.max_acceleration_scaling_factor = self.acceleration_scale

        future = self.cartesian_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=60.0)
        if not future.done():
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: Cartesian request timed out (60s).'
            )
            self.get_logger().error(f'{label}: Cartesian request timed out.')
            return None

        response = future.result()
        if response is None:
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: no Cartesian response.'
            )
            self.get_logger().error(f'{label}: no Cartesian response.')
            return None
        if response.error_code.val != 1:
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: Cartesian planning failed with '
                f'error_code={response.error_code.val}.'
            )
            self.get_logger().error(
                f'{label}: Cartesian planning failed; '
                f'error={response.error_code.val}'
            )
            return None

        fraction = response.fraction
        self.get_logger().info(f'{label}: Cartesian fraction={fraction:.4f}')
        if fraction < self.minimum_fraction:
            partial = response.solution.joint_trajectory
            self._last_cartesian_failure = {
                'fraction': float(fraction),
                'error_code': int(response.error_code.val),
                'partial_point_count': len(partial.points),
                'partial_joint_names': list(partial.joint_names),
                'partial_endpoint_positions_rad': (
                    [float(value) for value in partial.points[-1].positions]
                    if partial.points else None
                ),
            }
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: Cartesian fraction {fraction:.4f} < '
                f'required {self.minimum_fraction:.4f} '
                f'(path partially unreachable).'
            )
            self.get_logger().error(
                f'{label}: fraction too low; required={self.minimum_fraction:.4f}, '
                f'actual={fraction:.4f}'
            )
            return None

        trajectory = response.solution
        if not self.validate_trajectory(trajectory, label):
            self._emit_status(
                'PLAN_FAIL',
                f'{label}: Cartesian trajectory validation failed.'
            )
            return None
        return trajectory

    # ------------------------------------------------------------------
    # Execution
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

    def recover_single_pose(self, target_pose, label):
        """Replan one failed TCP target from fresh measured robot state."""
        measured_state = self.build_measured_start_state()
        if measured_state is None:
            detail = dict(self._last_stationary_diagnostics)
            self._emit_status(
                'RECOVERY_ABORT',
                f'{label}: robot is not confirmed stationary; recovery stopped.',
                extra=json.dumps(detail, sort_keys=True),
            )
            return False

        self._emit_status(
            'RECOVERY_START',
            f'{label}: replanning from the measured robot state.',
        )

        trajectory = self.compute_cartesian_path(
            [target_pose],
            f'{label} Cartesian recovery',
            use_measured_start_state=True,
        )

        if trajectory is None:
            self._emit_status(
                'RECOVERY_MOVEGROUP',
                f'{label}: Cartesian recovery unavailable; trying MoveGroup.',
            )
            trajectory = self.compute_pose_goal_plan(
                target_pose,
                f'{label} MoveGroup recovery',
                use_measured_start_state=True,
            )

        if trajectory is None:
            self._emit_status(
                'RECOVERY_ABORT',
                f'{label}: neither Cartesian nor MoveGroup found a valid path.',
            )
            return False

        if not self.execute_trajectory(trajectory, f'{label} recovery'):
            self._emit_status(
                'RECOVERY_ABORT',
                f'{label}: recovery trajectory execution failed.',
            )
            return False

        if not self.verify_pose(target_pose, f'{label} after recovery'):
            if (
                self.get_stable_joint_state() is None
                or self.get_current_tcp_pose() is None
            ):
                self._emit_status(
                    'RECOVERY_ABORT',
                    f'{label}: robot state could not be confirmed after recovery.',
                )
                return False
            self._emit_status(
                'RECOVERY_TOLERANCE_WARNING',
                f'{label}: execution completed and robot state is valid, but '
                'the configured TCP verification tolerance was not met. '
                'Continuing from the measured state.',
            )

        self._emit_status(
            'RECOVERY_END',
            f'{label}: recovery motion completed; continuing from measured state.',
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
    def _solve_detour_goal_ik(self, target_pose, start_state, label):
        if not self.ik_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error(
                f'{label}: /compute_ik service unavailable for detour planning.'
            )
            return None

        start_positions = dict(zip(
            start_state.joint_state.name,
            start_state.joint_state.position,
        ))
        if any(name not in start_positions for name in self.expected_joint_names):
            self.get_logger().error(
                f'{label}: detour start state is missing one or more left-arm joints.'
            )
            return None

        # Seed endpoint IK from the last valid Cartesian sample when available.
        # The original start_state is still retained as the OMPL path start.
        seed_state = copy.deepcopy(start_state)
        partial = self._last_cartesian_failure or {}
        partial_names = partial.get('partial_joint_names') or []
        partial_positions = partial.get('partial_endpoint_positions_rad') or []
        partial_seed_used = False
        if (
            len(partial_names) == len(partial_positions)
            and all(name in partial_names for name in self.expected_joint_names)
        ):
            partial_map = dict(zip(partial_names, partial_positions))
            if all(
                math.isfinite(float(partial_map[name]))
                for name in self.expected_joint_names
            ):
                seed_positions = dict(zip(
                    seed_state.joint_state.name,
                    seed_state.joint_state.position,
                ))
                seed_positions.update({
                    name: float(partial_map[name])
                    for name in self.expected_joint_names
                })
                seed_state.joint_state.position = [
                    float(seed_positions[name]) for name in seed_state.joint_state.name
                ]
                partial_seed_used = True

        reference_positions = dict(zip(
            seed_state.joint_state.name,
            seed_state.joint_state.position,
        ))
        if any(name not in reference_positions for name in self.expected_joint_names):
            self.get_logger().error(
                f'{label}: IK continuation seed is missing one or more left-arm joints.'
            )
            return None

        # Deterministic redundant-joint exploration around the last valid sample.
        # Joint 7 is the primary redundancy axis; joints 6, 5, and 4 provide
        # additional nearby branches without changing the requested TCP pose.
        seed_offsets = [
            (0.00, 0.00, 0.00, 0.00),
            (0.20, 0.00, 0.00, 0.00),
            (-0.20, 0.00, 0.00, 0.00),
            (0.40, 0.00, 0.00, 0.00),
            (-0.40, 0.00, 0.00, 0.00),
            (0.60, 0.00, 0.00, 0.00),
            (-0.60, 0.00, 0.00, 0.00),
            (0.00, 0.20, 0.00, 0.00),
            (0.00, -0.20, 0.00, 0.00),
            (0.00, 0.40, 0.00, 0.00),
            (0.00, -0.40, 0.00, 0.00),
            (0.00, 0.00, 0.20, 0.00),
            (0.00, 0.00, -0.20, 0.00),
            (0.00, 0.00, 0.40, 0.00),
            (0.00, 0.00, -0.40, 0.00),
            (0.00, 0.00, 0.00, 0.20),
            (0.00, 0.00, 0.00, -0.20),
            (0.25, 0.20, 0.00, 0.00),
            (-0.25, -0.20, 0.00, 0.00),
            (0.25, 0.00, 0.20, 0.00),
            (-0.25, 0.00, -0.20, 0.00),
        ]
        best_state = None
        best_score = float('inf')
        successful_candidates = 0
        failed_candidates = []

        for candidate_index, offsets in enumerate(seed_offsets, 1):
            joint7_offset, joint6_offset, joint5_offset, joint4_offset = offsets
            seed = copy.deepcopy(seed_state)
            seed_positions = dict(zip(
                seed.joint_state.name,
                seed.joint_state.position,
            ))
            for joint_index, offset in (
                (6, joint7_offset),
                (5, joint6_offset),
                (4, joint5_offset),
                (3, joint4_offset),
            ):
                joint_name = self.expected_joint_names[joint_index]
                seed_positions[joint_name] = (
                    float(reference_positions[joint_name]) + offset
                )
            seed.joint_state.position = [
                float(seed_positions[name]) for name in seed.joint_state.name
            ]

            request = GetPositionIK.Request()
            ik = request.ik_request
            ik.group_name = self.group_name
            ik.ik_link_name = self.tcp_link
            ik.pose_stamped = PoseStamped()
            ik.pose_stamped.header.frame_id = self.base_frame
            ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()
            ik.pose_stamped.pose = self.copy_pose(target_pose)
            ik.avoid_collisions = self.collision_checking_enabled
            ik.timeout = Duration(seconds=1.20).to_msg()
            ik.robot_state = seed

            future = self.ik_client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
            if not future.done():
                failed_candidates.append({
                    'candidate': candidate_index,
                    'offsets_rad': list(offsets),
                    'reason': 'service_call_timeout',
                })
                continue

            response = future.result()
            if response is None or response.error_code.val != 1:
                failed_candidates.append({
                    'candidate': candidate_index,
                    'offsets_rad': list(offsets),
                    'reason': (
                        'empty_service_response' if response is None
                        else self._moveit_error_name(response.error_code.val)
                    ),
                })
                continue

            solution_positions = dict(zip(
                response.solution.joint_state.name,
                response.solution.joint_state.position,
            ))
            if any(name not in solution_positions for name in self.expected_joint_names):
                failed_candidates.append({
                    'candidate': candidate_index,
                    'offsets_rad': list(offsets),
                    'reason': 'incomplete_left_arm_solution',
                })
                continue

            deltas = [
                float(solution_positions[name]) - float(reference_positions[name])
                for name in self.expected_joint_names
            ]
            maximum_joint_delta = max(abs(value) for value in deltas)
            score = sum(value * value for value in deltas) + 0.25 * maximum_joint_delta ** 2
            successful_candidates += 1

            if score < best_score:
                best_score = score
                state = RobotState()
                state.joint_state.name = list(self.expected_joint_names)
                state.joint_state.position = [
                    float(solution_positions[name]) for name in self.expected_joint_names
                ]
                state.is_diff = True
                best_state = state

        self._emit_status(
            'TCP_DETOUR_IK_SEED_SEARCH',
            f'{label}: endpoint IK continuation search completed with collision checking enabled.',
            extra=json.dumps({
                'seed_candidates': len(seed_offsets),
                'successful_candidates': successful_candidates,
                'failed_candidates': failed_candidates,
                'partial_cartesian_seed_used': partial_seed_used,
                'partial_cartesian_points': partial.get('partial_point_count'),
                'selected_objective': best_score if best_state is not None else None,
                'collision_checking': True,
                'joint_limit_enforcement': 'MoveIt robot model',
                'original_detour_start_state_preserved': True,
            }),
        )
        if best_state is None:
            self.get_logger().error(
                f'{label}: all {len(seed_offsets)} collision-checked endpoint IK '
                'continuation candidates failed.'
            )
            return None

        self.get_logger().info(
            f'{label}: selected the smoothest of {successful_candidates} '
            'collision-checked endpoint IK solutions; '
            f'partial Cartesian seed used={partial_seed_used}.'
        )
        return best_state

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

    def _load_joint_velocity_limits(self):
        """Load the lower of the configured actuator and MoveIt velocity limits."""
        if self._joint_velocity_limits is not None:
            return

        try:
            moveit_share = get_package_share_directory(
                "openarmx_bimanual_moveit_config"
            )
            description_share = get_package_share_directory("openarmx_description")
            with open(
                os.path.join(moveit_share, "config", "joint_limits.yaml"),
                "r", encoding="utf-8",
            ) as stream:
                moveit_data = yaml.safe_load(stream) or {}
            with open(
                os.path.join(
                    description_share, "config", "arm", "v10",
                    "joint_limits.yaml",
                ),
                "r", encoding="utf-8",
            ) as stream:
                description_data = yaml.safe_load(stream) or {}
        except Exception as error:
            raise RuntimeError(
                f"Could not load MoveIt/actuator joint velocity limits: {error}"
            )

        moveit_joints = moveit_data.get("joint_limits", {})
        velocity_limits = {}
        for index, name in enumerate(self.expected_joint_names, 1):
            actuator_entry = (
                description_data.get("joint" + str(index), {}).get("limit", {})
            )
            moveit_entry = moveit_joints.get(name, {})
            if not moveit_entry.get("has_velocity_limits", False):
                raise RuntimeError(
                    f"{name}: MoveIt velocity limit is disabled or missing."
                )
            try:
                actuator_velocity = float(actuator_entry["velocity"])
                moveit_velocity = float(moveit_entry["max_velocity"])
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"{name}: configured velocity limit is invalid: {error}"
                )
            if (
                not math.isfinite(actuator_velocity)
                or not math.isfinite(moveit_velocity)
                or actuator_velocity <= 0.0
                or moveit_velocity <= 0.0
            ):
                raise RuntimeError(
                    f"{name}: configured velocity limits must be finite and positive."
                )
            velocity_limits[name] = min(actuator_velocity, moveit_velocity)

        self._joint_velocity_limits = velocity_limits
        self.get_logger().info(
            "Joint velocity limits loaded (min actuator/MoveIt): "
            + "; ".join(
                f"{name}={velocity_limits[name]:.6f} rad/s"
                for name in self.expected_joint_names
            )
        )

    def _combine_planned_trajectories(self, plan_queue, label):
        """Join existing planned joint paths without changing their positions."""
        motion_kinds = ('approach', 'group_segment', 'transition')
        motion_items = [item for item in plan_queue if item.get('kind') in motion_kinds]
        if not motion_items:
            raise RuntimeError(f'{label}: no planned motion segments are available.')

        current = self._joint_state
        if (
            current is None or self._joint_state_received_at is None
            or time.monotonic() - self._joint_state_received_at > 0.5
        ):
            current = self.get_stable_joint_state(timeout_sec=5.0)
        if current is None or len(current.name) != len(current.position):
            raise RuntimeError(f'{label}: fresh joint feedback is unavailable.')

        current_map = {
            name: float(value) for name, value in zip(current.name, current.position)
            if math.isfinite(float(value))
        }
        missing = [name for name in self.expected_joint_names if name not in current_map]
        if missing:
            raise RuntimeError(f'{label}: current joint state is missing: ' + ', '.join(missing))

        combined = RobotTrajectory()
        combined.joint_trajectory.joint_names = list(self.expected_joint_names)
        combined.joint_trajectory.header = copy.deepcopy(
            motion_items[0]['trajectory'].joint_trajectory.header
        )
        start_point = type(motion_items[0]['trajectory'].joint_trajectory.points[0])()
        start_point.positions = [float(current_map[name]) for name in self.expected_joint_names]
        combined.joint_trajectory.points.append(start_point)
        previous = list(start_point.positions)
        maximum_boundary_gap = 0.05

        for item in motion_items:
            segment = item['trajectory'].joint_trajectory
            segment_label = item.get('label', label)
            if list(segment.joint_names) != self.expected_joint_names or not segment.points:
                raise RuntimeError(f'{label}: {segment_label} has an empty path or unexpected joint order.')
            first = [float(v) for v in segment.points[0].positions]
            if len(first) != len(previous) or not all(math.isfinite(v) for v in first):
                raise RuntimeError(f'{label}: {segment_label} has an invalid starting point.')
            gap = max(abs(first[i] - previous[i]) for i in range(len(previous)))
            if gap > maximum_boundary_gap:
                raise RuntimeError(
                    f'{label}: discontinuous planned boundary before {segment_label}; '
                    f'maximum joint gap={gap:.6f} rad.'
                )

            for point_index, source_point in enumerate(segment.points):
                positions = [float(v) for v in source_point.positions]
                if len(positions) != len(self.expected_joint_names) or not all(math.isfinite(v) for v in positions):
                    raise RuntimeError(
                        f'{label}: {segment_label} has invalid positions at point {point_index + 1}.'
                    )
                if max(abs(positions[i] - previous[i]) for i in range(len(previous))) <= 1e-8:
                    continue
                point = type(source_point)()
                point.positions = positions
                combined.joint_trajectory.points.append(point)
                previous = positions

        if len(combined.joint_trajectory.points) < 2:
            raise RuntimeError(f'{label}: combined path has fewer than two points.')
        self.get_logger().info(
            f'{label}: combined {len(motion_items)} planned segment(s) into '
            f'{len(combined.joint_trajectory.points)} joint waypoint(s); '
            'original planned joint positions were retained.'
        )
        return combined

    def _retime_trajectory_for_tcp_speed(self, trajectory, label):
        """Retimestamp an existing trajectory using TCP speed and joint limits."""
        jt = trajectory.joint_trajectory
        if (
            len(jt.points) < 2
            or list(jt.joint_names) != self.expected_joint_names
        ):
            raise RuntimeError(
                f"{label}: trajectory needs at least two points and the expected joints."
            )
        if (
            not math.isfinite(self.tcp_speed)
            or self.tcp_speed <= 0.0
            or not 0.0 < self.velocity_scale <= 1.0
            or not 0.0 < self.acceleration_scale <= 1.0
        ):
            raise RuntimeError(
                f"{label}: invalid TCP speed or velocity/acceleration scaling."
            )

        self._load_joint_velocity_limits()

        acceleration_limits = {}
        for name in self.expected_joint_names:
            try:
                configured_limit = float(self.joint_acceleration_limits[name])
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"{label}: {name} acceleration limit is missing or invalid: {error}"
                )
            if not math.isfinite(configured_limit) or configured_limit <= 0.0:
                raise RuntimeError(
                    f"{label}: {name} acceleration limit must be finite and positive."
                )
            acceleration_limits[name] = (
                configured_limit * self.acceleration_scale
            )

        jerk_limits = {}
        for name in self.expected_joint_names:
            try:
                configured_limit = float(self.joint_jerk_limits[name])
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"{label}: {name} jerk limit is missing or invalid: {error}"
                )
            if not math.isfinite(configured_limit) or configured_limit <= 0.0:
                raise RuntimeError(
                    f"{label}: {name} jerk limit must be finite and positive."
                )
            jerk_limits[name] = configured_limit

        joint_state = self._joint_state
        if (
            joint_state is None
            or self._joint_state_received_at is None
            or time.monotonic() - self._joint_state_received_at > 0.5
        ):
            joint_state = self.get_stable_joint_state(timeout_sec=5.0)
        if joint_state is None:
            raise RuntimeError(
                f"{label}: fresh joint state unavailable for TCP FK retiming."
            )

        full_joint_map = {}
        if len(joint_state.name) != len(joint_state.position):
            raise RuntimeError(
                f"{label}: current joint-state name/position arrays do not match."
            )
        for name, value in zip(joint_state.name, joint_state.position):
            value = float(value)
            if math.isfinite(value):
                full_joint_map[name] = value
        missing = [
            name for name in self.expected_joint_names
            if name not in full_joint_map
        ]
        if missing:
            raise RuntimeError(
                f"{label}: current joint state is missing: " + ", ".join(missing)
            )

        qrows = []
        tcp_poses = []
        for point_index, point in enumerate(jt.points):
            q = [float(value) for value in point.positions]
            if (
                len(q) != len(self.expected_joint_names)
                or not all(math.isfinite(value) for value in q)
            ):
                raise RuntimeError(
                    f"{label}: invalid joint positions at trajectory point "
                    f"{point_index + 1}."
                )

            merged = dict(full_joint_map)
            merged.update(dict(zip(self.expected_joint_names, q)))
            state = RobotState()
            state.joint_state.name = list(merged.keys())
            state.joint_state.position = [
                float(merged[name]) for name in state.joint_state.name
            ]
            state.is_diff = True
            pose = self._get_tcp_fk(
                state,
                f"{label} TCP-speed FK {point_index + 1}/{len(jt.points)}",
            )
            if pose is None:
                raise RuntimeError(
                    f"{label}: TCP FK failed at trajectory point {point_index + 1}."
                )
            qrows.append(q)
            tcp_poses.append(pose)

        segment_distances = []
        for index in range(1, len(tcp_poses)):
            first = tcp_poses[index - 1].position
            second = tcp_poses[index].position
            dx = second.x - first.x
            dy = second.y - first.y
            dz = second.z - first.z
            segment_distances.append(math.sqrt(dx * dx + dy * dy + dz * dz))

        # Each segment must satisfy both the requested TCP translation speed
        # and every joint's configured velocity limit times velocity_scale.
        # The longer required duration is selected.
        times = [0.0]
        tcp_time_sum = 0.0
        joint_time_sum = 0.0
        tcp_dominant_segments = 0
        joint_dominant_segments = 0
        max_initial_segment = {
            'index': -1, 'duration': 0.0, 'tcp_duration': 0.0,
            'joint_duration': 0.0, 'joint': 'n/a',
        }
        max_initial_joint_step = {
            'index': -1, 'delta': 0.0, 'duration': 0.0, 'joint': 'n/a',
        }
        for index, distance in enumerate(segment_distances):
            dt_tcp = 1.55 * distance / self.tcp_speed
            dt_joint = 0.0
            dt_joint_name = 'n/a'
            dt_joint_delta = 0.0
            for joint_index, name in enumerate(self.expected_joint_names):
                allowed_velocity = (
                    self._joint_velocity_limits[name] * self.velocity_scale
                )
                delta_q = abs(
                    qrows[index + 1][joint_index] - qrows[index][joint_index]
                )
                candidate_dt = 1.55 * delta_q / allowed_velocity
                if candidate_dt > dt_joint:
                    dt_joint = candidate_dt
                    dt_joint_name = name
                    dt_joint_delta = delta_q
            dt = max(dt_tcp, dt_joint, 1e-5)
            tcp_time_sum += dt_tcp
            joint_time_sum += dt_joint
            if dt_tcp >= dt_joint:
                tcp_dominant_segments += 1
            else:
                joint_dominant_segments += 1
            if dt > max_initial_segment['duration']:
                max_initial_segment = {
                    'index': index + 1, 'duration': dt,
                    'tcp_duration': dt_tcp, 'joint_duration': dt_joint,
                    'joint': dt_joint_name,
                }
            if dt_joint > max_initial_joint_step['duration']:
                max_initial_joint_step = {
                    'index': index + 1, 'delta': dt_joint_delta,
                    'duration': dt_joint, 'joint': dt_joint_name,
                }

            times.append(times[-1] + dt)

        initial_duration = times[-1]
        self.get_logger().info(
            f'{label}: RETIME_BASELINE points={len(qrows)} segments={len(segment_distances)}; '
            f'initial_duration={initial_duration:.3f}s; '
            f'sum_tcp_required={tcp_time_sum:.3f}s; '
            f'sum_joint_required={joint_time_sum:.3f}s; '
            f'tcp_dominant_segments={tcp_dominant_segments}; '
            f'joint_dominant_segments={joint_dominant_segments}; '
            f'longest_segment={max_initial_segment["index"]} '
            f'({max_initial_segment["duration"]:.4f}s, '
            f'tcp={max_initial_segment["tcp_duration"]:.4f}s, '
            f'joint={max_initial_segment["joint_duration"]:.4f}s, '
            f'joint_name={max_initial_segment["joint"]}); '
            f'largest_joint_step_segment={max_initial_joint_step["index"]} '
            f'({max_initial_joint_step["joint"]}, '
            f'delta={max_initial_joint_step["delta"]:.5f}rad, '
            f'required={max_initial_joint_step["duration"]:.4f}s).'
        )
        self.get_logger().info(
            f'{label}: RETIME_LIMITS velocity_scale={self.velocity_scale:.3f}; '
            f'acceleration_scale={self.acceleration_scale:.3f}; '
            + '; '.join(
                f'{name}: vmax={self._joint_velocity_limits[name] * self.velocity_scale:.5f}rad/s, '
                f'amax={acceleration_limits[name]:.5f}rad/s^2'
                for name in self.expected_joint_names
            )
        )

        def set_time(point, elapsed):
            seconds = int(elapsed)
            nanoseconds = int(round((elapsed - seconds) * 1e9))
            if nanoseconds >= 1_000_000_000:
                seconds += 1
                nanoseconds -= 1_000_000_000
            point.time_from_start.sec = seconds
            point.time_from_start.nanosec = nanoseconds

        def calculate_point_profiles():
            velocities = []
            accelerations = []
            for index in range(len(qrows)):
                left, right = (
                    (0, 1) if index == 0 else
                    (
                        (len(qrows) - 2, len(qrows) - 1)
                        if index == len(qrows) - 1
                        else (index - 1, index + 1)
                    )
                )
                span = times[right] - times[left]
                if index in (0, len(qrows) - 1):
                    velocities.append([0.0] * len(self.expected_joint_names))
                else:
                    velocities.append([
                        (qrows[right][joint_index] - qrows[left][joint_index]) / span
                        for joint_index in range(len(self.expected_joint_names))
                    ])
                if index in (0, len(qrows) - 1):
                    accelerations.append(
                        [0.0] * len(self.expected_joint_names)
                    )
                else:
                    dt_left = times[index] - times[index - 1]
                    dt_right = times[index + 1] - times[index]
                    accelerations.append([
                        2.0 * (
                            (
                                (qrows[index + 1][joint_index] - qrows[index][joint_index])
                                / dt_right
                            )
                            - (
                                (qrows[index][joint_index] - qrows[index - 1][joint_index])
                                / dt_left
                            )
                        ) / (dt_left + dt_right)
                        for joint_index in range(len(self.expected_joint_names))
                    ])
            return velocities, accelerations

        def calculate_point_jerks(point_accelerations):
            jerks = []
            for index in range(len(qrows) - 1):
                dt = times[index + 1] - times[index]
                jerks.append([
                    (point_accelerations[index + 1][joint_index]
                     - point_accelerations[index][joint_index]) / dt
                    for joint_index in range(len(self.expected_joint_names))
                ])
            return jerks

        def profile_limit_metrics(point_velocities, point_accelerations, point_jerks):
            worst_velocity = {
                'ratio': 0.0, 'joint': 'n/a', 'waypoint': -1, 'value': 0.0,
                'limit': 0.0,
            }
            worst_acceleration = {
                'ratio': 0.0, 'joint': 'n/a', 'waypoint': -1, 'value': 0.0,
                'limit': 0.0,
            }
            worst_jerk = {
                'ratio': 0.0, 'joint': 'n/a', 'segment': -1, 'value': 0.0,
                'limit': 0.0,
            }
            for index in range(len(qrows)):
                for joint_index, name in enumerate(self.expected_joint_names):
                    velocity = abs(point_velocities[index][joint_index])
                    velocity_limit = (
                        self._joint_velocity_limits[name] * self.velocity_scale
                    )
                    velocity_ratio = velocity / velocity_limit
                    if velocity_ratio > worst_velocity['ratio']:
                        worst_velocity = {
                            'ratio': velocity_ratio, 'joint': name,
                            'waypoint': index + 1, 'value': velocity,
                            'limit': velocity_limit,
                        }
                    if 0 < index < len(qrows) - 1:
                        acceleration = abs(point_accelerations[index][joint_index])
                        acceleration_limit = acceleration_limits[name]
                        acceleration_ratio = acceleration / acceleration_limit
                        if acceleration_ratio > worst_acceleration['ratio']:
                            worst_acceleration = {
                                'ratio': acceleration_ratio, 'joint': name,
                                'waypoint': index + 1, 'value': acceleration,
                                'limit': acceleration_limit,
                            }
            for index, row in enumerate(point_jerks):
                for joint_index, name in enumerate(self.expected_joint_names):
                    jerk = abs(row[joint_index])
                    jerk_ratio = jerk / jerk_limits[name]
                    if jerk_ratio > worst_jerk['ratio']:
                        worst_jerk = {
                            'ratio': jerk_ratio, 'joint': name,
                            'segment': index + 1, 'value': jerk,
                            'limit': jerk_limits[name],
                        }
            return worst_velocity, worst_acceleration, worst_jerk

        # Build one scale request per segment from all neighboring waypoints.
        # A segment can be influenced by several violating waypoints; combine
        # those requests with max(), never by multiplying them repeatedly.
        segment_durations = [
            times[index + 1] - times[index] for index in range(len(times) - 1)
        ]
        # Never optimize a segment below its original TCP/joint velocity-based
        # minimum duration.
        minimum_segment_durations = list(segment_durations)
        max_joint_velocity_ratio = 0.0
        max_acceleration_ratio = 0.0
        max_jerk_ratio = 0.0
        max_allowed_duration = max(initial_duration * 10.0, initial_duration + 1.0)
        max_iteration_scale = 2.0
        for iteration in range(64):
            times = [0.0]
            for dt in segment_durations:
                times.append(times[-1] + dt)
            point_velocities, point_accelerations = calculate_point_profiles()
            point_jerks = calculate_point_jerks(point_accelerations)
            worst_velocity, worst_acceleration, worst_jerk = profile_limit_metrics(
                point_velocities, point_accelerations, point_jerks
            )
            max_joint_velocity_ratio = worst_velocity['ratio']
            max_acceleration_ratio = worst_acceleration['ratio']
            max_jerk_ratio = worst_jerk['ratio']
            if iteration == 0:
                self.get_logger().info(
                    f'{label}: RETIME_BEFORE_LOCAL_STRETCH duration={times[-1]:.3f}s; '
                    f'max_velocity={worst_velocity["value"]:.5f}/'
                    f'{worst_velocity["limit"]:.5f}rad/s '
                    f'({worst_velocity["ratio"]:.4f}, {worst_velocity["joint"]}, '
                    f'waypoint={worst_velocity["waypoint"]}); '
                    f'max_acceleration={worst_acceleration["value"]:.5f}/'
                    f'{worst_acceleration["limit"]:.5f}rad/s^2 '
                    f'({worst_acceleration["ratio"]:.4f}, '
                    f'{worst_acceleration["joint"]}, '
                    f'waypoint={worst_acceleration["waypoint"]}); '
                    f'max_jerk_ratio={worst_jerk["ratio"]:.4f} '
                    f'({worst_jerk["joint"]}, segment={worst_jerk["segment"]}).'
                )
            if (
                max_joint_velocity_ratio <= 1.0 + 1e-9
                and max_acceleration_ratio <= 1.0 + 1e-9
                and max_jerk_ratio <= 1.0 + 1e-9
            ):
                self.get_logger().info(
                    f'{label}: RETIME_LOCAL_ITERATION {iteration + 1}: '
                    f'limits satisfied; duration={times[-1]:.3f}s.'
                )
                break

            # Accumulate the strongest tapered request for each segment.
            # This prevents overlapping waypoint neighborhoods from compounding.
            radius = min(8, 2 + iteration // 8)
            segment_scale_factors = [1.0] * len(segment_durations)
            for waypoint_index in range(1, len(qrows) - 1):
                velocity_ratio = 0.0
                acceleration_ratio = 0.0
                jerk_ratio = 0.0
                for joint_index, name in enumerate(self.expected_joint_names):
                    allowed_velocity = (
                        self._joint_velocity_limits[name] * self.velocity_scale
                    )
                    velocity_ratio = max(
                        velocity_ratio,
                        abs(point_velocities[waypoint_index][joint_index])
                        / allowed_velocity,
                    )
                    acceleration_ratio = max(
                        acceleration_ratio,
                        abs(point_accelerations[waypoint_index][joint_index])
                        / acceleration_limits[name],
                    )
                    for jerk_index in (waypoint_index - 1, waypoint_index):
                        if 0 <= jerk_index < len(point_jerks):
                            jerk_ratio = max(
                                jerk_ratio,
                                abs(point_jerks[jerk_index][joint_index])
                                / jerk_limits[name],
                            )

                local_factor = max(
                    velocity_ratio,
                    math.sqrt(acceleration_ratio),
                    jerk_ratio ** (1.0 / 3.0),
                    1.0,
                ) * 1.001
                if local_factor <= 1.001:
                    continue

                for segment_index in range(len(segment_durations)):
                    distance = min(
                        abs(segment_index - (waypoint_index - 1)),
                        abs(segment_index - waypoint_index),
                    )
                    if distance > radius:
                        continue
                    weight = (radius + 1.0 - distance) / (radius + 1.0)
                    requested_scale = local_factor ** weight
                    segment_scale_factors[segment_index] = max(
                        segment_scale_factors[segment_index],
                        requested_scale,
                    )

            updates = 0
            max_applied_scale = 1.0
            for segment_index, requested_scale in enumerate(segment_scale_factors):
                if requested_scale <= 1.001:
                    continue
                applied_scale = min(requested_scale, max_iteration_scale)
                segment_durations[segment_index] *= applied_scale
                max_applied_scale = max(max_applied_scale, applied_scale)
                updates += 1

            projected_duration = sum(segment_durations)
            self.get_logger().info(
                f'{label}: RETIME_LOCAL_ITERATION {iteration + 1}: '
                f'duration_before={times[-1]:.3f}s; '
                f'worst_velocity_ratio={max_joint_velocity_ratio:.4f} '
                f'({worst_velocity["joint"]}, waypoint={worst_velocity["waypoint"]}); '
                f'worst_acceleration_ratio={max_acceleration_ratio:.4f} '
                f'({worst_acceleration["joint"]}, waypoint={worst_acceleration["waypoint"]}); '
                f'worst_jerk_ratio={max_jerk_ratio:.4f} '
                f'({worst_jerk["joint"]}, segment={worst_jerk["segment"]}); '
                f'influence_radius={radius} segment(s); '
                f'updated_segments={updates}; '
                f'max_applied_scale={max_applied_scale:.3f}; '
                f'projected_duration={projected_duration:.3f}s.'
            )
            if updates == 0:
                break
            if projected_duration > max_allowed_duration:
                raise RuntimeError(
                    f'{label}: retiming stopped before execution because the '
                    f'required duration exceeded the safety ceiling '
                    f'({projected_duration:.3f}s > {max_allowed_duration:.3f}s, '
                    f'{projected_duration / max(initial_duration, 1e-12):.2f}x baseline).'
                )
        else:
            raise RuntimeError(
                f'{label}: local trajectory retiming could not satisfy joint '
                'velocity, acceleration, and jerk limits after 64 iterations.'
            )

        # Feasible-time refinement: reclaim slack one segment at a time while
        # checking the complete waypoint velocity/acceleration/jerk profile.
        # Every segment remains at or above its original TCP/joint velocity
        # lower bound. This is a bounded coordinate-descent heuristic, not a
        # claim of a globally optimal continuous-time solution.
        def evaluate_duration_profile(candidate_durations):
            nonlocal times
            times = [0.0]
            for candidate_dt in candidate_durations:
                times.append(times[-1] + candidate_dt)
            candidate_velocities, candidate_accelerations = calculate_point_profiles()
            candidate_jerks = calculate_point_jerks(candidate_accelerations)
            candidate_worst = profile_limit_metrics(
                candidate_velocities,
                candidate_accelerations,
                candidate_jerks,
            )
            return max(item['ratio'] for item in candidate_worst)

        optimization_passes = 6
        optimization_shrink = 0.90
        optimization_bisection_steps = 4
        for optimization_pass in range(optimization_passes):
            duration_before_optimization = sum(segment_durations)
            shortened_segments = 0
            for segment_index in range(len(segment_durations)):
                current_dt = segment_durations[segment_index]
                minimum_dt = minimum_segment_durations[segment_index]
                if current_dt <= minimum_dt * (1.0 + 1e-8):
                    continue

                trial_dt = max(minimum_dt, current_dt * optimization_shrink)
                if trial_dt >= current_dt * (1.0 - 1e-8):
                    continue

                segment_durations[segment_index] = trial_dt
                trial_ratio = evaluate_duration_profile(segment_durations)
                if trial_ratio <= 1.0 + 1e-9:
                    shortened_segments += 1
                    continue

                # The full 10% reduction was too aggressive. Find a smaller
                # feasible reduction between the rejected and accepted times.
                infeasible_dt = trial_dt
                feasible_dt = current_dt
                for _ in range(optimization_bisection_steps):
                    midpoint_dt = 0.5 * (infeasible_dt + feasible_dt)
                    segment_durations[segment_index] = midpoint_dt
                    midpoint_ratio = evaluate_duration_profile(segment_durations)
                    if midpoint_ratio <= 1.0 + 1e-9:
                        feasible_dt = midpoint_dt
                    else:
                        infeasible_dt = midpoint_dt

                segment_durations[segment_index] = feasible_dt
                if feasible_dt < current_dt * (1.0 - 1e-4):
                    shortened_segments += 1
                else:
                    segment_durations[segment_index] = current_dt

            duration_after_optimization = sum(segment_durations)
            self.get_logger().info(
                f'{label}: RETIME_TIME_OPTIMIZATION pass={optimization_pass + 1}; '
                f'duration_before={duration_before_optimization:.3f}s; '
                f'duration_after={duration_after_optimization:.3f}s; '
                f'shortened_segments={shortened_segments}; '
                f'preserved_velocity_acceleration_jerk_limits=True.'
            )
            if shortened_segments == 0:
                break

        times = [0.0]
        for dt in segment_durations:
            times.append(times[-1] + dt)

        point_velocities, point_accelerations = calculate_point_profiles()
        point_jerks = calculate_point_jerks(point_accelerations)
        max_segment_velocity_ratio = 0.0
        max_tcp_speed_ratio = 0.0
        worst_segment_velocity = {
            'ratio': 0.0, 'joint': 'n/a', 'segment': -1, 'value': 0.0,
            'limit': 0.0,
        }
        worst_tcp_segment = {
            'ratio': 0.0, 'segment': -1, 'speed': 0.0,
        }
        for index, dt in enumerate(
            times[i + 1] - times[i] for i in range(len(times) - 1)
        ):
            tcp_speed = segment_distances[index] / dt
            tcp_ratio = tcp_speed / self.tcp_speed
            if tcp_ratio > max_tcp_speed_ratio:
                max_tcp_speed_ratio = tcp_ratio
                worst_tcp_segment = {
                    'ratio': tcp_ratio, 'segment': index + 1,
                    'speed': tcp_speed,
                }
            for joint_index, name in enumerate(self.expected_joint_names):
                allowed_velocity = (
                    self._joint_velocity_limits[name] * self.velocity_scale
                )
                segment_velocity = abs(
                    qrows[index + 1][joint_index] - qrows[index][joint_index]
                ) / dt
                ratio = segment_velocity / allowed_velocity
                if ratio > max_segment_velocity_ratio:
                    max_segment_velocity_ratio = ratio
                    worst_segment_velocity = {
                        'ratio': ratio, 'joint': name, 'segment': index + 1,
                        'value': segment_velocity, 'limit': allowed_velocity,
                    }

        worst_velocity, worst_acceleration, worst_jerk = profile_limit_metrics(
            point_velocities, point_accelerations, point_jerks
        )
        max_joint_velocity_ratio = worst_velocity['ratio']
        max_acceleration_ratio = worst_acceleration['ratio']
        max_jerk_ratio = worst_jerk['ratio']
        self.get_logger().info(
            f'{label}: RETIME_FINAL initial_duration={initial_duration:.3f}s; '
            f'final_duration={times[-1]:.3f}s; '
            f'added_by_local_retiming={times[-1] - initial_duration:.3f}s; '
            f'overall_duration_ratio={times[-1] / max(initial_duration, 1e-12):.4f}x; '
            f'waypoint_velocity_max={worst_velocity["value"]:.5f}/'
            f'{worst_velocity["limit"]:.5f}rad/s '
            f'({worst_velocity["ratio"]:.4f}, {worst_velocity["joint"]}, '
            f'waypoint={worst_velocity["waypoint"]}); '
            f'waypoint_acceleration_max={worst_acceleration["value"]:.5f}/'
            f'{worst_acceleration["limit"]:.5f}rad/s^2 '
            f'({worst_acceleration["ratio"]:.4f}, '
            f'{worst_acceleration["joint"]}, '
            f'waypoint={worst_acceleration["waypoint"]}); '
            f'jerk_max={worst_jerk["value"]:.5f}/'
            f'{worst_jerk["limit"]:.5f}rad/s^3 '
            f'({worst_jerk["ratio"]:.4f}, {worst_jerk["joint"]}, '
            f'segment={worst_jerk["segment"]}); '
            f'segment_velocity_max={worst_segment_velocity["value"]:.5f}/'
            f'{worst_segment_velocity["limit"]:.5f}rad/s '
            f'({worst_segment_velocity["ratio"]:.4f}, '
            f'{worst_segment_velocity["joint"]}, '
            f'segment={worst_segment_velocity["segment"]}); '
            f'tcp_segment_speed_max={worst_tcp_segment["speed"]:.5f}/'
            f'{self.tcp_speed:.5f}m/s '
            f'({worst_tcp_segment["ratio"]:.4f}, '
            f'segment={worst_tcp_segment["segment"]}).'
        )
        if (
            max_joint_velocity_ratio > 1.0 + 1e-6
            or max_segment_velocity_ratio > 1.0 + 1e-6
            or max_tcp_speed_ratio > 1.0 + 1e-6
            or max_acceleration_ratio > 1.0 + 1e-6
            or max_jerk_ratio > 1.0 + 1e-6
        ):
            raise RuntimeError(
                f'{label}: final trajectory limit check failed '
                f'(waypoint velocity ratio={max_joint_velocity_ratio:.4f}, '
                f'segment velocity ratio={max_segment_velocity_ratio:.4f}, '
                f'TCP segment speed ratio={max_tcp_speed_ratio:.4f}, '
                f'acceleration ratio={max_acceleration_ratio:.4f}, '
                f'jerk ratio={max_jerk_ratio:.4f}).'
            )

        for index, point in enumerate(jt.points):
            point.positions = list(qrows[index])
            point.velocities = point_velocities[index]
            point.accelerations = point_accelerations[index]
            set_time(point, times[index])

        if not self.validate_trajectory(trajectory, label):
            raise RuntimeError(f"{label}: TCP/joint-retimed trajectory is invalid.")

        total_distance = sum(segment_distances)
        self.get_logger().info(
            f"{label}: TCP/joint timing requested_tcp={self.tcp_speed:.6f} m/s; "
            f"velocity_scale={self.velocity_scale:.3f}; "
            f"FK path={total_distance:.4f} m; duration={times[-1]:.3f} s; "
            f"max joint velocity ratio={max_joint_velocity_ratio:.3f}; "
            f"max joint acceleration ratio={max_acceleration_ratio:.3f}; "
            f"acceleration_scale={self.acceleration_scale:.3f}."
        )
        return trajectory

    @staticmethod
    def _point_to_segment_distance(point, start, end):
        vx = end.x - start.x
        vy = end.y - start.y
        vz = end.z - start.z
        length_squared = vx * vx + vy * vy + vz * vz
        if length_squared <= 1e-18:
            dx = point.x - start.x
            dy = point.y - start.y
            dz = point.z - start.z
            return math.sqrt(dx * dx + dy * dy + dz * dz)

        projection = (
            (point.x - start.x) * vx
            + (point.y - start.y) * vy
            + (point.z - start.z) * vz
        ) / length_squared
        projection = max(0.0, min(1.0, projection))
        nearest_x = start.x + projection * vx
        nearest_y = start.y + projection * vy
        nearest_z = start.z + projection * vz
        dx = point.x - nearest_x
        dy = point.y - nearest_y
        dz = point.z - nearest_z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _closest_tcp_polyline_reference(self, point, waypoints):
        """Return the nearest point and interpolated pose on an original TCP polyline."""
        best_distance = float('inf')
        best_pose = None
        for index in range(len(waypoints) - 1):
            first = waypoints[index]
            second = waypoints[index + 1]
            vx = second.position.x - first.position.x
            vy = second.position.y - first.position.y
            vz = second.position.z - first.position.z
            length_squared = vx * vx + vy * vy + vz * vz
            if length_squared <= 1e-18:
                fraction = 0.0
            else:
                fraction = (
                    (point.x - first.position.x) * vx
                    + (point.y - first.position.y) * vy
                    + (point.z - first.position.z) * vz
                ) / length_squared
                fraction = max(0.0, min(1.0, fraction))
            reference = self.interpolate_pose(first, second, fraction)
            dx = point.x - reference.position.x
            dy = point.y - reference.position.y
            dz = point.z - reference.position.z
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            if distance < best_distance:
                best_distance = distance
                best_pose = reference
        return best_distance, best_pose

    def _validate_detour_tcp_path(
        self, trajectory, start_state, original_waypoints, label,
    ):
        if len(original_waypoints) < 2:
            self.get_logger().error(f'{label}: original TCP polyline requires at least two poses.')
            return False
        start_pose = original_waypoints[0]
        end_pose = original_waypoints[-1]
        measured_start_pose = self._get_tcp_fk(
            start_state, f'{label} detour start-state FK'
        )
        if measured_start_pose is None:
            return False
        start_position_error = math.sqrt(
            (measured_start_pose.position.x - start_pose.position.x) ** 2
            + (measured_start_pose.position.y - start_pose.position.y) ** 2
            + (measured_start_pose.position.z - start_pose.position.z) ** 2
        )
        start_orientation_error = self.quaternion_difference(
            measured_start_pose.orientation, start_pose.orientation
        )
        if (
            start_position_error > self.approach_position_tolerance
            or start_orientation_error > self.approach_orientation_tolerance
        ):
            self.get_logger().error(
                f'{label}: detour start state does not match the original TCP path; '
                f'position={start_position_error * 1000.0:.2f} mm, '
                f'orientation={math.degrees(start_orientation_error):.2f} deg.'
            )
            return False
        joint_trajectory = trajectory.joint_trajectory
        joint_names = list(joint_trajectory.joint_names)
        if joint_names != self.expected_joint_names:
            self.get_logger().error(
                f'{label}: detour trajectory joint order is invalid.'
            )
            return False

        start_positions = dict(zip(
            start_state.joint_state.name,
            start_state.joint_state.position,
        ))
        if any(name not in start_positions for name in self.expected_joint_names):
            self.get_logger().error(
                f'{label}: detour start state is missing left-arm joints.'
            )
            return False

        previous = [
            float(start_positions[name]) for name in self.expected_joint_names
        ]
        samples_checked = 0
        maximum_deviation = 0.0
        maximum_orientation_deviation = 0.0
        final_pose = None
        maximum_joint_step = 0.02
        maximum_samples = 500

        for point_index, point in enumerate(joint_trajectory.points):
            current = [float(value) for value in point.positions]
            if len(current) != len(self.expected_joint_names):
                self.get_logger().error(
                    f'{label}: invalid joint count in detour trajectory.'
                )
                return False

            largest_delta = max(
                abs(current[index] - previous[index])
                for index in range(len(current))
            )
            steps = max(1, int(math.ceil(largest_delta / maximum_joint_step)))
            if samples_checked + steps > maximum_samples:
                self.get_logger().error(
                    f'{label}: detour validation exceeded {maximum_samples} FK samples.'
                )
                return False

            for step in range(1, steps + 1):
                fraction = step / float(steps)
                interpolated = [
                    previous[index]
                    + fraction * (current[index] - previous[index])
                    for index in range(len(current))
                ]
                state = RobotState()
                state.joint_state.name = list(self.expected_joint_names)
                state.joint_state.position = interpolated
                state.is_diff = True

                pose = self._get_tcp_fk(
                    state, f'{label} FK sample {samples_checked + 1}'
                )
                if pose is None:
                    return False

                deviation, reference_pose = self._closest_tcp_polyline_reference(
                    pose.position, original_waypoints
                )
                if reference_pose is None:
                    return False
                orientation_deviation = self.quaternion_difference(
                    pose.orientation, reference_pose.orientation
                )
                maximum_deviation = max(maximum_deviation, deviation)
                maximum_orientation_deviation = max(
                    maximum_orientation_deviation, orientation_deviation
                )
                samples_checked += 1
                final_pose = pose

                if deviation > 0.010 + 1e-6:
                    self.get_logger().error(
                        f'{label}: detour exceeds the 10 mm TCP corridor; '
                        f'measured={deviation * 1000.0:.2f} mm.'
                    )
                    return False
                if orientation_deviation > self.verify_orientation_tolerance:
                    self.get_logger().error(
                        f'{label}: detour orientation deviates from the original '
                        f'SLERP path by {math.degrees(orientation_deviation):.2f} deg; '
                        f'limit={math.degrees(self.verify_orientation_tolerance):.2f} deg.'
                    )
                    return False

            previous = current

        if final_pose is None:
            self.get_logger().error(f'{label}: detour has no FK samples.')
            return False

        endpoint_position_error = math.sqrt(
            (final_pose.position.x - end_pose.position.x) ** 2
            + (final_pose.position.y - end_pose.position.y) ** 2
            + (final_pose.position.z - end_pose.position.z) ** 2
        )
        endpoint_orientation_error = self.quaternion_difference(
            final_pose.orientation, end_pose.orientation
        )
        if (
            endpoint_position_error > self.approach_position_tolerance
            or endpoint_orientation_error > self.approach_orientation_tolerance
        ):
            self.get_logger().error(
                f'{label}: detour endpoint mismatch; position='
                f'{endpoint_position_error * 1000.0:.2f} mm, orientation='
                f'{math.degrees(endpoint_orientation_error):.2f} deg.'
            )
            return False

        self._last_detour_validation_metrics = {
            'fk_samples': samples_checked,
            'maximum_tcp_deviation_m': maximum_deviation,
            'maximum_orientation_deviation_rad': maximum_orientation_deviation,
        }
        self.get_logger().info(
            f'{label}: detour TCP validation passed; FK samples={samples_checked}, '
            f'maximum deviation={maximum_deviation * 1000.0:.2f} mm, '
            f'maximum orientation deviation={math.degrees(maximum_orientation_deviation):.2f} deg, '
            f'endpoint position error={endpoint_position_error * 1000.0:.2f} mm, '
            f'endpoint orientation error={math.degrees(endpoint_orientation_error):.2f} deg.'
        )
        return True

    def _score_detour_candidate(self, trajectory):
        """Score a validated detour by joint travel, TCP deviation, and duration."""
        points = trajectory.joint_trajectory.points
        if not points:
            return float('inf')
        joint_length = 0.0
        previous = None
        for point in points:
            positions = [float(value) for value in point.positions]
            if previous is not None:
                joint_length += math.sqrt(sum(
                    (positions[index] - previous[index]) ** 2
                    for index in range(len(positions))
                ))
            previous = positions
        duration = (
            points[-1].time_from_start.sec
            + points[-1].time_from_start.nanosec * 1e-9
        )
        metrics = getattr(self, '_last_detour_validation_metrics', {})
        deviation = float(metrics.get('maximum_tcp_deviation_m', 0.0))
        return joint_length + 2.0 * deviation + 0.01 * duration

    def plan_collision_aware_tcp_detour(
        self, waypoints, start_state, label,
    ):
        """Optimize a joint-space detour inside the original TCP polyline corridor."""
        if len(waypoints) < 2 or start_state is None:
            self.get_logger().error(
                f'{label}: detour requires at least two TCP poses and a valid start state.'
            )
            return None

        start_pose, end_pose = waypoints[0], waypoints[-1]
        goal_state = self._solve_detour_goal_ik(
            end_pose, start_state, label
        )
        if goal_state is None:
            self._emit_status(
                'TCP_DETOUR_FAILED',
                f'{label}: collision-checked endpoint IK failed.',
            )
            return None

        goal_positions = dict(zip(
            goal_state.joint_state.name,
            goal_state.joint_state.position,
        ))
        constraints = Constraints()
        for name in self.expected_joint_names:
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = name
            joint_constraint.position = float(goal_positions[name])
            joint_constraint.tolerance_above = 0.005
            joint_constraint.tolerance_below = 0.005
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)

        corridor = PositionConstraint()
        corridor.header.frame_id = self.base_frame
        corridor.link_name = self.tcp_link
        corridor.weight = 1.0
        corridor_spacing = 0.005
        corridor_sample_count = 0
        for segment_index in range(len(waypoints) - 1):
            segment_start = waypoints[segment_index]
            segment_end = waypoints[segment_index + 1]
            segment_distance = math.sqrt(
                (segment_end.position.x - segment_start.position.x) ** 2
                + (segment_end.position.y - segment_start.position.y) ** 2
                + (segment_end.position.z - segment_start.position.z) ** 2
            )
            segment_samples = max(1, int(math.ceil(segment_distance / corridor_spacing)))
            for sample_index in range(segment_samples + 1):
                fraction = sample_index / float(segment_samples)
                center_pose = self.interpolate_pose(
                    segment_start, segment_end, fraction
                )
                sphere = SolidPrimitive()
                sphere.type = SolidPrimitive.SPHERE
                sphere.dimensions = [0.010]
                sphere_pose = Pose()
                sphere_pose.position.x = center_pose.position.x
                sphere_pose.position.y = center_pose.position.y
                sphere_pose.position.z = center_pose.position.z
                sphere_pose.orientation.w = 1.0
                corridor.constraint_region.primitives.append(sphere)
                corridor.constraint_region.primitive_poses.append(sphere_pose)
                corridor_sample_count += 1
                if corridor_sample_count > 2500:
                    self.get_logger().error(
                        f'{label}: original TCP corridor exceeds 2500 samples.'
                    )
                    return None
        constraints_for_path = Constraints()
        constraints_for_path.position_constraints.append(corridor)
        midpoint_pose = self.interpolate_pose(start_pose, end_pose, 0.5)
        orientation_constraint = OrientationConstraint()
        orientation_constraint.header.frame_id = self.base_frame
        orientation_constraint.link_name = self.tcp_link
        orientation_constraint.orientation = midpoint_pose.orientation
        maximum_reference_rotation = max(
            self.quaternion_difference(
                waypoints[0].orientation, waypoint.orientation
            )
            for waypoint in waypoints
        )
        orientation_tolerance = min(
            math.pi,
            max(
                0.20,
                maximum_reference_rotation + self.verify_orientation_tolerance,
            ),
        )
        orientation_constraint.absolute_x_axis_tolerance = orientation_tolerance
        orientation_constraint.absolute_y_axis_tolerance = orientation_tolerance
        orientation_constraint.absolute_z_axis_tolerance = orientation_tolerance
        orientation_constraint.weight = 1.0
        constraints_for_path.orientation_constraints.append(orientation_constraint)

        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            self._emit_status(
                'TCP_DETOUR_FAILED',
                f'{label}: /move_action server unavailable.',
            )
            return None

        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.planner_id = 'RRTConnectkConfigDefault'
        goal.request.num_planning_attempts = 20
        goal.request.allowed_planning_time = max(self.planning_time, 30.0)
        goal.request.max_velocity_scaling_factor = min(self.velocity_scale, 0.30)
        goal.request.max_acceleration_scaling_factor = min(
            self.acceleration_scale, 0.10
        )
        goal.request.start_state = start_state
        goal.request.goal_constraints.append(constraints)
        goal.request.path_constraints = constraints_for_path
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False

        self._emit_status(
            'TCP_DETOUR_PLANNING',
            f'{label}: planning an OMPL RRTConnect joint-space detour '
            'inside the 10 mm TCP corridor.',
            extra=json.dumps({
                'planner_id': 'RRTConnectkConfigDefault',
                'corridor_radius_mm': 10.0,
                'corridor_center_spacing_mm': 5.0,
                'original_polyline_waypoint_count': len(waypoints),
                'rejoin_at_original_segment_endpoint': True,
                'start_and_end_tcp_poses_preserved': True,
                'collision_checking': True,
            }),
        )

        best_trajectory = None
        best_score = float('inf')
        best_metrics = {}
        valid_candidate_count = 0
        candidate_count = 5
        goal.request.num_planning_attempts = 8
        goal.request.allowed_planning_time = 15.0

        for candidate_index in range(candidate_count):
            self._emit_status(
                'TCP_DETOUR_CANDIDATE_START',
                f'{label}: OMPL candidate {candidate_index + 1}/{candidate_count}.',
            )
            send_future = self.move_group_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=20.0)
            if not send_future.done():
                self.get_logger().warning(
                    f'{label}: candidate {candidate_index + 1} submission timed out; '
                    'stopping candidate search to avoid overlapping planning requests.'
                )
                rclpy.spin_until_future_complete(
                    self, send_future, timeout_sec=3.0
                )
                if send_future.done():
                    pending_handle = send_future.result()
                    if pending_handle is not None and pending_handle.accepted:
                        cancel_future = pending_handle.cancel_goal_async()
                        rclpy.spin_until_future_complete(
                            self, cancel_future, timeout_sec=3.0
                        )
                return None
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                self.get_logger().warning(
                    f'{label}: candidate {candidate_index + 1} was rejected.'
                )
                continue

            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=20.0)
            if not result_future.done():
                self.get_logger().warning(
                    f'{label}: candidate {candidate_index + 1} planning timed out; '
                    'cancelling it and stopping candidate search.'
                )
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(
                    self, cancel_future, timeout_sec=3.0
                )
                return None

            result = result_future.result()
            moveit_result = result.result
            if moveit_result.error_code.val != 1:
                self.get_logger().info(
                    f'{label}: candidate {candidate_index + 1} failed with '
                    f'MoveIt error {moveit_result.error_code.val}.'
                )
                continue

            candidate = moveit_result.planned_trajectory
            if not self.validate_trajectory(
                candidate, f'{label} OMPL candidate {candidate_index + 1}'
            ):
                continue
            if not self._validate_detour_tcp_path(
                candidate, start_state, waypoints,
                f'{label} candidate {candidate_index + 1}',
            ):
                continue

            score = self._score_detour_candidate(candidate)
            valid_candidate_count += 1
            self.get_logger().info(
                f'{label}: candidate {candidate_index + 1} passed validation; '
                f'objective={score:.6f}.'
            )
            if score < best_score:
                best_score = score
                best_trajectory = candidate
                best_metrics = dict(
                    getattr(self, '_last_detour_validation_metrics', {})
                )

        if best_trajectory is None:
            self._emit_status(
                'TCP_DETOUR_FAILED',
                f'{label}: no candidate passed collision, TCP corridor, orientation, '
                'and endpoint validation.',
            )
            return None

        metrics = best_metrics
        self._emit_status(
            'TCP_DETOUR_PLANNED',
            f'{label}: selected the lowest-cost validated OMPL candidate.',
            extra=json.dumps({
                'planner_id': 'RRTConnectkConfigDefault',
                'candidate_count': candidate_count,
                'valid_candidate_count': valid_candidate_count,
                'selected_objective': best_score,
                'objective': 'joint_path_length + 2.0 * max_tcp_deviation_m + 0.01 * duration_s',
                'corridor_radius_mm': 10.0,
                'original_polyline_waypoint_count': len(waypoints),
                'rejoin_at_original_segment_endpoint': True,
                'collision_checking': True,
                'trajectory_points': len(best_trajectory.joint_trajectory.points),
                'maximum_tcp_deviation_m': metrics.get('maximum_tcp_deviation_m'),
                'maximum_orientation_deviation_rad': metrics.get('maximum_orientation_deviation_rad'),
            }),
        )
        return best_trajectory

    def _plan_local_cartesian_segment(
        self, group_id, waypoints, start_index, end_index,
        start_state, global_start_wp, planned_segments,
    ):
        """Plan contiguous replacement segments without executing robot motion."""
        segment = waypoints[start_index:end_index + 1]
        if start_state is not None:
            start_pose = self._get_tcp_fk(
                start_state,
                f'Group {group_id} local segment start state',
            )
            if start_pose is not None and all(
                self.tcp_poses_match(pose, start_pose) for pose in segment
            ):
                global_start = global_start_wp + start_index
                global_end = global_start_wp + end_index
                self._emit_status(
                    'WAYPOINTS_ALREADY_SATISFIED',
                    f'Group {group_id}: CSV waypoints {global_start + 1}-'
                    f'{global_end + 1} already match the segment start pose; '
                    'no zero-length trajectory will be sent.',
                    extra=json.dumps({
                        'group_id': str(group_id),
                        'waypoint_start': global_start,
                        'waypoint_end': global_end,
                        'motion_commanded': False,
                        'source_waypoints_preserved': True,
                    }),
                )
                return True, start_state

        if len(segment) < 2:
            label = f'CSV waypoint {global_start_wp + start_index + 1} isolated recovery'
            trajectory = self.compute_pose_goal_plan(
                segment[0], label, start_state=start_state, recovery_scaling=True
            )
            if trajectory is None:
                self._emit_status(
                    'LOCAL_REPLAN_WAYPOINT_SKIPPED',
                    f'Group {group_id}: isolated waypoint could not be planned safely.',
                )
                return False, None
            endpoint_state = self.trajectory_end_state(trajectory, label)
            if endpoint_state is None:
                return False, None
            planned_segments.append({
                'trajectory': trajectory,
                'label': label,
                'waypoints': segment,
                'timeline_start_wp': global_start_wp + start_index,
            })
            self._emit_status(
                'LOCAL_REPLAN_WAYPOINT_PLANNED',
                f'Group {group_id}: isolated waypoint planned as a safe pose goal.',
            )
            return True, endpoint_state

        global_start = global_start_wp + start_index
        global_end = global_start_wp + end_index
        label = (
            f'Cartesian TCP group {group_id} local replan '
            f'waypoints {global_start + 1}-{global_end + 1}'
        )
        self._emit_status(
            'LOCAL_REPLAN_ATTEMPT',
            f'Group {group_id}: preplanning contiguous waypoint segment '
            f'{global_start + 1}-{global_end + 1} ({len(segment)} waypoints).',
        )

        trajectory = self.compute_cartesian_path(
            segment, label, start_state=start_state, recovery_scaling=True
        )
        if trajectory is not None:
            endpoint_state = self.trajectory_end_state(trajectory, label)
            if endpoint_state is None:
                return False, None
            planned_segments.append({
                'trajectory': trajectory,
                'label': label,
                'waypoints': segment,
                'timeline_start_wp': global_start,
            })
            self._emit_status(
                'LOCAL_REPLAN_SEGMENT_PLANNED',
                f'{label}: contiguous segment planned and validated; execution is deferred.',
            )
            return True, endpoint_state

        if self.collision_checking_enabled and 2 <= len(segment) <= 8:
            self._emit_status(
                'TCP_POLYLINE_OPTIMIZATION_START',
                f'{label}: optimizing a collision-free joint path inside the original '
                f'{len(segment)}-waypoint TCP corridor, preserving both endpoints.',
                extra=json.dumps({
                    'original_waypoint_count': len(segment),
                    'maximum_tcp_deviation_mm': 10.0,
                    'rejoin_original_endpoint': True,
                }),
            )
            detour = self.plan_collision_aware_tcp_detour(
                segment, start_state, label
            )
            if detour is not None:
                endpoint_state = self.trajectory_end_state(
                    detour, f'{label} TCP polyline optimizer'
                )
                if endpoint_state is None:
                    return False, None
                planned_segments.append({
                    'trajectory': detour,
                    'label': f'{label} optimized TCP polyline detour',
                    'waypoints': segment,
                    'timeline_start_wp': global_start,
                })
                self._emit_status(
                    'TCP_POLYLINE_OPTIMIZATION_COMPLETED',
                    f'{label}: collision-free detour validated against the complete '
                    'original TCP polyline and rejoined its original endpoint.',
                    extra=json.dumps({
                        'original_waypoint_count': len(segment),
                        'tcp_corridor_radius_mm': 10.0,
                        'source_waypoints_preserved': True,
                        'endpoint_rejoined': True,
                    }),
                )
                return True, endpoint_state

        if len(segment) <= 2:
            endpoint_state = start_state
            planned_any = False
            for offset, target_pose in enumerate(segment):
                waypoint_index = global_start_wp + start_index + offset
                single_label = f'CSV waypoint {waypoint_index + 1} isolated recovery'
                single_trajectory = self.compute_pose_goal_plan(
                    target_pose,
                    single_label,
                    start_state=endpoint_state,
                    recovery_scaling=True,
                )
                if single_trajectory is None:
                    self._emit_status(
                        'LOCAL_REPLAN_WAYPOINT_SKIPPED',
                        f'{single_label}: no collision-safe pose plan; continuing to the next waypoint.',
                    )
                    continue
                next_state = self.trajectory_end_state(single_trajectory, single_label)
                if next_state is None:
                    continue
                planned_segments.append({
                    'trajectory': single_trajectory,
                    'label': single_label,
                    'waypoints': [target_pose],
                    'timeline_start_wp': waypoint_index,
                })
                endpoint_state = next_state
                planned_any = True
                self._emit_status(
                    'LOCAL_REPLAN_WAYPOINT_PLANNED',
                    f'{single_label}: collision-safe isolated pose plan validated.',
                )
            if planned_any:
                return False, endpoint_state
            self.diagnose_cartesian_segment_failure(label, segment, start_state)
            self._emit_status(
                'LOCAL_REPLAN_ABORT',
                f'{label}: neither remaining waypoint has a safe individual pose plan.',
            )
            return False, None

        midpoint = start_index + (end_index - start_index) // 2
        left_start, left_end = start_index, midpoint
        right_start, right_end = midpoint, end_index
        self._emit_status(
            'LOCAL_REPLAN_SPLIT',
            f'{label}: planning failed; subdividing into '
            f'{left_start + 1}-{left_end + 1} and '
            f'{right_start + 1}-{right_end + 1}.',
        )

        segment_count_before_left = len(planned_segments)
        left_success, left_endpoint_state = self._plan_local_cartesian_segment(
            group_id, waypoints, left_start, left_end,
            start_state, global_start_wp, planned_segments,
        )
        if not left_success:
            if not self.collision_checking_enabled:
                self._emit_status(
                    'LOCAL_REPLAN_ABORT',
                    f'{label}: collision-free simulation planning could not cover every CSV waypoint; no waypoint range will be skipped.',
                )
                return False, None
            if len(planned_segments) > segment_count_before_left:
                return False, None
            if self.require_complete_preflight:
                self._emit_status(
                    'LOCAL_REPLAN_ABORT',
                    f'{label}: an unreachable waypoint range cannot be skipped in complete-preflight mode.',
                )
                return False, None
            self._emit_status(
                'LOCAL_REPLAN_SKIP_UNREACHABLE',
                f'Group {group_id}: skipping unreachable waypoint range '
                f'{global_start + 1}-{global_start + midpoint + 1}; '
                'trying the next contiguous range from the same safe start state.',
            )
            return self._plan_local_cartesian_segment(
                group_id, waypoints, right_start, right_end,
                start_state, global_start_wp, planned_segments,
            )

        return self._plan_local_cartesian_segment(
            group_id, waypoints, right_start, right_end,
            left_endpoint_state, global_start_wp, planned_segments,
        )

    def plan_group_locally(
        self, group_id, waypoints, start_state, global_start_wp,
    ):
        """Return a complete, unexecuted plan for a group."""
        label = f'Cartesian TCP group {group_id}'
        trajectory = self.compute_cartesian_path(
            waypoints, label, start_state=start_state
        )
        if trajectory is not None:
            endpoint_state = self.trajectory_end_state(trajectory, label)
            if endpoint_state is None:
                return None
            return [{
                'trajectory': trajectory,
                'label': label,
                'waypoints': waypoints,
                'timeline_start_wp': global_start_wp,
            }], endpoint_state

        self._emit_status(
            'PLAN_FAIL',
            f'Group {group_id}: full Cartesian planning failed. '
            'Starting contiguous local segment preplanning.',
        )
        planned_segments = []
        success, endpoint_state = self._plan_local_cartesian_segment(
            group_id, waypoints, 0, len(waypoints) - 1,
            start_state, global_start_wp, planned_segments,
        )
        if self.require_complete_preflight and not success:
            self._emit_status(
                'LOCAL_REPLAN_FAILED',
                f'Group {group_id}: complete waypoint coverage is required; partial plans are rejected.',
            )
            return None
        if not success and not self.collision_checking_enabled:
            self._emit_status(
                'LOCAL_REPLAN_FAILED',
                f'Group {group_id}: full CSV waypoint coverage could not be planned; partial execution is blocked.',
            )
            return None
        if not success and not self.collision_checking_enabled:
            self._emit_status(
                'LOCAL_REPLAN_FAILED',
                f'Group {group_id}: full CSV waypoint coverage could not be planned; partial execution is blocked.',
            )
            return None
        if not success and not planned_segments:
            self._emit_status(
                'LOCAL_REPLAN_FAILED',
                f'Group {group_id}: no safe contiguous segment could be planned; '
                'the group will be skipped.',
            )
            return None

        if not success:
            last_segment = planned_segments[-1]
            endpoint_state = self.trajectory_end_state(
                last_segment['trajectory'], last_segment['label']
            )
            if endpoint_state is None:
                return None
            self._emit_status(
                'LOCAL_REPLAN_PARTIAL',
                f'Group {group_id}: retaining {len(planned_segments)} safely planned '
                'contiguous segment(s) and skipping the remaining unreachable points.',
                extra=json.dumps({
                    'group_id': str(group_id),
                    'source_waypoint_count': len(waypoints),
                    'planned_segment_count': len(planned_segments),
                    'partial_execution': True,
                }),
            )
        else:
            self._emit_status(
                'LOCAL_REPLAN_COMPLETED',
                f'Group {group_id}: all {len(waypoints)} waypoints were covered by '
                f'{len(planned_segments)} preplanned contiguous segments.',
                extra=json.dumps({
                    'group_id': str(group_id),
                    'waypoint_count': len(waypoints),
                    'segment_count': len(planned_segments),
                    'skipped_waypoints': 0,
                    'execution_deferred_until_job_preflight': True,
                }),
            )
        return planned_segments, endpoint_state

    def _preplan_groups_from_state(self, group_items, start_state):
        """Preplan every group and transition from an explicit measured state."""
        plan_queue = []
        predicted_state = start_state
        global_start_wp = 0

        for group_index, (group_id, waypoints) in enumerate(group_items):
            group_end_wp = global_start_wp + len(waypoints) - 1
            self.get_logger().info(
                f'Replanning group {group_id} from the measured recovery state '
                f'({group_index + 1}/{len(group_items)}).'
            )
            group_plan = self.plan_group_locally(
                group_id, waypoints, predicted_state, global_start_wp
            )
            if group_plan is None:
                self._emit_status(
                    'RECOVERY_REPLAN_FAILED',
                    f'Group {group_id} could not be replanned from the measured state.',
                )
                return None

            group_segments, predicted_state = group_plan
            plan_queue.append({
                'kind': 'group_start',
                'group_id': group_id,
                'group_index': group_index,
                'group_count': len(group_items),
                'waypoints': waypoints,
                'global_start_wp': global_start_wp,
                'global_end_wp': group_end_wp,
            })
            for segment in group_segments:
                segment['kind'] = 'group_segment'
                segment['group_id'] = group_id
                plan_queue.append(segment)
            plan_queue.append({
                'kind': 'group_end',
                'group_id': group_id,
            })

            global_start_wp += len(waypoints)

            if group_index >= len(group_items) - 1:
                continue

            next_group_id, next_waypoints = group_items[group_index + 1]
            next_start = next_waypoints[0]
            transition_label = f'TCP transition {group_id} -> {next_group_id}'
            if self.tcp_poses_match(waypoints[-1], next_start):
                self._emit_status(
                    'TRANSITION_ALREADY_SATISFIED',
                    f'{group_id} -> {next_group_id}: adjacent CSV group boundary '
                    'poses already match; no transition motion is required.',
                )
                continue

            transition_trajectory = self.compute_cartesian_path(
                [next_start],
                f'{transition_label} Cartesian recovery replan',
                start_state=predicted_state,
                recovery_scaling=True,
            )
            if transition_trajectory is None:
                transition_trajectory = self.compute_pose_goal_plan(
                    next_start,
                    f'{transition_label} MoveGroup recovery replan',
                    start_state=predicted_state,
                    recovery_scaling=True,
                )
            if transition_trajectory is None:
                self._emit_status(
                    'RECOVERY_REPLAN_FAILED',
                    f'{transition_label} could not be replanned from the updated state.',
                )
                return None

            transition_end_state = self.trajectory_end_state(
                transition_trajectory, transition_label
            )
            if transition_end_state is None:
                self._emit_status(
                    'RECOVERY_REPLAN_FAILED',
                    f'{transition_label} produced an invalid endpoint state.',
                )
                return None

            plan_queue.append({
                'kind': 'transition',
                'trajectory': transition_trajectory,
                'label': transition_label,
                'target_pose': next_start,
                'timeline_start_wp': global_start_wp,
            })
            predicted_state = transition_end_state

        return plan_queue

    # ------------------------------------------------------------------
    # Main workflow
    # ------------------------------------------------------------------
    def run(self):
        self.get_logger().info('==========================================')
        self.get_logger().info('Starting OpenArmX CSV TCP Path')
        self.get_logger().info(f'Target link: {self.tcp_link}')
        self.get_logger().info('==========================================')

        self._emit_status('PROGRAM_START', 'OpenArmX CSV TCP Path started')

        self.get_logger().info('Waiting for initial stable TCP pose...')
        initial_pose = self.get_current_tcp_pose()
        if initial_pose is None:
            self._emit_status(
                'ERROR',
                'Failed to read initial TCP pose; TF may be unavailable.'
            )
            self.get_logger().error('Failed to read initial TCP pose.')
            return False

        try:
            csv_groups, _metadata = self.load_csv_groups(self.csv_file)
        except Exception as error:
            self._emit_status('ERROR', f'CSV loading failed: {error}')
            self.get_logger().error(f'CSV loading failed: {error}')
            return False

        self.print_csv_summary(csv_groups)

        tcp_groups = csv_groups
        total_waypoints = sum(len(group) for group in tcp_groups.values())
        group_items = list(tcp_groups.items())
        first_group_id, first_waypoints = group_items[0]
        first_pose = first_waypoints[0]

        self.get_logger().info(
            'CSV waypoints will be sent directly as TCP target poses.'
        )
        self._emit_status('RECORD_START', 'Monitor recording started')
        self._emit_status(
            'JOB_PREFLIGHT_START',
            'Planning the initial approach, every painting group, and every group transition '
            'before issuing any robot motion.',
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'execution_deferred': True,
            }),
        )

        plan_queue = []
        approach_label = f'Initial approach to group {first_group_id}'
        self.get_logger().info(f'Preplanning {approach_label}.')
        approach_trajectory = self.compute_pose_goal_plan(
            first_pose, approach_label
        )
        predicted_state = None
        if approach_trajectory is not None:
            predicted_state = self.trajectory_end_state(
                approach_trajectory, approach_label
            )
        if approach_trajectory is not None and predicted_state is not None:
            plan_queue.append({
                'kind': 'approach',
                'trajectory': approach_trajectory,
                'label': approach_label,
                'target_pose': first_pose,
            })
            self._emit_status(
                'APPROACH_PREFLIGHT_COMPLETED',
                'Initial approach planned; remaining groups will be checked independently.',
            )
        else:
            self._emit_status(
                'APPROACH_SKIPPED',
                'Initial approach is unavailable; testing CSV groups from the current measured robot state.',
            )
            predicted_state = None
            if self.require_complete_preflight:
                self._emit_status(
                    'JOB_PREFLIGHT_FAILED',
                    'The REAL CSV job requires a successfully planned initial approach. No robot motion was issued.',
                )
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False

        global_start_wp = 0
        for group_index, (group_id, waypoints) in enumerate(group_items):
            group_end_wp = global_start_wp + len(waypoints) - 1
            self.get_logger().info(
                f'Preplanning group {group_id} '
                f'({group_index + 1}/{len(group_items)}), '
                f'waypoints {global_start_wp + 1}-{group_end_wp + 1}.'
            )

            group_plan = self.plan_group_locally(
                group_id, waypoints, predicted_state, global_start_wp
            )
            if group_plan is None and (self.require_complete_preflight or not self.collision_checking_enabled):
                self._emit_status(
                    'JOB_PREFLIGHT_FAILED',
                    f'Group {group_id}: not all CSV waypoints could be planned. No partial trajectory will be executed.',
                )
                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                return False
            if group_plan is None:
                self._emit_status(
                    'GROUP_SKIPPED',
                    f'Group {group_id} has no safely reachable segment from the current planned state; continuing with the next group.',
                    extra=json.dumps({
                        'skipped_group_id': str(group_id),
                        'group_index': group_index,
                        'total_groups': len(group_items),
                    }),
                )
                global_start_wp += len(waypoints)
                continue

            group_segments, predicted_state = group_plan
            plan_queue.append({
                'kind': 'group_start',
                'group_id': group_id,
                'group_index': group_index,
                'group_count': len(group_items),
                'waypoints': waypoints,
                'global_start_wp': global_start_wp,
                'global_end_wp': group_end_wp,
            })
            for segment in group_segments:
                segment['kind'] = 'group_segment'
                segment['group_id'] = group_id
                plan_queue.append(segment)
            plan_queue.append({
                'kind': 'group_end',
                'group_id': group_id,
            })

            global_start_wp += len(waypoints)

            if group_index < len(group_items) - 1:
                next_group_id, next_waypoints = group_items[group_index + 1]
                next_start = next_waypoints[0]
                transition_label = f'TCP transition {group_id} -> {next_group_id}'
                if self.tcp_poses_match(waypoints[-1], next_start):
                    self._emit_status(
                        'TRANSITION_ALREADY_SATISFIED',
                        f'{group_id} -> {next_group_id}: adjacent CSV group boundary '
                        'poses already match; no zero-duration transition is planned or executed.',
                        extra=json.dumps({
                            'from_group': str(group_id),
                            'to_group': str(next_group_id),
                            'motion_commanded': False,
                            'source_waypoints_preserved': True,
                        }),
                    )
                else:
                    self._emit_status(
                        'TRANSITION_PREFLIGHT_START',
                        f'Preplanning {transition_label} from the previous planned endpoint.',
                    )
                    transition_trajectory = self.compute_cartesian_path(
                        [next_start],
                        f'{transition_label} Cartesian',
                        start_state=predicted_state,
                        recovery_scaling=True,
                    )
                    if transition_trajectory is None:
                        self._emit_status(
                            'TRANSITION_PREFLIGHT_FALLBACK',
                            f'{transition_label}: Cartesian planning unavailable; trying MoveGroup.',
                        )
                        transition_trajectory = self.compute_pose_goal_plan(
                            next_start,
                            f'{transition_label} MoveGroup',
                            start_state=predicted_state,
                            recovery_scaling=True,
                        )

                    if transition_trajectory is None and (self.require_complete_preflight or not self.collision_checking_enabled):
                        self._emit_status(
                            'JOB_PREFLIGHT_FAILED',
                            f'{transition_label}: transition could not be planned without skipping motion. No partial trajectory will be executed.',
                        )
                        self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                        return False
                    if transition_trajectory is None:
                        self._emit_status(
                            'TRANSITION_SKIPPED',
                            f'{transition_label} is unreachable; the next group will be tested from the last valid planned state.',
                        )
                    else:
                        transition_end_state = self.trajectory_end_state(
                            transition_trajectory, transition_label
                        )
                        if transition_end_state is not None:
                            plan_queue.append({
                                'kind': 'transition',
                                'trajectory': transition_trajectory,
                                'label': transition_label,
                                'target_pose': next_start,
                                'timeline_start_wp': global_start_wp,
                            })
                            predicted_state = transition_end_state
                        else:
                            if self.require_complete_preflight or not self.collision_checking_enabled:
                                self._emit_status(
                                    'JOB_PREFLIGHT_FAILED',
                                    f'{transition_label}: invalid planned endpoint. No partial trajectory will be executed.',
                                )
                                self._emit_status('RECORD_STOP', 'Monitor recording stopped')
                                return False
                            self._emit_status(
                                'TRANSITION_SKIPPED',
                                f'{transition_label} produced an invalid endpoint; continuing without that transition.',
                            )

        planned_motion_count = sum(
            1 for item in plan_queue
            if item['kind'] in ('approach', 'group_segment', 'transition')
        )
        if planned_motion_count == 0:
            self._emit_status(
                'JOB_PREFLIGHT_NO_PATH',
                'No executable CSV trajectory was found; this robot will not report a successful painting cycle.',
            )
            self._emit_status('RECORD_STOP', 'Monitor recording stopped')
            return not self.collision_checking_enabled and not self.require_complete_preflight

        combined_label = 'Complete painting job'
        try:
            combined_trajectory = self._combine_planned_trajectories(plan_queue, combined_label)
            combined_trajectory = self._retime_trajectory_for_tcp_speed(combined_trajectory, combined_label)
        except Exception as error:
            self._emit_status(
                'JOB_PREFLIGHT_FAILED',
                f'{combined_label}: trajectory merge or global limit validation failed: {error}',
            )
            self._emit_status('RECORD_STOP', 'Monitor recording stopped')
            self.get_logger().error(f'{combined_label}: trajectory merge/retiming failed: {error}')
            return False

        self._emit_status(
            'JOB_PREFLIGHT_COMPLETED',
            'Original group and transition plans passed their existing collision-aware preflight; '
            'the merged trajectory passed global joint velocity and acceleration checks.',
            extra=json.dumps({
                'group_count': len(group_items),
                'waypoint_count': total_waypoints,
                'planned_segment_count': sum(
                    1 for item in plan_queue
                    if item['kind'] in ('approach', 'group_segment', 'transition')
                ),
                'combined_joint_points': len(combined_trajectory.joint_trajectory.points),
                'collision_checking_enabled': self.collision_checking_enabled,
                'global_velocity_acceleration_check': 'passed',
                'motion_issued_during_preflight': False,
            }),
        )

        self.get_logger().info(
            'Full-job preflight passed. One globally retimed trajectory is ready for execution.'
        )
        if self.ready_file:
            ready_parent = os.path.dirname(self.ready_file)
            if ready_parent:
                os.makedirs(ready_parent, exist_ok=True)
            with open(self.ready_file, 'w', encoding='utf-8') as ready_stream:
                ready_stream.write('READY\\n')
                ready_stream.flush()
        if self.trigger_file:
            self.get_logger().info('Full-job preflight is ready; waiting for the conveyor World X trigger.')
            while not os.path.exists(self.trigger_file):
                time.sleep(0.02)
        self._current_group_id = 'FULL_JOB'
        self._current_group_waypoints = []
        self._execution_record_group_id = 'FULL_JOB'
        self._start_execution_recording()

        if not self.execute_trajectory(combined_trajectory, combined_label, retime=False):
            self._emit_status(
                'EXEC_FAIL',
                'The single combined painting trajectory failed; no further motion will be issued.',
            )
            return False

        final_group_id, final_waypoints = group_items[-1]
        final_pose = final_waypoints[-1]
        if not self.verify_pose(
            final_pose,
            f'Complete painting job final endpoint (group {final_group_id})',
            measurement_event='PAINTING_END',
        ):
            self._emit_status(
                'EXEC_FAIL',
                'The combined trajectory finished but final TCP endpoint verification failed.',
            )
            return False

        self._emit_status('RECORD_STOP', 'Monitor recording stopped')
        if self._recovery_skipped_waypoints:
            message = (
                'CSV TCP PATH FINISHED WITH '
                f'{self._recovery_skipped_waypoints} SKIPPED WAYPOINT(S); '
                'PAINTING RESULT IS INCOMPLETE.'
            )
            self._emit_status('PROGRAM_END', message)
            self.get_logger().error(message)
            return False

        try:
            self._save_execution_csv()
        except Exception as error:
            self._emit_status(
                'EXECUTION_TRACE_SAVE_FAILED',
                f'Execution completed but trace CSV could not be saved: {error}',
            )
            self.get_logger().error(
                f'Execution trace CSV save failed: {error}'
            )
            return False

        self._emit_status('PROGRAM_END', 'CSV TCP PATH COMPLETED')
        self.get_logger().info('==========================================')
        self.get_logger().info('CSV TCP PATH COMPLETED SUCCESSFULLY.')
        self.get_logger().info('==========================================')
        return True


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Execute an OpenArmX TCP trajectory from a CSV file.'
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
        '--velocity-scale', type=float, default=0.20,
        help='Joint velocity limit scaling value (valid range: (0, 1], default: 0.20).',
    )
    parser.add_argument(
        '--tcp-speed', type=float, default=0.25,
        help='Requested TCP translation speed in meters per second (default: 0.25).',
    )
    parser.add_argument(
        '--acceleration-scale', type=float, default=0.40,
        help='MoveIt Cartesian acceleration scaling value (default: 0.40).',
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
    if not math.isfinite(options.tcp_speed) or options.tcp_speed <= 0.0:
        parser.error("--tcp-speed must be finite and greater than 0")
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
            tcp_speed=options.tcp_speed,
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
