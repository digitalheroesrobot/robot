#!/usr/bin/env python3
"""
Sequential OpenArmX left-arm TCP path builder.

Input CSV columns:
  t,x,y,z,qx,qy,qz,qw,group_id

Behavior:
- Uses the left arm only (7 joints).
- Keeps CSV row order within each group.
- Starts Group 1 from the current MoveIt robot state.
- Starts each subsequent group from the final accepted state
  of the previous group.
- Tries each original TCP pose first.
- If original IK/planning/path validation fails, searches nearby
  poses within a bounded position radius and orientation range.
- Processes ALL targets, even when an individual target fails.
- When a target fails, current state remains at the last accepted
  waypoint. The next target is planned from that state.
- A later successful target therefore bridges from the last
  accepted waypoint to the later target.
- Failed targets are recorded in the report CSV.
- Plans and collision-checks every accepted segment.
- No trajectory is executed.

Run after sourcing ROS 2 and the OpenArmX workspace.
"""

import argparse
import copy
import csv
import heapq
import json
import math
import numpy as np
import os
import sys
import time
import uuid

import tempfile
from dataclasses import dataclass

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped, Point, Pose
from moveit_msgs.msg import (
    PlanningSceneComponents,
    PlanningScene,
    CollisionObject,
    Constraints,
    JointConstraint,
)
from moveit_msgs.srv import (
    GetPlanningScene,
    GetPositionIK,
    GetStateValidity,
    GetMotionPlan,
    ApplyPlanningScene,
)
from visualization_msgs.msg import Marker, MarkerArray
from shape_msgs.msg import Mesh, MeshTriangle

from rcl_interfaces.srv import GetParameters
from rcl_interfaces.msg import ParameterType

LEFT_JOINTS = [
    f"openarmx_left_joint{i}" for i in range(1, 8)
]

TCP_LINK = "openarmx_left_hand_tcp"
GROUP_NAME = "left_arm"

REPORT_FIELDS = [
    "row_index",
    "t",
    "group_id",
    "connection_from_waypoint",
    "original_x",
    "original_y",
    "original_z",
    "selected_x",
    "selected_y",
    "selected_z",
    "selected_qx",
    "selected_qy",
    "selected_qz",
    "selected_qw",
    "candidate",
    "candidate_index",
    "ik_status",
    "path_status",
    "validated_states",
    "result",
    "requested_arrival_time",
    "actual_arrival_time",
    "time_status",
]

TRAJECTORY_FIELDS = [
    "group_id",
    "source_t",
    "waypoint_index",
    "segment_point",
    "time_from_start",
    "time_from_previous",
] + [
    name
    for joint in LEFT_JOINTS
    for name in (joint, joint + "_velocity")
]

REACHABILITY_FIELDS = [
    "t",
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "group_id",
    "candidate_id",
]

@dataclass
class Target:
    row_index: int
    t: str
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    group_id: str


def normalize_quaternion(qx, qy, qz, qw):
    n = math.sqrt(
        qx*qx + qy*qy + qz*qz + qw*qw
    )

    if n < 1e-12:
        raise ValueError("Quaternion norm is zero")

    return (
        qx/n,
        qy/n,
        qz/n,
        qw/n
    )


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b

    return (
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    )


def euler_quaternion(roll, pitch, yaw):
    cr = math.cos(roll/2)
    sr = math.sin(roll/2)

    cp = math.cos(pitch/2)
    sp = math.sin(pitch/2)

    cy = math.cos(yaw/2)
    sy = math.sin(yaw/2)

    return (
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
        cr*cp*cy + sr*sp*sy,
    )


def load_targets(path):
    targets = []

    required = {
        "t", "x", "y", "z",
        "qx", "qy", "qz", "qw",
        "group_id"
    }

    with open(
        path, "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError("CSV header is missing")

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                "Missing CSV columns: "
                + ", ".join(sorted(missing))
            )

        for idx, row in enumerate(reader, start=1):

            q = normalize_quaternion(
                float(row["qx"]),
                float(row["qy"]),
                float(row["qz"]),
                float(row["qw"])
            )

            targets.append(
                Target(
                    idx,
                    row["t"],
                    float(row["x"]),
                    float(row["y"]),
                    float(row["z"]),
                    q[0],
                    q[1],
                    q[2],
                    q[3],
                    str(row["group_id"]).strip()
                )
            )

    return targets


def state_joint_map(robot_state):
    return {
        n: p
        for n, p in zip(
            robot_state.joint_state.name,
            robot_state.joint_state.position
        )
    }


def set_left_positions(robot_state, positions):
    out = copy.deepcopy(robot_state)

    js = out.joint_state

    mapping = {
        n: i
        for i, n in enumerate(js.name)
    }

    for name, value in zip(LEFT_JOINTS, positions):

        if name not in mapping:
            raise RuntimeError(
                f"Joint {name} missing from MoveIt robot state"
            )

        js.position[mapping[name]] = float(value)

    return out


def left_positions(robot_state):
    mapping = state_joint_map(robot_state)

    missing = [
        n for n in LEFT_JOINTS
        if n not in mapping
    ]

    if missing:
        raise RuntimeError(
            "Missing left arm joints in state: "
            + ", ".join(missing)
        )

    return [
        mapping[n]
        for n in LEFT_JOINTS
    ]


def pose_for(target, xyz=None, quat=None, frame="world"):
    p = PoseStamped()

    p.header.frame_id = frame

    p.pose.position.x, \
    p.pose.position.y, \
    p.pose.position.z = (
        xyz if xyz is not None
        else (target.x, target.y, target.z)
    )

    q = (
        quat if quat is not None
        else (
            target.qx,
            target.qy,
            target.qz,
            target.qw
        )
    )

    (
        p.pose.orientation.x,
        p.pose.orientation.y,
        p.pose.orientation.z,
        p.pose.orientation.w
    ) = q

    return p


def candidate_poses(
    target,
    radius,
    angle_deg,
    position_step,
    max_candidates,
    orientation_step_deg=15.0,
    stage1_only=False,
    stage2_orientation_step_deg=None
):
    """
    1단계:
        위치를 고정하고 TCP local Z축 방향을 유지하면서
        TCP local Z축 주위로 자세를 회전하여 탐색한다.

    2단계:
        1단계에서 해를 찾지 못한 경우 사용할
        기존 XYZ 위치 오프셋 + TCP local Z축 회전 후보를 생성한다.
    """

    base_q = (
        target.qx,
        target.qy,
        target.qz,
        target.qw
    )

    original_xyz = (
        target.x,
        target.y,
        target.z
    )

    angle_range = abs(float(angle_deg))
    angle_step = float(orientation_step_deg)

    if angle_step <= 0:
        raise ValueError(
            "orientation_step_deg must be greater than zero"
        )

    # TCP local Z축 주위 회전각 생성
    spin_angles = [0.0]

    n_angles = int(math.floor(angle_range / angle_step))

    for i in range(1, n_angles + 1):
        angle = math.radians(i * angle_step)

        spin_angles.append(angle)
        spin_angles.append(-angle)

    if n_angles * angle_step < angle_range - 1e-9:
        boundary = math.radians(angle_range)

        spin_angles.append(boundary)
        spin_angles.append(-boundary)

    def make_pose(xyz, phi, label):
        dq = (
            0.0,
            0.0,
            math.sin(phi / 2.0),
            math.cos(phi / 2.0)
        )

        # 반드시 오른쪽 곱:
        # TCP local Z축 주위 회전
        q = quaternion_multiply(base_q, dq)

        q = normalize_quaternion(*q)

        return (
            xyz[0],
            xyz[1],
            xyz[2],
            q,
            label
        )

    # -------------------------------------------------
    # Stage 1: rotate at the original position first.
    # If that fails, translate along the original TCP local Z
    # axis in alternating +Z/-Z 5 mm increments, up to 10 mm.
    # Search all local-Z rotations at each translation.
    # -------------------------------------------------

    stage1 = []

    # Preserve the original-position rotation search as the first
    # priority so the added axial search is used only when needed.
    for phi in spin_angles:
        if abs(phi) < 1e-9:
            label = "original"
        else:
            label = (
                f"fixed_position_tcp_z_rotation_"
                f"{math.degrees(phi):.1f}"
            )

        stage1.append(make_pose(original_xyz, phi, label))

    # Unit vector of the original TCP local Z axis, expressed in
    # the target pose's reference frame. Translation is independent
    # of the candidate spin, so all rotations share the same offset.
    qx, qy, qz, qw = normalize_quaternion(*base_q)
    local_z = (
        2.0 * (qx * qz + qw * qy),
        2.0 * (qy * qz - qw * qx),
        1.0 - 2.0 * (qx * qx + qy * qy),
    )

    axial_step = 0.005
    axial_limit = min(max(0.0, float(radius)), 0.010)
    axial_steps = int(math.floor(axial_limit / axial_step + 1e-9))

    # Alternate forward and backward so the nearest correction is
    # tested first: +5 mm, -5 mm, +10 mm, -10 mm.
    for step_index in range(1, axial_steps + 1):
        distance = axial_step * step_index
        for sign in (1.0, -1.0):
            offset = sign * distance
            xyz = (
                original_xyz[0] + local_z[0] * offset,
                original_xyz[1] + local_z[1] * offset,
                original_xyz[2] + local_z[2] * offset,
            )
            for phi in spin_angles:
                label = (
                    f"tcp_local_z_translation_{offset:+.3f}_"
                    f"rotation_{math.degrees(phi):.1f}"
                )
                stage1.append(make_pose(xyz, phi, label))

    if stage1_only:
        return stage1, []

    # -------------------------------------------------
    # Stage 2 candidates: up to 10 mm TCP correction + 30-degree orientation steps
    # -------------------------------------------------

    stage2 = []
    stage2_angles = [0.0]
    stage2_step_deg = (
        float(stage2_orientation_step_deg)
        if stage2_orientation_step_deg is not None
        else angle_step
    )
    if stage2_step_deg <= 0.0:
        raise ValueError("stage2_orientation_step_deg must be greater than zero")
    stage2_steps = int(math.floor(angle_range / stage2_step_deg))
    for i in range(1, stage2_steps + 1):
        angle = math.radians(i * stage2_step_deg)
        stage2_angles.extend((angle, -angle))
    if stage2_steps * stage2_step_deg < angle_range - 1e-9:
        boundary = math.radians(angle_range)
        stage2_angles.extend((boundary, -boundary))

    steps = max(
        1,
        int(math.floor(radius / position_step))
    )

    # Bound candidate generation before materializing the 3D offset grid.
    # Stage 2 uses a coarser angular step than Stage 1 to keep fallback IK
    # calls bounded while still covering the full configured orientation range.
    offset_limit = max(
        1,
        int(math.ceil(max(0, int(max_candidates)) / len(stage2_angles)))
    )

    def offset_candidates():
        for ix in range(-steps, steps + 1):
            for iy in range(-steps, steps + 1):
                for iz in range(-steps, steps + 1):
                    dx = ix * position_step
                    dy = iy * position_step
                    dz = iz * position_step
                    if (
                        abs(dx) < 1e-9
                        and abs(dy) < 1e-9
                        and abs(dz) < 1e-9
                    ):
                        continue
                    distance_squared = dx * dx + dy * dy + dz * dz
                    if distance_squared <= radius * radius + 1e-12:
                        yield (dx, dy, dz)

    offsets = heapq.nsmallest(
        offset_limit,
        offset_candidates(),
        key=lambda value: (
            sum(component * component for component in value),
            value
        )
    )

    for dx, dy, dz in offsets:

        if (
            abs(dx) < 1e-9
            and abs(dy) < 1e-9
            and abs(dz) < 1e-9
        ):
            continue

        xyz = (
            target.x + dx,
            target.y + dy,
            target.z + dz
        )

        for phi in stage2_angles:
            if len(stage2) >= max(0, int(max_candidates)):
                break

            label = (
                f"position_{dx:.3f}_{dy:.3f}_{dz:.3f}_"
                f"tcp_z_rotation_{math.degrees(phi):.1f}"
            )

            stage2.append(
                make_pose(xyz, phi, label)
            )

        if len(stage2) >= max(0, int(max_candidates)):
            break

    return stage1, stage2


class SequentialPathBuilder(Node):

    def __init__(self, args):
        super().__init__(
            "openarmx_left_sequential_path_builder"
        )

        self.args = args
        self.performance_metrics = {
            name: {"calls": 0, "total_s": 0.0, "max_s": 0.0}
            for name in ("ik_service", "planning_service", "collision_service", "other_service")
        }
        self.path_validation_metrics = {
            "calls": 0,
            "total_s": 0.0,
            "states_checked": 0,
        }

        self.get_scene = self.create_client(
            GetPlanningScene,
            "/get_planning_scene"
        )
        self.apply_scene = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

        self.compute_ik = self.create_client(
            GetPositionIK,
            "/compute_ik"
        )

        self.check_validity = self.create_client(
            GetStateValidity,
            "/check_state_validity"
        )

        self.plan = self.create_client(
            GetMotionPlan,
            "/plan_kinematic_path"
        )

        # Remote parameter client for MoveIt move_group
        self.move_group_param_client = self.create_client(
            GetParameters,
            "/move_group/get_parameters"
        )

        self.marker_pub = self.create_publisher(
            MarkerArray,
            "/openarmx/left_sequential_tcp_path",
            10
        )

        for name, client in [
            ("/get_planning_scene", self.get_scene),
            ("/compute_ik", self.compute_ik),
            ("/check_state_validity", self.check_validity),
            ("/plan_kinematic_path", self.plan),
        ]:

            self.get_logger().info(
                f"Waiting for {name}"
            )

            if not client.wait_for_service(
                timeout_sec=30.0
            ):
                raise RuntimeError(
                    f"Service unavailable: {name}"
                )

        # Load individual velocity limits after
        # MoveIt services become available.
        self.load_joint_velocity_limits()

    def load_joint_velocity_limits(self):

        param_names = [
            "robot_description_planning.joint_limits."
            + joint + ".max_velocity"
            for joint in LEFT_JOINTS
        ]

        self.get_logger().info(
            "Reading individual joint velocity limits "
            "from remote /move_group parameter service"
        )

        req = GetParameters.Request()
        req.names = param_names

        response = self.call(
            self.move_group_param_client,
            req,
            timeout=10.0
        )

        values = response.values

        if len(values) != len(LEFT_JOINTS):
            raise RuntimeError(
                "Invalid joint velocity parameter count"
            )

        self.joint_velocity_limits = {}

        for joint, value in zip(
            LEFT_JOINTS,
            values
        ):

            if value.type not in (
                ParameterType.PARAMETER_DOUBLE,
                ParameterType.PARAMETER_INTEGER
            ):
                raise RuntimeError(
                    f"MoveIt parameter is missing or invalid: "
                    f"{joint}.max_velocity "
                    f"(parameter type={value.type})"
                )

            if value.type == ParameterType.PARAMETER_INTEGER:
                vmax = float(value.integer_value)
            else:
                vmax = float(value.double_value)

            if not math.isfinite(vmax) or vmax <= 0.0:
                raise RuntimeError(
                    f"Invalid max_velocity for {joint}: {vmax}"
                )

            allowed = (
                vmax * self.args.velocity_scaling
            )

            self.joint_velocity_limits[joint] = vmax

            self.get_logger().info(
                f"{joint}: "
                f"max_velocity={vmax:.6f} rad/s, "
                f"allowed_velocity={allowed:.6f} rad/s"
            )

        self.get_logger().info(
            "All seven left-arm joint velocity limits loaded."
        )

    def _record_metric(self, name, elapsed_s):
        metric = self.performance_metrics[name]
        metric["calls"] += 1
        metric["total_s"] += elapsed_s
        metric["max_s"] = max(metric["max_s"], elapsed_s)

    def log_performance_summary(self):
        self.get_logger().info("========== TRAJECTORY ANALYSIS PERFORMANCE ==========")
        labels = {
            "ik_service": "IK service",
            "planning_service": "Motion planning service",
            "collision_service": "Collision-check service",
            "other_service": "Other ROS services",
        }
        for name, metric in self.performance_metrics.items():
            calls = metric["calls"]
            total = metric["total_s"]
            average = total / calls if calls else 0.0
            self.get_logger().info(
                f"{labels[name]}: calls={calls}, total={total:.3f}s, "
                f"average={average:.4f}s, max={metric['max_s']:.3f}s"
            )
        path = self.path_validation_metrics
        average_path = path["total_s"] / path["calls"] if path["calls"] else 0.0
        self.get_logger().info(
            "Trajectory path validation: "
            f"calls={path['calls']}, total={path['total_s']:.3f}s, "
            f"average={average_path:.4f}s, states_checked={path['states_checked']}"
        )
        service_total = sum(item["total_s"] for item in self.performance_metrics.values())
        self.get_logger().info(
            f"Measured ROS service wait time (summed): {service_total:.3f}s"
        )
        self.get_logger().info("======================================================")

    def call(
        self,
        client,
        request,
        timeout=30.0
    ):
        if client is self.compute_ik:
            metric_name = "ik_service"
        elif client is self.plan:
            metric_name = "planning_service"
        elif client is self.check_validity:
            metric_name = "collision_service"
        else:
            metric_name = "other_service"

        started = time.perf_counter()
        try:
            future = client.call_async(request)

            rclpy.spin_until_future_complete(
                self,
                future,
                timeout_sec=timeout
            )

            if not future.done():
                raise TimeoutError(
                    "ROS service call timed out"
                )

            if future.exception():
                raise future.exception()

            return future.result()
        finally:
            self._record_metric(
                metric_name,
                time.perf_counter() - started
            )

    def get_scene_snapshot(self):

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
        )

        return self.call(
            self.get_scene,
            req
        ).scene

    def current_state(self):

        scene = self.get_scene_snapshot()

        state = copy.deepcopy(
            scene.robot_state
        )

        state.is_diff = False

        # Verify that all seven left-arm joints exist.
        left_positions(state)

        return state

    def solve_ik(
        self,
        start_state,
        target,
        xyz,
        quat
    ):

        req = GetPositionIK.Request()

        ik = req.ik_request

        ik.group_name = GROUP_NAME
        ik.ik_link_name = TCP_LINK

        ik.pose_stamped = pose_for(
            target,
            xyz,
            quat,
            self.args.frame
        )

        ik.robot_state = copy.deepcopy(
            start_state
        )

        ik.timeout = Duration(
            seconds=self.args.ik_timeout
        ).to_msg()

        ik.avoid_collisions = False

        response = self.call(
            self.compute_ik,
            req,
            timeout=self.args.service_timeout
        )

        if response.error_code.val != 1:
            return (
                None,
                f"IK_ERROR_{response.error_code.val}"
            )

        return response.solution, "IK_OK"

    def state_valid(self, state):

        req = GetStateValidity.Request()

        req.robot_state = state
        req.group_name = GROUP_NAME

        response = self.call(
            self.check_validity,
            req,
            timeout=self.args.service_timeout
        )

        return bool(response.valid), response

    def plan_segment(
        self,
        start_state,
        goal_state
    ):

        req = GetMotionPlan.Request()

        mpr = req.motion_plan_request

        mpr.group_name = GROUP_NAME

        mpr.start_state = copy.deepcopy(
            start_state
        )

        mpr.num_planning_attempts = (
            self.args.planning_attempts
        )

        mpr.allowed_planning_time = float(
            self.args.planning_time
        )

        mpr.max_velocity_scaling_factor = float(
            self.args.velocity_scaling
        )

        mpr.max_acceleration_scaling_factor = float(
            self.args.acceleration_scaling
        )

        mpr.planner_id = self.args.planner_id

        constraints = Constraints()

        goal = left_positions(goal_state)

        for name, pos in zip(
            LEFT_JOINTS,
            goal
        ):

            jc = JointConstraint()

            jc.joint_name = name
            jc.position = float(pos)

            jc.tolerance_above = float(
                self.args.goal_tolerance
            )

            jc.tolerance_below = float(
                self.args.goal_tolerance
            )

            jc.weight = 1.0

            constraints.joint_constraints.append(jc)

        mpr.goal_constraints = [constraints]

        response = self.call(
            self.plan,
            req,
            timeout=self.args.plan_timeout
        )

        result = response.motion_plan_response

        if (
            result.error_code.val != 1
            or not result.trajectory.joint_trajectory.points
        ):

            return (
                None,
                f"PLAN_ERROR_{result.error_code.val}"
            )

        return result.trajectory, "PLAN_OK"

    def validate_trajectory(
        self,
        start_state,
        trajectory
    ):
        validation_started = time.perf_counter()
        states_checked = 0

        try:
            jt = trajectory.joint_trajectory
            names = list(jt.joint_names)

            if not jt.points:
                return False, 0, "EMPTY_TRAJECTORY"

            missing = [
                n for n in LEFT_JOINTS
                if n not in names
            ]

            if missing:
                return (
                    False,
                    0,
                    "PLANNER_TRAJECTORY_MISSING_LEFT_JOINTS"
                )

            indices = [
                names.index(n)
                for n in LEFT_JOINTS
            ]
            previous = left_positions(start_state)

            # Reuse one private RobotState and its joint-name index map.
            # The previous implementation deep-copied the complete RobotState
            # and rebuilt the same map for every interpolated sample.
            state = copy.deepcopy(start_state)
            joint_state = state.joint_state
            state_indices = {
                name: index
                for index, name in enumerate(joint_state.name)
            }
            left_state_indices = [
                state_indices[name]
                for name in LEFT_JOINTS
            ]

            for point in jt.points:
                target = [
                    point.positions[index]
                    for index in indices
                ]

                max_delta = max(
                    abs(a - b)
                    for a, b in zip(previous, target)
                )
                nsteps = max(
                    1,
                    int(math.ceil(
                        max_delta / math.radians(
                            self.args.max_joint_step_deg
                        )
                    ))
                )

                for step in range(1, nsteps + 1):
                    alpha = step / nsteps
                    for joint_index, start_value, end_value in zip(
                        left_state_indices, previous, target
                    ):
                        joint_state.position[joint_index] = (
                            start_value + alpha * (end_value - start_value)
                        )

                    valid, _ = self.state_valid(state)
                    states_checked += 1

                    if not valid:
                        return (
                            False,
                            states_checked,
                            "INTERPOLATED_STATE_IN_COLLISION"
                        )

                previous = target

            return True, states_checked, "PATH_VALID"
        finally:
            elapsed = time.perf_counter() - validation_started
            self.path_validation_metrics["calls"] += 1
            self.path_validation_metrics["total_s"] += elapsed
            self.path_validation_metrics["states_checked"] += states_checked

    def make_markers(self, selected_points):

        arr = MarkerArray()

        line = Marker()

        line.header.frame_id = self.args.frame
        line.header.stamp = (
            self.get_clock().now().to_msg()
        )

        line.ns = "left_sequential_tcp"
        line.id = 0

        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD

        line.scale.x = 0.004

        (
            line.color.r,
            line.color.g,
            line.color.b,
            line.color.a
        ) = (
            0.1,
            0.8,
            0.2,
            1.0
        )

        for p in selected_points:

            pt = Point()

            pt.x, pt.y, pt.z = p

            line.points.append(pt)

        arr.markers.append(line)

        self.marker_pub.publish(arr)


    def _capture_conveyor_collision_object(self, object_id):
        """Capture only the uniquely named collision object created by this analysis."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene = self.call(
            self.get_scene, request, timeout=self.args.service_timeout
        )
        for collision_object in scene.scene.world.collision_objects:
            if collision_object.id == object_id:
                if not collision_object.mesh_poses:
                    raise RuntimeError(
                        f"Analysis collision object {object_id} has no mesh pose."
                    )
                if collision_object.header.frame_id not in ("world", ""):
                    raise RuntimeError(
                        f"Analysis collision object {object_id} is not in the World frame."
                    )
                return copy.deepcopy(collision_object)
        raise RuntimeError(
            f"Robot1 analysis collision object was not registered: {object_id}"
        )

    def _remove_stale_conveyor_collision_objects(self):
        """Remove only abandoned analysis objects from earlier interrupted runs."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        response = self.call(
            self.get_scene, request,
            timeout=min(float(self.args.service_timeout), 5.0)
        )
        stale_ids = []
        for item in response.scene.world.collision_objects:
            object_id = str(item.id)
            if not object_id.startswith("robot1_conveyor_analysis_"):
                continue
            parts = object_id.split("_")
            owner_pid = None
            if len(parts) >= 5 and parts[3].isdigit():
                owner_pid = int(parts[3])
            if owner_pid is not None:
                try:
                    os.kill(owner_pid, 0)
                    continue
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # The owner is alive but belongs to another user.
                    continue
            stale_ids.append(object_id)
        if not stale_ids:
            return
        if not self.apply_scene.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(
                "Cannot remove abandoned Robot1 conveyor analysis objects: "
                "/apply_planning_scene is unavailable."
            )
        scene_diff = PlanningScene()
        scene_diff.is_diff = True
        for object_id in stale_ids:
            collision_object = CollisionObject()
            collision_object.id = object_id
            collision_object.operation = CollisionObject.REMOVE
            scene_diff.world.collision_objects.append(collision_object)
        apply_request = ApplyPlanningScene.Request()
        apply_request.scene = scene_diff
        apply_response = self.call(
            self.apply_scene, apply_request, timeout=3.0
        )
        if not apply_response.success:
            raise RuntimeError(
                "MoveIt rejected removal of abandoned Robot1 conveyor "
                "analysis collision objects."
            )
        self.get_logger().warning(
            "Removed abandoned Robot1 conveyor analysis objects from an "
            "interrupted earlier run: " + ", ".join(stale_ids)
        )

    def _register_conveyor_collision_object(self, object_id):
        """Register the fixed pump_A analysis mesh under a private per-run ID."""
        config_path = self.args.conveyor_collision_config
        if not config_path:
            raise RuntimeError(
                "The fixed pump_A.STL analysis mesh configuration is missing."
            )
        try:
            import trimesh
        except ImportError as error:
            raise RuntimeError(
                "trimesh is required to register the conveyor analysis collision mesh."
            ) from error

        with open(config_path, "r", encoding="utf-8") as stream:
            config = json.load(stream)
        mesh_path = os.path.abspath(str(config["mesh_path"]))
        mesh_scale = float(config.get("mesh_scale", 0.001))
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(
                f"Robot1 conveyor analysis STL does not exist: {mesh_path}"
            )
        if not math.isfinite(mesh_scale) or mesh_scale <= 0.0:
            raise ValueError("Invalid conveyor analysis mesh scale.")

        position = [float(value) for value in config["position_world_m"]]
        quaternion = [float(value) for value in config["quaternion_world_xyzw"]]
        if (
            len(position) != 3
            or len(quaternion) != 4
            or not all(math.isfinite(value) for value in position + quaternion)
        ):
            raise ValueError("Invalid World pose in conveyor analysis collision configuration.")
        quaternion_norm = math.sqrt(sum(value * value for value in quaternion))
        if quaternion_norm <= 1e-12:
            raise ValueError("Invalid zero-length product quaternion.")
        quaternion = [value / quaternion_norm for value in quaternion]

        mesh = trimesh.load(mesh_path, force="mesh", process=True)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError(f"Could not load analysis collision geometry from {mesh_path}.")

        collision_mesh = Mesh()
        for vertex in mesh.vertices:
            point = Point()
            point.x = float(vertex[0] * mesh_scale)
            point.y = float(vertex[1] * mesh_scale)
            point.z = float(vertex[2] * mesh_scale)
            collision_mesh.vertices.append(point)
        for face in mesh.faces:
            triangle = MeshTriangle()
            triangle.vertex_indices = [int(face[0]), int(face[1]), int(face[2])]
            collision_mesh.triangles.append(triangle)

        collision_object = CollisionObject()
        collision_object.header.frame_id = "world"
        collision_object.id = object_id
        collision_object.meshes.append(collision_mesh)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = position
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = quaternion
        collision_object.mesh_poses.append(pose)
        collision_object.operation = CollisionObject.ADD

        if not self.apply_scene.wait_for_service(timeout_sec=self.args.service_timeout):
            raise RuntimeError("Robot1 /apply_planning_scene service is unavailable.")
        scene_diff = PlanningScene()
        scene_diff.is_diff = True
        scene_diff.world.collision_objects.append(collision_object)
        request = ApplyPlanningScene.Request()
        request.scene = scene_diff
        response = self.call(
            self.apply_scene, request, timeout=self.args.service_timeout
        )
        if not response.success:
            raise RuntimeError(
                f"MoveIt rejected registration of analysis collision object {object_id}."
            )

        self.get_logger().info(
            f"Registered analysis-only collision object {object_id} "
            f"from fixed STL: {mesh_path}"
        )

    def _remove_conveyor_collision_object(self, object_id):
        """Remove only this run's uniquely named object using a bounded cleanup wait."""
        if not self.apply_scene.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(
                "Robot1 /apply_planning_scene did not recover; "
                "the temporary analysis object may remain in the planning scene."
            )
        collision_object = CollisionObject()
        collision_object.id = object_id
        collision_object.operation = CollisionObject.REMOVE
        scene_diff = PlanningScene()
        scene_diff.is_diff = True
        scene_diff.world.collision_objects.append(collision_object)
        request = ApplyPlanningScene.Request()
        response = self.call(self.apply_scene, request, timeout=3.0)
        if not response.success:
            raise RuntimeError(
                f"MoveIt rejected cleanup of analysis collision object {object_id}."
            )
        self.get_logger().info(
            f"Removed analysis-only collision object {object_id}."
        )

    def _set_conveyor_collision_x(self, world_x_delta_m):
        """Move only this run's private analysis mesh along World X."""
        original = getattr(self, "_conveyor_collision_original", None)
        if original is None:
            raise RuntimeError("The analysis collision object was not captured.")
        if not self.apply_scene.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("Robot1 /apply_planning_scene service is unavailable.")

        moved = CollisionObject()
        moved.id = original.id
        moved.header.frame_id = original.header.frame_id or "world"
        moved.mesh_poses = copy.deepcopy(original.mesh_poses)
        for pose in moved.mesh_poses:
            pose.position.x = (
                float(pose.position.x) + float(world_x_delta_m)
            )
        moved.operation = CollisionObject.MOVE

        scene_diff = PlanningScene()
        scene_diff.is_diff = True
        scene_diff.world.collision_objects.append(moved)
        request = ApplyPlanningScene.Request()
        request.scene = scene_diff
        response = self.call(
            self.apply_scene, request, timeout=self.args.service_timeout
        )
        if not response.success:
            raise RuntimeError(
                f"MoveIt rejected analysis mesh World-X update "
                f"(delta={float(world_x_delta_m):.6f} m)."
            )
        self._conveyor_collision_moved = True

    def run_conveyor(self, targets):
        """Run conveyor analysis with a separate, temporary pump_A collision mesh."""
        # Recover any uniquely named temporary objects left by a prior process
        # that was terminated before its finally block could run.
        self._remove_stale_conveyor_collision_objects()
        self._conveyor_collision_id = (
            f"robot1_conveyor_analysis_{os.getpid()}_{uuid.uuid4().hex}"
        )
        self._conveyor_collision_original = None
        self._conveyor_collision_moved = False
        self._conveyor_last_accepted_group_id = None
        # Mark cleanup as required before ADD: the service can apply the scene
        # diff and then time out before returning its response.
        self._conveyor_collision_created = True
        primary_error = None
        try:
            self._register_conveyor_collision_object(
                self._conveyor_collision_id
            )
            self._conveyor_collision_original = (
                self._capture_conveyor_collision_object(
                    self._conveyor_collision_id
                )
            )
            return self._run_conveyor_scan_and_validate(targets)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                if self._conveyor_collision_created:
                    # Remove this run's private object directly. Moving it back
                    # first adds another service call and is unnecessary.
                    self._remove_conveyor_collision_object(
                        self._conveyor_collision_id
                    )
            except Exception as cleanup_error:
                self.get_logger().error(
                    "Analysis collision-object cleanup failed: "
                    f"{cleanup_error}"
                )
                if primary_error is None:
                    raise RuntimeError(
                        "Conveyor analysis completed but its temporary "
                        "collision object could not be removed."
                    ) from cleanup_error
            finally:
                self._conveyor_collision_original = None
                self._conveyor_collision_moved = False
                self._conveyor_collision_created = False
                self._conveyor_collision_id = None
                self._conveyor_last_accepted_group_id = None

    def _scan_conveyor_position(
        self, targets, scan_position, initial_state, target_indices=None
    ):
        """Check only the requested original waypoint indices at one World-X pose."""
        delta = [float(value) for value in scan_position["delta_robot_m"]]
        if len(delta) != 3 or not all(math.isfinite(value) for value in delta):
            raise ValueError("Invalid Robot-base conveyor displacement.")
        indices = (
            range(len(targets))
            if target_indices is None
            else sorted(set(int(index) for index in target_indices))
        )
        coverage = {}
        chosen = {}
        for index in indices:
            if index < 0 or index >= len(targets):
                raise IndexError(f"Invalid conveyor target index: {index}")
            target = targets[index]
            shifted = Target(
                target.row_index, target.t,
                target.x + delta[0], target.y + delta[1], target.z + delta[2],
                target.qx, target.qy, target.qz, target.qw, target.group_id
            )
            candidates = self._conveyor_candidates[index]
            for candidate_index, (base_x, base_y, base_z, quaternion, label) in enumerate(candidates, start=1):
                x = base_x + delta[0]
                y = base_y + delta[1]
                z = base_z + delta[2]
                solution, _ = self.solve_ik(
                    initial_state, shifted, (x, y, z), quaternion
                )
                if solution is None:
                    continue
                goal_state = copy.deepcopy(initial_state)
                solution_map = state_joint_map(solution)
                try:
                    goal_state = set_left_positions(
                        goal_state, [solution_map[name] for name in LEFT_JOINTS]
                    )
                except KeyError:
                    continue
                valid, _ = self.state_valid(goal_state)
                if not valid:
                    continue
                chosen[index] = {
                    "candidate": str(label),
                    "candidate_index": candidate_index,
                    "x": float(x), "y": float(y), "z": float(z),
                    "qx": float(quaternion[0]), "qy": float(quaternion[1]),
                    "qz": float(quaternion[2]), "qw": float(quaternion[3]),
                }
                break

            # Emit this waypoint as soon as its IK/collision checks finish;
            # do not wait for the remaining points at this X position.
            preview_event = {
                "index": int(index),
                "x_world_m": float(scan_position["x_world_m"]),
                "status": "PASS" if index in chosen else "FAIL",
            }
            print(
                "CONVEYOR_PREVIEW " + json.dumps(preview_event, separators=(",", ":")),
                flush=True,
            )

        x_world = round(float(scan_position["x_world_m"]), 9)
        coverage[x_world] = chosen
        return coverage

    def _assign_forward_x_positions(self, targets, coverage, start_x):
        """Find a minimum-cost nondecreasing X assignment for the ordered route."""
        # The conveyor can only advance from its current physical X.
        # Backward probes remain diagnostic data and must never be selected
        # as production assignments.
        positions = sorted(
            x for x in coverage if float(x) >= float(start_x) - 1e-9
        )
        if not targets:
            raise ValueError("The recorded trajectory is empty.")
        if not positions:
            raise RuntimeError(
                "No scanned X position is at or ahead of the current conveyor position."
            )
        previous_cost = {}
        backtrack = []
        transition_penalty = 0.05
        for index in range(len(targets)):
            current_cost = {}
            parent = {}
            for x in positions:
                if index not in coverage[x]:
                    continue
                if index == 0:
                    current_cost[x] = abs(x - start_x)
                    parent[x] = None
                    continue
                candidates = [
                    (cost + (0.0 if math.isclose(prev_x, x, abs_tol=1e-9)
                             else transition_penalty + max(0.0, x - prev_x)), prev_x)
                    for prev_x, cost in previous_cost.items()
                    if prev_x <= x + 1e-9
                ]
                if candidates:
                    best_cost, best_x = min(candidates)
                    current_cost[x] = best_cost
                    parent[x] = best_x
            if not current_cost:
                raise RuntimeError(
                    f"No forward-only conveyor assignment covers trajectory point {index + 1}. "
                    "The scan found no monotonic X schedule for the complete route."
                )
            backtrack.append(parent)
            previous_cost = current_cost
        final_x = min(previous_cost, key=previous_cost.get)
        assignment = [final_x]
        for index in range(len(targets) - 1, 0, -1):
            final_x = backtrack[index][final_x]
            assignment.append(final_x)
        assignment.reverse()
        return assignment

    def _run_conveyor_scan_and_validate(self, targets):
        """Scan the selected X first, then search only unresolved waypoints."""
        with open(self.args.conveyor_scan_file, "r", encoding="utf-8") as stream:
            scan_config = json.load(stream)
        coarse_positions = scan_config.get("positions", [])
        if not coarse_positions:
            raise ValueError("Conveyor scan configuration contains no X positions.")
        start_x = float(scan_config["current_x_m"])
        initial_state = self.current_state()
        self._conveyor_start_state = copy.deepcopy(initial_state)
        self._conveyor_last_accepted_waypoint = None
        self._conveyor_candidates = []
        for target in targets:
            stage1, stage2 = candidate_poses(
                target,
                self.args.radius,
                self.args.orientation_limit_deg,
                self.args.position_step,
                self.args.max_candidates,
                self.args.orientation_step_deg,
                stage1_only=False,
                stage2_orientation_step_deg=30.0
            )
            self._conveyor_candidates.append(stage1 + stage2)
        coverage = {}
        # Record every tested waypoint, including failures. Coverage alone
        # stores PASS results and is not sufficient to infer scan boundaries.
        tested_indices_by_x = {}

        def remember_tested(scan_result, indices):
            if not scan_result:
                return
            tested_x = next(iter(scan_result))
            tested_indices_by_x.setdefault(tested_x, set()).update(
                int(index) for index in indices
            )

        self.get_logger().info(
            f"Conveyor coverage scan: {len(coarse_positions)} coarse X positions, "
            f"{len(targets)} original route points. Testing the selected X first. "
            "TCP correction radius=10 mm; Stage 1 rotation step=15 deg; "
            "Stage 2 rotation step=30 deg; maximum same-stroke joint step=30 deg."
        )

        center_positions = [
            item for item in coarse_positions
            if int(item.get("direction", 0)) == 0
            or math.isclose(float(item["x_world_m"]), start_x, abs_tol=1e-9)
        ]
        if not center_positions:
            raise ValueError("Conveyor scan is missing the selected starting X.")
        center_position = center_positions[0]
        self._set_conveyor_collision_x(0.0)
        center_result = self._scan_conveyor_position(
            targets, center_position, initial_state,
            target_indices=range(len(targets))
        )
        coverage.update(center_result)
        remember_tested(center_result, range(len(targets)))
        center_x = next(iter(center_result))
        center_passed = set(center_result[center_x])
        remaining = set(range(len(targets))) - center_passed
        self.get_logger().info(
            f"INITIAL X={center_x:.3f} m: {len(center_passed)}/{len(targets)} "
            f"points pass IK and goal collision; {len(remaining)} require X search."
        )

        if self.args.conveyor_progress_file:
            with open(self.args.conveyor_progress_file, "w", encoding="utf-8") as stream:
                json.dump({
                    "phase": "INITIAL",
                    "completed": 1,
                    "total": len(coarse_positions),
                    "x_world_m": center_x,
                    "covered_points": len(center_passed),
                    "total_points": len(targets),
                    "remaining_points": len(remaining),
                    "direction": 0,
                }, stream)

        # Probe both directions at the same 5 mm distance before committing
        # to a search direction. Compare total route coverage (including points
        # already solved at the selected X), not just the newly solved subset.
        direction_positions = {1: [], -1: []}
        for item in coarse_positions:
            x_value = float(item["x_world_m"])
            if math.isclose(x_value, start_x, abs_tol=1e-9):
                continue
            direction = int(item.get(
                "direction", 1 if x_value > start_x else -1
            ))
            if direction in direction_positions:
                direction_positions[direction].append(item)
        for direction in (1, -1):
            direction_positions[direction].sort(
                key=lambda item: abs(float(item["x_world_m"]) - start_x)
            )

        stopped_directions = set()
        coarse_scan_count = 0
        first_probe_results = {}
        direction_scores = {}
        last_improving_x = {}
        refinement_intervals = {}
        probe_remaining = set(remaining)

        # Equal-distance probes provide a fair comparison. A direction's
        # score is the number of distinct original points covered at its
        # first 5 mm sample plus the points already covered at the center.
        for direction in (1, -1):
            positions = direction_positions[direction]
            if not positions or not probe_remaining:
                direction_scores[direction] = len(center_passed)
                continue
            scan_position = positions[0]
            x_value = float(scan_position["x_world_m"])
            if self.args.stop_file and os.path.exists(self.args.stop_file):
                self._write_conveyor_result(targets, coverage, [], [], stopped=True)
                self._conveyor_start_state = None
                self._conveyor_candidates = None
                return False
            self._set_conveyor_collision_x(x_value - start_x)
            result = self._scan_conveyor_position(
                targets, scan_position, initial_state,
                target_indices=sorted(probe_remaining)
            )
            coverage.update(result)
            remember_tested(result, probe_remaining)
            result_x = next(iter(result))
            newly_covered = set(result[result_x])
            first_probe_results[direction] = newly_covered
            direction_scores[direction] = len(center_passed | newly_covered)
            if newly_covered:
                last_improving_x[direction] = x_value
            coarse_scan_count += 1
            self.get_logger().info(
                f"DIRECTION PROBE X={result_x:.3f} m "
                f"({'+' if direction > 0 else '-'}): "
                f"{direction_scores[direction]}/{len(targets)} total points covered "
                f"({len(newly_covered)} newly solved)."
            )
            if not newly_covered:
                stopped_directions.add(direction)
                self.get_logger().info(
                    f"No unresolved point is reachable at the first "
                    f"{'positive' if direction > 0 else 'negative'} X probe."
                )

        # Prefer the direction that covers more of the complete route.
        # On an exact tie, choose +X deterministically because conveyor
        # execution itself is forward-only.
        preferred_direction = max(
            (1, -1),
            key=lambda direction: (
                direction_scores.get(direction, len(center_passed)),
                direction,
            ),
        )
        search_order = [preferred_direction, -preferred_direction]
        self.get_logger().info(
            f"Direction selected: "
            f"{'FORWARD (+X)' if preferred_direction > 0 else 'BACKWARD (-X)'} "
            f"first; forward={direction_scores.get(1, len(center_passed))}/"
            f"{len(targets)}, backward={direction_scores.get(-1, len(center_passed))}/"
            f"{len(targets)}."
        )

        # Both first probes have now been measured. Preserve every discovered
        # candidate and remove their newly solved points from the unresolved set.
        for solved in first_probe_results.values():
            remaining.difference_update(solved)

        # Search the better direction outward first, then use the other side
        # only for points that remain unresolved. Do not alternate blindly.
        for direction in search_order:
            if direction in stopped_directions or not remaining:
                continue
            positions = direction_positions[direction][1:]
            for scan_position in positions:
                x_value = float(scan_position["x_world_m"])
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    self._write_conveyor_result(targets, coverage, [], [], stopped=True)
                    self._conveyor_start_state = None
                    self._conveyor_candidates = None
                    return False
                if not remaining:
                    break
                self._set_conveyor_collision_x(x_value - start_x)
                scan_indices = sorted(remaining)
                result = self._scan_conveyor_position(
                    targets, scan_position, initial_state,
                    target_indices=scan_indices
                )
                coverage.update(result)
                remember_tested(result, scan_indices)
                coarse_scan_count += 1
                result_x = next(iter(result))
                newly_covered = set(result[result_x])
                remaining_before_scan = set(remaining)
                remaining.difference_update(newly_covered)
                self.get_logger().info(
                    f"COARSE X={result_x:.3f} m "
                    f"({'+' if direction > 0 else '-'}): "
                    f"{len(newly_covered)}/{len(scan_indices)} unresolved points solved; "
                    f"{len(remaining)} remain."
                )
                if self.args.conveyor_progress_file:
                    with open(self.args.conveyor_progress_file, "w", encoding="utf-8") as stream:
                        json.dump({
                            "phase": "COARSE",
                            "completed": coarse_scan_count,
                            "total": max(0, len(coarse_positions) - 1),
                            "x_world_m": result_x,
                            "covered_points": len(newly_covered),
                            "scanned_points": len(scan_indices),
                            "total_points": len(targets),
                            "remaining_points": len(remaining),
                            "direction": direction,
                            "preferred_direction": preferred_direction,
                            "forward_coverage": direction_scores.get(1, len(center_passed)),
                            "backward_coverage": direction_scores.get(-1, len(center_passed)),
                        }, stream)

                if newly_covered:
                    last_improving_x[direction] = result_x
                else:
                    stopped_directions.add(direction)
                    previous_improvement_x = last_improving_x.get(direction)
                    if previous_improvement_x is not None:
                        refinement_intervals[direction] = (
                            float(previous_improvement_x),
                            float(result_x),
                            remaining_before_scan,
                        )
                    self.get_logger().info(
                        f"Coarse scan stopped toward "
                        f"{'increasing' if direction > 0 else 'decreasing'} X "
                        f"at {result_x:.3f} m: no remaining failed point is reachable."
                    )
                    break

        if remaining:
            self.get_logger().warning(
                f"Coarse scan ended with {len(remaining)} unresolved trajectory points: "
                + ", ".join(str(index + 1) for index in sorted(remaining)[:20])
            )

        # After a 5 mm step stops producing new reachable points, backtrack
        # from the last improving X toward the previous known position in 1 mm
        # increments. Only points still unresolved at the stopping boundary are
        # checked; already solved points are never repeated.
        fine_by_x = {}
        coarse_config = {
            round(float(item["x_world_m"]), 9): item
            for item in coarse_positions
        }
        for direction, (last_x, stop_x, unresolved_at_stop) in refinement_intervals.items():
            if not unresolved_at_stop:
                continue
            span = abs(stop_x - last_x)
            steps = int(round(span / 0.001))
            if steps <= 1:
                continue
            last_cfg = coarse_config.get(round(last_x, 9))
            stop_cfg = coarse_config.get(round(stop_x, 9))
            if last_cfg is None or stop_cfg is None:
                continue
            last_delta = np.asarray(last_cfg["delta_robot_m"], dtype=np.float64)
            stop_delta = np.asarray(stop_cfg["delta_robot_m"], dtype=np.float64)
            for step in range(1, steps):
                # Reverse the stopped search direction, moving back toward the
                # last known improving X one millimeter at a time.
                x_value = round(last_x - direction * step * 0.001, 9)
                ratio = (x_value - last_x) / (stop_x - last_x)
                delta = (
                    last_delta + (stop_delta - last_delta) * ratio
                ).tolist()
                fine_by_x[x_value] = {
                    "x_world_m": x_value,
                    "delta_robot_m": delta,
                    "direction": -direction,
                    "target_indices": set(unresolved_at_stop),
                    "backtrack_order": step,
                }

        fine_positions = sorted(
            fine_by_x.values(),
            key=lambda item: (
                0 if int(item["direction"]) < 0 else 1,
                int(item["backtrack_order"]),
            )
        )
        for item in fine_positions:
            item["target_indices"] = sorted(item["target_indices"])

        if fine_positions:
            self.get_logger().info(
                f"Backtracking {len(fine_positions)} X positions at 1 mm "
                "from the last improving position; checking unresolved points only."
            )
            for fine_index, scan_position in enumerate(fine_positions, start=1):
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    self._write_conveyor_result(targets, coverage, [], [], stopped=True)
                    self._conveyor_start_state = None
                    self._conveyor_candidates = None
                    return False
                fine_indices = sorted(
                    set(scan_position["target_indices"]) & remaining
                )
                if not fine_indices:
                    continue
                self._set_conveyor_collision_x(
                    float(scan_position["x_world_m"]) - start_x
                )
                result = self._scan_conveyor_position(
                    targets, scan_position, initial_state,
                    target_indices=fine_indices
                )
                coverage.update(result)
                remember_tested(result, fine_indices)
                fine_x = next(iter(result))
                newly_covered = set(result[fine_x])
                remaining.difference_update(newly_covered)
                self.get_logger().info(
                    f"BACKTRACK X={fine_x:.3f} m: "
                    f"{len(newly_covered)}/{len(fine_indices)} unresolved points solved; "
                    f"{len(remaining)} remain."
                )
                if self.args.conveyor_progress_file:
                    with open(self.args.conveyor_progress_file, "w", encoding="utf-8") as stream:
                        json.dump({
                            "phase": "BACKTRACK",
                            "completed": fine_index,
                            "total": len(fine_positions),
                            "x_world_m": fine_x,
                            "covered_points": len(newly_covered),
                            "scanned_points": len(fine_indices),
                            "total_points": len(targets),
                            "remaining_points": len(remaining),
                            "direction": int(scan_position["direction"]),
                        }, stream)

        # If the first-pass candidates cannot form a monotonic schedule,
        # perform a narrowly targeted repair: revisit only the waypoint that
        # blocks the dynamic-programming assignment, and only at X positions
        # already scanned. Normally this loop performs no additional IK calls.
        scan_configs = {
            round(float(item["x_world_m"]), 9): item
            for item in coarse_positions + fine_positions
        }
        repair_attempted = set()
        assignment_error = None
        while True:
            coverage_sets = {
                x: set(rows.keys()) for x, rows in coverage.items()
            }
            try:
                assignment = self._assign_forward_x_positions(
                    targets, coverage_sets, start_x
                )
                assignment_error = None
                break
            except RuntimeError as exc:
                assignment_error = exc
                marker = "trajectory point "
                try:
                    blocked_index = int(str(exc).split(marker, 1)[1].split(".", 1)[0]) - 1
                except (IndexError, ValueError):
                    break
                if blocked_index < 0 or blocked_index >= len(targets):
                    break
                if blocked_index in repair_attempted:
                    break
                repair_attempted.add(blocked_index)
                added_candidates = 0
                for repair_x in sorted(scan_configs):
                    if repair_x < start_x - 1e-9:
                        continue
                    # Only revisit positions where a real scan already ran.
                    # scan_configs also contains the full unvisited 0-5.1 m
                    # grid, which must never trigger a new full-range repair.
                    if repair_x not in tested_indices_by_x:
                        continue
                    if blocked_index in tested_indices_by_x[repair_x]:
                        continue
                    scan_cfg = scan_configs[repair_x]
                    self._set_conveyor_collision_x(repair_x - start_x)
                    repair_result = self._scan_conveyor_position(
                        targets, scan_cfg, initial_state,
                        target_indices=[blocked_index]
                    )
                    remember_tested(repair_result, [blocked_index])
                    repair_rows = repair_result.get(repair_x, {})
                    if repair_rows:
                        coverage.setdefault(repair_x, {}).update(repair_rows)
                        added_candidates += len(repair_rows)
                self.get_logger().info(
                    f"Forward-schedule repair checked only trajectory point "
                    f"{blocked_index + 1} at previously scanned X positions; "
                    f"added {added_candidates} candidate positions."
                )
                if added_candidates == 0:
                    break

        if assignment_error is not None:
            exc = assignment_error
            self.report_rows = [
                {
                    "row_index": index + 1,
                    "t": target.t,
                    "group_id": target.group_id,
                    "result": "FAIL",
                    "path_status": "NO_FORWARD_CONVEYOR_COVERAGE",
                    "conveyor_x_world_m": "",
                    "conveyor_segment": "",
                    "failure_reason": str(exc),
                }
                for index, target in enumerate(targets)
            ]
            self.trajectory_rows = []
            self.processed_indices = set()
            self._write_conveyor_result(
                targets, coverage, [], [{
                    "segment": 0,
                    "start_index": 0,
                    "end_index": max(0, len(targets) - 1),
                    "x_world_m": None,
                    "result": "FAIL",
                    "reason": str(exc),
                }], stopped=False
            )
            self._conveyor_start_state = None
            self._conveyor_candidates = None
            return False

        # Merge adjacent points assigned to the same X and original stroke.
        segments = []
        begin = 0
        for index in range(1, len(targets) + 1):
            if (
                index == len(targets)
                or assignment[index] != assignment[begin]
                or targets[index].group_id != targets[begin].group_id
            ):
                segments.append((assignment[begin], begin, index - 1))
                begin = index

        original_paths = (
            self.args.report_csv,
            self.args.trajectory_csv,
            self.args.reachability_csv,
            self.args.resume,
        )
        final_rows = {}
        final_trajectory_rows = []
        segment_results = []
        last_verified_x = float("-inf")
        try:
            pending_segments = list(segments)
            segment_number = 0
            while pending_segments:
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    break
                assigned_x, first, last = pending_segments.pop(0)
                segment_number += 1
                candidates = sorted(
                    (
                        x for x, indices in coverage_sets.items()
                        if x >= start_x - 1e-9
                        and x >= last_verified_x - 1e-9
                        and all(index in indices for index in range(first, last + 1))
                    ),
                    key=lambda x: (abs(x - start_x), x)
                )
                verified = False
                for candidate_x in candidates:
                    self._set_conveyor_collision_x(candidate_x - start_x)
                    scan_cfg = next(
                        item for item in coarse_positions + fine_positions
                        if math.isclose(float(item["x_world_m"]), candidate_x, abs_tol=1e-8)
                    )
                    delta = [float(value) for value in scan_cfg["delta_robot_m"]]
                    segment_targets = [
                        Target(
                            target.row_index, target.t,
                            target.x + delta[0], target.y + delta[1], target.z + delta[2],
                            target.qx, target.qy, target.qz, target.qw, target.group_id
                        )
                        for target in targets[first:last + 1]
                    ]
                    with tempfile.TemporaryDirectory(prefix="openarmx_conveyor_segment_") as temp:
                        self.args.report_csv = os.path.join(temp, "report.csv")
                        self.args.trajectory_csv = os.path.join(temp, "trajectory.csv")
                        self.args.reachability_csv = os.path.join(temp, "reachability.csv")
                        self.args.resume = False
                        ok = self.run(segment_targets)
                        rows = list(self.report_rows)
                        if ok and len(rows) == len(segment_targets) and all(
                            row["result"] == "PASS" for row in rows
                        ):
                            for row in rows:
                                row["conveyor_x_world_m"] = candidate_x
                                row["conveyor_segment"] = segment_number
                                final_rows[int(row["row_index"])] = row
                            final_trajectory_rows.extend(self.trajectory_rows)
                            last_verified_x = candidate_x
                            self._conveyor_last_accepted_waypoint = last + 1
                            if self.trajectory_rows:
                                final_joint_row = self.trajectory_rows[-1]
                                self._conveyor_start_state = set_left_positions(
                                    initial_state,
                                    [float(final_joint_row[joint]) for joint in LEFT_JOINTS]
                                )
                            segment_results.append({
                                "segment": segment_number,
                                "start_index": first,
                                "end_index": last,
                                "x_world_m": candidate_x,
                                "result": "PASS",
                            })
                            verified = True
                            break
                if not verified:
                    # Split failed runs and retry each contiguous half at any
                    # scanned X that can cover the complete sub-run.
                    if last > first:
                        midpoint = (first + last) // 2
                        pending_segments[0:0] = [
                            (assigned_x, first, midpoint),
                            (assigned_x, midpoint + 1, last),
                        ]
                    else:
                        final_rows[first + 1] = {
                            "row_index": first + 1,
                            "t": targets[first].t,
                            "group_id": targets[first].group_id,
                            "result": "FAIL",
                            "path_status": "CONTINUOUS_PATH_VALIDATION_FAILED",
                            "conveyor_x_world_m": assigned_x,
                            "conveyor_segment": segment_number,
                        }
                        segment_results.append({
                            "segment": segment_number,
                            "start_index": first,
                            "end_index": last,
                            "x_world_m": assigned_x,
                            "result": "FAIL",
                        })
        finally:
            (
                self.args.report_csv,
                self.args.trajectory_csv,
                self.args.reachability_csv,
                self.args.resume,
            ) = original_paths

        stopped = bool(self.args.stop_file and os.path.exists(self.args.stop_file))
        ordered_rows = [
            final_rows.get(index + 1, {
                "row_index": index + 1,
                "t": targets[index].t,
                "group_id": targets[index].group_id,
                "result": "NOT_ANALYZED" if stopped else "FAIL",
                "path_status": (
                    "STOPPED_BEFORE_SEGMENT_VALIDATION"
                    if stopped else "NOT_COVERED_BY_VERIFIED_SEGMENT"
                ),
                "conveyor_x_world_m": "",
                "conveyor_segment": "",
            })
            for index in range(len(targets))
        ]
        self.report_rows = ordered_rows
        self.trajectory_rows = final_trajectory_rows
        self.processed_indices = {
            int(row["row_index"]) for row in ordered_rows
            if row.get("result") in ("PASS", "FAIL")
        }
        self.reachability_rows = []
        self.save_checkpoint()
        self._write_conveyor_result(
            targets, coverage, assignment, segment_results, stopped=stopped
        )
        self._conveyor_start_state = None
        self._conveyor_last_accepted_waypoint = None
        self._conveyor_candidates = None
        return all(row.get("result") == "PASS" for row in ordered_rows)

    def _write_conveyor_result(self, targets, coverage, assignment, segments, stopped):
        result = {
            "input_count": len(targets),
            "processed_count": sum(len(rows) for rows in coverage.values()),
            "coverage_complete": bool(
                len(assignment) == len(targets)
                and len(getattr(self, "report_rows", [])) == len(targets)
                and all(row.get("result") == "PASS" for row in getattr(self, "report_rows", []))
            ),
            "stopped": bool(stopped),
            "coverage": {
                str(x): sorted(int(index) for index in rows)
                for x, rows in coverage.items()
            },
            "assignment": assignment,
            "segments": segments,
            "report": getattr(self, "report_rows", []),
        }
        path = os.path.abspath(self.args.conveyor_result_json)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        return result

    def run(self, targets):

        # Conveyor mode carries the last verified segment endpoint forward so
        # every subsequent segment is planned from the preceding segment state.
        conveyor_start_state = getattr(self, "_conveyor_start_state", None)
        initial_state = (
            copy.deepcopy(conveyor_start_state)
            if conveyor_start_state is not None
            else self.current_state()
        )

        # Keep first-seen group order and CSV row order.
        groups = {}
        group_order = []

        for target in targets:

            if target.group_id not in groups:
                groups[target.group_id] = []
                group_order.append(target.group_id)

            groups[target.group_id].append(target)

        # -------------------------------------------------
        # Initialize or restore checkpoint
        # -------------------------------------------------

        if self.args.resume:

            (
                report_rows,
                trajectory_rows,
                processed_indices,
                current,
                schedule_time,
                last_accepted_waypoint,
                selected_points
            ) = self.load_checkpoint(
                targets,
                initial_state
            )

        else:

            self.get_logger().info(
                "Resume disabled: starting from the beginning."
            )

            report_rows = []
            trajectory_rows = []
            processed_indices = set()

            current = initial_state
            schedule_time = 0.0
            last_accepted_waypoint = getattr(
                self, "_conveyor_last_accepted_waypoint", None
            )
            selected_points = []

        # Keep these lists as instance attributes so that
        # main() can save them during shutdown.
        self.report_rows = report_rows
        self.trajectory_rows = trajectory_rows
        self.processed_indices = processed_indices

        # Final reachability CSV rows
        self.reachability_rows = []

        # Restore reachability results when resuming
        if self.args.resume:
            self.reachability_rows = self.load_reachability_csv()
            
        self.completed_since_checkpoint = 0
        last_accepted_group_id = next(
            (
                str(row.get("group_id"))
                for row in reversed(report_rows)
                if row.get("result") == "PASS"
            ),
            getattr(self, "_conveyor_last_accepted_group_id", None),
        )

        # Save immediately:
        # - clears old outputs in fresh mode
        # - normalizes restored checkpoint in resume mode
        self.save_checkpoint()

        # Reachability is a geometric/path-validity decision.
        # Source timestamps and time diagnostics are informational only;
        # they must never turn a reachable waypoint into a failed analysis.
        all_ok = all(
            row["result"] == "PASS"
            for row in report_rows
        )

        # Stable waypoint index: use original CSV row index.
        # This is important when resuming after skipped targets.
        global_waypoint = 0
        stop_requested = bool(
            self.args.stop_file and os.path.exists(self.args.stop_file)
        )
        if stop_requested:
            self.get_logger().warning(
                "Stop requested before the first waypoint; saving the initial checkpoint."
            )

        for group_id in group_order:
            if stop_requested:
                break

            self.get_logger().info(
                f"Starting group {group_id} "
                "from the last accepted left-arm state."
            )

            for target in groups[group_id]:

                if stop_requested:
                    break

                # Skip targets already recorded in the checkpoint.
                if target.row_index in processed_indices:

                    self.get_logger().info(
                        f"Skipping completed target: "
                        f"row_index={target.row_index}, "
                        f"group={group_id}, "
                        f"t={target.t}"
                    )

                    continue

                # Stable index across fresh and resumed runs.
                global_waypoint = target.row_index

                accepted = False
                # Original target reachability status
                original_reachable = False

                chosen = None
                chosen_traj = None
                chosen_state = None
                chosen_meta = None

                # Reset status for every target.
                last_status = "NO_VALID_CANDIDATE"

                # Record which accepted waypoint is the
                # starting state for this target.
                connection_from = (
                    last_accepted_waypoint
                )
                conveyor_joint_limit_active = (
                    bool(getattr(self.args, "conveyor_scan_file", ""))
                    and (
                        last_accepted_group_id is None
                        or str(last_accepted_group_id) == str(group_id)
                    )
                )
                current_joint_positions = (
                    left_positions(current)
                    if conveyor_joint_limit_active
                    else None
                )

                # =============================================
                # 후보점 생성: 1단계와 2단계로 분리
                # =============================================

                stage1, stage2 = candidate_poses(
                    target,
                    self.args.radius,
                    self.args.orientation_limit_deg,
                    self.args.position_step,
                    self.args.max_candidates,
                    self.args.orientation_step_deg,
                    stage2_orientation_step_deg=(
                        30.0
                        if getattr(self.args, "conveyor_scan_file", "")
                        else None
                    )
                )

                # =============================================
                # 1단계: 위치 고정 + TCP local Z축 회전
                # 2단계: 기존 위치 이동 + TCP local Z축 회전
                # =============================================

                search_stages = [
                    ("STAGE1_TCP_Z_ROTATION", stage1),
                ]
                if not getattr(self.args, "stage1_only", False):
                    search_stages.append(
                        ("STAGE2_POSITION_AND_ROTATION", stage2)
                    )

                candidate_index = 0

                for stage_name, candidates in search_stages:

                    # 1단계 성공 시 2단계 실행하지 않음
                    if accepted:
                        break

                    self.get_logger().info(
                        f"group={group_id}, "
                        f"waypoint={global_waypoint}: "
                        f"Starting {stage_name}, "
                        f"candidates={len(candidates)}"
                    )

                    for (
                        x, y, z, q, label
                    ) in candidates:

                        # Leave the in-flight waypoint unclassified when a stop
                        # arrives; the last fully completed waypoint is the checkpoint.
                        if self.args.stop_file and os.path.exists(self.args.stop_file):
                            stop_requested = True
                            break

                        candidate_index += 1

                        # -------------------------------------
                        # 1. IK 계산
                        # -------------------------------------

                        solution, ik_status = self.solve_ik(
                            current,
                            target,
                            (x, y, z),
                            q
                        )

                        if solution is None:

                            last_status = ik_status
                            continue

                        # -------------------------------------
                        # 2. IK 결과를 현재 상태에 반영
                        # -------------------------------------

                        goal_state = copy.deepcopy(
                            current
                        )

                        solmap = state_joint_map(
                            solution
                        )

                        try:

                            goal_state = set_left_positions(
                                goal_state,
                                [
                                    solmap[n]
                                    for n in LEFT_JOINTS
                                ]
                            )

                        except KeyError:

                            last_status = (
                                "IK_SOLUTION_MISSING_JOINT"
                            )

                            continue

                        # Enforce the conveyor painting-path joint-step limit
                        # before spending time on collision and motion-planning services.
                        if current_joint_positions is not None:
                            goal_joint_positions = left_positions(goal_state)
                            joint_delta_deg = math.degrees(max(
                                abs(a - b)
                                for a, b in zip(
                                    current_joint_positions,
                                    goal_joint_positions,
                                )
                            ))
                            if (
                                joint_delta_deg
                                > float(self.args.max_waypoint_joint_delta_deg) + 1e-9
                            ):
                                last_status = (
                                    "JOINT_STEP_LIMIT_EXCEEDED:"
                                    f"{joint_delta_deg:.2f}deg>"
                                    f"{float(self.args.max_waypoint_joint_delta_deg):.2f}deg"
                                )
                                continue

                        # -------------------------------------
                        # 3. 목표 관절 상태 충돌검사
                        # -------------------------------------

                        valid_goal, _ = self.state_valid(
                            goal_state
                        )

                        if not valid_goal:

                            last_status = (
                                "GOAL_STATE_IN_COLLISION"
                            )

                            continue

                        # -------------------------------------
                        # 4. 현재 상태에서 목표 상태까지 계획
                        # -------------------------------------

                        trajectory, plan_status = (
                            self.plan_segment(
                                current,
                                goal_state
                            )
                        )

                        if trajectory is None:

                            last_status = plan_status
                            continue

                        # -------------------------------------
                        # 5. 계획된 경로의 중간 상태 충돌검사
                        # -------------------------------------

                        path_ok, checked, path_status = (
                            self.validate_trajectory(
                                current,
                                trajectory
                            )
                        )

                        if not path_ok:

                            last_status = path_status
                            continue

                        # -------------------------------------
                        # 6. 모든 검사 성공
                        # -------------------------------------

                        accepted = True

                        # Check whether the accepted pose is the original pose.
                        original_reachable = (
                            candidate_index == 1
                        )

                        chosen = (
                            x, y, z, q
                        )

                        chosen_traj = trajectory
                        chosen_state = goal_state

                        chosen_meta = (
                            label,
                            candidate_index,
                            checked,
                            path_status
                        )

                        self.get_logger().info(
                            f"{stage_name} SUCCESS: "
                            f"group={group_id}, "
                            f"waypoint={global_waypoint}, "
                            f"candidate={label}"
                        )

                        break

                    # 각 단계의 후보 탐색 종료
                    if stop_requested:
                        break

                # 두 단계의 후보 탐색 종료
                if stop_requested:
                    self.get_logger().warning(
                        f"Stop requested during waypoint {global_waypoint}; "
                        "leaving this waypoint unclassified."
                    )
                    break

                # -------------------------------------------------
                # Successful target
                # -------------------------------------------------
                if accepted:

                    x, y, z, q = chosen

                    selected_points.append(
                        (x, y, z)
                    )

                    (
                        label,
                        cidx,
                        checked,
                        path_status
                    ) = chosen_meta

                    requested_end_time = float(target.t)

                    (
                        timed_rows,
                        actual_end_time,
                        time_status,
                        minimum_duration
                    ) = self.time_parameterize_segment(
                        current,
                        chosen_traj,
                        schedule_time,
                        requested_end_time,
                        group_id,
                        global_waypoint,
                        target.t
                    )

                    trajectory_rows.extend(timed_rows)

                    schedule_time = actual_end_time

                    self.get_logger().info(
                        f"Time parameterization: "
                        f"group={group_id}, "
                        f"waypoint={global_waypoint}, "
                        f"requested_t={requested_end_time:.6f}, "
                        f"actual_t={actual_end_time:.6f}, "
                        f"minimum_duration={minimum_duration:.6f}, "
                        f"status={time_status}"
                    )

                    report_rows.append({

                        "row_index": target.row_index,
                        "t": target.t,
                        "group_id": group_id,

                        "connection_from_waypoint": (
                            connection_from
                            if connection_from is not None
                            else "INITIAL_STATE"
                        ),

                        "original_x": target.x,
                        "original_y": target.y,
                        "original_z": target.z,

                        "selected_x": x,
                        "selected_y": y,
                        "selected_z": z,

                        "selected_qx": q[0],
                        "selected_qy": q[1],
                        "selected_qz": q[2],
                        "selected_qw": q[3],

                        "candidate": label,
                        "candidate_index": cidx,

                        "ik_status": "PASS",
                        "path_status": path_status,

                        "validated_states": checked,

                        "result": "PASS",
                        
                        "requested_arrival_time": requested_end_time,
                        "actual_arrival_time": actual_end_time,
                        "time_status": time_status
                    })

                        
                    # Update current state from the actual final point
                    # of the accepted planned trajectory.
                    jt = chosen_traj.joint_trajectory

                    if not jt.points:
                        raise RuntimeError(
                            "Accepted trajectory has no joint trajectory points."
                        )

                    joint_names = list(jt.joint_names)
                    final_point = jt.points[-1]

                    final_positions = [
                        float(final_point.positions[joint_names.index(joint)])
                        for joint in LEFT_JOINTS
                    ]

                    current = set_left_positions(current, final_positions)


                    last_accepted_waypoint = (
                        global_waypoint
                    )
                    last_accepted_group_id = str(group_id)
                    self._conveyor_last_accepted_group_id = str(group_id)

                    self.get_logger().info(
                        f"group={group_id} "
                        f"t={target.t}: PASS ({label}); "
                        f"path states checked={checked}; "
                        f"connected from waypoint={connection_from}"
                    )

                # -------------------------------------------------
                # Failed target
                # -------------------------------------------------
                else:

                    all_ok = False

                    report_rows.append({

                        "row_index": target.row_index,
                        "t": target.t,
                        "group_id": group_id,

                        "connection_from_waypoint": (
                            connection_from
                            if connection_from is not None
                            else "INITIAL_STATE"
                        ),

                        "original_x": target.x,
                        "original_y": target.y,
                        "original_z": target.z,

                        "selected_x": "",
                        "selected_y": "",
                        "selected_z": "",

                        "selected_qx": "",
                        "selected_qy": "",
                        "selected_qz": "",
                        "selected_qw": "",

                        "candidate": "",
                        "candidate_index": "",

                        "ik_status": "FAIL_OR_NO_VALID_IK",
                        "path_status": last_status,

                        "validated_states": 0,

                        "result": "FAIL",

                        "requested_arrival_time": target.t,
                        "actual_arrival_time": "",
                        "time_status": "NOT_PLANNED"
                    })

                    self.get_logger().error(
                        f"group={group_id} "
                        f"t={target.t}: FAILED; "
                        f"{last_status}. "
                        "Skipping this target and continuing "
                        "from the last accepted state."
                    )

                    # IMPORTANT:
                    # Do NOT update current.
                    # Do NOT break.
                    # The next target will be attempted
                    # from the last successful state.

                # -----------------------------------------
                # Save final reachability result
                # -----------------------------------------

                if accepted:

                    if original_reachable:
                        candidate_id = 1
                    else:
                        candidate_id = 2

                    result_xyz = (x, y, z)
                    result_q = q

                else:

                    candidate_id = 3

                    # No valid candidate found:
                    # retain original input pose.
                    result_xyz = (
                        target.x,
                        target.y,
                        target.z
                    )

                    result_q = (
                        target.qx,
                        target.qy,
                        target.qz,
                        target.qw
                    )

                self.reachability_rows.append({

                    "t": target.t,

                    "x": result_xyz[0],
                    "y": result_xyz[1],
                    "z": result_xyz[2],

                    "qx": result_q[0],
                    "qy": result_q[1],
                    "qz": result_q[2],
                    "qw": result_q[3],

                    "group_id": target.group_id,

                    "candidate_id": candidate_id
                })
                # -----------------------------------------
                # Mark this target as completed.
                # -----------------------------------------

                processed_indices.add(target.row_index)

                self.completed_since_checkpoint += 1

                if (
                    self.completed_since_checkpoint
                    >= self.args.checkpoint_every
                ):

                    self.get_logger().info(
                        f"Periodic checkpoint: "
                        f"newly_processed="
                        f"{self.completed_since_checkpoint}"
                    )

                    self.save_checkpoint()

                    self.completed_since_checkpoint = 0

                # Stop only after the current waypoint has been fully
                # classified and committed to all checkpoint CSV files.
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    stop_requested = True
                    self.get_logger().warning(
                        f"Stop requested: preserving completed waypoint "
                        f"{target.row_index} and leaving all later points unprocessed."
                    )
                    self.save_checkpoint()

                # End of current target loop.

            # End of current group loop.
            # Do NOT stop subsequent groups because of
            # an earlier failed target.
            #
            # current is carried into the next group.
            if stop_requested:
                break

        # -----------------------------------------------------
        # Save outputs after ALL targets have been processed.
        # -----------------------------------------------------

        report_path = os.path.abspath(
            self.args.report_csv
        )

        traj_path = os.path.abspath(
            self.args.trajectory_csv
        )

        self.save_checkpoint()

        self.make_markers(
            selected_points
        )

        self.get_logger().info(
            f"Report CSV: {report_path}"
        )

        self.get_logger().info(
            f"Trajectory CSV: {traj_path}"
        )

        self.get_logger().info(
            f"Accepted waypoints: "
            f"{len(selected_points)}/{len(targets)}"
        )

        failed_count = sum(
            1
            for row in report_rows
            if row["result"] == "FAIL"
        )

        self.get_logger().info(
            f"Failed waypoints: {failed_count}"
        )

        if stop_requested:
            self.get_logger().warning(
                f"Analysis stopped at a safe checkpoint: "
                f"processed={len(processed_indices)}/{len(targets)}."
            )
        else:
            self.get_logger().info(
                "All input targets have been processed."
            )

        self.get_logger().info(
            "No trajectory was executed."
        )

        return all_ok and not stop_requested

    @staticmethod
    def write_csv(path, rows, fieldnames):
        """
        Write CSV atomically:
        1. Write to a temporary file.
        2. Flush and fsync.
        3. Replace the destination file.
        """

        path = os.path.abspath(path)
        directory = os.path.dirname(path)

        os.makedirs(directory, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=directory,
                prefix=".checkpoint_",
                suffix=".tmp",
                delete=False
            ) as f:

                temp_path = f.name

                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames,
                    extrasaction="ignore"
                )

                writer.writeheader()
                writer.writerows(rows)

                f.flush()
                os.fsync(f.fileno())

            os.replace(temp_path, path)

        except Exception:

            if (
                temp_path is not None
                and os.path.exists(temp_path)
            ):
                os.remove(temp_path)

            raise

    def save_checkpoint(self):
        """
        Save trajectory first, then report.

        A report PASS entry is therefore not intentionally
        committed before its trajectory data.
        """

        if not hasattr(self, "report_rows"):
            return

        report_path = os.path.abspath(
            self.args.report_csv
        )

        trajectory_path = os.path.abspath(
            self.args.trajectory_csv
        )

        # IMPORTANT: trajectory first
        self.write_csv(
            trajectory_path,
            self.trajectory_rows,
            TRAJECTORY_FIELDS
        )

        # Report second
        self.write_csv(
            report_path,
            self.report_rows,
            REPORT_FIELDS
        )

        self.get_logger().info(
            f"Checkpoint saved: "
            f"processed={len(self.processed_indices)}, "
            f"accepted={sum(1 for r in self.report_rows if r['result'] == 'PASS')}, "
            f"report={report_path}, "
            f"trajectory={trajectory_path}"
        )

        # Save final reachability results
        self.save_reachability_csv()

    def load_reachability_csv(self):

        path = os.path.abspath(
            self.args.reachability_csv
        )

        if not os.path.exists(path):
            return []

        with open(
            path,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            reader = csv.DictReader(f)

            if reader.fieldnames is None:
                return []

            missing = (
                set(REACHABILITY_FIELDS)
                - set(reader.fieldnames)
            )

            if missing:
                raise RuntimeError(
                    "Reachability CSV has an incompatible schema: "
                    + ", ".join(sorted(missing))
                )

            rows = list(reader)

        return rows

    def load_checkpoint(self, targets, initial_state):
        """
        Load previously completed targets.

        The last accepted joint state is reconstructed from
        the trajectory CSV, not from the live robot state.
        """

        report_path = os.path.abspath(
            self.args.report_csv
        )

        trajectory_path = os.path.abspath(
            self.args.trajectory_csv
        )

        if not os.path.exists(report_path):
            self.get_logger().warning(
                "Resume requested, but report CSV does not exist. "
                "Starting from the beginning."
            )

            return (
                [],
                [],
                set(),
                initial_state,
                0.0,
                None,
                []
            )

        if not os.path.exists(trajectory_path):
            raise RuntimeError(
                "Resume requested, but trajectory CSV is missing. "
                "Cannot safely restore the previous joint state."
            )

        with open(
            report_path,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            reader = csv.DictReader(f)
            report_rows = list(reader)

        with open(
            trajectory_path,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            reader = csv.DictReader(f)
            trajectory_rows = list(reader)

        # Validate report schema.
        if report_rows:
            missing = set(REPORT_FIELDS) - set(report_rows[0].keys())

            if missing:
                raise RuntimeError(
                    "Checkpoint report has an incompatible schema: "
                    + ", ".join(sorted(missing))
                )

        # Validate trajectory schema.
        if trajectory_rows:
            missing = set(TRAJECTORY_FIELDS) - set(
                trajectory_rows[0].keys()
            )

            if missing:
                raise RuntimeError(
                    "Checkpoint trajectory has an incompatible schema: "
                    + ", ".join(sorted(missing))
                )

        target_by_index = {
            target.row_index: target
            for target in targets
        }

        processed_indices = set()

        # Verify that this checkpoint belongs to the same input CSV.
        for row in report_rows:

            row_index = int(row["row_index"])

            if row_index not in target_by_index:
                raise RuntimeError(
                    f"Checkpoint row_index={row_index} "
                    "does not exist in the current input CSV. "
                    "Use --resume false to start over."
                )

            target = target_by_index[row_index]

            same_target = (
                str(row["t"]) == str(target.t)
                and str(row["group_id"]) == str(target.group_id)
                and math.isclose(
                    float(row["original_x"]),
                    target.x,
                    rel_tol=1e-8,
                    abs_tol=1e-8
                )
                and math.isclose(
                    float(row["original_y"]),
                    target.y,
                    rel_tol=1e-8,
                    abs_tol=1e-8
                )
                and math.isclose(
                    float(row["original_z"]),
                    target.z,
                    rel_tol=1e-8,
                    abs_tol=1e-8
                )
            )

            if not same_target:
                raise RuntimeError(
                    f"Checkpoint does not match input CSV "
                    f"at row_index={row_index}. "
                    "Use --resume false to start over."
                )

            if row_index in processed_indices:
                raise RuntimeError(
                    f"Duplicate checkpoint row_index={row_index}"
                )

            processed_indices.add(row_index)

        # Find the last accepted waypoint.
        passed_rows = [
            row
            for row in report_rows
            if row["result"] == "PASS"
        ]

        if not passed_rows:

            self.get_logger().info(
                "Checkpoint contains no accepted waypoint. "
                "Starting from the current MoveIt robot state."
            )

            return (
                report_rows,
                [],
                processed_indices,
                initial_state,
                0.0,
                None,
                []
            )

        last_pass_row = max(
            passed_rows,
            key=lambda row: int(row["row_index"])
        )

        last_accepted_waypoint = int(
            last_pass_row["row_index"]
        )

        # This script uses row_index as the stable waypoint index.
        # Find the final trajectory point for that waypoint.
        last_segment_rows = [
            row
            for row in trajectory_rows
            if int(float(row["waypoint_index"]))
            == last_accepted_waypoint
        ]

        if not last_segment_rows:
            raise RuntimeError(
                "The report records a successful waypoint "
                f"{last_accepted_waypoint}, but its trajectory "
                "is missing. Cannot safely resume."
            )

        last_trajectory_row = last_segment_rows[-1]

        restored_positions = []

        for joint in LEFT_JOINTS:

            if joint not in last_trajectory_row:
                raise RuntimeError(
                    f"Trajectory CSV is missing joint {joint}"
                )

            restored_positions.append(
                float(last_trajectory_row[joint])
            )

        restored_state = set_left_positions(
            initial_state,
            restored_positions
        )

        schedule_time = float(
            last_trajectory_row["time_from_start"]
        )

        # Remove any uncommitted trajectory data beyond
        # the last successful waypoint.
        trajectory_rows = [
            row
            for row in trajectory_rows
            if int(float(row["waypoint_index"]))
            <= last_accepted_waypoint
        ]

        selected_points = [
            (
                float(row["selected_x"]),
                float(row["selected_y"]),
                float(row["selected_z"])
            )
            for row in passed_rows
        ]

        self.get_logger().info(
            f"Resume checkpoint loaded: "
            f"processed={len(processed_indices)}, "
            f"last_accepted_waypoint={last_accepted_waypoint}, "
            f"schedule_time={schedule_time:.6f}"
        )

        self.get_logger().info(
            "Restored left-arm joint positions: "
            + ", ".join(
                f"{name}={value:.6f}"
                for name, value in zip(
                    LEFT_JOINTS,
                    restored_positions
                )
            )
        )

        return (
            report_rows,
            trajectory_rows,
            processed_indices,
            restored_state,
            schedule_time,
            last_accepted_waypoint,
            selected_points
        )

    def time_parameterize_segment(
        self,
        start_state,
        trajectory,
        segment_start_time,
        requested_end_time,
        group_id,
        waypoint_index,
        source_t
    ):

        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)

        indices = [
            names.index(joint)
            for joint in LEFT_JOINTS
        ]

        previous = left_positions(start_state)

        path_positions = []

        for point in jt.points:

            positions = [
                float(point.positions[i])
                for i in indices
            ]

            path_positions.append(positions)

        if not path_positions:
            raise RuntimeError(
                "Cannot time-parameterize empty trajectory"
            )

        effective_limits = [
            self.joint_velocity_limits[joint]
            * self.args.velocity_scaling
            for joint in LEFT_JOINTS
        ]

        minimum_durations = []
        previous_positions = previous

        for positions in path_positions:

            required_dt = 0.0

            for i in range(7):

                delta = abs(
                    positions[i] - previous_positions[i]
                )

                required_dt = max(
                    required_dt,
                    delta / effective_limits[i]
                )

            minimum_durations.append(required_dt)

            previous_positions = positions

        minimum_total = sum(minimum_durations)

        requested_end_time = float(requested_end_time)
        segment_start_time = float(segment_start_time)

        available_time = (
            requested_end_time - segment_start_time
        )

        if available_time < -1e-9:
            time_status = "TIME_LIMIT_EXCEEDED"
            scale = 1.0

        elif minimum_total > available_time + 1e-9:
            time_status = "TIME_LIMIT_EXCEEDED"
            scale = 1.0

        else:
            time_status = "TIME_OK"

            if minimum_total > 1e-12:
                scale = available_time / minimum_total
            else:
                scale = 1.0

        # Each planner point receives its own timestamp.
        durations = [
            dt * scale
            for dt in minimum_durations
        ]

        # If the entire path has zero joint displacement,
        # assign any remaining interval to the final point.
        if minimum_total <= 1e-12:
            if durations:
                durations[-1] += max(0.0, available_time)

        current_time = segment_start_time
        previous_positions = previous

        rows = []

        for point_index, positions in enumerate(
            path_positions
        ):

            dt = durations[point_index]
            current_time += dt

            row = {
                "group_id": group_id,
                "source_t": source_t,
                "waypoint_index": waypoint_index,
                "segment_point": point_index,
                "time_from_start": current_time,
                "time_from_previous": dt,
            }

            for i, joint in enumerate(LEFT_JOINTS):

                delta = (
                    positions[i] - previous_positions[i]
                )

                velocity = (
                    delta / dt if dt > 1e-12 else 0.0
                )

                row[joint] = positions[i]

                row[
                    joint + "_velocity"
                ] = velocity

            rows.append(row)

            previous_positions = positions

        actual_end_time = current_time

        return (
            rows,
            actual_end_time,
            time_status,
            minimum_total
        )

    def save_reachability_csv(self):

        if not hasattr(self, "reachability_rows"):
            return

        path = os.path.abspath(
            self.args.reachability_csv
        )

        self.write_csv(
            path,
            self.reachability_rows,
            REACHABILITY_FIELDS
        )

        self.get_logger().info(
            f"Reachability CSV saved: {path}, "
            f"rows={len(self.reachability_rows)}"
        )

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Sequential left-arm TCP path builder"
        )
    )

    p.add_argument(
        "--input-csv",
        default="openarmx_user_tcp_waypoints.csv"
    )

    p.add_argument(
        "--frame",
        default="world"
    )

    p.add_argument(
        "--orientation-step-deg",
        type=float,
        default=15.0,
        help="Angular search step around TCP local Z axis"
    )
    p.add_argument(
        "--radius",
        type=float,
        default=0.05
    )

    p.add_argument(
        "--orientation-limit-deg",
        type=float,
        default=180.0
    )
    p.add_argument(
        "--position-step",
        type=float,
        default=0.005
    )

    p.add_argument(
        "--max-candidates",
        type=int,
        default=80
    )

    p.add_argument(
        "--ik-timeout",
        type=float,
        default=0.20
    )

    p.add_argument(
        "--service-timeout",
        type=float,
        default=20.0
    )

    p.add_argument(
        "--plan-timeout",
        type=float,
        default=60.0
    )

    p.add_argument(
        "--planning-time",
        type=float,
        default=2.0
    )

    p.add_argument(
        "--planning-attempts",
        type=int,
        default=3
    )

    p.add_argument(
        "--planner-id",
        default="RRTConnectkConfigDefault"
    )

    p.add_argument(
        "--goal-tolerance",
        type=float,
        default=0.005
    )

    p.add_argument(
        "--max-joint-step-deg",
        type=float,
        default=1.0
    )
    p.add_argument(
        "--max-waypoint-joint-delta-deg",
        type=float,
        default=30.0,
        help="Maximum per-joint change between consecutive accepted painting waypoints"
    )

    p.add_argument(
        "--velocity-scaling",
        type=float,
        default=1
    )

    p.add_argument(
        "--acceleration-scaling",
        type=float,
        default=0.10
    )

    p.add_argument(
        "--report-csv",
        default="openarmx_left_sequential_path_report.csv"
    )

    p.add_argument(
        "--trajectory-csv",
        default="openarmx_left_sequential_joint_trajectory.csv"
    )

    p.add_argument(
        "--resume",
        type=lambda x: x.lower() in ("true", "1", "yes", "y"),
        default=False,
        help="Resume from existing report and trajectory CSV files"
    )

    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Save progress after every N newly processed targets"
    )

    p.add_argument(
        "--reachability-csv",
        default="openarmx_left_reachability_results.csv",
        help="Final TCP reachability and candidate-point results CSV"
    )

    p.add_argument(
        "--stop-file",
        default="",
        help="Stop after the current waypoint and save a consistent checkpoint"
    )

    p.add_argument(
        "--stage1-only",
        action="store_true",
        help="Restrict candidate search to fixed-position TCP local-Z rotation"
    )
    p.add_argument("--conveyor-scan-file", default="")
    p.add_argument("--conveyor-result-json", default="")
    p.add_argument("--conveyor-progress-file", default="")
    p.add_argument("--conveyor-collision-config", default="")

    return p.parse_args()


def main():

    args = parse_args()

    if (
        args.radius < 0
        or args.position_step <= 0
        or args.max_candidates < 1
        or args.checkpoint_every < 1
        or args.max_waypoint_joint_delta_deg <= 0
    ):

        raise ValueError(
            "radius must be >= 0, "
            "position-step > 0, "
            "max-candidates >= 1, "
            "checkpoint-every >= 1, "
            "max-waypoint-joint-delta-deg > 0"
        )
    targets = load_targets(
        args.input_csv
    )

    if not targets:
        raise RuntimeError(
            "No TCP targets found in CSV"
        )

    rclpy.init()

    node = None
    ok = False

    try:

        node = SequentialPathBuilder(args)

        if args.conveyor_scan_file:
            if not args.conveyor_result_json:
                raise ValueError("--conveyor-result-json is required with conveyor scan mode")
            ok = node.run_conveyor(targets)
        else:
            ok = node.run(targets)

    finally:

        if node is not None:

            # Save all completed targets before shutdown.
            try:
                node.log_performance_summary()
            except Exception as e:
                print(
                    f"WARNING: Performance summary failed: {e}",
                    file=sys.stderr
                )

            try:
                node.save_checkpoint()

            except Exception as e:
                print(
                    f"WARNING: Checkpoint save failed: {e}",
                    file=sys.stderr
                )

            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    print(
        "\nOPENARMX LEFT SEQUENTIAL PATH SUMMARY"
    )

    print(
        f"Input targets: {len(targets)}"
    )

    print(
        "Groups in CSV order: "
        + ", ".join(
            dict.fromkeys(
                t.group_id for t in targets
            )
        )
    )

    print(
        f"Overall result: "
        f"{'PASS' if ok else 'INCOMPLETE / FAIL'}"
    )

    print(
        "No trajectory was executed."
    )

    return 0 if ok else 2


if __name__ == "__main__":

    try:
        sys.exit(main())

    except KeyboardInterrupt:

        print(
            "Interrupted by user",
            file=sys.stderr
        )

        sys.exit(130)
