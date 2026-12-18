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
import math
import os
import sys
import time

import tempfile
from dataclasses import dataclass

from trajectory_global_optimizer import (
    IKCandidate,
    NoContinuousPathError,
    optimize_candidate_layers,
    select_parent_seeds,
)

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped, Point
from moveit_msgs.msg import (
    PlanningSceneComponents,
    Constraints,
    JointConstraint,
)
from moveit_msgs.srv import (
    GetPlanningScene,
    GetPositionIK,
    GetStateValidity,
    GetMotionPlan,
    GetCartesianPath,
)
from visualization_msgs.msg import Marker, MarkerArray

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
    orientation_step_deg=15.0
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
    # 1단계 후보: 위치 고정, TCP Z축 방향 유지
    # -------------------------------------------------

    stage1 = []

    for phi in spin_angles:
        if abs(phi) < 1e-9:
            label = "original"
        else:
            label = (
                f"fixed_position_tcp_z_rotation_"
                f"{math.degrees(phi):.1f}"
            )

        stage1.append(
            make_pose(original_xyz, phi, label)
        )

    # -------------------------------------------------
    # 2단계 후보: 기존 XYZ 위치 탐색 + 자세 회전
    # -------------------------------------------------

    stage2 = []

    steps = max(
        1,
        int(math.floor(radius / position_step))
    )

    # Only the nearest offsets needed to fill the bounded candidate budget
    # can contribute to Stage 2. Avoid sorting and storing the full 3D grid
    # for every waypoint (the default grid contains thousands of offsets).
    offset_limit = max(
        1,
        int(math.ceil(max(0, int(max_candidates)) / len(spin_angles)))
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

        for phi in spin_angles:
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
            for name in ("ik_service", "planning_service", "cartesian_service", "collision_service", "other_service")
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

        self.compute_cartesian_path = None
        if self.args.global_optimizer:
            self.compute_cartesian_path = self.create_client(
                GetCartesianPath,
                "/compute_cartesian_path"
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

        required_services = [
            ("/get_planning_scene", self.get_scene),
            ("/compute_ik", self.compute_ik),
            ("/check_state_validity", self.check_validity),
            ("/plan_kinematic_path", self.plan),
        ]
        if self.compute_cartesian_path is not None:
            required_services.append(
                ("/compute_cartesian_path", self.compute_cartesian_path)
            )

        for name, client in required_services:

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
        if self.args.global_optimizer:
            self.load_joint_acceleration_limits()
        else:
            self.joint_acceleration_limits = None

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
            "cartesian_service": "Cartesian path service",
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
        elif client is self.compute_cartesian_path:
            metric_name = "cartesian_service"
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

        ik_service_timeout = float(self.args.service_timeout)
        if self.args.global_optimizer:
            ik_service_timeout = min(
                ik_service_timeout,
                float(getattr(self.args, "global_ik_service_timeout", 1.0)),
            )
        try:
            response = self.call(
                self.compute_ik,
                req,
                timeout=ik_service_timeout
            )
        except TimeoutError:
            if not self.args.global_optimizer:
                raise
            return None, "IK_SERVICE_TIMEOUT"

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

    def plan_cartesian_segment(self, start_state, target_pose):
        """Plan the painting segment in Cartesian space, not with a free RRT path."""
        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.frame
        request.header.stamp = self.get_clock().now().to_msg()
        request.start_state = copy.deepcopy(start_state)
        request.group_name = GROUP_NAME
        request.link_name = TCP_LINK
        request.waypoints = [target_pose]
        request.max_step = float(self.args.global_cartesian_step)
        request.jump_threshold = 0.0
        request.max_velocity_scaling_factor = float(
            self.args.velocity_scaling
        )
        request.max_acceleration_scaling_factor = float(
            self.args.acceleration_scaling
        )
        request.avoid_collisions = True
        request.path_constraints = Constraints()

        response = self.call(
            self.compute_cartesian_path,
            request,
            timeout=self.args.plan_timeout
        )
        fraction = float(response.fraction)
        if fraction < 0.999999:
            return None, f"CARTESIAN_FRACTION_{fraction:.6f}"
        trajectory = response.solution
        if not trajectory.joint_trajectory.points:
            return None, "CARTESIAN_EMPTY_TRAJECTORY"
        if response.error_code.val != 1:
            return None, f"CARTESIAN_ERROR_{response.error_code.val}"
        return trajectory, "CARTESIAN_OK"

    def validate_trajectory(
        self,
        start_state,
        trajectory,
        enforce_joint_step=False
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
                if (
                    enforce_joint_step
                    and max_delta > math.radians(
                        self.args.max_waypoint_joint_delta_deg
                    ) + 1e-9
                ):
                    return (
                        False,
                        states_checked,
                        "JOINT_STEP_LIMIT_EXCEEDED"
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

    def load_joint_acceleration_limits(self):
        param_names = [
            "robot_description_planning.joint_limits."
            + joint + ".max_acceleration"
            for joint in LEFT_JOINTS
        ]
        req = GetParameters.Request()
        req.names = param_names
        try:
            response = self.call(
                self.move_group_param_client,
                req,
                timeout=10.0
            )
            if len(response.values) != len(LEFT_JOINTS):
                self.joint_acceleration_limits = None
                self.get_logger().warning(
                    "MoveIt returned an incomplete acceleration-limit parameter set."
                )
                return
            limits = {}
            for joint, value in zip(LEFT_JOINTS, response.values):
                if value.type == ParameterType.PARAMETER_INTEGER:
                    limit = float(value.integer_value)
                elif value.type == ParameterType.PARAMETER_DOUBLE:
                    limit = float(value.double_value)
                else:
                    limits = {}
                    break
                if not math.isfinite(limit) or limit <= 0.0:
                    limits = {}
                    break
                limits[joint] = limit
            self.joint_acceleration_limits = limits or None
            if self.joint_acceleration_limits:
                self.get_logger().info(
                    "Loaded acceleration limits for all seven left-arm joints."
                )
            else:
                self.get_logger().warning(
                    "MoveIt acceleration limits are incomplete; "
                    "global DP will optimize acceleration but will not apply "
                    "an unverified hard acceleration bound."
                )
        except Exception as exc:
            self.joint_acceleration_limits = None
            self.get_logger().warning(
                f"Could not load MoveIt acceleration limits: {exc}"
            )

    def global_initial_seed_states(self, robot_state):
        """Create deterministic multi-start IK seeds around the current arm posture."""
        seeds = [copy.deepcopy(robot_state)]
        base_positions = left_positions(robot_state)
        # Joint 4 is the first redundancy seed; the unmodified state is
        # always retained as the primary seed.
        for offset in (0.25, -0.25):
            values = list(base_positions)
            values[3] += offset
            try:
                candidate_state = set_left_positions(robot_state, values)
            except Exception:
                continue
            if all(
                max(abs(a - b) for a, b in zip(
                    left_positions(candidate_state), left_positions(existing)
                )) > 0.05
                for existing in seeds
            ):
                seeds.append(candidate_state)
            if len(seeds) >= max(2, int(self.args.global_max_seeds)):
                break
        return seeds

    def global_candidate_poses(self, target, expanded=False):
        base_q = (target.qx, target.qy, target.qz, target.qw)
        base_xyz = (target.x, target.y, target.z)
        poses = [(base_xyz, base_q, "original", 0.0, 0.0)]

        # Search only the robot-base vertical axis, within the established
        # 10 mm TCP correction bound. The first pass is deliberately compact.
        vertical_offsets = [0.005, -0.005]
        spin_angles = [15.0, -15.0, 30.0, -30.0]
        if expanded:
            vertical_offsets.extend([0.010, -0.010])
            spin_angles.extend([
                45.0, -45.0, 60.0, -60.0, 75.0, -75.0,
                90.0, -90.0, 105.0, -105.0, 120.0, -120.0,
                135.0, -135.0, 150.0, -150.0, 180.0, -180.0,
            ])

        for offset in vertical_offsets:
            xyz = (base_xyz[0], base_xyz[1], base_xyz[2] + offset)
            poses.append((
                xyz, base_q, f"base_z_{offset:+.3f}m",
                abs(offset), 0.0
            ))

        for angle_deg in spin_angles:
            angle = math.radians(angle_deg)
            delta_q = (
                0.0, 0.0,
                math.sin(angle / 2.0),
                math.cos(angle / 2.0)
            )
            quat = normalize_quaternion(*quaternion_multiply(base_q, delta_q))
            poses.append((
                base_xyz, quat,
                f"tcp_local_z_{angle_deg:+.0f}deg",
                0.0, abs(angle)
            ))

        if expanded:
            # Combined offsets and rotations are reserved for recovery passes.
            for offset in (0.005, -0.005, 0.010, -0.010):
                xyz = (base_xyz[0], base_xyz[1], base_xyz[2] + offset)
                for angle_deg in (45.0, -45.0, 90.0, -90.0):
                    angle = math.radians(angle_deg)
                    delta_q = (
                        0.0, 0.0,
                        math.sin(angle / 2.0),
                        math.cos(angle / 2.0)
                    )
                    quat = normalize_quaternion(
                        *quaternion_multiply(base_q, delta_q)
                    )
                    poses.append((
                        xyz, quat,
                        f"base_z_{offset:+.3f}m_tcp_local_z_{angle_deg:+.0f}deg",
                        abs(offset), abs(angle)
                    ))
        return poses

    @staticmethod
    def is_closed_loop_targets(targets, position_tolerance=0.001, orientation_tolerance_deg=2.0):
        if len(targets) < 3:
            return False
        first = targets[0]
        last = targets[-1]
        position_delta = math.sqrt(
            (first.x - last.x) ** 2
            + (first.y - last.y) ** 2
            + (first.z - last.z) ** 2
        )
        if position_delta > position_tolerance:
            return False
        dot = abs(
            first.qx * last.qx
            + first.qy * last.qy
            + first.qz * last.qz
            + first.qw * last.qw
        )
        dot = max(-1.0, min(1.0, dot))
        orientation_delta = 2.0 * math.acos(dot)
        return orientation_delta <= math.radians(orientation_tolerance_deg)

    def prepare_global_candidate_paths(self, groups, group_order, initial_state):
        """Collect multi-start IK candidates and optimize each complete stroke."""
        selected_by_group = {}
        group_start_state = copy.deepcopy(initial_state)
        max_nodes = int(self.args.global_max_ik_candidates)
        max_seeds = int(self.args.global_max_seeds)
        max_joint_step = math.radians(
            float(self.args.max_waypoint_joint_delta_deg)
        )
        # Acceleration limits are enforced after path selection using the
        # retimed trajectory, not the source CSV timestamps. Source timestamps
        # may request an infeasible speed and are allowed to stretch.

        for group_id in group_order:
            targets_in_group = groups[group_id]
            closed_loop = self.is_closed_loop_targets(targets_in_group)
            self.get_logger().info(
                f"GLOBAL_OPTIMIZER: collecting IK candidate layers "
                f"for group={group_id}, waypoints={len(targets_in_group)}"
            )
            layers = []
            previous_candidates = []
            for waypoint_offset, target in enumerate(targets_in_group):
                if self.args.stop_file and os.path.exists(self.args.stop_file):
                    selected_by_group[group_id] = None
                    self.get_logger().warning(
                        "GLOBAL_OPTIMIZER: stop requested during candidate collection."
                    )
                    return selected_by_group
                seed_states = self.global_initial_seed_states(
                    group_start_state
                )
                if previous_candidates:
                    seed_candidates = select_parent_seeds(
                        previous_candidates,
                        max_seeds=max_seeds
                    )
                    seed_states = [
                        candidate.payload["solution"]
                        for candidate in seed_candidates
                    ]

                candidates = []
                ik_attempts = 0
                ik_status_counts = {}
                max_attempts = max(12, max_nodes + 4)
                poses = self.global_candidate_poses(target, expanded=False)
                for seed_state in seed_states:
                    for xyz, quat, label, correction_m, angle_rad in poses:
                        if ik_attempts >= max_attempts:
                            break
                        if self.args.stop_file and os.path.exists(self.args.stop_file):
                            selected_by_group[group_id] = None
                            self.get_logger().warning(
                                "GLOBAL_OPTIMIZER: stop requested during IK candidate generation."
                            )
                            return selected_by_group
                        ik_attempts += 1
                        solution, status = self.solve_ik(
                            seed_state, target, xyz, quat
                        )
                        if solution is None:
                            ik_status_counts[status] = (
                                ik_status_counts.get(status, 0) + 1
                            )
                            continue
                        try:
                            positions = tuple(left_positions(solution))
                        except Exception:
                            continue

                        duplicate = any(
                            max(
                                abs(a - b)
                                for a, b in zip(
                                    positions,
                                    existing.joint_positions
                                )
                            ) < 0.04
                            and existing.payload["xyz"] == xyz
                            and all(
                                abs(a - b) < 1e-5
                                for a, b in zip(
                                    existing.payload["quat"], quat
                                )
                            )
                            for existing in candidates
                        )
                        if duplicate:
                            continue

                        valid, _ = self.state_valid(solution)
                        if not valid:
                            continue

                        payload = {
                            "solution": solution,
                            "xyz": xyz,
                            "quat": quat,
                            "label": label,
                            "ik_status": status,
                        }
                        candidates.append(IKCandidate(
                            waypoint_index=target.row_index,
                            joint_positions=positions,
                            payload=payload,
                            correction_m=correction_m,
                            orientation_change_rad=angle_rad,
                            label=label,
                        ))
                        if len(candidates) >= max_nodes:
                            break
                    if len(candidates) >= max_nodes or ik_attempts >= max_attempts:
                        break
                if not candidates:
                    expanded_attempts = 0
                    expanded_max_attempts = max(16, max_nodes * 2)
                    expanded_poses = self.global_candidate_poses(
                        target, expanded=True
                    )
                    for seed_state in seed_states:
                        for xyz, quat, label, correction_m, angle_rad in expanded_poses:
                            if expanded_attempts >= expanded_max_attempts:
                                break
                            if self.args.stop_file and os.path.exists(self.args.stop_file):
                                selected_by_group[group_id] = None
                                self.get_logger().warning(
                                    "GLOBAL_OPTIMIZER: stop requested during waypoint recovery search."
                                )
                                return selected_by_group
                            expanded_attempts += 1
                            solution, status = self.solve_ik(
                                seed_state, target, xyz, quat
                            )
                            if solution is None:
                                ik_status_counts[status] = (
                                    ik_status_counts.get(status, 0) + 1
                                )
                                continue
                            try:
                                positions = tuple(left_positions(solution))
                            except Exception:
                                continue
                            if any(
                                max(abs(a - b) for a, b in zip(
                                    positions, existing.joint_positions
                                )) < 0.04
                                and existing.payload["xyz"] == xyz
                                and all(
                                    abs(a - b) < 1e-5
                                    for a, b in zip(
                                        existing.payload["quat"], quat
                                    )
                                )
                                for existing in candidates
                            ):
                                continue
                            valid, _ = self.state_valid(solution)
                            if not valid:
                                continue
                            candidates.append(IKCandidate(
                                waypoint_index=target.row_index,
                                joint_positions=positions,
                                payload={
                                    "solution": solution,
                                    "xyz": xyz,
                                    "quat": quat,
                                    "label": label,
                                    "ik_status": status,
                                },
                                correction_m=correction_m,
                                orientation_change_rad=angle_rad,
                                label=label,
                            ))
                            if len(candidates) >= max_nodes:
                                break
                        if len(candidates) >= max_nodes or expanded_attempts >= expanded_max_attempts:
                            break

                if not candidates:
                    self.get_logger().error(
                        f"GLOBAL_OPTIMIZER: no valid IK candidates at "
                        f"group={group_id}, waypoint={target.row_index}; "
                        f"initial_attempts={ik_attempts}, "
                        f"recovery_attempts={expanded_attempts}, "
                        f"failures={ik_status_counts}. Stopping this group immediately."
                    )
                    layers.append([])
                    break

                layers.append(candidates)
                previous_candidates = candidates
                self.get_logger().info(
                    f"GLOBAL_OPTIMIZER: group={group_id}, "
                    f"waypoint={target.row_index}, "
                    f"IK candidates={len(candidates)}"
                )

            if any(not layer for layer in layers):
                selected_by_group[group_id] = None
                self.get_logger().error(
                    f"GLOBAL_OPTIMIZER: group={group_id} aborted at the first "
                    "waypoint without a valid IK candidate; later waypoints "
                    "were not queried."
                )
                continue

            waypoint_times = []
            for target in targets_in_group:
                try:
                    waypoint_times.append(float(target.t))
                except (TypeError, ValueError):
                    waypoint_times.append(
                        (waypoint_times[-1] + 0.01) if waypoint_times else 0.0
                    )

            try:
                paths = optimize_candidate_layers(
                    layers,
                    waypoint_times,
                    max_joint_step_rad=max_joint_step,
                    velocity_limits=None,
                    acceleration_limits=None,
                    minimum_dt=0.01,
                    max_results=(20 if closed_loop else 5),
                )
            except NoContinuousPathError as exc:
                self.get_logger().warning(
                    f"GLOBAL_OPTIMIZER: first candidate graph has no "
                    f"continuous path for group={group_id}: {exc}. "
                    "Retrying with expanded candidate generation."
                )
                # Rebuild the graph with a wider pose set and more parent seeds.
                expanded_layers = []
                previous_candidates = []
                for target in targets_in_group:
                    seed_states = self.global_initial_seed_states(
                        group_start_state
                    )
                    if previous_candidates:
                        seed_states = [
                            candidate.payload["solution"]
                            for candidate in select_parent_seeds(
                                previous_candidates,
                                max_seeds=max_seeds + 1,
                                minimum_joint_separation_rad=0.08,
                            )
                        ]
                    candidates = []
                    expanded_attempts = 0
                    expanded_max_attempts = max(24, max_nodes * 3)
                    expanded_poses = self.global_candidate_poses(
                        target, expanded=True
                    )
                    for seed_state in seed_states:
                        for xyz, quat, label, correction_m, angle_rad in expanded_poses:
                            if expanded_attempts >= expanded_max_attempts:
                                break
                            if self.args.stop_file and os.path.exists(self.args.stop_file):
                                selected_by_group[group_id] = None
                                self.get_logger().warning(
                                    "GLOBAL_OPTIMIZER: stop requested during expanded IK search."
                                )
                                return selected_by_group
                            expanded_attempts += 1
                            solution, status = self.solve_ik(
                                seed_state, target, xyz, quat
                            )
                            if solution is None:
                                continue
                            positions = tuple(left_positions(solution))
                            if any(
                                max(abs(a - b) for a, b in zip(
                                    positions, existing.joint_positions
                                )) < 0.04
                                and existing.payload["xyz"] == xyz
                                and all(
                                    abs(a - b) < 1e-5
                                    for a, b in zip(
                                        existing.payload["quat"], quat
                                    )
                                )
                                for existing in candidates
                            ):
                                continue
                            valid, _ = self.state_valid(solution)
                            if not valid:
                                continue
                            candidates.append(IKCandidate(
                                target.row_index,
                                positions,
                                payload={
                                    "solution": solution,
                                    "xyz": xyz,
                                    "quat": quat,
                                    "label": label,
                                    "ik_status": status,
                                },
                                correction_m=correction_m,
                                orientation_change_rad=angle_rad,
                                label=label,
                            ))
                            if len(candidates) >= max_nodes * 2:
                                break
                        if (
                            len(candidates) >= max_nodes * 2
                            or expanded_attempts >= expanded_max_attempts
                        ):
                            break
                    expanded_layers.append(candidates)
                    if not candidates:
                        self.get_logger().error(
                            f"GLOBAL_OPTIMIZER: expanded search found no IK "
                            f"candidate at group={group_id}, "
                            f"waypoint={target.row_index}; attempts="
                            f"{expanded_attempts}. Aborting expanded pass."
                        )
                        break
                    previous_candidates = candidates
                if any(not layer for layer in expanded_layers):
                    selected_by_group[group_id] = None
                    continue
                try:
                    paths = optimize_candidate_layers(
                        expanded_layers,
                        waypoint_times,
                        max_joint_step_rad=max_joint_step,
                        velocity_limits=None,
                        acceleration_limits=None,
                        minimum_dt=0.01,
                        max_results=(20 if closed_loop else 5),
                    )
                    layers = expanded_layers
                except NoContinuousPathError as expanded_exc:
                    self.get_logger().error(
                        f"GLOBAL_OPTIMIZER: no continuous path for group="
                        f"{group_id} after expanded search: {expanded_exc}"
                    )
                    selected_by_group[group_id] = None
                    continue

            accepted_group_path = None
            accepted_final_state = None
            accepted_path_cost = None
            path_failures = []
            # Validate complete candidate paths in cost order. A path is only
            # selected when every adjacent segment can be planned and collision
            # checked from the actual preceding trajectory endpoint.
            for path_index, path_result in enumerate(paths, start=1):
                trial_state = copy.deepcopy(group_start_state)
                trial_selection = {}
                path_valid = True
                for waypoint_offset, (target, candidate) in enumerate(zip(
                    targets_in_group, path_result.candidates
                )):
                    if self.args.stop_file and os.path.exists(self.args.stop_file):
                        selected_by_group[group_id] = None
                        self.get_logger().warning(
                            "GLOBAL_OPTIMIZER: stop requested during full-path validation."
                        )
                        return selected_by_group
                    goal_state = set_left_positions(
                        trial_state, candidate.joint_positions
                    )
                    valid_goal, _ = self.state_valid(goal_state)
                    if not valid_goal:
                        path_failures.append(
                            f"waypoint={target.row_index}:GOAL_COLLISION"
                        )
                        path_valid = False
                        break
                    if waypoint_offset == 0:
                        # The initial approach is a transit move, not a painting stroke.
                        trajectory, plan_status = self.plan_segment(
                            trial_state, goal_state
                        )
                    else:
                        target_pose = pose_for(
                            target,
                            candidate.payload["xyz"],
                            candidate.payload["quat"],
                            self.args.frame
                        ).pose
                        trajectory, plan_status = self.plan_cartesian_segment(
                            trial_state, target_pose
                        )
                    if trajectory is None:
                        path_failures.append(
                            f"waypoint={target.row_index}:{plan_status}"
                        )
                        path_valid = False
                        break
                    path_ok, checked, path_status = self.validate_trajectory(
                        trial_state,
                        trajectory,
                        enforce_joint_step=(waypoint_offset > 0),
                    )
                    if path_ok:
                        joint_names = list(
                            trajectory.joint_trajectory.joint_names
                        )
                        final_point = trajectory.joint_trajectory.points[-1]
                        actual_final = [
                            float(final_point.positions[joint_names.index(joint)])
                            for joint in LEFT_JOINTS
                        ]
                        previous_waypoint = left_positions(trial_state)
                        actual_delta = max(
                            abs(a - b)
                            for a, b in zip(previous_waypoint, actual_final)
                        )
                        if waypoint_offset > 0 and actual_delta > max_joint_step + 1e-9:
                            path_ok = False
                            path_status = (
                                f"WAYPOINT_JOINT_STEP_{math.degrees(actual_delta):.2f}_DEG"
                            )
                    if not path_ok:
                        path_failures.append(
                            f"waypoint={target.row_index}:{path_status}"
                        )
                        path_valid = False
                        break
                    payload = dict(candidate.payload)
                    payload["trajectory"] = trajectory
                    payload["validated_states"] = checked
                    payload["path_status"] = path_status
                    trial_selection[target.row_index] = payload

                    joint_names = list(
                        trajectory.joint_trajectory.joint_names
                    )
                    final_point = trajectory.joint_trajectory.points[-1]
                    final_positions = [
                        float(final_point.positions[joint_names.index(joint)])
                        for joint in LEFT_JOINTS
                    ]
                    trial_state = set_left_positions(
                        trial_state, final_positions
                    )
                if path_valid and closed_loop:
                    first_trajectory = trial_selection[
                        targets_in_group[0].row_index
                    ]["trajectory"]
                    first_names = list(
                        first_trajectory.joint_trajectory.joint_names
                    )
                    first_final = first_trajectory.joint_trajectory.points[-1]
                    first_positions = [
                        float(first_final.positions[first_names.index(joint)])
                        for joint in LEFT_JOINTS
                    ]
                    closure_delta = max(
                        abs(a - b)
                        for a, b in zip(
                            first_positions, left_positions(trial_state)
                        )
                    )
                    if closure_delta > max_joint_step + 1e-9:
                        path_valid = False
                        path_failures.append(
                            f"CLOSED_LOOP_JOINT_GAP_{math.degrees(closure_delta):.2f}_DEG"
                        )

                if path_valid:
                    accepted_group_path = trial_selection
                    accepted_final_state = trial_state
                    accepted_path_cost = path_result
                    self.get_logger().info(
                        f"GLOBAL_OPTIMIZER: complete path validated for "
                        f"group={group_id}, alternative={path_index}"
                    )
                    break

            if accepted_group_path is None:
                selected_by_group[group_id] = None
                self.get_logger().error(
                    f"GLOBAL_OPTIMIZER: no candidate path passed full "
                    f"MoveIt segment planning and collision validation for "
                    f"group={group_id}; failures={path_failures[:8]}"
                )
                continue

            selected_by_group[group_id] = accepted_group_path
            group_start_state = accepted_final_state
            self.get_logger().info(
                f"GLOBAL_OPTIMIZER: selected group={group_id}, "
                f"waypoints={len(accepted_group_path)}, "
                f"candidate_paths={len(paths)}, "
                f"total_cost={accepted_path_cost.total_cost:.6f}, "
                f"joint_motion_cost={accepted_path_cost.joint_motion_cost:.6f}, "
                f"acceleration_cost={accepted_path_cost.acceleration_cost:.6f}, "
                f"correction_cost={accepted_path_cost.correction_cost:.6f}"
            )
        return selected_by_group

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

    def run(self, targets):

        # Start from the current left-arm robot state.
        # Get the current MoveIt state.
        initial_state = self.current_state()

        # Keep first-seen group order and CSV row order.
        groups = {}
        group_order = []

        for target in targets:

            if target.group_id not in groups:
                groups[target.group_id] = []
                group_order.append(target.group_id)

            groups[target.group_id].append(target)

        global_candidates_by_group = None
        global_failed_groups = set()
        if self.args.global_optimizer and not self.args.resume:
            global_candidates_by_group = self.prepare_global_candidate_paths(
                groups, group_order, initial_state
            )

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
            last_accepted_waypoint = None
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

                                # =============================================
                # 후보점 생성: 1단계와 2단계로 분리
                # =============================================

                global_candidate = None
                if global_candidates_by_group is not None:
                    group_path = (
                        None if group_id in global_failed_groups
                        else global_candidates_by_group.get(group_id)
                    )
                    if group_path is not None:
                        global_candidate = group_path.get(target.row_index)
                    if global_candidate is not None:
                        x, y, z = global_candidate["xyz"]
                        q = global_candidate["quat"]
                        stage1 = [(
                            x, y, z, q, global_candidate["label"]
                        )]
                        stage2 = []
                    else:
                        stage1, stage2 = [], []
                else:
                    stage1, stage2 = candidate_poses(
                        target,
                        self.args.radius,
                        self.args.orientation_limit_deg,
                        self.args.position_step,
                        self.args.max_candidates,
                        self.args.orientation_step_deg
                    )

                # =============================================
                # 1단계: 위치 고정 + TCP local Z축 회전
                # 2단계: 기존 위치 이동 + TCP local Z축 회전
                # =============================================

                search_stages = [
                    ("STAGE1_TCP_Z_ROTATION", stage1),
                    ("STAGE2_POSITION_AND_ROTATION", stage2)
                ]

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

                        if global_candidate is not None:
                            solution = global_candidate["solution"]
                            ik_status = "GLOBAL_IK_CANDIDATE"
                        else:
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

                        # -------------------------------------
                        # 3. 목표 관절 상태 충돌검사
                        # -------------------------------------

                        if global_candidate is not None:
                            valid_goal = True
                        else:
                            valid_goal, _ = self.state_valid(goal_state)

                        if not valid_goal:
                            last_status = "GOAL_STATE_IN_COLLISION"
                            continue

                        # -------------------------------------
                        # 4. Use the globally selected and prevalidated
                        #    segment, or plan the legacy sequential segment.
                        # -------------------------------------

                        if global_candidate is not None:
                            trajectory = global_candidate["trajectory"]
                            plan_status = "GLOBAL_PLAN_OK"
                        else:
                            trajectory, plan_status = self.plan_segment(
                                current, goal_state
                            )

                        if trajectory is None:
                            last_status = plan_status
                            continue

                        # -------------------------------------
                        # 5. Reuse global validation or validate the
                        #    legacy segment here.
                        # -------------------------------------

                        if global_candidate is not None:
                            path_ok = True
                            checked = global_candidate["validated_states"]
                            path_status = global_candidate["path_status"]
                        else:
                            path_ok, checked, path_status = (
                                self.validate_trajectory(current, trajectory)
                            )

                        if not path_ok:
                            last_status = path_status
                            continue

                        # -------------------------------------
                        # 6. 모든 검사 성공
                        # -------------------------------------

                        accepted = True

                        # Distinguish an original-pose solution from a corrected candidate.
                        if global_candidate is not None:
                            position_unchanged = max(
                                abs(a - b)
                                for a, b in zip(
                                    (x, y, z),
                                    (target.x, target.y, target.z)
                                )
                            ) < 1e-6
                            orientation_dot = abs(sum(
                                a * b for a, b in zip(
                                    q,
                                    (target.qx, target.qy, target.qz, target.qw)
                                )
                            ))
                            original_reachable = (
                                position_unchanged
                                and orientation_dot > 1.0 - 1e-7
                            )
                        else:
                            original_reachable = (candidate_index == 1)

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
                    if global_candidates_by_group is not None:
                        global_failed_groups.add(group_id)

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
        previous_planner_time = 0.0

        for point, positions in zip(jt.points, path_positions):

            required_dt = 0.0

            for i in range(7):

                delta = abs(
                    positions[i] - previous_positions[i]
                )

                required_dt = max(
                    required_dt,
                    delta / effective_limits[i]
                )

            planner_time = (
                float(point.time_from_start.sec)
                + float(point.time_from_start.nanosec) * 1e-9
            )
            planner_dt = max(0.0, planner_time - previous_planner_time)
            # Preserve MoveIt's acceleration-aware timing as a lower bound,
            # while also enforcing this analyzer's individual velocity limits.
            minimum_durations.append(max(required_dt, planner_dt))

            previous_planner_time = planner_time
            previous_positions = positions

        # Enforce acceleration limits with a conservative global time scale.
        # Each planner segment is treated as accelerating from and decelerating
        # to rest; this avoids relying on source CSV timing for physical limits.
        if self.joint_acceleration_limits and minimum_durations:
            effective_accelerations = [
                self.joint_acceleration_limits[joint]
                * self.args.acceleration_scaling
                for joint in LEFT_JOINTS
            ]
            acceleration_scale = 1.0
            for _ in range(12):
                durations_probe = [
                    max(dt, 1e-6) * acceleration_scale
                    for dt in minimum_durations
                ]
                max_ratio = 1.0
                previous_velocity = [0.0] * 7
                previous_dt = durations_probe[0]
                for point_index, positions in enumerate(path_positions):
                    dt = durations_probe[point_index]
                    delta = [
                        positions[i] - (
                            previous[i] if point_index == 0
                            else path_positions[point_index - 1][i]
                        )
                        for i in range(7)
                    ]
                    velocity = [
                        delta[i] / dt for i in range(7)
                    ]
                    for joint_index, joint in enumerate(LEFT_JOINTS):
                        if point_index == 0:
                            accel = 2.0 * abs(velocity[joint_index]) / dt
                        else:
                            accel = (
                                abs(velocity[joint_index] - previous_velocity[joint_index])
                                / max(0.5 * (previous_dt + dt), 1e-6)
                            )
                        max_ratio = max(
                            max_ratio,
                            accel / effective_accelerations[joint_index]
                        )
                    previous_velocity = velocity
                    previous_dt = dt
                if path_positions:
                    for joint_index, joint in enumerate(LEFT_JOINTS):
                        end_accel = (
                            2.0 * abs(previous_velocity[joint_index])
                            / max(previous_dt, 1e-6)
                        )
                        max_ratio = max(
                            max_ratio,
                            end_accel / effective_accelerations[joint_index]
                        )
                if max_ratio <= 1.0 + 1e-6:
                    break
                acceleration_scale *= math.sqrt(max_ratio) * 1.001
            minimum_durations = [
                dt * acceleration_scale
                for dt in minimum_durations
            ]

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
        "--global-optimizer",
        action="store_true",
        help="Use multi-solution IK candidate layers and global joint-path optimization"
    )
    p.add_argument(
        "--global-max-ik-candidates",
        type=int,
        default=8,
        help="Maximum distinct IK candidates retained per waypoint"
    )
    p.add_argument(
        "--global-max-seeds",
        type=int,
        default=3,
        help="Maximum diverse previous-waypoint IK solutions used as seeds"
    )
    p.add_argument(
        "--global-ik-service-timeout",
        type=float,
        default=0.75,
        help="Maximum wall-clock wait for one IK service call in global mode"
    )
    p.add_argument(
        "--max-waypoint-joint-delta-deg",
        type=float,
        default=30.0,
        help="Hard per-joint delta limit between adjacent painting waypoints"
    )
    p.add_argument(
        "--global-cartesian-step",
        type=float,
        default=0.005,
        help="Maximum Cartesian interpolation step in meters for painting segments"
    )

    return p.parse_args()


def main():

    args = parse_args()

    if args.global_optimizer and args.resume:
        raise ValueError(
            "Global trajectory optimization requires a fresh analysis; "
            "resume from a legacy sequential checkpoint is not supported."
        )

    if (
        args.radius < 0
        or args.position_step <= 0
        or args.max_candidates < 1
        or args.checkpoint_every < 1
        or args.global_max_ik_candidates < 2
        or args.global_max_seeds < 1
        or args.max_waypoint_joint_delta_deg <= 0
        or args.global_cartesian_step <= 0
    ):

        raise ValueError(
            "radius must be >= 0, "
            "position-step > 0, "
            "max-candidates >= 1, "
            "checkpoint-every >= 1"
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
