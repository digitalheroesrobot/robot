#!/usr/bin/env python3
"""Standalone MoveIt-backed paintability validator.

This tool is intentionally opt-in. It does not import or modify the Control
Station, CSV runners, conveyor sequence, robot controllers, or existing RViz
topics. It reads explicit TCP pose candidates and publishes only to the
separate /reachability/paintability_map topic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from paintability_gate import PaintabilityLimits, evaluate_candidate, limits_as_dict


ROBOTS = {
    "robot1": {
        "base": "openarmx_body_link0",
        "tcp": "openarmx_left_hand_tcp",
        "group": "left_arm",
        "joints": [f"openarmx_left_joint{i}" for i in range(1, 8)],
        "prefix": "",
        "joint_state_topic": "/joint_states",
    },
    "robot2": {
        "base": "openarmx_robot2_body_link0",
        "tcp": "openarmx_robot2_left_hand_tcp",
        "group": "robot2_left_arm",
        "joints": [f"openarmx_robot2_left_joint{i}" for i in range(1, 8)],
        "prefix": "/robot2",
        "joint_state_topic": "/robot2/joint_states",
    },
    "robot3": {
        "base": "openarmx_robot3_body_link0",
        "tcp": "openarmx_robot3_left_hand_tcp",
        "group": "robot3_left_arm",
        "joints": [f"openarmx_robot3_left_joint{i}" for i in range(1, 8)],
        "prefix": "/robot3",
        "joint_state_topic": "/robot3/joint_states",
    },
}


def _unit_quaternion(q: list[float]) -> np.ndarray:
    value = np.asarray(q, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("orientation_xyzw must contain four finite values")
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError("orientation quaternion has zero norm")
    return value / norm


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def _rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[:3]
    w = q[3]
    return 2.0 * np.dot(xyz, v) * xyz + (w * w - np.dot(xyz, xyz)) * v + 2.0 * w * np.cross(xyz, v)


class MoveItPaintabilityValidator(Node):
    def __init__(self, robot_name: str, nozzle_axis_local: list[float],
                 timeout_s: float, characteristic_length_m: float):
        super().__init__(f"{robot_name}_paintability_validator")
        self.robot_name = robot_name
        self.config = ROBOTS[robot_name]
        prefix = self.config["prefix"]
        self.timeout_s = timeout_s
        self.characteristic_length_m = characteristic_length_m
        axis = np.asarray(nozzle_axis_local, dtype=np.float64)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
            raise ValueError("Nozzle axis must be a finite non-zero 3-vector")
        self.nozzle_axis_local = axis / np.linalg.norm(axis)

        self.ik_client = self.create_client(GetPositionIK, f"{prefix}/compute_ik")
        self.fk_client = self.create_client(GetPositionFK, f"{prefix}/compute_fk")
        self.valid_client = self.create_client(GetStateValidity, f"{prefix}/check_state_validity")
        self.parameters_client = self.create_client(GetParameters, f"{prefix}/move_group/get_parameters")
        self.joint_state = None
        self.acceleration_limit_fallback_used = False
        self.create_subscription(JointState, self.config["joint_state_topic"], self._joint_state_cb, 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/reachability/paintability_map", 10)

    def _joint_state_cb(self, msg: JointState) -> None:
        self.joint_state = msg

    def _call(self, client, request, label):
        if not client.wait_for_service(timeout_sec=self.timeout_s):
            raise RuntimeError(f"MoveIt service unavailable during {label} validation")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.timeout_s)
        if not future.done() or future.exception() is not None:
            raise RuntimeError(f"{label} service call failed or timed out")
        result = future.result()
        if result is None:
            raise RuntimeError(f"{label} returned no result")
        return result

    def wait_for_state(self) -> JointState:
        deadline = self.get_clock().now().nanoseconds + int(self.timeout_s * 1e9)
        while rclpy.ok() and self.joint_state is None and self.get_clock().now().nanoseconds < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.joint_state is None:
            raise RuntimeError(f"No joint state received on {self.config['joint_state_topic']}")
        positions = dict(zip(self.joint_state.name, self.joint_state.position))
        missing = [name for name in self.config["joints"] if name not in positions]
        if missing:
            raise RuntimeError("Joint state is missing: " + ", ".join(missing))
        return self.joint_state

    def read_joint_limits(self, acceleration_fallback: float | None = None) -> dict[str, tuple[float, float, float, float]]:
        names = []
        for joint in self.config["joints"]:
            names.extend([
                f"robot_description_planning.joint_limits.{joint}.min_position",
                f"robot_description_planning.joint_limits.{joint}.max_position",
                f"robot_description_planning.joint_limits.{joint}.max_velocity",
                f"robot_description_planning.joint_limits.{joint}.max_acceleration",
            ])
        request = GetParameters.Request()
        request.names = names
        response = self._call(self.parameters_client, request, "joint-limit")
        limits = {}
        for index, joint in enumerate(self.config["joints"]):
            low, high, velocity, acceleration = response.values[4 * index:4 * index + 4]
            if any(item.type == 0 for item in (low, high, velocity)):
                raise RuntimeError(f"MoveIt has incomplete position/velocity limits for {joint}")
            lo, hi = float(low.double_value), float(high.double_value)
            vmax = float(velocity.double_value)
            amax = float(acceleration.double_value) if acceleration.type != 0 else 0.0
            if (not math.isfinite(amax) or amax <= 0.0):
                if acceleration_fallback is None or not math.isfinite(acceleration_fallback) or acceleration_fallback <= 0.0:
                    raise RuntimeError(f"MoveIt has no positive acceleration limit for {joint}; provide an explicit conservative --acceleration-limit-fallback")
                amax = float(acceleration_fallback)
                self.acceleration_limit_fallback_used = True
                self.get_logger().warning(
                    f"Using explicit validation acceleration cap {amax:.3f} rad/s^2 for {joint}; this is not a verified hardware limit."
                )
            if not all(math.isfinite(v) for v in (lo, hi, vmax, amax)) or lo >= hi or vmax <= 0:
                raise RuntimeError(f"Invalid MoveIt joint limits for {joint}")
            limits[joint] = (lo, hi, vmax, amax)
        return limits

    def make_state(self, seed: JointState, solution: RobotState | None = None) -> RobotState:
        state = RobotState()
        source = solution.joint_state if solution is not None else seed
        values = dict(zip(source.name, source.position))
        base_values = dict(zip(seed.name, seed.position))
        base_values.update({k: values[k] for k in self.config["joints"] if k in values})
        state.joint_state.name = list(seed.name)
        state.joint_state.position = [float(base_values[name]) for name in seed.name]
        state.is_diff = False
        return state

    def solve_ik(self, pose: dict[str, Any], seed: RobotState) -> RobotState | None:
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = self.config["group"]
        ik.ik_link_name = self.config["tcp"]
        ik.pose_stamped.header.frame_id = self.config["base"]
        p = pose["position_m"]
        q = _unit_quaternion(pose["orientation_xyzw"])
        ik.pose_stamped.pose.position.x = float(p[0])
        ik.pose_stamped.pose.position.y = float(p[1])
        ik.pose_stamped.pose.position.z = float(p[2])
        ik.pose_stamped.pose.orientation.x = float(q[0])
        ik.pose_stamped.pose.orientation.y = float(q[1])
        ik.pose_stamped.pose.orientation.z = float(q[2])
        ik.pose_stamped.pose.orientation.w = float(q[3])
        ik.robot_state = seed
        ik.avoid_collisions = True
        ik.timeout.sec = int(self.timeout_s)
        ik.timeout.nanosec = int((self.timeout_s % 1.0) * 1e9)
        response = self._call(self.ik_client, request, "IK")
        if response.error_code.val != 1:
            return None
        return response.solution

    def compute_fk(self, state: RobotState):
        request = GetPositionFK.Request()
        request.header.frame_id = self.config["base"]
        request.fk_link_names = [self.config["tcp"]]
        request.robot_state = state
        response = self._call(self.fk_client, request, "FK")
        if response.error_code.val != 1 or not response.pose_stamped:
            raise RuntimeError("MoveIt FK did not return the requested TCP pose")
        return response.pose_stamped[0].pose

    def state_is_valid(self, state: RobotState) -> bool:
        request = GetStateValidity.Request()
        request.robot_state = state
        request.group_name = self.config["group"]
        return bool(self._call(self.valid_client, request, "state-validity").valid)

    def validate_pose(self, candidate: dict[str, Any], seed: RobotState,
                      limits: dict[str, tuple[float, float]]) -> tuple[dict[str, Any], RobotState | None]:
        metrics: dict[str, Any] = {"ik_success": False}
        try:
            solution = self.solve_ik(candidate, seed)
            if solution is None:
                metrics["ik_success"] = False
                decision = evaluate_candidate(metrics)
                return {"accepted": False, "failures": list(decision.failures)}, None

            metrics["ik_success"] = True
            joint_values = dict(zip(solution.joint_state.name, solution.joint_state.position))
            q = [float(joint_values[name]) for name in self.config["joints"]]
            metrics["joint_solution_rad"] = q

            state = self.make_state(seed.joint_state, solution)
            actual = self.compute_fk(state)
            target_p = np.asarray(candidate["position_m"], dtype=np.float64)
            actual_p = np.asarray([actual.position.x, actual.position.y, actual.position.z])
            metrics["tcp_position_error_m"] = float(np.linalg.norm(actual_p - target_p))

            target_q = _unit_quaternion(candidate["orientation_xyzw"])
            actual_q = _unit_quaternion([actual.orientation.x, actual.orientation.y, actual.orientation.z, actual.orientation.w])
            dot = min(1.0, abs(float(np.dot(target_q, actual_q))))
            metrics["tcp_orientation_error_rad"] = 2.0 * math.acos(dot)

            margins = []
            for name, value in zip(self.config["joints"], q):
                low, high, _, _ = limits[name]
                margins.append(min(value - low, high - value) / (high - low))
            metrics["minimum_normalized_joint_margin"] = float(min(margins))

            # Estimate the geometric Jacobian from MoveIt FK. Rotational rows
            # are scaled by a fixed characteristic length before conditioning.
            jacobian = np.zeros((6, 7), dtype=np.float64)
            epsilon = 1e-4
            for column, name in enumerate(self.config["joints"]):
                low, high, _, _ = limits[name]
                direction = 1.0 if q[column] + epsilon <= high else -1.0
                if q[column] + direction * epsilon < low or q[column] + direction * epsilon > high:
                    raise RuntimeError(f"Cannot estimate Jacobian inside limits for {name}")
                perturbed = list(q)
                perturbed[column] += direction * epsilon
                probe_solution = RobotState()
                probe_solution.joint_state.name = list(self.config["joints"])
                probe_solution.joint_state.position = perturbed
                probe_state = self.make_state(seed.joint_state, probe_solution)
                probe = self.compute_fk(probe_state)
                probe_p = np.asarray([probe.position.x, probe.position.y, probe.position.z])
                jacobian[:3, column] = (probe_p - actual_p) / (direction * epsilon)
                probe_q = _unit_quaternion([probe.orientation.x, probe.orientation.y, probe.orientation.z, probe.orientation.w])
                inverse_actual_q = np.array([-actual_q[0], -actual_q[1], -actual_q[2], actual_q[3]])
                rel = _quat_multiply(probe_q, inverse_actual_q)
                angle = 2.0 * math.atan2(float(np.linalg.norm(rel[:3])), max(1e-12, abs(float(rel[3]))))
                if angle > 1e-12:
                    jacobian[3:, column] = (rel[:3] / np.linalg.norm(rel[:3])) * angle / (direction * epsilon)
            scaled = jacobian.copy()
            scaled[3:, :] *= self.characteristic_length_m
            singular_values = np.linalg.svd(scaled, compute_uv=False)
            sigma_min = float(singular_values[-1])
            condition = float(singular_values[0] / max(sigma_min, 1e-12))
            metrics["jacobian_sigma_min"] = sigma_min
            metrics["jacobian_condition"] = condition

            # Spray axis and standoff are supplied by the geometry candidate
            # generator, so this validator never guesses surface-normal sign.
            surface_normal = np.asarray(candidate["surface_normal"], dtype=np.float64)
            surface_normal /= np.linalg.norm(surface_normal)
            nozzle_axis = _rotate_vector(target_q, self.nozzle_axis_local)
            spray_direction = -surface_normal
            metrics["spray_axis_error_rad"] = float(math.acos(np.clip(np.dot(nozzle_axis, spray_direction), -1.0, 1.0)))
            surface_point = np.asarray(candidate["surface_point_m"], dtype=np.float64)
            if surface_point.shape != (3,) or not np.isfinite(surface_point).all():
                raise ValueError("surface_point_m must be a finite 3-vector in the robot base frame")
            actual_standoff = float(np.linalg.norm(actual_p - surface_point))
            metrics["measured_standoff_m"] = actual_standoff
            metrics["standoff_error_m"] = float(abs(actual_standoff - float(candidate["standoff_m"])))

            metrics["collision_checked"] = True
            metrics["collision_free"] = self.state_is_valid(state)
            # A single state is not a path. The path stage below fills these
            # fields only after all intermediate states have been checked.
            metrics["path_checked"] = False
            metrics["path_valid"] = False
            preliminary_limits = PaintabilityLimits(
                max_spray_axis_error_rad=float(candidate.get("max_spray_axis_error_rad", math.radians(15.0))),
                max_standoff_error_m=float(candidate.get("max_standoff_error_m", 0.005)),
                require_path_valid=False,
            )
            decision = evaluate_candidate(metrics, preliminary_limits)
            return {
                "accepted": decision.accepted,
                "failures": list(decision.failures),
                "metrics": metrics,
            }, state
        except Exception as exc:
            return {"accepted": False, "failures": [f"validation_error:{type(exc).__name__}:{exc}"]}, None

    def publish_accepted_points(self, accepted: list[dict[str, Any]]) -> None:
        marker = Marker()
        marker.header.frame_id = self.config["base"]
        marker.ns = f"paintability_{self.robot_name}"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.008
        marker.scale.y = 0.008
        marker.color.a = 1.0
        marker.color.r, marker.color.g, marker.color.b = (0.1, 0.9, 0.2)
        for item in accepted:
            p = item["position_m"]
            marker.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        self.marker_pub.publish(MarkerArray(markers=[marker]))


def load_input(path: Path, robot: str) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("robot") != robot:
        raise ValueError(f"Input robot must be '{robot}'")
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Input JSON must contain a non-empty candidates array")
    for index, candidate in enumerate(candidates):
        if len(candidate.get("orientations", [])) != 24:
            raise ValueError(f"Candidate {index} must contain exactly 24 orientation poses")
        if not {"position_m", "standoff_m"} <= set(candidate):
            raise ValueError(f"Candidate {index} is missing position/standoff data")
        position = np.asarray(candidate["position_m"], dtype=np.float64)
        standoff = float(candidate["standoff_m"])
        max_axis_error = float(candidate.get("max_spray_axis_error_rad", math.radians(15.0)))
        max_standoff_error = float(candidate.get("max_standoff_error_m", 0.005))
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"Candidate {index} has an invalid TCP position")
        if not all(math.isfinite(v) for v in (standoff, max_axis_error, max_standoff_error)):
            raise ValueError(f"Candidate {index} has non-finite standoff/profile data")
        if standoff <= 0.0 or not 0.0 < max_axis_error <= math.pi or max_standoff_error <= 0.0:
            raise ValueError(f"Candidate {index} has invalid standoff/profile limits")
        for pose in candidate["orientations"]:
            _unit_quaternion(pose["orientation_xyzw"])
            normal = np.asarray(pose.get("surface_normal"), dtype=np.float64)
            surface_point = np.asarray(pose.get("surface_point_m"), dtype=np.float64)
            if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
                raise ValueError(f"Candidate {index} has an invalid orientation surface normal")
            if surface_point.shape != (3,) or not np.isfinite(surface_point).all():
                raise ValueError(f"Candidate {index} has an invalid surface point")
            pose["position_m"] = candidate["position_m"]
            pose["standoff_m"] = standoff
            pose["max_spray_axis_error_rad"] = max_axis_error
            pose["max_standoff_error_m"] = max_standoff_error
    return candidates


def write_strict_npz(path: Path, accepted: list[dict[str, Any]], robot: str, base: str, tcp: str, voxel_size: float, candidate_count: int, joint_limits: dict[str, tuple[float, float, float, float]], acceleration_limit_fallback_used: bool) -> dict[str, Any]:
    if not accepted:
        raise RuntimeError(f"{robot}: no accepted points; existing NPZ was not changed")
    points = np.asarray([item["position_m"] for item in accepted], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Accepted TCP points must be a finite Nx3 array")
    if not math.isfinite(voxel_size) or not 0.002 <= voxel_size <= 0.10:
        raise ValueError("voxel size must be between 0.002 and 0.10 meters")
    origin = np.floor(points.min(axis=0) / voxel_size) * voxel_size
    indices = np.floor((points - origin) / voxel_size).astype(np.int32)
    occupied, counts = np.unique(indices, axis=0, return_counts=True)
    metadata = {"schema_version": 2, "robot": robot, "base_frame": base, "tcp_link": tcp,
        "voxel_size_m": float(voxel_size), "sample_method": "strict_moveit_pose_validation",
        "candidate_count": int(candidate_count), "accepted_pose_count": int(len(accepted)),
        "occupied_voxel_count": int(len(occupied)), "orientation_samples_per_candidate": 24,
        "strict_validation": True, "position_only": False, "orientation_checked": True,
        "collision_checked": True, "path_continuity_checked": True,
        "acceptance_limits": limits_as_dict(PaintabilityLimits()),
        "joint_limits": {name: list(values) for name, values in joint_limits.items()},
        "acceleration_limit_fallback_used": bool(acceleration_limit_fallback_used),
        "interpretation": "Only strictly accepted TCP poses are stored; validity depends on the exact MoveIt scene, tool axis, sprayer profile, geometry and candidate order."}
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    temp = path.with_name("." + path.stem + "." + stamp + ".tmp.npz")
    backup = None
    try:
        np.savez_compressed(temp, voxel_indices=occupied.astype(np.int32), sample_counts=counts.astype(np.uint32),
            origin=origin, voxel_size=np.asarray(voxel_size), bounds_min=points.min(axis=0),
            bounds_max=points.max(axis=0), metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
        with np.load(temp, allow_pickle=False) as check:
            if check["voxel_indices"].ndim != 2 or json.loads(str(check["metadata_json"].item())).get("strict_validation") is not True:
                raise RuntimeError("Strict NPZ verification failed")
        if path.exists():
            backup_dir = path.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / (path.name + "." + stamp + ".bak")
            shutil.copy2(path, backup)
        os.replace(temp, path)
    finally:
        if temp.exists(): temp.unlink()
    return {"output_npz": str(path), "backup_npz": str(backup) if backup else None, "occupied_voxels": int(len(occupied))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated MoveIt paintability validation.")
    parser.add_argument("--robot", choices=sorted(ROBOTS), required=True)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--nozzle-axis-local", type=float, nargs=3, default=[0.0, 0.0, -1.0])
    parser.add_argument("--characteristic-length", type=float, default=0.10)
    parser.add_argument("--acceleration-limit-fallback", type=float, default=None,
                        help="Optional conservative validation cap in rad/s^2 when MoveIt has acceleration limits disabled; not a hardware specification.")
    parser.add_argument("--sample-period", type=float, required=True,
                        help="Actual time interval in seconds between consecutive target samples")
    args, ros_args = parser.parse_known_args()
    if args.timeout <= 0 or args.characteristic_length <= 0 or args.sample_period <= 0:
        parser.error("--timeout, --characteristic-length, and --sample-period must be positive")

    rclpy.init(args=ros_args)
    node = None
    try:
        candidates = load_input(args.input_json, args.robot)
        node = MoveItPaintabilityValidator(
            args.robot, args.nozzle_axis_local, args.timeout, args.characteristic_length
        )
        current = node.wait_for_state()
        limits = node.read_joint_limits(args.acceleration_limit_fallback)
        seed = node.make_state(current)
        seed_variants = [seed]
        for variant_index in range(3):
            variant = node.make_state(current)
            variant_positions = list(variant.joint_state.position)
            name_to_index = {name: index for index, name in enumerate(variant.joint_state.name)}
            for joint_index, joint_name in enumerate(node.config["joints"]):
                low, high = limits[joint_name][0], limits[joint_name][1]
                if variant_index == 0:
                    fraction = 0.50
                elif variant_index == 1:
                    fraction = 0.35 if joint_index % 2 == 0 else 0.65
                else:
                    fraction = 0.65 if joint_index % 2 == 0 else 0.35
                variant_positions[name_to_index[joint_name]] = low + fraction * (high - low)
            variant.joint_state.position = variant_positions
            seed_variants.append(variant)
        results = []
        accepted_points = []
        previous_solution = None
        previous_q = None
        previous_previous_q = None
        sample_period = args.sample_period
        previous_target_pose = None

        for candidate_index, candidate in enumerate(candidates):
            orientation_results = []
            accepted_for_point = []
            for orientation_index, pose in enumerate(candidate["orientations"]):
                validation_input = dict(candidate)
                validation_input.update(pose)
                validation_input["position_m"] = candidate["position_m"]
                seed_options = ([previous_solution] if previous_solution is not None else []) + seed_variants
                result = None
                solution = None
                attempts = 0
                for working_seed in seed_options:
                    attempts += 1
                    attempt_result, attempt_solution = node.validate_pose(validation_input, working_seed, limits)
                    result = attempt_result
                    solution = attempt_solution
                    if result.get("accepted") and solution is not None:
                        break
                result["orientation_index"] = orientation_index
                result["ik_seed_attempts"] = attempts
                orientation_results.append(result)
                if result.get("accepted") and solution is not None:
                    accepted_for_point.append((pose, result, solution))
            # Only one of the 24 orientations can be selected for a continuous
            # path. Keep all individually accepted alternatives in the report;
            # the path selector is deliberately conservative and chooses the
            # lowest-index candidate only when it passes the segment checks.
            chosen = None
            for pose, result, solution in accepted_for_point:
                qmap = dict(zip(solution.joint_state.name, solution.joint_state.position))
                q = np.asarray([qmap[name] for name in node.config["joints"]], dtype=np.float64)
                if previous_q is not None:
                    delta = q - previous_q
                    velocity_limits = np.asarray([limits[name][2] for name in node.config["joints"]])
                    acceleration_limits = np.asarray([limits[name][3] for name in node.config["joints"]])
                    segment_velocity = np.abs(delta) / sample_period
                    if np.any(segment_velocity > velocity_limits):
                        result["accepted"] = False
                        result["failures"].append("path_velocity_limit")
                        continue
                    if previous_previous_q is not None:
                        prior_velocity = (previous_q - previous_previous_q) / sample_period
                        current_velocity = delta / sample_period
                        segment_acceleration = np.abs(current_velocity - prior_velocity) / sample_period
                        if np.any(segment_acceleration > acceleration_limits):
                            result["accepted"] = False
                            result["failures"].append("path_acceleration_limit")
                            continue
                    # Check interpolated states for collision. No trajectory
                    # is declared valid unless every sampled state is free.
                    path_ok = True
                    for alpha in np.linspace(0.0, 1.0, 11):
                        interp = previous_q + alpha * delta
                        probe = RobotState()
                        probe.joint_state.name = list(node.config["joints"])
                        probe.joint_state.position = interp.tolist()
                        state = node.make_state(current, probe)
                        if not node.state_is_valid(state):
                            path_ok = False
                            break
                        # Verify the interpolated joint path follows the
                        # interpolated Cartesian TCP path within strict tolerances.
                        fk_pose = node.compute_fk(state)
                        expected_position = (
                            np.asarray(previous_target_pose["position_m"], dtype=np.float64) * (1.0 - alpha)
                            + np.asarray(pose["position_m"], dtype=np.float64) * alpha
                        )
                        actual_position = np.asarray([fk_pose.position.x, fk_pose.position.y, fk_pose.position.z])
                        if np.linalg.norm(actual_position - expected_position) > 0.001:
                            path_ok = False
                            break
                        qa = _unit_quaternion(previous_target_pose["orientation_xyzw"])
                        qb = _unit_quaternion(pose["orientation_xyzw"])
                        if np.dot(qa, qb) < 0.0:
                            qb = -qb
                        expected_q = _unit_quaternion((1.0 - alpha) * qa + alpha * qb)
                        actual_q = _unit_quaternion([fk_pose.orientation.x, fk_pose.orientation.y, fk_pose.orientation.z, fk_pose.orientation.w])
                        if 2.0 * math.acos(min(1.0, abs(float(np.dot(expected_q, actual_q))))) > math.radians(0.5):
                            path_ok = False
                            break
                    if not path_ok:
                        result["accepted"] = False
                        result["failures"].append("path_collision_or_invalid")
                        continue
                    result["path_checked"] = True
                    result["path_valid"] = True
                    result["metrics"]["path_checked"] = True
                    result["metrics"]["path_valid"] = True
                    final_decision = evaluate_candidate(result["metrics"])
                    if not final_decision.accepted:
                        result["accepted"] = False
                        result["failures"] = list(final_decision.failures)
                        continue
                else:
                    result["path_checked"] = True
                    result["path_valid"] = True
                    result["metrics"]["path_checked"] = True
                    result["metrics"]["path_valid"] = True
                chosen = (pose, result, solution, q)
                break
            if chosen is not None:
                pose, result, previous_solution, selected_q = chosen
                previous_previous_q = previous_q
                previous_q = selected_q
                previous_target_pose = pose
                accepted_points.append({
                    "candidate_index": candidate_index,
                    "position_m": pose["position_m"],
                    "orientation_xyzw": pose["orientation_xyzw"],
                })
            results.append({
                "candidate_index": candidate_index,
                "accepted": chosen is not None,
                "orientations": orientation_results,
                "selected_orientation_index": (
                    chosen[1]["orientation_index"] if chosen else None
                ),
            })

        output = {
            "schema_version": 1,
            "robot": args.robot,
            "base_frame": node.config["base"],
            "tcp_link": node.config["tcp"],
            "validation_mode": "moveit_ik_fk_collision_jacobian_path",
            "limits": limits_as_dict(PaintabilityLimits()),
            "joint_limits": {name: list(values) for name, values in limits.items()},
            "acceleration_limit_fallback_used": node.acceleration_limit_fallback_used,
            "candidate_count": len(candidates),
            "accepted_count": len(accepted_points),
            "results": results,
            "accepted_points": accepted_points,
            "warning": "A passing result is valid only for the loaded MoveIt scene, robot model, tool-axis setting, and input product geometry.",
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
        if args.output_npz is not None:
            map_result = write_strict_npz(args.output_npz, accepted_points, args.robot, node.config["base"], node.config["tcp"], args.voxel_size, len(candidates), limits, node.acceleration_limit_fallback_used)
            output["npz_generation"] = map_result
            args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
            node.get_logger().info("Strict NPZ generated: " + map_result["output_npz"] + "; backup=" + str(map_result["backup_npz"]))
        node.publish_accepted_points(accepted_points)
        node.get_logger().info(
            f"Paintability validation complete: {len(accepted_points)}/{len(candidates)} points accepted. "
            "Published only to /reachability/paintability_map."
        )
        return 0
    except Exception as exc:
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(str(exc))
        return 2
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
