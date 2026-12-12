#!/usr/bin/env python3
# Copyright (c) 2026 Chengdu Changshu Robot Co., Ltd.
# Independent OpenArmX CSV joint-path optimizer.
#
# This program NEVER sends motion commands. It reads the live joint state,
# queries MoveIt's /compute_ik service, and writes a separate CSV containing
# one selected joint configuration per input TCP waypoint.

import argparse
import csv
import json
import math
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


JOINT_NAMES = [
    "openarmx_left_joint1",
    "openarmx_left_joint2",
    "openarmx_left_joint3",
    "openarmx_left_joint4",
    "openarmx_left_joint5",
    "openarmx_left_joint6",
    "openarmx_left_joint7",
]
GROUP_NAME = "left_arm"
TCP_LINK = "openarmx_left_hand_tcp"
BASE_FRAME = "openarmx_body_link0"
ELBOW_JOINT = "openarmx_left_joint4"
REQUIRED_COLUMNS = ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")


class OptimizerError(RuntimeError):
    pass


def finite_float(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise OptimizerError(f"{label}: must be a valid number: {value!r}")
    if not math.isfinite(result):
        raise OptimizerError(f"{label}: must be a finite number: {value!r}")
    return result


def normalize_quaternion(values, label):
    norm = math.sqrt(sum(v * v for v in values))
    if norm < 1.0e-12:
        raise OptimizerError(f"{label}: quaternion norm must be non-zero.")
    return tuple(v / norm for v in values)


def parse_csv(filename):
    if not os.path.isfile(filename):
        raise OptimizerError(f"Input CSV does not exist: {filename}")

    rows = []
    with open(filename, "r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise OptimizerError("CSV header is missing.")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise OptimizerError("Required CSV columns are missing: " + ", ".join(missing))

        fieldnames = list(reader.fieldnames)
        for row_number, row in enumerate(reader, start=2):
            group_id = (row.get("group_id") or "").strip()
            if not group_id:
                raise OptimizerError(f"CSV row {row_number}: group_id is empty.")

            values = {
                key: finite_float(row.get(key), f"CSV row {row_number} {key}")
                for key in ("t", "x", "y", "z", "qx", "qy", "qz", "qw")
            }
            q = normalize_quaternion(
                (values["qx"], values["qy"], values["qz"], values["qw"]),
                f"CSV row {row_number} quaternion",
            )
            rows.append({
                "source_row": row_number,
                "raw": row,
                "group_id": group_id,
                "pose": {
                    "position": (values["x"], values["y"], values["z"]),
                    "orientation": q,
                },
            })

    if not rows:
        raise OptimizerError("The CSV contains no trajectory waypoints.")
    return fieldnames, rows


def contiguous_groups(rows):
    groups = []
    current_id = None
    current_rows = []
    for row in rows:
        if current_id is None or row["group_id"] == current_id:
            current_id = row["group_id"]
            current_rows.append(row)
        else:
            groups.append((current_id, current_rows))
            current_id = row["group_id"]
            current_rows = [row]
    if current_rows:
        groups.append((current_id, current_rows))
    return groups


def quaternion_slerp(q0, q1, fraction):
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = tuple(-value for value in q1)
        dot = -dot
    dot = min(1.0, max(-1.0, dot))

    if dot > 0.9995:
        blended = tuple(
            a + fraction * (b - a) for a, b in zip(q0, q1)
        )
        return normalize_quaternion(blended, "interpolated quaternion")

    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    weight0 = math.sin((1.0 - fraction) * angle) / sin_angle
    weight1 = math.sin(fraction * angle) / sin_angle
    return tuple(
        weight0 * a + weight1 * b for a, b in zip(q0, q1)
    )


def refine_waypoints(rows, fieldnames, args):
    max_translation = args.max_tcp_step_mm / 1000.0
    max_rotation = math.radians(args.max_tcp_rotation_step_deg)
    refined = []
    inserted = []

    for index, start in enumerate(rows):
        refined.append(start)
        if index + 1 >= len(rows):
            continue

        end = rows[index + 1]
        if start["group_id"] != end["group_id"]:
            continue

        p0 = start["pose"]["position"]
        p1 = end["pose"]["position"]
        distance = math.sqrt(sum((b - a) ** 2 for a, b in zip(p0, p1)))

        q0 = start["pose"]["orientation"]
        q1 = end["pose"]["orientation"]
        dot = abs(sum(a * b for a, b in zip(q0, q1)))
        rotation = 2.0 * math.acos(min(1.0, max(0.0, dot)))

        subdivisions = max(
            1,
            int(math.ceil(distance / max_translation)),
            int(math.ceil(rotation / max_rotation)),
        )
        if subdivisions == 1:
            continue

        t0 = finite_float(start["raw"]["t"], "interpolation start t")
        t1 = finite_float(end["raw"]["t"], "interpolation end t")
        for part in range(1, subdivisions):
            fraction = part / subdivisions
            position = tuple(
                a + fraction * (b - a) for a, b in zip(p0, p1)
            )
            orientation = quaternion_slerp(q0, q1, fraction)
            raw = {name: "" for name in fieldnames}
            raw["t"] = f"{t0 + fraction * (t1 - t0):.9f}"
            raw["x"], raw["y"], raw["z"] = (
                f"{value:.9f}" for value in position
            )
            raw["qx"], raw["qy"], raw["qz"], raw["qw"] = (
                f"{value:.9f}" for value in orientation
            )
            raw["group_id"] = start["group_id"]
            refined.append({
                "source_row": start["source_row"],
                "source_row_end": end["source_row"],
                "interpolated": True,
                "raw": raw,
                "group_id": start["group_id"],
                "pose": {
                    "position": position,
                    "orientation": orientation,
                },
            })
            inserted.append({
                "from_csv_row": start["source_row"],
                "to_csv_row": end["source_row"],
                "fraction": fraction,
                "tcp_distance_mm": distance * 1000.0,
                "tcp_rotation_deg": math.degrees(rotation),
            })

    for index, row in enumerate(refined):
        row.setdefault("source_row_end", row["source_row"])
        row.setdefault("interpolated", False)
        row["optimizer_index"] = index
    return refined, inserted


class OpenArmXTrajectoryOptimizer(Node):
    def __init__(self, args):
        super().__init__("openarmx_trajectory_optimizer")
        self.args = args
        self.current_joint_state = None
        self.current_joint_state_msg = None
        self.ik_client = self.create_client(GetPositionIK, "/compute_ik")
        self.parameter_clients = {}
        self.create_subscription(
            JointState, "/joint_states", self._joint_state_callback,
            qos_profile_sensor_data,
        )

    def _joint_state_callback(self, msg):
        state = {}
        for index, name in enumerate(msg.name):
            if index < len(msg.position) and math.isfinite(msg.position[index]):
                state[name] = float(msg.position[index])
        if all(name in state for name in JOINT_NAMES):
            self.current_joint_state = state
            self.current_joint_state_msg = msg

    def spin_until(self, future, timeout, description):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            raise OptimizerError(f"{description}: no response within {timeout:.1f} seconds.")
        result = future.result()
        if result is None:
            raise OptimizerError(f"{description}: response is empty.")
        return result

    def get_parameters(self, node_name, names, required=True):
        service_name = node_name.rstrip("/") + "/get_parameters"
        client = self.parameter_clients.get(service_name)
        if client is None:
            client = self.create_client(GetParameters, service_name)
            self.parameter_clients[service_name] = client

        if not client.wait_for_service(timeout_sec=3.0):
            if required:
                raise OptimizerError(f"Service not found: {service_name}")
            return None

        request = GetParameters.Request()
        request.names = list(names)
        response = self.spin_until(
            client.call_async(request), 5.0, service_name
        )
        if len(response.values) != len(names):
            if required:
                raise OptimizerError(f"{service_name}: parameter response count mismatch.")
            return None
        return response.values

    @staticmethod
    def parameter_string(value):
        return value.string_value if value.type == 4 else ""

    def load_runtime_model(self):
        # The robot model used by MoveIt is authoritative. Do not silently
        # fall back to a possibly different source-tree URDF.
        values = self.get_parameters(
            "/move_group",
            ["robot_description", "robot_description_semantic"],
            required=True,
        )
        urdf_text = self.parameter_string(values[0])
        srdf_text = self.parameter_string(values[1])

        if not urdf_text or not srdf_text:
            raise OptimizerError(
                "Failed to read robot_description or "
                "robot_description_semantic from /move_group."
            )

        try:
            urdf = ET.fromstring(urdf_text)
            srdf = ET.fromstring(srdf_text)
        except ET.ParseError as error:
            raise OptimizerError(f"Failed to parse the MoveIt robot model XML: {error}")

        links = {link.get("name") for link in urdf.findall("link")}
        if TCP_LINK not in links:
            raise OptimizerError(
                f"The current MoveIt robot_description does not contain the {TCP_LINK} frame. "
                "Verify that the nozzle Xacro is included in the MoveIt model."
            )
        if BASE_FRAME not in links:
            raise OptimizerError(
                f"The current MoveIt robot_description does not contain reference frame {BASE_FRAME}. "
            )

        joint_elements = {
            joint.get("name"): joint for joint in urdf.findall("joint")
        }
        limits = {}
        for name in JOINT_NAMES:
            joint = joint_elements.get(name)
            if joint is None:
                raise OptimizerError(f"Joint {name} is missing from the MoveIt URDF.")
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise OptimizerError(f"{name}: no valid position limits are defined in the URDF.")
            lower = finite_float(limit.get("lower"), name + " lower")
            upper = finite_float(limit.get("upper"), name + " upper")
            if lower >= upper:
                raise OptimizerError(f"{name}: invalid joint limits in the URDF.")
            limits[name] = (lower, upper)

        group = next(
            (item for item in srdf.findall("group") if item.get("name") == GROUP_NAME),
            None,
        )
        if group is None:
            raise OptimizerError(f"Group {GROUP_NAME} is missing from the MoveIt SRDF.")

        group_joint_names = {item.get("name") for item in group.findall("joint")}
        missing_group_joints = [name for name in JOINT_NAMES if name not in group_joint_names]
        if missing_group_joints:
            raise OptimizerError(
                "The following joints are missing from the MoveIt left_arm group: "
                + ", ".join(missing_group_joints)
            )

        # Confirm that TCP is downstream of a link belonging to left_arm.
        child_to_parent = {}
        for joint in urdf.findall("joint"):
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is not None and child is not None:
                child_to_parent[child.get("link")] = parent.get("link")

        group_links = set()
        for name in group_joint_names:
            joint = joint_elements.get(name)
            if joint is not None:
                child = joint.find("child")
                if child is not None:
                    group_links.add(child.get("link"))
        for link in group.findall("link"):
            group_links.add(link.get("name"))

        cursor = TCP_LINK
        tcp_in_group = cursor in group_links
        visited = set()
        while cursor in child_to_parent and cursor not in visited:
            visited.add(cursor)
            cursor = child_to_parent[cursor]
            if cursor in group_links:
                tcp_in_group = True
                break
        if not tcp_in_group:
            raise OptimizerError(
                f"{TCP_LINK} exists in the URDF but is not connected as the end effector of group {GROUP_NAME}. "
                "Check the MoveIt robot model configuration."
            )

        self.get_logger().info(
            f"MoveIt model validated: {GROUP_NAME}, TCP={TCP_LINK}, "
            f"{len(limits)} joints"
        )
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            self.get_logger().info(
                f"  {name}: [{lower:.4f}, {upper:.4f}] rad"
            )
        return limits

    def wait_for_inputs(self):
        if not self.ik_client.wait_for_service(timeout_sec=10.0):
            raise OptimizerError("The /compute_ik service is unavailable.")

        self.get_logger().info("Waiting for current joint states on /joint_states.")
        for _ in range(100):
            if self.current_joint_state is not None:
                return
            rclpy.spin_once(self, timeout_sec=0.1)
        raise OptimizerError(
            "Failed to receive all seven left-arm joint states from /joint_states."
        )

    def build_seed_state(self, arm_seed):
        if self.current_joint_state is None:
            raise OptimizerError("Current joint state is unavailable.")
        names = list(self.current_joint_state.keys())
        positions = [self.current_joint_state[name] for name in names]
        state_map = dict(zip(names, positions))
        state_map.update(arm_seed)

        msg = JointState()
        msg.header = self.current_joint_state_msg.header
        msg.name = list(state_map.keys())
        msg.position = [state_map[name] for name in msg.name]
        return msg

    def request_ik(self, waypoint, seed, limits):
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = GROUP_NAME
        ik.ik_link_name = TCP_LINK
        ik.pose_stamped = PoseStamped()
        ik.pose_stamped.header.frame_id = self.args.frame
        ik.pose_stamped.header.stamp = self.get_clock().now().to_msg()

        p = waypoint["pose"]["position"]
        q = waypoint["pose"]["orientation"]
        ik.pose_stamped.pose.position.x = p[0]
        ik.pose_stamped.pose.position.y = p[1]
        ik.pose_stamped.pose.position.z = p[2]
        ik.pose_stamped.pose.orientation.x = q[0]
        ik.pose_stamped.pose.orientation.y = q[1]
        ik.pose_stamped.pose.orientation.z = q[2]
        ik.pose_stamped.pose.orientation.w = q[3]

        ik.robot_state.joint_state = self.build_seed_state(seed)
        ik.robot_state.is_diff = True
        ik.avoid_collisions = True
        # moveit_msgs/PositionIKRequest in ROS 2 Humble has no `attempts` field.
        # Candidate diversity is generated by this optimizer through distinct seed states.
        timeout = max(0.001, float(self.args.ik_timeout))
        ik.timeout = Duration(
            sec=int(timeout),
            nanosec=int((timeout - int(timeout)) * 1_000_000_000),
        )

        future = self.ik_client.call_async(request)
        response = self.spin_until(
            future, max(1.0, timeout + 1.0), "/compute_ik"
        )
        if response.error_code.val != 1:
            return None

        solution = {}
        joint_state = response.solution.joint_state
        for index, name in enumerate(joint_state.name):
            if index < len(joint_state.position):
                solution[name] = float(joint_state.position[index])

        if not all(name in solution for name in JOINT_NAMES):
            return None

        q_values = {name: solution[name] for name in JOINT_NAMES}
        margin = self.minimum_margin(q_values, limits)
        if margin < self.args.limit_margin_deg * math.pi / 180.0:
            return None
        return q_values

    @staticmethod
    def minimum_margin(q_values, limits):
        margins = []
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            value = q_values[name]
            margins.append(min(value - lower, upper - value))
        return min(margins)

    def make_seeds(self, parents, limits, sample_count, rng):
        seeds = []
        for parent in parents:
            if len(seeds) >= sample_count:
                break
            seeds.append(dict(parent))

        while len(seeds) < sample_count:
            parent = parents[len(seeds) % len(parents)]
            seed = dict(parent)
            amplitude = (0.18, 0.32, 0.48)[len(seeds) % 3]
            for name in JOINT_NAMES:
                lower, upper = limits[name]
                value = seed[name] + rng.uniform(-amplitude, amplitude)
                seed[name] = min(upper, max(lower, value))
            seeds.append(seed)
        return seeds

    def local_limit_cost(self, q_values, limits):
        cost = 0.0
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            span = upper - lower
            margin = min(q_values[name] - lower, upper - q_values[name])
            normalized_margin = max(0.0, margin / span)
            cost += 0.002 / max(normalized_margin, 0.005)
        return cost

    def transition_cost(self, previous, current, limits):
        cost = 0.0
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            span = upper - lower
            delta = (current[name] - previous[name]) / span
            weight = self.args.elbow_weight if name == self.args.elbow_joint else 1.0
            cost += weight * delta * delta
        return 100.0 * cost

    @staticmethod
    def maximum_joint_step(previous, current):
        changes = {
            name: abs(current[name] - previous[name])
            for name in JOINT_NAMES
        }
        joint_name = max(changes, key=changes.get)
        return changes[joint_name], joint_name

    def optimize_group(self, group_id, waypoints, limits, start_state):
        beam = []
        layers = []
        rng = random.Random(self.args.random_seed + len(group_id))

        for point_index, waypoint in enumerate(waypoints):
            if point_index == 0:
                parents = [start_state]
            else:
                parents = [item["q"] for item in beam]

            seeds = self.make_seeds(
                parents, limits, self.args.samples, rng
            )
            candidates = []
            step_rejections = 0
            best_rejected_step = None
            max_step_rad = math.radians(self.args.max_joint_step_deg)

            for seed in seeds:
                q_values = self.request_ik(waypoint, seed, limits)
                if q_values is None:
                    continue

                if any(
                    max(abs(q_values[name] - old["q"][name]) for name in JOINT_NAMES)
                    < self.args.duplicate_threshold
                    for old in candidates
                ):
                    continue

                if point_index == 0:
                    parent_index = -1
                    cost = (
                        self.transition_cost(start_state, q_values, limits)
                        + self.local_limit_cost(q_values, limits)
                    )
                else:
                    feasible_parents = []
                    for index, item in enumerate(beam):
                        step_rad, step_joint = self.maximum_joint_step(
                            item["q"], q_values
                        )
                        if step_rad <= max_step_rad:
                            feasible_parents.append((
                                index,
                                item["cost"] + self.transition_cost(
                                    item["q"], q_values, limits
                                ),
                            ))
                        else:
                            step_rejections += 1
                            if (
                                best_rejected_step is None
                                or step_rad < best_rejected_step[0]
                            ):
                                best_rejected_step = (
                                    step_rad, step_joint
                                )

                    if not feasible_parents:
                        continue

                    parent_index, parent_cost = min(
                        feasible_parents, key=lambda item: item[1]
                    )
                    cost = parent_cost + self.local_limit_cost(q_values, limits)

                candidates.append({
                    "q": q_values,
                    "cost": cost,
                    "parent": parent_index,
                })

            if not candidates:
                if step_rejections and best_rejected_step is not None:
                    best_deg = math.degrees(best_rejected_step[0])
                    joint_name = best_rejected_step[1]
                    reason = (
                        f"No connection satisfies the maximum joint-step limit between adjacent CSV waypoints "
                        f"of {self.args.max_joint_step_deg:.1f}°. "
                        f"The nearest candidate still requires {best_deg:.2f}° on {joint_name}. "
                        "Review TCP waypoint spacing and orientation in this segment."
                    )
                else:
                    reason = (
                        "No IK solution satisfies collision and joint-limit margin constraints."
                    )
                raise OptimizerError(
                    f"group_id={group_id}, CSV row {waypoint['source_row']}: "
                    f"{reason} No output files will be generated."
                )

            candidates.sort(key=lambda item: item["cost"])
            beam = candidates[:self.args.beam_width]
            layers.append(beam)
            self.get_logger().info(
                f"group {group_id}: waypoint {point_index + 1}/{len(waypoints)}, "
                f"{len(candidates)} IK candidates, {len(beam)} retained"
            )

        selected = []
        selected_index = 0
        for layer in reversed(layers):
            item = layer[selected_index]
            selected.append(item)
            selected_index = item["parent"]
        selected.reverse()
        return selected

    def run_optimizer(self, input_file, output_file, report_file):
        fieldnames, original_rows = parse_csv(input_file)
        rows, inserted_waypoints = refine_waypoints(
            original_rows, fieldnames, self.args
        )
        groups = contiguous_groups(rows)
        limits = self.load_runtime_model()
        self.wait_for_inputs()

        current = {
            name: self.current_joint_state[name] for name in JOINT_NAMES
        }
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            if not lower <= current[name] <= upper:
                raise OptimizerError(
                    f"Current {name}={current[name]:.4f} rad is outside the URDF limits."
                )

        self.get_logger().info(
            "Note: This program does not move the robot. "
            "It only computes IK and saves CSV files."
        )
        self.get_logger().info(
            f"{len(original_rows)} original waypoints → {len(rows)} after interpolation "
            f"({len(inserted_waypoints)} intermediate waypoints), "
            f"{len(groups)} groups, up to {self.args.samples} IK attempts per waypoint"
        )

        selected_by_index = {}
        group_reports = []
        for group_id, waypoints in groups:
            selected = self.optimize_group(
                group_id, waypoints, limits, current
            )
            for waypoint, item in zip(waypoints, selected):
                q_values = item["q"]
                margin = self.minimum_margin(q_values, limits)
                selected_by_index[waypoint["optimizer_index"]] = {
                    "q": q_values,
                    "cost": item["cost"],
                    "margin_rad": margin,
                }
            group_reports.append({
                "group_id": group_id,
                "waypoints": len(waypoints),
                "total_cost": selected[-1]["cost"],
                "minimum_joint_margin_deg": min(
                    self.minimum_margin(item["q"], limits) * 180.0 / math.pi
                    for item in selected
                ),
            })

        output_fields = list(fieldnames)
        for name in JOINT_NAMES:
            column = name + "_rad"
            if column not in output_fields:
                output_fields.append(column)
        output_fields.extend([
            "optimizer_cost",
            "minimum_joint_margin_deg",
            "optimizer_source_csv_row",
            "optimizer_source_csv_row_end",
            "optimizer_interpolated",
        ])

        output_rows = []
        for waypoint in rows:
            result = selected_by_index[waypoint["optimizer_index"]]
            out = dict(waypoint["raw"])
            for name in JOINT_NAMES:
                out[name + "_rad"] = f"{result['q'][name]:.9f}"
            out["optimizer_cost"] = f"{result['cost']:.9f}"
            out["minimum_joint_margin_deg"] = (
                f"{result['margin_rad'] * 180.0 / math.pi:.6f}"
            )
            out["optimizer_source_csv_row"] = str(waypoint["source_row"])
            out["optimizer_source_csv_row_end"] = str(
                waypoint["source_row_end"]
            )
            out["optimizer_interpolated"] = (
                "true" if waypoint["interpolated"] else "false"
            )
            output_rows.append(out)

        report = {
            "program": "openarmx_trajectory_optimizer",
            "version": 1,
            "input_csv": os.path.abspath(input_file),
            "output_csv": os.path.abspath(output_file),
            "group_name": GROUP_NAME,
            "tcp_link": TCP_LINK,
            "reference_frame": self.args.frame,
            "original_waypoint_count": len(original_rows),
            "optimized_waypoint_count_after_interpolation": len(rows),
            "inserted_intermediate_waypoint_count": len(inserted_waypoints),
            "interpolated_segments": inserted_waypoints,
            "tcp_interpolation": {
                "maximum_translation_step_mm": self.args.max_tcp_step_mm,
                "maximum_orientation_step_deg": self.args.max_tcp_rotation_step_deg,
                "position_method": "linear",
                "orientation_method": "quaternion_slerp",
                "group_boundaries_interpolated": False,
            },
            "group_segments": group_reports,
            "joint_limits_from_runtime_moveit_urdf_rad": {
                name: {"lower": limits[name][0], "upper": limits[name][1]}
                for name in JOINT_NAMES
            },
            "settings": {
                "ik_samples_per_waypoint": self.args.samples,
                "beam_width": self.args.beam_width,
                "ik_request_timeout_sec": self.args.ik_timeout,
                "limit_margin_deg": self.args.limit_margin_deg,
                "max_joint_step_deg_between_waypoints": self.args.max_joint_step_deg,
                "elbow_joint_smoothness_weight": self.args.elbow_weight,
                "elbow_joint": self.args.elbow_joint,
                "collision_check_requested": True,
            },
            "important_limits": [
                "CSV t values are preserved only as ordering information and are not interpreted as time or velocity.",
                "Intermediate TCP waypoints are generated using linear position interpolation and quaternion SLERP within each group_id.",
                "Interpolated t values preserve waypoint order and are not interpreted as time or velocity.",
                "Each joint change between adjacent optimized waypoints is limited to the configured maximum angle.",
                "Interpolation only densifies the TCP path; it does not guarantee physical velocity, acceleration, or jerk limits.",
                "This version selects a joint path only; it does not perform time, velocity, acceleration, or jerk parameterization.",
                "The KDL plugin internal timeout is controlled by MoveIt configuration. "
                "The IK request timeout does not override or extend the plugin timeout.",
                "Jacobian singularity metrics are not computed directly from the IK service.",
                "The existing openarmx_csv_tcp_path.py reads TCP poses only and does not read joint columns, "
                "so additional integration is required to use these joint solutions in the existing executor.",
            ],
            "robot_motion_command_sent": False,
        }

        for path in (output_file, report_file):
            if os.path.exists(path):
                raise OptimizerError(
                    f"Output file already exists; it will not be overwritten to protect the original: {path}"
                )

        # Exclusive creation prevents accidental overwrite of any existing file.
        created = []
        try:
            fd = os.open(output_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            created.append(output_file)
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=output_fields)
                writer.writeheader()
                writer.writerows(output_rows)

            fd = os.open(report_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            created.append(report_file)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except Exception:
            for path in created:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise

        self.get_logger().info("==============================================")
        self.get_logger().info("CSV trajectory optimization completed.")
        self.get_logger().info(f"Optimized CSV: {output_file}")
        self.get_logger().info(f"Validation report: {report_file}")
        self.get_logger().info("No robot motion commands were sent.")
        self.get_logger().info("==============================================")


def main():
    parser = argparse.ArgumentParser(
        description="OpenArmX standalone CSV joint-path optimizer (no robot motion)."
    )
    parser.add_argument("--csv", required=True, help="Input TCP CSV file")
    parser.add_argument("--output", default=None, help="Output optimized CSV file")
    parser.add_argument("--report", default=None, help="JSON validation report")
    parser.add_argument("--frame", default=BASE_FRAME, help="Reference frame for CSV TCP poses")
    parser.add_argument("--samples", type=int, default=24,
                        help="Number of IK seed attempts per waypoint")
    parser.add_argument("--beam-width", type=int, default=8,
                        help="Beam width for full-path optimization")
    parser.add_argument("--ik-timeout", type=float, default=0.05,
                        help="IK request timeout in seconds (does not override the KDL internal setting)")
    parser.add_argument("--limit-margin-deg", type=float, default=1.0,
                        help="Minimum safety margin from joint limits")
    parser.add_argument("--max-joint-step-deg", type=float, default=25.0,
                        help="Maximum per-joint change between adjacent optimized waypoints")
    parser.add_argument("--max-tcp-step-mm", type=float, default=20.0,
                        help="Maximum TCP position spacing for automatic waypoint insertion (mm)")
    parser.add_argument("--max-tcp-rotation-step-deg", type=float, default=5.0,
                        help="Maximum TCP orientation change for automatic waypoint insertion (degrees)")
    parser.add_argument("--elbow-joint", default=ELBOW_JOINT,
                        choices=JOINT_NAMES, help="Joint used for elbow-posture continuity weighting")
    parser.add_argument("--elbow-weight", type=float, default=1.5,
                        help="Additional weight for elbow-joint changes")
    parser.add_argument("--duplicate-threshold", type=float, default=0.025,
                        help="Maximum joint difference for treating IK candidates as duplicates (rad)")
    parser.add_argument("--random-seed", type=int, default=20261203)
    args = parser.parse_args()

    if args.samples < 1 or args.beam_width < 1:
        parser.error("--samples and --beam-width must both be at least 1.")
    if (
        args.ik_timeout <= 0
        or args.limit_margin_deg < 0
        or args.elbow_weight < 0
        or not 0 < args.max_joint_step_deg <= 180
        or args.max_tcp_step_mm <= 0
        or not 0 < args.max_tcp_rotation_step_deg <= 180
    ):
        parser.error(
            "timeout must be positive; limit margin and elbow weight must be non-negative; "
            "max joint step and TCP interpolation spacing must be positive."
        )

    input_file = os.path.abspath(os.path.expanduser(args.csv))
    stem, _ = os.path.splitext(input_file)
    output_file = os.path.abspath(os.path.expanduser(
        args.output or (stem + "_optimized.csv")
    ))
    report_file = os.path.abspath(os.path.expanduser(
        args.report or (stem + "_optimized_report.json")
    ))

    if input_file in (output_file, report_file) or output_file == report_file:
        parser.error("The input CSV, optimized CSV, and report paths must be different.")

    rclpy.init()
    node = None
    try:
        node = OpenArmXTrajectoryOptimizer(args)
        node.run_optimizer(input_file, output_file, report_file)
    except (OptimizerError, OSError, ValueError) as error:
        print(f"[OPTIMIZER ERROR] {error}", file=sys.stderr)
        return_code = 2
    except KeyboardInterrupt:
        print("[OPTIMIZER] Interrupted by user. No robot motion commands were sent.")
        return_code = 130
    except Exception as error:
        print(f"[OPTIMIZER UNEXPECTED ERROR] {error}", file=sys.stderr)
        raise
    else:
        return_code = 0
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return return_code


if __name__ == "__main__":
    sys.exit(main())
