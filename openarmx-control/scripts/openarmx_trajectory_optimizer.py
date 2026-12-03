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
BASE_FRAME = "world"
ELBOW_JOINT = "openarmx_left_joint4"
REQUIRED_COLUMNS = ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")


class OptimizerError(RuntimeError):
    pass


def finite_float(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise OptimizerError(f"{label}: 숫자로 해석할 수 없습니다: {value!r}")
    if not math.isfinite(result):
        raise OptimizerError(f"{label}: 유한한 숫자가 아닙니다: {value!r}")
    return result


def normalize_quaternion(values, label):
    norm = math.sqrt(sum(v * v for v in values))
    if norm < 1.0e-12:
        raise OptimizerError(f"{label}: quaternion norm이 0입니다.")
    return tuple(v / norm for v in values)


def parse_csv(filename):
    if not os.path.isfile(filename):
        raise OptimizerError(f"입력 CSV가 없습니다: {filename}")

    rows = []
    with open(filename, "r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise OptimizerError("CSV 헤더가 없습니다.")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise OptimizerError("필수 CSV 열이 없습니다: " + ", ".join(missing))

        fieldnames = list(reader.fieldnames)
        for row_number, row in enumerate(reader, start=2):
            group_id = (row.get("group_id") or "").strip()
            if not group_id:
                raise OptimizerError(f"CSV {row_number}행: group_id가 비었습니다.")

            values = {
                key: finite_float(row.get(key), f"CSV {row_number}행 {key}")
                for key in ("t", "x", "y", "z", "qx", "qy", "qz", "qw")
            }
            q = normalize_quaternion(
                (values["qx"], values["qy"], values["qz"], values["qw"]),
                f"CSV {row_number}행 quaternion",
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
        raise OptimizerError("CSV에 궤도점이 없습니다.")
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
            raise OptimizerError(f"{description}: {timeout:.1f}초 안에 응답하지 않았습니다.")
        result = future.result()
        if result is None:
            raise OptimizerError(f"{description}: 응답이 비었습니다.")
        return result

    def get_parameters(self, node_name, names, required=True):
        service_name = node_name.rstrip("/") + "/get_parameters"
        client = self.parameter_clients.get(service_name)
        if client is None:
            client = self.create_client(GetParameters, service_name)
            self.parameter_clients[service_name] = client

        if not client.wait_for_service(timeout_sec=3.0):
            if required:
                raise OptimizerError(f"{service_name} 서비스를 찾을 수 없습니다.")
            return None

        request = GetParameters.Request()
        request.names = list(names)
        response = self.spin_until(
            client.call_async(request), 5.0, service_name
        )
        if len(response.values) != len(names):
            if required:
                raise OptimizerError(f"{service_name}: 파라미터 응답 개수가 맞지 않습니다.")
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
                "/move_group에서 robot_description 또는 "
                "robot_description_semantic을 읽지 못했습니다."
            )

        try:
            urdf = ET.fromstring(urdf_text)
            srdf = ET.fromstring(srdf_text)
        except ET.ParseError as error:
            raise OptimizerError(f"MoveIt 로봇 모델 XML 해석 실패: {error}")

        links = {link.get("name") for link in urdf.findall("link")}
        if TCP_LINK not in links:
            raise OptimizerError(
                f"현재 MoveIt robot_description에 {TCP_LINK} 프레임이 없습니다. "
                "노즐용 Xacro가 MoveIt 모델에 반영되었는지 먼저 확인해야 합니다."
            )
        if BASE_FRAME not in links:
            raise OptimizerError(
                f"현재 MoveIt robot_description에 기준 프레임 {BASE_FRAME}이 없습니다."
            )

        joint_elements = {
            joint.get("name"): joint for joint in urdf.findall("joint")
        }
        limits = {}
        for name in JOINT_NAMES:
            joint = joint_elements.get(name)
            if joint is None:
                raise OptimizerError(f"MoveIt URDF에 관절 {name}이 없습니다.")
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise OptimizerError(f"{name}: URDF에 유효한 위치 한계가 없습니다.")
            lower = finite_float(limit.get("lower"), name + " lower")
            upper = finite_float(limit.get("upper"), name + " upper")
            if lower >= upper:
                raise OptimizerError(f"{name}: URDF 관절 한계가 잘못되었습니다.")
            limits[name] = (lower, upper)

        group = next(
            (item for item in srdf.findall("group") if item.get("name") == GROUP_NAME),
            None,
        )
        if group is None:
            raise OptimizerError(f"MoveIt SRDF에 {GROUP_NAME} 그룹이 없습니다.")

        group_joint_names = {item.get("name") for item in group.findall("joint")}
        missing_group_joints = [name for name in JOINT_NAMES if name not in group_joint_names]
        if missing_group_joints:
            raise OptimizerError(
                "MoveIt left_arm 그룹에 다음 관절이 없습니다: "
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
                f"{TCP_LINK}은 URDF에는 있지만 {GROUP_NAME} 그룹의 끝점으로 "
                "연결되어 있지 않습니다."
            )

        self.get_logger().info(
            f"MoveIt 모델 확인: {GROUP_NAME}, TCP={TCP_LINK}, "
            f"관절 {len(limits)}개"
        )
        for name in JOINT_NAMES:
            lower, upper = limits[name]
            self.get_logger().info(
                f"  {name}: [{lower:.4f}, {upper:.4f}] rad"
            )
        return limits

    def wait_for_inputs(self):
        if not self.ik_client.wait_for_service(timeout_sec=10.0):
            raise OptimizerError("/compute_ik 서비스를 사용할 수 없습니다.")

        self.get_logger().info("/joint_states에서 현재 관절 상태를 기다립니다.")
        for _ in range(100):
            if self.current_joint_state is not None:
                return
            rclpy.spin_once(self, timeout_sec=0.1)
        raise OptimizerError(
            "/joint_states에서 왼팔 7개 관절 상태를 받지 못했습니다."
        )

    def build_seed_state(self, arm_seed):
        if self.current_joint_state is None:
            raise OptimizerError("현재 관절 상태가 없습니다.")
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
                        f"인접 CSV 점 사이의 최대 관절 변화 제한 "
                        f"{self.args.max_joint_step_deg:.1f}°를 만족하는 연결이 없습니다. "
                        f"가장 가까운 후보도 {joint_name}에서 {best_deg:.2f}°가 필요합니다. "
                        "해당 구간의 TCP 점 간격/자세를 별도로 검토해야 합니다."
                    )
                else:
                    reason = (
                        "충돌 및 관절 여유 한계를 만족하는 IK 해를 찾지 못했습니다."
                    )
                raise OptimizerError(
                    f"group_id={group_id}, CSV {waypoint['source_row']}행: "
                    f"{reason} 출력 파일은 생성하지 않습니다."
                )

            candidates.sort(key=lambda item: item["cost"])
            beam = candidates[:self.args.beam_width]
            layers.append(beam)
            self.get_logger().info(
                f"group {group_id}: waypoint {point_index + 1}/{len(waypoints)}, "
                f"IK 후보 {len(candidates)}개, 보존 {len(beam)}개"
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
                    f"현재 {name}={current[name]:.4f} rad가 URDF 한계를 벗어났습니다."
                )

        self.get_logger().info(
            "주의: 이 프로그램은 로봇을 움직이지 않습니다. "
            "IK 계산과 CSV 저장만 수행합니다."
        )
        self.get_logger().info(
            f"원본 {len(original_rows)}점 → 보간 후 {len(rows)}점 "
            f"(중간점 {len(inserted_waypoints)}개), "
            f"group 구간 {len(groups)}개, IK 시도 상한 {self.args.samples}회/점"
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
                "CSV t 값은 순서 정보로만 보존했으며 속도나 시간으로 해석하지 않았습니다.",
                "TCP 중간점은 같은 group_id 안에서 위치 선형 보간 및 quaternion SLERP로 생성했습니다.",
                "보간점의 t 값은 순서 보존용 보간값이며 시간이나 속도로 해석하지 않았습니다.",
                "인접 최적화 점 사이에서 각 관절의 변화량은 설정된 최대 각도 이하로 제한했습니다.",
                "보간은 TCP 경로를 세분화할 뿐, 물리적 속도/가속도/jerk 제한을 보증하지 않습니다.",
                "이 버전은 joint path 선택만 수행하며 시간/속도/가속도/jerk 매개화는 하지 않습니다.",
                "KDL 플러그인의 실제 내부 timeout은 MoveIt 설정값의 영향을 받습니다. "
                "IK 요청 timeout이 플러그인 설정을 강제로 늘리지는 않습니다.",
                "IK 서비스로부터 Jacobian 특이점 지표를 직접 계산하지 않았습니다.",
                "기존 openarmx_csv_tcp_path.py는 joint 열을 읽지 않고 TCP pose만 사용하므로, "
                "이 결과의 joint 해를 기존 실행기에 적용하려면 후속 통합 작업이 필요합니다.",
            ],
            "robot_motion_command_sent": False,
        }

        for path in (output_file, report_file):
            if os.path.exists(path):
                raise OptimizerError(
                    f"출력 파일이 이미 존재합니다. 원본 보호를 위해 덮어쓰지 않습니다: {path}"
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
        self.get_logger().info("CSV 궤도 최적화가 완료되었습니다.")
        self.get_logger().info(f"최적화 CSV: {output_file}")
        self.get_logger().info(f"검사 보고서: {report_file}")
        self.get_logger().info("로봇 구동 명령은 전송하지 않았습니다.")
        self.get_logger().info("==============================================")


def main():
    parser = argparse.ArgumentParser(
        description="OpenArmX standalone CSV joint-path optimizer (no robot motion)."
    )
    parser.add_argument("--csv", required=True, help="입력 TCP CSV")
    parser.add_argument("--output", default=None, help="출력 최적화 CSV")
    parser.add_argument("--report", default=None, help="JSON 검사 보고서")
    parser.add_argument("--frame", default=BASE_FRAME, help="CSV TCP pose 기준 프레임")
    parser.add_argument("--samples", type=int, default=24,
                        help="각 궤도점의 IK seed 시도 수")
    parser.add_argument("--beam-width", type=int, default=8,
                        help="전체 경로 최적화 beam 폭")
    parser.add_argument("--ik-timeout", type=float, default=0.05,
                        help="IK 요청 timeout 초 (KDL 내부 설정을 덮어쓰지 않음)")
    parser.add_argument("--limit-margin-deg", type=float, default=1.0,
                        help="관절 한계에서 확보할 최소 여유 각도")
    parser.add_argument("--max-joint-step-deg", type=float, default=25.0,
                        help="인접 최적화 궤도점 사이 각 관절의 최대 변화량")
    parser.add_argument("--max-tcp-step-mm", type=float, default=20.0,
                        help="자동 중간점 삽입을 위한 최대 TCP 위치 간격(mm)")
    parser.add_argument("--max-tcp-rotation-step-deg", type=float, default=5.0,
                        help="자동 중간점 삽입을 위한 최대 TCP 자세 변화량(도)")
    parser.add_argument("--elbow-joint", default=ELBOW_JOINT,
                        choices=JOINT_NAMES, help="팔꿈치 자세 연속성 가중 관절")
    parser.add_argument("--elbow-weight", type=float, default=1.5,
                        help="팔꿈치 관절 변화량 추가 가중치")
    parser.add_argument("--duplicate-threshold", type=float, default=0.025,
                        help="중복 IK 후보 판정 최대 관절 차이(rad)")
    parser.add_argument("--random-seed", type=int, default=20261203)
    args = parser.parse_args()

    if args.samples < 1 or args.beam_width < 1:
        parser.error("--samples와 --beam-width는 1 이상이어야 합니다.")
    if (
        args.ik_timeout <= 0
        or args.limit_margin_deg < 0
        or args.elbow_weight < 0
        or not 0 < args.max_joint_step_deg <= 180
        or args.max_tcp_step_mm <= 0
        or not 0 < args.max_tcp_rotation_step_deg <= 180
    ):
        parser.error(
            "timeout은 양수, limit margin/elbow weight는 음수일 수 없고 "
            "max joint step 및 TCP 보간 간격은 양수여야 합니다."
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
        parser.error("입력 CSV, 최적화 CSV, 보고서 경로는 서로 달라야 합니다.")

    rclpy.init()
    node = None
    try:
        node = OpenArmXTrajectoryOptimizer(args)
        node.run_optimizer(input_file, output_file, report_file)
    except (OptimizerError, OSError, ValueError) as error:
        print(f"[OPTIMIZER ERROR] {error}", file=sys.stderr)
        return_code = 2
    except KeyboardInterrupt:
        print("[OPTIMIZER] 사용자 중단. 로봇 구동 명령은 전송되지 않았습니다.")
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
