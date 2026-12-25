#!/usr/bin/env python3
"""Persistent Robot 1 KDL forward-kinematics batch solver."""

import json
import math
import time
import traceback

import PyKDL
import rclpy
import xacro
from ament_index_python.packages import get_package_share_directory
from kdl_parser_py.urdf import treeFromUrdfModel
from rclpy.node import Node
from openarmx_fk_interfaces.srv import ComputeFkBatch
from urdf_parser_py.urdf import URDF


BASE_FRAME = "openarmx_body_link0"
TCP_LINK = "openarmx_left_hand_tcp"
JOINT_NAMES = [f"openarmx_left_joint{index}" for index in range(1, 8)]
SERVICE_NAME = "/openarmx_fk_solver/robot1/compute_batch"


def build_robot_description():
    """Use the same Robot 1 Xacro model and launch mappings as MoveIt."""
    description_share = get_package_share_directory("openarmx_description")
    xacro_path = f"{description_share}/urdf/robot/v10.urdf.xacro"
    document = xacro.process_file(
        xacro_path,
        mappings={
            "arm_type": "v10",
            "bimanual": "true",
            "use_fake_hardware": "false",
            "ros2_control": "false",
            "can_fd": "false",
            "control_mode": "mit",
            "left_can_interface": "can1",
            "xyz": "0.940 0.655 0.800",
            "rpy": "0.0 0.0 3.141592653589793",
        },
    )
    return document.toxml()


class Robot1KdlFkSolver(Node):
    def __init__(self):
        super().__init__("openarmx_robot1_kdl_fk_solver")
        robot = URDF.from_xml_string(build_robot_description())
        parsed, tree = treeFromUrdfModel(robot)
        if not parsed:
            raise RuntimeError("KDL could not parse the Robot 1 URDF.")

        self.chain = tree.getChain(BASE_FRAME, TCP_LINK)
        if self.chain.getNrOfJoints() != len(JOINT_NAMES):
            raise RuntimeError(
                f"Robot 1 KDL chain has {self.chain.getNrOfJoints()} joints; "
                f"expected {len(JOINT_NAMES)}."
            )

        chain_joint_names = []
        for index in range(self.chain.getNrOfSegments()):
            name = self.chain.getSegment(index).getJoint().getName()
            if name in JOINT_NAMES:
                chain_joint_names.append(name)
        if chain_joint_names != JOINT_NAMES:
            raise RuntimeError(
                "Robot 1 KDL joint order mismatch: "
                f"{chain_joint_names!r} != {JOINT_NAMES!r}"
            )

        self.fk_solver = PyKDL.ChainFkSolverPos_recursive(self.chain)
        self.fk_service = self.create_service(
            ComputeFkBatch, SERVICE_NAME, self._on_compute_fk_batch
        )
        self.get_logger().info(
            "READY: Robot 1 KDL chain loaded from the MoveIt Xacro model; "
            f"{self.chain.getNrOfJoints()} joints, TCP={TCP_LINK}."
        )

    def _calculate_pose(self, positions):
        if not isinstance(positions, list) or len(positions) != len(JOINT_NAMES):
            raise ValueError("Each FK row must contain exactly seven joint values.")
        values = [float(value) for value in positions]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("FK row contains a non-finite joint value.")

        joints = PyKDL.JntArray(len(JOINT_NAMES))
        for index, value in enumerate(values):
            joints[index] = value

        frame = PyKDL.Frame()
        result = self.fk_solver.JntToCart(joints, frame)
        if result < 0:
            raise RuntimeError(f"KDL FK failed with status {result}.")

        qx, qy, qz, qw = frame.M.GetQuaternion()
        return [
            float(frame.p[0]), float(frame.p[1]), float(frame.p[2]),
            float(qx), float(qy), float(qz), float(qw),
        ]

    def _on_compute_fk_batch(self, request, response):
        request_started_at = time.monotonic()
        request_id = request.request_id or "unknown"
        attempt = int(request.attempt)
        stage = "request validation"
        try:
            flat_positions = list(request.joint_positions)
            if not flat_positions or len(flat_positions) % len(JOINT_NAMES) != 0:
                raise ValueError(
                    "joint_positions must contain a non-empty multiple of seven values."
                )
            rows = [
                flat_positions[index:index + len(JOINT_NAMES)]
                for index in range(0, len(flat_positions), len(JOINT_NAMES))
            ]
            self.get_logger().info(
                f"SERVICE_REQUEST_RECEIVED: request_id={request_id} "
                f"attempt={attempt} waypoints={len(rows)} "
                f"joint_values={len(flat_positions)}."
            )

            stage = "FK calculation"
            fk_started_at = time.monotonic()
            poses = [self._calculate_pose(row) for row in rows]
            fk_elapsed_ms = (time.monotonic() - fk_started_at) * 1000.0
            response.request_id = request_id
            response.count = len(poses)
            response.poses = [value for pose in poses for value in pose]
            response.error = ""
            self.get_logger().info(
                f"FK_COMPLETED: request_id={request_id} attempt={attempt} "
                f"poses={len(poses)} elapsed_ms={fk_elapsed_ms:.2f} "
                f"ms_per_waypoint={fk_elapsed_ms / len(poses):.3f}."
            )
        except Exception as error:
            elapsed_ms = (time.monotonic() - request_started_at) * 1000.0
            response.request_id = request_id
            response.count = 0
            response.poses = []
            response.error = str(error)
            self.get_logger().error(
                f"SERVICE_REQUEST_FAILED: request_id={request_id} "
                f"attempt={attempt} stage={stage} elapsed_ms={elapsed_ms:.2f} "
                f"error={error}\n{traceback.format_exc()}"
            )

        total_elapsed_ms = (time.monotonic() - request_started_at) * 1000.0
        self.get_logger().info(
            f"SERVICE_RESPONSE_READY: request_id={request_id} attempt={attempt} "
            f"poses={response.count} response_values={len(response.poses)} "
            f"total_elapsed_ms={total_elapsed_ms:.2f}."
        )
        return response

def main():
    rclpy.init()
    node = None
    try:
        node = Robot1KdlFkSolver()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[ROBOT1_KDL_FK_SOLVER] FATAL: {error}", flush=True)
        traceback.print_exc()
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
