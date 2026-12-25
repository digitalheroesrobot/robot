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
from std_msgs.msg import String
from urdf_parser_py.urdf import URDF


BASE_FRAME = "openarmx_body_link0"
TCP_LINK = "openarmx_left_hand_tcp"
JOINT_NAMES = [f"openarmx_left_joint{index}" for index in range(1, 8)]
REQUEST_TOPIC = "/openarmx_fk_solver/robot1/request"
RESPONSE_TOPIC = "/openarmx_fk_solver/robot1/response"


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
        self.request_sub = self.create_subscription(
            String, REQUEST_TOPIC, self._on_request, 10
        )
        self.response_pub = self.create_publisher(String, RESPONSE_TOPIC, 10)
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

    def _on_request(self, message):
        request_started_at = time.monotonic()
        request_id = "unknown"
        stage = "request parsing"
        try:
            request = json.loads(message.data)
            request_id = str(request["request_id"])
            rows = request["joint_positions"]
            if not isinstance(rows, list) or not rows:
                raise ValueError("joint_positions must be a non-empty list.")

            payload_bytes = len(message.data.encode("utf-8"))
            self.get_logger().info(
                f"REQUEST_RECEIVED: request_id={request_id} "
                f"waypoints={len(rows)} payload_bytes={payload_bytes}."
            )

            stage = "FK calculation"
            fk_started_at = time.monotonic()
            self.get_logger().info(
                f"FK_STARTED: request_id={request_id} waypoints={len(rows)}."
            )
            poses = [self._calculate_pose(row) for row in rows]
            fk_elapsed_ms = (time.monotonic() - fk_started_at) * 1000.0
            self.get_logger().info(
                f"FK_COMPLETED: request_id={request_id} poses={len(poses)} "
                f"elapsed_ms={fk_elapsed_ms:.2f} "
                f"ms_per_waypoint={fk_elapsed_ms / len(poses):.3f}."
            )
            response = {
                "request_id": request_id,
                "poses": poses,
                "count": len(poses),
            }
        except Exception as error:
            elapsed_ms = (time.monotonic() - request_started_at) * 1000.0
            self.get_logger().error(
                f"REQUEST_FAILED: request_id={request_id} stage={stage} "
                f"elapsed_ms={elapsed_ms:.2f} error={error}\n"
                f"{traceback.format_exc()}"
            )
            response = {
                "request_id": str(
                    locals().get("request", {}).get("request_id", "")
                ),
                "error": str(error),
                "traceback": traceback.format_exc(),
            }

        output = String()
        output.data = json.dumps(response, separators=(",", ":"))
        response_bytes = len(output.data.encode("utf-8"))
        try:
            self.response_pub.publish(output)
            total_elapsed_ms = (time.monotonic() - request_started_at) * 1000.0
            self.get_logger().info(
                f"RESPONSE_PUBLISHED: request_id={request_id} "
                f"poses={response.get('count', 0)} "
                f"response_bytes={response_bytes} "
                f"total_elapsed_ms={total_elapsed_ms:.2f}."
            )
        except Exception as error:
            self.get_logger().error(
                f"RESPONSE_PUBLISH_FAILED: request_id={request_id} "
                f"response_bytes={response_bytes} error={error}\n"
                f"{traceback.format_exc()}"
            )
            raise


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
