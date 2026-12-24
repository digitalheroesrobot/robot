#!/usr/bin/env python3
"""Persistent Robot 2 KDL forward-kinematics batch solver."""

import json
import math
import traceback

import PyKDL
import rclpy
import xacro
from ament_index_python.packages import get_package_share_directory
from kdl_parser_py.urdf import treeFromUrdfModel
from rclpy.node import Node
from std_msgs.msg import String
from urdf_parser_py.urdf import URDF


BASE_FRAME = "openarmx_robot2_body_link0"
TCP_LINK = "openarmx_robot2_left_hand_tcp"
JOINT_NAMES = [f"openarmx_robot2_left_joint{index}" for index in range(1, 8)]
REQUEST_TOPIC = "/openarmx_fk_solver/robot2/request"
RESPONSE_TOPIC = "/openarmx_fk_solver/robot2/response"

WORLD_TRANSLATION = (0.3945, -0.5, 0.5)
WORLD_RPY = (0.0, 0.0, math.radians(60))


def build_robot_description():
    """Use the same Robot 2 Xacro model and launch mappings as MoveIt."""
    description_share = get_package_share_directory("openarmx_description")
    xacro_path = f"{description_share}/urdf/robot/robot2_v10_1.urdf.xacro"
    document = xacro.process_file(
        xacro_path,
        mappings={
            "can_interface": "can0",
            "use_fake_hardware": "false",
            "fake_sensor_commands": "false",
            "can_fd": "false",
            "control_mode": "mit",
        },
    )
    return document.toxml()


class Robot2KdlFkSolver(Node):
    def __init__(self):
        super().__init__("openarmx_robot2_kdl_fk_solver")
        robot = URDF.from_xml_string(build_robot_description())
        parsed, tree = treeFromUrdfModel(robot)
        if not parsed:
            raise RuntimeError("KDL could not parse the Robot 2 URDF.")

        self.chain = tree.getChain(BASE_FRAME, TCP_LINK)
        if self.chain.getNrOfJoints() != len(JOINT_NAMES):
            raise RuntimeError(
                f"Robot 2 KDL chain has {self.chain.getNrOfJoints()} joints; "
                f"expected {len(JOINT_NAMES)}."
            )

        chain_joint_names = []
        for index in range(self.chain.getNrOfSegments()):
            name = self.chain.getSegment(index).getJoint().getName()
            if name in JOINT_NAMES:
                chain_joint_names.append(name)
        if chain_joint_names != JOINT_NAMES:
            raise RuntimeError(
                "Robot 2 KDL joint order mismatch: "
                f"{chain_joint_names!r} != {JOINT_NAMES!r}"
            )

        self.fk_solver = PyKDL.ChainFkSolverPos_recursive(self.chain)
        self.request_sub = self.create_subscription(
            String, REQUEST_TOPIC, self._on_request, 10
        )
        self.response_pub = self.create_publisher(String, RESPONSE_TOPIC, 10)
        self.get_logger().info(
            "READY: Robot 2 KDL chain loaded from the MoveIt Xacro model; "
            f"{self.chain.getNrOfJoints()} joints, TCP={TCP_LINK}, "
            "output frame=world (static launch world pose)."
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

        world_transform = PyKDL.Frame(
            PyKDL.Rotation.RPY(*WORLD_RPY),
            PyKDL.Vector(*WORLD_TRANSLATION),
        )
        frame = world_transform * frame

        qx, qy, qz, qw = frame.M.GetQuaternion()
        return [
            float(frame.p[0]), float(frame.p[1]), float(frame.p[2]),
            float(qx), float(qy), float(qz), float(qw),
        ]

    def _on_request(self, message):
        try:
            request = json.loads(message.data)
            request_id = str(request["request_id"])
            rows = request["joint_positions"]
            if not isinstance(rows, list) or not rows:
                raise ValueError("joint_positions must be a non-empty list.")
            poses = [self._calculate_pose(row) for row in rows]
            response = {
                "request_id": request_id,
                "poses": poses,
                "count": len(poses),
            }
        except Exception as error:
            response = {
                "request_id": str(locals().get("request", {}).get("request_id", "")),
                "error": str(error),
                "traceback": traceback.format_exc(),
            }

        output = String()
        output.data = json.dumps(response, separators=(",", ":"))
        self.response_pub.publish(output)


def main():
    rclpy.init()
    node = None
    try:
        node = Robot2KdlFkSolver()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[ROBOT2_KDL_FK_SOLVER] FATAL: {error}", flush=True)
        traceback.print_exc()
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
