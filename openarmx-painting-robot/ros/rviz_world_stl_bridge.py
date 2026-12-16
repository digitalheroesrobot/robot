#!/usr/bin/env python3
"""Publish a standalone STL marker to the three-robot RViz instance."""

import json
import math
import sys

import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


def rotation_matrix_to_quaternion(m):
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s,
             (m[1][0] - m[0][1]) / s, 0.25 * s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        q = (0.25 * s, (m[0][1] + m[1][0]) / s,
             (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        q = ((m[0][1] + m[1][0]) / s, 0.25 * s,
             (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        q = ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s,
             0.25 * s, (m[1][0] - m[0][1]) / s)
    norm = math.sqrt(sum(value * value for value in q))
    return tuple(value / norm for value in q)


class WorldStlMarkerBridge(Node):
    def __init__(self):
        super().__init__("painting_world_stl_rviz_bridge")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(
            MarkerArray, "/paint_visualization", qos
        )
        self.get_logger().info("Ready for World STL visualization updates.")

    def update(self, data):
        resource = str(data["mesh_resource"])
        position = [float(v) for v in data["position"]]
        rotation = [[float(v) for v in row] for row in data["rotation"]]
        if len(position) != 3 or len(rotation) != 3 or any(len(row) != 3 for row in rotation):
            raise ValueError("Invalid World STL transform dimensions.")
        values = position + [v for row in rotation for v in row]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("World STL transform contains non-finite values.")

        marker = Marker()
        marker.header.frame_id = "world"
        marker.ns = "painting_world_stl_object"
        marker.id = 0
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.mesh_resource = resource
        marker.mesh_use_embedded_materials = False
        marker.pose = Pose()
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
        (
            marker.pose.orientation.x,
            marker.pose.orientation.y,
            marker.pose.orientation.z,
            marker.pose.orientation.w,
        ) = rotation_matrix_to_quaternion(rotation)
        # pump_A.STL stores mesh coordinates in millimeters; ROS world poses use meters.
        # Apply unit conversion to the RViz mesh only, without changing its pose.
        marker.scale.x = marker.scale.y = marker.scale.z = 0.001
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.15, 0.75, 0.95, 1.0
        array = MarkerArray()
        array.markers.append(marker)
        self.publisher.publish(array)
        self.get_logger().info(
            "Published World STL marker: "
            f"topic=/paint_visualization namespace={marker.ns} "
            f"mesh={resource} position={position} "
            f"rviz_subscribers={self.publisher.get_subscription_count()}"
        )


def main():
    rclpy.init()
    node = WorldStlMarkerBridge()
    node.get_logger().info("World STL bridge process started; waiting for JSON commands on stdin.")
    try:
        for line in sys.stdin:
            if line.strip():
                try:
                    node.update(json.loads(line))
                except Exception as error:
                    node.get_logger().error(f"World STL marker update failed: {error}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
