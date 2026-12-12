#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


class WorldWallVisualizer(Node):
    def __init__(self):
        super().__init__("world_wall_visualizer")

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(
            MarkerArray,
            "/environment_visualization",
            qos,
        )

        marker = Marker()
        marker.header.frame_id = "world"
        marker.ns = "environment_wall"
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = 2.55
        marker.pose.position.y = 0.75
        marker.pose.position.z = 1.10
        marker.pose.orientation.w = 1.0
        marker.scale.x = 5.10
        marker.scale.y = 0.05
        marker.scale.z = 2.20
        marker.color.r = 0.72
        marker.color.g = 0.76
        marker.color.b = 0.82
        marker.color.a = 0.45

        message = MarkerArray()
        message.markers.append(marker)
        self.marker = marker
        self.message = message
        self.publish_wall()
        self.timer = self.create_timer(0.5, self.publish_wall)
        self.get_logger().info(
            "World wall visualization active: "
            "frame=world, center=(2.55, 0.75, 1.10), "
            "size=(5.10, 0.05, 2.20). Visualization only."
        )

    def publish_wall(self):
        self.marker.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(self.message)


def main():
    rclpy.init()
    node = WorldWallVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
