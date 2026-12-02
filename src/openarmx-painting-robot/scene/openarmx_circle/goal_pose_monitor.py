
#!/usr/bin/env python3

import rclpy
import math

from rclpy.node import Node
from visualization_msgs.msg import InteractiveMarkerFeedback


class EndEffectorPoseMonitor(Node):

    def __init__(self):
        super().__init__('end_effector_pose_monitor')

        self.subscription = self.create_subscription(
            InteractiveMarkerFeedback,
            '/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/feedback',
            self.feedback_callback,
            10
        )

        self.get_logger().info(
            'Waiting for MoveIt 2 Interactive Marker feedback...'
        )

    def feedback_callback(self, msg):

        # Only display when the mouse is released
        if msg.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return

        # Position
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z

        # Quaternion
        q = msg.pose.orientation

        qx = q.x
        qy = q.y
        qz = q.z
        qw = q.w

        # Quaternion to Roll, Pitch, Yaw
        roll = math.atan2(
            2.0 * (qw*qx + qy*qz),
            1.0 - 2.0 * (qx*qx + qy*qy)
        )

        sinp = 2.0 * (qw*qy - qz*qx)

        pitch = math.asin(
            max(-1.0, min(1.0, sinp))
        )

        yaw = math.atan2(
            2.0 * (qw*qz + qx*qy),
            1.0 - 2.0 * (qy*qy + qz*qz)
        )

        # Convert to degrees
        roll_deg = math.degrees(roll)
        pitch_deg = math.degrees(pitch)
        yaw_deg = math.degrees(yaw)

        print("\n")
        print("======================================")
        print("      FINAL END-EFFECTOR POSE")
        print("======================================")

        print(f"Marker Name : {msg.marker_name}")
        print(f"Frame       : {msg.header.frame_id}")

        print("\nPosition:")
        print(f"X           : {x:.4f} m")
        print(f"Y           : {y:.4f} m")
        print(f"Z           : {z:.4f} m")

        print("\nOrientation:")
        print(f"Roll        : {roll_deg:.2f} degrees")
        print(f"Pitch       : {pitch_deg:.2f} degrees")
        print(f"Yaw         : {yaw_deg:.2f} degrees")

        print("======================================\n")


def main(args=None):

    rclpy.init(args=args)

    node = EndEffectorPoseMonitor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

