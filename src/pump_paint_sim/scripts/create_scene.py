
#!/usr/bin/env python3

from pathlib import Path

import rclpy
import trimesh

from rclpy.node import Node

from moveit_msgs.srv import ApplyPlanningScene
from moveit_msgs.msg import PlanningScene, CollisionObject

from shape_msgs.msg import Mesh, MeshTriangle

from geometry_msgs.msg import Pose, Point
from scipy.spatial.transform import Rotation


# Directory containing the current create_scene.py file
SCRIPT_DIR = Path(__file__).resolve().parent
MESH_DIR = SCRIPT_DIR.parent / "meshes"

# Coordinate system used by the current code
PLANNING_FRAME = "openarmx_body_link0"


def load_stl(filename, center=False, scale=1.0):

    filename = Path(filename)

    if not filename.is_absolute():
        filename = MESH_DIR / filename

    if not filename.exists():
        raise FileNotFoundError(f"STL file not found: {filename}")

    model = trimesh.load(str(filename), force="mesh")

    if model.is_empty:
        raise ValueError(f"Empty STL mesh: {filename}")

    model.apply_scale(scale)

    if center:
        model.apply_translation(
            -model.bounding_box.centroid
        )

    mesh_msg = Mesh()

    for vertex in model.vertices:
        p = Point()
        p.x = float(vertex[0])
        p.y = float(vertex[1])
        p.z = float(vertex[2])
        mesh_msg.vertices.append(p)

    for face in model.faces:
        triangle = MeshTriangle()
        triangle.vertex_indices = [
            int(face[0]),
            int(face[1]),
            int(face[2])
        ]
        mesh_msg.triangles.append(triangle)

    print(f"[INFO] Loaded: {filename}")
    print(f"[INFO] Mesh extents (m): {model.extents}")

    return mesh_msg


def make_pose(x, y, z, roll=0, pitch=0, yaw=0):

    pose = Pose()

    pose.position.x = float(x)
    pose.position.y = float(y)
    pose.position.z = float(z)

    q = Rotation.from_euler(
        "xyz",
        [roll, pitch, yaw],
        degrees=True
    ).as_quat()

    pose.orientation.x = float(q[0])
    pose.orientation.y = float(q[1])
    pose.orientation.z = float(q[2])
    pose.orientation.w = float(q[3])

    return pose


class SceneApplier(Node):

    def __init__(self):
        super().__init__("pump_scene_applier")

        self.client = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

    def create_scene(self):

        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True

        # -------------------------
        # J-shaped metal hook
        # -------------------------

        hook = CollisionObject()
        hook.header.frame_id = PLANNING_FRAME
        hook.id = "j_hook"

        hook.meshes.append(
            load_stl(
                "j_hook.stl",
                center=False,
                scale=1.0
            )
        )

        hook.mesh_poses.append(
            make_pose(
                0.50, 0.00, 0.50
            )
        )

        hook.operation = CollisionObject.ADD

        # -------------------------
        # Pump
        # -------------------------

        pump = CollisionObject()
        pump.header.frame_id = PLANNING_FRAME
        pump.id = "pump"

        pump.meshes.append(
            load_stl(
                "pump_A.STL",
                center=True,
                scale=0.001
            )
        )

        pump.mesh_poses.append(
            make_pose(
                0.50, 0.00, 0.80
            )
        )

        pump.operation = CollisionObject.ADD

        scene.world.collision_objects = [
            hook,
            pump
        ]

        return scene

    def apply_scene(self):

        self.get_logger().info(
            "Waiting for /apply_planning_scene service..."
        )

        if not self.client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error(
                "/apply_planning_scene service not available"
            )
            return False

        try:
            scene = self.create_scene()
        except Exception as e:
            self.get_logger().error(
                f"Failed to create scene: {e}"
            )
            return False

        request = ApplyPlanningScene.Request()
        request.scene = scene

        self.get_logger().info(
            "Applying pump and J-hook to MoveIt2..."
        )

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=10.0
        )

        if not future.done():
            self.get_logger().error(
                "ApplyPlanningScene service timed out"
            )
            return False

        try:
            response = future.result()
        except Exception as e:
            self.get_logger().error(
                f"Service call failed: {e}"
            )
            return False

        if response is None:
            self.get_logger().error(
                "Empty service response"
            )
            return False

        if response.success:
            self.get_logger().info(
                "SUCCESS: Pump and J-hook applied to Planning Scene"
            )
            return True

        self.get_logger().error(
            "MoveIt2 rejected the Planning Scene"
        )
        return False


def main():

    rclpy.init()

    node = SceneApplier()

    try:
        node.apply_scene()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
