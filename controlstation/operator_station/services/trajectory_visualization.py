"""Publish the selected product STL and three fixed robot CSV paths to RViz.

The product mesh is published as one MESH_RESOURCE marker attached to a
dedicated TF frame whose pose is updated relative to World. The CSV paths
remain in their own robot base frames and are never shifted
when the product pose changes. This service is visualization-only: it does
not register collision objects or send commands to any robot.
"""

import csv
import math
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..config import (
    ACTIVE_ROBOTS,
    CONVEYOR_MAX_X,
    INITIAL_PRODUCT_POSITION,
    INITIAL_PRODUCT_RPY,
    MEGAPOSE_ENTRY_X,
    PAINTING_SPEED_UPDATE_HZ,
    ROBOT_FRAMES,
    ROBOT_TCP_FRAMES,
    ROBOT_TOPICS,
)


class TrajectoryVisualizationManager(QObject):
    """Own the ROS publisher that feeds the Operator Station RViz displays."""

    error = Signal(str)
    status_changed = Signal(str)
    entry_crossed = Signal(dict)
    tcp_speed_changed = Signal(int, object)

    # Select which robot visualizations are active for the current test.
    PATH_COLORS = ((0.72, 0.73, 0.75),)
    PATH_COLOR_ALPHA = 0.20
    ACTUAL_TCP_PATH_COLOR = (0.00, 0.34, 0.04)
    TCP_PATH_SAMPLE_DISTANCE = 0.0001
    TCP_PATH_MAX_POINTS = 20000
    TCP_PATH_PUBLISH_PERIOD = 0.05
    MESH_SCALE = 0.001
    PRODUCT_TF_FRAME = "operator_station_workpiece"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._context = None
        self._node = None
        self._executor = None
        self._thread = None
        self._pose_timer = None
        self._marker_timer = None
        self._tf_broadcaster = None
        self._tf_buffer = None
        self._tf_listener = None
        self._transform_stamped_type = None
        self._speed_timer = None
        self._tcp_path_timer = None
        self._robot_painting_active = {robot: False for robot in (1, 2, 3)}
        self._track_all_tcp_paths = False
        self._tcp_last_samples = {}
        self._actual_tcp_path_points = {robot: [] for robot in ACTIVE_ROBOTS}
        self._actual_tcp_path_markers = {}
        self._actual_tcp_path_last_publish = {robot: 0.0 for robot in ACTIVE_ROBOTS}
        self._speed_lock = threading.Lock()
        self._product_pose = None
        self._publishers = {}
        self._marker_type = None
        self._marker_array_type = None
        self._point_type = None
        self._lock = threading.RLock()
        self._product_marker = None
        self._trajectory_markers = {robot: [] for robot in ACTIVE_ROBOTS}
        self._clear_pending = {robot: False for robot in ACTIVE_ROBOTS}
        self._selected_product_name = None
        self._last_megapose_sample_by_object = {}
        self._seen_entry_objects = set()
        self._conveyor_motion_active = False
        self._conveyor_motion_x = None
        self._conveyor_motion_y = None
        self._conveyor_motion_z = None
        self._conveyor_motion_quaternion = None
        self._conveyor_motion_last_time = None
        self._conveyor_velocity_x = None
        self._visualization_paused = False
        self._start_armed = False

    @property
    def selected_product_name(self):
        return self._selected_product_name

    def start(self):
        """Start an isolated ROS context so the Qt application keeps its own event loop."""
        if self._node is not None:
            return True

        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from tf2_ros import Buffer, TransformListener
            from geometry_msgs.msg import Point, TransformStamped
            from tf2_ros import TransformBroadcaster
            from visualization_msgs.msg import Marker, MarkerArray

            context = Context()
            self._context = context
            rclpy.init(context=context)
            node = rclpy.create_node(
                "operator_station_visualization", context=context
            )
            self._node = node
            qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            publishers = {
                robot: node.create_publisher(
                    MarkerArray, ROBOT_TOPICS[robot], qos
                )
                for robot in ACTIVE_ROBOTS
            }
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)

            self._executor = executor
            self._publishers = publishers
            self._marker_type = Marker
            self._marker_array_type = MarkerArray
            self._point_type = Point
            self._transform_stamped_type = TransformStamped
            self._tf_broadcaster = TransformBroadcaster(node)
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(
                self._tf_buffer, node, spin_thread=False
            )

            # TF carries the frequently changing product pose without reloading the STL.
            self._pose_timer = node.create_timer(0.05, self._publish_product_transform)
            speed_update_period = 1.0 / max(float(PAINTING_SPEED_UPDATE_HZ), 0.1)
            self._speed_timer = node.create_timer(
                speed_update_period, self._sample_robot_tcp_speeds
            )
            self._tcp_path_timer = node.create_timer(
                0.025, self._sample_actual_tcp_paths
            )
            # RViz may start before robot_state_publisher restores robot-base TF
            # after a REAL/SIMULATION switch. Replay cached markers until it does.
            self._marker_timer = node.create_timer(
                1.0, self._publish_markers_when_frames_ready
            )
            self._thread = threading.Thread(
                target=executor.spin,
                name="operator-station-visualization",
                daemon=True,
            )
            self._thread.start()
            self.status_changed.emit("RViz visualization publisher is ready.")
            return True
        except Exception as exc:
            self._shutdown_ros_resources()
            self.error.emit(f"Could not start the visualization publisher: {exc}")
            return False

    def load_product(self, product_data):
        """Load one product selection and cache its three unchanged CSV paths."""
        if self._node is None:
            self.error.emit("The ROS visualization publisher is not running.")
            return False

        try:
            name = str(product_data["name"])
            mesh_path = Path(product_data["mesh"]).expanduser().resolve()
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Product STL does not exist: {mesh_path}")

            # Validate and cache each robot path without applying product/world transforms.
            points_by_robot = {}
            trajectory_paths = product_data["trajectories"]
            for robot in ACTIVE_ROBOTS:
                csv_path = Path(trajectory_paths[robot]).expanduser().resolve()
                if not csv_path.is_file():
                    raise FileNotFoundError(
                        f"Robot {robot} trajectory CSV does not exist: {csv_path}"
                    )
                points_by_robot[robot] = self._read_csv_points(csv_path)

            with self._lock:
                self._selected_product_name = name
                self._product_pose = (
                    INITIAL_PRODUCT_POSITION,
                    self._quaternion_from_rpy(*INITIAL_PRODUCT_RPY),
                )
                self._last_megapose_sample_by_object.clear()
                self._seen_entry_objects.clear()
                self._conveyor_motion_active = False
                self._conveyor_motion_x = None
                self._conveyor_motion_last_time = None
                self._conveyor_velocity_x = None
                self._visualization_paused = False
                self._start_armed = False
                self._product_marker = self._make_product_marker(mesh_path)
                self._trajectory_markers = {
                    robot: self._make_trajectory_markers(robot, points_by_robot[robot])
                    for robot in ACTIVE_ROBOTS
                }
                self._track_all_tcp_paths = False
                self._actual_tcp_path_points = {
                    robot: [] for robot in ACTIVE_ROBOTS
                }
                self._actual_tcp_path_last_publish = {
                    robot: 0.0 for robot in ACTIVE_ROBOTS
                }
                self._actual_tcp_path_markers = {
                    robot: self._make_actual_tcp_path_marker(robot)
                    for robot in ACTIVE_ROBOTS
                }
                for robot in ACTIVE_ROBOTS:
                    self._trajectory_markers[robot].append(
                        self._actual_tcp_path_markers[robot]
                    )
                # Remove markers from the previously selected product/path set.
                self._clear_pending = {robot: True for robot in ACTIVE_ROBOTS}

            self._publish_all()
            self.status_changed.emit(
                f"Loaded {name}: STL and {len(ACTIVE_ROBOTS)} active robot CSV trajectory set(s)."
            )
            return True
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            self.error.emit(f"Product visualization could not be loaded: {exc}")
            return False

    def set_robot_painting_active(self, robot, active):
        robot = int(robot)
        if robot not in self._robot_painting_active:
            return
        with self._speed_lock:
            self._robot_painting_active[robot] = bool(active)
            self._tcp_last_samples.pop(robot, None)
        if not active:
            self.tcp_speed_changed.emit(robot, None)

    def _sample_robot_tcp_speeds(self):
        if self._tf_buffer is None:
            return
        now = time.monotonic()
        for robot in (1, 2, 3):
            with self._speed_lock:
                active = self._robot_painting_active[robot]
            if not active:
                continue
            try:
                transform = self._tf_buffer.lookup_transform(
                    ROBOT_FRAMES[robot], ROBOT_TCP_FRAMES[robot],
                    self._time_type(),
                )
                translation = transform.transform.translation
                position = (
                    float(translation.x), float(translation.y), float(translation.z)
                )
                if not all(math.isfinite(value) for value in position):
                    raise ValueError("TCP transform contains a non-finite position")
            except Exception:
                with self._speed_lock:
                    self._tcp_last_samples.pop(robot, None)
                self.tcp_speed_changed.emit(robot, None)
                continue

            with self._speed_lock:
                previous = self._tcp_last_samples.get(robot)
                self._tcp_last_samples[robot] = (position, now)
            if previous is None:
                self.tcp_speed_changed.emit(robot, None)
                continue
            previous_position, previous_time = previous
            dt = now - previous_time
            if dt <= 0.0:
                self.tcp_speed_changed.emit(robot, None)
                continue
            distance = math.sqrt(sum(
                (position[index] - previous_position[index]) ** 2
                for index in range(3)
            ))
            self.tcp_speed_changed.emit(robot, distance / dt * 1000.0)

    def _sample_actual_tcp_paths(self):
        """Record the measured TCP trace while each robot is painting."""
        if self._tf_buffer is None or self._node is None:
            return

        now = time.monotonic()
        changed = False
        for robot in ACTIVE_ROBOTS:
            with self._speed_lock:
                active = self._robot_painting_active.get(robot, False)
            if not active and not self._track_all_tcp_paths:
                continue
            try:
                transform = self._tf_buffer.lookup_transform(
                    ROBOT_FRAMES[robot], ROBOT_TCP_FRAMES[robot],
                    self._time_type(),
                )
                translation = transform.transform.translation
                position = (
                    float(translation.x), float(translation.y), float(translation.z)
                )
                if not all(math.isfinite(value) for value in position):
                    continue
            except Exception:
                continue

            with self._lock:
                points = self._actual_tcp_path_points.get(robot)
                marker = self._actual_tcp_path_markers.get(robot)
                if points is None or marker is None:
                    continue
                if points:
                    previous = points[-1]
                    distance = math.sqrt(sum(
                        (position[index] - previous[index]) ** 2
                        for index in range(3)
                    ))
                    if distance < self.TCP_PATH_SAMPLE_DISTANCE:
                        continue
                points.append(position)
                if len(points) > self.TCP_PATH_MAX_POINTS:
                    del points[0]
                point = self._point_type()
                point.x, point.y, point.z = position
                marker.points.append(point)
                if len(marker.points) > self.TCP_PATH_MAX_POINTS:
                    del marker.points[0]
                if now - self._actual_tcp_path_last_publish[robot] >= self.TCP_PATH_PUBLISH_PERIOD:
                    self._actual_tcp_path_last_publish[robot] = now
                    changed = True

        if changed:
            self._publish_all()

    def _time_type(self):
        from rclpy.time import Time
        return Time()

    def update_product_pose(self, position, rpy_degrees):
        """Update only the World-frame STL pose; robot CSV paths stay unchanged."""
        try:
            xyz = tuple(float(value) for value in position)
            rpy = tuple(float(value) for value in rpy_degrees)
            if len(xyz) != 3 or len(rpy) != 3:
                raise ValueError("Product position and RPY must each contain three values.")
            if not all(math.isfinite(value) for value in xyz + rpy):
                raise ValueError("Product pose contains a non-finite value.")
            quaternion = self._quaternion_from_rpy(*rpy)
        except (TypeError, ValueError, OverflowError) as exc:
            self.error.emit(f"Invalid World product pose: {exc}")
            return False

        with self._lock:
            if self._product_marker is None:
                self.error.emit("Select a product before updating its pose.")
                return False
            self._product_pose = (xyz, quaternion)
        return True

    def update_megapose_pose(self, pose):
        """Detect each object's entry crossing and publish its captured MegaPose sample."""
        try:
            object_id = int(pose["object_id"])
            x = float(pose["x"])
            y = float(INITIAL_PRODUCT_POSITION[1])
            z = float(INITIAL_PRODUCT_POSITION[2])
            rpy = tuple(float(pose[key]) for key in ("roll", "pitch", "yaw"))
            velocity = tuple(float(value) for value in pose["velocity"])
            if len(velocity) != 3:
                raise ValueError("MegaPose velocity must contain three values.")
            observed_time = float(pose["monotonic_timestamp"])
            velocity_valid = pose.get("velocity_valid") is True
            if not all(math.isfinite(value) for value in (x, y, z) + rpy + velocity + (observed_time,)):
                raise ValueError("MegaPose pose or velocity contains a non-finite value.")
            quaternion = self._quaternion_from_rpy(*rpy)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.error.emit(f"Invalid MegaPose visualization pose: {exc}")
            return False

        entry_event = None
        reset_actual_paths = False
        with self._lock:
            if self._product_marker is None:
                return False
            previous_sample = self._last_megapose_sample_by_object.get(object_id)
            self._last_megapose_sample_by_object[object_id] = {
                "x": x, "monotonic_timestamp": observed_time,
            }
            if not self._start_armed or self._visualization_paused:
                return True
            if previous_sample is None:
                return True
            previous_x = previous_sample["x"]
            if not (previous_x < MEGAPOSE_ENTRY_X <= x):
                return True
            if object_id in self._seen_entry_objects:
                return True
            self._seen_entry_objects.add(object_id)
            if len(self._seen_entry_objects) == 2:
                for robot in ACTIVE_ROBOTS:
                    self._actual_tcp_path_points[robot].clear()
                    marker = self._actual_tcp_path_markers.get(robot)
                    if marker is not None:
                        marker.points.clear()
                    self._actual_tcp_path_last_publish[robot] = 0.0
                self._track_all_tcp_paths = True
                reset_actual_paths = True

            crossing_fraction = (
                (MEGAPOSE_ENTRY_X - previous_x) / (x - previous_x)
            )
            crossing_time = previous_sample["monotonic_timestamp"] + (
                crossing_fraction * (observed_time - previous_sample["monotonic_timestamp"])
            )
            entry_event = dict(pose)
            entry_event["object_id"] = object_id
            entry_event["x"] = MEGAPOSE_ENTRY_X
            entry_event["entry_x"] = MEGAPOSE_ENTRY_X
            entry_event["observed_x"] = x
            entry_event["y"] = y
            entry_event["z"] = z
            entry_event["velocity"] = velocity
            entry_event["velocity_valid"] = velocity_valid
            entry_event["monotonic_timestamp"] = crossing_time
            entry_event["entry_timestamp"] = crossing_time

            self._product_pose = ((MEGAPOSE_ENTRY_X, y, z), quaternion)
            self._conveyor_motion_x = MEGAPOSE_ENTRY_X
            self._conveyor_motion_y = y
            self._conveyor_motion_z = z
            self._conveyor_motion_quaternion = quaternion
            self._conveyor_velocity_x = velocity[0] if velocity_valid else None
            self._conveyor_motion_last_time = time.monotonic()
            self._conveyor_motion_active = (
                self._conveyor_velocity_x is not None and self._conveyor_velocity_x > 0.0
            )

        if reset_actual_paths:
            self._publish_all()
        self.entry_crossed.emit(entry_event)
        self.status_changed.emit(
            f"Object {object_id} crossed entry X={MEGAPOSE_ENTRY_X:.3f} m; "
            "captured its MegaPose pose and velocity."
        )
        return True


    def arm_product_motion(self):
        """Allow fresh MegaPose entry crossings to drive the product after START."""
        with self._lock:
            if self._product_marker is None:
                return False
            self._start_armed = True
            self._visualization_paused = False
            self._last_megapose_sample_by_object.clear()
            self._seen_entry_objects.clear()
            self._conveyor_motion_active = False
            self._conveyor_motion_last_time = None
        self.status_changed.emit(
            "Product motion armed by START; waiting for a fresh MegaPose entry crossing."
        )
        return True

    def pause_product_motion(self):
        """Freeze the visualized product at its current simulated conveyor position."""
        now = time.monotonic()
        with self._lock:
            if self._conveyor_motion_active and self._conveyor_motion_x is not None:
                previous_time = self._conveyor_motion_last_time or now
                elapsed = max(0.0, now - previous_time)
                speed_x = self._conveyor_velocity_x or 0.0
                self._conveyor_motion_x = min(
                    CONVEYOR_MAX_X, self._conveyor_motion_x + speed_x * elapsed
                )
                if self._product_pose is not None:
                    _, quaternion = self._product_pose
                    self._product_pose = (
                        (
                            self._conveyor_motion_x,
                            self._conveyor_motion_y,
                            self._conveyor_motion_z,
                        ),
                        quaternion,
                    )
            self._conveyor_motion_active = False
            self._conveyor_motion_last_time = None
            self._visualization_paused = True
        self._publish_product_transform()
        self.status_changed.emit("Product visualization paused at its current conveyor position.")

    def resume_product_motion(self):
        """Resume the visualized conveyor from the frozen product position."""
        with self._lock:
            if self._product_pose is None or not self._start_armed:
                return False
            self._visualization_paused = False
            if (
                self._conveyor_motion_x is not None
                and self._conveyor_velocity_x is not None
                and self._conveyor_velocity_x > 0.0
                and self._conveyor_motion_x < CONVEYOR_MAX_X
            ):
                self._conveyor_motion_last_time = time.monotonic()
                self._conveyor_motion_active = True
        self.status_changed.emit("Product visualization resumed from its saved conveyor position.")
        return True

    def reset_product_pose(self):
        """Return the visualized product to its configured INITIAL pose."""
        with self._lock:
            if self._product_marker is None:
                return False
            quaternion = self._quaternion_from_rpy(*INITIAL_PRODUCT_RPY)
            self._product_pose = (INITIAL_PRODUCT_POSITION, quaternion)
            self._conveyor_motion_x = INITIAL_PRODUCT_POSITION[0]
            self._conveyor_motion_y = INITIAL_PRODUCT_POSITION[1]
            self._conveyor_motion_z = INITIAL_PRODUCT_POSITION[2]
            self._conveyor_motion_quaternion = quaternion
            self._conveyor_velocity_x = None
            self._conveyor_motion_last_time = None
            self._conveyor_motion_active = False
            self._visualization_paused = False
            self._start_armed = False
            self._last_megapose_sample_by_object.clear()
            self._seen_entry_objects.clear()
        self._publish_product_transform()
        self.status_changed.emit("Product visualization returned to its configured INITIAL pose.")
        return True

    def clear(self):
        """Remove the current product and all three trajectory marker sets from RViz."""
        with self._lock:
            self._product_marker = None
            self._product_pose = None
            self._trajectory_markers = {robot: [] for robot in ACTIVE_ROBOTS}
            self._selected_product_name = None
            self._last_megapose_sample_by_object.clear()
            self._seen_entry_objects.clear()
            self._conveyor_motion_active = False
            self._conveyor_motion_last_time = None
            self._conveyor_velocity_x = None
            self._visualization_paused = False
            self._start_armed = False
            self._clear_pending = {robot: True for robot in ACTIVE_ROBOTS}
        self._publish_all()

    @staticmethod
    def _read_csv_points(csv_path):
        """Read TCP waypoints in meters, preserving their source robot-base coordinates."""
        points = []
        with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
            sample = stream.read(4096)
            stream.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(stream, dialect=dialect)
            if not reader.fieldnames:
                raise ValueError(f"CSV header is missing: {csv_path}")
            columns = {
                str(name).strip().lower(): name for name in reader.fieldnames
                if name is not None
            }
            required = {"x", "y", "z", "qx", "qy", "qz", "qw", "group_id"}
            missing = required - set(columns)
            if missing:
                raise ValueError(
                    f"{csv_path.name} is missing columns: {', '.join(sorted(missing))}"
                )

            for row_number, row in enumerate(reader, start=2):
                if not row or not row.get(columns["x"]):
                    continue
                try:
                    xyz = tuple(
                        float(row[columns[axis]]) for axis in ("x", "y", "z")
                    )
                    quaternion = tuple(
                        float(row[columns[axis]])
                        for axis in ("qx", "qy", "qz", "qw")
                    )
                    group_id = str(row[columns["group_id"]]).strip()
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(
                        f"Invalid waypoint at {csv_path.name}:{row_number}: {exc}"
                    ) from exc
                if not all(math.isfinite(value) for value in xyz + quaternion):
                    raise ValueError(
                        f"Non-finite waypoint at {csv_path.name}:{row_number}"
                    )
                if not group_id:
                    raise ValueError(
                        f"Empty group_id at {csv_path.name}:{row_number}"
                    )
                points.append({
                    "position": xyz,
                    "orientation": TrajectoryVisualizationManager._normalize_quaternion(
                        quaternion
                    ),
                    "group_id": group_id,
                })

        if not points:
            raise ValueError(f"CSV contains no trajectory points: {csv_path}")
        return points

    def _make_product_marker(self, mesh_path):
        """Create one mesh marker attached to the dedicated moving product TF frame."""
        marker = self._marker_type()
        marker.header.frame_id = self.PRODUCT_TF_FRAME
        marker.frame_locked = True
        marker.ns = "operator_station_product"
        marker.id = 0
        marker.type = self._marker_type.MESH_RESOURCE
        marker.action = self._marker_type.ADD
        marker.mesh_resource = mesh_path.as_uri()
        marker.mesh_use_embedded_materials = False
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.MESH_SCALE
        marker.scale.y = self.MESH_SCALE
        marker.scale.z = self.MESH_SCALE
        marker.color.r = 0.65
        marker.color.g = 0.68
        marker.color.b = 0.72
        marker.color.a = 1.0
        return marker

    def _make_actual_tcp_path_marker(self, robot):
        marker = self._marker_type()
        marker.header.frame_id = ROBOT_FRAMES[robot]
        marker.ns = f"operator_station_robot{robot}_actual_tcp_path"
        marker.id = 0
        marker.type = self._marker_type.LINE_STRIP
        marker.action = self._marker_type.ADD
        marker.scale.x = 0.006
        (
            marker.color.r,
            marker.color.g,
            marker.color.b,
        ) = self.ACTUAL_TCP_PATH_COLOR
        marker.color.a = 1.0
        return marker

    def _make_trajectory_markers(self, robot, points):
        """Build path markers in the robot's own base frame, with no World compensation."""
        grouped = {}
        for point in points:
            grouped.setdefault(point["group_id"], []).append(point)

        markers = []
        frame_id = ROBOT_FRAMES[robot]
        for group_index, (group_id, group_points) in enumerate(grouped.items()):
            red, green, blue = self.PATH_COLORS[group_index % len(self.PATH_COLORS)]
            namespace = f"operator_station_robot{robot}_{group_index}"

            line = self._marker_type()
            line.header.frame_id = frame_id
            line.ns = namespace + "_path"
            line.id = group_index
            line.type = self._marker_type.LINE_STRIP
            line.action = self._marker_type.ADD
            line.scale.x = 0.002
            line.color.r, line.color.g, line.color.b, line.color.a = (
                red, green, blue, self.PATH_COLOR_ALPHA
            )

            waypoints = self._marker_type()
            waypoints.header.frame_id = frame_id
            waypoints.ns = namespace + "_waypoints"
            waypoints.id = group_index
            waypoints.type = self._marker_type.SPHERE_LIST
            waypoints.action = self._marker_type.ADD
            waypoints.scale.x = 0.006
            waypoints.scale.y = 0.006
            waypoints.scale.z = 0.006
            waypoints.color.r = 0.58
            waypoints.color.g = 0.60
            waypoints.color.b = 0.63
            waypoints.color.a = 0.18

            for item in group_points:
                point = self._point_type()
                point.x, point.y, point.z = item["position"]
                line.points.append(point)

                waypoint = self._point_type()
                waypoint.x, waypoint.y, waypoint.z = item["position"]
                waypoints.points.append(waypoint)

            markers.extend((line, waypoints))


        return markers

    def _publish_product_transform(self):
        """Broadcast the moving product frame without reloading its STL marker."""
        if self._node is None or self._tf_broadcaster is None:
            return
        with self._lock:
            if self._product_pose is None:
                return
            if self._conveyor_motion_active:
                now = time.monotonic()
                previous_time = self._conveyor_motion_last_time or now
                elapsed = max(0.0, now - previous_time)
                speed_x = self._conveyor_velocity_x or 0.0
                next_x = self._conveyor_motion_x + speed_x * elapsed
                if speed_x <= 0.0:
                    self._conveyor_motion_active = False
                    self._conveyor_motion_last_time = None
                elif next_x >= CONVEYOR_MAX_X:
                    self._conveyor_motion_x = CONVEYOR_MAX_X
                    self._conveyor_motion_active = False
                    self._conveyor_motion_last_time = None
                else:
                    self._conveyor_motion_x = next_x
                    self._conveyor_motion_last_time = now
                self._product_pose = (
                    (self._conveyor_motion_x, self._conveyor_motion_y, self._conveyor_motion_z),
                    self._conveyor_motion_quaternion,
                )
            position, quaternion = self._product_pose
            transform = self._transform_stamped_type()
            transform.header.stamp = self._node.get_clock().now().to_msg()
            transform.header.frame_id = "world"
            transform.child_frame_id = self.PRODUCT_TF_FRAME
            transform.transform.translation.x = position[0]
            transform.transform.translation.y = position[1]
            transform.transform.translation.z = position[2]
            (
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ) = quaternion
            self._tf_broadcaster.sendTransform(transform)

    def publish_now(self):
        """Re-send all cached markers when the embedded RViz display becomes ready."""
        with self._lock:
            self._clear_pending = {robot: True for robot in ACTIVE_ROBOTS}
        self._publish_all()

    def _publish_markers_when_frames_ready(self):
        """Replay cached markers so late TF and RViz subscriptions cannot lose paths."""
        with self._lock:
            has_markers = (
                self._product_marker is not None
                or any(self._trajectory_markers.values())
            )
        if has_markers:
            self._publish_all()

    def _robot_frame_is_available(self, robot):
        if self._tf_buffer is None:
            return False
        try:
            from rclpy.time import Time
            return self._tf_buffer.can_transform(
                "world", ROBOT_FRAMES[robot], Time()
            )
        except Exception:
            return False

    def _publish_all(self):
        """Publish the current product marker and all three fixed CSV path marker sets."""
        if self._node is None:
            return
        with self._lock:
            stamp = self._node.get_clock().now().to_msg()
            for robot in ACTIVE_ROBOTS:
                array = self._marker_array_type()
                if self._clear_pending[robot]:
                    delete = self._marker_type()
                    delete.action = self._marker_type.DELETEALL
                    array.markers.append(delete)
                    self._clear_pending[robot] = False

                if robot == ACTIVE_ROBOTS[0] and self._product_marker is not None:
                    self._product_marker.header.stamp = stamp
                    array.markers.append(self._product_marker)

                # Do not send robot-base paths until RViz can resolve their frame.
                # The periodic replay above retries as soon as the new TF tree is ready.
                if self._robot_frame_is_available(robot):
                    for marker in self._trajectory_markers[robot]:
                        marker.header.stamp = stamp
                        array.markers.append(marker)

                self._publishers[robot].publish(array)

    def _shutdown_ros_resources(self):
        """Stop the executor and release only this service's ROS context."""
        if self._pose_timer is not None:
            self._pose_timer.cancel()
            self._pose_timer = None
        if self._speed_timer is not None:
            self._speed_timer.cancel()
            self._speed_timer = None
        if self._tcp_path_timer is not None:
            self._tcp_path_timer.cancel()
            self._tcp_path_timer = None
        if self._marker_timer is not None:
            self._marker_timer.cancel()
            self._marker_timer = None
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=2.0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
        if self._context is not None:
            try:
                import rclpy
                rclpy.shutdown(context=self._context)
            except Exception:
                pass

        self._publishers = {}
        self._tf_broadcaster = None
        self._tf_buffer = None
        self._tf_listener = None
        self._marker_timer = None
        self._speed_timer = None
        self._tcp_last_samples.clear()
        self._actual_tcp_path_points = {robot: [] for robot in ACTIVE_ROBOTS}
        self._actual_tcp_path_markers = {}
        self._actual_tcp_path_last_publish = {robot: 0.0 for robot in ACTIVE_ROBOTS}
        self._robot_painting_active = {robot: False for robot in (1, 2, 3)}
        self._transform_stamped_type = None
        self._product_pose = None
        self._executor = None
        self._node = None
        self._thread = None
        self._context = None
        self._marker_type = None
        self._marker_array_type = None
        self._point_type = None
        self._product_marker = None
        self._trajectory_markers = {robot: [] for robot in ACTIVE_ROBOTS}

    def stop(self):
        self._shutdown_ros_resources()

    @staticmethod
    def _quaternion_from_rpy(roll_degrees, pitch_degrees, yaw_degrees):
        roll, pitch, yaw = map(
            math.radians, (roll_degrees, pitch_degrees, yaw_degrees)
        )
        cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
        cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
        cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        return TrajectoryVisualizationManager._normalize_quaternion((
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ))

    @staticmethod
    def _quaternion_multiply(first, second):
        ax, ay, az, aw = first
        bx, by, bz, bw = second
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    @staticmethod
    def _normalize_quaternion(quaternion):
        norm = math.sqrt(sum(value * value for value in quaternion))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("Invalid zero-length quaternion.")
        return tuple(value / norm for value in quaternion)
