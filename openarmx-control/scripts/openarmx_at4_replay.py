#!/usr/bin/env python3
"""Read-only Robot 1 AT4 timed simulation; never sends actuator or spray commands.

AT4's paint-only exports cannot authorize approaches, transfers or physical
execution. Replay uses the saved samples verbatim, on a single conveyor clock.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from dataclasses import dataclass
import time
import sys

COLUMNS = ("t", "world_x_m", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")
JOINTS = tuple(f"openarmx_left_joint{i}" for i in range(1, 8))
SCOPE = "PAINT_ONLY_SIMULATION"
TOPIC = "/openarmx/at4_replay"
RVIZ_TOPIC = "/paint_visualization"
REPLAY_MARKER_IDS = (1, 2)
REPLAY_MARKER_NS = "at4_replay"


@dataclass(frozen=True)
class Sample:
    t: float
    world_x: float
    pose: tuple
    group: str
    joints: tuple
    speed_mm_s: float


def numbers(values, count):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"Expected {count} numeric values")
    if any(isinstance(v, bool) for v in values):
        raise ValueError("Boolean is not a numeric value")
    result = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Non-finite AT4 value")
    return result


def load_pair(path, conveyor_mm_s):
    """Fail closed on malformed, mismatched or non-AT4 inputs."""
    path = Path(path)
    conveyor, = numbers([conveyor_mm_s], 1)
    if conveyor <= 0:
        raise ValueError("Positive configured conveyor speed required")
    joints_path = Path(str(path) + ".joints.json")
    if Path(str(path) + ".plan.json").exists():
        raise ValueError("Conflicting stationary plan companion")
    groups = json.loads(joints_path.read_text(encoding="utf-8"))
    if not isinstance(groups, list) or not groups:
        raise ValueError("Empty or invalid AT4 joint companion")
    samples, seen = [], set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Expected exact AT4 compensated CSV columns")
        for g in groups:
            if not isinstance(g, dict) or (g.get("validation_scope") != SCOPE
                    or g.get("executable") is not False
                    or g.get("execution_preflight_required") is not True):
                raise ValueError("Expected paint-only simulation AT4 joint export")
            gid = g["group_id"]
            if not isinstance(gid, str) or not gid.strip() or gid in seen:
                raise ValueError("Invalid or repeated AT4 group ID")
            seen.add(gid)
            speed, = numbers([g["velocity"]], 1)
            if not 50 <= speed * 1000 <= 300:
                raise ValueError(f"Group {gid}: invalid painting speed")
            ts, xs, qs = (g[k] for k in ("time_s", "world_x_m", "joints"))
            if not all(isinstance(v, list) for v in (ts, xs, qs)) or not len(ts) == len(xs) == len(qs) >= 2:
                raise ValueError(f"Group {gid}: mismatched sample counts")
            for i, (t, x, q) in enumerate(zip(ts, xs, qs)):
                t, x = numbers([t, x], 2)
                row = next(reader, None)
                if row is None or None in row or row["group_id"] != gid:
                    raise ValueError("CSV/JSON group order or sample count mismatch")
                ct, cx, *pose = numbers([row[k] for k in COLUMNS[:-1]], 9)
                if abs(t-ct) > 1e-9 or abs(x-cx) > 2e-9:
                    raise ValueError("CSV/JSON timestamp or World X mismatch")
                if abs(math.sqrt(sum(v*v for v in pose[3:]))-1) > 1e-7:
                    raise ValueError("Invalid TCP quaternion")
                if t < 0 or (samples and (t < samples[-1].t or (i and t <= samples[-1].t))):
                    raise ValueError("Invalid AT4 clock order")
                if samples:
                    first = samples[0]
                    if abs(x-first.world_x-(t-first.t)*conveyor/1000) > 5e-9:
                        raise ValueError("Exported World X disagrees with configured conveyor speed")
                samples.append(Sample(t, x, tuple(pose), gid, numbers(q, 7), speed*1000))
        if next(reader, None) is not None:
            raise ValueError("Unmatched extra CSV samples")
    return tuple(samples)


def replay(samples, conveyor_mm_s, emit, *, clock=time.monotonic, sleep=time.sleep,
           stopped=lambda: False, gap_period=.02):
    """Absolute deadlines, no IK, no retiming, no invented transfer joints.

    Each event uses the exported global time. During uncovered time between
    groups only the conveyor moves; no joint sample or spray state is implied.
    """
    if not samples:
        raise ValueError("No replay samples")
    origin = clock()
    first = samples[0]
    def send(t, x, sample):
        while not stopped():
            remaining = origin + t-first.t-clock()
            if remaining <= 0:
                emit(t, x, sample)
                return
            sleep(min(remaining, .02))
        raise InterruptedError("AT4 replay stopped")
    previous = None
    for s in samples:
        if previous is not None and previous.group != s.group:
            t = previous.t + min(gap_period, (s.t-previous.t)/2)
            while previous.t < t < s.t:
                send(t, first.world_x+(t-first.t)*conveyor_mm_s/1000, None)
                t += gap_period
        send(s.t, s.world_x, s)
        previous = s


def ros_replay(samples, conveyor_mm_s, product_pose, mesh):
    # No controller/action clients, no global /joint_states or scene writes.
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseStamped
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    from rcl_interfaces.srv import GetParameters
    import numpy as np
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from scipy.spatial.transform import Rotation
    rclpy.init()
    node = rclpy.create_node("openarmx_at4_replay")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    joints = node.create_publisher(JointState, TOPIC+"/joint_states", qos)
    product = node.create_publisher(PoseStamped, TOPIC+"/product_pose", qos)
    tcp = node.create_publisher(PoseStamped, TOPIC+"/tcp_pose", qos)
    status = node.create_publisher(String, TOPIC+"/status", qos)
    marker = node.create_publisher(MarkerArray, TOPIC+"/markers", qos)
    # The Control Station already subscribes to this MarkerArray topic.
    # Distinct marker IDs/namespaces prevent interference with the static path.
    rviz_marker = node.create_publisher(MarkerArray, RVIZ_TOPIC, qos)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"reachability"))
    from Axial_IK import AxialIK
    client = node.create_client(GetParameters, "/move_group/get_parameters")
    if not client.wait_for_service(timeout_sec=5.):
        raise RuntimeError("Live Robot 1 model is unavailable")
    request = GetParameters.Request(names=["robot_description"])
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.)
    result = future.result() if future.done() else None
    if not result or len(result.values) != 1 or not result.values[0].string_value:
        raise RuntimeError("Live Robot 1 model is unavailable")
    model = AxialIK(result.values[0].string_value, "openarmx_body_link0",
                    "openarmx_left_hand_tcp", JOINTS)
    # FK alone checks the companion against the current robot's actual TCP.
    # No IK candidate generation or modification of the saved joint values.
    skeletons = {}
    for sample in samples:
        q = np.asarray(sample.joints)
        if np.any(q < model.lower-1e-9) or np.any(q > model.upper+1e-9):
            raise ValueError(f"Group {sample.group}: saved joints exceed live URDF position limits")
        p, r, *_ = model.fk(q)
        if (np.linalg.norm(p-np.asarray(sample.pose[:3])) > 1e-6
                or (Rotation.from_matrix(r).inv()*Rotation.from_quat(sample.pose[3:])).magnitude() > 1e-5):
            raise ValueError(f"Group {sample.group}: saved joints do not match CSV TCP/live robot model")
        p, r = np.zeros(3), np.eye(3)
        links = [tuple(p)]
        for xyz, rotation, index, axis in model.chain:
            p = p+r@xyz
            r = r@rotation
            links.append(tuple(p))
            if index is not None:
                r = r@Rotation.from_rotvec(axis*q[index]).as_matrix()
        skeletons[sample] = links
    print("[AT4 REPLAY] Live FK/URDF bounds verified; no IK performed.", flush=True)
    quat = Rotation.from_euler("xyz", product_pose[2:], degrees=True).as_quat()
    last = None
    last_visual_t = -float("inf")
    def emit(t, x, sample):
        nonlocal last, last_visual_t
        stamp = node.get_clock().now().to_msg()
        p = PoseStamped()
        p.header.frame_id, p.header.stamp = "world", stamp
        p.pose.position.x, p.pose.position.y, p.pose.position.z = x, *product_pose[:2]
        p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w = map(float, quat)
        product.publish(p)
        m = Marker()
        m.header, m.pose = p.header, p.pose
        m.ns, m.id, m.type, m.action = REPLAY_MARKER_NS, REPLAY_MARKER_IDS[0], Marker.MESH_RESOURCE, Marker.ADD
        m.mesh_resource = mesh.resolve().as_uri()
        m.scale.x = m.scale.y = m.scale.z = .001  # CAD STL millimetres
        m.color.r, m.color.g, m.color.b, m.color.a = .25, .85, .75, .7
        arm = Marker()
        arm.header.frame_id, arm.header.stamp = "openarmx_body_link0", stamp
        arm.ns, arm.id, arm.type = REPLAY_MARKER_NS, REPLAY_MARKER_IDS[1], Marker.LINE_STRIP
        arm.action = Marker.ADD if sample is not None else Marker.DELETE
        arm.pose.orientation.w = 1.
        arm.scale.x = .025
        arm.color.r, arm.color.g, arm.color.b, arm.color.a = .1, .8, 1., 1.
        if sample is not None:
            arm.points = [Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in skeletons[sample]]
        # Bound RViz traffic (dense controller samples can exceed 250 Hz).
        # Publish every group/gap transition even between visual frame ticks.
        key = ("PAINT_SAMPLE", sample.group) if sample is not None else ("UNVALIDATED_GAP", None)
        if t-last_visual_t >= 1/30 or key != last or sample is samples[-1]:
            m.lifetime.sec = arm.lifetime.sec = 1
            frame = MarkerArray(markers=[m, arm])
            marker.publish(frame)
            rviz_marker.publish(frame)
            last_visual_t = t
        event = dict(time_s=t, world_x_m=x, group_id=None, state="UNVALIDATED_GAP")
        if sample is not None:
            q = JointState()
            q.header.stamp, q.name, q.position = stamp, list(JOINTS), list(sample.joints)
            joints.publish(q)
            target = PoseStamped()
            target.header.frame_id, target.header.stamp = "openarmx_body_link0", stamp
            target.pose.position.x, target.pose.position.y, target.pose.position.z = sample.pose[:3]
            (target.pose.orientation.x, target.pose.orientation.y,
             target.pose.orientation.z, target.pose.orientation.w) = sample.pose[3:]
            tcp.publish(target)
            event.update(group_id=sample.group, state="PAINT_SAMPLE", painting_mm_s=sample.speed_mm_s)
        status.publish(String(data=json.dumps(event)))
        key = (event["state"], event["group_id"])
        if key != last:
            print(f"[AT4 REPLAY] {event}", flush=True)
            last = key
    try:
        print(f"[AT4 REPLAY] Read-only preview topics: {TOPIC}/*; RViz markers: {RVIZ_TOPIC}; no controller commands.", flush=True)
        replay(samples, conveyor_mm_s, emit, stopped=lambda: not rclpy.ok())
    finally:
        if rclpy.ok():
            # Never DELETEALL on the shared topic: other publishers own the
            # permanent product and CSV trajectory markers.
            cleanup = []
            for marker_id in REPLAY_MARKER_IDS:
                item = Marker()
                item.header.frame_id = "openarmx_body_link0"
                item.header.stamp = node.get_clock().now().to_msg()
                item.ns, item.id, item.action = REPLAY_MARKER_NS, marker_id, Marker.DELETE
                cleanup.append(item)
            frame = MarkerArray(markers=cleanup)
            marker.publish(frame)
            rviz_marker.publish(frame)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--conveyor-mm-s", required=True, type=float)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--replay-simulation", action="store_true")
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--product-pose", nargs=5, type=float, metavar=("Y","Z","ROLL","PITCH","YAW"))
    args = parser.parse_args()
    try:
        samples = load_pair(args.csv, args.conveyor_mm_s)
        print(f"[AT4 REPLAY] {len(samples)} samples; {len(set(s.group for s in samples))} groups; "
              f"X={samples[0].world_x:.6f}–{samples[-1].world_x:.6f} m; "
              f"duration={samples[-1].t-samples[0].t:.6f}s; conveyor={args.conveyor_mm_s:g} mm/s", flush=True)
        if args.replay_simulation:
            if not args.mesh or not args.mesh.is_file() or args.mesh.suffix.lower() != ".stl":
                raise ValueError("Select the analysed product STL")
            pose = numbers(args.product_pose, 5)
            ros_replay(samples, args.conveyor_mm_s, pose, args.mesh)
            print("[AT4 REPLAY COMPLETE] Simulation preview only", flush=True)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, InterruptedError, RuntimeError) as exc:
        parser.exit(1, f"[AT4 REPLAY FAILED] {exc}\n")


if __name__ == "__main__":
    main()
