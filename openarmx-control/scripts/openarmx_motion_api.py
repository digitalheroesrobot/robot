#!/usr/bin/env python3
"""Managed plan/execute API for the three existing OpenArmX CSV controllers.

Planning and execution methods are delegated to the original controller
classes. This module owns ROS initialization and controller-node lifetimes.
"""
import importlib
import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

import rclpy
from rclpy.signals import SignalHandlerOptions


_PLAN_LOCKS = {1: threading.RLock(), 2: threading.RLock(), 3: threading.RLock()}
_PLAN_QUEUES = {1: {}, 2: {}, 3: {}}


def _emit(node, event, message="", extra=""):
    node._emit_status(event, message, extra=extra)


def _plan(node, robot_id, object_id, csv_file=None):
    """Build and retain the same complete preflight queue used by run()."""
    key = str(object_id)
    with _PLAN_LOCKS[robot_id]:
        if key in _PLAN_QUEUES[robot_id]:
            raise ValueError(f"Robot {robot_id}: plan already exists for object_id={key}")

        if csv_file is not None:
            node.csv_file = os.path.expanduser(str(csv_file))

        initial_pose = node.get_current_tcp_pose()
        if initial_pose is None:
            _emit(node, "ERROR", "Failed to read initial TCP pose; TF may be unavailable.")
            return False

        csv_groups, _metadata = node.load_csv_groups(node.csv_file)
        if not csv_groups:
            raise ValueError(f"Robot {robot_id}: CSV contains no trajectory groups.")

        node.print_csv_summary(csv_groups)
        group_items = list(csv_groups.items())
        total_waypoints = sum(len(group) for group in csv_groups.values())
        first_group_id, first_waypoints = group_items[0]
        first_pose = first_waypoints[0]

        _emit(
            node,
            "JOB_PREFLIGHT_START",
            "Planning initial approach, painting groups and group transitions; no motion will be issued.",
            extra=json.dumps({
                "object_id": key,
                "group_count": len(group_items),
                "waypoint_count": total_waypoints,
                "execution_deferred": True,
            }),
        )

        queue = []
        approach_label = f"Initial approach to group {first_group_id}"
        approach = node.compute_pose_goal_plan(first_pose, approach_label)
        predicted_state = None
        if approach is not None:
            predicted_state = node.trajectory_end_state(approach, approach_label)
        if approach is not None and predicted_state is not None:
            queue.append({
                "kind": "approach",
                "trajectory": approach,
                "label": approach_label,
                "target_pose": first_pose,
            })
        else:
            predicted_state = None
            if getattr(node, "require_complete_preflight", False):
                _emit(node, "JOB_PREFLIGHT_FAILED",
                      "Initial approach failed; complete preflight is required.")
                return False

        global_start_wp = 0
        for group_index, (group_id, waypoints) in enumerate(group_items):
            group_plan = node.plan_group_locally(
                group_id, waypoints, predicted_state, global_start_wp
            )
            if group_plan is None:
                if getattr(node, "require_complete_preflight", False) or not node.collision_checking_enabled:
                    _emit(node, "JOB_PREFLIGHT_FAILED",
                          f"Group {group_id}: complete safe planning failed.")
                    return False
                _emit(node, "GROUP_SKIPPED",
                      f"Group {group_id} has no safely reachable segment.")
                global_start_wp += len(waypoints)
                continue

            segments, predicted_state = group_plan
            group_end_wp = global_start_wp + len(waypoints) - 1
            queue.append({
                "kind": "group_start",
                "group_id": group_id,
                "group_index": group_index,
                "group_count": len(group_items),
                "waypoints": waypoints,
                "global_start_wp": global_start_wp,
                "global_end_wp": group_end_wp,
            })
            for segment in segments:
                segment["kind"] = "group_segment"
                segment["group_id"] = group_id
                queue.append(segment)
            queue.append({"kind": "group_end", "group_id": group_id})
            global_start_wp += len(waypoints)

            if group_index >= len(group_items) - 1:
                continue
            next_group_id, next_waypoints = group_items[group_index + 1]
            next_start = next_waypoints[0]
            transition_label = f"TCP transition {group_id} -> {next_group_id}"
            if node.tcp_poses_match(waypoints[-1], next_start):
                continue
            transition = node.compute_cartesian_path(
                [next_start], f"{transition_label} Cartesian",
                start_state=predicted_state, recovery_scaling=True,
            )
            if transition is None:
                transition = node.compute_pose_goal_plan(
                    next_start, f"{transition_label} MoveGroup",
                    start_state=predicted_state, recovery_scaling=True,
                )
            if transition is None:
                if getattr(node, "require_complete_preflight", False) or not node.collision_checking_enabled:
                    _emit(node, "JOB_PREFLIGHT_FAILED",
                          f"{transition_label}: transition planning failed.")
                    return False
                continue
            transition_state = node.trajectory_end_state(transition, transition_label)
            if transition_state is None:
                if getattr(node, "require_complete_preflight", False) or not node.collision_checking_enabled:
                    _emit(node, "JOB_PREFLIGHT_FAILED",
                          f"{transition_label}: invalid planned endpoint.")
                    return False
                continue
            queue.append({
                "kind": "transition",
                "trajectory": transition,
                "label": transition_label,
                "target_pose": next_start,
                "timeline_start_wp": global_start_wp,
            })
            predicted_state = transition_state

        motion_count = sum(
            1 for item in queue
            if item["kind"] in ("approach", "group_segment", "transition")
        )
        if motion_count == 0:
            _emit(node, "JOB_PREFLIGHT_NO_PATH", "No executable trajectory was planned.")
            return False

        _emit(
            node, "JOB_PREFLIGHT_COMPLETED",
            "Preplanning completed. All trajectories, including TCP-speed retiming, are stored and execution is deferred.",
            extra=json.dumps({
                "object_id": key,
                "group_count": len(group_items),
                "waypoint_count": total_waypoints,
                "planned_trajectory_count": motion_count,
                "collision_checking_enabled": node.collision_checking_enabled,
                "motion_issued_during_preflight": False,
            }),
        )
        _PLAN_QUEUES[robot_id][key] = {
            "queue": queue,
            "group_items": group_items,
            "total_waypoints": total_waypoints,
            "csv_file": node.csv_file,
        }
        return True


def _execute(node, robot_id, object_id):
    """Execute only the previously planned queue; never plan or retime here."""
    key = str(object_id)
    with _PLAN_LOCKS[robot_id]:
        stored = _PLAN_QUEUES[robot_id].get(key)
        if stored is None:
            raise KeyError(f"Robot {robot_id}: no queued plan for object_id={key}")
        # Keep the stored plan until successful completion, so a failed
        # execution cannot silently discard its diagnostic trajectory.
        queue = stored["queue"]
        total_waypoints = stored["total_waypoints"]

    node._start_execution_recording()
    node._current_group_id = ""
    node._current_group_waypoints = []
    node._current_group_start_wp = 0

    queue_index = 0
    while queue_index < len(queue):
        item = queue[queue_index]
        queue_index += 1
        kind = item["kind"]
        if kind == "approach":
            if not node.execute_trajectory(item["trajectory"], item["label"]):
                _emit(node, "EXEC_FAIL", "Initial approach execution failed.")
                return False
            if not node.verify_pose(
                item["target_pose"], "Initial TCP approach",
                measurement_event="PAINTING_START",
            ):
                _emit(node, "RECOVERY_TRIGGERED",
                      "Initial approach missed its target; recovering from measured TCP and joint state.")
                if not node.recover_single_pose(item["target_pose"], "Initial TCP approach"):
                    _emit(node, "ROBOT_STOP", "Initial approach recovery failed.")
                    return False
                if not node.verify_pose(
                    item["target_pose"], "Initial TCP approach after recovery",
                    measurement_event="PAINTING_START",
                ):
                    _emit(node, "ROBOT_STOP",
                          "Initial approach remained outside verification tolerance after recovery.")
                    return False
                measured_state = node.build_measured_start_state()
                if measured_state is None:
                    _emit(node, "ROBOT_STOP",
                          "Fresh measured joint state is unavailable after recovery.")
                    return False
                _emit(node, "RECOVERY_REPLAN_START",
                      "Replanning all remaining groups and transitions from measured post-recovery state.")
                rebuilt_queue = node._preplan_groups_from_state(
                    stored["group_items"], measured_state
                )
                if rebuilt_queue is None:
                    _emit(node, "ROBOT_STOP", "Post-recovery full-job replanning failed.")
                    return False
                queue = queue[:queue_index] + rebuilt_queue
                stored["queue"] = queue
                _emit(node, "RECOVERY_REPLAN_COMPLETED",
                      "Remaining groups and transitions were replanned from measured post-recovery state.")
            continue

        if kind == "group_start":
            group_id = item["group_id"]
            waypoints = item["waypoints"]
            node._current_group_id = group_id
            node._execution_record_group_id = str(group_id)
            node._current_group_waypoints = waypoints
            node._current_group_start_wp = item["global_start_wp"]
            _emit(
                node, "GROUP_START",
                f"Group {group_id} started ({item['group_index'] + 1}/{item['group_count']}).",
                extra=json.dumps({
                    "group_id": str(group_id),
                    "group_index": item["group_index"] + 1,
                    "group_total": item["group_count"],
                    "waypoint_start": item["global_start_wp"],
                    "waypoint_end": item["global_end_wp"],
                    "total_waypoints": total_waypoints,
                }),
            )
            continue

        if kind == "group_segment":
            waypoints = item["waypoints"]
            if not node.execute_trajectory(
                item["trajectory"], item["label"],
                timeline_waypoints=waypoints,
                timeline_start_wp=item["timeline_start_wp"],
            ):
                _emit(node, "EXEC_FAIL", f"{item['label']}: execution failed.")
                return False
            final_waypoint = (
                int(item.get("timeline_start_wp", -1)) + len(waypoints) - 1
                == total_waypoints - 1
            )
            if not node.verify_pose(
                waypoints[-1], f"{item['label']} endpoint",
                measurement_event="PAINTING_END" if final_waypoint else None,
            ):
                _emit(node, "EXEC_FAIL",
                      f"{item['label']}: endpoint verification failed.")
                return False
            continue

        if kind == "group_end":
            _emit(node, "GROUP_END", f"Group {item['group_id']} completed")
            continue

        if kind == "transition":
            if not node.execute_trajectory(
                item["trajectory"], item["label"],
                timeline_waypoints=[item["target_pose"]],
                timeline_start_wp=item["timeline_start_wp"],
            ):
                _emit(node, "EXEC_FAIL", f"{item['label']}: execution failed.")
                return False
            if not node.verify_pose(item["target_pose"], f"{item['label']} endpoint"):
                _emit(node, "EXEC_FAIL",
                      f"{item['label']}: endpoint verification failed.")
                return False

    _emit(node, "RECORD_STOP", "Monitor recording stopped")
    if getattr(node, "_recovery_skipped_waypoints", 0):
        _emit(node, "PROGRAM_END",
              f"CSV TCP PATH FINISHED WITH {node._recovery_skipped_waypoints} SKIPPED WAYPOINT(S).")
        return False
    try:
        node._save_execution_csv()
    except Exception as error:
        _emit(node, "EXECUTION_TRACE_SAVE_FAILED",
              f"Execution trace CSV could not be saved: {error}")
        return False

    _emit(node, "PROGRAM_END", "CSV TCP PATH COMPLETED")
    with _PLAN_LOCKS[robot_id]:
        _PLAN_QUEUES[robot_id].pop(key, None)
    return True


# Robot 1 public API. Pass an initialized OpenArmXCSVCircle node instance.
def plan_robot1(node, object_id, csv_file=None):
    return _plan(node, 1, object_id, csv_file)


def execute_robot1(node, object_id):
    return _execute(node, 1, object_id)


# Robot 2 public API. Pass an initialized Robot 2 OpenArmXCSVCircle node.
def plan_robot2(node, object_id, csv_file=None):
    return _plan(node, 2, object_id, csv_file)


def execute_robot2(node, object_id):
    return _execute(node, 2, object_id)


# Robot 3 public API. Pass an initialized Robot 3 OpenArmXCSVCircle node.
def plan_robot3(node, object_id, csv_file=None):
    return _plan(node, 3, object_id, csv_file)


def execute_robot3(node, object_id):
    return _execute(node, 3, object_id)



# Managed controller lifecycle. Controllers' existing methods use spin_once()
# internally, so this API deliberately does not add a competing executor.
_NODES = {}
_INITIALIZED_BY_API = False
_LIFECYCLE_LOCK = threading.RLock()
_PLAN_METADATA = {}
_COLLISION_PROCESSES = {}
_COLLISION_ACK = {
    1: Path("/tmp/openarmx_robot1_product_collision_scene_ack.json"),
    2: Path("/tmp/openarmx_robot2_product_collision_scene_ack.json"),
    3: Path("/tmp/openarmx_robot3_product_collision_scene_ack.json"),
}
_COLLISION_SNAPSHOT = {
    1: Path("/tmp/openarmx_paint_visualization_snapshot.json"),
    2: Path("/tmp/openarmx_robot2_paint_visualization_snapshot.json"),
    3: Path("/tmp/openarmx_robot3_paint_visualization_snapshot.json"),
}
_COLLISION_FRAME = {
    1: "openarmx_body_link0",
    2: "openarmx_robot2_body_link0",
    3: "openarmx_robot3_body_link0",
}
_COLLISION_SERVICE = {
    1: "/apply_planning_scene",
    2: "/robot2/apply_planning_scene",
    3: "/robot3/apply_planning_scene",
}


def initialize(
    *,
    robot1_csv=None,
    robot2_csv=None,
    robot3_csv=None,
    velocity_scales=None,
    acceleration_scales=None,
    tcp_speeds=None,
    require_complete_preflight=False,
):
    """Initialize ROS 2 and create the three original controller nodes once."""
    global _INITIALIZED_BY_API
    with _LIFECYCLE_LOCK:
        if _NODES:
            return dict(_NODES)
        if not rclpy.ok():
            rclpy.init(
                args=None,
                signal_handler_options=SignalHandlerOptions.NO,
            )
            _INITIALIZED_BY_API = True

        velocity_scales = velocity_scales or {1: 0.20, 2: 1.00, 3: 1.00}
        acceleration_scales = acceleration_scales or {1: 0.40, 2: 0.80, 3: 0.80}
        tcp_speeds = tcp_speeds or {1: 0.25, 2: 0.25, 3: 0.25}
        specs = (
            (1, "openarmx_csv_tcp_path", robot1_csv),
            (2, "openarmx_robot2_csv_tcp_path", robot2_csv),
            (3, "openarmx_robot3_csv_tcp_path", robot3_csv),
        )
        created = {}
        try:
            for robot_id, module_name, csv_file in specs:
                module = importlib.import_module(module_name)
                kwargs = {
                    "csv_file": csv_file,
                    "velocity_scale": float(velocity_scales[robot_id]),
                    "acceleration_scale": float(acceleration_scales[robot_id]),
                    "tcp_speed": float(tcp_speeds[robot_id]),
                }
                if robot_id == 1:
                    kwargs["require_complete_preflight"] = bool(
                        require_complete_preflight
                    )
                created[robot_id] = module.OpenArmXCSVCircle(**kwargs)
            _NODES.update(created)
            return dict(_NODES)
        except Exception:
            for node in created.values():
                try:
                    node.destroy_node()
                except Exception:
                    pass
            if _INITIALIZED_BY_API and rclpy.ok():
                rclpy.shutdown()
                _INITIALIZED_BY_API = False
            raise


def _normalize_robot_csvs(csv_paths):
    if isinstance(csv_paths, dict):
        result = {int(key): os.path.expanduser(str(value))
                  for key, value in csv_paths.items() if value is not None}
    elif isinstance(csv_paths, (tuple, list)):
        if len(csv_paths) != 3:
            raise ValueError("csv_paths sequence must contain Robot 1, 2 and 3 paths.")
        result = {i + 1: os.path.expanduser(str(value))
                  for i, value in enumerate(csv_paths) if value is not None}
    elif csv_paths is not None:
        # A single CSV is valid for a single selected robot only.
        raise TypeError("csv_paths must be a {1:path, 2:path, 3:path} mapping or a 3-item sequence.")
    else:
        result = {}
    for robot_id, path in result.items():
        if robot_id not in (1, 2, 3):
            raise ValueError(f"Unsupported robot id: {robot_id}")
        if not Path(path).expanduser().is_file():
            raise FileNotFoundError(f"Robot {robot_id} CSV not found: {path}")
    return result



def _robot_product_pose(robot_id, object_pose, destination_x):
    """Resolve the same robot-local product pose used by painting_work.py."""
    defaults = {
        1: {"x": 0.0, "y": 0.0, "z": 0.0,
            "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        2: {"x": 0.12, "y": 0.725, "z": 0.44,
            "roll": 118.83, "pitch": 16.25, "yaw": -93.64},
        3: {"x": 0.590, "y": 0.005, "z": 1.2,
            "roll": -71.85, "pitch": -23.82, "yaw": 180.0},
    }
    pose = dict(defaults[robot_id])
    if object_pose is not None:
        if isinstance(object_pose, dict) and not any(
            key in object_pose for key in ("x", "y", "z", "roll", "pitch", "yaw")
        ):
            supplied = object_pose.get(robot_id, object_pose.get(str(robot_id)))
        else:
            supplied = object_pose
        if supplied is not None and isinstance(supplied, dict):
            pose.update({key: float(value) for key, value in supplied.items() if key in pose})
        elif supplied is not None:
            values = list(supplied)
            if len(values) != 6:
                raise ValueError("object_pose must contain x,y,z,roll,pitch,yaw (or a robot-id mapping).")
            pose.update(dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), map(float, values))))
    if robot_id == 1 and destination_x is not None and object_pose is None:
        pose["x"] = float(destination_x)
    if not all(__import__("math").isfinite(float(pose[key])) for key in pose):
        raise ValueError(f"Robot {robot_id}: product pose contains a non-finite value.")
    return pose


def _register_product_collision(robot_id, csv_path, mesh_path, pose, timeout=30.0):
    """Launch painting_work.py's existing visualizer and verify its exact scene acknowledgement."""
    workspace = Path.home() / "openarmx_ws"
    pump_dir = workspace / "pump_paint_sim"
    run_script = pump_dir / ("run.sh" if robot_id == 1 else f"run_robot{robot_id}.sh")
    if not run_script.is_file():
        raise FileNotFoundError(f"Robot {robot_id} collision visualizer script not found: {run_script}")
    if not (pump_dir / "scripts" / "paint_collision_visualizer.py").is_file():
        raise FileNotFoundError("paint_collision_visualizer.py is missing from pump_paint_sim/scripts.")
    ack_path = _COLLISION_ACK[robot_id]
    snapshot_path = _COLLISION_SNAPSHOT[robot_id]
    ack_path.unlink(missing_ok=True)
    snapshot_path.unlink(missing_ok=True)
    Path(str(snapshot_path) + ".ack").unlink(missing_ok=True)

    xyz = " ".join(f"{pose[k]:.6f}" for k in ("x", "y", "z"))
    rpy = " ".join(f"{pose[k]:.6f}" for k in ("roll", "pitch", "yaw"))
    common = f"--product-position {xyz} --product-rpy {rpy} --hide-product"
    if robot_id == 1:
        command = (
            f"export OPENARMX_PRODUCT_STL={shlex.quote(str(mesh_path))}; "
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(pump_dir))} && "
            f"exec bash {shlex.quote(str(run_script))} {shlex.quote(str(csv_path))} "
            f"--product-frame {_COLLISION_FRAME[robot_id]} {common}"
        )
    else:
        command = (
            "source /opt/ros/humble/setup.bash && "
            "source ~/openarmx_ws/install/setup.bash && "
            f"cd {shlex.quote(str(pump_dir))} && "
            f"exec bash {shlex.quote(str(run_script))} {shlex.quote(str(csv_path))} "
            f"{common} --mesh {shlex.quote(str(mesh_path))} "
            f"--collision-mesh {shlex.quote(str(mesh_path))}"
        )

    previous = _COLLISION_PROCESSES.get(robot_id)
    if previous is not None and previous.poll() is None:
        try:
            os.killpg(previous.pid, signal.SIGINT)
            previous.wait(timeout=5.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(previous.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            previous.wait()
    process = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(pump_dir),
        start_new_session=True,
    )
    _COLLISION_PROCESSES[robot_id] = process

    started_at = time.time()
    deadline = started_at + float(timeout)
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Robot {robot_id} collision visualizer exited before registration "
                f"(exit={process.returncode})."
            )
        try:
            ack = json.loads(ack_path.read_text(encoding="utf-8"))
            position = [float(v) for v in ack.get("position", [])]
            orientation = [float(v) for v in ack.get("rpy", [])]
            registered = (
                ack.get("frame_id") == _COLLISION_FRAME[robot_id]
                and ack.get("collision_object_id") == "pump_collision"
                and _COLLISION_SERVICE[robot_id] in ack.get("scene_services", [])
                and Path(ack.get("collision_mesh_path") or "").expanduser().resolve() == mesh_path
                and len(position) == 3 and len(orientation) == 3
                and float(ack.get("acknowledged_wall_time", 0.0)) >= started_at - 0.5
                and all(abs(a - b) <= 1e-5 for a, b in zip(position, (pose["x"], pose["y"], pose["z"])))
                and all(abs(a - b) <= 1e-4 for a, b in zip(orientation, (pose["roll"], pose["pitch"], pose["yaw"])))
            )
            if registered:
                return
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise TimeoutError(
        f"Robot {robot_id}: product collision registration was not verified within {timeout:.1f}s; planning was not started."
    )


def plan(
    object_id,
    csv_paths,
    stl_path,
    destination_x=None,
    object_pose=None,
    object_velocity=None,
    robots=None,
):
    """Register each product mesh in MoveIt, then preplan without robot motion.

    Collision registration follows painting_work.py's run.sh/run_robotN.sh
    launch and acknowledgement-verification sequence. The original controller
    planning algorithms and CSV waypoint interpretation remain unchanged.
    """
    with _LIFECYCLE_LOCK:
        if not _NODES:
            raise RuntimeError("Call initialize() before plan().")
        mesh = Path(stl_path).expanduser().resolve()
        if not mesh.is_file():
            raise FileNotFoundError(f"Product STL not found: {mesh}")
        paths = _normalize_robot_csvs(csv_paths)
        selected = tuple(sorted(paths)) if robots is None else tuple(int(x) for x in robots)
        if not selected:
            raise ValueError("At least one robot CSV path is required.")
        results = {}
        resolved_poses = {}
        # Verify all selected product meshes before creating any stored plan.
        for robot_id in selected:
            if robot_id not in paths:
                raise ValueError(f"Missing CSV path for Robot {robot_id}.")
            if robot_id not in _NODES:
                raise RuntimeError(f"Robot {robot_id} node was not initialized.")
            pose = _robot_product_pose(robot_id, object_pose, destination_x)
            resolved_poses[robot_id] = pose
            # Match painting_work.py: start the robot-specific run*.sh visualizer,
            # then require a fresh, exact acknowledgement from its MoveIt scene.
            _register_product_collision(
                robot_id, Path(paths[robot_id]).expanduser().resolve(), mesh, pose
            )
        for robot_id in selected:
            results[robot_id] = _plan(
                _NODES[robot_id], robot_id, object_id, paths[robot_id]
            )
            if not results[robot_id]:
                raise RuntimeError(
                    f"Robot {robot_id}: trajectory planning failed after collision scene registration."
                )
        _PLAN_METADATA[(str(object_id), tuple(selected))] = {
            "stl_path": str(mesh),
            "destination_x": destination_x,
            "object_pose": object_pose,
            "resolved_poses": resolved_poses,
            "object_velocity": object_velocity,
            "csv_paths": dict(paths),
        }
        return results


def execute(object_id, robots=None):
    """Execute stored trajectories only; does not perform normal replanning."""
    with _LIFECYCLE_LOCK:
        if not _NODES:
            raise RuntimeError("Call initialize() before execute().")
        if robots is None:
            matching = [key for key in _PLAN_METADATA if key[0] == str(object_id)]
            if len(matching) != 1:
                raise KeyError(f"Expected one stored robot selection for object_id={object_id}; found {len(matching)}.")
            selected = matching[0][1]
        else:
            selected = tuple(int(x) for x in robots)
        results = {}
        for robot_id in selected:
            if robot_id not in _NODES:
                raise ValueError(f"Robot {robot_id} node was not initialized.")
            results[robot_id] = _execute(_NODES[robot_id], robot_id, object_id)
        return results


def shutdown():
    """Destroy managed controller nodes and shut ROS down if this API started it."""
    global _INITIALIZED_BY_API
    with _LIFECYCLE_LOCK:
        for process in list(_COLLISION_PROCESSES.values()):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                    process.wait(timeout=5.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        _COLLISION_PROCESSES.clear()
        for node in list(_NODES.values()):
            try:
                node.destroy_node()
            except Exception:
                pass
        _NODES.clear()
        _PLAN_METADATA.clear()
        for queue in _PLAN_QUEUES.values():
            queue.clear()
        if _INITIALIZED_BY_API and rclpy.ok():
            rclpy.shutdown()
        _INITIALIZED_BY_API = False
