#!/usr/bin/env python3
"""Public plan/execute API for the three existing OpenArmX CSV TCP controllers.

The existing controller scripts remain the single source of truth for IK,
collision-aware Cartesian planning, spline generation, TCP retiming and
trajectory execution.  This module only separates their existing run()
workflow into a planning phase and an execution phase.

The caller owns ROS 2 initialization, node construction, executor spinning,
and per-robot Planning Scene setup.  In particular, configure the collision
object at that robot's painting destination (painting_work.destination_x)
before calling plan_*().
"""
import json
import os
import threading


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
