"""Selected-robot left-arm reachability bridge for the interactive spray-route editor.

The editor stores route poses in product-local CAD units. This module converts
those poses to meters, transforms them with the active Robot Settings pose, runs
the existing local-base-frame MoveIt workflow, and converts selected poses back.
The planning model retains its existing base-frame ID and left-arm configuration.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import selectors
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .conveyor_trajectory import generate_x_positions


def _unit_scale_to_meters(source_unit: str) -> float:
    factors = {
        "mm": 0.001,
        "cm": 0.01,
        "m": 1.0,
        "in": 0.0254,
        "ft": 0.3048,
    }
    key = str(source_unit).strip().lower()
    if key not in factors:
        raise ValueError("A known product coordinate unit is required.")
    return factors[key]


def _normalized_quaternion(value) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("A trajectory point has an invalid XYZW quaternion.")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("A trajectory point has a zero-length quaternion.")
    return quaternion / norm


def analyze_interactive_trajectory(
    records,
    product_transform,
    source_unit,
    reachability_dir,
    robot_product_transform=None,
    world_product_transform=None,
    robot_name="robot1",
    progress_callback=None,
    stop_event=None,
):
    """Run left-arm reachability using the selected robot's product-base transform."""
    records = [dict(record) for record in records]
    if len(records) < 2:
        raise ValueError("At least two recorded trajectory points are required.")

    scale_to_m = _unit_scale_to_meters(source_unit)
    transform = np.asarray(product_transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("The current product transform must be a finite 4x4 matrix.")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("The current product transform is not affine.")
    # Validate the viewport CAD-to-World actor transform separately. It is
    # retained only for returning corrected CAD poses to the 3D editor.
    _, singular_values, _ = np.linalg.svd(transform[:3, :3])
    if not np.allclose(singular_values, 1.0, atol=1e-4):
        raise ValueError(
            "The viewport product transform contains scale or shear; "
            "reachability display requires a rigid actor transform."
        )

    reachability_dir = Path(reachability_dir).expanduser().resolve()
    config_path = reachability_dir / "Config.py"
    if not config_path.is_file():
        raise FileNotFoundError(f"Reachability configuration not found: {config_path}")
    config_spec = importlib.util.spec_from_file_location(
        "openarmx_reachability_config", config_path
    )
    if config_spec is None or config_spec.loader is None:
        raise ImportError(f"Could not load reachability configuration: {config_path}")
    config_module = importlib.util.module_from_spec(config_spec)
    config_spec.loader.exec_module(config_module)

    robot_name = str(robot_name).strip().lower()
    if robot_name not in ("robot1", "robot2", "robot3"):
        raise ValueError("robot_name must be robot1, robot2 or robot3.")
    if robot_product_transform is None:
        raise ValueError(
            "A Product-CAD-to-selected-robot transform from Robot Settings is required."
        )
    transform_robot_product = np.asarray(
        robot_product_transform, dtype=np.float64
    )
    if (
        transform_robot_product.shape != (4, 4)
        or not np.all(np.isfinite(transform_robot_product))
        or not np.allclose(
            transform_robot_product[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8
        )
    ):
        raise ValueError("Selected robot product transform must be a finite affine 4x4 matrix.")
    rotation = transform_robot_product[:3, :3]
    _, robot_singular_values, _ = np.linalg.svd(rotation)
    if not np.allclose(robot_singular_values, 1.0, atol=1e-4):
        raise ValueError("Selected robot product transform contains scale or shear.")
    if np.linalg.det(rotation) <= 0.0:
        raise ValueError("Selected robot product transform must have a proper rotation.")
    position_robot_m = transform_robot_product[:3, 3].copy()
    rpy_deg = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    if robot_name == "robot1" and world_product_transform is None:
        raise ValueError(
            "Robot1 conveyor analysis requires the configured World product transform; "
            "the viewport actor transform is not a valid substitute."
        )
    world_transform = (
        transform.copy()
        if world_product_transform is None
        else np.asarray(world_product_transform, dtype=np.float64)
    )
    if (
        world_transform.shape != (4, 4)
        or not np.all(np.isfinite(world_transform))
        or not np.allclose(world_transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)
    ):
        raise ValueError("The configured World product transform must be a finite affine 4x4 matrix.")
    _, world_singular_values, _ = np.linalg.svd(world_transform[:3, :3])
    if not np.allclose(world_singular_values, 1.0, atol=1e-4):
        raise ValueError("The configured World product transform contains scale or shear.")
    if np.linalg.det(world_transform[:3, :3]) <= 0.0:
        raise ValueError("The configured World product transform must have a proper rotation.")

    base_frame = str(getattr(config_module, "DEFAULT_FRAME", "openarmx_body_link0"))

    with tempfile.TemporaryDirectory(
        prefix=f"openarmx_{robot_name}_reachability_"
    ) as temp_dir:
        work = Path(temp_dir)
        input_csv = work / f"{robot_name}_left_input.csv"
        transformed_csv = work / f"{robot_name}_left_robot_frame.csv"
        report_csv = work / f"{robot_name}_left_report.csv"
        trajectory_csv = work / f"{robot_name}_left_joint_trajectory.csv"
        reachability_csv = work / f"{robot_name}_left_reachability.csv"
        stop_file = work / "stop.request"
        conveyor_scan_file = work / "conveyor_x_scan.json"
        conveyor_result_json = work / "conveyor_coverage_result.json"
        conveyor_progress_file = work / "conveyor_progress.json"
        conveyor_collision_config = work / "conveyor_collision.json"
        main_script = reachability_dir / "Main.py"
        if not main_script.is_file():
            raise FileNotFoundError(f"Reachability entry point not found: {main_script}")

        input_rows = []
        for index, record in enumerate(records):
            point = np.asarray(record.get("nozzle_point_product"), dtype=np.float64)
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                raise ValueError(f"Trajectory point {index + 1} has an invalid product-frame position.")
            quaternion = _normalized_quaternion(
                record.get("quaternion_product_xyzw")
            )
            group_id = int(record.get("group_id", int(record.get("stroke_id", 0)) + 1))
            if group_id < 1:
                raise ValueError(f"Trajectory point {index + 1} has an invalid group ID.")
            input_rows.append({
                "t": f"{float(record.get('t_product_s', index * 0.01)):.9f}",
                "x": f"{point[0] * scale_to_m:.12f}",
                "y": f"{point[1] * scale_to_m:.12f}",
                "z": f"{point[2] * scale_to_m:.12f}",
                "qx": f"{quaternion[0]:.12f}",
                "qy": f"{quaternion[1]:.12f}",
                "qz": f"{quaternion[2]:.12f}",
                "qw": f"{quaternion[3]:.12f}",
                "group_id": str(group_id),
            })

        fields = ["t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id"]
        with input_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(input_rows)

        conveyor_mode = robot_name == "robot1"
        if conveyor_mode:
            collision_mesh = (
                Path(reachability_dir).expanduser().resolve().parent
                / "pump_paint_sim" / "meshes" / "pump_A.STL"
            )
            if not collision_mesh.is_file():
                raise FileNotFoundError(
                    "Required Robot1 conveyor analysis STL was not found: "
                    f"{collision_mesh}"
                )
            world_quaternion = Rotation.from_matrix(world_transform[:3, :3]).as_quat()
            with conveyor_collision_config.open("w", encoding="utf-8") as stream:
                json.dump({
                    "mesh_path": str(collision_mesh),
                    "collision_object_id_prefix": "robot1_conveyor_analysis",
                    "position_world_m": world_transform[:3, 3].astype(float).tolist(),
                    "quaternion_world_xyzw": world_quaternion.astype(float).tolist(),
                    "mesh_scale": 0.001,
                }, stream)
            current_world_x = float(world_transform[0, 3])
            x_positions = generate_x_positions(
                current_world_x,
                min_x_m=0.0,
                max_x_m=5.1,
                coarse_step_m=0.005,
            )
            # T_R1W = T_R1P * inverse(T_WP); use it to express World-X
            # displacement in the selected robot base without changing product
            # orientation, World Y, or World Z.
            rotation_robot_world = rotation @ transform[:3, :3].T
            scan_positions = []
            for scan_point in x_positions:
                x_world = float(scan_point["x_world_m"])
                delta_robot = rotation_robot_world @ np.array(
                    [x_world - current_world_x, 0.0, 0.0],
                    dtype=np.float64,
                )
                scan_positions.append({
                    "x_world_m": x_world,
                    "direction": int(scan_point["direction"]),
                    "delta_robot_m": delta_robot.tolist(),
                })
            with conveyor_scan_file.open("w", encoding="utf-8") as stream:
                json.dump({
                    "current_x_m": current_world_x,
                    "positions": scan_positions,
                }, stream)

        command = [
            sys.executable,
            "-u",
            str(main_script),
            "--input-csv", str(input_csv),
            "--transformed-csv", str(transformed_csv),
            "--position", *(f"{value:.12f}" for value in position_robot_m),
            "--rpy-deg", *(f"{value:.12f}" for value in rpy_deg),
            # Every selected robot uses the same local base-frame convention
            # for the existing single-arm MoveIt planning model.
            "--frame", base_frame,
            "--report-csv", str(report_csv),
            "--trajectory-csv", str(trajectory_csv),
            "--reachability-csv", str(reachability_csv),
            "--resume", "false",
            "--max-candidates", "80",
            "--stop-file", str(stop_file),
        ]
        if conveyor_mode:
            command.extend([
                "--radius", "0.01",
                "--position-step", "0.01",
                "--max-waypoint-joint-delta-deg", "30",
                "--conveyor-scan-file", str(conveyor_scan_file),
                "--conveyor-result-json", str(conveyor_result_json),
                "--conveyor-progress-file", str(conveyor_progress_file),
                "--conveyor-collision-config", str(conveyor_collision_config),
            ])
        process = subprocess.Popen(
            command,
            cwd=str(reachability_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        output_text = ""

        def dispatch_process_line(raw_line):
            line = str(raw_line).rstrip(chr(13) + chr(10))
            if line.startswith("CONVEYOR_PREVIEW "):
                try:
                    event = json.loads(line[len("CONVEYOR_PREVIEW "):])
                    if (
                        isinstance(event, dict)
                        and int(event.get("index", -1)) >= 0
                        and str(event.get("status", "")).upper() in ("PASS", "FAIL")
                        and np.isfinite(float(event.get("x_world_m")))
                    ):
                        event["type"] = "conveyor_preview"
                        if progress_callback is not None:
                            progress_callback(event)
                        return
                except (TypeError, ValueError, json.JSONDecodeError):
                    pass
                if progress_callback is not None:
                    progress_callback("[WARNING] Ignored an invalid conveyor preview event.")
                return
            if progress_callback is not None:
                progress_callback(line)
        try:
            if process.stdout is not None:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while process.poll() is None:
                        if (
                            stop_event is not None
                            and stop_event.is_set()
                            and not stop_file.exists()
                        ):
                            stop_file.touch()
                            if progress_callback is not None:
                                progress_callback(
                                    "[CONTROL STATION] Stop requested; waiting for the current waypoint checkpoint."
                                )
                        for key, _ in selector.select(timeout=0.1):
                            line = key.fileobj.readline()
                            if line:
                                output_text = (output_text + line)[-12000:]
                                dispatch_process_line(line)
                    # Drain any output already buffered after process exit.
                    for line in process.stdout:
                        output_text = (output_text + line)[-12000:]
                        dispatch_process_line(line)
            return_code = process.wait()
        except Exception:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise

        stopped = stop_file.is_file()
        if conveyor_mode:
            if return_code not in (0, 2):
                raise RuntimeError(
                    f"Robot1 conveyor reachability process failed "
                    f"(exit code {return_code}).\n{output_text[-12000:]}"
                )
            if not conveyor_result_json.is_file():
                raise RuntimeError(
                    "Conveyor analysis finished without a coverage result.\n"
                    + output_text[-12000:]
                )
            with conveyor_result_json.open("r", encoding="utf-8") as stream:
                conveyor_data = json.load(stream)
            report_rows = conveyor_data.get("report", [])
            if not stopped and len(report_rows) != len(records):
                raise RuntimeError(
                    f"Conveyor report contains {len(report_rows)} rows for "
                    f"{len(records)} original route points."
                )

            rotation_robot_world = rotation @ transform[:3, :3].T
            # Conveyor point reachability is distinct from final continuous
            # segment validation. Preserve the sampled IK/goal-collision
            # coverage for 3D coloring even when a complete segment later fails.
            reachable_indices = set()
            for covered_indices in conveyor_data.get("coverage", {}).values():
                reachable_indices.update(int(value) for value in covered_indices)
            results = []
            for index, record in enumerate(records):
                row = next(
                    (item for item in report_rows
                     if int(item.get("row_index", -1)) == index + 1),
                    None,
                )
                if row is None:
                    if stopped:
                        break
                    raise RuntimeError(
                        f"Conveyor report is missing original route point {index + 1}."
                    )
                report_status = str(row.get("result", "FAIL")).strip().upper()
                if report_status == "NOT_ANALYZED" and stopped:
                    break
                if report_status not in ("PASS", "FAIL"):
                    raise RuntimeError(
                        f"Unexpected conveyor result at point {index + 1}: {report_status!r}"
                    )
                # Green/red point markers show whether the waypoint was found
                # at any sampled conveyor X. Segment path failures remain in
                # path_status and must not erase successful point-level coverage.
                status = "PASS" if index in reachable_indices else "FAIL"
                result = {
                    "index": index,
                    "group_id": int(row.get("group_id", record.get("group_id", 1))),
                    "status": status,
                    "candidate": row.get("candidate", ""),
                    "path_status": row.get("path_status", ""),
                    # Keep continuous interpolation validation separate from
                    # point-level IK coverage used by the 3D reachability map.
                    "interpolation_status": report_status,
                    "corrected": False,
                    "conveyor_x_world_m": (
                        float(row["conveyor_x_world_m"])
                        if row.get("conveyor_x_world_m") not in (None, "")
                        else None
                    ),
                    "conveyor_segment": row.get("conveyor_segment"),
                }
                if report_status == "PASS":
                    x_world = float(row["conveyor_x_world_m"])
                    delta_robot = rotation_robot_world @ np.array(
                        [x_world - float(world_transform[0, 3]), 0.0, 0.0],
                        dtype=np.float64,
                    )
                    position_robot_at_x = position_robot_m + delta_robot
                    selected_robot_position = np.asarray([
                        float(row["selected_x"]),
                        float(row["selected_y"]),
                        float(row["selected_z"]),
                    ], dtype=np.float64)
                    selected_robot_quaternion = _normalized_quaternion([
                        float(row["selected_qx"]),
                        float(row["selected_qy"]),
                        float(row["selected_qz"]),
                        float(row["selected_qw"]),
                    ])
                    selected_robot_rotation = Rotation.from_quat(
                        selected_robot_quaternion
                    ).as_matrix()
                    product_position_m = rotation.T @ (
                        selected_robot_position - position_robot_at_x
                    )
                    product_rotation = rotation.T @ selected_robot_rotation
                    product_quaternion = Rotation.from_matrix(
                        product_rotation
                    ).as_quat()
                    original_quaternion = _normalized_quaternion([
                        float(input_rows[index]["qx"]),
                        float(input_rows[index]["qy"]),
                        float(input_rows[index]["qz"]),
                        float(input_rows[index]["qw"]),
                    ])
                    original_robot_quaternion = Rotation.from_matrix(
                        rotation @ Rotation.from_quat(original_quaternion).as_matrix()
                    ).as_quat()
                    orientation_changed = abs(float(np.dot(
                        selected_robot_quaternion, original_robot_quaternion
                    ))) < 1.0 - 1e-7
                    original_product_position_m = (
                        np.asarray(record["nozzle_point_product"], dtype=np.float64)
                        * scale_to_m
                    )
                    position_changed = (
                        float(np.linalg.norm(
                            product_position_m - original_product_position_m
                        )) > 1e-6
                    )
                    result.update({
                        "product_position_source_units": (
                            product_position_m / scale_to_m
                        ).tolist(),
                        "product_quaternion_xyzw": product_quaternion.tolist(),
                        # Conveyor X compensation can change position while
                        # preserving orientation. Apply either kind of pose
                        # correction to the displayed product-frame waypoint.
                        "corrected": bool(position_changed or orientation_changed),
                    })
                results.append(result)

            pass_count = sum(item["status"] == "PASS" for item in results)
            fail_count = sum(item["status"] == "FAIL" for item in results)
            return {
                "results": results,
                "stdout": output_text[-12000:],
                "input_count": len(records),
                "processed_count": len(results),
                "unprocessed_count": max(0, len(records) - len(results)),
                "stopped": stopped or bool(conveyor_data.get("stopped", False)),
                "last_checkpoint": None,
                "pass_count": pass_count,
                "fail_count": fail_count,
                "corrected_count": sum(item["corrected"] for item in results),
                "product_transform": transform.tolist(),
                "source_unit": str(source_unit),
                "robot_name": robot_name,
                "robot_base_frame": base_frame,
                "conveyor_mode": True,
                "conveyor_coverage_complete": bool(conveyor_data.get("coverage_complete", False)),
                "conveyor_segments": conveyor_data.get("segments", []),
                "conveyor_assignment": conveyor_data.get("assignment", []),
                "conveyor_start_x_m": (
                    float(conveyor_data["segments"][0]["x_world_m"])
                    if conveyor_data.get("segments")
                    and conveyor_data["segments"][0].get("result") == "PASS"
                    else None
                ),
            }

        if return_code not in (0, 2):
            raise RuntimeError(
                f"{robot_name.upper()} reachability process failed "
                f"(exit code {return_code}).\n{output_text[-12000:]}"
            )
        if not report_csv.is_file():
            raise RuntimeError(
                "Reachability finished without producing a report.\n"
                + output_text[-12000:]
            )

        with report_csv.open("r", newline="", encoding="utf-8-sig") as stream:
            report_rows = list(csv.DictReader(stream))

        if len(report_rows) > len(records):
            raise RuntimeError(
                f"Reachability report contains {len(report_rows)} rows for "
                f"{len(records)} input points."
            )
        if not stopped and len(report_rows) != len(records):
            raise RuntimeError(
                f"Reachability report contains {len(report_rows)} rows for "
                f"{len(records)} input points."
            )

        last_checkpoint = None
        if report_rows:
            last_row = report_rows[-1]
            last_checkpoint = {
                "row_index": int(last_row["row_index"]),
                "group_id": str(last_row["group_id"]),
                "t": str(last_row["t"]),
                "result": str(last_row["result"]),
                "original_position_robot_m": [
                    float(last_row["original_x"]),
                    float(last_row["original_y"]),
                    float(last_row["original_z"]),
                ],
                "selected_position_robot_m": (
                    [
                        float(last_row["selected_x"]),
                        float(last_row["selected_y"]),
                        float(last_row["selected_z"]),
                    ]
                    if str(last_row.get("result", "")).upper() == "PASS"
                    else None
                ),
                "selected_quaternion_xyzw": (
                    [
                        float(last_row["selected_qx"]),
                        float(last_row["selected_qy"]),
                        float(last_row["selected_qz"]),
                        float(last_row["selected_qw"]),
                    ]
                    if str(last_row.get("result", "")).upper() == "PASS"
                    else None
                ),
                "path_status": str(last_row.get("path_status", "")),
            }

        inverse_transform = np.eye(4, dtype=np.float64)
        inverse_transform[:3, :3] = rotation.T
        inverse_transform[:3, 3] = -rotation.T @ position_robot_m

        results = []
        for index, (record, row) in enumerate(zip(records, report_rows)):
            if int(row.get("row_index", index + 1)) != index + 1:
                raise RuntimeError("Reachability report row order does not match the input route.")
            status = str(row.get("result", "")).strip().upper()
            if status not in ("PASS", "FAIL"):
                raise RuntimeError(f"Unexpected reachability result at point {index + 1}: {status!r}")

            result = {
                "index": index,
                "group_id": int(row.get("group_id", record.get("group_id", 1))),
                "status": status,
                "candidate": row.get("candidate", ""),
                "path_status": row.get("path_status", ""),
                "corrected": False,
            }
            if status == "PASS":
                selected_robot_position = np.asarray([
                    float(row["selected_x"]),
                    float(row["selected_y"]),
                    float(row["selected_z"]),
                ], dtype=np.float64)
                selected_robot_quaternion = _normalized_quaternion([
                    float(row["selected_qx"]),
                    float(row["selected_qy"]),
                    float(row["selected_qz"]),
                    float(row["selected_qw"]),
                ])
                selected_robot_rotation = Rotation.from_quat(
                    selected_robot_quaternion
                ).as_matrix()
                product_position_m = (
                    inverse_transform[:3, :3] @ selected_robot_position
                    + inverse_transform[:3, 3]
                )
                product_rotation = rotation.T @ selected_robot_rotation
                product_quaternion = Rotation.from_matrix(
                    product_rotation
                ).as_quat()
                original_position_m = np.asarray([
                    float(input_rows[index]["x"]),
                    float(input_rows[index]["y"]),
                    float(input_rows[index]["z"]),
                ], dtype=np.float64)
                original_quaternion = _normalized_quaternion([
                    float(input_rows[index]["qx"]),
                    float(input_rows[index]["qy"]),
                    float(input_rows[index]["qz"]),
                    float(input_rows[index]["qw"]),
                ])
                position_changed = float(np.linalg.norm(
                    selected_robot_position - (
                        rotation @ original_position_m + position_robot_m
                    )
                )) > 1e-6
                orientation_changed = abs(float(np.dot(
                    selected_robot_quaternion,
                    Rotation.from_matrix(
                        rotation @ Rotation.from_quat(original_quaternion).as_matrix()
                    ).as_quat()
                ))) < 1.0 - 1e-7
                result.update({
                    "product_position_source_units": (product_position_m / scale_to_m).tolist(),
                    "product_quaternion_xyzw": product_quaternion.tolist(),
                    "corrected": bool(position_changed or orientation_changed),
                })
            results.append(result)

        return {
            "results": results,
            "stdout": output_text[-12000:],
            "input_count": len(records),
            "processed_count": len(results),
            "unprocessed_count": len(records) - len(results),
            "stopped": stopped,
            "last_checkpoint": last_checkpoint,
            "pass_count": sum(item["status"] == "PASS" for item in results),
            "fail_count": sum(item["status"] == "FAIL" for item in results),
            "corrected_count": sum(item["corrected"] for item in results),
            # Preserve the actor transform only for viewport synchronization.
            "product_transform": transform.tolist(),
            "source_unit": str(source_unit),
            "robot_name": robot_name,
            "robot_base_frame": base_frame,
        }
